"""Tests dynamic_axes."""

import os
from copy import deepcopy
from functools import partial

import pytest
import torch
from torch import nn
from torchaudio import models as audio_mdl

from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.utils import torch_version

from .utils import (  # noqa: E402
    TRACT_INFERENCES_TO_TESTS_APPROX,
    TestSuiteInferenceExactnessBuilder,
    change_dynamic_axes,
    check_model_io_test,
    set_seed,
)
from .wrapper import TorchFnPrimitive

set_seed(int(os.environ.get("SEED", 25)))


test_suite = TestSuiteInferenceExactnessBuilder(
    TRACT_INFERENCES_TO_TESTS_APPROX
)


dyn_stream_axis1 = {"input_0": {1: "S"}}
dyn_stream_axis2 = {"input_0": {2: "S"}}
dyn_stream_axis3 = {"input_0": {3: "S"}}

test_suite.add(
    torch.rand(1, 1, 100, 64),
    audio_mdl.DeepSpeech(64, n_hidden=256),
    inference_modifier=partial(
        change_dynamic_axes, dynamic_axes=dyn_stream_axis2
    ),
)


class MimicShapeOut(nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, x):
        xsh = x.shape
        return self.op(xsh, dtype=torch.float32)


class LambdaOp(nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, *args):
        return self.op(*args)


test_suite.add(
    torch.rand(1, 2, 3),
    MimicShapeOut(torch.ones),
    inference_modifier=partial(
        change_dynamic_axes, dynamic_axes=dyn_stream_axis2
    ),
)

test_suite.add(
    torch.rand(1, 10, 3),
    MimicShapeOut(torch.ones),
    inference_modifier=partial(
        change_dynamic_axes, dynamic_axes=dyn_stream_axis2
    ),
)

test_suite.add(
    torch.rand(1, 4, 3),
    MimicShapeOut(partial(torch.full, fill_value=5)),
    inference_modifier=partial(
        change_dynamic_axes, dynamic_axes=dyn_stream_axis2
    ),
)


def ge_tract_0_21_5(i):
    return isinstance(i, TractNNEF) and i.version > "0.21.5"


test_suite.add(
    torch.tensor([[[1, 2]], [[3, 4]], [[5, 6]]]),
    TorchFnPrimitive("repeat_interleave", opt_kwargs={"repeats": 3, "dim": 2}),
    inference_conditions=ge_tract_0_21_5,
    inference_modifier=partial(
        change_dynamic_axes, dynamic_axes=dyn_stream_axis2
    ),
)

if torch_version() > "2.3.0":  # uint64 support in torch
    test_suite.add(
        torch.tensor([[[[1, 2, 3, 4]], [[5, 6, 7, 8]]]]).float(),
        LambdaOp(lambda x: x[..., : x.shape[-1] // 2]),
        inference_conditions=ge_tract_0_21_5,
        inference_modifier=partial(
            change_dynamic_axes, dynamic_axes=dyn_stream_axis3
        ),
    )

    test_suite.add(
        torch.tensor([[[[1, 2, 3, 4]], [[5, 6, 7, 8]]]]).float(),
        LambdaOp(lambda x: x[..., x.shape[-1] // 2 :]),
        inference_conditions=ge_tract_0_21_5,
        inference_modifier=partial(
            change_dynamic_axes, dynamic_axes=dyn_stream_axis3
        ),
    )
test_suite.add(
    torch.rand(2, 1),
    LambdaOp(lambda x: x[:, -3:]),
    inference_conditions=ge_tract_0_21_5,
    inference_modifier=partial(
        change_dynamic_axes, dynamic_axes=dyn_stream_axis1
    ),
)

test_suite.add(
    torch.rand(2, 1),
    LambdaOp(lambda x: x[:, :1000]),
    inference_conditions=ge_tract_0_21_5,
    inference_modifier=partial(
        change_dynamic_axes, dynamic_axes=dyn_stream_axis1
    ),
)

test_suite.add(
    torch.rand(2, 1),
    LambdaOp(lambda x: x.repeat(1, x.shape[-1])),
    inference_conditions=ge_tract_0_21_5,
    inference_modifier=partial(
        change_dynamic_axes, dynamic_axes=dyn_stream_axis1
    ),
)

test_suite.add(
    torch.rand(2, 1),
    LambdaOp(lambda x: x.expand([2, x.shape[1] * 2])),
    inference_conditions=ge_tract_0_21_5,
    inference_modifier=partial(
        change_dynamic_axes, dynamic_axes=dyn_stream_axis1
    ),
)


def trace_tdim_through_arange_fail(inputs_embeds, dummy_past_kv):
    sequence_length = inputs_embeds.shape[1]
    past_seen_tokens = dummy_past_kv.shape[2]
    # past_seen_tokens is extract from shape so TDimed
    cache_position = torch.arange(
        past_seen_tokens,
        past_seen_tokens + sequence_length,
        device=inputs_embeds.device,
    )
    new_past_seen_tokens = cache_position[0]
    target_length = new_past_seen_tokens + sequence_length + 1
    causal_mask = torch.full(
        (sequence_length, target_length),
        fill_value=-100,
        dtype=torch.float32,
    )
    return causal_mask


def causal_mask_dyn_inference_modifier(inference_target):
    inference_target = change_dynamic_axes(
        inference_target,
        dynamic_axes={"input_0": {1: "S"}, "input_1": {2: "P"}},
    )
    inference_target.custom_extensions = [
        "tract_assert P >= 0",
        "tract_assert S >= 1",
    ]
    return inference_target


test_suite.add(
    (torch.rand(2, 10), torch.rand(1, 4, 5, 3)),
    LambdaOp(trace_tdim_through_arange_fail),
    inference_conditions=lambda i: (
        isinstance(i, TractNNEF) and i.version >= "0.21.8"
    ),
    inference_modifier=causal_mask_dyn_inference_modifier,
)


class WrapperPickLastNonZeros(nn.Module):
    def __init__(self, pad_idx: int = 0):
        super().__init__()
        self.pad_idx = pad_idx

    def forward(self, x):
        lengths = (
            x.ne(self.pad_idx).sum(dim=1).cpu()
        )  # Sum along the sequence length dimension

        # Use the last hidden state for each sequence
        last_indices = lengths.long() - 1
        batch_size = x.size(0)
        out = x[torch.arange(batch_size), last_indices]
        return out


start_val = 1
end_val = 10
inp = torch.zeros(3, end_val)
inp[0, :-1] = torch.arange(start_val, end_val + start_val - 1)
inp[1, :-3] = torch.arange(start_val, end_val + start_val - 3)
inp[2, :-2] = torch.arange(start_val, end_val + start_val - 2)

test_suite.add(
    inp,
    WrapperPickLastNonZeros(),
    inference_conditions=ge_tract_0_21_5,
    inference_modifier=partial(
        change_dynamic_axes, dynamic_axes=dyn_stream_axis1
    ),
)


# Negative-pad-on-dynamic-axis: PyTorch's `nn.ConstantPad2d` (and the
# underlying `aten::constant_pad_nd`) accepts negative entries that
# crop the corresponding side. T2n decomposes that into a `slice` +
# `pad` pair. Under dynamic axes the slice must use the streaming-aware
# `dyn_slice_begin` form (open-ended end), otherwise the cropped axis
# collapses to a concrete value and the downstream pulse-mode pass
# breaks every subsequent broadcast against the streaming siblings.
# Surfaced first on DPDFNet's `pad_feat` (causal lookahead crop).
test_suite.add(
    torch.rand(1, 1, 100, 64),
    nn.ConstantPad2d((0, 0, -2, 2), 0.0),
    inference_conditions=ge_tract_0_21_5,
    inference_modifier=partial(
        change_dynamic_axes, dynamic_axes=dyn_stream_axis2
    ),
)


# `Tensor.unfold` over a streaming axis: the handler dispatches to the
# `unfold` NNEF fragment (Conv1d-with-identity-kernel), which tract
# pulsifies via its existing `Conv` pulsifier. Without this dispatch
# the static slice-stack form would emit slices with absolute end
# points that tract can't pulse. Two cases:
#   - rank-2 input, unfold over last axis (no permutation needed).
#   - rank-3 input, unfold over middle axis (handler must thread perms).
class UnfoldOverStreamLast(nn.Module):
    def forward(self, x):  # x: (B, T) -> (B, T-2, 3)
        return x.unfold(1, 3, 1)


class UnfoldOverStreamMiddle(nn.Module):
    def forward(self, x):  # x: (B, T, F) -> (B, T-2, F, 3)
        return x.unfold(1, 3, 1)


test_suite.add(
    torch.arange(2 * 12, dtype=torch.float32).reshape(2, 12),
    UnfoldOverStreamLast(),
    inference_conditions=ge_tract_0_21_5,
    inference_modifier=partial(
        change_dynamic_axes, dynamic_axes=dyn_stream_axis1
    ),
)
test_suite.add(
    torch.arange(2 * 12 * 4, dtype=torch.float32).reshape(2, 12, 4),
    UnfoldOverStreamMiddle(),
    inference_conditions=ge_tract_0_21_5,
    inference_modifier=partial(
        change_dynamic_axes, dynamic_axes=dyn_stream_axis1
    ),
)


@pytest.mark.parametrize(
    "id,test_input,model,inference_target",
    test_suite.test_samples,
    ids=test_suite.ids,
)
def test_dynamic_axes_exports(
    id, test_input, model, inference_target, e2e_frontend
):
    """Test simple models."""
    check_model_io_test(
        model=deepcopy(model),
        test_input=test_input,
        inference_target=deepcopy(inference_target),
        frontend=e2e_frontend,
        # for convenience of tests we assigned
        # custom_extensions to inference target
        custom_extensions=(
            inference_target.custom_extensions
            if hasattr(inference_target, "custom_extensions")
            else None
        ),
    )


# Replay one exported artifact at a different runtime size. JIT retains the
# original size-one examples; export uses representative non-unit examples
# because torch.export specializes dimensions of size zero and one.
@pytest.mark.parametrize(
    "case,length",
    [
        (case, length)
        for case, lengths in (
            ("deepspeech", (2, 7, 101)),
            ("deepspeech_unbounded", (2, 7, 101)),
            ("first_half", (4, 6, 16)),
            ("second_half", (4, 6, 16)),
            ("last_three", (4, 9, 100)),
            ("last_three_boundary", (3,)),
            ("first_thousand", (2, 4, 999)),
            ("repeat", (2, 4, 9)),
            ("unfold_last", (4, 7, 32)),
            ("unfold_middle", (4, 7, 32)),
        )
        for length in lengths
    ],
)
def test_dynamic_replay(case, length, e2e_frontend):
    from torch_to_nnef import Frontend

    export = e2e_frontend == Frontend.TORCH_EXPORT
    axis = 1
    capture_length = 4
    bounds = (2, 1000)
    if case.startswith("deepspeech"):
        model = audio_mdl.DeepSpeech(64, n_hidden=256)
        axis, capture_length, bounds = 2, 100, (2, 120)
        shape = [1, 1, capture_length, 64]
    elif case in ("first_half", "second_half"):
        if torch_version() <= "2.3.0":
            pytest.skip("dynamic half-slices require uint64 support")
        model = LambdaOp(
            (lambda x: x[..., : x.shape[-1] // 2])
            if case == "first_half"
            else (lambda x: x[..., x.shape[-1] // 2 :])
        )
        axis, bounds = 3, (4, 16)
        shape = [1, 2, 1, capture_length]
    elif case.startswith("unfold"):
        model = (
            UnfoldOverStreamLast()
            if case == "unfold_last"
            else UnfoldOverStreamMiddle()
        )
        capture_length, bounds = 12, (4, 32)
        shape = (
            [2, capture_length]
            if case == "unfold_last"
            else [2, capture_length, 4]
        )
    else:
        model = LambdaOp(
            {
                "last_three": lambda x: x[:, -3:],
                "last_three_boundary": lambda x: x[:, -3:],
                "first_thousand": lambda x: x[:, :1000],
                "repeat": lambda x: x.repeat(1, x.shape[-1]),
            }[case]
        )
        capture_length = 4 if export else 1
        bounds = (2, 999)
        if case.startswith("last_three"):
            bounds = (3 if case == "last_three_boundary" else 4, 100)
        shape = [2, capture_length]
    shapes = None
    if export and case != "deepspeech_unbounded":
        dim = torch.export.Dim("S", min=bounds[0], max=bounds[1])
        if case in ("first_half", "second_half"):
            dim = 2 * torch.export.Dim("half_S", min=2, max=8)
        shapes = ({axis: dim},)
    replay_shape = list(shape)
    replay_shape[axis] = length
    check_model_io_test(
        model,
        (torch.randn(shape),),
        TractNNEF.latest().with_dynamic_axes(
            {}
            if export and case != "deepspeech_unbounded"
            else {"input_0": {axis: "S"}}
        ),
        frontend=e2e_frontend,
        export_dynamic_shapes=shapes,
        replay_inputs=[(torch.randn(replay_shape),)],
    )


def test_expand_double_axis_requires_empty_or_unit_length():
    model = LambdaOp(lambda x: x.expand([2, x.shape[1] * 2]))
    assert model(torch.randn(2, 0)).shape == (2, 0)
    assert model(torch.randn(2, 1)).shape == (2, 2)
    for length in (2, 3, 4):
        with pytest.raises(RuntimeError, match="expanded size"):
            model(torch.randn(2, length))


@pytest.mark.parametrize(
    "naming_scheme",
    ["raw", "natural_verbose", "natural_verbose_camel", "numeric"],
)
def test_shape_scalar_replay(e2e_frontend, naming_scheme):
    check_model_io_test(
        LambdaOp(trace_tdim_through_arange_fail),
        (torch.randn(2, 10), torch.randn(1, 4, 5, 3)),
        causal_mask_dyn_inference_modifier(TractNNEF.latest()),
        frontend=e2e_frontend,
        nnef_variable_naming_scheme=naming_scheme,
        replay_inputs=[
            (torch.randn(2, length), torch.randn(1, 4, past, 3))
            for length, past in ((3, 7), (1, 0))
        ],
    )


class ConformerOutput(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = audio_mdl.Conformer(
            8,
            num_heads=2,
            ffn_dim=16,
            num_layers=2,
            depthwise_conv_kernel_size=7,
        )

    def forward(self, x, lengths):
        return self.model(x, lengths)[0]


@pytest.mark.parametrize("dynamic", [False, True])
def test_conformer_replay(tmp_path, e2e_frontend, dynamic):
    import numpy as np

    from torch_to_nnef import Frontend, validate_export_inputs
    from torch_to_nnef.exceptions import T2NErrorInvalidArgument

    from .test_export_frontend import run_cases

    export = e2e_frontend == Frontend.TORCH_EXPORT
    if dynamic and not export:
        pytest.skip("Original torchaudio Conformer JIT freezes the mask extent")
    lengths = [(10, 7), (10, 3)]
    if dynamic:
        lengths += [(2, 1), (7, 4), (17, 12)]
    path = run_cases(
        tmp_path,
        ConformerOutput().eval(),
        [
            (torch.randn(2, time, 8), torch.tensor([time, valid]))
            for time, valid in lengths
        ],
        frontend=e2e_frontend,
        shapes=({1: torch.export.Dim("T", min=2, max=32)}, {})
        if dynamic
        else None,
    )
    if export:
        for invalid in ([9, 7], [11, 7]):
            args = (torch.randn(2, 10, 8), torch.tensor(invalid))
            for values in (args, tuple(x.numpy() for x in args)):
                with pytest.raises(
                    T2NErrorInvalidArgument, match="data constraint"
                ):
                    validate_export_inputs(path, values)
        # Valid input shape but changed length values must still be checked.
        validate_export_inputs(
            path,
            (np.zeros((2, 10, 8), np.float32), np.array([10, 1], np.int64)),
        )
