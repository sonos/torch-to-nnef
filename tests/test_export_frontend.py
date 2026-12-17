"""Qualification of the experimental capture path through shared lowering."""

import pytest
import torch

from torch_to_nnef import Frontend, TractNNEF, export_model_to_nnef
from torch_to_nnef.frontend import CAPTURE_FRONTENDS
from torch_to_nnef.utils import torch_version

from .utils import (
    TRACT_INFERENCES_TO_TESTS_APPROX,
    skip_if_torch_lstm_batch_one_broken,
)

pytestmark = pytest.mark.skipif(
    torch_version() < "2.6.0", reason="torch.export frontend requires 2.6"
)


class Arithmetic(torch.nn.Module):
    def forward(self, x, y):
        return torch.add(x, y, alpha=2).relu(), (x - y).sum(dim=-1)


class Outputs(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("constant", torch.tensor([2.0, 3.0]))

    def forward(self, x):
        return x, x, self.constant


class Attention(torch.nn.Module):
    def forward(self, q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)


@pytest.mark.parametrize(
    "model,args",
    [
        (torch.nn.Linear(4, 3), (torch.randn(2, 4),)),
        (Arithmetic(), (torch.randn(2, 4), torch.randn(2, 4))),
        (Outputs(), (torch.randn(2, 4),)),
        (
            torch.nn.Sequential(
                torch.nn.Conv2d(3, 4, 3),
                torch.nn.ReLU(),
                torch.nn.AdaptiveAvgPool2d(1),
                torch.nn.Flatten(),
                torch.nn.Linear(4, 2),
            ),
            (torch.randn(2, 3, 8, 8),),
        ),
        (torch.nn.LayerNorm(4), (torch.randn(2, 4),)),
        (torch.nn.GroupNorm(2, 4), (torch.randn(2, 4, 5),)),
        (Attention(), tuple(torch.randn(1, 2, 3, 4) for _ in range(3))),
    ],
)
def test_export_static(tmp_path, model, args):
    export_model_to_nnef(
        model.eval(),
        args,
        tmp_path / "model.nnef.tgz",
        TractNNEF.latest(),
        frontend=Frontend.TORCH_EXPORT,
    )


class DynamicReshape(torch.nn.Module):
    def forward(self, x):
        return x.reshape(x.shape[0], -1).sum(dim=-1)


class Cache(torch.nn.Module):
    def forward(self, x, past):
        state = torch.cat((past, x), dim=1)
        return state, state.sum(dim=1)


def run_cases(
    tmp_path,
    model,
    cases,
    *,
    axes=None,
    shapes=None,
    frontend=Frontend.TORCH_EXPORT,
    target=None,
):
    import numpy as np

    target = (target or TractNNEF.latest()).with_dynamic_axes(axes or {})
    names = [f"input_{i}" for i in range(len(cases[0]))]
    with torch.no_grad():
        first = model(*cases[0])
    outnames = [
        f"output_{i}"
        for i in range(len(first) if isinstance(first, tuple) else 1)
    ]
    path = export_model_to_nnef(
        model.eval(),
        cases[0],
        tmp_path / "model.nnef.tgz",
        target,
        input_names=names,
        output_names=outnames,
        frontend=frontend,
        export_dynamic_shapes=shapes,
    )
    for case in cases:
        with torch.no_grad():
            outputs = model(*case)
        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)
        np.savez(
            tmp_path / "inputs.npz",
            **{k: v.numpy() for k, v in zip(names, case, strict=True)},
        )
        np.savez(
            tmp_path / "outputs.npz",
            **{k: v.numpy() for k, v in zip(outnames, outputs, strict=True)},
        )
        from torch_to_nnef import validate_export_inputs

        if frontend == Frontend.TORCH_EXPORT:
            validate_export_inputs(path, case)
        target.tract_cli.assert_io(
            path,
            tmp_path / "inputs.npz",
            tmp_path / "outputs.npz",
            check_tolerance=target.check_io_tolerance,
        )
    return path


def test_dynamic_axes(tmp_path):
    run_cases(
        tmp_path,
        DynamicReshape(),
        [(torch.randn(n, 3, 4),) for n in (3, 5, 1)],
        axes={"input_0": {0: "B"}},
    )


def test_cache_shapes(tmp_path):
    run_cases(
        tmp_path,
        Cache(),
        [
            (torch.randn(2, s, 4), torch.randn(2, p, 4))
            for s, p in ((3, 2), (1, 5), (4, 0))
        ],
        axes={"input_0": {1: "S"}, "input_1": {1: "P"}},
    )


def test_derived_shape(tmp_path):
    length = torch.export.Dim("chunks", min=2, max=8)
    path = run_cases(
        tmp_path,
        DynamicReshape(),
        [(torch.randn(n, 3, 4),) for n in (4, 6, 8)],
        shapes=({0: 2 * length},),
    )
    import tarfile

    with tarfile.open(path) as archive:
        graph = archive.extractfile("graph.nnef").read().decode()
    assert "tract_assert" in graph


@pytest.mark.parametrize(
    "frontend", [Frontend.JIT, Frontend.TORCH_EXPORT, "jit", "torch_export"]
)
def test_output_aliases_shared_lowering(tmp_path, frontend):
    export_model_to_nnef(
        Outputs(),
        (torch.randn(2, 4),),
        tmp_path / "aliases.nnef.tgz",
        TractNNEF.latest(),
        frontend=frontend,
    )


@pytest.mark.parametrize("format_name", ["Q40", "Q80", "Q81"])
def test_packed_weights(tmp_path, format_name):
    from tests.test_qtensor import check_tensor_in_nnef_archive
    from torch_to_nnef.nnef_io.tensor import DatBinHeader
    from torch_to_nnef.tensor.quant import (
        fp_to_tract_q4_0_with_min_max_calibration,
        fp_to_tract_q8_0_with_min_max_calibration,
        fp_to_tract_q8_1_with_min_max_calibration,
    )

    quantize = {
        "Q40": fp_to_tract_q4_0_with_min_max_calibration,
        "Q80": fp_to_tract_q8_0_with_min_max_calibration,
        "Q81": fp_to_tract_q8_1_with_min_max_calibration,
    }[format_name]
    torch.manual_seed(0)
    model = (
        torch.nn.Linear(32, 4)
        if format_name == "Q40"
        else torch.nn.Embedding(8, 32)
    ).eval()
    inputs = (
        torch.randn(2, 32)
        if format_name == "Q40"
        else torch.tensor([[0, 7, 2]])
    )
    model.weight = torch.nn.Parameter(
        quantize(model.weight.detach()),
        requires_grad=False,
    )
    target = TractNNEF.latest()
    from torch_to_nnef.inference_target.tract import TractCheckTolerance

    target.check_io_tolerance = TractCheckTolerance.SUPER
    packed_weight = model.weight
    packed_before = packed_weight.u8_blob.clone()
    path = export_model_to_nnef(
        model,
        (inputs,),
        tmp_path / "packed.nnef.tgz",
        target,
        frontend=Frontend.TORCH_EXPORT,
    )
    check_tensor_in_nnef_archive(
        target,
        path,
        {
            "weight": {
                "dtype": getattr(DatBinHeader.TractCustomTypes, format_name)
            }
        },
    )
    assert torch.equal(packed_weight.u8_blob, packed_before)


def test_invalid_shape_rejected_by_host(tmp_path):
    import numpy as np

    length = torch.export.Dim("length", min=2, max=6)
    path = run_cases(
        tmp_path,
        DynamicReshape(),
        [(torch.randn(3, 3, 4),)],
        shapes=({0: length},),
    )
    np.savez(tmp_path / "bad.npz", input_0=np.ones((7, 3, 4), dtype=np.float32))
    from torch_to_nnef import validate_export_inputs
    from torch_to_nnef.exceptions import T2NErrorInvalidArgument

    with pytest.raises(T2NErrorInvalidArgument, match="constraint failed"):
        validate_export_inputs(path, (np.ones((7, 3, 4), dtype=np.float32),))


class LocalMutation(torch.nn.Module):
    def forward(self, x):
        y = x.clone()
        y.add_(2)
        return y.relu_()


class InputMutation(torch.nn.Module):
    def forward(self, x):
        return x.add_(1)


class StatefulAudio(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(2, 3, 3)

    def forward(self, chunk, history):
        signal = torch.cat((history, chunk), dim=-1)
        return self.conv(signal).tanh(), signal[:, :, -2:]


def test_local_mutation(tmp_path):
    run_cases(tmp_path, LocalMutation(), [(torch.randn(2, 4),)])


def test_input_mutation_rejected(tmp_path):
    from torch_to_nnef.exceptions import T2NErrorNotImplemented

    with pytest.raises(T2NErrorNotImplemented, match="USER_INPUT_MUTATION"):
        export_model_to_nnef(
            InputMutation(),
            (torch.randn(2, 4),),
            tmp_path / "mutation.nnef",
            TractNNEF.latest(),
            frontend=Frontend.TORCH_EXPORT,
        )


def test_stateful_audio(tmp_path):
    run_cases(
        tmp_path,
        StatefulAudio().eval(),
        [(torch.randn(1, 2, n), torch.randn(1, 2, 2)) for n in (4, 8, 2)],
        shapes=({2: torch.export.Dim("T", min=2, max=4096)}, None),
    )


def test_derived_shape_validation(tmp_path):
    from torch_to_nnef import validate_export_inputs
    from torch_to_nnef.exceptions import T2NErrorInvalidArgument

    path = run_cases(
        tmp_path,
        DynamicReshape(),
        [(torch.randn(6, 3, 4),)],
        shapes=({0: 2 * torch.export.Dim("half", min=2, max=6)},),
    )
    for value, message in [
        (torch.randn(5, 3, 4), "derived dimension"),
        (torch.randn(6, 3), "rank"),
        (torch.randn(6, 3, 4).double(), "dtype"),
        (torch.randn(6, 4, 4), "expected 3"),
    ]:
        with pytest.raises(T2NErrorInvalidArgument, match=message):
            validate_export_inputs(path, (value,))


def test_offloaded_linear(tmp_path, monkeypatch):
    import numpy as np

    from torch_to_nnef.tensor.offload import OffloadedTensor

    model = torch.nn.Linear(8, 4).eval()
    inputs = torch.randn(2, 8)
    expected = model(inputs).detach().numpy()
    model.weight = torch.nn.Parameter(
        OffloadedTensor.from_original_tensor(
            model.weight.detach(), "weight", offload_dir=tmp_path
        ),
        requires_grad=False,
    )
    target = TractNNEF.latest()
    # Skipping eager inference provides metadata only, not reference values.
    # Validate independently against the reference captured before offloading.
    target.check_io = False

    def forbid_reload(*args, **kwargs):
        raise AssertionError("capture/serialization must not reload weights")

    with monkeypatch.context() as patch:
        patch.setattr(OffloadedTensor, "reload", forbid_reload)
        path = export_model_to_nnef(
            model,
            (inputs,),
            tmp_path / "offload.nnef.tgz",
            target,
            frontend=Frontend.TORCH_EXPORT,
            skip_eager_forward=True,
        )
    np.savez(tmp_path / "in.npz", input_0=inputs.numpy())
    np.savez(tmp_path / "out.npz", output_0=expected)
    target.tract_cli.assert_io(
        path,
        tmp_path / "in.npz",
        tmp_path / "out.npz",
        check_tolerance=target.check_io_tolerance,
    )


class PairInput(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)

    def forward(self, pair):
        return self.linear(pair[0]) + pair[1]


def test_skip_eager_forward_nested_inputs(tmp_path):
    target = TractNNEF.latest()
    target.check_io = False  # no eager reference outputs to compare
    path = export_model_to_nnef(
        PairInput().eval(),
        ((torch.randn(2, 4), torch.randn(2, 4)),),
        tmp_path / "pair.nnef.tgz",
        target,
        frontend=Frontend.TORCH_EXPORT,
        skip_eager_forward=True,
    )
    assert path.exists()


class ScalarItemArithmetic(torch.nn.Module):
    def forward(self, x):
        return x * x[0].item()


def test_item_preserves_runtime_value(tmp_path):
    run_cases(
        tmp_path,
        ScalarItemArithmetic(),
        [(torch.tensor([2.0, 3.0]),), (torch.tensor([-4.0, 5.0]),)],
    )


class DeepResidualScalar(torch.nn.Module):
    def __init__(self, depth):
        super().__init__()
        self.depth = depth
        self.register_buffer("seed", torch.randn(8))

    def forward(self, x):
        value = self.seed
        for _ in range(self.depth):
            value = value + torch.tanh(value)
        size = value.argmax().item() + 1
        torch._check(size <= x.shape[1])
        return x * 2


def test_assertion_provenance_is_linear_in_depth():
    # Every residual block doubles the ancestor paths of the scalar. Per-path
    # provenance walks took ~30 s at depth 22; one ordered pass is instant.
    import time

    from torch_to_nnef.torch_graph.export_assertions import data_assertions

    program = torch.export.export(
        DeepResidualScalar(64), (torch.randn(2, 8),), strict=False
    )
    inputs = {
        node: "input_0"
        for node, spec in zip(
            program.graph.nodes,
            program.graph_signature.input_specs,
            strict=False,
        )
        if spec.kind.name == "USER_INPUT"
    }
    start = time.perf_counter()
    conditions, bindings, host_asserts = data_assertions(program, inputs)
    assert time.perf_counter() - start < 2.0
    # The scalar derives from a buffer, not input data: no host checks.
    assert conditions == []
    assert bindings == {}
    assert host_asserts == set()


@pytest.mark.parametrize("frontend", [Frontend.JIT, Frontend.TORCH_EXPORT])
@pytest.mark.parametrize("nonlinearity", ["relu", "tanh"])
@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize(
    "layers,bidirectional,bias", [(1, False, True), (2, True, False)]
)
def test_rnn_dynamic_state(
    tmp_path, nonlinearity, batch_first, layers, bidirectional, bias, frontend
):
    import tarfile

    model = torch.nn.RNN(
        3,
        4,
        num_layers=layers,
        nonlinearity=nonlinearity,
        batch_first=batch_first,
        bidirectional=bidirectional,
        bias=bias,
    ).eval()
    directions = 2 if bidirectional else 1
    cases = [
        (
            torch.randn((batch, time, 3) if batch_first else (time, batch, 3)),
            torch.randn(layers * directions, batch, 4),
        )
        for time, batch in ((5, 2), (1, 3), (9, 1))
    ]
    time = torch.export.Dim("time", min=1, max=20)
    batch = torch.export.Dim("batch", min=1, max=4)
    path = run_cases(
        tmp_path,
        model,
        cases,
        shapes=(
            (
                {0: batch, 1: time} if batch_first else {0: time, 1: batch},
                {1: batch},
            )
            if frontend == Frontend.TORCH_EXPORT
            else None
        ),
        axes=(
            {
                "input_0": {0: "B", 1: "T"}
                if batch_first
                else {0: "T", 1: "B"},
                "input_1": {1: "B"},
            }
            if frontend == Frontend.JIT
            else None
        ),
        frontend=frontend,
    )
    with tarfile.open(path) as archive:
        graph = archive.extractfile("graph.nnef").read().decode()
    assert f"rnn_{nonlinearity}" in graph
    assert "torch_to_nnef_export" not in graph


class GatedRecurrent(torch.nn.Module):
    def __init__(
        self, kind, layers, bidirectional, bias, batch_first, proj_size=0
    ):
        super().__init__()
        self.is_lstm = kind == "lstm"
        cls = torch.nn.LSTM if self.is_lstm else torch.nn.GRU
        self.recurrent = cls(
            3,
            4,
            num_layers=layers,
            bidirectional=bidirectional,
            bias=bias,
            batch_first=batch_first,
            dropout=0.3 if layers > 1 else 0,
            **({"proj_size": proj_size} if self.is_lstm else {}),
        )

    def forward(self, x, h=None, c=None):
        initial = None if h is None else ((h, c) if self.is_lstm else h)
        y, state = self.recurrent(x, initial)
        return (y, *state) if self.is_lstm else (y, state)


@pytest.mark.parametrize("frontend", [Frontend.JIT, Frontend.TORCH_EXPORT])
@pytest.mark.parametrize("kind", ["gru", "lstm"])
@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("explicit_state", [False, True])
@pytest.mark.parametrize(
    "layers,bidirectional,bias",
    [(1, False, True), (1, True, False), (2, False, False), (2, True, True)],
)
def test_gated_recurrent_dynamic_state(
    tmp_path,
    frontend,
    kind,
    batch_first,
    explicit_state,
    layers,
    bidirectional,
    bias,
):
    import tarfile

    if kind == "lstm":
        # the replayed cases include a batch of 1
        skip_if_torch_lstm_batch_one_broken()
    model = GatedRecurrent(
        kind, layers, bidirectional, bias, batch_first
    ).eval()
    count = (2 if kind == "lstm" else 1) if explicit_state else 0
    directions = 2 if bidirectional else 1
    cases = [
        (torch.randn((batch, time, 3) if batch_first else (time, batch, 3)),)
        + tuple(
            torch.randn(layers * directions, batch, 4) for _ in range(count)
        )
        for time, batch in ((5, 2), (1, 3), (9, 1))
    ]
    time = torch.export.Dim("time", min=1, max=20)
    batch = torch.export.Dim("batch", min=1, max=4)
    shape = {0: batch, 1: time} if batch_first else {0: time, 1: batch}
    axes = {"input_0": {0: "B", 1: "T"} if batch_first else {0: "T", 1: "B"}}
    axes.update({f"input_{i + 1}": {1: "B"} for i in range(count)})
    path = run_cases(
        tmp_path,
        model,
        cases,
        frontend=frontend,
        shapes=(shape, *({1: batch} for _ in range(count)))
        if frontend == Frontend.TORCH_EXPORT
        else None,
        axes=axes if frontend == Frontend.JIT else None,
    )
    with tarfile.open(path) as archive:
        graph = archive.extractfile("graph.nnef").read().decode()
    assert f"{kind}(" in graph
    assert "torch_to_nnef_export" not in graph


@pytest.mark.parametrize(
    "kind", ["rnn_relu", "rnn_tanh", "gru", "lstm", "lstm_projected"]
)
@pytest.mark.parametrize("batch_first", [False, True])
def test_recurrent_capture_metadata(kind, batch_first):
    from torch_to_nnef.torch_graph import export_rnn  # noqa: F401

    cls = {
        "gru": torch.nn.GRU,
        "lstm": torch.nn.LSTM,
        "lstm_projected": torch.nn.LSTM,
    }.get(kind, torch.nn.RNN)
    kwargs = (
        {"nonlinearity": kind.removeprefix("rnn_")}
        if cls is torch.nn.RNN
        else {}
    )
    if kind == "lstm_projected":
        kwargs["proj_size"] = 2
    model = cls(
        3,
        4,
        num_layers=2,
        bidirectional=True,
        batch_first=batch_first,
        **kwargs,
    ).eval()
    sequence = torch.randn((2, 5, 3) if batch_first else (5, 2, 3))
    state = torch.randn(4, 2, 2 if kind == "lstm_projected" else 4)
    hx = [state, torch.randn(4, 2, 4)] if kind.startswith("lstm") else state
    op_name = "lstm" if kind == "lstm_projected" else kind
    torch.library.opcheck(
        getattr(torch.ops.torch_to_nnef_export, op_name).default,
        (
            sequence,
            hx,
            list(model._flat_weights),
            True,
            2,
            0.0,
            False,
            True,
            batch_first,
        ),
        test_utils=("test_schema", "test_faketensor"),
    )


class BufferNamedLikeOutput(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("b", torch.ones(3))

    def forward(self, x):
        return x * 2, self.b


def test_buffer_named_like_an_output(tmp_path):
    path = export_model_to_nnef(
        BufferNamedLikeOutput().eval(),
        (torch.randn(3),),
        tmp_path / "model.nnef.tgz",
        TractNNEF.latest(),
        input_names=["x"],
        output_names=["a", "b"],
        frontend=Frontend.TORCH_EXPORT,
    )
    assert path.exists()


class LearnedState(torch.nn.Module):
    """Recurrent layer whose initial state is a trained parameter."""

    def __init__(self, cls, **kwargs):
        super().__init__()
        self.rnn = cls(3, 4, **kwargs)
        directions = 2 if kwargs.get("bidirectional") else 1
        layers = kwargs.get("num_layers", 1)
        hidden = kwargs.get("proj_size") or 4
        self.h0 = torch.nn.Parameter(
            torch.randn(layers * directions, 2, hidden)
        )
        if cls is torch.nn.LSTM:
            self.c0 = torch.nn.Parameter(torch.randn(layers * directions, 2, 4))

    def forward(self, x):
        if isinstance(self.rnn, torch.nn.LSTM):
            return self.rnn(x, (self.h0, self.c0))[0]
        return self.rnn(x, self.h0)[0]


@pytest.mark.parametrize(
    "cls,kwargs",
    [
        (torch.nn.RNN, {}),
        (torch.nn.GRU, {}),
        (torch.nn.LSTM, {}),
        (torch.nn.GRU, {"num_layers": 2, "bidirectional": True}),
        (
            torch.nn.LSTM,
            {"num_layers": 2, "bidirectional": True, "proj_size": 2},
        ),
    ],
    ids=["rnn", "gru", "lstm", "gru_bidi_2l", "lstm_bidi_proj"],
)
def test_recurrent_bridge_learned_initial_state(tmp_path, cls, kwargs):
    # A parameter passed directly as `hx` is a constant, not a graph input.
    run_cases(
        tmp_path,
        LearnedState(cls, **kwargs).eval(),
        [(torch.randn(5, 2, 3),)],
    )


@pytest.mark.parametrize("cls", [torch.nn.RNN, torch.nn.GRU, torch.nn.LSTM])
def test_recurrent_bridge_skips_packed_sequences(cls):
    # Packed overloads also take 9 arguments, and packed LSTM state is a
    # tuple. They must keep the native call instead of the dense bridge.
    from torch_to_nnef.torch_graph.export_rnn import PreserveRNN

    model = cls(3, 4, batch_first=True, bidirectional=True).eval()
    packed = torch.nn.utils.rnn.pack_padded_sequence(
        torch.randn(2, 5, 3), torch.tensor([5, 3]), batch_first=True
    )
    expected, _ = model(packed)
    with PreserveRNN():
        actual, _ = model(packed)
    torch.testing.assert_close(actual.data, expected.data)


@pytest.mark.parametrize("frontend", [Frontend.JIT, Frontend.TORCH_EXPORT])
@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("explicit_state", [False, True])
@pytest.mark.parametrize(
    "layers,bidirectional,bias",
    [(1, False, True), (1, True, False), (2, False, False), (2, True, True)],
)
@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_projected_lstm_dynamic_replay(
    tmp_path,
    target,
    frontend,
    batch_first,
    explicit_state,
    layers,
    bidirectional,
    bias,
):
    import tarfile

    model = GatedRecurrent(
        "lstm", layers, bidirectional, bias, batch_first, proj_size=2
    ).eval()
    directions = 2 if bidirectional else 1
    cases = []
    for time, batch in ((5, 2), (1, 3), (9, 1)):
        args = (
            torch.randn((batch, time, 3) if batch_first else (time, batch, 3)),
        )
        if explicit_state:
            args += (
                torch.randn(layers * directions, batch, 2),
                torch.randn(layers * directions, batch, 4),
            )
        cases.append(args)
    time = torch.export.Dim("time", min=1, max=20)
    batch = torch.export.Dim("batch", min=1, max=4)
    shape = {0: batch, 1: time} if batch_first else {0: time, 1: batch}
    count = 2 if explicit_state else 0
    axes = {"input_0": {0: "B", 1: "T"} if batch_first else {0: "T", 1: "B"}}
    axes.update({f"input_{i + 1}": {1: "B"} for i in range(count)})
    path = run_cases(
        tmp_path,
        model,
        cases,
        frontend=frontend,
        target=target,
        shapes=(shape, *({1: batch} for _ in range(count)))
        if frontend == Frontend.TORCH_EXPORT
        else None,
        axes=axes if frontend == Frontend.JIT else None,
    )
    with tarfile.open(path) as archive:
        graph = archive.extractfile("graph.nnef").read().decode()
    assert "lstm_with_projection(" in graph
    assert "torch_to_nnef_export" not in graph


class PaddingAttention(torch.nn.Module):
    def forward(self, query, key, value, mask):
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask
        )


@pytest.mark.parametrize("frontend", [Frontend.JIT, Frontend.TORCH_EXPORT])
def test_dynamic_attention_mask_query_broadcast(tmp_path, frontend):
    export = frontend == Frontend.TORCH_EXPORT
    time = torch.export.Dim("T", min=2, max=20)
    run_cases(
        tmp_path,
        PaddingAttention(),
        [
            (
                *[torch.randn(2, 2, t, 4) for _ in range(3)],
                torch.randn(2, 2, 1, t),
            )
            for t in (5, 2, 9)
        ],
        frontend=frontend,
        shapes=({2: time}, {2: time}, {2: time}, {3: time}) if export else None,
        axes=None
        if export
        else {
            "input_0": {2: "T"},
            "input_1": {2: "T"},
            "input_2": {2: "T"},
            "input_3": {3: "T"},
        },
    )


class SliceAlias(torch.nn.Module):
    def forward(self, x):
        base = x.clone()
        view = base[:, :2]
        view.add_(3)
        identity = base[:, :]
        assert identity is not base
        return base, view, identity


def test_dynamic_slice_aliases(tmp_path):
    run_cases(
        tmp_path,
        SliceAlias(),
        [(torch.randn(2, t),) for t in (4, 3, 7)],
        shapes=({1: torch.export.Dim("T", min=3, max=10)},),
    )


class ShapeBranch(torch.nn.Module):
    def forward(self, x):
        return x + 1 if x.shape[1] > 4 else x - 1


def test_capture_retry_does_not_narrow_contract(tmp_path):
    from torch_to_nnef.exceptions import T2NErrorNotImplemented

    with pytest.raises(T2NErrorNotImplemented, match="Constraints violated"):
        export_model_to_nnef(
            ShapeBranch(),
            (torch.randn(2, 6),),
            tmp_path / "branch.nnef.tgz",
            TractNNEF.latest(),
            frontend=Frontend.TORCH_EXPORT,
            export_dynamic_shapes=({1: torch.export.Dim("T", min=2, max=10)},),
        )


@pytest.mark.parametrize("bias", [False, True])
def test_projected_lstm_static_export(tmp_path, bias):
    model = GatedRecurrent("lstm", 2, True, bias, True, proj_size=2).eval()
    run_cases(
        tmp_path, model, [(torch.randn(2, 5, 3),), (torch.randn(2, 5, 3),)]
    )


class TrainedLayerNorm(torch.nn.Module):
    def __init__(self, cudnn_enabled):
        super().__init__()
        self.cudnn_enabled = cudnn_enabled
        self.register_buffer("weight", torch.tensor([0.2, -0.5, 1.5, 2.0]))
        self.register_buffer("bias", torch.tensor([0.1, 0.3, -0.2, 0.7]))

    def forward(self, x):
        return torch.layer_norm(
            x, [4], self.weight, self.bias, 1e-5, self.cudnn_enabled
        )


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize("cudnn_enabled", [False, True])
def test_trained_layer_norm_backend_flag(
    tmp_path, frontend, target, cudnn_enabled
):
    run_cases(
        tmp_path,
        TrainedLayerNorm(cudnn_enabled),
        [(torch.randn(n, 4),) for n in (3, 2, 7)],
        frontend=frontend,
        target=target,
        axes={"input_0": {0: "B"}} if frontend == Frontend.JIT else None,
        shapes=({0: torch.export.Dim("B", min=2, max=8)},)
        if frontend == Frontend.TORCH_EXPORT
        else None,
    )


class TypedOnes(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype

    def forward(self, x):
        ones = torch.ones((x.shape[0], 3), dtype=self.dtype)
        return (
            torch.logical_and(ones, x > 0) if self.dtype == torch.bool else ones
        )


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize("dtype", [torch.bool, torch.int64, torch.float64])
def test_dynamic_ones_dtype(tmp_path, frontend, target, dtype):
    run_cases(
        tmp_path,
        TypedOnes(dtype),
        [(torch.randn(n, 3),) for n in (3, 2, 7)],
        frontend=frontend,
        target=target,
        axes={"input_0": {0: "B"}} if frontend == Frontend.JIT else None,
        shapes=({0: torch.export.Dim("B", min=2, max=8)},)
        if frontend == Frontend.TORCH_EXPORT
        else None,
    )


def test_dynamic_dimensions_require_tract(tmp_path):
    from torch_to_nnef import KhronosNNEF
    from torch_to_nnef.exceptions import T2NErrorInvalidArgument

    model = torch.nn.Linear(4, 3).eval()
    with pytest.raises(T2NErrorInvalidArgument, match="require a TractNNEF"):
        export_model_to_nnef(
            model,
            (torch.randn(2, 4),),
            tmp_path / "dynamic.nnef.tgz",
            KhronosNNEF.latest(),
            frontend=Frontend.TORCH_EXPORT,
            export_dynamic_shapes=({0: torch.export.Dim("B", max=8)},),
        )
    # A static capture stays portable to Khronos NNEF.
    export_model_to_nnef(
        model,
        (torch.randn(2, 4),),
        tmp_path / "static.nnef.tgz",
        KhronosNNEF.latest(),
        frontend=Frontend.TORCH_EXPORT,
    )


@pytest.mark.parametrize("norm", ["group", "batch", "layer"])
def test_indexed_module_names_stay_valid_identifiers(tmp_path, norm):
    # Sequential parameter paths start with a digit ("1.bias"); identifiers
    # derived from them by shared emitters must remain valid NNEF.
    layer = {
        "group": torch.nn.GroupNorm(2, 8),
        "batch": torch.nn.BatchNorm1d(8),
        "layer": torch.nn.LayerNorm(18),
    }[norm]
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.uniform_(0.5, 1.5)
    model = torch.nn.Sequential(torch.nn.Conv1d(4, 8, 3), layer).eval()
    run_cases(tmp_path, model, [(torch.randn(1, 4, 20),)])
