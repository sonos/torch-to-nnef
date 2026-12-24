"""Check module boundaries survive torch.export and graph decomposition."""

import subprocess

import numpy as np
import pytest
import torch

from tests.utils import check_model_io_test, expect_tract_op
from torch_to_nnef import Frontend, TractNNEF, export_model_to_nnef
from torch_to_nnef.utils import torch_version

pytestmark = pytest.mark.skipif(
    torch_version() < "2.6.0", reason="torch.export requires torch 2.6+"
)


def _check_calls(model, args, op, count=1, target=None, replay_inputs=()):
    check_model_io_test(
        model,
        args,
        target or TractNNEF.latest(),
        callback_post_export=expect_tract_op(op, count),
        frontend=Frontend.TORCH_EXPORT,
        replay_inputs=replay_inputs,
    )


@pytest.mark.parametrize("size,op", [(3, "tract_onnx_lrn"), (4, "channel_lrn")])
def test_root(size, op):
    _check_calls(torch.nn.LocalResponseNorm(size), (torch.randn(2, 5, 4),), op)


def test_same_module_twice():
    class Twice(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LocalResponseNorm(3, alpha=0.4)

        def forward(self, x):
            return self.norm(x) + self.norm(x + 1)

    _check_calls(Twice(), (torch.randn(2, 5, 3),), "tract_onnx_lrn", 2)


def test_functional_unchanged():
    _check_calls(
        lambda x: torch.nn.functional.local_response_norm(x, 3),
        (torch.randn(2, 5, 4),),
        "tract_onnx_lrn",
        0,
    )


def test_dynamic_batch():
    target = TractNNEF.latest().with_dynamic_axes({"input_0": {0: "B"}})
    _check_calls(
        torch.nn.Sequential(torch.nn.LocalResponseNorm(3)),
        (torch.randn(2, 5, 4),),
        "tract_onnx_lrn",
        target=target,
        replay_inputs=[(torch.randn(3, 5, 4),)],
    )


@pytest.mark.parametrize("both", [True, False])
def test_multiple_outputs(both):
    from tests.test_mamba2 import Mamba2Core, _mamba2_args

    class Sequence(Mamba2Core):
        def forward(self, x, b, c, log_decay, state):
            y, final = self.core(x, b, c, log_decay, state)
            return (final, y) if both else final

    _check_calls(
        Sequence(), _mamba2_args(), "tract_transformers_mamba2_recurrent"
    )


@pytest.fixture
def isolated_registry(monkeypatch):
    from torch_to_nnef.op.custom_extractors import ModuleInfoExtractor

    monkeypatch.setattr(
        type(ModuleInfoExtractor),
        "REGISTRY",
        ModuleInfoExtractor.get_registry(),
    )


@pytest.mark.usefixtures("isolated_registry")
def test_new_extractor_uses_one_registration():
    from torch_to_nnef.op.custom_extractors.lrn import (
        LocalResponseNormExtractor,
    )

    class ChannelNorm(torch.nn.LocalResponseNorm):
        pass

    class ChannelExtractor(LocalResponseNormExtractor):
        MODULE_CLASS = ChannelNorm

    for frontend in (Frontend.JIT, Frontend.TORCH_EXPORT):
        check_model_io_test(
            ChannelNorm(3),
            (torch.randn(2, 5, 4),),
            TractNNEF.latest(),
            callback_post_export=expect_tract_op("tract_onnx_lrn", 1),
            frontend=frontend,
        )


def test_hook_result_is_preserved():
    model = torch.nn.LocalResponseNorm(3)
    model.register_forward_hook(lambda _, args, out: out + 1)
    _check_calls(model, (torch.randn(2, 5, 4),), "tract_onnx_lrn", 0)


@pytest.mark.parametrize("version,count", [("0.23.10", 0), ("0.23.11", 1)])
def test_mamba_target(version, count):
    from tests.test_mamba2 import Mamba2Core, _mamba2_args

    _check_calls(
        Mamba2Core(),
        _mamba2_args(),
        "tract_transformers_mamba2_recurrent",
        count,
        TractNNEF(version),
    )


@pytest.mark.parametrize("version,count", [("0.23.10", 0), ("0.23.11", 1)])
def test_conv_parameter_and_buffer(version, count):
    from tests.test_mamba2 import BiasedConv, _conv_args

    model = BiasedConv()
    bias = model.bias.detach()
    del model.bias
    model.register_buffer("bias", bias)
    _check_calls(
        model,
        _conv_args(),
        "tract_transformers_causal_conv1d_update",
        count,
        TractNNEF(version),
    )


def test_shared_intermediate():
    class Shared(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LocalResponseNorm(3)

        def forward(self, x):
            shared = x.sin()
            return self.norm(shared), shared + 1

    _check_calls(Shared(), (torch.randn(2, 5, 4),), "tract_onnx_lrn")


@pytest.mark.parametrize("version,count", [("0.23.6", 0), ("0.23.7", 1)])
def test_unbiased_conv_target(version, count):
    from tests.test_mamba2 import _conv_args
    from torch_to_nnef.op.custom_extractors import CausalConvUpdateReified

    _check_calls(
        CausalConvUpdateReified(),
        (*_conv_args(), torch.randn(6, 4)),
        "tract_transformers_causal_conv1d_update",
        count,
        TractNNEF(version),
    )


@pytest.mark.parametrize(
    "version,enabled,count",
    [("0.23.6", True, 0), ("0.23.7", True, 1), ("0.23.12", False, 0)],
)
def test_gdn_target(version, enabled, count):
    from torch_to_nnef.op.custom_extractors import GatedDeltaNetRecurrentReified

    q, k, v = (torch.randn(1, 3, 2, 8) for _ in range(3))
    decay = -torch.rand(1, 3, 2)
    beta = torch.rand(1, 3, 2)
    state = torch.randn(1, 2, 8, 8)
    _check_calls(
        GatedDeltaNetRecurrentReified(),
        (q, k, v, decay, beta, state),
        "tract_transformers_gdn_recurrent",
        count,
        TractNNEF(version, native_gated_delta_op=enabled),
    )


@pytest.mark.usefixtures("isolated_registry")
def test_nested_extractor_prefers_outer_module():
    from torch_to_nnef.op.custom_extractors.lrn import (
        LocalResponseNormExtractor,
    )

    class Outer(torch.nn.LocalResponseNorm):
        def __init__(self):
            super().__init__(3)
            self.inner = torch.nn.LocalResponseNorm(3)

        def forward(self, x):
            return self.inner(x)

    invoked = []

    class OuterExtractor(LocalResponseNormExtractor):
        MODULE_CLASS = Outer

        def make_op(self, module, *args, **kwargs):
            invoked.append(type(module))
            return super().make_op(module, *args, **kwargs)

    _check_calls(Outer(), (torch.randn(2, 5, 4),), "tract_onnx_lrn")
    assert invoked == [Outer]


@pytest.mark.usefixtures("isolated_registry")
def test_tuple_input_keeps_aten_graph():
    from torch_to_nnef.op.custom_extractors.lrn import (
        LocalResponseNormExtractor,
    )

    class StatefulNorm(torch.nn.LocalResponseNorm):
        def forward(self, pair):
            return super().forward(pair[0] + pair[1])

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = StatefulNorm(3)

        def forward(self, x, state):
            return self.norm((x, state))

    class TupleExtractor(LocalResponseNormExtractor):
        MODULE_CLASS = StatefulNorm

    args = (torch.randn(2, 5, 4), torch.randn(2, 5, 4))
    _check_calls(Model(), args, "tract_onnx_lrn", 0)


def test_instance_forward_override():
    norm = torch.nn.LocalResponseNorm(3)
    original = norm.forward
    norm.forward = lambda x: original(x) * 2
    _check_calls(norm, (torch.randn(2, 5, 4),), "tract_onnx_lrn", 0)


@pytest.mark.parametrize("before", [False, True])
def test_global_hook(before):
    norm = torch.nn.LocalResponseNorm(3)
    hooks = torch.nn.modules.module

    def change_input(module, args):
        if isinstance(module, torch.nn.LocalResponseNorm):
            return (args[0] * 2,)
        return None

    def change_output(module, args, output):
        if isinstance(module, torch.nn.LocalResponseNorm):
            return output * 2
        return None

    handle = (
        hooks.register_module_forward_pre_hook(change_input)
        if before
        else hooks.register_module_forward_hook(change_output)
    )
    with handle:
        _check_calls(norm, (torch.randn(2, 5, 4),), "tract_onnx_lrn", 0)


@pytest.mark.parametrize("mode", ["consumer", "chain", "input"])
def test_dead_branch(mode):
    class Branch(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LocalResponseNorm(3)

        def forward(self, x):
            if mode == "consumer":
                self.norm(x).sin()
            elif mode == "chain":
                self.norm(self.norm(x))
            else:
                self.norm(x.sin())
            return x + 1

    _check_calls(Branch(), (torch.randn(2, 5, 4),), "tract_onnx_lrn", 0)


def test_class_forward_override(monkeypatch):
    cls = torch.nn.LocalResponseNorm
    original = cls.forward
    monkeypatch.setattr(cls, "forward", lambda self, x: original(self, x) * 2)
    _check_calls(cls(3), (torch.randn(2, 5, 4),), "tract_onnx_lrn", 0)


def test_temporary_module_settings():
    class Varying(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LocalResponseNorm(3, alpha=0.2)

        def forward(self, x):
            first = self.norm(x)
            self.norm.alpha = 1.5
            second = self.norm(x)
            self.norm.alpha = 0.2
            return first + second

    model = Varying()
    _check_calls(model, (torch.randn(2, 5, 4),), "tract_onnx_lrn", 0)
    assert not model.norm._forward_pre_hooks


def _gdn_inputs(width, dtype, state_dtype):
    gen = torch.Generator().manual_seed(42)
    return (
        torch.randn(1, 3, 2, 8, generator=gen).to(dtype),
        torch.randn(1, 3, 2, 8, generator=gen).to(dtype),
        torch.randn(1, 3, 2, width, generator=gen).to(dtype),
        -torch.rand(1, 3, 2, generator=gen),
        torch.rand(1, 3, 2, generator=gen).to(dtype),
        torch.randn(1, 2, 8, width, generator=gen).to(state_dtype),
    )


def test_rectangular_gdn_keeps_aten():
    from torch_to_nnef.op.custom_extractors import GatedDeltaNetRecurrentReified

    _check_calls(
        GatedDeltaNetRecurrentReified(),
        _gdn_inputs(4, torch.float32, torch.float32),
        "tract_transformers_gdn_recurrent",
        0,
    )


@pytest.mark.parametrize("state_dtype", [torch.float16, torch.float32])
def test_mixed_gdn_output_contract(tmp_path, state_dtype):
    from torch_to_nnef.op.custom_extractors import GatedDeltaNetRecurrentReified

    model = GatedDeltaNetRecurrentReified().eval()
    args = _gdn_inputs(8, torch.float16, state_dtype)
    # The CLI picks its tolerance from the f32 state alone. Check the actual
    # outputs below with a tolerance that accounts for half-precision Q/K.
    target = TractNNEF(TractNNEF.latest_version(), check_io=False)
    names = ["q", "k", "v", "decay", "beta", "initial"]
    path = export_model_to_nnef(
        model,
        args,
        tmp_path / "model.nnef.tar",
        target,
        input_names=names,
        output_names=["core", "state"],
        frontend=Frontend.TORCH_EXPORT,
    )
    expect_tract_op("tract_transformers_gdn_recurrent", 0)(target, path)
    src, dst = tmp_path / "in.npz", tmp_path / "out.npz"
    np.savez(src, **{n: t.numpy() for n, t in zip(names, args, strict=True)})
    subprocess.run(
        target.tract_cli.run_save_outputs_cmd_str(path, src, dst), check=True
    )
    with np.load(dst) as outputs:
        assert outputs["core"].dtype == np.float16
        assert outputs["state"].dtype == np.float32
        for key, expected in zip(("core", "state"), model(*args), strict=True):
            np.testing.assert_allclose(
                outputs[key], expected.numpy(), atol=1e-3, rtol=2e-3
            )


@pytest.mark.parametrize("index", [1, 2, 3], ids=["b", "c", "log_decay"])
def test_mamba_broadcast_keeps_aten(index):
    from tests.test_mamba2 import Mamba2Core, _mamba2_args

    args = list(_mamba2_args())
    args[index] = args[index][..., :1].contiguous()
    _check_calls(
        Mamba2Core(), tuple(args), "tract_transformers_mamba2_recurrent", 0
    )


@pytest.mark.parametrize("weight,bias", [((1, 4), 6), ((6, 1), 6), ((6, 4), 1)])
def test_conv_broadcast_keeps_aten(weight, bias):
    from tests.test_mamba2 import _conv_args
    from torch_to_nnef.op.custom_extractors import CausalConvUpdateReified

    _check_calls(
        CausalConvUpdateReified(),
        (*_conv_args(), torch.randn(weight), torch.randn(bias)),
        "tract_transformers_causal_conv1d_update",
        0,
    )


def test_mixed_call_signatures():
    class Mixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LocalResponseNorm(3)

        def forward(self, x):
            return self.norm(x) + self.norm(input=x + 1)

    _check_calls(Mixed(), (torch.randn(2, 5, 4),), "tract_onnx_lrn", 0)


def test_model_assertion_is_not_retried(monkeypatch):
    from torch_to_nnef.torch_graph.export_capture import capture_program

    calls = []

    def fail(*args, **kwargs):
        calls.append(kwargs["preserve_module_call_signature"])
        raise AssertionError("model assertion")

    monkeypatch.setattr(torch.export, "export", fail)
    with pytest.raises(AssertionError, match="model assertion"):
        capture_program(torch.nn.Identity(), (), None, ("norm",))
    assert calls == [("norm",)]


@pytest.mark.usefixtures("isolated_registry")
def test_jit_only_extractor_does_not_opt_in():
    from torch_to_nnef.op.custom_extractors import ModuleInfoExtractor

    class Legacy(torch.nn.Module):
        def forward(self, x):
            return x.sin()

    class LegacyExtractor(ModuleInfoExtractor):
        MODULE_CLASS = Legacy

        def make_op(self, *args, **kwargs):
            raise AssertionError("JIT-only extractor used by torch.export")

    assert Legacy not in ModuleInfoExtractor.export_registry()
    _check_calls(Legacy(), (torch.randn(2, 3),), "sin")


@pytest.mark.usefixtures("isolated_registry")
@pytest.mark.parametrize("frontend", [Frontend.JIT, Frontend.TORCH_EXPORT])
def test_same_class_name_preserves_emitter(frontend):
    from torch_to_nnef.op.custom_extractors import LocalResponseNormExtractor

    first = type("ChannelNorm", (torch.nn.LocalResponseNorm,), {})
    second = type("ChannelNorm", (torch.nn.LocalResponseNorm,), {})

    class FirstExtractor(LocalResponseNormExtractor):
        MODULE_CLASS = first

    class SecondExtractor(LocalResponseNormExtractor):
        MODULE_CLASS = second

        def convert_to_nnef(self, *args, **kwargs):
            raise AssertionError("Re-selected the emitter by class name")

    check_model_io_test(
        first(3),
        (torch.randn(2, 5, 4),),
        TractNNEF.latest(),
        callback_post_export=expect_tract_op("tract_onnx_lrn", 1),
        frontend=frontend,
    )


@pytest.mark.usefixtures("isolated_registry")
def test_custom_module_without_constants():
    from torch_to_nnef.op.custom_extractors import LocalResponseNormExtractor

    class Norm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.size, self.alpha, self.beta, self.k = 3, 0.2, 0.75, 1.0

        def forward(self, x):
            return torch.nn.functional.local_response_norm(
                x, self.size, self.alpha, self.beta, self.k
            )

    class NormExtractor(LocalResponseNormExtractor):
        MODULE_CLASS = Norm

    class Varying(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = Norm()

        def forward(self, x):
            self.norm.alpha = 0.2
            y = self.norm(x)
            self.norm.alpha = 1.5
            return y + self.norm(x)

    x = torch.randn(2, 5, 4)
    _check_calls(Norm(), (x,), "tract_onnx_lrn")
    _check_calls(Varying(), (x,), "tract_onnx_lrn", 0)
