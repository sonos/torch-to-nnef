"""Check module boundaries survive torch.export and graph decomposition."""

import pytest
import torch

from tests.utils import check_model_io_test, expect_tract_op
from torch_to_nnef import Frontend, TractNNEF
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


def test_new_extractor_uses_one_registration(monkeypatch):
    from torch_to_nnef.op.custom_extractors import ModuleInfoExtractor
    from torch_to_nnef.op.custom_extractors.lrn import (
        LocalResponseNormExtractor,
    )

    class ChannelNorm(torch.nn.LocalResponseNorm):
        pass

    # Scope the test-only registration to this test.
    monkeypatch.setattr(
        type(ModuleInfoExtractor),
        "REGISTRY",
        ModuleInfoExtractor.get_registry(),
    )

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
