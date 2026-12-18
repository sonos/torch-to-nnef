import tarfile

import pytest
import torch

from tests.utils import check_model_io_test
from torch_to_nnef.inference_target import TractNNEF


def _check(model, inputs, op, version=None):
    def inspect_graph(_, path):
        with tarfile.open(path) as archive:
            graph = archive.extractfile("graph.nnef").read().decode()
        assert f" = {op}(" in graph

    target = TractNNEF.latest() if version is None else TractNNEF(version)
    check_model_io_test(
        model, inputs, target, callback_post_export=inspect_graph
    )


@pytest.mark.parametrize(
    ("model", "op"),
    [
        (torch.nn.GELU(), "gelu_exact"),
        (torch.nn.GELU(approximate="tanh"), "gelu_approx"),
        (torch.nn.SiLU(), "silu"),
        (lambda x: x.pow(3), "pow_const"),
    ],
)
def test_pointwise(model, op):
    _check(model, (torch.randn(3, 8),), "tract_core_" + op)


@pytest.mark.skipif(
    not hasattr(torch.library, "custom_op"),
    reason="requires torch.library.custom_op",
)
@pytest.mark.parametrize(
    ("version", "dtype", "expected"),
    [
        ("0.23.12", torch.bfloat16, "tract_core_clamped_swiglu"),
        ("0.23.9", torch.float32, "tract_core_clamped_swiglu"),
        ("0.23.8", torch.float32, "clamped_swiglu"),
    ],
)
def test_clamped_swiglu(version, dtype, expected):
    @torch.library.custom_op("t2n_extra::clamped_swiglu", mutates_args=())
    def activation(
        gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float
    ) -> torch.Tensor:
        g = gate.float().clamp(max=limit)
        return (
            (up.float().clamp(-limit, limit) + 1) * g * torch.sigmoid(alpha * g)
        )

    _check(
        lambda g, u: activation(g, u, 1.702, 7.0),
        (
            torch.tensor(
                [[-40.0, -20.0, -7.0, -1.0, 0.0, 1.0, 7.0, 20.0]], dtype=dtype
            ),
            torch.tensor(
                [[10.0, -10.0, 7.0, -7.0, 0.0, 2.0, -2.0, 9.0]], dtype=dtype
            ),
        ),
        expected,
        version,
    )


@pytest.mark.parametrize(
    "version,op",
    [
        ("0.22.1", "tract_gelu"),
        ("0.23.9", "tract_gelu"),
        ("0.23.10", "tract_core_gelu_exact"),
    ],
)
def test_exact_gelu_version_gate(version, op):
    _check(torch.nn.GELU(), (torch.randn(2, 3),), op, version)


def test_tensor_exponent():
    _check(torch.pow, (torch.rand(2, 3), torch.rand(2, 3)), "pow")
