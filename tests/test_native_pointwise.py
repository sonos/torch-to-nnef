import pytest
import torch

from tests.utils import check_native_tract_op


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
    check_native_tract_op(model, (torch.randn(3, 8),), "tract_core_" + op)


@pytest.mark.skipif(
    not hasattr(torch.library, "custom_op"),
    reason="requires torch.library.custom_op",
)
@pytest.mark.parametrize(
    ("version", "expected"),
    [("0.23.9", "tract_core_clamped_swiglu"), ("0.23.8", "clamped_swiglu")],
)
def test_clamped_swiglu(version, expected):
    @torch.library.custom_op("t2n_extra::clamped_swiglu", mutates_args=())
    def activation(
        gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float
    ) -> torch.Tensor:
        g = gate.clamp(max=limit)
        return (up.clamp(-limit, limit) + 1) * g * torch.sigmoid(alpha * g)

    check_native_tract_op(
        lambda g, u: activation(g, u, 1.702, 7.0),
        (
            torch.tensor([[-40.0, -20.0, -7.0, -1.0, 0.0, 1.0, 7.0, 20.0]]),
            torch.tensor([[10.0, -10.0, 7.0, -7.0, 0.0, 2.0, -2.0, 9.0]]),
        ),
        expected,
        version,
    )


def test_old_gelu_fragment():
    check_native_tract_op(
        torch.nn.GELU(), (torch.randn(2, 3),), "tract_gelu", "0.22.1"
    )


def test_tensor_exponent():
    check_native_tract_op(
        torch.pow, (torch.rand(2, 3), torch.rand(2, 3)), "pow"
    )
