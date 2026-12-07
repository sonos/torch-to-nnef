"""Quantile interpolation, quantile-vector layout, and runtime dimensions."""

import pytest
import torch

from tests.proptest.comparator import assert_outputs_close_nan_aware
from tests.test_symbolic_window_ops import _check_dynamic
from torch_to_nnef import TractNNEF


class Quantile(torch.nn.Module):
    def __init__(self, mode="linear", dim=None, keepdim=False, literal=False):
        super().__init__()
        self.mode, self.dim, self.keepdim, self.literal = (
            mode,
            dim,
            keepdim,
            literal,
        )

    def forward(self, x, q):
        return torch.quantile(
            x,
            0.3 if self.literal else q,
            dim=self.dim,
            keepdim=self.keepdim,
            interpolation=self.mode,
        )


@pytest.mark.parametrize(
    "mode", ["linear", "lower", "higher", "nearest", "midpoint"]
)
@pytest.mark.parametrize("dim", [None, 0, 1, -1])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("vector", [False, True])
def test_quantile(mode, dim, keepdim, dtype, vector):
    x = torch.arange(24, dtype=dtype).reshape(2, 3, 4).flip([0, 1, 2])
    q = torch.tensor(
        [0.0, 0.25, 0.5, 0.75, 1.0] if vector else 0.3, dtype=dtype
    )
    assert_outputs_close_nan_aware(
        Quantile(mode, dim, keepdim), (x, q), TractNNEF.latest()
    )


@pytest.mark.parametrize(
    "mode", ["linear", "lower", "higher", "nearest", "midpoint"]
)
@pytest.mark.parametrize("q_values", [[0.0, 0.5, 1.0], []])
def test_quantile_scalar(mode, q_values):
    assert_outputs_close_nan_aware(
        Quantile(mode, dim=0, keepdim=True),
        (torch.tensor(3.0), torch.tensor(q_values)),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize(
    "mode", ["linear", "lower", "higher", "nearest", "midpoint"]
)
def test_quantile_nonfinite(mode):
    x = torch.tensor(
        [
            [float("-inf"), 0.0, 1.0, float("inf")],
            [1.0, 2.0, float("nan"), 4.0],
            [float("inf"), float("inf"), float("inf"), float("inf")],
        ]
    )
    q = torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0])
    assert_outputs_close_nan_aware(
        Quantile(mode, dim=-1), (x, q), TractNNEF.latest()
    )


@pytest.mark.parametrize("dim", [None, 0, -1])
def test_quantile_python_q(dim):
    class LiteralQuantile(torch.nn.Module):
        def forward(self, x):
            return torch.quantile(x, 0.3, dim=dim)

    assert_outputs_close_nan_aware(
        LiteralQuantile(),
        (torch.arange(12.0, dtype=torch.float64).reshape(3, 4),),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize(
    "mode", ["linear", "lower", "higher", "nearest", "midpoint"]
)
@pytest.mark.parametrize("dim", [None, 0, -1])
@pytest.mark.parametrize("keepdim", [False, True])
def test_quantile_dynamic(tmp_path, mode, dim, keepdim):
    cases = [
        (
            torch.arange(b * n, dtype=torch.float32).reshape(b, n).flip(1),
            torch.linspace(0, 1, q),
        )
        for b, n, q in [(2, 3, 3), (3, 4, 1), (1, 5, 0), (2, 2, 5)]
    ]
    _check_dynamic(
        tmp_path,
        Quantile(mode, dim, keepdim),
        cases,
        {"input_0": {0: "B", 1: "N"}, "input_1": {0: "Q"}},
        TractNNEF.latest(),
    )


def test_quantile_empty_q_trace(tmp_path):
    cases = [
        (torch.arange(6.0).reshape(2, 3), torch.empty(0)),
        (torch.arange(12.0).reshape(3, 4), torch.tensor([0.25, 0.5, 0.75])),
    ]
    _check_dynamic(
        tmp_path,
        Quantile(dim=0, keepdim=True),
        cases,
        {"input_0": {0: "B", 1: "N"}, "input_1": {0: "Q"}},
        TractNNEF.latest(),
    )
