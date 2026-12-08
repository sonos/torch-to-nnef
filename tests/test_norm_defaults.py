"""Global, scalar, and dtype-specific vector norm schemas."""

import pytest
import torch

from tests.proptest.comparator import assert_outputs_close_nan_aware
from tests.test_symbolic_window_ops import _check_dynamic
from torch_to_nnef import TractNNEF


class Norm(torch.nn.Module):
    def __init__(
        self, mode="public", p=2, dims=None, keepdim=False, dtype=None
    ):
        super().__init__()
        self.mode, self.p, self.dims, self.keepdim, self.dtype = (
            mode,
            p,
            dims,
            keepdim,
            dtype,
        )

    def forward(self, x):
        if self.mode == "scalar":
            return torch.ops.aten.norm.Scalar(x, self.p)
        if self.mode == "scalar_dtype":
            return torch.ops.aten.norm.ScalarOpt_dtype(
                x, self.p, dtype=self.dtype
            )
        if self.mode == "dim_dtype":
            return torch.ops.aten.norm.ScalarOpt_dim_dtype(
                x, self.p, self.dims, self.keepdim, dtype=self.dtype
            )
        if self.mode == "linalg":
            return torch.linalg.norm(
                x, dim=self.dims, keepdim=self.keepdim, dtype=self.dtype
            )
        if self.mode == "vector":
            return torch.linalg.vector_norm(
                x, self.p, dim=self.dims, keepdim=self.keepdim, dtype=self.dtype
            )
        return torch.norm(
            x, p=self.p, dim=self.dims, keepdim=self.keepdim, dtype=self.dtype
        )


@pytest.mark.parametrize("mode", ["public", "scalar", "vector"])
@pytest.mark.parametrize(
    "p", [0, 1, 2, 3, 0.5, -2, float("inf"), -float("inf")]
)
def test_global_norm(mode, p):
    assert_outputs_close_nan_aware(
        Norm(mode, p),
        (torch.tensor([[-2.0, 0.0, 3.0], [1.0, -4.0, 2.0]]),),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("dims", [None, [], [-1], [0, 1]])
@pytest.mark.parametrize("keepdim", [False, True])
def test_norm_axes(dims, keepdim):
    assert_outputs_close_nan_aware(
        Norm(dims=dims, keepdim=keepdim),
        (torch.randn(2, 3),),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize(
    "mode", ["public", "scalar_dtype", "dim_dtype", "vector", "linalg"]
)
def test_norm_dtype(mode):
    # Squaring in float32 overflows; a final output cast cannot repair it.
    assert_outputs_close_nan_aware(
        Norm(mode, dims=[0, 1], dtype=torch.float64),
        (torch.full((2, 3), 1e20),),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("mode", ["public", "scalar", "vector", "linalg"])
def test_norm_scalar_input(mode):
    assert_outputs_close_nan_aware(
        Norm(mode), (torch.tensor(-3.0),), TractNNEF.latest()
    )


@pytest.mark.parametrize("keepdim", [False, True])
def test_norm_dynamic(tmp_path, keepdim):
    _check_dynamic(
        tmp_path,
        Norm(keepdim=keepdim),
        [(torch.randn(n, 3),) for n in (2, 5, 1)],
        {"input_0": {0: "N"}},
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("keepdim", [False, True])
def test_norm_frobenius_global(keepdim):
    assert_outputs_close_nan_aware(
        Norm(p="fro", keepdim=keepdim),
        (torch.randn(2, 3, 4),),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("p", [0, 1, 2, 3])
def test_norm_empty_dynamic(tmp_path, p):
    _check_dynamic(
        tmp_path,
        Norm(p=p),
        [(torch.randn(n, 3),) for n in (2, 0, 5)],
        {"input_0": {0: "N"}},
        TractNNEF.latest(),
    )
