"""Membership over runtime sets, mixed dtypes, and scalar overloads."""

import pytest
import torch

from tests.proptest.comparator import assert_outputs_close_nan_aware
from tests.test_unique import _check_dynamic
from torch_to_nnef import TractNNEF


class IsIn(torch.nn.Module):
    def __init__(self, invert=False, assume_unique=False):
        super().__init__()
        self.invert, self.assume_unique = invert, assume_unique

    def forward(self, x, y):
        return torch.isin(
            x, y, invert=self.invert, assume_unique=self.assume_unique
        )


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32, torch.float64])
@pytest.mark.parametrize("values", [[], [0, 3], [1, 1, 1]])
def test_isin(invert, dtype, values):
    x = torch.tensor([[0, 1], [2, 3]], dtype=dtype)
    y = torch.tensor(values, dtype=dtype)
    assert_outputs_close_nan_aware(IsIn(invert), (x, y), TractNNEF.latest())


def test_isin_dynamic(tmp_path):
    _check_dynamic(
        tmp_path,
        IsIn(),
        [
            (torch.tensor([1, 2]), torch.tensor([2, 3])),
            (torch.tensor([3]), torch.empty(0, dtype=torch.int64)),
            (torch.empty(0, dtype=torch.int64), torch.tensor([3])),
            (torch.tensor([2**60 + 1, 2**60]), torch.tensor([2**60])),
        ],
        {"input_0": {0: "N"}, "input_1": {0: "M"}},
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("assume_unique", [False, True])
def test_isin_special(invert, assume_unique):
    x = torch.tensor(
        [float("nan"), float("inf"), -float("inf"), 0.0, -0.0, 2.0],
        dtype=torch.float64,
    )
    y = torch.tensor([float("nan"), float("inf"), -0.0], dtype=torch.float32)
    assert_outputs_close_nan_aware(
        IsIn(invert, assume_unique), (x, y), TractNNEF.latest()
    )


class ScalarIsIn(torch.nn.Module):
    def __init__(self, tensor_first):
        super().__init__()
        self.tensor_first = tensor_first

    def forward(self, x):
        return torch.isin(x, 2.5) if self.tensor_first else torch.isin(2.5, x)


@pytest.mark.parametrize("tensor_first", [False, True])
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32, torch.float64])
def test_isin_scalar(tensor_first, dtype):
    assert_outputs_close_nan_aware(
        ScalarIsIn(tensor_first),
        (torch.tensor([1, 2, 3], dtype=dtype),),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize(
    "x_dtype,y_dtype",
    [(torch.int64, torch.float32), (torch.float32, torch.float64)],
)
def test_isin_scalar_tensor_promotion(x_dtype, y_dtype):
    x, y = (
        torch.tensor([2**25, 2**25 + 1], dtype=x_dtype),
        torch.tensor(2**25, dtype=y_dtype),
    )
    assert_outputs_close_nan_aware(IsIn(), (x, y), TractNNEF.latest())
