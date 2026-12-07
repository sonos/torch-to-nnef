"""Lower medians, original indices, NaN propagation, and dynamic lengths."""

import pytest
import torch

from tests.proptest.comparator import assert_outputs_close_nan_aware
from tests.test_symbolic_window_ops import _check_dynamic
from torch_to_nnef import TractNNEF
from torch_to_nnef.inference_target.tract import TractCheckTolerance


class Median(torch.nn.Module):
    def __init__(self, dim=None, keepdim=False, check_ties=False):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim
        self.check_ties = check_ties

    def forward(self, x):
        if self.dim is None:
            return x.median()
        values, indices = x.median(dim=self.dim, keepdim=self.keepdim)
        if self.check_ties:
            selected = x.gather(
                self.dim,
                indices if self.keepdim else indices.unsqueeze(self.dim),
            )
            if not self.keepdim:
                selected = selected.squeeze(self.dim)
            return values, selected
        return values, indices


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.float32,
        torch.float64,
        torch.int64,
        torch.int32,
        torch.int16,
        torch.int8,
        torch.uint8,
    ],
)
@pytest.mark.parametrize("shape", [(), (5,), (2, 3), (0,), (2, 0), (0, 3)])
def test_median_global(dtype, shape):
    if dtype == torch.float16:
        try:
            torch.ones(1, dtype=dtype).median()
        except RuntimeError as exc:
            if "not implemented for 'Half'" in str(exc):
                pytest.skip(
                    "This PyTorch CPU version has no half median kernel"
                )
            raise
    count = 1
    for extent in shape:
        count *= extent
    x = torch.arange(count).flip(0).reshape(shape).to(dtype)
    assert_outputs_close_nan_aware(
        Median(), (x,), TractNNEF.latest(), tolerance=TractCheckTolerance.EXACT
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64])
@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("shape", [(2, 3, 4), (3, 4, 5)])
def test_median_dim(dtype, dim, keepdim, shape):
    count = shape[0] * shape[1] * shape[2]
    x = torch.arange(count).reshape(shape).flip([0, 1, 2]).to(dtype)
    assert_outputs_close_nan_aware(
        Median(dim, keepdim),
        (x,),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize("dim", [None, -1, 0])
@pytest.mark.parametrize("keepdim", [False, True])
def test_median_scalar(dim, keepdim):
    assert_outputs_close_nan_aware(
        Median(dim, keepdim),
        (torch.tensor(-3.0),),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize("dim", [None, 0, -1])
@pytest.mark.parametrize("keepdim", [False, True])
def test_median_nonfinite(dim, keepdim):
    x = torch.tensor(
        [
            [1.0, float("nan"), 2.0, float("inf")],
            [float("-inf"), 3.0, -float("nan"), 1.0],
        ]
    )
    assert_outputs_close_nan_aware(
        Median(dim, keepdim, check_ties=True),
        (x,),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("keepdim", [False, True])
def test_median_ties(dim, keepdim):
    x = torch.tensor(
        [[1.0, 1.0, 2.0, 2.0], [3.0, 3.0, 3.0, 3.0], [1.0, 1.0, 2.0, 2.0]]
    )
    assert_outputs_close_nan_aware(
        Median(dim, keepdim, check_ties=True),
        (x,),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize("dim", [None, 0, -1])
def test_median_noncontiguous(dim):
    x = torch.arange(24.0).reshape(4, 6).t()
    assert_outputs_close_nan_aware(
        Median(dim),
        (x,),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize("dim", [None, 0, -1])
def test_median_int64_precision(dim):
    x = torch.tensor(
        [
            [2**60 + 3, 2**60 + 1, 2**60 + 2],
            [-(2**60) - 3, -(2**60) - 1, -(2**60) - 2],
        ]
    )
    assert_outputs_close_nan_aware(
        Median(dim),
        (x,),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize("dim", [None, -1])
@pytest.mark.parametrize("empty_trace", [False, True])
def test_median_dynamic(tmp_path, dim, empty_trace):
    class PackedMedian(torch.nn.Module):
        def forward(self, x):
            if dim is None:
                return x.median().nan_to_num(nan=42.0)
            values, indices = x.median(dim=-1)
            return torch.stack((values, indices.to(values.dtype)))

    cases = [
        (torch.arange(b * n, dtype=torch.float32).reshape(b, n).flip(1),)
        for b, n in [(2, 3), (3, 4), (0, 5), (1, 1)]
    ]
    if dim is None:
        cases.append((torch.empty(2, 0),))
    if empty_trace:
        cases = cases[2:] + cases[:2]
    _check_dynamic(
        tmp_path,
        PackedMedian(),
        cases,
        {"input_0": {0: "B", 1: "N"}},
        TractNNEF.latest(),
    )
