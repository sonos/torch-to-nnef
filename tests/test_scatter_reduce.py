"""Indexed reductions preserve untouched destinations and dtype semantics."""

import pytest
import torch

from tests.proptest.comparator import (
    ProptestComparatorError,
    assert_outputs_close_nan_aware,
)
from tests.test_symbolic_window_ops import _check_dynamic
from torch_to_nnef import TractNNEF, export_model_to_nnef
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target.tract import TractCheckTolerance


class ScatterReduce(torch.nn.Module):
    def __init__(self, mode, include_self, dim=-1, inplace=False):
        super().__init__()
        self.mode = mode
        self.include_self = include_self
        self.dim = dim
        self.inplace = inplace

    def forward(self, x, index, source):
        if self.inplace:
            return x.clone().scatter_reduce_(
                self.dim,
                index,
                source,
                self.mode,
                include_self=self.include_self,
            )
        return x.scatter_reduce(
            self.dim, index, source, self.mode, include_self=self.include_self
        )


@pytest.mark.parametrize("mode", ["sum", "prod", "amin", "amax", "mean"])
@pytest.mark.parametrize("include_self", [False, True])
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float16,
        torch.float64,
        torch.int64,
        torch.int32,
        torch.int16,
        torch.int8,
        torch.uint8,
    ],
)
def test_scatter_reduce(mode, include_self, dtype):
    # Duplicates at 0, untouched values at 1 and 3, and a negative integer
    # mean that must round down rather than truncate toward zero.
    x = torch.tensor([[-1, 7, 3, 11], [4, 13, 9, 17]], dtype=dtype)
    index = torch.tensor([[0, 0, 2], [2, 0, 2]])
    source = torch.tensor([[-2, -2, 5], [2, 3, 4]], dtype=dtype)
    assert_outputs_close_nan_aware(
        ScatterReduce(mode, include_self),
        (x, index, source),
        TractNNEF.latest(),
        tolerance=(
            TractCheckTolerance.APPROXIMATE
            if mode == "mean"
            else TractCheckTolerance.EXACT
        ),
    )


@pytest.mark.parametrize("mode", ["sum", "prod", "amin", "amax", "mean"])
@pytest.mark.parametrize("include_self", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_scatter_reduce_source_larger_than_index(mode, include_self, empty):
    x = torch.arange(12.0).reshape(3, 4)
    index = torch.tensor([[0, 0], [1, 2]])
    if empty:
        index = index[:, :0]
    source = torch.arange(20.0).reshape(4, 5).t()
    assert_outputs_close_nan_aware(
        ScatterReduce(mode, include_self, inplace=True),
        (x, index, source),
        TractNNEF.latest(),
        tolerance=(
            TractCheckTolerance.APPROXIMATE
            if mode == "mean"
            else TractCheckTolerance.EXACT
        ),
    )


@pytest.mark.parametrize("mode", ["sum", "prod", "amin", "amax", "mean"])
@pytest.mark.parametrize("include_self", [False, True])
@pytest.mark.parametrize("trace_index", [0, 2])
def test_scatter_reduce_dynamic(tmp_path, mode, include_self, trace_index):
    cases = []
    for batch, length, updates in [(2, 4, 3), (3, 2, 5), (1, 4, 0), (0, 3, 2)]:
        x = torch.arange(batch * length, dtype=torch.float32).reshape(
            batch, length
        )
        index = torch.arange(batch * updates).reshape(batch, updates) % length
        source = torch.ones(batch, updates + 1)
        cases.append((x, index, source))
    cases = cases[trace_index:] + cases[:trace_index]
    _check_dynamic(
        tmp_path,
        ScatterReduce(mode, include_self),
        cases,
        {
            "input_0": {0: "B", 1: "L"},
            "input_1": {0: "B", 1: "U"},
            "input_2": {0: "B", 1: "S"},
        },
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("mode,include_self", [("mean", True), ("sum", False)])
def test_scatter_reduce_requires_reduction_runtime(
    tmp_path, mode, include_self
):
    with pytest.raises(
        T2NErrorNotImplemented, match="scatter with reduction needs tract"
    ):
        export_model_to_nnef(
            model=ScatterReduce(mode, include_self),
            args=(torch.zeros(3), torch.tensor([0, 0]), torch.ones(2)),
            file_path_export=tmp_path / "model.nnef.tgz",
            inference_target=TractNNEF("0.22.1"),
        )


@pytest.mark.parametrize("mode", ["sum", "prod", "amin", "amax", "mean"])
@pytest.mark.parametrize("include_self", [False, True])
@pytest.mark.parametrize("updates", [None, 0, 2])
def test_scatter_reduce_scalar(mode, include_self, updates):
    index = (
        torch.tensor(0)
        if updates is None
        else torch.zeros(updates, dtype=torch.int64)
    )
    source = (
        torch.tensor(-2.0) if updates is None else torch.full((updates,), -2.0)
    )
    assert_outputs_close_nan_aware(
        ScatterReduce(mode, include_self),
        (torch.tensor(-1.0), index, source),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("include_self", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_scatter_mean_int64_precision(include_self, inplace):
    assert_outputs_close_nan_aware(
        ScatterReduce("mean", include_self, inplace=inplace),
        (
            torch.tensor([2**60 + 1, -(2**60) - 1, 19]),
            torch.tensor([0, 0, 1, 1]),
            torch.tensor([2**60 + 3, 2**60 + 5, -(2**60) - 3, -(2**60) - 6]),
        ),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize("mode", ["amin", "amax"])
@pytest.mark.parametrize("include_self", [False, True])
@pytest.mark.xfail(
    strict=True,
    raises=ProptestComparatorError,
    reason="Tract scatter min/max does not propagate NaN updates",
)
def test_scatter_reduce_nan_updates(mode, include_self):
    try:
        assert_outputs_close_nan_aware(
            ScatterReduce(mode, include_self),
            (
                torch.tensor([2.0, 3.0, float("nan")]),
                torch.tensor([0, 0]),
                torch.tensor([float("nan"), 1.0]),
            ),
            TractNNEF.latest(),
        )
    except ProptestComparatorError as exc:
        assert "nan location mismatch" in str(exc)
        raise


@pytest.mark.parametrize("dtype", [torch.bool, torch.complex64])
def test_scatter_reduce_unsupported_dtype(tmp_path, dtype):
    with pytest.raises(
        T2NErrorNotImplemented, match="scatter_reduce does not support"
    ):
        export_model_to_nnef(
            model=ScatterReduce("sum", False),
            args=(
                torch.ones(2, dtype=dtype),
                torch.tensor([0]),
                torch.ones(1, dtype=dtype),
            ),
            file_path_export=tmp_path / "model.nnef.tgz",
            inference_target=TractNNEF.latest(),
        )


def test_scatter_reduce_composed_aggregation():
    class Aggregation(torch.nn.Module):
        def forward(self, base, index, updates):
            total = base.scatter_reduce(
                0, index, updates, "sum", include_self=False
            )
            mean = base.scatter_reduce(
                0, index, updates, "mean", include_self=False
            )
            return torch.stack((total, mean))

    assert_outputs_close_nan_aware(
        Aggregation(),
        (
            torch.tensor([10.0, 20.0, 30.0, 40.0]),
            torch.tensor([0, 0, 2, 0]),
            torch.tensor([2.0, 4.0, 8.0, 6.0]),
        ),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize("mode", ["sum", "mean", "prod"])
@pytest.mark.parametrize("include_self", [False, True])
def test_scatter_reduce_half_accumulation(mode, include_self):
    value = 0.999 if mode == "prod" else 0.1
    assert_outputs_close_nan_aware(
        ScatterReduce(mode, include_self),
        (
            torch.ones(1, dtype=torch.float16),
            torch.zeros(3000, dtype=torch.int64),
            torch.full((3000,), value, dtype=torch.float16),
        ),
        TractNNEF.latest(),
    )


def test_scatter_mean_narrow_integer_counts():
    assert_outputs_close_nan_aware(
        ScatterReduce("mean", False),
        (
            torch.zeros(1, dtype=torch.int8),
            torch.zeros(130, dtype=torch.int64),
            torch.ones(130, dtype=torch.int8),
        ),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


def test_scatter_mean_half_sum_overflow():
    assert_outputs_close_nan_aware(
        ScatterReduce("mean", False, dim=0),
        (
            torch.zeros(1, dtype=torch.float16),
            torch.zeros(1000, dtype=torch.int64),
            torch.full((1000,), 100.0, dtype=torch.float16),
        ),
        TractNNEF.latest(),
    )
