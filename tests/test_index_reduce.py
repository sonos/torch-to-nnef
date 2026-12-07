"""Slice-indexed reductions share the scatter-reduce fragments."""

import pytest
import torch

from tests.proptest.comparator import (
    ProptestComparatorError,
    assert_outputs_close_nan_aware,
)
from tests.test_symbolic_window_ops import _check_dynamic
from torch_to_nnef import TractNNEF, export_model_to_nnef
from torch_to_nnef.exceptions import T2NErrorNotImplemented


class IndexReduce(torch.nn.Module):
    def __init__(self, mode, include_self, dim=0, inplace=False):
        super().__init__()
        self.mode = mode
        self.include_self = include_self
        self.dim = dim
        self.inplace = inplace

    def forward(self, x, index, source):
        if self.inplace:
            return x.clone().index_reduce_(
                self.dim,
                index,
                source,
                self.mode,
                include_self=self.include_self,
            )
        return x.index_reduce(
            self.dim,
            index,
            source,
            self.mode,
            include_self=self.include_self,
        )


@pytest.mark.parametrize("mode", ["prod", "amin", "amax", "mean"])
@pytest.mark.parametrize("include_self", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("inplace", [False, True])
def test_index_reduce(mode, include_self, dtype, dim, inplace):
    x = torch.arange(24, dtype=dtype).reshape(2, 3, 4) + 1
    source_shape = list(x.shape)
    source_shape[dim] = 3
    source = (
        torch.arange(
            torch.tensor(source_shape).prod().item(), dtype=dtype
        ).reshape(source_shape)
        / 8
        - 1
    )
    index = torch.tensor(
        [0, 0, 1], dtype=torch.int32 if inplace else torch.int64
    )
    assert_outputs_close_nan_aware(
        IndexReduce(mode, include_self, dim, inplace),
        (x, index, source),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("mode", ["prod", "amin", "amax", "mean"])
@pytest.mark.parametrize("include_self", [False, True])
@pytest.mark.parametrize("empty_trace", [False, True])
def test_index_reduce_dynamic(tmp_path, mode, include_self, empty_trace):
    cases = []
    for batch, length, updates in [(2, 4, 3), (3, 2, 5), (1, 4, 0), (0, 3, 2)]:
        x = torch.arange(batch * length, dtype=torch.float32).reshape(
            batch, length
        )
        index = torch.arange(updates, dtype=torch.int64) % length
        source = torch.ones(batch, updates)
        cases.append((x, index, source))
    if empty_trace:
        cases = cases[2:] + cases[:2]
    _check_dynamic(
        tmp_path,
        IndexReduce(mode, include_self, dim=-1),
        cases,
        {
            "input_0": {0: "B", 1: "L"},
            "input_1": {0: "U"},
            "input_2": {0: "B", 1: "U"},
        },
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("mode", ["prod", "amin", "amax", "mean"])
@pytest.mark.parametrize("include_self", [False, True])
def test_index_reduce_noncontiguous(mode, include_self):
    x = torch.arange(12.0).reshape(3, 4).t()
    source = torch.arange(16.0).reshape(4, 4).t()
    index = torch.tensor([0, 2, 0, 2])
    assert_outputs_close_nan_aware(
        IndexReduce(mode, include_self, dim=1),
        (x, index, source),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("mode", ["prod", "mean"])
@pytest.mark.parametrize("include_self", [False, True])
def test_index_reduce_half_accumulation(mode, include_self):
    value = 0.999 if mode == "prod" else 0.1
    assert_outputs_close_nan_aware(
        IndexReduce(mode, include_self),
        (
            torch.ones(1, dtype=torch.float16),
            torch.zeros(3000, dtype=torch.int64),
            torch.full((3000,), value, dtype=torch.float16),
        ),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("mode", ["amin", "amax"])
@pytest.mark.parametrize("include_self", [False, True])
@pytest.mark.xfail(
    strict=True,
    raises=ProptestComparatorError,
    reason="Tract scatter min/max does not propagate NaN updates",
)
def test_index_reduce_nan_updates(mode, include_self):
    try:
        assert_outputs_close_nan_aware(
            IndexReduce(mode, include_self),
            (
                torch.tensor([2.0, 3.0]),
                torch.tensor([0, 0]),
                torch.tensor([float("nan"), 1.0]),
            ),
            TractNNEF.latest(),
        )
    except ProptestComparatorError as exc:
        assert "nan location mismatch" in str(exc)
        raise


def test_index_reduce_requires_reduction_runtime(tmp_path):
    with pytest.raises(
        T2NErrorNotImplemented, match="scatter with reduction needs tract"
    ):
        export_model_to_nnef(
            model=IndexReduce("mean", False),
            args=(torch.zeros(3), torch.tensor([0, 0]), torch.ones(2)),
            file_path_export=tmp_path / "model.nnef.tgz",
            inference_target=TractNNEF("0.22.1"),
        )


@pytest.mark.parametrize("mode", ["prod", "amin", "amax", "mean"])
@pytest.mark.parametrize("include_self", [False, True])
@pytest.mark.parametrize("scalar_index", [False, True])
def test_index_reduce_scalar(mode, include_self, scalar_index):
    index = torch.tensor(0) if scalar_index else torch.tensor([0])
    assert_outputs_close_nan_aware(
        IndexReduce(mode, include_self),
        (torch.tensor(-1.0), index, torch.tensor(-2.0)),
        TractNNEF.latest(),
    )


def test_index_reduce_composed_aggregation():
    class Aggregation(torch.nn.Module):
        def forward(self, base, index, updates):
            maximum = base.index_reduce(
                0, index, updates, "amax", include_self=False
            )
            mean = base.index_reduce(
                0, index, updates, "mean", include_self=False
            )
            return torch.stack((maximum, mean))

    assert_outputs_close_nan_aware(
        Aggregation(),
        (
            torch.ones(3, 2),
            torch.tensor([0, 0, 2]),
            torch.tensor([[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]),
        ),
        TractNNEF.latest(),
    )
