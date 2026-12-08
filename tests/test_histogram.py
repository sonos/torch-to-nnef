"""Histogram counts across values and runtime input sizes."""

import pytest
import torch

from tests.counting_helpers import assert_runtime_rejected
from tests.proptest.comparator import (
    ProptestComparatorError,
    assert_outputs_close_nan_aware,
)
from tests.test_symbolic_window_ops import _check_dynamic
from torch_to_nnef import TractNNEF, export_model_to_nnef
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.utils import torch_version


class Histogram(torch.nn.Module):
    def __init__(self, bins=4, lower=0, upper=0):
        super().__init__()
        self.bins, self.lower, self.upper = bins, lower, upper

    def forward(self, x):
        return torch.histc(x, self.bins, self.lower, self.upper)


@pytest.mark.parametrize("bounds", [(0, 0), (-2, 2), (1, 1)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("values", [[], [1, 1, 1], [-3, -2, -1, 0, 1, 2, 3]])
def test_histc(bounds, dtype, values):
    assert_outputs_close_nan_aware(
        Histogram(lower=bounds[0], upper=bounds[1]),
        (torch.tensor(values, dtype=dtype),),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("bounds", [(0, 0), (-2, 2)])
def test_histc_dynamic(tmp_path, bounds):
    _check_dynamic(
        tmp_path,
        Histogram(lower=bounds[0], upper=bounds[1]),
        [
            (torch.tensor(v, dtype=torch.float32),)
            for v in ([1, 2, 0], [], [-2, 2, 1, 1, 1], [3, 3])
        ],
        {"input_0": {0: "S"}},
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("upper", [1 + 1e-8, 1 + 5e-8, 1 + 1e-7])
def test_histc_distinct_bounds_round_to_same_float(upper):
    assert_outputs_close_nan_aware(
        Histogram(4, 1, upper),
        (torch.tensor([1, upper], dtype=torch.float32),),
        TractNNEF.latest(),
    )


def test_histc_subnormal_explicit_range():
    assert_outputs_close_nan_aware(
        Histogram(4, 0, 1e-46),
        (torch.zeros(2),),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize(
    "dtype, power", [(torch.float32, 24), (torch.float64, 53)]
)
def test_histc_dynamic_large_constant_range(tmp_path, dtype, power):
    # Exercise expansion at powers of two, adjacent values, both signs,
    # and empty input using one exported model. Expected bins depend on
    # PyTorch's pre/post-2.10 range correction and its dtype rounding.
    _check_dynamic(
        tmp_path,
        Histogram(),
        [
            (torch.full((size,), value, dtype=dtype),)
            for size, value in [
                (2, 1),
                (1, 2**power),
                (3, 2 ** (power + 1)),
                (2, -(2**power)),
                (1, 2**power + 2),
                (0, 0),
            ]
            if not (
                dtype == torch.float64
                and torch_version() < "2.10.0"
                and abs(value) > 2**53
            )
        ],
        {"input_0": {0: "S"}},
        TractNNEF.latest(),
    )


@pytest.mark.skipif(
    torch_version() >= "2.10.0", reason="range corrected in 2.10"
)
def test_histc_rejects_unexpandable_legacy_range(tmp_path):
    assert_runtime_rejected(
        tmp_path,
        Histogram(),
        (torch.tensor([1.0], dtype=torch.float64),),
        (torch.tensor([2**54], dtype=torch.float64),),
    )


class BinCount(torch.nn.Module):
    def __init__(self, minlength=0):
        super().__init__()
        self.minlength = minlength

    def forward(self, x, weights=None):
        return torch.bincount(x, weights, minlength=self.minlength)


@pytest.mark.parametrize("minlength", [0, 5])
@pytest.mark.parametrize("values", [[], [0], [1, 1, 0, 5, 2]])
def test_bincount(values, minlength):
    assert_outputs_close_nan_aware(
        BinCount(minlength),
        (torch.tensor(values, dtype=torch.int64),),
        TractNNEF.latest(),
    )


def test_bincount_dynamic(tmp_path):
    _check_dynamic(
        tmp_path,
        BinCount(),
        [
            (torch.tensor(v, dtype=torch.int64),)
            for v in ([1, 1, 0], [5, 2], [], [0])
        ],
        {"input_0": {0: "S"}},
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_bincount_weights(dtype):
    assert_outputs_close_nan_aware(
        BinCount(5),
        (
            torch.tensor([1, 1, 0, 5]),
            torch.tensor([2, -1, 0.5, 3], dtype=dtype),
        ),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("bins", [1, 3])
def test_histc_boundaries(dtype, bins):
    _check_histc_boundaries(dtype, bins)


@pytest.mark.parametrize("dtype", [torch.float32])
def test_histc_ten_bin_boundaries(dtype):
    _check_histc_boundaries(dtype, 10)


@pytest.mark.xfail(
    strict=True,
    raises=ProptestComparatorError,
    reason=(
        "Tract 0.23.11 rewrites f64 division to reciprocal multiplication, "
        "changing histc bin-edge rounding"
    ),
)
def test_histc_f64_ten_bin_boundaries():
    _check_histc_boundaries(torch.float64, 10)


def _check_histc_boundaries(dtype, bins):
    edges = torch.linspace(-0.1, 0.3, bins + 1, dtype=dtype)
    x = torch.cat(
        [
            edges,
            torch.nextafter(edges, torch.full_like(edges, -float("inf"))),
            torch.nextafter(edges, torch.full_like(edges, float("inf"))),
            torch.tensor([float("inf"), -float("inf")], dtype=dtype),
        ]
    )
    assert_outputs_close_nan_aware(
        Histogram(bins, -0.1, 0.3), (x,), TractNNEF.latest()
    )


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_histc_rejects_nonfinite_auto_range(tmp_path, invalid):
    assert_runtime_rejected(
        tmp_path,
        Histogram(),
        (torch.tensor([1.0, 2.0]),),
        (torch.tensor([invalid, 2.0]),),
    )


def test_histc_explicit_range_nan(tmp_path):
    model = Histogram(lower=-1, upper=1)
    inputs = (torch.tensor([float("nan"), 0.0]),)
    if torch_version() < "2.0.0":
        # 1.x casts NaN to an integer bin index, with platform-dependent
        # results. Reject it instead of silently adopting 2.x semantics.
        assert_runtime_rejected(
            tmp_path, model, (torch.tensor([0.0, 0.0]),), inputs
        )
    else:
        assert_outputs_close_nan_aware(model, inputs, TractNNEF.latest())


def test_bincount_rejects_negative(tmp_path):
    assert_runtime_rejected(
        tmp_path, BinCount(), (torch.tensor([0, 1]),), (torch.tensor([-1, 1]),)
    )


def test_bincount_rejects_weighted_empty(tmp_path):
    assert_runtime_rejected(
        tmp_path,
        BinCount(3),
        (torch.tensor([0, 1]), torch.ones(2)),
        (torch.empty(0, dtype=torch.int64), torch.empty(0)),
        {"input_0": {0: "N"}, "input_1": {0: "N"}},
    )


@pytest.mark.parametrize("size", [1, 3000])
def test_histc_rejects_half_accumulation(tmp_path, size):
    # Older supported PyTorch versions reject Half before export can run.
    try:
        torch.histc(torch.empty(0, dtype=torch.float16))
    except RuntimeError as exc:
        if "not implemented" in str(exc):
            pytest.skip("PyTorch CPU histc does not support float16")
        raise
    with pytest.raises(
        T2NErrorNotImplemented, match="histc float16 accumulation"
    ):
        export_model_to_nnef(
            Histogram(),
            (torch.ones(size, dtype=torch.float16),),
            tmp_path / "half.nnef.tgz",
            inference_target=TractNNEF.latest(),
        )
