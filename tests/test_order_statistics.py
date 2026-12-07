"""Check sorted values, selected ranks, and original indices."""

import pytest
import torch

from tests.proptest.comparator import assert_outputs_close_nan_aware
from tests.test_symbolic_window_ops import _check_dynamic
from tests.wrapper import UnaryPrimitive
from torch_to_nnef import TractNNEF, export_model_to_nnef
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target.tract import TractCheckTolerance


class KthValue(torch.nn.Module):
    def __init__(self, k=1, dim=-1, keepdim=False, check_ties=False):
        super().__init__()
        self.k = k
        self.dim = dim
        self.keepdim = keepdim
        self.check_ties = check_ties

    def forward(self, x):
        values, indices = torch.kthvalue(
            x, self.k, dim=self.dim, keepdim=self.keepdim
        )
        if self.check_ties:
            if not self.keepdim:
                indices = indices.unsqueeze(self.dim)
            selected = x.gather(self.dim, indices)
            if not self.keepdim:
                selected = selected.squeeze(self.dim)
            return values, selected
        return values, indices


@pytest.mark.parametrize("shape", [(), (5,), (3, 4), (0, 3), (3, 0), (2, 3, 4)])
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
        torch.bool,
    ],
)
def test_msort(shape, dtype):
    size = 1
    for dim in shape:
        size *= dim
    x = torch.arange(size).flip(0).reshape(shape).to(dtype)
    assert_outputs_close_nan_aware(
        UnaryPrimitive(torch.msort),
        (x,),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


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
@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("last", [False, True])
def test_kthvalue(dtype, dim, keepdim, last):
    if dtype == torch.float16:
        try:
            torch.zeros(1, dtype=dtype).kthvalue(1)
        except RuntimeError as exc:
            if "not implemented for 'Half'" in str(exc):
                pytest.skip(
                    "This PyTorch CPU version has no half kthvalue kernel"
                )
            raise
    x = torch.arange(24).reshape(2, 3, 4).flip([0, 1, 2]).to(dtype)
    k = x.shape[dim] if last else 1
    assert_outputs_close_nan_aware(
        KthValue(k, dim, keepdim),
        (x,),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize("keepdim", [False, True])
def test_kthvalue_scalar(keepdim):
    assert_outputs_close_nan_aware(
        KthValue(keepdim=keepdim),
        (torch.tensor(-3.0),),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize("k", [1, 2, 4])
@pytest.mark.parametrize("keepdim", [False, True])
def test_kthvalue_ties(k, keepdim):
    x = torch.tensor([[2.0, 1.0, 1.0, 2.0], [3.0, 3.0, 3.0, 3.0]])
    assert_outputs_close_nan_aware(
        KthValue(k, keepdim=keepdim, check_ties=True),
        (x,),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize("k", [1, 2, 4])
def test_kthvalue_nonfinite(k):
    x = torch.tensor(
        [
            [float("nan"), 1.0, float("-inf"), float("inf")],
            [1.0, 3.0, 2.0, float("nan")],
        ]
    )
    assert_outputs_close_nan_aware(
        KthValue(k),
        (x,),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


def test_msort_nonfinite():
    x = torch.tensor([float("nan"), 1.0, float("-inf"), float("inf")])
    assert_outputs_close_nan_aware(
        UnaryPrimitive(torch.msort),
        (x,),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize("op", ["msort", "kthvalue"])
@pytest.mark.parametrize("empty_trace", [False, True])
def test_order_statistic_dynamic(tmp_path, op, empty_trace):
    if op == "msort":
        model = UnaryPrimitive(torch.msort)
        cases = [
            (
                torch.arange(b * length, dtype=torch.float32)
                .reshape(b, length)
                .flip(0),
            )
            for b, length in [(3, 4), (1, 2), (0, 5), (5, 0)]
        ]
    else:
        # Return both outputs as one tensor to reuse the dynamic IO helper.
        class PackedKth(torch.nn.Module):
            def forward(self, x):
                values, indices = x.kthvalue(2, dim=-1)
                return torch.stack((values, indices.to(values.dtype)))

        model = PackedKth()
        cases = [
            (
                torch.arange(b * length, dtype=torch.float32)
                .reshape(b, length)
                .flip(1),
            )
            for b, length in [(3, 4), (1, 2), (0, 5), (5, 3)]
        ]
    if empty_trace:
        cases = cases[2:] + cases[:2]
    _check_dynamic(
        tmp_path,
        model,
        cases,
        {"input_0": {0: "B", 1: "L"}},
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("op", ["msort", "kthvalue"])
def test_order_statistic_noncontiguous(op):
    x = torch.arange(24.0).reshape(4, 6).t()
    model = UnaryPrimitive(torch.msort) if op == "msort" else KthValue(2)
    assert_outputs_close_nan_aware(
        model, (x,), TractNNEF.latest(), tolerance=TractCheckTolerance.EXACT
    )


@pytest.mark.parametrize("op", ["msort", "kthvalue"])
def test_order_statistic_large_integers(op):
    x = torch.tensor([2**60 + 3, -(2**60), 2**60 + 1, 2**60 + 2])
    model = UnaryPrimitive(torch.msort) if op == "msort" else KthValue(3)
    assert_outputs_close_nan_aware(
        model, (x,), TractNNEF.latest(), tolerance=TractCheckTolerance.EXACT
    )


def test_kthvalue_dynamic_k_rejected(tmp_path):
    class DynamicK(torch.nn.Module):
        def forward(self, x):
            return x.kthvalue(x.shape[0], dim=0).values

    with pytest.raises(
        T2NErrorNotImplemented, match="kthvalue requires a constant k"
    ):
        export_model_to_nnef(
            model=DynamicK(),
            args=(torch.tensor([2.0, 1.0, 3.0]),),
            file_path_export=tmp_path / "model.nnef.tgz",
            inference_target=TractNNEF.latest().with_dynamic_axes(
                {"input_0": {0: "B"}}
            ),
        )
