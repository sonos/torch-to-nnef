"""Value-dependent coordinate and masked selection regressions."""

import pytest
import torch

from tests.proptest.comparator import assert_outputs_close_nan_aware
from tests.test_symbolic_window_ops import _check_dynamic
from torch_to_nnef import TractNNEF
from torch_to_nnef.exceptions import T2NErrorIOPytorchTractNotISO


class Selection(torch.nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def forward(self, x):
        if self.kind == "tuple":
            return torch.nonzero(x, as_tuple=True)
        if self.kind == "argwhere":
            return torch.argwhere(x)
        if self.kind == "masked_select":
            return torch.masked_select(x, x != 0)
        return torch.nonzero(x)


@pytest.mark.parametrize(
    "kind", ["nonzero", "argwhere", "tuple", "masked_select"]
)
@pytest.mark.parametrize("shape", [(), (5,), (2, 3), (0,), (2, 0)])
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.int64, torch.bool]
)
@pytest.mark.parametrize("nonempty", [False, True])
def test_selection(kind, shape, dtype, nonempty):
    x = torch.zeros(shape, dtype=dtype)
    if nonempty:
        x = torch.ones(shape, dtype=dtype)
    assert_outputs_close_nan_aware(Selection(kind), (x,), TractNNEF.latest())


@pytest.mark.parametrize("kind", ["nonzero", "argwhere", "masked_select"])
def test_selection_dynamic(tmp_path, kind):
    cases = [
        (torch.tensor([[0.0, 1.0, 0.0], [2.0, 0.0, 3.0]]),),
        (torch.zeros(2, 3),),
        (torch.ones(2, 3),),
        (torch.ones(4, 2),),
        (torch.empty(0, 3),),
    ]
    _check_dynamic(
        tmp_path,
        Selection(kind),
        cases,
        {"input_0": {0: "B", 1: "N"}},
        TractNNEF.latest(),
    )


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.float32, torch.float64, torch.int64, torch.bool],
)
@pytest.mark.parametrize(
    "source_shape,mask_shape",
    [((2, 3), (3,)), ((3,), (2, 1)), ((), (2, 3)), ((2, 0), (1, 0))],
)
def test_masked_select_broadcast(dtype, source_shape, mask_shape):
    class M(torch.nn.Module):
        def forward(self, x, mask):
            return torch.masked_select(x, mask)

    x = torch.ones(source_shape, dtype=dtype)
    mask = torch.ones(mask_shape, dtype=torch.bool)
    if mask.numel():
        mask.flatten()[::2] = False
    assert_outputs_close_nan_aware(M(), (x, mask), TractNNEF.latest())


def test_nonfinite_and_noncontiguous():
    x = torch.tensor(
        [[0.0, float("nan"), float("inf")], [-0.0, -float("inf"), 2.0]],
        dtype=torch.float64,
    ).t()
    for kind in ["nonzero", "tuple", "masked_select"]:
        assert_outputs_close_nan_aware(
            Selection(kind), (x,), TractNNEF.latest()
        )


def test_masked_select_int64_precision():
    x = torch.tensor([2**60 + 1, 0, -(2**60) - 1])
    assert_outputs_close_nan_aware(
        Selection("masked_select"), (x,), TractNNEF.latest()
    )


@pytest.mark.parametrize("kind", ["nonzero", "argwhere", "masked_select"])
def test_empty_trace_and_runtime_counts(tmp_path, kind):
    cases = [
        (torch.zeros(2, 3),),
        (torch.ones(2, 3),),
        (torch.tensor([[0.0, 1.0, 0.0], [2.0, 0.0, 3.0]]),),
    ]
    _check_dynamic(tmp_path, Selection(kind), cases, {}, TractNNEF.latest())


def test_tuple_multiple_symbols_and_consumers(tmp_path):
    class M(torch.nn.Module):
        def forward(self, x):
            rows, cols = torch.nonzero(x, as_tuple=True)
            selected = x[rows, cols]
            other = torch.masked_select(x, x > 1)
            return (
                torch.cat((selected, x.new_zeros(1))).sum()
                + torch.cat((other, x.new_zeros(1))).sum()
                + rows.numel()
                + other.numel()
            )

    cases = [
        (torch.tensor([[0.0, 1.0, 0.0], [2.0, 0.0, 3.0]]),),
        (torch.zeros(2, 3),),
        (torch.ones(4, 2),),
    ]
    _check_dynamic(
        tmp_path, M(), cases, {"input_0": {0: "B", 1: "N"}}, TractNNEF.latest()
    )


def test_registry_warning_once_per_export(tmp_path, caplog):
    from torch_to_nnef import export_model_to_nnef

    class M(torch.nn.Module):
        def forward(self, x):
            return x.nonzero(), torch.argwhere(x), torch.masked_select(x, x > 0)

    for i in range(2):
        caplog.clear()
        export_model_to_nnef(
            M(),
            (torch.tensor([0.0, 1.0, 2.0]),),
            tmp_path / f"model{i}.nnef.tgz",
            inference_target=TractNNEF.latest(),
        )
        warnings = [
            r
            for r in caplog.records
            if "requires the tract_onnx registry" in r.message
        ]
        assert len(warnings) == 1


def test_old_target_rejected(tmp_path):
    from torch_to_nnef import export_model_to_nnef
    from torch_to_nnef.exceptions import T2NErrorNotImplemented

    with pytest.raises(T2NErrorNotImplemented, match="require Tract >= 0.23.5"):
        export_model_to_nnef(
            Selection("nonzero"),
            (torch.ones(2),),
            tmp_path / "old.nnef.tgz",
            inference_target=TractNNEF("0.22.1"),
        )


@pytest.mark.xfail(
    strict=True,
    raises=T2NErrorIOPytorchTractNotISO,
    reason="Tract 0.23.11 Reduce divides by zero on runtime-empty selections",
)
def test_runtime_empty_selection_sum(tmp_path):
    class M(torch.nn.Module):
        def forward(self, x):
            return torch.masked_select(x, x > 0).sum()

    try:
        _check_dynamic(
            tmp_path,
            M(),
            [(torch.ones(2, 3),), (torch.zeros(2, 3),)],
            {},
            TractNNEF.latest(),
        )
    except T2NErrorIOPytorchTractNotISO as exc:
        assert "attempt to divide by zero" in str(exc)
        assert "reduce.rs" in str(exc)
        raise


@pytest.mark.parametrize("kind", ["nonzero", "argwhere", "masked_select"])
def test_complex_rejected(tmp_path, kind):
    from torch_to_nnef import export_model_to_nnef
    from torch_to_nnef.exceptions import T2NErrorNotImplemented

    with pytest.raises(
        T2NErrorNotImplemented, match="do not yet support complex"
    ):
        export_model_to_nnef(
            Selection(kind),
            (torch.ones(2, dtype=torch.complex64),),
            tmp_path / "complex.nnef.tgz",
            inference_target=TractNNEF.latest(),
        )


def test_no_registry_warning_for_unrelated_export(tmp_path, caplog):
    from torch_to_nnef import export_model_to_nnef

    export_model_to_nnef(
        torch.nn.ReLU(),
        (torch.ones(2),),
        tmp_path / "relu.nnef.tgz",
        inference_target=TractNNEF.latest(),
    )
    assert not any(
        "requires the tract_onnx registry" in r.message for r in caplog.records
    )


def test_masked_select_runtime_broadcast(tmp_path):
    class M(torch.nn.Module):
        def forward(self, x, mask):
            return x.masked_select(mask)

    cases = [
        (torch.arange(3.0).reshape(1, 3), torch.tensor([[True], [False]])),
        (torch.arange(4.0).reshape(1, 4), torch.zeros(3, 1, dtype=torch.bool)),
        (torch.ones(1, 2), torch.ones(4, 1, dtype=torch.bool)),
        (torch.empty(1, 0), torch.ones(2, 1, dtype=torch.bool)),
    ]
    _check_dynamic(
        tmp_path,
        M(),
        cases,
        {"input_0": {1: "N"}, "input_1": {0: "B"}},
        TractNNEF.latest(),
    )


def test_nonzero_first_release():
    assert_outputs_close_nan_aware(
        Selection("nonzero"),
        (torch.tensor([0.0, 1.0, 0.0]),),
        TractNNEF("0.23.5"),
    )
