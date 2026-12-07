"""Masked writes consume source in logical, broadcast-mask order."""

import numpy as np
import pytest
import torch

from tests.proptest.comparator import (
    ProptestComparatorError,
    assert_outputs_close_nan_aware,
    run_tract,
)
from tests.test_symbolic_window_ops import _check_dynamic
from torch_to_nnef import TractNNEF, export_model_to_nnef
from torch_to_nnef.exceptions import (
    T2NErrorIOPytorchTractNotISO,
    T2NErrorNotImplemented,
)
from torch_to_nnef.inference_target.tract import TractCheckTolerance


class MaskedScatter(torch.nn.Module):
    def __init__(self, inplace=False):
        super().__init__()
        self.inplace = inplace

    def forward(self, x, mask, source):
        if self.inplace:
            return x.clone().masked_scatter_(mask, source)
        return x.masked_scatter(mask, source)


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
        torch.bool,
    ],
)
@pytest.mark.parametrize("pattern", ["mixed", "false", "true"])
@pytest.mark.parametrize("inplace", [False, True])
def test_masked_scatter(dtype, pattern, inplace):
    x = torch.arange(6).reshape(2, 3).to(dtype)
    mask = torch.tensor([[True, False, True]])
    if pattern != "mixed":
        mask.fill_(pattern == "true")
    # All-false must work with an empty source. Other cases include extras.
    source = torch.arange(10, 18).reshape(2, 4).t().to(dtype)
    if pattern == "false":
        source = torch.empty(0, dtype=dtype)
    assert_outputs_close_nan_aware(
        MaskedScatter(inplace),
        (x, mask, source),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize(
    "case",
    [
        "expand_input",
        "noncontiguous",
        "scalar",
        "empty",
        "nan_inf",
        "large_int",
    ],
)
def test_masked_scatter_edge_cases(case):
    if case == "expand_input":
        inputs = (
            torch.arange(3.0),
            torch.tensor([[True], [False]]),
            torch.arange(5.0),
        )
    elif case == "noncontiguous":
        inputs = (
            torch.arange(12.0).reshape(3, 4).t(),
            torch.eye(3, 4, dtype=torch.bool).t(),
            torch.arange(12.0).reshape(3, 4).t(),
        )
    elif case == "scalar":
        inputs = (torch.tensor(7.0), torch.tensor(True), torch.tensor(9.0))
    elif case == "empty":
        inputs = (torch.empty(0, 3), torch.tensor(True), torch.empty(0))
    elif case == "large_int":
        inputs = (
            torch.tensor([2**60, -(2**60)]),
            torch.tensor([False, True]),
            torch.tensor([2**60 + 1]),
        )
    else:
        inputs = (
            torch.tensor([float("nan"), float("inf"), -float("inf")]),
            torch.tensor([False, True, True]),
            torch.tensor([float("nan"), float("inf")]),
        )
    assert_outputs_close_nan_aware(
        MaskedScatter(),
        inputs,
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize("shape", [(2, 0), (2, 0, 3), (2, 3, 0), (0, 2, 0)])
@pytest.mark.parametrize("version", TractNNEF.OFFICIAL_SUPPORTED_VERSIONS)
def test_masked_scatter_empty_axes(shape, version):
    assert_outputs_close_nan_aware(
        MaskedScatter(),
        (torch.empty(shape), torch.tensor(True), torch.empty(0)),
        TractNNEF(version),
        tolerance=TractCheckTolerance.EXACT,
    )


def test_masked_scatter_empty_broadcast_input():
    assert_outputs_close_nan_aware(
        MaskedScatter(),
        (
            torch.ones(2, 1, 3),
            torch.empty(1, 0, 1, dtype=torch.bool),
            torch.empty(0),
        ),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


def test_masked_scatter_dynamic_with_static_empty_axis(tmp_path):
    cases = [
        (torch.empty(batch, 0, 3), torch.tensor(True), torch.empty(0))
        for batch in (2, 4, 0)
    ]
    _check_dynamic(
        tmp_path,
        MaskedScatter(),
        cases,
        {"input_0": {0: "B"}},
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("trace_index", [0, 1, 3, 4])
def test_masked_scatter_dynamic_sizes_and_values(tmp_path, trace_index):
    cases = []
    for batch, length, active in [
        (2, 3, True),
        (1, 5, False),
        (4, 2, True),
        (0, 3, False),
        (2, 0, False),
        (0, 0, False),
    ]:
        x = torch.arange(batch * length, dtype=torch.float32).reshape(
            batch, length
        )
        mask = torch.arange(length).remainder(2).eq(0).reshape(1, length)
        if not active:
            mask.fill_(False)
        count = int(mask.expand_as(x).sum())
        source = torch.arange(count, dtype=torch.float32) + 100
        cases.append((x, mask, source))
    # Trace with a populated source, an empty source, or an empty output.
    cases = cases[trace_index:] + cases[:trace_index]
    _check_dynamic(
        tmp_path,
        MaskedScatter(),
        cases,
        {"input_0": {0: "B", 1: "S"}, "input_1": {1: "S"}, "input_2": {0: "N"}},
        TractNNEF.latest(),
    )


def test_masked_scatter_dynamic_broadcast_input(tmp_path):
    cases = []
    for batch, length in [(2, 3), (4, 1), (1, 5)]:
        x = torch.arange(length, dtype=torch.float32)
        mask = torch.arange(batch).remainder(2).eq(0).reshape(batch, 1)
        count = int(mask.sum()) * length
        cases.append((x, mask, torch.arange(count, dtype=torch.float32)))
    _check_dynamic(
        tmp_path,
        MaskedScatter(),
        cases,
        {"input_0": {0: "S"}, "input_1": {0: "B"}, "input_2": {0: "N"}},
        TractNNEF.latest(),
    )


def test_masked_scatter_insufficient_runtime_source(tmp_path):
    model = MaskedScatter()
    x = torch.zeros(4)
    mask = torch.tensor([True, False, True, False])
    source = torch.tensor([10.0, 20.0])
    target = TractNNEF.latest()
    archive = tmp_path / "model.nnef.tgz"
    export_model_to_nnef(
        model=model,
        args=(x, mask, source),
        file_path_export=archive,
        input_names=["x", "mask", "source"],
        output_names=["output"],
        inference_target=target,
    )
    bad_mask = torch.ones(4, dtype=torch.bool)
    with pytest.raises(RuntimeError, match="source"):
        model(x, bad_mask, source)
    inputs = tmp_path / "inputs.npz"
    np.savez(inputs, x=x.numpy(), mask=bad_mask.numpy(), source=source.numpy())
    with pytest.raises(ProptestComparatorError, match="(?i)(bounds|index)"):
        run_tract(
            target.tract_cli.run_save_outputs_cmd_str(
                archive, inputs, tmp_path / "outputs.npz"
            )
        )


@pytest.mark.parametrize("version", TractNNEF.OFFICIAL_SUPPORTED_VERSIONS)
def test_masked_scatter_supported_targets(version):
    assert_outputs_close_nan_aware(
        MaskedScatter(),
        (
            torch.tensor([2**60, 2**60]),
            torch.tensor([False, True]),
            torch.tensor([2**60 + 1]),
        ),
        TractNNEF(version),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize("version", TractNNEF.OFFICIAL_SUPPORTED_VERSIONS)
def test_masked_scatter_mixed_dtypes_in_one_graph(version):
    class MixedMaskedScatter(torch.nn.Module):
        def forward(self, real, integer, boolean, mask, source):
            return (
                real.masked_scatter(mask, source),
                integer.masked_scatter(mask, integer.flip([0])),
                boolean.masked_scatter(mask, ~boolean),
            )

    assert_outputs_close_nan_aware(
        MixedMaskedScatter(),
        (
            torch.tensor([1.5, 2.5, 3.5]),
            torch.tensor([2**60 + 1, -(2**60), 2**60 + 3]),
            torch.tensor([True, False, True]),
            torch.tensor([True, False, True]),
            torch.tensor([4.5, 5.5, 6.5]),
        ),
        TractNNEF(version),
        tolerance=TractCheckTolerance.EXACT,
    )


@pytest.mark.parametrize("version", TractNNEF.OFFICIAL_SUPPORTED_VERSIONS)
def test_masked_scatter_dynamic_supported_targets(tmp_path, request, version):
    if str(version) == "0.22.1":
        request.node.add_marker(
            pytest.mark.xfail(
                strict=True,
                raises=T2NErrorIOPytorchTractNotISO,
                reason="Tract 0.22.1 misinterprets symbolic slice end=0",
            )
        )
    cases = [
        (
            torch.zeros(b, s),
            torch.ones(b, s, dtype=torch.bool),
            torch.arange(b * s, dtype=torch.float32),
        )
        for b, s in [(2, 3), (3, 2)]
    ]
    try:
        _check_dynamic(
            tmp_path,
            MaskedScatter(),
            cases,
            {
                "input_0": {0: "B", 1: "S"},
                "input_1": {0: "B", 1: "S"},
                "input_2": {0: "N"},
            },
            TractNNEF(version),
        )
    except T2NErrorIOPytorchTractNotISO as exc:
        assert "Invalid range 1..0" in str(exc)
        raise


@pytest.mark.parametrize("version", TractNNEF.OFFICIAL_SUPPORTED_VERSIONS)
@pytest.mark.parametrize("mask", [[True, False, True], [False] * 3, [True] * 3])
@pytest.mark.xfail(
    strict=True,
    raises=ProptestComparatorError,
    reason="Tract scan propagates full constant counts into its scalar body",
)
def test_masked_scatter_constant_input_and_mask(version, mask):
    class ConstantMaskedScatter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("x", torch.zeros(3))
            self.register_buffer("mask", torch.tensor(mask))

        def forward(self, source):
            return self.x.masked_scatter(self.mask, source)

    try:
        assert_outputs_close_nan_aware(
            ConstantMaskedScatter(),
            (torch.arange(3.0),),
            TractNNEF(version),
            tolerance=TractCheckTolerance.EXACT,
        )
    except ProptestComparatorError as exc:
        assert "body input 1 is 1,I64 and body output 0 is 4,I64" in str(exc)
        raise


def test_masked_scatter_complex_is_explicitly_unsupported(tmp_path):
    with pytest.raises(T2NErrorNotImplemented, match="masked_scatter.*complex"):
        export_model_to_nnef(
            model=MaskedScatter(),
            args=(
                torch.ones(2, dtype=torch.complex64),
                torch.tensor([True, False]),
                torch.ones(1, dtype=torch.complex64),
            ),
            file_path_export=tmp_path / "model.nnef.tgz",
            inference_target=TractNNEF.latest(),
        )
