"""Explicit domains for the dynamic-axis requests that capture cannot infer."""

import pytest
import torch

from torch_to_nnef import (
    Frontend,
    TractNNEF,
    export_model_to_nnef,
    validate_export_inputs,
)
from torch_to_nnef.exceptions import (
    T2NErrorInvalidArgument,
    T2NErrorNotImplemented,
)
from torch_to_nnef.utils import torch_version

from .test_export_frontend import run_cases

pytestmark = pytest.mark.skipif(
    torch_version() < "2.6.0", reason="torch.export requires 2.6"
)


class ContractModel(torch.nn.Module):
    def __init__(self, case):
        super().__init__()
        self.case = case

    def forward(self, x):
        if self.case == "first_half":
            return x[..., : x.shape[-1] // 2]
        if self.case == "second_half":
            return x[..., x.shape[-1] // 2 :]
        if self.case == "last_three":
            return x[:, -3:]
        if self.case == "prefix":
            return x[:, :1000]
        if self.case == "repeat":
            return x.repeat(1, x.shape[-1])
        return x.unfold(1, 3, 1)


def _sample(case, length):
    shape = (2, length, 4) if case == "unfold_middle" else (2, length)
    return (torch.randn(shape),)


@pytest.mark.parametrize("frontend", [Frontend.JIT, Frontend.TORCH_EXPORT])
@pytest.mark.parametrize("case", ["first_half", "second_half"])
@pytest.mark.parametrize("parity", [0, 1])
def test_half_slice_parity_contract(tmp_path, frontend, case, parity):
    # Odd lengths are valid in eager too; parity is a capture restriction.
    lengths = [8 + parity, 4 + parity, 6 + parity, 12 + parity]
    dim = 2 * torch.export.Dim("half", min=2, max=6) + parity
    path = run_cases(
        tmp_path,
        ContractModel(case),
        [_sample(case, n) for n in lengths],
        frontend=frontend,
        shapes=({1: dim},) if frontend == Frontend.TORCH_EXPORT else None,
        axes={"input_0": {1: "S"}} if frontend == Frontend.JIT else None,
    )
    if frontend == Frontend.TORCH_EXPORT:
        for invalid in (2 + parity, 9 - parity, 14 + parity):
            with pytest.raises(T2NErrorInvalidArgument):
                validate_export_inputs(path, _sample(case, invalid))


@pytest.mark.parametrize("frontend", [Frontend.JIT, Frontend.TORCH_EXPORT])
@pytest.mark.parametrize(
    "case,bounds,lengths",
    [
        ("last_three", (3, 12), [8, 3, 4, 12]),
        ("prefix", (2, 999), [8, 2, 998, 999]),
        ("prefix", (1001, 1200), [1002, 1001, 1200]),
        ("repeat", (1, 12), [8, 1, 2, 12]),
        ("unfold_last", (3, 12), [8, 3, 4, 12]),
        ("unfold_middle", (4, 12), [8, 4, 5, 12]),
    ],
)
def test_qualified_dynamic_boundaries(
    tmp_path, frontend, case, bounds, lengths
):
    dim = torch.export.Dim("S", min=bounds[0], max=bounds[1])
    path = run_cases(
        tmp_path,
        ContractModel(case),
        [_sample(case, n) for n in lengths],
        frontend=frontend,
        shapes=({1: dim},) if frontend == Frontend.TORCH_EXPORT else None,
        axes={"input_0": {1: "S"}} if frontend == Frontend.JIT else None,
    )
    if frontend == Frontend.TORCH_EXPORT:
        for invalid in (bounds[0] - 1, bounds[1] + 1):
            with pytest.raises(T2NErrorInvalidArgument):
                validate_export_inputs(path, _sample(case, invalid))


@pytest.mark.parametrize("case", ["first_half", "second_half"])
@pytest.mark.parametrize("parity", [0, 1])
def test_derived_range_cannot_silently_narrow(tmp_path, case, parity):
    model = ContractModel(case)
    assert model(*_sample(case, 2 + parity)).shape[-1] >= 1
    dim = 2 * torch.export.Dim("half", min=1, max=6) + parity
    with pytest.raises(
        T2NErrorNotImplemented, match="narrowed requested shape contract"
    ):
        export_model_to_nnef(
            model,
            _sample(case, 8 + parity),
            tmp_path / "narrowed.nnef.tgz",
            TractNNEF.latest(),
            frontend=Frontend.TORCH_EXPORT,
            export_dynamic_shapes=({1: dim},),
        )


@pytest.mark.parametrize("case", ["unfold_last", "unfold_middle"])
def test_unfold_eager_minimum(case):
    model = ContractModel(case)
    assert model(*_sample(case, 3)).shape[1] == 1
    for length in (0, 1, 2):
        with pytest.raises(RuntimeError):
            model(*_sample(case, length))


def test_unfold_middle_minimum_export(tmp_path):
    # Keep the newer-PyTorch boundary regression visible separately from the
    # qualified min=4 contract. Only the known guard gets an expected failure.
    try:
        run_cases(
            tmp_path,
            ContractModel("unfold_middle"),
            [_sample("unfold_middle", n) for n in (8, 3, 4)],
            shapes=({1: torch.export.Dim("S", min=3, max=12)},),
        )
    except T2NErrorNotImplemented as exc:
        if "Constraints violated" in str(exc) and "4 <=" in str(exc):
            pytest.xfail(
                "PyTorch capture excludes unfold's valid single-window boundary"
            )
        raise


@pytest.mark.parametrize(
    "bounds,lengths",
    [
        ((2, 1000), [8, 999, 1000]),
        ((1000, 1200), [1001, 1000, 1200]),
    ],
)
def test_prefix_clamp_boundary(tmp_path, bounds, lengths):
    try:
        run_cases(
            tmp_path,
            ContractModel("prefix"),
            [_sample("prefix", n) for n in lengths],
            shapes=({1: torch.export.Dim("S", min=bounds[0], max=bounds[1])},),
        )
    except T2NErrorNotImplemented as exc:
        if "Constraints violated" in str(exc) and (
            "< 1000" in str(exc)
            or "!= 1000" in str(exc)
            or "<= 999" in str(exc)
        ):
            pytest.xfail(
                "PyTorch capture excludes the valid slice clamp boundary"
            )
        raise
