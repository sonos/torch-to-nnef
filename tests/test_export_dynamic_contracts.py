"""Explicit domains for the dynamic-axis requests that capture cannot infer."""

import tarfile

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
from torch_to_nnef.torch_graph.export_capture import size_oblivious_capture
from torch_to_nnef.utils import torch_version

from .test_export_frontend import run_cases
from .utils import TRACT_INFERENCES_TO_TESTS_APPROX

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


class RuntimeSplit(torch.nn.Module):
    def __init__(self, case):
        super().__init__()
        self.case = case

    def forward(self, x):
        length = x.shape[1]
        part = length // 2
        if self.case == "thirds":
            part = length // 3
            sizes = [part, part, length - 2 * part]
        elif self.case == "fixed_prefix":
            sizes = [1, length - 1]
        elif self.case == "empty":
            sizes = [0, part, length - part]
        else:
            sizes = [part, length - part]
        pieces = torch.split(x, sizes, dim=1)
        if self.case == "shared_shape":
            return (*pieces, torch.ones(2, 1).expand(2, part))
        return pieces


@pytest.mark.parametrize("frontend", [Frontend.JIT, Frontend.TORCH_EXPORT])
@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize(
    "case", ["halves", "thirds", "fixed_prefix", "empty", "shared_shape"]
)
def test_runtime_split_replay(tmp_path, frontend, target, case):
    lengths = (
        (12, 3, 4, 5, 7, 9, 13)
        if case == "thirds"
        else (12, 2, 3, 4, 5, 7, 9, 13)
    )
    run_cases(
        tmp_path,
        RuntimeSplit(case),
        [(torch.randn(2, n, 3),) for n in lengths],
        frontend=frontend,
        target=target,
        shapes=({1: torch.export.Dim.AUTO},)
        if frontend == Frontend.TORCH_EXPORT
        else None,
        axes={"input_0": {1: "S"}} if frontend == Frontend.JIT else None,
    )


@pytest.mark.parametrize("case", ["first_half", "second_half"])
def test_half_slice_inferred_contract(tmp_path, case):
    path = run_cases(
        tmp_path,
        ContractModel(case),
        [_sample(case, n) for n in (8, 2, 3, 7, 9, 12)],
        shapes=({1: torch.export.Dim.AUTO},),
    )
    # AUTO is explicitly requested; it infers a domain instead of promising
    # the caller's named range. Preserve that boundary in the host validator.
    for length in (0, 1):
        with pytest.raises(T2NErrorInvalidArgument):
            validate_export_inputs(path, _sample(case, length))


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


@pytest.mark.parametrize("frontend", [Frontend.JIT, Frontend.TORCH_EXPORT])
@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_runtime_split_empty_boundary(tmp_path, frontend, target):
    lengths = (
        (12, 2, 7) if frontend == Frontend.TORCH_EXPORT else (12, 2, 1, 0, 7)
    )
    path = run_cases(
        tmp_path,
        RuntimeSplit("thirds"),
        [(torch.randn(2, n, 3),) for n in lengths],
        frontend=frontend,
        target=target,
        shapes=({1: torch.export.Dim.AUTO},)
        if frontend == Frontend.TORCH_EXPORT
        else None,
        axes={"input_0": {1: "S"}} if frontend == Frontend.JIT else None,
    )
    if frontend == Frontend.TORCH_EXPORT:
        # AUTO's inferred domain still excludes these input lengths.
        for length in (0, 1):
            with pytest.raises(T2NErrorInvalidArgument):
                validate_export_inputs(path, (torch.randn(2, length, 3),))


@pytest.mark.parametrize(
    "length,expected", [(3, True), (4, False), (-3, False)]
)
def test_floor_division_host_condition(length, expected):
    import sympy
    from torch.utils._sympy.functions import FloorDiv

    from torch_to_nnef.export_contract import _evaluate
    from torch_to_nnef.torch_graph.export_shapes import expression_ast

    symbol = sympy.Symbol("s", integer=True)
    condition = sympy.Eq(FloorDiv(symbol, 2), 1)
    encoded = expression_ast(condition, {symbol: "S"})
    assert _evaluate(encoded, {"S": length}) is expected


def test_size_relations_proven_from_ranges():
    # Size-oblivious capture can emit these relations as runtime assertions.
    # Only those every requested size satisfies may enter the contract.
    import sympy
    from torch.utils._sympy.functions import FloorDiv
    from torch.utils._sympy.numbers import int_oo
    from torch.utils._sympy.value_ranges import ValueRanges

    from torch_to_nnef.torch_graph.export_shapes import _implied_by_ranges

    # Export sizes are positive symbols even when their range includes 0,
    # so a relation excluding only 0 folds to true before this check.
    s = sympy.Symbol("s", integer=True, positive=True)
    assert s - 1 >= 0
    unbounded = {s: ValueRanges(0, int_oo)}
    for relation in (FloorDiv(s, 2) <= s, s - FloorDiv(s, 3) >= 0, s >= 0):
        assert _implied_by_ranges(relation, unbounded)
    for relation in (
        s >= 2,
        FloorDiv(s, 2) >= 1,
        sympy.Eq(2 * FloorDiv(s, 2), s),
    ):
        assert not _implied_by_ranges(relation, unbounded)
    assert _implied_by_ranges(FloorDiv(s, 2) >= 1, {s: ValueRanges(2, 8)})


def test_dynamic_axes_range_cannot_silently_narrow(tmp_path, monkeypatch):
    # PyTorch rejects narrowing of a plain named Dim itself today. Validate
    # target.dynamic_axes requests like explicit Dims regardless.
    from torch.utils._sympy.value_ranges import ValueRanges

    from torch_to_nnef.torch_graph import export_frontend

    capture = export_frontend.capture_program

    def narrowed_capture(*args, **kwargs):
        program = capture(*args, **kwargs)
        for symbol, bounds in list(program.range_constraints.items()):
            program.range_constraints[symbol] = ValueRanges(5, bounds.upper)
        return program

    monkeypatch.setattr(export_frontend, "capture_program", narrowed_capture)
    with pytest.raises(
        T2NErrorNotImplemented, match="narrowed requested shape contract"
    ):
        export_model_to_nnef(
            torch.nn.Identity(),
            (torch.randn(1, 8),),
            tmp_path / "narrowed.nnef.tgz",
            TractNNEF.latest().with_dynamic_axes({"input_0": {1: "S"}}),
            input_names=["input_0"],
            output_names=["output_0"],
            frontend=Frontend.TORCH_EXPORT,
        )


@pytest.mark.skipif(
    size_oblivious_capture() is None,
    reason="PyTorch without size-oblivious capture specializes size one",
)
@pytest.mark.parametrize(
    "case,lengths",
    [
        ("first_half", (4, 0, 1, 2, 3, 5, 9)),
        ("second_half", (4, 0, 1, 2, 3, 5, 9)),
        ("last_three", (1, 0, 2, 3, 4, 9)),
        ("prefix", (1, 0, 2, 999, 1000, 1001, 1200)),
        ("repeat", (1, 0, 2, 3, 9)),
    ],
)
def test_dynamic_axes_keep_their_full_range(tmp_path, case, lengths):
    # target.dynamic_axes requests state no range: capture must not narrow
    # it, even from an example of length one, and every length replays.
    path = run_cases(
        tmp_path,
        ContractModel(case),
        [_sample(case, n) for n in lengths],
        axes={"input_0": {1: "S"}},
    )
    for length in (0, 1, 2, 5000):
        validate_export_inputs(path, _sample(case, length))


class SizeObliviousContract(torch.nn.Module):
    def __init__(self, case):
        super().__init__()
        self.case = case

    def forward(self, x, y):
        if self.case == "squeeze_axis":
            return torch.squeeze(x, 1) * 2
        if self.case == "squeeze_all":
            return x.squeeze() * 2
        return x + y


@pytest.mark.parametrize("case", ["squeeze_axis", "squeeze_all", "broadcast"])
def test_size_one_capture_keeps_the_first_error(tmp_path, case):
    # Size-oblivious capture assumes an axis of size one is not one: it
    # keeps squeezed axes and rejects broadcasting. Those retries must
    # leave the ordinary capture error and its suggested fix.
    with pytest.raises(
        T2NErrorNotImplemented, match=r"(?s)Constraints violated.*S = 1"
    ):
        run_cases(
            tmp_path,
            SizeObliviousContract(case),
            [(torch.randn(2, 1), torch.randn(2, 3))],
            axes={"input_0": {1: "S"}, "input_1": {1: "T"}},
        )


class HostOperatorContract(torch.nn.Module):
    def __init__(self, case):
        super().__init__()
        self.case = case

    def forward(self, x, lengths):
        value = lengths.max().item()
        condition = {
            "mod": lambda: value % 2 == 0,
            "floordiv": lambda: value // 2 >= 1,
            "or": lambda: (value == 0) | (value >= 2),
            "not": lambda: torch.sym_not(value == 3),
            "maximum": lambda: torch.sym_max(value, 1) <= 4,
            "minimum": lambda: torch.sym_min(value, 8) >= 2,
        }[self.case]()
        torch._check(condition)
        return x * 2


@pytest.mark.parametrize(
    "case,valid,invalid",
    [
        ("mod", [4, 0, 6], 3),
        ("floordiv", [2, 3], 1),
        ("or", [0, 2, 5], 1),
        ("not", [2, 4], 3),
        ("maximum", [0, 4], 5),
        ("minimum", [2, 9], 1),
    ],
)
def test_host_only_data_operators(tmp_path, case, valid, invalid):
    # These operators have no tract_assert syntax; only the host enforces them.
    x = torch.randn(1, 4)
    path = run_cases(
        tmp_path,
        HostOperatorContract(case),
        [(x, torch.tensor([value])) for value in valid],
    )
    with tarfile.open(path) as archive:
        graph = archive.extractfile("graph.nnef").read().decode()
    assert "%" not in graph
    with pytest.raises(T2NErrorInvalidArgument, match="data constraint"):
        validate_export_inputs(
            path, {"input_0": x, "input_1": torch.tensor([invalid])}
        )


def test_host_only_symbolic_operators():
    # Symbolic conditions using these operators reach the host evaluator
    # in SymPy form; none of them may become a Tract assertion.
    import sympy
    from torch.utils._sympy.functions import PythonMod

    from torch_to_nnef.export_contract import _evaluate
    from torch_to_nnef.torch_graph.export_shapes import (
        ExportShapeContract,
        expression_ast,
    )

    s = sympy.Symbol("s0", integer=True, positive=True)
    symbols = {s: "S"}
    for expression, valid, invalid in [
        (sympy.Eq(PythonMod(s, 2), 0), 4, 3),
        (sympy.Eq(sympy.Mod(s, 3), 1), 4, 3),
        (sympy.Le(sympy.Max(s, 2), 5), 5, 6),
        (sympy.Ge(sympy.Min(s, 9), 3), 3, 2),
        (sympy.Or(sympy.Eq(s, 1), sympy.Ge(s, 4)), 1, 2),
        (sympy.Not(sympy.Eq(s, 2), evaluate=False), 3, 2),
    ]:
        ast = expression_ast(expression, symbols)
        assert _evaluate(ast, {"S": valid})
        assert not _evaluate(ast, {"S": invalid})
        contract = object.__new__(ExportShapeContract)
        contract.symbols, contract.conditions, contract.assertions = (
            symbols,
            [],
            [],
        )
        contract.assert_shape(expression)
        assert contract.conditions == [ast]
        assert contract.assertions == []


class TwoSums(torch.nn.Module):
    def forward(self, x, y):
        return x.sum() + y.sum()


def test_automatic_symbols_avoid_requested_names(tmp_path):
    # An automatic axis must not reuse a name the caller gave another axis:
    # sharing one symbol would tie two independent lengths together.
    shapes = (
        {0: torch.export.Dim("export_1", min=2, max=10)},
        {0: torch.export.Dim.AUTO},
    )
    run_cases(
        tmp_path,
        TwoSums(),
        [(torch.randn(4), torch.randn(6)), (torch.randn(3), torch.randn(7))],
        shapes=shapes,
    )
