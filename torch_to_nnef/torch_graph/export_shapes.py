"""Translate torch.export shape contracts to explicit Tract input dimensions."""

import re

import nnef
import torch

from torch_to_nnef.exceptions import (
    T2NErrorInvalidArgument,
    T2NErrorNotImplemented,
)
from torch_to_nnef.torch_graph.export_assertions import data_assertions

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def export_shape_spec(args, names, dynamic_axes, explicit):
    """Build the dynamic shape spec for the capture wrapper's *args."""
    if explicit is not None:
        if dynamic_axes:
            raise T2NErrorInvalidArgument(
                "torch_export: use export_dynamic_shapes OR "
                "target.dynamic_axes, not both"
            )
        if not isinstance(explicit, (tuple, list)) or len(explicit) != len(
            args
        ):
            raise T2NErrorInvalidArgument(
                "export_dynamic_shapes must be a tuple "
                "matching flattened tensor inputs"
            )
        return (tuple(explicit),)
    if not dynamic_axes:
        return None
    if any(name not in names for name in dynamic_axes):
        raise T2NErrorInvalidArgument(
            "torch_export dynamic_axes must reference input names only"
        )
    symbols = {}
    specs = []
    for name, value in zip(names, args, strict=True):
        axes = {}
        for axis, symbol in dynamic_axes.get(name, {}).items():
            if not isinstance(axis, int) or not 0 <= axis < value.ndim:
                raise T2NErrorInvalidArgument(
                    f"Invalid dynamic axis {name}[{axis}]"
                )
            if not isinstance(symbol, str) or not _IDENTIFIER.fullmatch(symbol):
                raise T2NErrorInvalidArgument(
                    f"Invalid dynamic symbol {symbol!r}"
                )
            if symbol not in symbols:
                symbols[symbol] = torch.export.Dim(symbol)
            axes[axis] = symbols[symbol]
        specs.append(axes or None)
    return (tuple(specs),)


def expression_text(expression, symbols):
    """Print integer polynomials and comparisons supported by Tract."""
    # pylint: disable=too-many-return-statements
    import sympy  # pylint: disable=import-outside-toplevel

    if expression is sympy.true:
        return "1 == 1"
    if expression is sympy.false:
        return "1 == 0"
    if expression.is_Integer:
        return str(int(expression))
    if expression.is_Symbol:
        if expression not in symbols:
            raise T2NErrorNotImplemented(
                f"Unbound export shape symbol {expression}"
            )
        return symbols[expression]
    if expression.func in (sympy.Add, sympy.Mul):
        separator = " + " if expression.func is sympy.Add else " * "
        return (
            "("
            + separator.join(
                expression_text(x, symbols) for x in expression.args
            )
            + ")"
        )
    if (
        expression.func is sympy.Pow
        and expression.args[1].is_Integer
        and 0 <= int(expression.args[1]) <= 4
    ):
        return (
            "("
            + " * ".join(
                [expression_text(expression.args[0], symbols)]
                * int(expression.args[1])
            )
            + ")"
            if expression.args[1]
            else "1"
        )
    if getattr(expression, "is_Relational", False):
        return (
            f"{expression_text(expression.lhs, symbols)} "
            f"{expression.rel_op} "
            f"{expression_text(expression.rhs, symbols)}"
        )
    raise T2NErrorNotImplemented(
        f"Unsupported export shape expression {expression}"
    )


def expression_ast(expression, symbols):
    # pylint: disable=import-outside-toplevel
    import sympy
    from torch.utils._sympy.functions import FloorDiv, PythonMod

    if expression in (sympy.true, sympy.false):
        return bool(expression)
    if expression.is_Integer:
        return int(expression)
    if expression.is_Symbol:
        return symbols[expression]
    operations = {
        FloorDiv: "floordiv",
        sympy.Add: "add",
        sympy.Mul: "mul",
        sympy.Eq: "eq",
        sympy.Ne: "ne",
        sympy.Lt: "lt",
        sympy.Le: "le",
        sympy.Gt: "gt",
        sympy.Ge: "ge",
        sympy.And: "and",
        sympy.Or: "or",
        sympy.Not: "not",
        sympy.Mod: "mod",
        PythonMod: "mod",
        sympy.Max: "maximum",
        sympy.Min: "minimum",
    }
    if expression.func not in operations:
        raise T2NErrorNotImplemented(
            f"Unsupported host shape condition {expression}"
        )
    return [
        operations[expression.func],
        *[expression_ast(x, symbols) for x in expression.args],
    ]


def _requested_names(requested_axes, requested_shapes):
    names = {
        value
        for axes in (requested_axes or {}).values()
        for value in axes.values()
        if isinstance(value, str)
    }
    for spec in requested_shapes or ():
        values = spec.values() if isinstance(spec, dict) else spec or ()
        for request in values:
            root = getattr(request, "root", request)
            names.add(getattr(root, "__name__", ""))
    return {name for name in names if _IDENTIFIER.fullmatch(name)}


def _implied_by_ranges(expression, ranges):
    """Prove a shape relation from symbol ranges alone.

    Interval bounds lose that both sides of S // 2 <= S hold the same S.
    With one floor division by k, writing S = k * q + r with 0 <= r < k and
    comparing the difference with zero keeps that correlation. A relation
    left unproven is treated as narrowing.
    """
    # pylint: disable=import-outside-toplevel
    import sympy
    from torch.utils._sympy.functions import FloorDiv
    from torch.utils._sympy.value_ranges import ValueRanges, bound_sympy

    def proven(relation, domain):
        return bound_sympy(relation, domain).lower is sympy.true

    if proven(expression, ranges):
        return True
    if not getattr(expression, "is_Relational", False):
        return False
    divisions = {division.args for division in expression.atoms(FloorDiv)}
    if len(divisions) != 1:
        return False
    ((symbol, divisor),) = divisions
    if not (
        symbol.is_Symbol
        and symbol in ranges
        and divisor.is_Integer
        and int(divisor) > 0
    ):
        return False
    quotient = sympy.Dummy("quotient", integer=True)
    remainder = sympy.Dummy("remainder", integer=True)
    difference = (expression.lhs - expression.rhs).subs(
        FloorDiv(symbol, divisor), quotient
    )
    difference = sympy.expand(
        difference.subs(symbol, divisor * quotient + remainder)
    )
    bounds = ranges[symbol]
    upper = bounds.upper
    domain = {
        **{other: value for other, value in ranges.items() if other != symbol},
        quotient: ValueRanges(
            bounds.lower // divisor,
            upper // divisor if upper.is_Integer else upper,
        ),
        remainder: ValueRanges(0, int(divisor) - 1),
    }
    return proven(expression.func(difference, 0), domain)


class ExportShapeContract:
    """Preserve input expressions, shared symbols and shape constraints."""

    size_oblivious = False

    def __init__(
        self,
        program,
        args,
        names,
        requested_axes,
        requested_shapes=None,
        *,
        size_oblivious=False,
    ):
        self.size_oblivious = size_oblivious
        self.symbols = {}
        self._reserved = _requested_names(requested_axes, requested_shapes)
        self.values = {}
        self.axes = {}
        self.assertions = []
        self.input_exprs = []
        self.conditions = []
        self.manifest_inputs = []
        self.range_constraints = program.range_constraints
        placeholders = [n for n in program.graph.nodes if n.op == "placeholder"]
        user_nodes = [
            n
            for n, s in zip(
                placeholders, program.graph_signature.input_specs, strict=True
            )
            if s.kind.name == "USER_INPUT"
        ]
        # Keep explicit Dim/root names so external shape assertions refer to
        # the same symbols, including derived dimensions. AUTO gets local names.
        for index, (node, name) in enumerate(
            zip(user_nodes, names, strict=True)
        ):
            for axis, dim in enumerate(node.meta["val"].shape):
                if not isinstance(dim, torch.SymInt):
                    continue
                expr = dim.node.expr
                preferred = (
                    requested_axes.get(name, {}).get(axis)
                    if expr.is_Symbol
                    else None
                )
                if requested_shapes and requested_shapes[index] is not None:
                    spec = requested_shapes[index]
                    request = (
                        spec.get(axis) if isinstance(spec, dict) else spec[axis]
                    )
                    root = getattr(request, "root", request)
                    candidate = getattr(root, "__name__", "")
                    if _IDENTIFIER.fullmatch(candidate):
                        preferred = candidate
                symbols = list(expr.free_symbols)
                if len(symbols) == 1 and symbols[0] not in self.symbols:
                    self.symbols[symbols[0]] = preferred or self._fresh_symbol()
        (
            self.data_conditions,
            self.scalar_bindings,
            self.host_asserts,
        ) = data_assertions(program, dict(zip(user_nodes, names, strict=True)))
        self._input_expressions(user_nodes, args, names, requested_axes)
        self._manifest_inputs(user_nodes, args, names)
        self._validate_requested_ranges(user_nodes, names, requested_shapes)
        self._bounds()

    def _fresh_symbol(self):
        """Name an automatic dimension without reusing a requested name."""
        taken = self._reserved | set(self.symbols.values())
        index = len(self.symbols)
        while f"export_{index}" in taken:
            index += 1
        return f"export_{index}"

    def _input_expressions(self, user_nodes, args, names, requested_axes):
        for node, actual, name in zip(user_nodes, args, names, strict=True):
            for axis, dim in enumerate(node.meta["val"].shape):
                if (
                    not isinstance(dim, torch.SymInt)
                    or dim.node.expr.is_Integer
                ):
                    # If capture specialized an explicitly dynamic axis, fail.
                    if axis in requested_axes.get(name, {}):
                        raise T2NErrorNotImplemented(
                            f"Capture specialized dynamic axis {name}[{axis}]"
                        )
                    continue
                expr = dim.node.expr
                for symbol in sorted(expr.free_symbols, key=str):
                    if symbol not in self.symbols:
                        self.symbols[symbol] = self._fresh_symbol()
                self.input_exprs.append((name, axis, expr))
                self._bind_example(expr, int(actual.shape[axis]))
                self.axes.setdefault(name, {})[axis] = expression_text(
                    expr, self.symbols
                )

    def _validate_requested_ranges(self, nodes, names, specs):
        """Reject silently tightened named/derived Dim ranges from capture.

        AUTO and other inference hints deliberately permit specialization.
        Named Dim contracts do not; in particular a derived root requested
        with min=1 can otherwise be silently raised to 2 by PyTorch.
        """
        if specs is None:
            return
        # pylint: disable-next=import-outside-toplevel
        from torch.utils._sympy.value_ranges import bound_sympy

        for node, name, spec in zip(nodes, names, specs, strict=True):
            if spec is None:
                continue
            axes = spec.items() if isinstance(spec, dict) else enumerate(spec)
            for axis, requested in axes:
                # PyTorch 2.6 represents Dim as a named class; newer versions
                # use named objects. Inference hints have no __name__.
                if not hasattr(requested, "__name__") or not hasattr(
                    requested, "min"
                ):
                    continue
                actual = node.meta["val"].shape[axis]
                if isinstance(actual, int):
                    raise T2NErrorNotImplemented(
                        "Capture specialized requested dynamic axis "
                        f"{name}[{axis}]"
                    )
                bounds = bound_sympy(actual.node.expr, self.range_constraints)
                if bounds.lower > requested.min or bounds.upper < requested.max:
                    raise T2NErrorNotImplemented(
                        "Capture narrowed requested shape contract "
                        f"{name}[{axis}]: "
                        f"requested [{requested.min}, {requested.max}], "
                        f"captured [{bounds.lower}, {bounds.upper}]"
                    )

    def _bind_example(self, expr, actual):
        import sympy  # pylint: disable=import-outside-toplevel

        solved = sympy.solve(
            expr - actual,
            list(expr.free_symbols),
            dict=True,
        )
        if len(solved) == 1:
            for symbol, value in solved[0].items():
                if value.is_Integer:
                    previous = self.values.setdefault(symbol, int(value))
                    if previous != int(value):
                        raise T2NErrorInvalidArgument(
                            "Inconsistent symbolic example dimensions"
                        )

    def _manifest_inputs(self, user_nodes, args, names):
        for node, actual, name in zip(user_nodes, args, names, strict=True):
            dims = []
            for dim in node.meta["val"].shape:
                if isinstance(dim, int):
                    dims.append(dim)
                    continue
                expr = dim.node.expr
                if expr.is_Integer:
                    dims.append(int(expr))
                    continue
                if len(expr.free_symbols) != 1:
                    raise T2NErrorNotImplemented(
                        f"Host validation needs affine input dimensions: {expr}"
                    )
                symbol = next(iter(expr.free_symbols))
                scale = expr.diff(symbol)
                offset = expr.subs(symbol, 0)
                if (
                    not scale.is_Integer
                    or int(scale) <= 0
                    or not offset.is_Integer
                ):
                    raise T2NErrorNotImplemented(
                        f"Non-affine input dimension: {expr}"
                    )
                dims.append(
                    {
                        "symbol": self.symbols[symbol],
                        "scale": int(scale),
                        "offset": int(offset),
                    }
                )
            self.manifest_inputs.append(
                {
                    "name": name,
                    "dtype": str(actual.dtype).removeprefix("torch."),
                    "shape": dims,
                }
            )

    def _bounds(self):
        import sympy  # pylint: disable=import-outside-toplevel

        for symbol, bounds in self.range_constraints.items():
            if not symbol.free_symbols.issubset(self.symbols):
                # Data-dependent output ranges do not constrain user inputs.
                continue
            text = expression_text(symbol, self.symbols)
            for bound, relation in ((bounds.lower, ">="), (bounds.upper, "<=")):
                if getattr(bound, "is_Integer", False):
                    # Tract parses signed i64 literals. Keep larger bounds
                    # in the host contract instead of emitting invalid NNEF.
                    if -(2**63) <= int(bound) < 2**63:
                        self.assertions.append(
                            f"{text} {relation} {int(bound)}"
                        )
                    # Symbol assumptions must not erase a host input check:
                    # SymPy simplifies positive_symbol >= 1 to True.
                    condition = (
                        sympy.Ge(symbol, bound, evaluate=False)
                        if relation == ">="
                        else sympy.Le(symbol, bound, evaluate=False)
                    )
                    self.conditions.append(
                        expression_ast(condition, self.symbols)
                    )
                elif str(bound) not in ("int_oo", "-int_oo", "oo", "-oo"):
                    raise T2NErrorNotImplemented(
                        f"Unsupported export bound {bound}"
                    )

    def assert_shape(self, condition, host_checked=False):
        """Record a shape assertion for Tract and the host contract.

        host_checked marks assertions already kept as host data conditions
        from FX provenance; their unbacked symbols need no symbolic proof.
        """
        import sympy  # pylint: disable=import-outside-toplevel

        expression = (
            condition.node.expr
            if isinstance(condition, torch.SymBool)
            else sympy.sympify(condition)
        )
        if not expression.free_symbols.issubset(self.symbols):
            # pylint: disable-next=import-outside-toplevel
            from torch.utils._sympy.value_ranges import bound_sympy

            proven = bound_sympy(expression, self.range_constraints)
            if host_checked or (
                proven.lower is sympy.true and proven.upper is sympy.true
            ):
                return
            raise T2NErrorNotImplemented(
                f"Cannot validate data-dependent assertion: {expression}"
            )
        if self.size_oblivious:
            self._reject_narrowing_assertion(expression)
        self.conditions.append(expression_ast(expression, self.symbols))
        # Floor division has exact integer semantics in the host evaluator;
        # Tract dimension algebra must not reinterpret it as a fraction.
        # Modulo, min/max and boolean disjunction or negation have no Tract
        # assertion syntax either: keep all of them host-only.
        # pylint: disable-next=import-outside-toplevel
        from torch.utils._sympy.functions import FloorDiv, PythonMod

        if expression.has(
            FloorDiv,
            PythonMod,
            sympy.Mod,
            sympy.Max,
            sympy.Min,
            sympy.Or,
            sympy.Not,
        ):
            return
        if expression.func is sympy.And:
            self.assertions.extend(
                expression_text(x, self.symbols) for x in expression.args
            )
        else:
            self.assertions.append(expression_text(expression, self.symbols))

    def _reject_narrowing_assertion(self, expression):
        """Reject an input size assertion the captured ranges do not imply.

        Size-oblivious capture keeps a size guard it cannot prove as a
        runtime assertion instead of rejecting the request, which would
        silently exclude requested sizes from the contract.
        """
        if not _implied_by_ranges(expression, self.range_constraints):
            import sympy  # pylint: disable=import-outside-toplevel

            named = expression.xreplace(
                {
                    symbol: sympy.Symbol(name)
                    for symbol, name in self.symbols.items()
                }
            )
            raise T2NErrorNotImplemented(
                "Capture narrowed requested shape contract with runtime "
                f"assertion {named}"
            )

    def manifest(self):
        return {
            "version": 2 if self.data_conditions else 1,
            "data_constraints": self.data_conditions,
            "frontend": "torch_export",
            "torch_version": str(torch.__version__),
            "runtime_validation": "host",
            "inputs": self.manifest_inputs,
            "constraints": self.conditions,
        }

    def apply(self, nnef_graph, extensions):
        for tensor in nnef_graph.inputs:
            if tensor.name not in self.axes:
                continue
            op = tensor.producers[0]
            shape = list(op.attribs["shape"])
            for axis, expression in self.axes[tensor.name].items():
                shape[axis] = nnef.Identifier(expression)
            op.attribs["shape"] = shape
        extensions.extend(
            f"tract_symbol {name}" for name in self.symbols.values()
        )
        extensions.extend(
            f"tract_assert {text}" for text in dict.fromkeys(self.assertions)
        )
