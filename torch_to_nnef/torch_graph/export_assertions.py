"""Keep tensor-derived export assertions as explicit host checks."""

import logging
import operator

import torch

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.op.namespaces import T2N_EXPORT_FX_PREFIX

LOGGER = logging.getLogger(__name__)

_SCALARS = {"aten.item.default", "aten._local_scalar_dense.default"}
_OPERATORS = {
    operator.add: "add",
    operator.sub: "sub",
    operator.mul: "mul",
    operator.eq: "eq",
    operator.ne: "ne",
    operator.lt: "lt",
    operator.le: "le",
    operator.gt: "gt",
    operator.ge: "ge",
    operator.mod: "mod",
    operator.floordiv: "floordiv",
    operator.and_: "and",
    operator.or_: "or",
}
# Doctest collection imports this module on legacy JIT-only PyTorch, which
# lacks these symbolic helpers; the export frontend requires PyTorch >= 2.6.
for _name, _operation in (
    ("sym_not", "not"),
    ("sym_max", "maximum"),
    ("sym_min", "minimum"),
):
    if hasattr(torch, _name):
        _OPERATORS[getattr(torch, _name)] = _operation


def _data_dependent_nodes(program, inputs):
    """Return FX nodes whose value derives from an input's tensor data.

    FX graphs are topologically ordered, so one forward pass suffices. It is
    linear in graph size, unlike a per-assertion ancestor walk which revisits
    residual branches exponentially, and it needs no recursion on deep models.
    """
    reads, dependent = set(), set()
    for node in program.graph.nodes:
        parents = node.all_input_nodes
        if node in inputs or (
            str(node.target)
            not in ("aten.sym_size.int", "aten.sym_numel.default")
            and any(parent in reads for parent in parents)
        ):
            reads.add(node)
        if (str(node.target) in _SCALARS and node in reads) or any(
            parent in dependent for parent in parents
        ):
            dependent.add(node)
    return dependent


def _host_expression(value, inputs, constants=None):
    if isinstance(value, (int, float, bool)):
        return value
    if not isinstance(value, torch.fx.Node):
        raise T2NErrorNotImplemented(
            f"Unsupported host assertion operand: {value!r}"
        )
    if value in inputs:
        return ["input", inputs[value]]
    if constants and value in constants:
        tensor = constants[value].detach().cpu()
        return [
            "literal",
            tensor.tolist(),
            str(tensor.dtype).removeprefix("torch."),
        ]
    name = str(value.target)
    if name in (
        "aten.lift_fresh_copy.default",
        "aten.detach.default",
        "aten.clone.default",
        "aten.alias.default",
    ):
        return _host_expression(value.args[0], inputs, constants)

    if value.target in _OPERATORS:
        op = _OPERATORS[value.target]
    elif name in _SCALARS:
        op = "item"
    elif name == "aten.max.default":
        op = "max"
    elif name == "aten.sym_size.int":
        op = "dim"
    else:
        raise T2NErrorNotImplemented(
            f"Cannot validate data-dependent export assertion: {value.target}"
        )
    return [
        op,
        *[_host_expression(arg, inputs, constants) for arg in value.args],
    ]


def _input_extent(value, inputs):
    return isinstance(value, int) or (
        isinstance(value, torch.fx.Node)
        and str(value.target) == "aten.sym_size.int"
        and value.args[0] in inputs
    )


def data_assertions(program, inputs):
    """Return host conditions, scalar-to-shape equalities and their asserts.

    The third value holds the assertion nodes recorded as host conditions;
    symbolic validation must not reject them again for unbacked symbols.

    Use FX provenance: symbolic metadata may already have substituted a
    tensor-derived value with a shape symbol, making an equality look true.
    """
    conditions = []
    bindings = {}
    host_asserts = set()
    dependent = _data_dependent_nodes(program, inputs)
    placeholders = [
        node for node in program.graph.nodes if node.op == "placeholder"
    ]
    constants = {}
    for node, spec in zip(
        placeholders, program.graph_signature.input_specs, strict=True
    ):
        if spec.kind.name in ("PARAMETER", "BUFFER", "CONSTANT_TENSOR"):
            source = (
                program.state_dict
                if spec.target in program.state_dict
                else program.constants
            )
            constants[node] = source[spec.target]
    for node in program.graph.nodes:
        if str(node.target) in (
            T2N_EXPORT_FX_PREFIX + "quantile.default",
            T2N_EXPORT_FX_PREFIX + "bincount.default",
        ):
            quantile = (
                str(node.target) == T2N_EXPORT_FX_PREFIX + "quantile.default"
            )
            value = node.args[1] if quantile else node.args[0]
            try:
                expr = _host_expression(value, inputs, constants)
            except T2NErrorNotImplemented:
                # Computed in the graph: nothing to check before the run,
                # as with the JIT frontend.
                LOGGER.warning(
                    "%s operand is computed in the graph: its domain is not "
                    "checked by the host contract",
                    node.target,
                )
                continue
            conditions.append(["all", ["ge", expr, 0]])
            if quantile:
                conditions.append(["all", ["le", expr, 1]])
            continue
        if str(node.target) != "aten._assert_scalar.default":
            continue
        condition = node.args[0]
        if not isinstance(condition, torch.fx.Node) or (
            condition not in dependent
        ):
            continue
        conditions.append(_host_expression(condition, inputs))
        host_asserts.add(node)
        if condition.target is operator.eq:
            left, right = condition.args
            for scalar, shape in ((left, right), (right, left)):
                if (
                    isinstance(scalar, torch.fx.Node)
                    and str(scalar.target) in _SCALARS
                    and _input_extent(shape, inputs)
                ):
                    bindings[scalar] = shape
    return conditions, bindings, host_asserts
