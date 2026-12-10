"""Keep tensor-derived export assertions as explicit host checks."""

import operator

import torch

from torch_to_nnef.exceptions import T2NErrorNotImplemented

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
}


def _reads_input_data(value, inputs):
    if not isinstance(value, torch.fx.Node):
        return False
    if value in inputs:
        return True
    if str(value.target) in ("aten.sym_size.int", "aten.sym_numel.default"):
        return False
    return any(_reads_input_data(arg, inputs) for arg in value.all_input_nodes)


def _data_dependent(value, inputs):
    return isinstance(value, torch.fx.Node) and (
        (str(value.target) in _SCALARS and _reads_input_data(value, inputs))
        or any(_data_dependent(arg, inputs) for arg in value.all_input_nodes)
    )


def _host_expression(value, inputs):
    if isinstance(value, (int, bool)):
        return value
    if not isinstance(value, torch.fx.Node):
        raise T2NErrorNotImplemented(
            f"Unsupported host assertion operand: {value!r}"
        )
    if value in inputs:
        return ["input", inputs[value]]
    name = str(value.target)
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
    return [op, *[_host_expression(arg, inputs) for arg in value.args]]


def _input_extent(value, inputs):
    return isinstance(value, int) or (
        isinstance(value, torch.fx.Node)
        and str(value.target) == "aten.sym_size.int"
        and value.args[0] in inputs
    )


def data_assertions(program, inputs):
    """Return host conditions and scalar-to-shape equalities they enforce.

    Use FX provenance: symbolic metadata may already have substituted a
    tensor-derived value with a shape symbol, making an equality look true.
    """
    conditions = []
    bindings = {}
    for node in program.graph.nodes:
        if str(node.target) != "aten._assert_scalar.default":
            continue
        condition = node.args[0]
        if not _data_dependent(condition, inputs):
            continue
        conditions.append(_host_expression(condition, inputs))
        if condition.target is operator.eq:
            left, right = condition.args
            for scalar, shape in ((left, right), (right, left)):
                if (
                    isinstance(scalar, torch.fx.Node)
                    and str(scalar.target) in _SCALARS
                    and _input_extent(shape, inputs)
                ):
                    bindings[scalar] = shape
    return conditions, bindings
