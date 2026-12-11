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
    """Return host conditions and scalar-to-shape equalities they enforce.

    Use FX provenance: symbolic metadata may already have substituted a
    tensor-derived value with a shape symbol, making an equality look true.
    """
    conditions = []
    bindings = {}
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
            "torch_to_nnef_export.quantile.default",
            "torch_to_nnef_export.bincount.default",
        ):
            quantile = (
                str(node.target) == "torch_to_nnef_export.quantile.default"
            )
            value = node.args[1] if quantile else node.args[0]
            expr = _host_expression(value, inputs, constants)
            conditions.append(["all", ["ge", expr, 0]])
            if quantile:
                conditions.append(["all", ["le", expr, 1]])
            continue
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
