"""Value-dependent selection through a shared Tract nonzero primitive."""

import numpy as np
import torch
from nnef_tools.model import Tensor as NTensor

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.helper import AtenOpRegistry

OP_REGISTRY = AtenOpRegistry()
NONZERO_REGISTRY = "tract_onnx"


def _check_target(node, target):
    if not isinstance(target, TractNNEF) or target.version < "0.23.11":
        raise T2NErrorNotImplemented(
            "nonzero/argwhere/masked_select require Tract >= 0.23.11 "
            "with the tract_onnx registry enabled"
        )
    if node.inputs[0].dtype.is_complex:
        raise T2NErrorNotImplemented(
            "nonzero/argwhere/masked_select do not yet support complex tensors"
        )


def _emit(helper, kind, inputs, name, shape, dtype, attrs=None, align=False):
    output = NTensor(helper.g, name, shape=shape, dtype=dtype)
    helper.name_to_tensor[name] = output
    helper.cast_and_add_nnef_operation(
        type=kind,
        inputs=tuple(inputs),
        outputs=(output,),
        attribs=attrs or {},
        force_consistent_inputs_shapes=align,
    )
    return output


def _coordinates(helper, source, base, count):
    # Keep registry selection here so a future tract_extra primitive can
    # replace the ONNX implementation without changing the callers.
    return _emit(
        helper,
        f"{NONZERO_REGISTRY}_non_zero",
        [source],
        f"{base}_coordinates",
        [len(source.shape), count],
        np.int64,
        {"count_symbol": f"{base}_nonzero_count"},
    )


@OP_REGISTRY.register(torch_op_ids=["nonzero", "argwhere", "nonzero_numpy"])
def nonzero(node, op_helper, inference_target, **kwargs):
    """Return row-major coordinates, or one coordinate vector per axis."""
    _check_target(node, inference_target)
    source = op_helper.get_or_add_tensor_variable_in_nnef(node.inputs[0])
    base = node.outputs[0].export_name
    tuple_output = node.kind == "aten::nonzero_numpy"
    if tuple_output and not source.shape:
        # PyTorch's tuple form treats a scalar as a one-element vector.
        source = op_helper.add_intermediate_op(
            source, "unsqueeze", {"axes": [0]}, [1], f"{base}_vector"
        )
    coords = _coordinates(op_helper, source, base, node.outputs[0].shape[0])
    if tuple_output:
        for axis, output in enumerate(node.outputs):
            column = _emit(
                op_helper,
                "slice",
                [coords],
                f"{base}_axis_{axis}",
                [1, output.shape[0]],
                np.int64,
                {"axes": [0], "begin": [axis], "end": [axis + 1]},
            )
            target = op_helper.get_or_add_tensor_variable_in_nnef(
                output, prevent_variable=True
            )
            op_helper.cast_and_add_nnef_operation(
                type="squeeze",
                inputs=(column,),
                outputs=(target,),
                attribs={"axes": [0]},
                force_consistent_inputs_shapes=False,
            )
    else:
        op_helper.add_single_output_op_from_nnef_tensors(
            node,
            "transpose",
            inputs=[coords],
            attrs={"axes": [1, 0]},
            maybe_cast_align_tract=False,
            force_consistent_inputs_shapes=False,
        )
    return [NONZERO_REGISTRY, "tract_core"]


@OP_REGISTRY.register()
def masked_select(node, op_helper, inference_target, **kwargs):
    """Broadcast input and mask, then gather the selected flattened values."""
    _check_target(node, inference_target)
    source, mask = op_helper.data_nodes_to_nnef_tensors(node.inputs)
    base = node.outputs[0].export_name
    shape = list(torch.broadcast_shapes(source.shape, mask.shape))
    boolean = _emit(
        op_helper,
        "tract_core_cast",
        [source],
        f"{base}_bool",
        source.shape,
        np.bool_,
        {"to": "bool"},
    )
    inverse = _emit(
        op_helper, "not", [boolean], f"{base}_not", source.shape, np.bool_
    )
    false = _emit(
        op_helper,
        "and",
        [boolean, inverse],
        f"{base}_false",
        source.shape,
        np.bool_,
    )
    expanded = _emit(
        op_helper,
        "or",
        [mask, false],
        f"{base}_mask",
        shape,
        np.bool_,
        align=True,
    )
    values = _emit(
        op_helper,
        "select",
        [expanded, source, source],
        f"{base}_values",
        shape,
        source.dtype,
        align=True,
    )
    flat_mask = op_helper.add_intermediate_op(
        expanded, "reshape", {"shape": [-1]}, [-1], "flat"
    )
    flat_values = op_helper.add_intermediate_op(
        values, "reshape", {"shape": [-1]}, [-1], "flat"
    )
    coords = _coordinates(op_helper, flat_mask, base, node.outputs[0].shape[0])
    indices = _emit(
        op_helper,
        "squeeze",
        [coords],
        f"{base}_indices",
        node.outputs[0].shape,
        np.int64,
        {"axes": [0]},
    )
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "tract_core_gather",
        inputs=[flat_values, indices],
        attrs={"axis": 0},
        maybe_cast_align_tract=False,
        force_consistent_inputs_shapes=False,
    )
    return [NONZERO_REGISTRY, "tract_core"]
