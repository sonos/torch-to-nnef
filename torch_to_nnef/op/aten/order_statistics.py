"""Order statistics built from Tract's ascending top-k operation."""

import numpy as np
import torch
from nnef_tools.model import Tensor as NTensor

from torch_to_nnef.dtypes import TORCH_DTYPE_TO_TRACT_STR
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.op.helper import pick_axis, resolve_attr_axis_size
from torch_to_nnef.torch_graph.ir_data import PythonConstant


def _topk(op_helper, node, source, axis, count, shape):
    outputs = []
    for suffix, dtype in (("values", source.dtype), ("indices", np.int64)):
        tensor = NTensor(
            op_helper.g,
            f"{node.outputs[0].export_name}_sorted_{suffix}",
            shape=shape,
            dtype=dtype,
        )
        op_helper.name_to_tensor[tensor.name] = tensor
        outputs.append(tensor)
    op_helper.cast_and_add_nnef_operation(
        type="tract_core_topk",
        inputs=(source,),
        outputs=tuple(outputs),
        attribs={"k": count, "axis": axis, "largest": False},
        force_consistent_inputs_shapes=False,
    )
    return outputs[0], outputs[1]


def _write_output(op_helper, output_node, source, kind="copy", attrs=None):
    output = op_helper.get_or_add_tensor_variable_in_nnef(
        output_node,
        prevent_variable=True,
    )
    op_helper.cast_and_add_nnef_operation(
        type=kind,
        inputs=(source,),
        outputs=(output,),
        attribs=attrs or {},
        force_consistent_inputs_shapes=False,
    )


def emit_msort(node, op_helper):
    """Sort values along dimension zero, including scalar and boolean input."""
    (input_node,) = node.inputs
    source = op_helper.get_or_add_tensor_variable_in_nnef(input_node)
    if input_node.rank:
        if input_node.dtype == torch.bool:
            source = op_helper.add_cast_nnef_tensor(source, np.int64)
        count = resolve_attr_axis_size(op_helper, input_node, 0)
        source, _ = _topk(op_helper, node, source, 0, count, source.shape)
    if input_node.dtype == torch.bool:
        _write_output(
            op_helper,
            node.outputs[0],
            source,
            "tract_core_cast",
            {"to": "bool"},
        )
    else:
        _write_output(op_helper, node.outputs[0], source)
    return ["tract_core"]


def emit_kthvalue(node, op_helper):
    """Select the last of the k smallest values and its original index."""
    input_node, k_node, dim_node, keepdim_node = node.inputs
    if not isinstance(k_node, PythonConstant) or not isinstance(
        k_node.data, int
    ):
        raise T2NErrorNotImplemented("kthvalue requires a constant k")
    k = k_node.data
    source = op_helper.get_or_add_tensor_variable_in_nnef(input_node)
    scalar = not input_node.rank
    if scalar:
        source = op_helper.add_intermediate_op(
            source,
            "unsqueeze",
            {"axes": [0]},
            [1],
            f"{node.outputs[0].export_name}_vector",
        )
    axis = 0 if scalar else pick_axis(input_node, dim_node.data)
    shape = list(source.shape)
    shape[axis] = k
    values = _topk(op_helper, node, source, axis, k, shape)
    shape[axis] = 1
    for output_node, tensor in zip(node.outputs, values, strict=True):
        attrs = {"axes": [axis], "begin": [k - 1], "end": [k]}
        if keepdim_node.data and not scalar:
            _write_output(op_helper, output_node, tensor, "slice", attrs)
        else:
            selected = op_helper.add_intermediate_op(
                tensor,
                "slice",
                attrs,
                shape,
                "selected",
            )
            _write_output(
                op_helper, output_node, selected, "squeeze", {"axes": [axis]}
            )
    return ["tract_core"]


def emit_median(node, op_helper):
    """Select the lower median and propagate NaNs with their indices."""
    input_node = node.inputs[0]
    source = op_helper.get_or_add_tensor_variable_in_nnef(input_node)
    if len(node.inputs) == 1:
        # Rank two forces tensor storage; scalar literals cannot encode NaN.
        empty = op_helper.get_or_add_tensor_variable_in_nnef(
            PythonConstant(
                name=f"{node.outputs[0].export_name}_empty",
                data=torch.empty(0, dtype=input_node.dtype)
                .median()
                .reshape(1, 1),
            )
        )
        op_helper.add_single_output_op_from_nnef_tensors(
            node,
            "tract_median_all",
            inputs=[source, empty],
            attrs={"value_dtype": TORCH_DTYPE_TO_TRACT_STR[input_node.dtype]},
            maybe_cast_align_tract=False,
            force_consistent_inputs_shapes=False,
        )
        return ["median", "tract_core"]
    _, dim_node, keepdim_node = node.inputs
    scalar = not input_node.rank
    if scalar:
        source = op_helper.add_intermediate_op(
            source,
            "unsqueeze",
            {"axes": [0]},
            [1],
            f"{node.outputs[0].export_name}_vector",
        )
    axis = 0 if scalar else pick_axis(input_node, dim_node.data)
    shape = list(source.shape)
    shape[axis] = 1
    outputs = []
    for suffix, dtype in (("values", source.dtype), ("indices", np.int64)):
        tensor = NTensor(
            op_helper.g,
            f"{node.outputs[0].export_name}_median_{suffix}",
            shape=shape,
            dtype=dtype,
        )
        op_helper.name_to_tensor[tensor.name] = tensor
        outputs.append(tensor)
    op_helper.cast_and_add_nnef_operation(
        type="tract_median",
        inputs=(source,),
        outputs=tuple(outputs),
        attribs={"axis": axis},
        force_consistent_inputs_shapes=False,
    )
    for output_node, tensor in zip(node.outputs, outputs, strict=True):
        if keepdim_node.data and not scalar:
            _write_output(op_helper, output_node, tensor)
        else:
            _write_output(
                op_helper, output_node, tensor, "squeeze", {"axes": [axis]}
            )
    return ["median", "tract_core"]
