"""Quantile layout preparation and interpolation selection."""

import torch
from nnef_tools.model import Tensor as NTensor

from torch_to_nnef.dtypes import TORCH_DTYPE_TO_TRACT_STR
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.op.helper import pick_axis
from torch_to_nnef.torch_graph.ir_data import PythonConstant


def emit_quantile(node, op_helper):
    input_node, q_node, dim_node, keepdim_node, mode_node = node.inputs
    mode = mode_node.data
    if mode not in ("linear", "lower", "higher", "nearest", "midpoint"):
        raise T2NErrorNotImplemented(f"quantile interpolation={mode!r}")
    source = op_helper.get_or_add_tensor_variable_in_nnef(input_node)
    if isinstance(q_node, PythonConstant) and isinstance(
        q_node.data, (int, float)
    ):
        q_node = PythonConstant(
            name=f"{node.outputs[0].export_name}_q",
            data=torch.tensor(q_node.data, dtype=input_node.dtype),
        )
    q = op_helper.get_or_add_tensor_variable_in_nnef(q_node)
    vector_q = bool(q.shape)
    if not vector_q:
        q = op_helper.add_intermediate_op(
            q,
            "unsqueeze",
            {"axes": [0]},
            [1],
            f"{node.outputs[0].export_name}_q_vector",
        )
    global_reduction = dim_node.data is None
    if global_reduction or not input_node.rank:
        source = op_helper.add_intermediate_op(
            source,
            "reshape",
            {"shape": [-1]},
            [1 if not input_node.rank else source.volume],
            f"{node.outputs[0].export_name}_flat",
        )
        axis = 0
    else:
        axis = pick_axis(input_node, dim_node.data)
        permutation = [i for i in range(input_node.rank) if i != axis] + [axis]
        if axis != input_node.rank - 1:
            source = op_helper.add_intermediate_op(
                source,
                "transpose",
                {"axes": permutation},
                [source.shape[i] for i in permutation],
                f"{node.outputs[0].export_name}_axis_last",
            )
    shape = list(source.shape)
    shape[-1] = q.shape[0]
    result = NTensor(
        op_helper.g,
        f"{node.outputs[0].export_name}_quantiles",
        shape=shape,
        dtype=source.dtype,
    )
    op_helper.name_to_tensor[result.name] = result
    op_helper.cast_and_add_nnef_operation(
        type="tract_quantile",
        inputs=(source, q),
        outputs=(result,),
        attribs={
            "axis": len(shape) - 1,
            "outer_axes": list(range(len(shape) - 1)),
            "value_dtype": TORCH_DTYPE_TO_TRACT_STR[input_node.dtype],
            **{
                name: mode == name
                for name in ("lower", "higher", "nearest", "midpoint")
            },
        },
        force_consistent_inputs_shapes=False,
    )
    if len(shape) > 1:
        permutation = [len(shape) - 1] + list(range(len(shape) - 1))
        result = op_helper.add_intermediate_op(
            result,
            "transpose",
            {"axes": permutation},
            [shape[i] for i in permutation],
            "q_first",
        )
    if keepdim_node.data and input_node.rank:
        axes = (
            list(range(1, input_node.rank + 1))
            if global_reduction
            else [axis + 1]
        )
        shape = list(result.shape)
        for dim in axes:
            shape.insert(dim, 1)
        result = op_helper.add_intermediate_op(
            result, "unsqueeze", {"axes": axes}, shape, "kept"
        )
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "copy" if vector_q else "squeeze",
        inputs=[result],
        attrs={} if vector_q else {"axes": [0]},
        maybe_cast_align_tract=False,
    )
    return ["quantile", "tract_core"]
