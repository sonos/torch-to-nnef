"""Shape and dtype preparation for indexed reduction fragments."""

import nnef
import numpy as np
import torch
from nnef_tools.model import Tensor as NTensor

from torch_to_nnef.dtypes import TORCH_DTYPE_TO_TRACT_STR
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.op.helper import (
    cast_and_add_nnef_operation,
    pick_axis,
    resolve_attr_axis_size,
)
from torch_to_nnef.torch_graph.ir_data import PythonConstant
from torch_to_nnef.utils import torch_version


def emit_scatter_reduce(node, op_helper, *, index_vector=False):
    """Prepare tensors for the shared indexed-reduction fragments.

    index_vector selects index_reduce: broadcast one index per source slice
    and retain its input-dtype accumulation, including for half precision.
    """
    x_node, dim_node, index_node, source_node, mode_node, self_node = (
        node.inputs
    )
    mode = mode_node.data
    reductions = {
        "sum": "add",
        "prod": "mul",
        "amin": "min",
        "amax": "max",
        "mean": "add",
    }
    if mode not in reductions:
        raise T2NErrorNotImplemented(
            f"scatter_reduce: unsupported reduce={mode!r}"
        )
    dtype = x_node.dtype
    if dtype.is_complex or dtype == torch.bool:
        raise T2NErrorNotImplemented(f"scatter_reduce does not support {dtype}")
    axis = pick_axis(x_node, dim_node.data) if x_node.rank else 0
    x, index, source = op_helper.data_nodes_to_nnef_tensors(
        [x_node, index_node, source_node]
    )
    base = node.outputs[0].export_name

    def emit(kind, inputs, suffix, shape, dtype, attrs):
        result = NTensor(
            op_helper.g, f"{base}_{suffix}", shape=shape, dtype=dtype
        )
        op_helper.name_to_tensor[result.name] = result
        cast_and_add_nnef_operation(
            name_to_tensor=op_helper.name_to_tensor,
            graph=op_helper.g,
            type=kind,
            inputs=tuple(inputs),
            outputs=(result,),
            attribs=attrs,
            force_consistent_inputs_shapes=False,
        )
        return result

    def promote_scalar(tensor, suffix):
        if not tensor.shape:
            return emit(
                "unsqueeze", [tensor], suffix, [1], tensor.dtype, {"axes": [0]}
            )
        return tensor

    # PyTorch treats scalar scatter operands as length-one vectors.
    x = promote_scalar(x, "vector_input")
    index = promote_scalar(index, "vector_index")
    source = promote_scalar(source, "vector_source")
    if index_vector:
        # index_reduce assigns each source slice one destination index.
        axes = [i for i in range(len(source.shape)) if i != axis]
        if axes:
            index = emit(
                "unsqueeze",
                [index],
                "slice_indices",
                [
                    index.shape[0] if i == axis else 1
                    for i in range(len(source.shape))
                ],
                index.dtype,
                {"axes": axes},
            )
        source_shape = [
            resolve_attr_axis_size(op_helper, source_node, i)
            for i in range(source_node.rank)
        ] or [1]
        index = emit(
            "tract_core_broadcast",
            [index],
            "expanded_indices",
            source.shape,
            index.dtype,
            {"shape": source_shape},
        )
        index = emit(
            "tract_core_cast",
            [index],
            "integer_indices",
            index.shape,
            np.int64,
            {"to": "i64"},
        )
    index_rank = len(index.shape)

    # Tract iterates over updates, while PyTorch iterates over indices.
    # Explicit lengths also preserve zero-size index axes.
    shape = emit(
        "tract_core_shape_of",
        [index],
        "index_shape",
        [index_rank],
        np.int64,
        {},
    )
    index_shape = []
    for dim in range(index_rank):
        size = emit(
            "slice",
            [shape],
            f"size_{dim}",
            [1],
            np.int64,
            {"axes": [0], "begin": [dim], "end": [dim + 1]},
        )
        size = emit(
            "squeeze", [size], f"dim_{dim}", [], np.int64, {"axes": [0]}
        )
        index_shape.append(nnef.Identifier(size.name))
        source = emit(
            "tract_core_dyn_slice",
            [source],
            f"source_{dim}",
            source.shape,
            source.dtype,
            {
                "axis": dim,
                "start": 0,
                "end": nnef.Identifier(size.name),
                "len": nnef.Identifier(size.name),
            },
        )

    if mode in ("sum", "mean"):
        identity = 0
    elif mode == "prod":
        identity = 1
    elif dtype.is_floating_point:
        identity = float("inf") if mode == "amin" else -float("inf")
    else:
        info = torch.iinfo(dtype)
        identity = info.max if mode == "amin" else info.min
    neutral = op_helper.get_or_add_tensor_variable_in_nnef(
        PythonConstant(
            name=f"{base}_neutral", data=torch.tensor(identity, dtype=dtype)
        )
    )
    # CPU scatter kernels gained float32 accumulation for half in PyTorch 2.1.
    # index_reduce still accumulates in the input dtype.
    attrs = {
        "axis": axis,
        "include_self": self_node.data,
        "value_dtype": "f32"
        if dtype == torch.float16
        and not index_vector
        and torch_version() >= "2.1.0"
        else TORCH_DTYPE_TO_TRACT_STR[dtype],
        "output_dtype": TORCH_DTYPE_TO_TRACT_STR[dtype],
        "index_shape": index_shape,
    }
    if mode == "mean":
        attrs["integer"] = not dtype.is_floating_point
        attrs["input_shape"] = [
            resolve_attr_axis_size(op_helper, x_node, i)
            for i in range(x_node.rank)
        ] or [1]
        fragment = "tract_scatter_mean"
    else:
        attrs["reduction"] = reductions[mode]
        fragment = "tract_scatter_reduce"
    inputs = [x, index, source, neutral]
    if not x_node.rank:
        result = emit(fragment, inputs, "vector_result", [1], x.dtype, attrs)
        op_helper.add_single_output_op_from_nnef_tensors(
            node,
            "squeeze",
            inputs=[result],
            attrs={"axes": [0]},
            maybe_cast_align_tract=False,
        )
    else:
        op_helper.add_single_output_op_from_nnef_tensors(
            node,
            fragment,
            inputs=inputs,
            attrs=attrs,
            maybe_cast_align_tract=False,
            force_consistent_inputs_shapes=False,
        )
    return ["scatter_reduce", "tract_core"]
