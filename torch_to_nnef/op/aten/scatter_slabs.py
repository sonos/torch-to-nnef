"""Slabs that `select_scatter` / `slice_scatter` concatenate under dynamic axes.

Kept out of `selector.py`, which is at the module length limit.
"""

import torch

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.torch_graph.dynamic_axes import size_query_is_dynamic


def emit_head_before_negative(
    op_helper, node, inp_ref, dim, end, suffix, dyn_map
):
    """Emit `input[..., :end]` along `dim` for a literal `end < 0`.

    The bound counts from the runtime size of the axis. From Tract 0.23 a
    literal negative end does: a computed one could fold to 0 on a static
    axis, which Tract reads as "to the end". Older Tract only resolves a
    computed bound against a symbolic size, so there a head that is empty
    on a static axis is left out (`None`). Returns the slab and the
    fragments used.
    """
    if op_helper.inference_target.version >= "0.23.0":
        head = op_helper.add_single_output_op_from_nnef_tensors(
            node,
            "slice",
            inputs=inp_ref,
            attrs={"axes": [dim], "begin": [0], "end": [end]},
            output_tensor_name_suffix=suffix,
        )
        return head, []
    input_node = node.inputs[0]
    if input_node.shape[dim] + end <= 0 and not size_query_is_dynamic(
        dyn_map, input_node, dim
    ):
        return None, []
    head = op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "dyn_slice",
        inputs=inp_ref,
        attrs={"axis": dim, "begin": 0, "end": end, "stride": 1},
        output_tensor_name_suffix=suffix,
    )
    return head, ["dyn_slice", "within_bound_index"]


def is_downsample(begin, step):
    return (
        isinstance(begin, int)
        and isinstance(step, int)
        and step > 1
        and 0 <= begin < step
    )


def emit_scatter_nd(node, op_helper, real_indices):
    """Tract 0.23.11 supports negative indices for both overwrite and add."""
    input_node, indices_node, values_node, accumulate_node = node.inputs
    if (
        len(real_indices) == len(indices_node.data)
        and op_helper.inference_target.version >= "0.23.11"
        and all(
            idx.dtype == real_indices[0].dtype
            and idx.dtype in (torch.int32, torch.int64)
            and idx.shape == real_indices[0].shape
            for idx in real_indices
        )
        and tuple(values_node.shape)
        == tuple(real_indices[0].shape)
        + tuple(input_node.shape[len(real_indices) :])
    ):
        coords = op_helper.add_single_output_op_from_nnef_tensors(
            node,
            "stack",
            inputs=[
                op_helper.get_or_add_tensor_variable_in_nnef(idx)
                for idx in real_indices
            ],
            attrs={"axis": real_indices[0].rank},
            ensure_tuple=False,
            maybe_cast_align_tract=False,
            output_tensor_name_suffix="coordinates",
        )
        coords.shape = (*real_indices[0].shape, len(real_indices))
        coords.dtype = real_indices[0].np_dtype
        op_helper.add_single_output_op_from_nnef_tensors(
            node,
            "tract_core_scatter_nd",
            inputs=[
                op_helper.get_or_add_tensor_variable_in_nnef(input_node),
                coords,
                op_helper.get_or_add_tensor_variable_in_nnef(values_node),
            ],
            attrs={"reduction": "add" if accumulate_node.data else "none"},
            force_consistent_inputs_shapes=False,
            maybe_cast_align_tract=False,
        )
        return ["tract_core"]
    raise T2NErrorNotImplemented(
        "Multi-axis index_put needs tract >= 0.23.11, matching leading "
        "integer indices and an exact update shape"
    )
