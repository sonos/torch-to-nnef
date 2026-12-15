"""Slabs that `select_scatter` / `slice_scatter` concatenate under dynamic axes.

Kept out of `selector.py`, which is at the module length limit.
"""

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
