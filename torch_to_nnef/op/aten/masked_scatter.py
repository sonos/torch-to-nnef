"""Masked writes through prefix counts and indexed source reads."""

import nnef
import numpy as np
import torch
from nnef_tools.model import Tensor as NTensor

from torch_to_nnef.dtypes import TORCH_DTYPE_TO_TRACT_STR
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.helper import AtenOpRegistry, cast_and_add_nnef_operation
from torch_to_nnef.torch_graph.ir_data import PythonConstant

OP_REGISTRY = AtenOpRegistry()


@OP_REGISTRY.register()
def masked_scatter(node, op_helper, inference_target, **kwargs):
    """Consume source values in broadcast-mask order, without dynamic outputs.

    A leading dummy source element makes index zero safe for false mask
    entries, including when source is empty. True entries use one-based
    prefix counts; an insufficient source still produces an invalid gather.
    """
    if not isinstance(inference_target, TractNNEF):
        raise T2NErrorNotImplemented("masked_scatter requires TractNNEF")
    _, _, source_node = node.inputs
    if source_node.dtype.is_complex:
        raise T2NErrorNotImplemented(
            "masked_scatter does not support complex tensors"
        )
    x, mask, source = op_helper.data_nodes_to_nnef_tensors(node.inputs)
    output = node.outputs[0]
    base = output.export_name

    def emit(kind, inputs, suffix, shape, dtype, attrs=None, align=False):
        result = NTensor(
            op_helper.g, f"{base}_{suffix}", shape=shape, dtype=dtype
        )
        op_helper.name_to_tensor[result.name] = result
        cast_and_add_nnef_operation(
            name_to_tensor=op_helper.name_to_tensor,
            graph=op_helper.g,
            type=kind,
            inputs=inputs if kind == "concat" else tuple(inputs),
            outputs=(result,),
            attribs=attrs or {},
            force_consistent_inputs_shapes=align,
        )
        return result

    def constant(suffix, value):
        return op_helper.get_or_add_tensor_variable_in_nnef(
            PythonConstant(name=f"{base}_{suffix}", data=value)
        )

    # Build an all-false tensor with input's shape without arithmetic on
    # its values (NaN/Inf and integer extremes must not affect the mask).
    boolean = emit(
        "tract_core_cast", [x], "boolean", x.shape, np.bool_, {"to": "bool"}
    )
    inverse = emit("not", [boolean], "inverse", x.shape, np.bool_)
    false = emit("and", [boolean, inverse], "false", x.shape, np.bool_)
    expanded = emit(
        "or", [mask, false], "mask", output.shape, np.bool_, align=True
    )
    if not inference_target.has_dynamic_axes and 0 in output.shape:
        # An empty output consumes no source values. Avoid reshaping empty
        # tensors altogether, including on older Tract versions.
        op_helper.add_single_output_op_from_nnef_tensors(
            node,
            "select",
            inputs=[expanded, x, x],
            maybe_cast_align_tract=False,
        )
        return ["tract_core"]
    flat = emit(
        "reshape", [expanded], "flat_mask", [-1], np.bool_, {"shape": [-1]}
    )
    counts = emit(
        "tract_core_cast", [flat], "counts", [-1], np.int64, {"to": "i64"}
    )
    zero = constant("zero", torch.zeros(1, dtype=torch.int64))
    # NNEF integer literals default to i32; keep prefix counts in i64.
    zero = emit(
        "tract_core_cast", [zero], "zero_i64", [1], np.int64, {"to": "i64"}
    )
    # The scan always has at least one turn, even for an empty output.
    padded_counts = emit(
        "concat",
        [zero, counts],
        "padded_counts",
        [-1],
        np.int64,
        {"axis": 0},
    )
    prefix = emit(
        "tract_cumsum",
        [padded_counts, zero],
        "prefix",
        [-1],
        np.int64,
        {"axis": 0},
    )
    prefix = emit(
        "slice",
        [prefix],
        "positions",
        [-1],
        np.int64,
        {"axes": [0], "begin": [1], "end": [0]},
    )
    indices = emit("select", [flat, prefix, zero], "indices", [-1], np.int64)
    source_flat = emit(
        "reshape",
        [source],
        "flat_source",
        [-1],
        source.dtype,
        {"shape": [-1]},
    )
    dummy = constant("dummy", torch.zeros(1, dtype=source_node.dtype))
    dummy = emit(
        "tract_core_cast",
        [dummy],
        "typed_dummy",
        [1],
        source.dtype,
        {"to": TORCH_DTYPE_TO_TRACT_STR[source_node.dtype]},
    )
    padded_source = emit(
        "concat",
        [dummy, source_flat],
        "padded_source",
        [-1],
        source.dtype,
        {"axis": 0},
    )
    values = emit(
        "tract_core_gather",
        [padded_source, indices],
        "values",
        [-1],
        source.dtype,
        {"axis": 0},
    )
    shape = emit(
        "tract_core_shape_of", [expanded], "shape", [output.rank], np.int64
    )
    if output.rank and inference_target.has_dynamic_axes:
        # NNEF reshape treats zero as "copy the input axis". For an empty
        # output, reshape one dummy value to singleton axes instead: the
        # final select broadcasts it against the empty mask. Nonempty
        # dimensions are bounded by the flat size and stay unchanged.
        one = constant("one", torch.ones(1, dtype=torch.int64))
        size = emit("tract_core_shape_of", [values], "size", [1], np.int64)
        shape = emit(
            "min", [shape, size], "bounded_shape", [output.rank], np.int64
        )
        shape = emit("max", [shape, one], "safe_shape", [output.rank], np.int64)
        safe_size = emit("max", [size, one], "safe_size", [1], np.int64)
        values = emit(
            "concat",
            [values, dummy],
            "padded_values",
            [-1],
            source.dtype,
            {"axis": 0},
        )
        values = emit(
            "slice",
            [values],
            "nonempty_values",
            [-1],
            source.dtype,
            {"axes": [0], "begin": [0], "end": nnef.Identifier(safe_size.name)},
        )
        # Express the volume using exactly the reshape dimensions, so
        # Tract can prove the symbolic element counts agree.
        volume = one
        for axis in range(output.rank):
            dim = emit(
                "slice",
                [shape],
                f"safe_dim_{axis}",
                [1],
                np.int64,
                {"axes": [0], "begin": [axis], "end": [axis + 1]},
            )
            volume = emit(
                "mul", [volume, dim], f"safe_volume_{axis}", [1], np.int64
            )
        values = emit(
            "tract_core_broadcast",
            [values],
            "safe_values",
            [-1],
            source.dtype,
            {"shape": nnef.Identifier(volume.name)},
        )
    values = emit(
        "reshape",
        [values],
        "shaped_values",
        output.shape,
        source.dtype,
        {"shape": nnef.Identifier(shape.name)},
    )
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "select",
        inputs=[expanded, values, x],
        maybe_cast_align_tract=False,
    )
    return ["cumsum", "tract_core"]
