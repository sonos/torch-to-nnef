"""Broadcast and shape preparation for the masked-scatter fragment."""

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
    """Prepare aligned inputs and a zero-safe shape for tract_masked_scatter."""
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
            inputs=tuple(inputs),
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
    size = emit("tract_core_shape_of", [flat], "size", [1], np.int64)
    volume = size
    shape = emit(
        "tract_core_shape_of", [expanded], "shape", [output.rank], np.int64
    )
    if output.rank and inference_target.has_dynamic_axes:
        # NNEF reshape treats zero as "copy the input axis". For an empty
        # output, reshape one dummy value to singleton axes instead: the
        # final select broadcasts it against the empty mask. Nonempty
        # dimensions are bounded by the flat size and stay unchanged.
        one = constant("one", torch.ones(1, dtype=torch.int64))
        shape = emit(
            "min", [shape, size], "bounded_shape", [output.rank], np.int64
        )
        shape = emit("max", [shape, one], "safe_shape", [output.rank], np.int64)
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
    # Align only the data input: shape tensors must remain rank one.
    if len(x.shape) < output.rank:
        axes = list(range(output.rank - len(x.shape)))
        x = emit(
            "unsqueeze",
            [x],
            "aligned_input",
            [1] * len(axes) + list(x.shape),
            x.dtype,
            {"axes": axes},
        )
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "tract_masked_scatter",
        inputs=[x, expanded, source, shape, volume],
        attrs={"source_dtype": TORCH_DTYPE_TO_TRACT_STR[source_node.dtype]},
        maybe_cast_align_tract=False,
        force_consistent_inputs_shapes=False,
    )
    return ["cumsum", "masked_scatter", "tract_core"]
