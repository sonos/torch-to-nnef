"""Runtime samples. Independent RNGs require distribution-based checks."""

import torch

from torch_to_nnef.dtypes import TORCH_DTYPE_TO_TRACT_STR
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.helper import AtenOpRegistry
from torch_to_nnef.torch_graph.torch_const import (
    ATEN_RAND,
    ATEN_RAND_LIKE,
    ATEN_RANDN,
    ATEN_RANDN_LIKE,
    ATEN_STARTID,
)

OP_REGISTRY = AtenOpRegistry()

_RANDOM_DISTRIBUTIONS = {
    ATEN_RAND: "uniform",
    ATEN_RAND_LIKE: "uniform",
    ATEN_RANDN: "normal",
    ATEN_RANDN_LIKE: "normal",
}


def _validate(node, target, minimum):
    if not isinstance(target, TractNNEF) or target.version < minimum:
        raise T2NErrorNotImplemented(f"{node.kind} requires tract >= {minimum}")
    if target.has_dynamic_axes:
        raise T2NErrorNotImplemented("Sampling requires static shapes")
    if any(isinstance(arg.data, torch.Generator) for arg in node.inputs):
        raise T2NErrorNotImplemented("Custom generators cannot be exported")


@OP_REGISTRY.register(
    torch_op_ids=[
        kind.removeprefix(ATEN_STARTID) for kind in _RANDOM_DISTRIBUTIONS
    ]
)
def random_tensor(node, op_helper, inference_target, **kwargs):
    _validate(node, inference_target, "0.19.0")
    output = node.outputs[0]
    if output.dtype not in (torch.float32, torch.float64):
        raise T2NErrorNotImplemented("Random sampling requires f32 or f64")
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "tract_onnx_random",
        inputs=(),
        maybe_cast_align_tract=False,
        attrs={
            "shape": list(output.shape),
            "datum_type": TORCH_DTYPE_TO_TRACT_STR[output.dtype],
            "dist": _RANDOM_DISTRIBUTIONS[node.kind],
            "parameters": [0.0, 1.0],
        },
        force_consistent_inputs_shapes=False,
    )
    return ["tract_onnx"]


@OP_REGISTRY.register()
def multinomial(node, op_helper, inference_target, **kwargs):
    weights, count, replace = node.inputs[:3]
    if not isinstance(count.data, int) or not isinstance(replace.data, bool):
        raise T2NErrorNotImplemented("Sampling arguments must be constant")
    unique = not replace.data and count.data > 1
    _validate(node, inference_target, "0.20.0" if unique else "0.17.4")
    if weights.dtype != torch.float32:
        raise T2NErrorNotImplemented("Multinomial weights must be f32")
    source = op_helper.get_or_add_tensor_variable_in_nnef(weights)
    fragment = "sample_unique" if unique else "sample_categories"
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        fragment,
        inputs=[source],
        maybe_cast_align_tract=False,
        attrs={
            "shape": [
                weights.shape[0] if weights.rank == 2 else 1,
                weights.shape[-1],
            ],
            "count": count.data,
            "result": list(node.outputs[0].shape),
        },
        force_consistent_inputs_shapes=False,
    )
    return [fragment]
