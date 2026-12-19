"""Scaled softmax with an additive or boolean keep mask.

Use with PyTorch 2.6+ for inference export. Import the function explicitly
to register the custom operator and its NNEF emitter.

    from torch_to_nnef.op.extras.scaled_masked_softmax import (
        scaled_masked_softmax,
    )
    output = scaled_masked_softmax(scores, mask, scale)
"""

import math

import torch

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.extras import register
from torch_to_nnef.op.namespaces import T2N_EXTRA_STARTID
from torch_to_nnef.torch_graph import PythonConstant

_NAME = "scaled_masked_softmax"


def _reference(
    scores: torch.Tensor, mask: torch.Tensor, scale: float
) -> torch.Tensor:
    scaled = scores * scale
    if mask.dtype == torch.bool:
        return scaled.masked_fill(~mask, -torch.inf).softmax(-1)
    return (scaled + mask).softmax(-1)


# Import this module explicitly to preserve the call through both frontends.
if hasattr(torch.library, "custom_op"):
    scaled_masked_softmax = torch.library.custom_op(
        T2N_EXTRA_STARTID + _NAME, mutates_args=()
    )(_reference)
    scaled_masked_softmax.register_fake(_reference)
else:
    scaled_masked_softmax = _reference


@register(_NAME)
def _emit(node, op_helper, inference_target, **kwargs):
    if not isinstance(inference_target, TractNNEF):
        raise T2NErrorNotImplemented(f"{_NAME} requires a tract target")
    x, mask, scale = node.inputs
    if not isinstance(scale.data, float) or not math.isfinite(scale.data):
        raise T2NErrorNotImplemented("Expected a finite constant scale")
    boolean = mask.dtype == torch.bool
    if (
        x.dtype != torch.float32
        or not x.rank
        or mask.rank != x.rank
        or mask.dtype not in (torch.bool, x.dtype)
        or any(
            m not in (1, n) for m, n in zip(mask.shape, x.shape, strict=True)
        )
    ):
        raise T2NErrorNotImplemented(
            "Expected f32 scores, same-rank mask and finite scale"
        )
    # The 0.22 implementation hardcodes axis 2 and adds a float mask.
    native = scale.data != 0 and (
        inference_target.version >= "0.23.0"
        or (
            inference_target.version >= "0.22.0" and not boolean and x.rank == 3
        )
    )
    attrs = {"scale": scale.data}
    inputs = [
        op_helper.get_or_add_tensor_variable_in_nnef(t) for t in (x, mask)
    ]
    if not native:
        attrs["axis"] = x.rank - 1
        if boolean:
            inputs.append(
                op_helper.get_or_add_tensor_variable_in_nnef(
                    PythonConstant(
                        name=node.outputs[0].name + "_excluded",
                        data=torch.tensor(-torch.inf),
                    )
                )
            )
    fragment = _NAME + ("_bool" if boolean else "")
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "tract_transformers_scaled_masked_softmax" if native else fragment,
        inputs=inputs,
        attrs=attrs,
        maybe_cast_align_tract=False,
        force_consistent_inputs_shapes=False,
    )
    return ["tract_transformers"] if native else [fragment]
