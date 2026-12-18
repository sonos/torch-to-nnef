"""Standalone GPT-OSS activation with an explicit torch.library boundary."""

import math

import torch

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.extras import register


@register("clamped_swiglu")
def clamped_swiglu(node, op_helper, inference_target, **kwargs):
    """Lower (gate, up, alpha, limit) to the f32-output tract activation."""
    gate, up, alpha, limit = node.inputs
    if not (
        isinstance(inference_target, TractNNEF)
        and gate.shape == up.shape
        and all(
            x.dtype in (torch.float32, torch.float16, torch.bfloat16)
            for x in (gate, up)
        )
        and node.outputs[0].dtype == torch.float32
        and all(
            isinstance(x.data, (int, float)) and math.isfinite(x.data)
            for x in (alpha, limit)
        )
        and limit.data > 0
    ):
        raise T2NErrorNotImplemented(
            "clamped_swiglu requires tract, equal floating shapes, "
            "finite alpha, positive limit and f32 output"
        )
    native = inference_target.version >= "0.23.9" and all(
        inference_target.supports_pointwise_dtype(x.dtype) for x in (gate, up)
    )
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "tract_core_clamped_swiglu" if native else "clamped_swiglu",
        inputs=[
            op_helper.get_or_add_tensor_variable_in_nnef(x) for x in (gate, up)
        ],
        attrs={"alpha": float(alpha.data), "limit": float(limit.data)},
    )
    return ["tract_core"] if native else ["clamped_swiglu"]
