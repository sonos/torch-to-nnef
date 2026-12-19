"""Sliding-window single-token attention for tract decoding.

The exported operator appends K/V on each run of the same tract session.
Start a fresh session per sequence. Eager PyTorch models the first step
with an empty cache. Inputs are f32 [batch, heads, 1, head_dim].
The window includes the current token.

Use with PyTorch 2.6+ for inference export. Import the function explicitly
to register the custom operator and its NNEF emitter.

    from torch_to_nnef.op.extras.window_kv_sdpa import window_kv_sdpa
    output = window_kv_sdpa(q, k, v, scale, window)
"""

import math

import torch

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.extras import register
from torch_to_nnef.op.namespaces import T2N_EXTRA_STARTID

_NAME = "window_kv_sdpa"


def _reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, window: int
) -> torch.Tensor:
    if window <= 0:
        raise ValueError("window must be positive")
    if (
        q.ndim != 4
        or q.shape[-2] != 1
        or q.shape != k.shape
        or k.shape != v.shape
    ):
        raise ValueError("Expected matching [batch, heads, 1, head_dim] inputs")
    if not all(q.shape):
        raise ValueError("Empty cache dimensions are unsupported")
    return torch.nn.functional.scaled_dot_product_attention(
        q, k, v, scale=scale
    )


# Import this module explicitly to preserve the call through both frontends.
if hasattr(torch.library, "custom_op"):
    window_kv_sdpa = torch.library.custom_op(
        T2N_EXTRA_STARTID + _NAME, mutates_args=()
    )(_reference)
    window_kv_sdpa.register_fake(_reference)
else:

    def window_kv_sdpa(*args, **kwargs):
        raise T2NErrorNotImplemented(
            "Stateful attention requires torch.library.custom_op"
        )


@register(_NAME)
def _emit(node, op_helper, inference_target, **kwargs):
    if not isinstance(inference_target, TractNNEF):
        raise T2NErrorNotImplemented(f"{_NAME} requires a tract target")
    if inference_target.version < "0.23.1":
        raise T2NErrorNotImplemented("window_kv_sdpa requires tract >= 0.23.1")
    q, k, v, scale, window = node.inputs
    if (
        inference_target.has_dynamic_axes
        or any(t.dtype != torch.float32 for t in (q, k, v))
        or not isinstance(scale.data, float)
        or not math.isfinite(scale.data)
    ):
        raise T2NErrorNotImplemented(
            "Expected static f32 inputs and a finite scale"
        )
    attrs = {"axis": 2, "scale": scale.data}
    if not isinstance(window.data, int) or window.data <= 0:
        raise T2NErrorNotImplemented("Expected a positive constant window")
    attrs["window"] = window.data
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "tract_transformers_" + _NAME,
        inputs=[
            op_helper.get_or_add_tensor_variable_in_nnef(t) for t in (q, k, v)
        ],
        attrs=attrs,
    )
    return ["tract_transformers"]
