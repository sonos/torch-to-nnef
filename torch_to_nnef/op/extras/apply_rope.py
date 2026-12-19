"""Apply split-half rotary embeddings with equal-rank cosine and sine tables.

Use with PyTorch 2.6+ for inference export. Import the function explicitly
to register the custom operator and its NNEF emitter.

    from torch_to_nnef.op.extras.apply_rope import apply_rope
    output = apply_rope(x, cos, sin)
"""

import torch

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.extras import register
from torch_to_nnef.op.namespaces import T2N_EXTRA_STARTID

_NAME = "apply_rope"


def _reference(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    if not x.ndim or not x.shape[-1] or x.shape[-1] % 2:
        raise ValueError("Expected an even final dimension")
    first, second = x.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return x * cos + rotated * sin


# Import this module explicitly to preserve the call through both frontends.
if hasattr(torch.library, "custom_op"):
    apply_rope = torch.library.custom_op(
        T2N_EXTRA_STARTID + _NAME, mutates_args=()
    )(_reference)
    apply_rope.register_fake(_reference)
else:
    apply_rope = _reference


@register(_NAME)
def _emit(node, op_helper, inference_target, **kwargs):
    if not isinstance(inference_target, TractNNEF):
        raise T2NErrorNotImplemented(f"{_NAME} requires a tract target")
    x = node.inputs[0]
    if (
        x.dtype not in (torch.float32, torch.float16)
        or not x.rank
        or x.shape[-1] % 2
    ):
        raise T2NErrorNotImplemented(f"{_NAME} expects floating half pairs")
    for table in node.inputs[1:]:
        if (
            table.dtype != x.dtype
            or table.rank != x.rank
            or any(
                t not in (1, size)
                for t, size in zip(table.shape, x.shape, strict=True)
            )
        ):
            raise T2NErrorNotImplemented(
                "RoPE tables must broadcast at equal rank and dtype"
            )
    native = inference_target.version >= "0.22.0"
    if inference_target.has_dynamic_axes and not native:
        raise T2NErrorNotImplemented(
            "The composed rotation needs a static head width"
        )
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "tract_transformers_" + _NAME if native else _NAME,
        inputs=[
            op_helper.get_or_add_tensor_variable_in_nnef(arg)
            for arg in node.inputs
        ],
        attrs={} if native else {"axis": x.rank - 1, "width": int(x.shape[-1])},
        force_consistent_inputs_shapes=False,
    )
    return ["tract_transformers"] if native else [_NAME]
