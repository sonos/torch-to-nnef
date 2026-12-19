"""Rotate split halves of the final dimension, mapping (a, b) to (-b, a).

Use with PyTorch 2.6+ for inference export. Import the function explicitly
to register the custom operator and its NNEF emitter.

    from torch_to_nnef.op.extras.rotate_half import rotate_half
    output = rotate_half(x)
"""

import torch

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.extras import register
from torch_to_nnef.op.namespaces import T2N_EXTRA_STARTID

_NAME = "rotate_half"


def _reference(x: torch.Tensor) -> torch.Tensor:
    if not x.ndim or not x.shape[-1] or x.shape[-1] % 2:
        raise ValueError("Expected an even final dimension")
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


# Import this module explicitly to preserve the call through both frontends.
if hasattr(torch.library, "custom_op"):
    rotate_half = torch.library.custom_op(
        T2N_EXTRA_STARTID + _NAME, mutates_args=()
    )(_reference)
    rotate_half.register_fake(_reference)
else:
    rotate_half = _reference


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
    native = inference_target.version >= "0.23.10"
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
