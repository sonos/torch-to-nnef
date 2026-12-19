"""Convert Transformer-XL relative scores [..., T, 2T-1] to [..., T, T].

Use with PyTorch 2.6+ for inference export. Import the function explicitly
to register the custom operator and its NNEF emitter.

    from torch_to_nnef.op.extras.diag_gather import diag_gather
    output = diag_gather(scores)
"""

import torch

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.extras import register
from torch_to_nnef.op.namespaces import T2N_EXTRA_STARTID

_NAME = "diag_gather"


def _reference(x: torch.Tensor) -> torch.Tensor:
    if x.ndim < 2 or x.shape[-2] < 1 or x.shape[-1] != 2 * x.shape[-2] - 1:
        raise ValueError("Expected [..., T, 2T-1] relative scores")
    length = x.shape[-2]
    i = torch.arange(length, device=x.device)
    index = length - 1 + i[None, :] - i[:, None]
    return x.gather(-1, index.expand(*x.shape[:-2], length, length))


# Import this module explicitly to preserve the call through both frontends.
if hasattr(torch.library, "custom_op"):
    diag_gather = torch.library.custom_op(
        T2N_EXTRA_STARTID + _NAME, mutates_args=()
    )(_reference)
    diag_gather.register_fake(_reference)
else:
    diag_gather = _reference


@register(_NAME)
def _emit(node, op_helper, inference_target, **kwargs):
    if not isinstance(inference_target, TractNNEF):
        raise T2NErrorNotImplemented(f"{_NAME} requires a tract target")
    x = node.inputs[0]
    if inference_target.has_dynamic_axes:
        raise T2NErrorNotImplemented(
            "Diagonal gather requires a static sequence length"
        )
    length = int(x.shape[-2])
    native = inference_target.version >= "0.23.10"
    attrs = (
        {"offset": length - 1, "out_len": length}
        if native
        else {
            "axis": x.rank - 2,
            "length": length,
            "padding": [(0, 0)] * (x.rank - 1) + [(1, 0)],
        }
    )
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "tract_transformers_diag_gather" if native else _NAME,
        inputs=op_helper.get_or_add_tensor_variable_in_nnef(x),
        attrs=attrs,
    )
    return ["tract_transformers"] if native else [_NAME]
