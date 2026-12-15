"""Capture-specific capability metadata; generators and lowering stay shared."""

from dataclasses import replace

from torch_to_nnef.frontend import Frontend
from torch_to_nnef.utils import torch_version

from .op_specs import NnefGap, NnefGapStage

# FX capture reaches emitter lookup where JIT fails during graph construction.
_EXPORT_NO_EMITTER = (
    "fractional_max_pool2d",
    "fractional_max_pool3d",
    "chalf",
    "histogramdd",
    "nonzero_static",
    "linalg_lu_solve",
    "lu_solve",
    "lu_unpack",
    "linalg_ldl_solve",
    "copy_sparse_to_sparse_",
    "resize_as_sparse_",
    "linalg_matrix_rank",
    "rand",
    "randn",
    "randint",
    "randperm",
    "multinomial",
)
# These operators lack fake/meta support or need unsupported data-dependent
# capture. Assert the observed stage; never accept arbitrary numerical failure.
_EXPORT_CAPTURE_GAPS = (
    "quantized_max_pool1d",
    "quantized_max_pool2d",
    "quantized_max_pool3d",
    "corrcoef",
    "quantize_per_channel",
    "quantize_per_tensor_dynamic",
    "ctc_loss",
    "unique_consecutive",
    "unique_dim_consecutive",
    "combinations",
    "quantized_batch_norm",
    "random",
)
# Before PyTorch 2.12, nanquantile's decomposition calls aten.equal during
# capture. Later versions keep aten.nanquantile, which then misses an emitter
# exactly like the JIT frontend.
if torch_version() < "2.12.0":
    _EXPORT_CAPTURE_GAPS += ("nanquantile",)
# Export functionalization/decomposition supplies existing supported primitives.
_EXPORT_CLOSED_GAPS = ("multi_margin_loss", "set_")


def frontend_spec(spec, frontend):
    """Return a frontend-specific expectation without changing the registry."""
    if frontend == Frontend.JIT:
        return spec
    if spec.name in _EXPORT_CLOSED_GAPS:
        return replace(spec, nnef_gap=None)
    stage = None
    if spec.name in _EXPORT_NO_EMITTER:
        stage = NnefGapStage.NO_EMITTER
    elif spec.name in _EXPORT_CAPTURE_GAPS:
        stage = NnefGapStage.EXPORT_ERROR
    if stage is None:
        return spec
    return replace(
        spec,
        nnef_gap=NnefGap(
            stage=stage,
            reason="torch.export capture/ATen dialect limitation",
            tracked_by="https://github.com/sonos/torch-to-nnef/issues/15",
        ),
    )
