"""Preserve statistical ATen semantics across fake-tensor capture.

Private operators have native reference kernels and metadata-only fake rules;
the frontend restores ATen calls before shared NNEF lowering.
"""

# Keep the native schema keyword accepted by torch.quantile/bincount.
# pylint: disable=redefined-builtin

from typing import Optional

import torch
from torch.overrides import TorchFunctionMode

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.op.namespaces import T2N_EXPORT_STARTID


def _capture(name):
    if hasattr(torch.library, "custom_op"):
        return torch.library.custom_op(
            T2N_EXPORT_STARTID + name, mutates_args=()
        )
    return lambda fn: fn


def _fake(op):
    return op.register_fake if hasattr(op, "register_fake") else lambda fn: fn


@_capture("bincount")
def capture_bincount(
    input: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    minlength: int = 0,
) -> torch.Tensor:
    return torch.bincount(input, weights, minlength).contiguous()


@_fake(capture_bincount)
def _bincount_fake(input, weights=None, minlength=0):
    if (
        input.ndim != 1
        or input.dtype
        not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
        or minlength < 0
    ):
        raise T2NErrorNotImplemented(
            "bincount requires integer vector and nonnegative minlength"
        )
    dtype = torch.int64
    if weights is not None:
        if weights.is_complex() or weights.ndim != 1:
            raise T2NErrorNotImplemented("bincount weights must be a vector")
        torch._check(input.shape[0] == weights.shape[0])
        # Native weighted-empty output changes dtype to int64. Keep the
        # existing shared lowering's explicit nonempty support boundary.
        torch._check(input.shape[0] > 0)
        dtype = (
            torch.float32 if weights.dtype == torch.float32 else torch.float64
        )
    if isinstance(input.shape[0], int) and input.shape[0] == 0:
        size = minlength
    else:
        size = torch.library.get_ctx().new_dynamic_size(min=minlength)
    return input.new_empty((size,), dtype=dtype)


@_capture("quantile")
def capture_quantile(
    input: torch.Tensor,
    q: torch.Tensor,
    dim: Optional[int] = None,
    keepdim: bool = False,
    interpolation: str = "linear",
) -> torch.Tensor:
    return torch.quantile(
        input, q, dim, keepdim, interpolation=interpolation
    ).contiguous()


@_fake(capture_quantile)
def _quantile_fake(input, q, dim=None, keepdim=False, interpolation="linear"):
    if (
        input.dtype not in (torch.float32, torch.float64)
        or q.dtype != input.dtype
    ):
        raise T2NErrorNotImplemented(
            "quantile input/q must have matching float32/float64 dtype"
        )
    if q.ndim > 1 or interpolation not in (
        "linear",
        "lower",
        "higher",
        "nearest",
        "midpoint",
    ):
        raise T2NErrorNotImplemented("invalid quantile rank/interpolation")
    torch._check(input.numel() > 0)
    shape = list(input.shape)
    if dim is None:
        shape = [1] * input.ndim if keepdim else []
    else:
        rank = max(input.ndim, 1)
        if not -rank <= dim < rank:
            raise T2NErrorNotImplemented("quantile dimension out of range")
        if shape:
            if keepdim:
                shape[dim % rank] = 1
            else:
                del shape[dim % rank]
    if q.ndim:
        shape.insert(0, q.shape[0])
    return input.new_empty(shape)


class PreserveStatistics(TorchFunctionMode):
    """Keep runtime values opaque while supplying correct result metadata."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if func in (
            torch.bincount,
            torch.Tensor.bincount,
            torch.ops.aten.bincount.default,
        ):
            return capture_bincount(*args, **kwargs)
        if func in (
            torch.quantile,
            torch.Tensor.quantile,
            torch.ops.aten.quantile.default,
            torch.ops.aten.quantile.scalar,
        ):
            if kwargs.get("out") is not None:
                raise T2NErrorNotImplemented(
                    "export quantile out= is unsupported"
                )
            kwargs.pop("out", None)
            values = list(args)
            source = values[0] if values else kwargs["input"]
            q = values[1] if len(values) > 1 else kwargs["q"]
            if not isinstance(q, torch.Tensor):
                q = torch.tensor(q, dtype=source.dtype, device=source.device)
            if len(values) > 1:
                values[1] = q
            else:
                kwargs["q"] = q
            return capture_quantile(*values, **kwargs)
        return func(*args, **kwargs)
