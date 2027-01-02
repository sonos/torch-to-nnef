"""Capture workarounds that retain the caller's shape contract."""

import logging
from contextlib import nullcontext

import torch
from torch.overrides import TorchFunctionMode

LOGGER = logging.getLogger(__name__)

# Graph metadata key marking a program captured in size-oblivious mode.
SIZE_OBLIVIOUS = "torch_to_nnef_size_oblivious"


def _full_slice(part):
    return part.start is None and part.stop is None and part.step is None


class SkipFullSlices(TorchFunctionMode):
    """Avoid an int64 sentinel end for Python's identity slices."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.__getitem__ and len(args) == 2:
            tensor, index = args
            if (
                isinstance(index, tuple)
                and len(index) <= tensor.ndim
                and all(isinstance(part, slice) for part in index)
                and any(_full_slice(part) for part in index)
            ):
                for axis, part in enumerate(index):
                    if not _full_slice(part):
                        tensor = torch.ops.aten.slice.Tensor(
                            tensor,
                            axis,
                            0 if part.start is None else part.start,
                            9223372036854775807
                            if part.stop is None
                            else part.stop,
                            1 if part.step is None else part.step,
                        )
                return torch.ops.aten.alias.default(tensor)
        return func(*args, **(kwargs or {}))


def capture_program(model, args, shapes, module_paths=()):
    try:
        return _capture(model, args, shapes, module_paths)
    except AssertionError as exc:
        # PyTorch requires one pytree signature per preserved module. A
        # positional call and a keyword call to the same module violate
        # this even though ordinary export accepts both. PyTorch 2.6 raises
        # a bare assertion, so identify its origin without matching text.
        origin = exc.__traceback__
        while origin.tb_next is not None:
            origin = origin.tb_next
        if not module_paths or (
            origin.tb_frame.f_globals.get("__name__")
            != "torch._export.wrappers"
        ):
            raise
    LOGGER.info("Retrying torch.export without module call signatures")
    return _capture(model, args, shapes, ())


def _size_oblivious():
    """Return a context that stops capture specializing sizes 0 and 1.

    PyTorch 2.6 has no such switch; later releases treat an example size
    of one like any other size of a requested dynamic dimension.
    """
    # pylint: disable-next=import-outside-toplevel
    from torch.fx.experimental import _config

    if not hasattr(_config, "backed_size_oblivious"):
        return None
    return _config.patch(backed_size_oblivious=True)


def _capture(model, args, shapes, module_paths):
    # pylint: disable-next=import-outside-toplevel
    from torch._dynamo.exc import UserError, UserErrorType

    # pylint: disable-next=import-outside-toplevel
    from torch.fx.experimental.symbolic_shapes import (
        GuardOnDataDependentSymNode,
    )

    def export(strict, context=None):
        with context or nullcontext():
            return torch.export.export(
                model,
                tuple(args),
                strict=strict,
                dynamic_shapes=shapes,
                preserve_module_call_signature=module_paths,
            )

    def retryable(exc):
        return not (
            isinstance(exc, UserError)
            and exc.error_type != UserErrorType.CONSTRAINT_VIOLATION
        )

    try:
        return export(strict=False)
    except (UserError, GuardOnDataDependentSymNode) as exc:
        if not retryable(exc):
            raise
        first = exc
    # Non-strict capture can guard incidental slice contiguity metadata
    # or require a Python integer for a tensor-derived size. Dynamo can
    # represent these without specializing the example. Keep the original
    # contract; never narrow it or suppress either tracer's guards.
    LOGGER.info("Retrying torch.export with strict capture")
    try:
        return export(strict=True)
    except (UserError, GuardOnDataDependentSymNode) as exc:
        if not retryable(exc):
            raise
    # An example size of one specializes a requested dynamic dimension,
    # and guards that compare it with one can exclude valid sizes. Size-
    # oblivious capture only widens what is proven, so the contract stays
    # the one requested; the shape contract still rejects any narrowing.
    if shapes is None or _size_oblivious() is None:
        raise first
    for strict in (False, True):
        LOGGER.info(
            "Retrying torch.export with size-oblivious %s capture",
            "strict" if strict else "non-strict",
        )
        try:
            program = export(strict, _size_oblivious())
        except (UserError, GuardOnDataDependentSymNode) as exc:
            if not retryable(exc):
                raise
            continue
        # Instead of rejecting a size guard, size-oblivious capture can keep
        # it as a runtime assertion. The shape contract rejects those.
        program.graph_module.meta[SIZE_OBLIVIOUS] = True
        return program
    # Report the ordinary capture failure: its suggested fixes describe the
    # bounds a caller can request with export_dynamic_shapes.
    raise first
