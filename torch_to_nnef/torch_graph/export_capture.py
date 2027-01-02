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


def size_oblivious_capture():
    """Return a context that stops capture specializing sizes 0 and 1.

    PyTorch 2.6 and earlier have no such switch; later releases treat an
    example size of one like any other size of a requested dynamic
    dimension.
    """
    try:
        # pylint: disable-next=import-outside-toplevel
        from torch.fx.experimental import _config
    except ImportError:
        return None
    if not hasattr(_config, "backed_size_oblivious"):
        return None
    return _config.patch(backed_size_oblivious=True)


def specializes_request(program, shapes):
    """Whether capture returned a requested named dimension as static."""
    if shapes is None:
        return False
    placeholders = [n for n in program.graph.nodes if n.op == "placeholder"]
    user_inputs = [
        node
        for node, spec in zip(
            placeholders, program.graph_signature.input_specs, strict=True
        )
        if spec.kind.name == "USER_INPUT"
    ]
    for node, spec in zip(user_inputs, shapes[0], strict=False):
        if spec is None:
            continue
        for axis, request in (
            spec.items() if isinstance(spec, dict) else enumerate(spec)
        ):
            # AUTO, STATIC and other inference hints have no name and may
            # specialize.
            if not hasattr(request, "__name__"):
                continue
            dim = node.meta["val"].shape[axis]
            if not isinstance(dim, torch.SymInt) or dim.node.expr.is_Integer:
                return True
    return False


def _capture(model, args, shapes, module_paths):
    # pylint: disable-next=import-outside-toplevel
    from torch._dynamo.exc import UserError, UserErrorType

    # pylint: disable-next=import-outside-toplevel
    from torch.fx.experimental.symbolic_shapes import (
        GuardOnDataDependentSymNode,
    )

    def attempt(strict, context=None):
        """Return the captured program, or the retryable capture error."""
        try:
            with context or nullcontext():
                return torch.export.export(
                    model,
                    tuple(args),
                    strict=strict,
                    dynamic_shapes=shapes,
                    preserve_module_call_signature=module_paths,
                )
        except (UserError, GuardOnDataDependentSymNode) as exc:
            if (
                isinstance(exc, UserError)
                and exc.error_type != UserErrorType.CONSTRAINT_VIOLATION
            ):
                raise
            return exc

    program = attempt(strict=False)
    first = program if isinstance(program, Exception) else None
    if first is not None:
        # Non-strict capture can guard incidental slice contiguity metadata
        # or require a Python integer for a tensor-derived size. Dynamo can
        # represent these without specializing the example. Keep the
        # original contract; never narrow it or suppress either tracer's
        # guards.
        LOGGER.info("Retrying torch.export with strict capture")
        program = attempt(strict=True)
    if not isinstance(program, Exception) and not specializes_request(
        program, shapes
    ):
        return program
    candidate = _size_oblivious_retry(attempt, shapes)
    if candidate is not None:
        return candidate
    if not isinstance(program, Exception):
        # The shape contract reports the specialized axis.
        return program
    # Report the ordinary capture failure: its suggested fixes describe the
    # bounds a caller can request with export_dynamic_shapes.
    raise first


def _size_oblivious_retry(attempt, shapes):
    """Capture a size-one example as a dynamic size, when PyTorch can.

    An example size of one specializes a requested dynamic dimension, or
    guards comparing it with one exclude valid sizes: PyTorch rejects the
    request or, in later releases, returns the axis static. Size-oblivious
    capture assumes such sizes are neither 0 nor 1 without recording it,
    so a candidate is kept only when it matches the example everywhere;
    the shape contract still rejects any narrowing assertion.
    """
    if shapes is None or size_oblivious_capture() is None:
        return None
    for strict in (False, True):
        LOGGER.info(
            "Retrying torch.export with size-oblivious %s capture",
            "strict" if strict else "non-strict",
        )
        try:
            program = attempt(strict, size_oblivious_capture())
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # Any failure of this retry leaves the first error to report.
            LOGGER.info("Size-oblivious capture failed: %s", exc)
            continue
        if isinstance(program, Exception) or specializes_request(
            program, shapes
        ):
            continue
        mismatch = example_shape_mismatch(program)
        if mismatch is not None:
            LOGGER.info("Size-oblivious capture %s", mismatch)
            continue
        # Instead of rejecting a size guard, size-oblivious capture can keep
        # it as a runtime assertion. The shape contract rejects those.
        program.graph_module.meta[SIZE_OBLIVIOUS] = True
        return program
    return None


def _example_size(dim, values):
    if not isinstance(dim, torch.SymInt):
        return dim
    expr = dim.node.expr.xreplace(values)
    return int(expr) if expr.is_Integer else None


def _example_values(program):
    for node in program.graph.nodes:
        val = node.meta.get("val")
        dims = val.shape if isinstance(val, torch.Tensor) else (val,)
        for dim in dims:
            if isinstance(dim, torch.SymInt):
                env = dim.node.shape_env
                return dict(
                    getattr(env, "backed_var_to_val", None) or env.var_to_val
                )
    return {}


class _ExampleReplay(torch.fx.Interpreter):
    """Recompute every shape with the example sizes, size-aware."""

    def __init__(self, module, values):
        super().__init__(module)
        self.values = values
        self.mismatch = None

    def example(self, val):
        if isinstance(val, torch.Tensor):
            return torch.empty(
                [_example_size(dim, self.values) for dim in val.shape],
                dtype=val.dtype,
                device=val.device,
            )
        return _example_size(val, self.values)

    def run_node(self, n):
        val = n.meta.get("val")
        if n.op == "placeholder":
            return self.example(val)
        if n.op == "call_function" and str(n.target).startswith(
            ("aten._assert", "aten.sym_constrain", "aten._functional_assert")
        ):
            # The shape contract judges assertions against the ranges.
            return None
        result = super().run_node(n)
        if (
            self.mismatch is None
            and isinstance(val, torch.Tensor)
            and isinstance(result, torch.Tensor)
        ):
            expected = [_example_size(dim, self.values) for dim in val.shape]
            if len(expected) != result.ndim or any(
                size is not None and isinstance(actual, int) and size != actual
                for size, actual in zip(expected, result.shape, strict=True)
            ):
                self.mismatch = (
                    f"gives {n.name} shape {list(val.shape)}, but the "
                    f"example computes {list(result.shape)}"
                )
        return result


def example_shape_mismatch(program):
    """Describe a node whose captured shape contradicts the example.

    Size-oblivious capture can keep an axis of size one where the example
    removes it, as ``squeeze`` does. Replaying the graph on the example
    sizes, without that assumption, exposes such a node.
    """
    # pylint: disable-next=import-outside-toplevel
    from torch._subclasses.fake_tensor import FakeTensorMode

    # pylint: disable-next=import-outside-toplevel
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    replay = _ExampleReplay(program.graph_module, _example_values(program))
    placeholders = [n for n in program.graph.nodes if n.op == "placeholder"]
    try:
        with FakeTensorMode(shape_env=ShapeEnv(), allow_non_fake_inputs=True):
            replay.run(*[None] * len(placeholders))
    except Exception as exc:  # pylint: disable=broad-exception-caught
        return f"cannot be replayed on the example: {exc}"
    return replay.mismatch
