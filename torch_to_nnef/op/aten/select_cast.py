"""Dtype casts of `select` branches under dynamic axes on Tract."""

import numpy as np

# Ops allowed between `tract_core_shape_of` and a select branch for that
# branch to count as a size value (`x.shape[0]`, `x.shape[0] - 1`, ...).
_SIZE_ARITHMETIC_OPS = {
    "slice",
    "squeeze",
    "unsqueeze",
    "reshape",
    "tract_core_cast",
    "add",
    "sub",
    "mul",
    "div",
    "neg",
    "min",
    "max",
    "tract_core_gather",
}


def _is_size_value(tensor, max_depth: int = 32) -> bool:
    """Return True when `tensor` is a literal or computed from shape sizes.

    Tract types both as TDim once axes are symbolic. Reductions, indexing
    and any other data path return False: they are already concrete i64,
    and casting them can break Tract's shape inference (0.22).
    """
    pending = [(tensor, 0)]
    seen = set()
    found_shape = False
    while pending:
        current, depth = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        producer = getattr(current, "producer", None)
        if producer is None:
            # A bare integer literal branch, or a literal operand of shape
            # arithmetic: both are TDim for Tract.
            if current is tensor:
                return getattr(current, "data", None) is not None
            continue
        if producer.type == "tract_core_shape_of":
            found_shape = True
            continue
        if producer.type not in _SIZE_ARITHMETIC_OPS or depth >= max_depth:
            return False
        pending.extend((inp, depth + 1) for inp in producer.inputs)
    return found_shape


def _reaches_range(tensor, max_depth: int = 64) -> bool:
    """Return True when `tensor` is computed from a `tract_core_range`."""
    pending, seen = [(tensor, 0)], set()
    while pending:
        current, depth = pending.pop()
        producer = getattr(current, "producer", None)
        if id(current) in seen or depth > max_depth or producer is None:
            continue
        seen.add(id(current))
        if producer.type == "tract_core_range":
            return True
        pending.extend((inp, depth + 1) for inp in producer.inputs)
    return False


def _is_literal(tensor) -> bool:
    """A constant, possibly reshaped or cast for rank or dtype alignment."""
    producer = getattr(tensor, "producer", None)
    while producer is not None and producer.type in (
        "unsqueeze",
        "squeeze",
        "reshape",
        "tract_core_cast",
    ):
        tensor = producer.inputs[0]
        producer = getattr(tensor, "producer", None)
    return producer is None and getattr(tensor, "data", None) is not None


def compares_range_to_literal(condition, max_depth: int = 64) -> bool:
    """Return True when `condition` compares an `arange` with a literal.

    Tract 0.23.11 evaluates such comparisons wrongly under dynamic axes.
    """
    pending, seen = [(condition, 0)], set()
    while pending:
        current, depth = pending.pop()
        producer = getattr(current, "producer", None)
        if id(current) in seen or depth > max_depth or producer is None:
            continue
        seen.add(id(current))
        operands = list(producer.inputs)
        if (
            producer.type in ("gt", "lt", "ge", "le", "eq", "ne")
            and any(map(_reaches_range, operands))
            and any(map(_is_literal, operands))
        ):
            return True
        pending.extend((inp, depth + 1) for inp in operands)
    return False


def should_cast_for_select(
    inp, expected_np_dtype, dynamic=False, size_cast_allowed=True
):
    """Return True when `select` inputs should be cast to the expected dtype."""
    # With dynamic axes, a size value (e.g. `x.shape[0]`) carries i64
    # metadata but becomes TDim in Tract. A select requires identical
    # concrete branch dtypes; cast that branch even when the recorded dtype
    # already says i64. Only size values: see `_is_size_value`.
    return (
        (
            dynamic
            and size_cast_allowed
            and expected_np_dtype == np.int64
            and np.prod(inp.shape) == 1
            and _is_size_value(inp)
        )
        or (inp.dtype != expected_np_dtype)
        or (
            np.prod(inp.shape) == 1
            and inp.dtype not in (np.float32, np.int64, np.bool_)
        )
    )
