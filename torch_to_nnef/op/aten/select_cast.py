"""Dtype casts of `select` branches under dynamic axes on Tract."""

import numpy as np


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
    inp, expected_np_dtype, dynamic=False, i64_cast_allowed=True
):
    """Return True when `select` inputs should be cast to the expected dtype."""
    # With dynamic axes, Tract types integer literals, sizes (`x.shape[0]`)
    # and arithmetic over them (`x * 2`, `x - 1`) as TDim, while torch
    # records i64. A select requires identical concrete branch dtypes, so
    # cast every i64 branch, even when the recorded dtype already matches.
    return (
        (
            dynamic
            and i64_cast_allowed
            and expected_np_dtype == np.int64
            and inp.dtype == np.int64
        )
        or (inp.dtype != expected_np_dtype)
        or (
            np.prod(inp.shape) == 1
            and inp.dtype not in (np.float32, np.int64, np.bool_)
        )
    )
