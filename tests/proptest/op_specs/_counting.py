"""Joint samples for runtime counting, uniqueness, and membership."""

from functools import partial

import torch
from hypothesis import strategies as st

from ...wrapper import UnaryPrimitive
from ..inputs import Interval, tensor_st
from ._common import OpSample
from ._gap_common import GapModule


@st.composite
def histc_st(draw):
    dtype = draw(st.sampled_from([torch.float16, torch.float32, torch.float64]))
    size = draw(st.integers(0, 20))
    x = draw(tensor_st((size,), dtype, finite=True, domain=Interval(-5, 5)))
    lo, hi = draw(st.sampled_from([(0, 0), (-2, 2), (1, 1), (-0.1, 0.3)]))
    bins = draw(st.integers(1, 12))
    return OpSample(
        (x,), UnaryPrimitive(partial(torch.histc, bins=bins, min=lo, max=hi))
    )


@st.composite
def bincount_st(draw):
    weighted = draw(st.booleans())
    size = draw(st.integers(1 if weighted else 0, 16))
    x = draw(tensor_st((size,), torch.int64, domain=Interval(0, 8)))
    inputs = (x,)
    if weighted:
        dtype = draw(
            st.sampled_from([torch.float32, torch.float64, torch.int64])
        )
        inputs += (
            draw(
                tensor_st((size,), dtype, finite=True, domain=Interval(-3, 3))
            ),
        )
    fn = partial(torch.bincount, minlength=draw(st.integers(0, 12)))
    return OpSample(inputs, GapModule(fn, "bincount"))


@st.composite
def unique_st(draw, *, consecutive, with_dim):
    rank = draw(st.integers(1, 3))
    shape = tuple(draw(st.integers(1, 4)) for _ in range(rank))
    dtype = draw(st.sampled_from([torch.int64, torch.float32, torch.bool]))
    x = draw(tensor_st(shape, dtype, finite=True, domain=Interval(0, 3)))
    dim = draw(st.integers(-rank, rank - 1)) if with_dim else None
    fn = torch.unique_consecutive if consecutive else torch.unique
    return OpSample(
        (x,),
        UnaryPrimitive(
            partial(fn, dim=dim, return_inverse=True, return_counts=True)
        ),
    )


@st.composite
def membership_st(draw):
    shape = tuple(
        draw(st.integers(1, 4)) for _ in range(draw(st.integers(0, 3)))
    )
    dtype = draw(st.sampled_from([torch.int64, torch.float32, torch.float64]))
    x = draw(tensor_st(shape, dtype, finite=True, domain=Interval(-3, 3)))
    y = draw(
        tensor_st(
            (draw(st.integers(0, 8)),),
            dtype,
            finite=True,
            domain=Interval(-3, 3),
        )
    )
    return OpSample(
        (x, y),
        GapModule(partial(torch.isin, invert=draw(st.booleans())), "isin"),
    )
