"""Finite differences concatenate runtime and constant boundaries once."""

import pytest
import torch

from tests.proptest.comparator import assert_outputs_close_nan_aware
from torch_to_nnef import TractNNEF
from torch_to_nnef.inference_target.tract import TractCheckTolerance


class Diff(torch.nn.Module):
    def __init__(self, n, dim, boundaries):
        super().__init__()
        self.n = n
        self.dim = dim
        self.boundaries = boundaries

    def forward(self, x, *boundaries):
        kwargs = dict(zip(self.boundaries.split("_"), boundaries, strict=True))
        return torch.diff(x, n=self.n, dim=self.dim, **kwargs)


@pytest.mark.parametrize("boundaries", ["prepend", "append", "prepend_append"])
@pytest.mark.parametrize("n,dim", [(1, -1), (2, 0), (3, 1)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_diff_boundaries(boundaries, n, dim, dtype):
    x = torch.arange(24).reshape(2, 3, 4).to(dtype).square()
    shape = list(x.shape)
    shape[dim] = 2
    before = torch.full(shape, -7, dtype=dtype)
    after = torch.full(shape, 53, dtype=dtype)
    assert_outputs_close_nan_aware(
        Diff(n, dim, boundaries),
        (
            x,
            *(
                value
                for name, value in [("prepend", before), ("append", after)]
                if name in boundaries
            ),
        ),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


def test_diff_boundary_promotes_dtype():
    assert_outputs_close_nan_aware(
        Diff(2, -1, "prepend_append"),
        (
            torch.tensor([1, 4, 9], dtype=torch.int64),
            torch.tensor([0.5]),
            torch.tensor([16.5]),
        ),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


def test_diff_empty_boundary():
    assert_outputs_close_nan_aware(
        Diff(1, -1, "prepend_append"),
        (torch.tensor([1.0, 4.0, 9.0]), torch.empty(0), torch.tensor([16.0])),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )


def test_diff_constant_and_computed_boundaries():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("before", torch.tensor([[-1], [4]]))

        def forward(self, positions):
            # Transformers' packed-sequence detection uses a prepended
            # position; retain the boundary even when the input has length 1.
            return torch.diff(
                positions,
                dim=-1,
                prepend=self.before,
                append=positions[:, -1:] + 2,
            )

    assert_outputs_close_nan_aware(
        Model(),
        (torch.tensor([[0], [5]]),),
        TractNNEF.latest(),
        tolerance=TractCheckTolerance.EXACT,
    )
