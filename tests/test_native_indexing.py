import pytest
import torch

from tests.utils import check_native_tract_op


@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("tail", [(), (3,)])
@pytest.mark.parametrize(
    "version", ["0.23.11", None], ids=["minimum", "latest"]
)
def test_scatter_nd(accumulate, tail, version):
    def model(x, i, j, v):
        return x.index_put((i, j), v, accumulate=accumulate)

    inputs = (
        torch.randn(3, 4, *tail),
        torch.tensor([0, -1, 0]),
        torch.tensor([1, 0, 1 if accumulate else 2]),
        torch.randn(3, *tail),
    )
    check_native_tract_op(model, inputs, "tract_core_scatter_nd", version)


def test_downsample():
    check_native_tract_op(
        lambda x: x[:, 1::3],
        (torch.randn(2, 11),),
        "tract_core_downsample",
    )
