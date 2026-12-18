import tarfile

import pytest
import torch

from tests.utils import check_model_io_test
from torch_to_nnef.inference_target import TractNNEF


def _check(model, inputs, op, version=None):
    def inspect_graph(_, path):
        with tarfile.open(path) as archive:
            graph = archive.extractfile("graph.nnef").read().decode()
        assert f" = {op}(" in graph

    target = TractNNEF.latest() if version is None else TractNNEF(version)
    check_model_io_test(
        model, inputs, target, callback_post_export=inspect_graph
    )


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
    _check(model, inputs, "tract_core_scatter_nd", version)


def test_downsample():
    _check(
        lambda x: x[:, 1::3],
        (torch.randn(2, 11),),
        "tract_core_downsample",
    )
