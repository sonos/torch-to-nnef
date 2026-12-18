import tarfile

import pytest
import torch

from tests.utils import check_model_io_test
from torch_to_nnef.inference_target import TractNNEF


def _check(model, inputs, op, version="0.23.12"):
    def inspect_graph(_, path):
        with tarfile.open(path) as archive:
            graph = archive.extractfile("graph.nnef").read().decode()
        assert op + "(" in graph

    check_model_io_test(
        model, inputs, TractNNEF(version), callback_post_export=inspect_graph
    )


@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("tail", [(), (3,)])
def test_scatter_nd(accumulate, tail):
    def model(x, i, j, v):
        return x.index_put((i, j), v, accumulate=accumulate)

    inputs = (
        torch.randn(3, 4, *tail),
        torch.tensor([0, -1, 0]),
        torch.tensor([1, 0, 1 if accumulate else 2]),
        torch.randn(3, *tail),
    )
    _check(model, inputs, "tract_core_scatter_nd", "0.23.11")


def test_downsample():
    _check(
        lambda x: x[:, 1::3],
        (torch.randn(2, 11),),
        "tract_core_downsample",
        "0.23.11",
    )
