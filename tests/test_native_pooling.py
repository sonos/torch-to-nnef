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


@pytest.mark.parametrize("kind", ["Avg", "Max"])
@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("padding", [0, 1])
def test_ceil_pool(kind, rank, padding):
    model = getattr(torch.nn, f"{kind}Pool{rank}d")(
        3, stride=2, padding=padding, ceil_mode=True
    )
    x = -torch.rand(2, 3, *([6] * rank))
    _check(
        model,
        (x,),
        "tract_core_box" if kind == "Avg" else "tract_core_max_pool",
    )


@pytest.mark.parametrize("ceil", [False, True])
def test_exclude_pad(ceil):
    model = torch.nn.AvgPool2d(
        3, stride=2, padding=1, ceil_mode=ceil, count_include_pad=False
    )
    _check(model, (torch.randn(2, 3, 6, 7),), "tract_core_box")


def test_last_window_starts_in_padding():
    model = torch.nn.MaxPool2d(2, stride=2, padding=1, ceil_mode=True)
    _check(model, (-torch.rand(2, 3, 5, 5),), "tract_core_max_pool")


def test_older_target_keeps_standard_pool():
    _check(
        torch.nn.MaxPool2d(2), (torch.randn(2, 3, 6, 6),), "max_pool", "0.23.11"
    )


@pytest.mark.parametrize("kind", ["Avg", "Max"])
def test_unbatched_pool(kind):
    model = getattr(torch.nn, kind + "Pool2d")(3, stride=2, ceil_mode=True)
    _check(
        model,
        (torch.randn(3, 6, 6),),
        "tract_core_box" if kind == "Avg" else "tract_core_max_pool",
    )
