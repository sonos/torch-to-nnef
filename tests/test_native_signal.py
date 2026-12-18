import tarfile

import pytest
import torch

from tests.utils import check_model_io_test
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.utils import torch_version


def _check(model, inputs, op, version=None):
    def inspect_graph(_, path):
        with tarfile.open(path) as archive:
            graph = archive.extractfile("graph.nnef").read().decode()
        assert f" = {op}(" in graph

    target = TractNNEF.latest() if version is None else TractNNEF(version)
    check_model_io_test(
        model, inputs, target, callback_post_export=inspect_graph
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.int32, torch.float16])
def test_native_cumsum(dtype):
    if dtype == torch.float16 and torch_version() < "2.2.0":
        pytest.skip("No float16 CPU cumsum kernel before PyTorch 2.2")
    _check(
        lambda x: x.cumsum(-2),
        (torch.arange(24).reshape(2, 3, 4).to(dtype),),
        "tract_core_cumsum",
    )


@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("shape", [(9, 6, 2), (2, 9, 6, 2)])
def test_native_istft(shape, center):
    window = torch.hann_window(16) if center else torch.ones(16)

    def model(x):
        return torch.istft(
            torch.view_as_complex(x), 16, 4, window=window, center=center
        )

    _check(model, (torch.randn(shape),), "tract_core_istft")


@pytest.mark.parametrize(
    "version,op",
    [
        ("0.22.1", "tract_cumsum"),
        ("0.23.8", "tract_cumsum"),
        ("0.23.9", "tract_core_cumsum"),
    ],
)
def test_cumsum_version_gate(version, op):
    _check(lambda x: x.cumsum(0), (torch.randn(4, 5),), op, version)


def test_rectangular_istft():
    def model(x):
        return torch.istft(torch.view_as_complex(x), 16, 4)

    _check(model, (torch.randn(2, 9, 10, 2),), "tract_core_istft")
