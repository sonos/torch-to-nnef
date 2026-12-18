import pytest
import torch

from tests.utils import check_model_io_test
from torch_to_nnef import TractNNEF


@pytest.mark.parametrize("version", ["0.22.1", "0.23.11"])
@pytest.mark.parametrize("shape", [(2, 5, 3), (1, 4, 3, 2)])
@pytest.mark.parametrize("size", [3, 4])
def test_channel_lrn(version, shape, size):
    layer = torch.nn.LocalResponseNorm(size, alpha=0.3, beta=0.6, k=1.2)
    check_model_io_test(
        torch.nn.Sequential(layer), (torch.randn(shape),), TractNNEF(version)
    )
