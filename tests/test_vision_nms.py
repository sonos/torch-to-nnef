import pytest
import torch

from tests.utils import check_model_io_test
from torch_to_nnef import TractNNEF

vision = pytest.importorskip("torchvision")


@pytest.mark.parametrize("version", ["0.22.1", "0.23.11"])
@pytest.mark.parametrize("count", [0, 1, 4])
def test_nms(version, count):
    boxes = torch.tensor(
        [
            [0.0, 0.0, 4.0, 4.0],
            [1.0, 1.0, 4.0, 4.0],
            [0.0, 0.0, 4.0, 4.0],
            [9.0, 9.0, 10.0, 10.0],
        ]
    )
    scores = torch.tensor([0.5, -1.0, 0.5, -2.0])
    check_model_io_test(
        lambda x, s: vision.ops.nms(x, s, 0.5),
        (boxes[:count], scores[:count]),
        TractNNEF(version),
    )
