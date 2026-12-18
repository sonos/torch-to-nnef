import pytest
import torch

from tests.utils import check_model_io_test
from torch_to_nnef import TractNNEF
from torch_to_nnef.exceptions import T2NErrorMissingOpEmitter
from torch_to_nnef.op import torchvision as vision_ops
from torch_to_nnef.op.helper import OpRegistry
from torch_to_nnef.op.namespaces import TORCHVISION_NAMESPACE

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


def test_nms_requires_torchvision_registration(monkeypatch):
    monkeypatch.setattr(
        vision_ops, "OP_REGISTRY", OpRegistry(TORCHVISION_NAMESPACE)
    )
    with pytest.raises(T2NErrorMissingOpEmitter, match="nms"):
        check_model_io_test(
            lambda x, s: vision.ops.nms(x, s, 0.5),
            (torch.tensor([[0.0, 0.0, 4.0, 4.0]]), torch.ones(1)),
            TractNNEF.latest(),
        )
