"""NNEF emitters by PyTorch operator namespace."""

from torch_to_nnef.op.aten import aten_to_nnef_tensor_and_ops
from torch_to_nnef.op.extras import t2n_extra_to_nnef_tensor_and_ops
from torch_to_nnef.op.quantized import quantized_node_to_nnef_tensor_and_ops
from torch_to_nnef.op.torchvision import torchvision_to_nnef_tensor_and_ops

OP_DISPATCHERS = {
    "aten": aten_to_nnef_tensor_and_ops,
    "quantized": quantized_node_to_nnef_tensor_and_ops,
    "t2n_extra": t2n_extra_to_nnef_tensor_and_ops,
    "torchvision": torchvision_to_nnef_tensor_and_ops,
}
