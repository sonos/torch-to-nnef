"""NNEF emitters by PyTorch operator namespace."""

from torch_to_nnef.op.aten import aten_to_nnef_tensor_and_ops
from torch_to_nnef.op.extras import t2n_extra_to_nnef_tensor_and_ops
from torch_to_nnef.op.quantized import quantized_node_to_nnef_tensor_and_ops
from torch_to_nnef.op.torchvision import torchvision_to_nnef_tensor_and_ops
from torch_to_nnef.torch_graph.torch_const import (
    ATEN_NAMESPACE,
    QUANTIZED_NAMESPACE,
    T2N_EXTRA_NAMESPACE,
    TORCHVISION_NAMESPACE,
)

OP_DISPATCHERS = {
    ATEN_NAMESPACE: aten_to_nnef_tensor_and_ops,
    QUANTIZED_NAMESPACE: quantized_node_to_nnef_tensor_and_ops,
    T2N_EXTRA_NAMESPACE: t2n_extra_to_nnef_tensor_and_ops,
    TORCHVISION_NAMESPACE: torchvision_to_nnef_tensor_and_ops,
}
