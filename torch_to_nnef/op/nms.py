"""Torchvision NMS through tract's ONNX registry."""

import torch

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.helper import (
    add_single_output_op,
    get_or_add_tensor_variable_in_nnef,
)


def emit_nms(g, node, name_to_tensor, target):
    boxes, scores, threshold = node.inputs
    if not isinstance(target, TractNNEF) or target.version < "0.17.1":
        raise T2NErrorNotImplemented("torchvision NMS requires tract >= 0.17.1")
    if (
        boxes.dtype != torch.float32
        or scores.dtype != boxes.dtype
        or threshold.data is None
    ):
        raise T2NErrorNotImplemented(
            "NMS requires f32 boxes and scores and a constant IoU threshold"
        )
    add_single_output_op(
        g,
        node,
        name_to_tensor,
        "torchvision_nms",
        inputs=[
            get_or_add_tensor_variable_in_nnef(g, x, name_to_tensor)
            for x in (boxes, scores)
        ],
        attrs={"threshold": float(threshold.data)},
        force_consistent_inputs_shapes=False,
    )
    return ["torchvision_nms"]
