"""Translate torchvision::* operators to NNEF."""

import torch

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.helper import OpHelper, OpRegistry
from torch_to_nnef.op.namespaces import (
    TORCHVISION_NAMESPACE,
    split_op_kind,
)

OP_REGISTRY = OpRegistry(torch_mod_id=TORCHVISION_NAMESPACE)


def torchvision_to_nnef_tensor_and_ops(
    g, node, name_to_tensor, null_ref, *, torch_graph, inference_target
):
    """Dispatch a torchvision operator to its registered emitter."""
    namespace, name = split_op_kind(node.kind)
    assert namespace == OP_REGISTRY.torch_mod_id
    return OP_REGISTRY.get(name)(
        g=g,
        node=node,
        name_to_tensor=name_to_tensor,
        null_ref=null_ref,
        torch_graph=torch_graph,
        inference_target=inference_target,
        op_helper=OpHelper(g, node, name_to_tensor, null_ref, inference_target),
    )


@OP_REGISTRY.register()
def nms(node, op_helper, inference_target, **kwargs):
    """Emit NMS through tract's ONNX registry."""
    boxes, scores, threshold = node.inputs
    if (
        not isinstance(inference_target, TractNNEF)
        or inference_target.version < "0.17.1"
    ):
        raise T2NErrorNotImplemented("torchvision NMS requires tract >= 0.17.1")
    if (
        boxes.dtype != torch.float32
        or scores.dtype != boxes.dtype
        or threshold.data is None
    ):
        raise T2NErrorNotImplemented(
            "NMS requires f32 boxes and scores and a constant IoU threshold"
        )
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "torchvision_nms",
        inputs=op_helper.data_nodes_to_nnef_tensors((boxes, scores)),
        maybe_cast_align_tract=False,
        attrs={"threshold": float(threshold.data)},
        force_consistent_inputs_shapes=False,
    )
    return ["torchvision_nms"]
