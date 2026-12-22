"""Preserve PyTorch channel windows in local response normalization."""

from typing import NamedTuple

from torch import nn

from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.custom_extractors.base import (
    ExportBinding,
    ModuleInfoExtractor,
)


class _LRNSettings(NamedTuple):
    size: int
    alpha: float
    beta: float
    k: float


class LocalResponseNormExtractor(ModuleInfoExtractor):
    MODULE_CLASS = nn.LocalResponseNorm
    EXPORT_SETTINGS = _LRNSettings

    @classmethod
    def bind_export_call(cls, module, inputs, outputs, inference_target):
        if len(inputs) == 1 and cls.outputs_match(outputs, inputs[0]):
            return ExportBinding(cls, cls.export_settings(module))
        return None

    def convert_to_nnef(
        self,
        g,
        node,
        name_to_tensor,
        null_ref,
        torch_graph,
        inference_target,
        **kwargs,
    ):
        # pylint: disable-next=import-outside-toplevel
        from torch_to_nnef.op import helper

        layer = (
            node.export_binding.settings if node.export_binding else node.op_ref
        )
        x = helper.get_or_add_tensor_variable_in_nnef(
            g, node.inputs[0], name_to_tensor
        )
        attrs = {
            "alpha": float(layer.alpha),
            "beta": float(layer.beta),
            "bias": float(layer.k),
        }
        if (
            isinstance(inference_target, TractNNEF)
            and inference_target.version >= "0.11.0"
            and layer.size % 2
        ):
            helper.add_single_output_op(
                g,
                node,
                name_to_tensor,
                "tract_onnx_lrn",
                inputs=[x],
                attrs={**attrs, "size": layer.size},
            )
            return ["tract_onnx"]

        # PyTorch puts the extra channel of an even window on the left.
        rank = len(x.shape)
        padding = [(0, 0)] * rank
        padding[2] = (layer.size // 2, (layer.size - 1) // 2)
        helper.add_single_output_op(
            g,
            node,
            name_to_tensor,
            "channel_lrn",
            inputs=[x],
            attrs={
                **attrs,
                "axes": [0, 2, 1, *range(3, rank)],
                "window": [1, 1, layer.size] + [1] * (rank - 3),
                "padding": padding,
                "valid": [(0, 0)] * rank,
            },
        )
        return ["channel_lrn"]
