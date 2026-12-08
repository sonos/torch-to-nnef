"""Consecutive runs and sorted unique values with runtime output extents."""

import logging

import nnef
import numpy as np
import torch
from nnef_tools.model import Tensor as NTensor

from torch_to_nnef.dtypes import TORCH_DTYPE_TO_TRACT_STR
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.aten.order_statistics import _write_output
from torch_to_nnef.op.helper import AtenOpRegistry
from torch_to_nnef.torch_graph.ir_data import PythonConstant
from torch_to_nnef.utils import torch_version

LOGGER = logging.getLogger(__name__)
OP_REGISTRY = AtenOpRegistry()


@OP_REGISTRY.register(
    torch_op_ids=[
        "unique_consecutive",
        "_unique2",
        "_unique",
        "unique_dim",
        "unique_dim_consecutive",
    ]
)
def unique(node, op_helper, inference_target, **kwargs):
    """Deduplicate a flattened tensor, preserving optional inverse/counts."""
    if (
        not isinstance(inference_target, TractNNEF)
        or inference_target.version < "0.23.11"
    ):
        raise T2NErrorNotImplemented("unique requires Tract >= 0.23.11")
    source = node.inputs[0]
    if source.dtype.is_complex:
        raise T2NErrorNotImplemented("unique does not support complex tensors")
    legacy_flat = (
        node.kind in ("aten::_unique", "aten::_unique2")
        and torch_version() < "2.2.0"
    )
    if legacy_flat and not node.inputs[1].data:
        raise T2NErrorNotImplemented(
            "unique sorted=False before PyTorch 2.2 uses a hash-dependent "
            "order; use sorted=True"
        )
    consecutive = node.kind in (
        "aten::unique_consecutive",
        "aten::unique_dim_consecutive",
    )
    dim = (
        node.inputs[3].data if node.kind == "aten::unique_consecutive" else None
    )
    if node.kind in ("aten::unique_dim", "aten::unique_dim_consecutive"):
        dim = node.inputs[1].data
    if dim is not None and not consecutive:
        LOGGER.warning(
            "Exporting dimension-wise unique (%s) uses O(N*N*D) pairwise "
            "row comparison time and temporary storage, where N is the "
            "size of the selected dimension and D is the number of values "
            "per slice. Large runtime inputs may be slow or exhaust "
            "memory. Benchmark your maximum input sizes; consider a "
            "native Tract implementation for large row sets.",
            node.outputs[0].export_name,
        )
    flag_offset = {"aten::unique_consecutive": 1, "aten::unique_dim": 3}.get(
        node.kind, 2
    )
    enabled = [True] + [
        v.data
        for v in node.inputs[flag_offset : flag_offset + len(node.outputs) - 1]
    ]
    # The legacy flat kernel also returns its inverse when only counts
    # were requested: it computes both through the same hash table.
    if legacy_flat and len(enabled) == 3 and enabled[2]:
        enabled[1] = True
    # ATen's CPU dimension kernels return inverse/counts even when their
    # public API flags are false (the Python API merely hides the tensors).
    if dim is not None:
        enabled = [True] * len(node.outputs)
    x = op_helper.get_or_add_tensor_variable_in_nnef(source)
    outputs = []
    base = node.outputs[0].export_name
    if dim is not None:
        dim %= source.rank
        axes = [dim] + [i for i in range(source.rank) if i != dim]
        x = op_helper.add_intermediate_op(
            x, "transpose", {"axes": axes}, [x.shape[i] for i in axes], "rows"
        )
    for suffix, dtype in (
        ("values", x.dtype),
        ("inverse", np.int64),
        ("counts", np.int64),
    ):
        shape = (
            ([-1] + list(x.shape[1:]))
            if dim is not None and suffix == "values"
            else [-1]
        )
        t = NTensor(op_helper.g, f"{base}_{suffix}", shape=shape, dtype=dtype)
        op_helper.name_to_tensor[t.name] = t
        outputs.append(t)
    attrs = {
        "value_dtype": TORCH_DTYPE_TO_TRACT_STR[source.dtype],
        "sort_dtype": "i64"
        if source.dtype == torch.bool
        else TORCH_DTYPE_TO_TRACT_STR[source.dtype],
        "count_symbol": f"{base}_unique_count",
    }
    if dim is None and not consecutive:
        attrs["reject_nan"] = legacy_flat
    op_helper.cast_and_add_nnef_operation(
        type="tract_unique_"
        + ("" if consecutive else "sorted_")
        + ("dim" if dim is not None else "flat"),
        inputs=(x,),
        outputs=tuple(outputs),
        attribs=attrs,
        force_consistent_inputs_shapes=False,
    )
    for i, out in enumerate(node.outputs):
        if not enabled[i]:
            empty = op_helper.get_or_add_tensor_variable_in_nnef(
                PythonConstant(
                    name=f"{base}_empty_{i}",
                    data=torch.empty(0, dtype=torch.int64),
                )
            )
            _write_output(op_helper, out, empty)
        elif i == 0 and dim is not None:
            _write_output(
                op_helper,
                out,
                outputs[i],
                "transpose",
                {"axes": [axes.index(j) for j in range(source.rank)]},
            )
        elif i == 1 and dim is None:
            shape = op_helper.add_intermediate_op(
                x, "tract_core_shape_of", {}, [source.rank], "shape"
            )
            _write_output(
                op_helper,
                out,
                outputs[i],
                "reshape",
                {"shape": nnef.Identifier(shape.name)},
            )
        else:
            _write_output(op_helper, out, outputs[i])
    return ["unique", "cumsum", "tract_core", "tract_onnx"]
