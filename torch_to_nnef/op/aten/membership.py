"""Membership comparison with a zero-safe reduction over the test set."""

import logging

import torch

from torch_to_nnef.dtypes import TORCH_DTYPE_TO_TRACT_STR
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.helper import AtenOpRegistry
from torch_to_nnef.torch_graph.ir_data import PythonConstant

LOGGER = logging.getLogger(__name__)
OP_REGISTRY = AtenOpRegistry()


@OP_REGISTRY.register()
def isin(node, op_helper, inference_target, **kwargs):
    """Test membership without relying on the assume_unique hint."""
    if not isinstance(inference_target, TractNNEF):
        raise T2NErrorNotImplemented("isin requires TractNNEF")
    LOGGER.warning(
        "Exporting isin (%s) uses O(N*M) pairwise comparison time and "
        "temporary storage, where N and M are the element and test-set "
        "sizes. Large runtime inputs may be slow or exhaust memory. "
        "Benchmark your maximum input sizes; consider a native Tract "
        "implementation for large sets.",
        node.outputs[0].export_name,
    )
    elements, tests, _, invert = node.inputs

    def example(value):
        if isinstance(value, PythonConstant):
            return value.data
        return torch.empty(() if value.rank == 0 else (1,), dtype=value.dtype)

    dtype = torch.result_type(example(elements), example(tests))
    # Construct Python scalars in the promoted dtype before serialization.
    # The generic scalar conversion uses float32, irreversibly rounding a
    # Python float even when it will be compared against float64 elements.
    operands = [
        PythonConstant(
            name=f"{node.outputs[0].export_name}_operand_{i}",
            data=torch.tensor(value.data, dtype=dtype),
        )
        if isinstance(value, PythonConstant)
        else value
        for i, value in enumerate((elements, tests))
    ]
    tensors = op_helper.data_nodes_to_nnef_tensors(operands)
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "tract_isin",
        inputs=tensors,
        attrs={
            "axis": len(tensors[0].shape),
            "leading_axes": list(range(len(tensors[0].shape))),
            "invert": invert.data,
            "value_dtype": TORCH_DTYPE_TO_TRACT_STR[dtype],
        },
        maybe_cast_align_tract=False,
        force_consistent_inputs_shapes=False,
    )
    return ["membership", "tract_core"]
