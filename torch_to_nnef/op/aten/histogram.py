"""Histogram and integer counting through indexed accumulation."""

import torch

from torch_to_nnef.dtypes import TORCH_DTYPE_TO_TRACT_STR
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.helper import AtenOpRegistry
from torch_to_nnef.torch_graph.ir_data import PythonConstant
from torch_to_nnef.utils import torch_version

OP_REGISTRY = AtenOpRegistry()


@OP_REGISTRY.register()
def histc(node, op_helper, inference_target, **kwargs):
    """Count runtime values into a fixed number of equal-width bins."""
    if (
        not isinstance(inference_target, TractNNEF)
        or inference_target.version < "0.23.11"
    ):
        raise T2NErrorNotImplemented("histc requires Tract >= 0.23.11")
    source, bins, lower, upper = node.inputs
    if source.dtype == torch.float16:
        raise T2NErrorNotImplemented(
            "histc float16 accumulation depends on PyTorch's thread-local "
            "rounding and cannot be reproduced by integer accumulation; "
            "cast the input to float32 before histc"
        )
    if source.dtype not in (torch.float32, torch.float64):
        raise T2NErrorNotImplemented(f"histc does not support {source.dtype}")
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "tract_histc",
        inputs=op_helper.data_nodes_to_nnef_tensors([source])
        + [
            op_helper.get_or_add_tensor_variable_in_nnef(
                PythonConstant(
                    name=f"{node.outputs[0].export_name}_{name}",
                    data=torch.tensor(value.data, dtype=torch.float64),
                )
            )
            for name, value in (("lower", lower), ("upper", upper))
        ]
        + [
            op_helper.get_or_add_tensor_variable_in_nnef(
                PythonConstant(
                    name=f"{node.outputs[0].export_name}_range_limits",
                    # Exact powers avoid logarithm rounding at powers of two.
                    data=torch.tensor(
                        [2.0**e for e in range(24, 128)]
                        if source.dtype == torch.float32
                        else [2.0**e for e in range(53, 1024)],
                        dtype=torch.float64,
                    ),
                )
            )
        ],
        attrs={
            "bins": bins.data,
            "output_dtype": TORCH_DTYPE_TO_TRACT_STR[source.dtype],
            "legacy": torch_version() < "2.0.0",
            "correct_range": torch_version() >= "2.10.0",
            "epsilon": torch.finfo(source.dtype).eps,
        },
        maybe_cast_align_tract=False,
        force_consistent_inputs_shapes=False,
    )
    return ["histogram", "tract_core"]


@OP_REGISTRY.register()
def bincount(node, op_helper, inference_target, **kwargs):
    """Accumulate counts or weights into a runtime-sized integer domain."""
    if (
        not isinstance(inference_target, TractNNEF)
        or inference_target.version < "0.23.11"
    ):
        raise T2NErrorNotImplemented("bincount requires Tract >= 0.23.11")
    source, weights, minlength = node.inputs
    weighted = (
        not isinstance(weights, PythonConstant) or weights.data is not None
    )
    tensors = op_helper.data_nodes_to_nnef_tensors([source])
    if weighted:
        if source.shape[0] == 0:
            raise T2NErrorNotImplemented(
                "weighted bincount requires nonempty input: "
                "PyTorch changes its result dtype for empty input"
            )
        tensors += op_helper.data_nodes_to_nnef_tensors([weights])
    else:
        tensors += [
            op_helper.get_or_add_tensor_variable_in_nnef(
                PythonConstant(
                    name=f"{node.outputs[0].export_name}_one",
                    data=torch.tensor(1),
                )
            )
        ]
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "tract_bincount",
        inputs=tensors,
        attrs={
            "minlength": minlength.data,
            "weighted": weighted,
            "output_dtype": TORCH_DTYPE_TO_TRACT_STR[node.outputs[0].dtype],
        },
        maybe_cast_align_tract=False,
        force_consistent_inputs_shapes=False,
    )
    return ["histogram", "tract_core"]
