"""Cumulative ops (cumsum, cumprod, cummax, cummin, logcumsumexp)."""

import logging

import numpy as np
import torch
from nnef_tools.model import Tensor as NTensor

from torch_to_nnef.dtypes import (
    TORCH_DTYPE_TO_TRACT_STR,
    TORCH_TO_NUMPY_DTYPE,
    numpy_dtype_to_tract_str,
)
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.helper import (
    AtenOpRegistry,
    cast_and_add_nnef_operation,
    pick_axis,
)
from torch_to_nnef.torch_graph import PythonConstant

LOGGER = logging.getLogger(__name__)

OP_REGISTRY = AtenOpRegistry()


def _cumulative_scan_dtype(input_node, node):
    """Dtype a cumulative scan runs in, or None to scan in the input dtype.

    torch accumulates a half precision (f16, bf16) cumulative op in f32,
    rounding only each output: a half precision scan state would round every
    partial result instead. A requested or promoted output dtype (e.g.
    ``cumsum(x_i32)`` gives i64) is applied before the scan.
    """
    input_dtype = input_node.dtype
    output_dtype = node.outputs[0].dtype
    if input_dtype is None or output_dtype is None:
        return None
    if output_dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    if input_dtype != output_dtype:
        return output_dtype
    return None


def _cumulative_scan_input(node, op_helper, input_node):
    """NNEF input of a cumulative scan, cast to the dtype it runs in.

    Returns ``(x, scan_dtype, final_cast)``: ``scan_dtype`` is None when the
    scan runs in the input dtype, ``final_cast`` tells whether the scan result
    must be cast to the output dtype.
    """
    x = op_helper.get_or_add_tensor_variable_in_nnef(input_node)
    scan_dtype = _cumulative_scan_dtype(input_node, node)
    if scan_dtype is None:
        return x, None, False
    output_dtype = node.outputs[0].dtype
    if (
        output_dtype in (torch.float16, torch.bfloat16)
        and input_node.dtype != output_dtype
    ):
        # torch rounds the input to the requested dtype, then accumulates.
        x = op_helper.emit_dtype_cast(
            node, x, TORCH_DTYPE_TO_TRACT_STR[output_dtype]
        )
    x = op_helper.emit_dtype_cast(node, x, TORCH_DTYPE_TO_TRACT_STR[scan_dtype])
    return x, scan_dtype, scan_dtype != output_dtype


def _first_slice_shape(x, axis: int):
    """Shape of `x[..., 0:1, ...]` along `axis`."""
    return tuple(1 if i == axis else d for i, d in enumerate(x.shape))


def _scan_zeros_like(node, op_helper, first, suffix: str):
    """Zeros with the dtype and shape of `first`, a scan init.

    `first - first` is NaN where `first` is inf or NaN, poisoning every
    scan output: `x < x` is false for any value, so its cast is always 0.
    """
    is_false = op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "lt",
        inputs=[first, first],
        output_tensor_name_suffix=f"{suffix}_false",
        maybe_cast_align_tract=False,
    )
    is_false.dtype = np.bool_
    is_false.shape = tuple(first.shape)
    zeros = op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "tract_core_cast",
        inputs=is_false,
        attrs={"to": numpy_dtype_to_tract_str(first.dtype)},
        output_tensor_name_suffix=suffix,
        maybe_cast_align_tract=False,
    )
    zeros.dtype = first.dtype
    zeros.shape = tuple(first.shape)
    return zeros


@OP_REGISTRY.register()
def cumsum(node, op_helper, inference_target, **kwargs):
    """Use native CumSum when available, preserving scan dtype promotion."""
    input_node, dim_node = node.inputs[:2]
    if not isinstance(inference_target, TractNNEF):
        raise T2NErrorNotImplemented("cumsum need `TractNNEF` inference target")

    axis = pick_axis(input_node, dim_node.data)
    output_dtype = node.outputs[0].dtype
    x, scan_dtype, final_cast = _cumulative_scan_input(
        node, op_helper, input_node
    )

    native = inference_target.version >= "0.23.9"
    if native:
        inputs = [x]
        attrs = {"axis": axis, "exclusive": False, "reverse": False}
    else:
        # build zero init slice with shape [1, ...]
        first = op_helper.add_single_output_op_from_nnef_tensors(
            node,
            "slice",
            inputs=x,
            attrs={
                "axes": [axis],
                "begin": [0],
                "end": [1],
                "stride": [1],
            },
            output_tensor_name_suffix="cumsum_first",
            pass_quantization_params=True,
        )
        if scan_dtype is not None:
            first.dtype = x.dtype
        first.shape = _first_slice_shape(x, axis)
        init = _scan_zeros_like(node, op_helper, first, "cumsum_init")

        inputs = [x, init]
        attrs = {"axis": axis}
    summed = op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "tract_core_cumsum" if native else "tract_cumsum",
        inputs=inputs,
        attrs=attrs,
        output_tensor_name_suffix="cumsum_acc" if final_cast else "",
        pass_quantization_params=True,
    )
    if scan_dtype is not None:
        summed.dtype = x.dtype
    if final_cast:
        op_helper.add_single_output_op_from_nnef_tensors(
            node,
            "tract_core_cast",
            inputs=summed,
            attrs={"to": TORCH_DTYPE_TO_TRACT_STR[output_dtype]},
            maybe_cast_align_tract=False,
        )
    return ["tract_core"] if native else ["cumsum", "tract_core"]


@OP_REGISTRY.register()
def cumprod(node, op_helper, inference_target, **kwargs):
    """Map PyTorch: 'aten:cumprod' to NNEF using a scan fragment.

    Mirror of `cumsum` with a `mul` scan body and an init of `1` (built
    pointwise via `mul(first, 0) + 1` to keep init shape-matching).
    """
    input_node, dim_node = node.inputs[:2]
    if not isinstance(inference_target, TractNNEF):
        raise T2NErrorNotImplemented(
            "cumprod need `TractNNEF` inference target"
        )

    axis = pick_axis(input_node, dim_node.data)
    output_dtype = node.outputs[0].dtype
    x, scan_dtype, final_cast = _cumulative_scan_input(
        node, op_helper, input_node
    )

    first = op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "slice",
        inputs=x,
        attrs={
            "axes": [axis],
            "begin": [0],
            "end": [1],
            "stride": [1],
        },
        output_tensor_name_suffix="cumprod_first",
        pass_quantization_params=True,
    )
    if scan_dtype is not None:
        first.dtype = x.dtype
    first.shape = _first_slice_shape(x, axis)
    # init = 1, shape-matched to `first`. Build via `0 * first + 1`
    # where the `1` is a scalar PythonConstant broadcast into `first`'s
    # shape by `add`.
    zeroed = _scan_zeros_like(node, op_helper, first, "cumprod_zero")
    one_const = PythonConstant(
        name=f"{node.outputs[0].export_name}_cumprod_one",
        data=torch.tensor(
            1.0, dtype=scan_dtype or input_node.dtype or torch.float32
        ),
    )
    one_ref = op_helper.get_or_add_tensor_variable_in_nnef(one_const)
    init = op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "add",
        inputs=[zeroed, one_ref],
        output_tensor_name_suffix="cumprod_init",
        pass_quantization_params=True,
        maybe_cast_align_tract=scan_dtype is None,
    )
    if scan_dtype is not None:
        init.dtype = x.dtype
    init.shape = tuple(first.shape)

    prod = op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "tract_cumprod",
        inputs=[x, init],
        attrs={"axis": axis},
        output_tensor_name_suffix="cumprod_acc" if final_cast else "",
        pass_quantization_params=True,
    )
    if scan_dtype is not None:
        prod.dtype = x.dtype
    if final_cast:
        op_helper.add_single_output_op_from_nnef_tensors(
            node,
            "tract_core_cast",
            inputs=prod,
            attrs={"to": TORCH_DTYPE_TO_TRACT_STR[output_dtype]},
            maybe_cast_align_tract=False,
        )
    return ["cumprod", "tract_core"]


def _emit_cum_minmax(node, op_helper, inference_target, op_label: str):
    """Shared body for `cummax` / `cummin`.

    PyTorch returns `(values, indices)` so the IR node has two outputs.
    We run two single-output scans (mirror of `cumsum`):

    * `tract_cum{max,min}_values` returns running max / min values.
    * `tract_cum{max,min}_indices` keeps a `(running_val, running_idx)`
      pair in its state but emits only the index, so we don't need to
      teach `tract_core_scan` about multi-output deserialisation.

    The index scans use `ge` / `le` so ties take the last occurrence, as
    PyTorch does. The fragments are typed `scalar`: integer inputs are not
    supported yet.
    """
    if not isinstance(inference_target, TractNNEF):
        raise T2NErrorNotImplemented(
            f"{op_label} need `TractNNEF` inference target"
        )
    input_node, dim_node = node.inputs[:2]
    axis = pick_axis(input_node, dim_node.data)
    if not isinstance(input_node.shape[axis], int):
        raise T2NErrorNotImplemented(
            f"{op_label} on dynamic axis {axis} not yet supported"
        )
    k = input_node.shape[axis]
    input_dtype = input_node.dtype or torch.float32
    if not input_dtype.is_floating_point:
        raise T2NErrorNotImplemented(
            f"{op_label} on {input_dtype} inputs: the tract fragment only "
            "takes floating point tensors"
        )
    # `init_val` is `-inf` for cummax (so the first step's input always
    # wins the compare) and `+inf` for cummin.
    sentinel = float("-inf") if op_label == "cummax" else float("inf")
    base = node.outputs[0].export_name

    g = op_helper.g
    name_to_tensor = op_helper.name_to_tensor

    x = op_helper.get_or_add_tensor_variable_in_nnef(input_node)

    # `node` has two outputs (values, indices), so the
    # `add_single_output_op_from_nnef_tensors` helper isn't usable here
    # (it asserts single-output). Build intermediates manually.
    slice_shape = list(input_node.shape)
    slice_shape[axis] = 1
    np_dtype = TORCH_TO_NUMPY_DTYPE[input_dtype]

    def _emit_intermediate(
        op_type, inputs_, suffix, attrs=None, shape=None, dtype=None
    ):
        out_name = f"{base}_{suffix}"
        out_t = NTensor(
            g,
            out_name,
            dtype=dtype or np_dtype,
            shape=shape or slice_shape,
        )
        name_to_tensor[out_name] = out_t
        cast_and_add_nnef_operation(
            name_to_tensor=name_to_tensor,
            graph=g,
            type=op_type,
            name=f"{out_name}_op",
            inputs=tuple(inputs_),
            outputs=(out_t,),
            attribs=attrs or {},
        )
        return out_t

    first = _emit_intermediate(
        "slice",
        [x],
        f"{op_label}_first",
        attrs={
            "axes": [axis],
            "begin": [0],
            "end": [1],
            "stride": [1],
        },
    )
    # zeros as `cast(x < x)`: `first - first` is NaN where `first` is inf
    is_false = _emit_intermediate(
        "lt", [first, first], f"{op_label}_false", dtype=np.bool_
    )
    zeroed = _emit_intermediate(
        "tract_core_cast",
        [is_false],
        f"{op_label}_zero",
        attrs={"to": numpy_dtype_to_tract_str(np_dtype)},
    )
    sentinel_const = PythonConstant(
        name=f"{base}_{op_label}_sentinel",
        data=torch.tensor(sentinel, dtype=input_dtype),
    )
    sentinel_ref = op_helper.get_or_add_tensor_variable_in_nnef(sentinel_const)
    init_val = _emit_intermediate(
        "add", [zeroed, sentinel_ref], f"{op_label}_init_val"
    )

    # 1st scan: running values into `node.outputs[0]`.
    values_ref = op_helper.get_or_add_tensor_variable_in_nnef(
        node.outputs[0], prevent_variable=True
    )
    cast_and_add_nnef_operation(
        name_to_tensor=op_helper.name_to_tensor,
        graph=op_helper.g,
        type=f"tract_{op_label}_values",
        name=f"{node.outputs[0].export_name}_{op_label}_values",
        inputs=(x, init_val),
        outputs=(values_ref,),
        attribs={"axis": axis},
    )

    # `idx_full`: tensor of shape `input_node.shape` with `arange(K)`
    # broadcast along `axis`. Each scan step picks the per-position
    # index without needing a separate step counter.
    idx_shape = [1] * input_node.rank
    idx_shape[axis] = k
    idx_arange = torch.arange(k, dtype=torch.int64).reshape(idx_shape)
    idx_data = idx_arange.expand(list(input_node.shape)).contiguous()
    idx_const = PythonConstant(
        name=f"{node.outputs[1].export_name}_{op_label}_idx_full",
        data=idx_data,
    )
    idx_full_ref = op_helper.get_or_add_tensor_variable_in_nnef(idx_const)

    # `init_idx`: zeros (any int constant works; the first iteration
    # always overwrites it).
    init_idx_const = PythonConstant(
        name=f"{node.outputs[1].export_name}_{op_label}_init_idx",
        data=torch.zeros(
            [s if i != axis else 1 for i, s in enumerate(input_node.shape)],
            dtype=torch.int64,
        ),
    )
    init_idx_ref = op_helper.get_or_add_tensor_variable_in_nnef(init_idx_const)

    # 2nd scan: running indices into `node.outputs[1]`.
    indices_ref = op_helper.get_or_add_tensor_variable_in_nnef(
        node.outputs[1], prevent_variable=True
    )
    cast_and_add_nnef_operation(
        name_to_tensor=op_helper.name_to_tensor,
        graph=op_helper.g,
        type=f"tract_{op_label}_indices",
        name=f"{node.outputs[1].export_name}_{op_label}_indices",
        inputs=(x, idx_full_ref, init_val, init_idx_ref),
        outputs=(indices_ref,),
        attribs={"axis": axis},
    )
    return [op_label, "tract_core"]


@OP_REGISTRY.register()
def cummax(node, op_helper, inference_target, **kwargs):
    """Map PyTorch: `aten::cummax(self, dim) -> (values, indices)`."""
    return _emit_cum_minmax(node, op_helper, inference_target, "cummax")


@OP_REGISTRY.register()
def cummin(node, op_helper, inference_target, **kwargs):
    """Map PyTorch: `aten::cummin(self, dim) -> (values, indices)`."""
    return _emit_cum_minmax(node, op_helper, inference_target, "cummin")


@OP_REGISTRY.register()
def logcumsumexp(node, op_helper, inference_target, **kwargs):
    """Map PyTorch: `aten::logcumsumexp(self, dim)`.

    Numerically-stable scan with two state vars `(running_max,
    running_sum_shifted)`. Init: `finfo.min` and `0` so the first
    step naturally produces `out[0] = input[0]`.
    """
    if not isinstance(inference_target, TractNNEF):
        raise T2NErrorNotImplemented(
            "logcumsumexp need `TractNNEF` inference target"
        )
    input_node, dim_node = node.inputs[:2]
    axis = pick_axis(input_node, dim_node.data)
    output_dtype = node.outputs[0].dtype
    x, scan_dtype, final_cast = _cumulative_scan_input(
        node, op_helper, input_node
    )
    input_dtype = scan_dtype or input_node.dtype or torch.float32
    finfo = torch.finfo(input_dtype)
    base = node.outputs[0].export_name

    first = op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "slice",
        inputs=x,
        attrs={
            "axes": [axis],
            "begin": [0],
            "end": [1],
            "stride": [1],
        },
        output_tensor_name_suffix="_lcsex_first",
        pass_quantization_params=True,
    )
    if scan_dtype is not None:
        first.dtype = x.dtype
    first.shape = _first_slice_shape(x, axis)
    init_sum = _scan_zeros_like(node, op_helper, first, "_lcsex_init_sum")
    neg_inf_const = PythonConstant(
        name=f"{base}_lcsex_neg_inf",
        data=torch.tensor(float(finfo.min), dtype=input_dtype),
    )
    neg_inf_ref = op_helper.get_or_add_tensor_variable_in_nnef(neg_inf_const)
    init_max = op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "add",
        inputs=[init_sum, neg_inf_ref],
        output_tensor_name_suffix="_lcsex_init_max",
        pass_quantization_params=True,
        maybe_cast_align_tract=scan_dtype is None,
    )
    if scan_dtype is not None:
        init_max.dtype = x.dtype
    init_max.shape = tuple(first.shape)
    acc = op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "tract_logcumsumexp",
        inputs=[x, init_max, init_sum],
        attrs={"axis": axis},
        output_tensor_name_suffix="_lcsex_acc" if final_cast else "",
    )
    if scan_dtype is not None:
        acc.dtype = x.dtype
    if final_cast:
        op_helper.add_single_output_op_from_nnef_tensors(
            node,
            "tract_core_cast",
            inputs=acc,
            attrs={"to": TORCH_DTYPE_TO_TRACT_STR[output_dtype]},
            maybe_cast_align_tract=False,
        )
    return ["logcumsumexp", "tract_core"]
