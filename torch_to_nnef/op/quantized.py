"""PyTorch quantized::* operators translation.

Quantized layers and primitives

Maybe usefull when looking at X:
    packed_params._method_names()
"""

import string
import typing as T

import numpy as np
import torch
from nnef_tools.model import Operation as NOperation
from nnef_tools.model import Tensor as NTensor

from torch_to_nnef.dtypes import TORCH_TO_NUMPY_DTYPE
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import InferenceTarget, TractNNEF
from torch_to_nnef.op.helper import (
    OpHelper,
    QuantizedOpRegistry,
    add_nnef_operation,
    add_single_output_op,
)
from torch_to_nnef.op.namespaces import split_op_kind
from torch_to_nnef.utils import torch_version

OP_REGISTRY = QuantizedOpRegistry()


def torch_qtensor_to_ntensor(g, tensor, name):
    np_int_tensor = tensor.int_repr().numpy()
    np_dtype = np_int_tensor.dtype.type
    qscheme = tensor.qscheme()
    if qscheme == torch.per_channel_affine:
        qscale = tensor.q_per_channel_scales().numpy()
        qzerop = tensor.q_per_channel_zero_points().numpy()
    elif qscheme == torch.per_tensor_affine:
        qscale = tensor.q_scale()
        qzerop = tensor.q_zero_point()
    else:
        raise T2NErrorNotImplemented(
            f"not suported quantization scheme {qscheme}"
        )
    n_bits = np_dtype().nbytes * 8
    if torch_version() >= "1.11.0":
        if tensor.dtype == torch.quint2x4:
            n_bits = 2
        elif tensor.dtype == torch.quint4x2:
            n_bits = 4

    return NTensor(
        g,
        name=name,
        shape=tuple(tensor.shape),
        dtype=np_dtype,
        data=np_int_tensor,
        quant={
            "scale": qscale,
            "zero_point": qzerop,
            "bits": n_bits,
            "signed": np.issubdtype(np_dtype, np.signedinteger),
            "symmetric": False,
            "op-name": "zero_point_linear_quantize",
        },
    )


def add_quantized_tensor_to_ngraph(
    g,
    node,
    qtensor: torch.Tensor,
    name_to_tensor: T.Dict[str, NTensor],
    tensor_name: T.Optional[str] = None,
):
    name = (
        f"{node.export_name}_{tensor_name}" if tensor_name else node.export_name
    )
    ntensor = torch_qtensor_to_ntensor(g, qtensor, name)
    name_to_tensor[name] = ntensor
    return ntensor


def register_state_node_as_variable(
    torch_tensor: torch.Tensor,
    slug_name: str,
    node,
    g,
    name_to_tensor,
    inference_target,
):
    # peculiarity of tract implementation
    if (
        len(torch_tensor.shape) == 1
        and isinstance(inference_target, TractNNEF)
        and inference_target.version < "0.18.1"
    ):
        torch_tensor = torch_tensor.unsqueeze(0)
    nnef_tensor_ref = add_quantized_tensor_to_ngraph(
        g, node, torch_tensor, name_to_tensor, slug_name
    )
    var = NOperation(
        graph=g,
        type="variable",
        name=f"{node.export_name}_{slug_name}_var",
        inputs=None,
        outputs=nnef_tensor_ref,
        attribs={
            "label": nnef_tensor_ref.name,
            "shape": list(torch_tensor.shape),
            "dtype": np.float32,  # since need to be marked as <scalar>
            # in graph.nnef
        },
    )

    return var.output


def _weight_bias(g, node, weight, bias, name_to_tensor, inference_target):
    onode = node.outputs[0]
    weight_ref = register_state_node_as_variable(
        weight,
        slug_name="weight",
        node=onode,
        g=g,
        name_to_tensor=name_to_tensor,
        inference_target=inference_target,
    )
    if weight.qscheme() == torch.per_channel_affine:
        if weight.q_per_channel_axis() != 0:
            raise T2NErrorNotImplemented(
                "native quantized weights require output-channel quantization"
            )
        if (
            not isinstance(inference_target, TractNNEF)
            or inference_target.version < "0.22.1"
        ):
            raise T2NErrorNotImplemented(
                "per-channel native weights require Tract >= 0.22.1"
            )
        # graph.quant accepts scalar quantization only. Keep the integer codes
        # with identity quantization; the operator receives the real qparams.
        weight_ref.quant.update(scale=1.0, zero_point=0)
    per_channel = weight.qscheme() == torch.per_channel_affine
    if per_channel and bias is None:
        bias = torch.zeros(weight.shape[0])
    bias_ref = None
    if bias is not None and (per_channel or not (bias == 0).all()):
        # we assume whatever qsheme is bias will always be float
        name = onode.export_name + "_bias"
        input_quant_infos = node.inputs[0].quant
        qscheme = weight.qscheme()
        if qscheme == torch.per_channel_affine:
            qscale = weight.q_per_channel_scales()
        elif qscheme == torch.per_tensor_affine:
            qscale = weight.q_scale()
        else:
            raise T2NErrorNotImplemented(
                f"not suported quantization scheme {qscheme}"
            )

        # Bias is added to the centered int32 accumulator: its zero point
        # is zero, independently of the weight zero point.
        bias_ref = NTensor(
            g,
            name,
            data=(bias.data / (qscale * input_quant_infos["scale"]))
            .round()
            .numpy()
            .astype(np.int32),
            dtype=np.int32,
            shape=tuple(bias.shape),
        )
        add_nnef_operation(
            graph=g,
            type="variable",
            inputs=None,
            outputs=bias_ref,
            attribs={
                "label": bias_ref.name,
                "shape": list(bias_ref.shape),
                "dtype": bias_ref.dtype,
            },
        )

    return weight_ref, bias_ref


def _output_tensor_from_s_and_zp(
    g,
    name_to_tensor,
    onode,
    scale_node,
    zero_point_node,
    suffix_output_tensor: str = "",
    dtype=np.uint8,
):
    out_tensor_name = f"{onode.export_name}{suffix_output_tensor}"
    output_tensor = NTensor(
        graph=g,
        name=out_tensor_name,
        dtype=dtype,
        shape=onode.shape,
        quant={
            "scale": scale_node.data,
            "zero_point": zero_point_node.data,
            "bits": np.dtype(dtype).itemsize * 8,
            "signed": np.issubdtype(dtype, np.signedinteger),
            "symmetric": False,
            "op-name": "zero_point_linear_quantize",
        },
    )
    name_to_tensor[out_tensor_name] = output_tensor
    return output_tensor


def _conv(
    node,
    g,
    name_to_tensor,
    null_ref,
    inference_target,
    suffix_output_tensor="",
    conv_rank: int = 1,
):
    (input_node, packed_params_node, scale_node, zero_point_node) = node.inputs

    packed_params = packed_params_node.data
    conv_weight = packed_params.weight().data
    conv_bias = packed_params.bias()

    # 2nd axis is to remove in conv1d packed_params
    if conv_rank == 1:
        conv_weight = conv_weight.squeeze(2)
    # apply expansion to align inputs with weight {
    for _ in range(input_node.rank - len(conv_weight.shape)):
        conv_weight = conv_weight.unsqueeze(0)

    if (
        conv_bias is not None
        and isinstance(inference_target, TractNNEF)
        and inference_target.version < "0.18.1"
    ):
        for _ in range(input_node.rank - len(conv_bias.shape)):
            conv_bias = conv_bias.unsqueeze(0)

    # }

    stride = packed_params.stride()[-conv_rank:]
    dilation = packed_params.dilation()[-conv_rank:]
    padding = packed_params.padding()[-conv_rank:]
    groups = packed_params.groups()

    weight_ref, bias_ref = _weight_bias(
        g, node, conv_weight, conv_bias, name_to_tensor, inference_target
    )
    output_tensor = _output_tensor_from_s_and_zp(
        g,
        name_to_tensor,
        node.outputs[0],
        scale_node,
        zero_point_node,
        suffix_output_tensor=suffix_output_tensor,
    )
    inputs = [
        name_to_tensor[input_node.export_name],
        weight_ref,
    ]
    if bias_ref is not None:
        inputs.append(bias_ref)

    attribs = {
        "dilation": list(dilation),
        "padding": [
            (pad, pad) if isinstance(pad, int) else pad for pad in padding
        ],
        "stride": list(stride),
        "groups": groups,
        "border": "constant",
    }
    per_channel = conv_weight.qscheme() == torch.per_channel_affine
    if per_channel:
        if inference_target.version < "0.23.11":
            raise T2NErrorNotImplemented(
                "per-channel native convolution requires Tract >= 0.23.11"
            )
        # qconv uses A for the kernel, B for activations.
        attribs.update(
            _per_channel_qparams(
                input_node, conv_weight, scale_node, zero_point_node
            )
        )
        for suffix in ("0", "_scale"):
            attribs["a" + suffix], attribs["b" + suffix] = (
                attribs["b" + suffix],
                attribs["a" + suffix],
            )
    NOperation(
        graph=g,
        type="tract_core_qconv" if per_channel else "conv",
        inputs=tuple(inputs),
        outputs=output_tensor,
        attribs=attribs,
    )

    return output_tensor


def _per_channel_qparams(input_node, weight, scale_node, zero_point_node):
    zeros = weight.q_per_channel_zero_points()
    return {
        "a0": input_node.quant["zero_point"],
        "a_scale": input_node.quant["scale"],
        "b0": int(zeros[0]) if (zeros == zeros[0]).all() else zeros.tolist(),
        "b_scale": weight.q_per_channel_scales().tolist(),
        "c0": zero_point_node.data,
        "c_scale": scale_node.data,
    }


def _linear(
    node, g, name_to_tensor, inference_target, suffix_output_tensor: str = ""
):
    (input_node, packed_params_node, scale_node, zero_point_node) = node.inputs

    packed_params = packed_params_node.data
    weight, bias = packed_params.unpack()
    per_channel = weight.qscheme() == torch.per_channel_affine
    if not per_channel:
        for _ in range(input_node.rank - len(weight.shape)):
            weight = weight.unsqueeze(0)
        if bias is not None:
            for _ in range(input_node.rank - len(bias.shape)):
                bias = bias.unsqueeze(0)

    weight_ref, bias_ref = _weight_bias(
        g, node, weight, bias, name_to_tensor, inference_target
    )
    output_tensor = _output_tensor_from_s_and_zp(
        g,
        name_to_tensor,
        node.outputs[0],
        scale_node,
        zero_point_node,
        suffix_output_tensor=suffix_output_tensor,
    )

    inputs = [
        name_to_tensor[input_node.export_name],
        weight_ref,
    ]
    if bias_ref is not None:
        inputs.append(bias_ref)

    attrs = {}
    if per_channel:
        attrs = _per_channel_qparams(
            input_node, weight, scale_node, zero_point_node
        )
        rank = input_node.rank
        batch_axes = string.ascii_letters.replace("k", "").replace("n", "")[
            : rank - 1
        ]
        # A wrapper keeps bias as a positional graph dependency instead of
        # an identifier hidden in attributes.
        if not isinstance(attrs["b0"], list):
            attrs["b0"] = [attrs["b0"]] * weight.shape[0]
        attrs["expr"] = f"{batch_axes}k,nk,n,,,n,n,,->{batch_axes}n"
    NOperation(
        graph=g,
        type="native_per_channel_linear" if per_channel else "linear",
        inputs=tuple(inputs),
        outputs=output_tensor,
        attribs=attrs,
    )
    return output_tensor


@OP_REGISTRY.register()
def conv1d_relu(g, node, name_to_tensor, inference_target, null_ref, **kwargs):
    """Map PyTorch: 'quantized:conv1d_relu' to NNEF."""
    conv_output_tensor = _conv(
        node,
        g,
        name_to_tensor,
        null_ref,
        inference_target=inference_target,
        suffix_output_tensor="_conv",
    )

    out = add_single_output_op(
        g, node, name_to_tensor, nnef_op_type="relu", inputs=conv_output_tensor
    )
    out.quant = conv_output_tensor.quant


@OP_REGISTRY.register()
def conv1d(g, node, name_to_tensor, null_ref, inference_target, **kwargs):
    """Map PyTorch: 'quantized:conv1d' to NNEF."""
    _conv(
        node,
        g,
        name_to_tensor,
        null_ref,
        inference_target=inference_target,
    )


@OP_REGISTRY.register()
def linear(g, node, name_to_tensor, inference_target, **kwargs):
    """Map PyTorch: 'quantized:linear' to NNEF."""
    output = _linear(node, g, name_to_tensor, inference_target)
    return (
        [output.producer.type]
        if output.producer.type == "native_per_channel_linear"
        else []
    )


@OP_REGISTRY.register()
def linear_relu(g, node, name_to_tensor, inference_target, **kwargs):
    """Map PyTorch: 'quantized:linear_relu' to NNEF."""
    linear_output_tensor = _linear(
        node,
        g,
        name_to_tensor,
        inference_target,
        suffix_output_tensor="_linear",
    )
    out = add_single_output_op(
        g,
        node,
        name_to_tensor,
        nnef_op_type="relu",
        inputs=linear_output_tensor,
    )
    out.quant = linear_output_tensor.quant
    return (
        [linear_output_tensor.producer.type]
        if linear_output_tensor.producer.type == "native_per_channel_linear"
        else []
    )


@OP_REGISTRY.register()
def conv2d(g, node, name_to_tensor, null_ref, inference_target, **kwargs):
    """Map PyTorch: 'quantized:conv2d' to NNEF."""
    _conv(node, g, name_to_tensor, null_ref, inference_target, conv_rank=2)


@OP_REGISTRY.register()
def conv2d_relu(g, node, name_to_tensor, null_ref, inference_target, **kwargs):
    """Map PyTorch: 'quantized:conv2d_relu' to NNEF."""
    conv_output_tensor = _conv(
        node,
        g,
        name_to_tensor,
        null_ref,
        inference_target,
        suffix_output_tensor="_conv",
        conv_rank=2,
    )

    out = add_single_output_op(
        g, node, name_to_tensor, nnef_op_type="relu", inputs=conv_output_tensor
    )
    out.quant = conv_output_tensor.quant


@OP_REGISTRY.register()
def add_relu(inference_target, **kwargs):
    """Map PyTorch: 'quantized:add_relu' to NNEF."""
    if not isinstance(inference_target, TractNNEF):
        raise T2NErrorNotImplemented(
            "quantized::add_relu is only supported for TractNNEF"
        )
    math_op_binary(
        op_type="add",
        post_op="relu",
        inference_target=inference_target,
        **kwargs,
    )
    return []


def _emit_float_op(g, name, op_type, inputs, shape, factor=None):
    """Emit one f32 op, with an optional scalar constant operand."""
    value = NTensor(g, name=name, shape=shape, dtype=np.float32)
    if factor is not None:
        inputs = (
            *inputs,
            NTensor(g, data=np.asarray(np.float32(factor)), dtype=np.float32),
        )
    NOperation(graph=g, type=op_type, inputs=tuple(inputs), outputs=value)
    return value


def _integer_product_requantized(
    g, out_name, float_inputs, sources, shape, out_scale
):
    """PyTorch's unequal-qparams `quantized::mul` recipe, in f32.

    PyTorch multiplies the zero-point-centred integer codes, scales the
    product by `s1 * s2 / s_out` and rounds. Recover each centred code from
    its dequantized value (exact: codes are small integers), multiply them
    exactly in f32, then round and put the result back on the output grid
    so the final quantizing cast only encodes it.
    """
    codes = []
    for index, (value, source) in enumerate(
        zip(float_inputs, sources, strict=True)
    ):
        scaled = _emit_float_op(
            g,
            f"{out_name}_operand_{index}_scaled",
            "mul",
            (value,),
            value.shape,
            factor=np.float32(1.0) / np.float32(source.quant["scale"]),
        )
        codes.append(
            _emit_float_op(
                g,
                f"{out_name}_operand_{index}_code",
                "tract_core_round_even",
                (scaled,),
                value.shape,
            )
        )
    product = _emit_float_op(
        g, f"{out_name}_code_product", "mul", tuple(codes), shape
    )
    multiplier = (
        float(sources[0].quant["scale"])
        * float(sources[1].quant["scale"])
        / float(out_scale)
    )
    rescaled = _emit_float_op(
        g, f"{out_name}_code_rescaled", "mul", (product,), shape, multiplier
    )
    rounded = _emit_float_op(
        g,
        f"{out_name}_code_rounded",
        "tract_core_round_even",
        (rescaled,),
        shape,
    )
    return _emit_float_op(
        g, f"{out_name}_float", "mul", (rounded,), shape, out_scale
    )


def math_op_binary(
    op_type: str,
    g,
    node,
    name_to_tensor,
    inference_target,
    post_op: T.Optional[str] = None,
    **kwargs,
):
    (
        x1_node,
        x2_node,
        _,
        _,
    ) = node.inputs  # _, _ are c_scale_node, c_offset_node
    out_node = node.outputs[0]
    # Output qparams are explicit IR inputs, not eager tracing samples.
    out_nnef_tensor_ref = _output_tensor_from_s_and_zp(
        g,
        name_to_tensor,
        out_node,
        node.inputs[2],
        node.inputs[3],
        dtype=TORCH_TO_NUMPY_DTYPE[out_node.dtype],
    )

    x1_tensor = name_to_tensor[x1_node.export_name]
    x2_tensor = name_to_tensor[x2_node.export_name]
    if isinstance(inference_target, TractNNEF) and (
        x1_tensor.quant != x2_tensor.quant or post_op is not None
    ):
        # Tract's NNEF binary loader requires matching input datum types.
        # Requantizing either branch before arithmetic can round or saturate
        # values that would cancel in a residual sum. Dequantize activations,
        # perform arithmetic, then quantize once to the requested output.
        # A fused post-op also runs on real values: a quantized ReLU must
        # clamp at the zero point, not at code 0.
        float_inputs = []
        for index, source in enumerate((x1_tensor, x2_tensor)):
            value = NTensor(
                g,
                name=f"{out_node.export_name}_operand_{index}_float",
                shape=source.shape,
                dtype=np.float32,
            )
            NOperation(
                graph=g,
                type="tract_core_cast",
                inputs=(source,),
                outputs=value,
                attribs={"to": "f32"},
            )
            float_inputs.append(value)
        if op_type == "mul" and post_op is None:
            result = _integer_product_requantized(
                g,
                out_node.export_name,
                float_inputs,
                (x1_tensor, x2_tensor),
                out_nnef_tensor_ref.shape,
                np.float32(node.inputs[2].data),
            )
            NOperation(
                graph=g,
                type="tract_core_cast",
                inputs=(result,),
                outputs=out_nnef_tensor_ref,
            )
            return
        result = NTensor(
            g,
            name=f"{out_node.export_name}_float",
            shape=out_nnef_tensor_ref.shape,
            dtype=np.float32,
        )
        NOperation(
            graph=g,
            type=op_type,
            inputs=tuple(float_inputs),
            outputs=result,
        )
        if post_op is not None:
            activated = NTensor(
                g,
                name=f"{out_node.export_name}_float_{post_op}",
                shape=out_nnef_tensor_ref.shape,
                dtype=np.float32,
            )
            NOperation(
                graph=g, type=post_op, inputs=(result,), outputs=activated
            )
            result = activated
        # Snap onto the output grid first, as for `quantize_per_tensor`: the
        # quantizing cast then only encodes, so exact ties round half to even
        # like PyTorch whatever the output zero point and Tract version.
        out_scale = np.float32(node.inputs[2].data)
        for suffix, op, factor in (
            ("scaled", "mul", np.float32(1.0) / out_scale),
            ("rounded", "tract_core_round_even", None),
            ("snapped", "mul", out_scale),
        ):
            result = _emit_float_op(
                g,
                f"{out_node.export_name}_float_{suffix}",
                op,
                (result,),
                out_nnef_tensor_ref.shape,
                factor,
            )
        NOperation(
            graph=g,
            type="tract_core_cast",
            inputs=(result,),
            outputs=out_nnef_tensor_ref,
        )
        return

    NOperation(
        graph=g,
        type=op_type,
        name=f"{out_node.export_name}_{op_type}",
        inputs=(x1_tensor, x2_tensor),
        outputs=tuple([out_nnef_tensor_ref]),
    )


@OP_REGISTRY.register()
def mul(**kwargs):
    """Map PyTorch: 'quantized:mul' to NNEF."""
    math_op_binary(op_type="mul", **kwargs)
    return []


@OP_REGISTRY.register()
def add(**kwargs):
    """Map PyTorch: 'quantized:add' to NNEF."""
    math_op_binary(op_type="add", **kwargs)
    return []


@OP_REGISTRY.register()
def div(**kwargs):
    """Map PyTorch: 'quantized:div' to NNEF."""
    math_op_binary(op_type="div", **kwargs)
    return []


def quantized_node_to_nnef_tensor_and_ops(
    g,
    node,
    name_to_tensor,
    null_ref,
    torch_graph,
    inference_target: InferenceTarget,
):
    ops_family, op_name = split_op_kind(node.kind)
    assert ops_family == OP_REGISTRY.torch_mod_id
    return OP_REGISTRY.get(op_name)(
        g=g,
        node=node,
        name_to_tensor=name_to_tensor,
        null_ref=null_ref,
        torch_graph=torch_graph,
        inference_target=inference_target,
        op_helper=OpHelper(g, node, name_to_tensor, null_ref, inference_target),
    )
