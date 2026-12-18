"""Capture native quantization using integer payloads and explicit qparams.

Private operators have native-kernel references and ordinary Tensor fake
implementations. Their IR adapter restores quantized ATen operations;
no private operator or surrogate floating weight reaches NNEF lowering.
"""

import copy
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.op.namespaces import (
    QUANTIZED_STARTID,
    T2N_EXPORT_FX_PREFIX,
    T2N_EXPORT_STARTID,
)
from torch_to_nnef.torch_graph.ir_data import TensorVariable
from torch_to_nnef.torch_graph.ir_op import TorchOp


def _capture_op(name):
    if hasattr(torch.library, "custom_op"):
        return torch.library.custom_op(
            T2N_EXPORT_STARTID + name, mutates_args=()
        )
    # Legacy JIT-only installs may import this module during doctest collection.
    return lambda fn: fn


def _fake_for(op):
    return op.register_fake if hasattr(op, "register_fake") else lambda fn: fn


def _qtensor(codes, scale, zero):
    return torch._make_per_tensor_quantized_tensor(codes, scale, zero)


def _weight(codes, scales, zeros, axis):
    if axis < 0:
        return _qtensor(codes, float(scales[0]), int(zeros[0]))
    return torch._make_per_channel_quantized_tensor(codes, scales, zeros, axis)


@_capture_op("native_quantize")
def native_quantize(x: torch.Tensor, scale: float, zero: int) -> torch.Tensor:
    return torch.quantize_per_tensor(x, scale, zero, torch.quint8).int_repr()


@_fake_for(native_quantize)
def _quantize_fake(x, scale, zero):
    return torch.empty_like(x, dtype=torch.uint8)


@_capture_op("native_dequantize")
def native_dequantize(x: torch.Tensor, scale: float, zero: int) -> torch.Tensor:
    return _qtensor(x, scale, zero).dequantize()


@_fake_for(native_dequantize)
def _dequantize_fake(x, scale, zero):
    return torch.empty_like(x, dtype=torch.float32)


@_capture_op("native_linear")
def native_linear(
    x: torch.Tensor,
    codes: torch.Tensor,
    bias: Optional[torch.Tensor],
    scales: torch.Tensor,
    zeros: torch.Tensor,
    axis: int,
    input_scale: float,
    input_zero: int,
    scale: float,
    zero: int,
    relu: bool,
) -> torch.Tensor:
    packed = torch.ops.quantized.linear_prepack(
        _weight(codes, scales, zeros, axis), bias
    )
    op = torch.ops.quantized.linear_relu if relu else torch.ops.quantized.linear
    return op(
        _qtensor(x, input_scale, input_zero), packed, scale, zero
    ).int_repr()


@_fake_for(native_linear)
def _linear_fake(
    x,
    codes,
    bias,
    scales,
    zeros,
    axis,
    input_scale,
    input_zero,
    scale,
    zero,
    relu,
):
    out = F.linear(x.to(torch.float32), codes.to(torch.float32), bias)
    return torch.empty_like(out, dtype=torch.uint8)


@_capture_op("native_conv")
def native_conv(
    x: torch.Tensor,
    codes: torch.Tensor,
    bias: Optional[torch.Tensor],
    scales: torch.Tensor,
    zeros: torch.Tensor,
    axis: int,
    input_scale: float,
    input_zero: int,
    scale: float,
    zero: int,
    stride: List[int],
    padding: List[int],
    dilation: List[int],
    groups: int,
    relu: bool,
) -> torch.Tensor:
    rank = len(stride)
    weight = _weight(codes, scales, zeros, axis)
    prepack = getattr(torch.ops.quantized, f"conv{rank}d_prepack")
    packed = prepack(weight, bias, stride, padding, dilation, groups)
    op = getattr(
        torch.ops.quantized, f"conv{rank}d" + ("_relu" if relu else "")
    )
    return op(
        _qtensor(x, input_scale, input_zero), packed, scale, zero
    ).int_repr()


@_fake_for(native_conv)
def _conv_fake(
    x,
    codes,
    bias,
    scales,
    zeros,
    axis,
    input_scale,
    input_zero,
    scale,
    zero,
    stride,
    padding,
    dilation,
    groups,
    relu,
):
    op = getattr(F, f"conv{len(stride)}d")
    out = op(
        x.to(torch.float32),
        codes.to(torch.float32),
        bias,
        stride,
        padding,
        dilation,
        groups,
    )
    return torch.empty_like(out, dtype=torch.uint8)


@_capture_op("native_binary")
def native_binary(
    x: torch.Tensor,
    y: torch.Tensor,
    xs: float,
    xz: int,
    ys: float,
    yz: int,
    scale: float,
    zero: int,
    kind: str,
) -> torch.Tensor:
    return getattr(torch.ops.quantized, kind)(
        _qtensor(x, xs, xz), _qtensor(y, ys, yz), scale, zero
    ).int_repr()


@_fake_for(native_binary)
def _binary_fake(x, y, xs, xz, ys, yz, scale, zero, kind):
    return x.new_empty(torch.broadcast_shapes(x.shape, y.shape))


@_capture_op("native_relu")
def native_relu(x: torch.Tensor, scale: float, zero: int) -> torch.Tensor:
    return torch.relu(_qtensor(x, scale, zero)).int_repr()


@_fake_for(native_relu)
def _relu_fake(x, scale, zero):
    return torch.empty_like(x)


# Operations that only move codes keep the quantization parameters, so they
# run directly on the integer storage. The shared lowering then sees the same
# quantized layout operations as with the JIT frontend.
_LAYOUT_FUNCS = {
    torch.flatten,
    torch.Tensor.flatten,
    torch.reshape,
    torch.Tensor.reshape,
    torch.Tensor.view,
    torch.permute,
    torch.Tensor.permute,
    torch.transpose,
    torch.Tensor.transpose,
    torch.squeeze,
    torch.Tensor.squeeze,
    torch.unsqueeze,
    torch.Tensor.unsqueeze,
    torch.Tensor.contiguous,
    torch.Tensor.__getitem__,
}
_MAX_POOLS = {
    F.max_pool1d: 1,
    F.max_pool2d: 2,
    F.max_pool3d: 3,
    torch.max_pool1d: 1,
    torch.max_pool2d: 2,
    torch.max_pool3d: 3,
}
_MAX_POOL_ARGS = (
    "kernel_size",
    "stride",
    "padding",
    "dilation",
    "ceil_mode",
    "return_indices",
)


@_capture_op("native_max_pool")
def native_max_pool(
    x: torch.Tensor,
    scale: float,
    zero: int,
    kernel_size: List[int],
    stride: List[int],
    padding: List[int],
    dilation: List[int],
    ceil_mode: bool,
) -> torch.Tensor:
    op = getattr(F, f"max_pool{len(kernel_size)}d")
    return op(
        _qtensor(x, scale, zero),
        kernel_size,
        stride,
        padding,
        dilation,
        ceil_mode,
    ).int_repr()


@_fake_for(native_max_pool)
def _max_pool_fake(
    x, scale, zero, kernel_size, stride, padding, dilation, ceil_mode
):
    op = getattr(F, f"max_pool{len(kernel_size)}d")
    out = op(
        x.to(torch.float32), kernel_size, stride, padding, dilation, ceil_mode
    )
    return torch.empty_like(out, dtype=torch.uint8)


def _max_pool(x, rank, args, kwargs):
    params = dict(zip(_MAX_POOL_ARGS, args, strict=False))
    params.update(kwargs)
    if params.get("return_indices"):
        raise T2NErrorNotImplemented(
            "native quantized max pooling with indices capture"
        )

    def _expand(value):
        if isinstance(value, int):
            return [value] * rank
        return [int(v) for v in value]

    kernel = _expand(params["kernel_size"])
    stride = params.get("stride")
    codes = native_max_pool(
        x.codes,
        x.scale,
        x.zero,
        kernel,
        _expand(stride) if stride not in (None, []) else kernel,
        _expand(params.get("padding", 0)),
        _expand(params.get("dilation", 1)),
        bool(params.get("ceil_mode", False)),
    )
    return QuantizedValue(codes, x.scale, x.zero)


class QuantizedValue(torch.Tensor):
    """Traceable integer storage with the logical native quantized metadata.

    Unsupported operations fail here instead of interpreting integer codes as
    unquantized tensors. The carrier only exists inside the capture view.
    """

    @staticmethod
    def __new__(cls, codes, scale, zero):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            codes.shape,
            dtype=torch.uint8,
            device=codes.device,
            strides=codes.stride(),
            storage_offset=codes.storage_offset(),
            requires_grad=False,
        )

    def __init__(self, codes, scale, zero):
        self.codes, self.scale, self.zero = codes, scale, zero

    def __tensor_flatten__(self):
        return ["codes"], (self.scale, self.zero)

    @staticmethod
    def __tensor_unflatten__(tensors, metadata, outer_size, outer_stride):
        return QuantizedValue(tensors["codes"], *metadata)

    @property
    def dtype(self):
        return torch.quint8

    @property
    def is_quantized(self):
        return True

    @property
    def shape(self):
        return self.codes.shape

    @property
    def ndim(self):
        return self.codes.ndim

    @property
    def device(self):
        return self.codes.device

    def size(self, dim=None):
        return self.codes.size() if dim is None else self.codes.size(dim)

    def dim(self):
        return self.codes.dim()

    def q_scale(self):
        return self.scale

    def q_zero_point(self):
        return self.zero

    def qscheme(self):
        return torch.per_tensor_affine

    def dequantize(self):
        return native_dequantize(self.codes, self.scale, self.zero)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (torch.dequantize, torch.ops.aten.dequantize.self):
            return args[0].dequantize()
        if func in (torch.relu, F.relu, torch.Tensor.relu):
            if kwargs.get("inplace", args[1] if len(args) > 1 else False):
                raise T2NErrorNotImplemented(
                    "native quantized inplace relu capture"
                )
            x = args[0]
            return cls(native_relu(x.codes, x.scale, x.zero), x.scale, x.zero)
        if args and isinstance(args[0], QuantizedValue):
            x, rest = args[0], args[1:]
            if func in _LAYOUT_FUNCS:
                return cls(func(x.codes, *rest, **kwargs), x.scale, x.zero)
            if func in _MAX_POOLS:
                return _max_pool(x, _MAX_POOLS[func], rest, kwargs)
        raise T2NErrorNotImplemented(
            f"native quantized capture operation {func}"
        )

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        raise T2NErrorNotImplemented(
            f"native quantized capture dispatch {func}"
        )


class Quantize(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        if module.dtype != torch.quint8:
            raise T2NErrorNotImplemented(
                f"native quantized activation dtype {module.dtype}"
            )
        self.scale, self.zero = float(module.scale), int(module.zero_point)

    def forward(self, x):
        return QuantizedValue(
            native_quantize(x, self.scale, self.zero), self.scale, self.zero
        )


class DeQuantize(torch.nn.Module):
    def forward(self, x):
        return x.dequantize()


class QuantizedLayer(torch.nn.Module):
    def __init__(self, module, kind):
        super().__init__()
        self.kind = kind
        self.scale, self.zero = float(module.scale), int(module.zero_point)
        weight, bias = module.weight(), module.bias()
        if weight.dtype != torch.qint8:
            raise T2NErrorNotImplemented(
                f"native quantized weight dtype {weight.dtype}"
            )
        self.register_buffer("codes", weight.int_repr())
        self.register_buffer("bias", bias)
        if weight.qscheme() == torch.per_tensor_affine:
            self.axis = -1
            scales, zeros = (
                torch.tensor([weight.q_scale()], dtype=torch.float64),
                torch.tensor([weight.q_zero_point()]),
            )
        elif weight.qscheme() == torch.per_channel_affine:
            self.axis = weight.q_per_channel_axis()
            scales, zeros = (
                weight.q_per_channel_scales(),
                weight.q_per_channel_zero_points(),
            )
        else:
            raise T2NErrorNotImplemented(
                f"native quantized weight scheme {weight.qscheme()}"
            )
        self.register_buffer("scales", scales)
        self.register_buffer("zeros", zeros)
        if kind.startswith("conv"):
            if module.padding_mode != "zeros":
                raise T2NErrorNotImplemented(
                    "native quantized capture requires zero padding mode"
                )
            # The native kernel consumes packed attributes, not mutable public
            # attributes which a caller may have changed without repacking.
            rank = weight.ndim - 2
            packed = module._packed_params
            self.stride = list(packed.stride()[-rank:])
            self.padding = list(packed.padding()[-rank:])
            self.dilation = list(packed.dilation()[-rank:])
            self.groups = packed.groups()

    def forward(self, x):
        args = (
            x.codes,
            self.codes,
            self.bias,
            self.scales,
            self.zeros,
            self.axis,
            x.scale,
            x.zero,
            self.scale,
            self.zero,
        )
        relu = self.kind.endswith("_relu")
        if self.kind.startswith("linear"):
            out = native_linear(*args, relu)
        else:
            out = native_conv(
                *args,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
                relu,
            )
        return QuantizedValue(out, self.scale, self.zero)


class QuantizedFunctional(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        observer = module.activation_post_process
        observer_type = type(observer)
        if (
            observer_type is not torch.nn.Identity
            or observer._forward_hooks
            or observer._forward_pre_hooks
        ):
            raise T2NErrorNotImplemented(
                "native QFunctional capture requires an identity observer"
            )
        self.scale, self.zero = float(module.scale), int(module.zero_point)

    def _binary(self, x, y, kind):
        out = native_binary(
            x.codes,
            y.codes,
            x.scale,
            x.zero,
            y.scale,
            y.zero,
            self.scale,
            self.zero,
            kind,
        )
        return QuantizedValue(out, self.scale, self.zero)

    def add(self, x, y):
        return self._binary(x, y, "add")

    def mul(self, x, y):
        return self._binary(x, y, "mul")

    def add_relu(self, x, y):
        return self._binary(x, y, "add_relu")

    def __getattr__(self, name):
        if name in ("add_scalar", "mul_scalar", "cat", "matmul"):
            raise T2NErrorNotImplemented(
                f"native QFunctional.{name} capture: export this model with "
                "the JIT frontend"
            )
        return super().__getattr__(name)


def capture_view(model):
    """Copy module structure, replacing only exact native module classes.

    Parameters in ordinary modules stay shared and untouched. Packed native
    weights become integer buffers in the private view, never floating weights.
    """
    nnq, nniq = torch.nn.quantized, torch.nn.intrinsic.quantized
    layers = {
        nnq.Linear: "linear",
        nniq.LinearReLU: "linear_relu",
        nnq.Conv1d: "conv1d",
        nnq.Conv2d: "conv2d",
        nnq.Conv3d: "conv3d",
        nniq.ConvReLU1d: "conv1d_relu",
        nniq.ConvReLU2d: "conv2d_relu",
        nniq.ConvReLU3d: "conv3d_relu",
    }
    memo = {}

    def visit(module):
        if id(module) in memo:
            return memo[id(module)]
        cls = type(module)
        if cls in layers or cls in (
            nnq.Quantize,
            nnq.DeQuantize,
            nnq.QFunctional,
        ):
            if module._forward_hooks or module._forward_pre_hooks:
                raise T2NErrorNotImplemented(
                    "native quantized capture with module hooks"
                )
            if cls in layers:
                result = QuantizedLayer(module, layers[cls])
            elif cls is nnq.Quantize:
                result = Quantize(module)
            elif cls is nnq.DeQuantize:
                result = DeQuantize()
            else:
                result = QuantizedFunctional(module)
            result.train(module.training)
        else:
            children = {
                name: visit(child) if child is not None else None
                for name, child in module._modules.items()
            }
            result = module
            if any(
                children[name] is not child
                for name, child in module._modules.items()
            ):
                result = copy.copy(module)
                result._modules = children
        memo[id(module)] = result
        return result

    return visit(model)


class PackedParams:
    """Structural packed-parameter interface consumed by shared emitters."""

    def __init__(
        self, weight, bias, stride=(), padding=(), dilation=(), groups=1
    ):
        self._weight, self._bias = weight, bias
        self._stride, self._padding, self._dilation = stride, padding, dilation
        self._groups = groups

    def unpack(self):
        return self._weight, self._bias

    def weight(self):
        return self._weight

    def bias(self):
        return self._bias

    def stride(self):
        return self._stride

    def padding(self):
        return self._padding

    def dilation(self):
        return self._dilation

    def groups(self):
        return self._groups


def normalize_call(builder, node):
    """Restore native semantics at the FX/IR boundary."""
    name = (
        str(node.target)
        .removeprefix(T2N_EXPORT_FX_PREFIX)
        .removesuffix(".default")
    )
    if name not in {
        "native_quantize",
        "native_dequantize",
        "native_linear",
        "native_conv",
        "native_binary",
        "native_relu",
        "native_max_pool",
    }:
        return False
    args = node.args
    resolve = builder.resolve
    constant = builder.constant
    if name == "native_quantize":
        kind = "aten::quantize_per_tensor"
        x, scale, zero = args
        inputs = [resolve(x), constant(scale), constant(zero), constant(13)]
    elif name == "native_dequantize":
        kind = "aten::dequantize"
        inputs = [resolve(args[0])]
        scale, zero = None, None
    elif name in ("native_linear", "native_conv"):
        x, codes, bias, scales, zeros, axis, _, _, scale, zero, *extra = args
        weight = _weight(
            resolve(codes).data, resolve(scales).data, resolve(zeros).data, axis
        )
        bias = resolve(bias).data
        if name == "native_linear":
            kind = "quantized::linear" + ("_relu" if extra[0] else "")
            packed = PackedParams(weight, bias)
        else:
            stride, padding, dilation, groups, relu = extra
            rank = len(stride)
            kind = f"quantized::conv{rank}d" + ("_relu" if relu else "")
            # Native Conv1d uses the Conv2d packed layout in shared lowering.
            if rank == 1:
                weight = weight.unsqueeze(2)
            packed = PackedParams(
                weight, bias, stride, padding, dilation, groups
            )
        inputs = [resolve(x), constant(packed), constant(scale), constant(zero)]
    elif name == "native_binary":
        x, y, _, _, _, _, scale, zero, op = args
        kind = QUANTIZED_STARTID + op
        inputs = [resolve(x), resolve(y), constant(scale), constant(zero)]
    elif name == "native_max_pool":
        x, scale, zero, kernel, stride, padding, dilation, ceil_mode = args
        kind = f"aten::max_pool{len(kernel)}d"
        inputs = [
            resolve(x),
            *(constant(v) for v in (kernel, stride, padding, dilation)),
            constant(ceil_mode),
        ]
    else:
        x, scale, zero = args
        kind = "aten::relu"
        inputs = [resolve(x)]
    quant = None if scale is None else {"scale": scale, "zero_point": zero}
    out = builder.add(
        TensorVariable(
            node.name,
            None,
            builder.shape(node.meta["val"]),
            torch.float32 if quant is None else torch.quint8,
            quant=quant,
        )
    )
    builder.values[node] = out
    builder.graph.op_nodes.append(
        TorchOp(kind, "", inputs, [out], "", node.target, None)
    )
    return True


class PreserveNativeQuantization(TorchFunctionMode):
    """Adapt explicit quantization calls using the same integer carrier."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (
            torch.quantize_per_tensor,
            torch.ops.aten.quantize_per_tensor.default,
        ):
            names = ("input", "scale", "zero_point", "dtype")
            values = dict(zip(names, args, strict=False))
            values.update(kwargs)
            if "self" in values:
                values["input"] = values.pop("self")
            if values["dtype"] != torch.quint8:
                raise T2NErrorNotImplemented(
                    "native quantized activation dtype"
                )
            scale, zero = values["scale"], values["zero_point"]
            if not isinstance(scale, (int, float)) or not isinstance(zero, int):
                raise T2NErrorNotImplemented(
                    "native quantization requires constant qparams"
                )
            return QuantizedValue(
                native_quantize(values["input"], float(scale), zero),
                float(scale),
                zero,
            )
        return func(*args, **kwargs)
