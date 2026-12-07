"""N-dimensional real FFTs composed from complex one-axis transforms."""

import nnef
import numpy as np
import torch
from nnef_tools.model import Tensor as NTensor

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.torch_graph.ir_data import PythonConstant


class RealFFTBuilder:
    """Emit intermediates with their storage shapes and runtime axis lengths."""

    def __init__(self, node, op_helper):
        self.node = node
        self.helper = op_helper
        self.base = node.outputs[0].export_name
        self.serial = 0

    def emit(self, kind, inputs, shape, attrs=None, dtype=None):
        self.serial += 1
        output = NTensor(
            self.helper.g,
            f"{self.base}_fft_{self.serial}",
            shape=shape,
            dtype=dtype or inputs[0].dtype,
        )
        self.helper.name_to_tensor[output.name] = output
        self.helper.cast_and_add_nnef_operation(
            type=kind,
            inputs=inputs if kind == "concat" else tuple(inputs),
            outputs=(output,),
            attribs=attrs or {},
            force_consistent_inputs_shapes=False,
        )
        return output

    def constant(self, value, dtype=torch.int64):
        self.serial += 1
        return self.helper.get_or_add_tensor_variable_in_nnef(
            PythonConstant(
                name=f"{self.base}_fft_constant_{self.serial}",
                data=torch.tensor(value, dtype=dtype),
            )
        )

    def size(self, source, axis):
        shape = self.emit(
            "tract_core_shape_of", [source], [len(source.shape)], dtype=np.int64
        )
        extent = self.emit(
            "slice",
            [shape],
            [1],
            {"axes": [0], "begin": [axis], "end": [axis + 1]},
        )
        return self.emit("squeeze", [extent], [], {"axes": [0]})

    def resize(self, source, axis, length):
        # Padding by the target length before cropping also works when the
        # runtime input axis is shorter or longer than the tracing example.
        dynamic = self.helper.inference_target.has_dynamic_axes
        if not dynamic and source.shape[axis] == length:
            return source
        extra = length if dynamic else max(length - source.shape[axis], 0)
        shape = list(source.shape)
        padded = source
        if extra:
            padding = [(0, 0)] * len(source.shape)
            padding[axis] = (0, extra)
            shape[axis] += extra
            padded = self.emit(
                "pad", [source], shape, {"padding": padding, "value": 0.0}
            )
        shape[axis] = length
        return self.emit(
            "slice",
            [padded],
            shape,
            {"axes": [axis], "begin": [0], "end": [length]},
        )

    def complex_input(self, source):
        shape = list(source.shape) + [1]
        expanded = self.emit(
            "unsqueeze", [source], shape, {"axes": [len(source.shape)]}
        )
        shape[-1] = 2
        return self.emit(
            "pad",
            [expanded],
            shape,
            {"padding": [(0, 0)] * (len(shape) - 1) + [(0, 1)], "value": 0.0},
        )

    def inverse_last(self, source, axis, length, trace_length):
        bins = self.size(source, axis)
        mirror_length = self.emit("sub", [length, bins], [])
        indices = self.emit(
            "tract_core_range",
            [],
            [trace_length - source.shape[axis]],
            {
                "start": nnef.Identifier(mirror_length.name),
                "end": 0,
                "step": -1,
            },
            dtype=np.int64,
        )
        shape = list(source.shape)
        shape[axis] = trace_length - shape[axis]
        mirror = self.emit(
            "tract_core_gather", [source, indices], shape, {"axis": axis}
        )
        dtype = torch.float64 if source.dtype == np.float64 else torch.float32
        signs = self.constant([1.0, -1.0], dtype)
        signs = self.emit(
            "reshape",
            [signs],
            [1] * (len(shape) - 1) + [2],
            {"shape": [1] * (len(shape) - 1) + [2]},
        )
        mirror = self.emit("mul", [mirror, signs], shape)
        shape[axis] = trace_length
        full = self.emit("concat", [source, mirror], shape, {"axis": axis})
        transformed = self.emit(
            "tract_core_fft", [full], shape, {"axis": axis, "inverse": True}
        )
        shape[-1] = 1
        real = self.emit(
            "slice",
            [transformed],
            shape,
            {"axes": [len(shape) - 1], "begin": [0], "end": [1]},
        )
        return self.emit(
            "squeeze", [real], shape[:-1], {"axes": [len(shape) - 1]}
        )

    def normalize(self, source, lengths, norm, inverse):
        if (
            norm == "ortho"
            or (norm == "backward" and inverse)
            or (norm == "forward" and not inverse)
        ):
            dtype = "f64" if source.dtype == np.float64 else "f32"
            factors = [
                self.emit(
                    "tract_core_cast",
                    [length],
                    [],
                    {"to": dtype},
                    dtype=source.dtype,
                )
                for length in lengths
            ]
            product = factors[0]
            for factor in factors[1:]:
                product = self.emit("mul", [product, factor], [])
            if norm == "ortho":
                product = self.emit("sqrt", [product], [])
            source = self.emit("div", [source, product], source.shape)
        return source


def emit_real_nd_fft(node, op_helper, inverse):
    input_node, s_node, dim_node, norm_node = node.inputs
    complex_input = input_node.dtype in (torch.complex64, torch.complex128)
    rank = input_node.rank - int(complex_input)
    sizes = s_node.data
    dims = dim_node.data
    if dims is None:
        start = 0 if sizes is None else rank - len(sizes)
        dims = list(range(start, rank))
    if any(not isinstance(dim, int) for dim in dims):
        raise T2NErrorNotImplemented(
            "real N-dimensional FFT axes must be constant"
        )
    dims = [dim % rank for dim in dims]
    if not dims or len(set(dims)) != len(dims):
        raise T2NErrorNotImplemented(
            "real N-dimensional FFT needs distinct nonempty axes"
        )
    sizes = [-1] * len(dims) if sizes is None else list(sizes)
    if len(sizes) != len(dims) or any(
        not isinstance(n, int) or (n < 1 and n != -1) for n in sizes
    ):
        raise T2NErrorNotImplemented(
            "real N-dimensional FFT sizes must be positive constants or -1"
        )
    norm = norm_node.data or "backward"
    if norm not in ("backward", "forward", "ortho"):
        raise T2NErrorNotImplemented(f"FFT normalization {norm!r}")
    builder = RealFFTBuilder(node, op_helper)
    source = op_helper.get_or_add_tensor_variable_in_nnef(input_node)
    if input_node.dtype not in (
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        source = op_helper.add_cast_nnef_tensor(source, np.float32)
    if not complex_input:
        source = builder.complex_input(source)
    lengths = []
    for i, (axis, size) in enumerate(zip(dims, sizes, strict=True)):
        last_inverse = inverse and i == len(dims) - 1
        if size != -1:
            source = builder.resize(
                source, axis, size // 2 + 1 if last_inverse else size
            )
            length = builder.constant(size)
        elif last_inverse:
            count = builder.size(source, axis)
            length = builder.emit(
                "mul",
                [
                    builder.emit("sub", [count, builder.constant(1)], []),
                    builder.constant(2),
                ],
                [],
            )
        else:
            length = builder.size(source, axis)
        lengths.append(length)
    if inverse:
        for axis in dims[:-1]:
            source = builder.emit(
                "tract_core_fft",
                [source],
                source.shape,
                {"axis": axis, "inverse": True},
            )
        trace_length = (
            sizes[-1] if sizes[-1] != -1 else 2 * (source.shape[dims[-1]] - 1)
        )
        source = builder.inverse_last(
            source, dims[-1], lengths[-1], trace_length
        )
    else:
        for axis in dims:
            source = builder.emit(
                "tract_core_fft",
                [source],
                source.shape,
                {"axis": axis, "inverse": False},
            )
        half_length = builder.emit(
            "add",
            [
                builder.emit("div", [lengths[-1], builder.constant(2)], []),
                builder.constant(1),
            ],
            [],
        )
        shape = list(source.shape)
        shape[dims[-1]] = shape[dims[-1]] // 2 + 1
        source = builder.emit(
            "tract_core_dyn_slice",
            [source],
            shape,
            {
                "axis": dims[-1],
                "start": 0,
                "end": nnef.Identifier(half_length.name),
                "len": nnef.Identifier(half_length.name),
            },
        )
    source = builder.normalize(source, lengths, norm, inverse)
    op_helper.add_single_output_op_from_nnef_tensors(
        node,
        "copy",
        inputs=[source],
        maybe_cast_align_tract=False,
        force_consistent_inputs_shapes=False,
    )
    return ["tract_core"]
