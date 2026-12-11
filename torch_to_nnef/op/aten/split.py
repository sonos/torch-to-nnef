import nnef
import numpy as np
from nnef_tools.model import Operation as NOperation
from nnef_tools.model import Tensor as NTensor

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.op.helper import (
    AtenOpRegistry,
    add_multi_output_op,
    add_tensor_variable_node_as_nnef_tensor,
    cast_and_add_nnef_operation,
    get_or_add_tensor_variable_in_nnef,
    pick_axis,
)
from torch_to_nnef.torch_graph import PythonConstant, TensorVariable

OP_REGISTRY = AtenOpRegistry()


@OP_REGISTRY.register(
    torch_op_ids=["split_with_sizes", "unsafe_split_with_sizes"]
)
def split_with_sizes(g, node, name_to_tensor, **kwargs):
    """Translate `aten::split_with_sizes` to NNEF.

    NNEF spec has a `split` op (value, axis, ratios -> tensor[]) but tract
    does not register it, so we re-express each output as a `slice`.

    ``ratio_node`` may be a ``PythonConstant`` (literal sizes from the trace)
    or a list containing runtime shape-derived sizes. Literal sizes use
    static slices; runtime sizes retain their cumulative offsets.
    """
    (input_node, ratio_node, axis_node) = node.inputs
    assert isinstance(axis_node, PythonConstant)
    if ratio_node.data is None:
        raise T2NErrorNotImplemented(
            "split_with_sizes requires statically-known sizes"
        )
    ratio_data = ratio_node.data
    if hasattr(ratio_data, "tolist"):
        ratio_data = ratio_data.tolist()
    if any(
        isinstance(x, TensorVariable) and x.data is None for x in ratio_data
    ):
        return _dynamic_split_with_sizes(
            g, node, name_to_tensor, ratio_data, **kwargs
        )

    def _as_int(x):
        if hasattr(x, "data"):
            x = x.data
        if hasattr(x, "item"):
            x = x.item()
        return int(x)

    ratio_data = [_as_int(x) for x in ratio_data]
    current_dim_elm_idx = 0
    inputs = get_or_add_tensor_variable_in_nnef(g, input_node, name_to_tensor)
    for out_node, n_elements in zip(node.outputs, ratio_data, strict=False):
        out = add_tensor_variable_node_as_nnef_tensor(
            g,
            out_node,
            name_to_tensor,
            prevent_variable=True,
        )
        if isinstance(inputs, list):
            inputs = tuple(inputs)
        if n_elements < 0:
            raise T2NErrorNotImplemented("unexpected n_elements<0")
        cast_and_add_nnef_operation(
            name_to_tensor=name_to_tensor,
            graph=g,
            type="slice",
            inputs=inputs,
            outputs=tuple([out]),
            attribs={
                "axes": [pick_axis(input_node, axis_node.data)],
                "begin": [current_dim_elm_idx],
                "end": [current_dim_elm_idx + n_elements],
                "stride": [1],
            },
        )
        if inputs.quant:
            out.quant = inputs.quant
        current_dim_elm_idx += n_elements


def _division_free_split_count(tensor):
    """Only retain symbolic lengths whose arithmetic cannot lose remainders."""
    if tensor.data is not None:
        return True
    op = tensor.producer
    if op is None:
        return False
    if op.type == "tract_core_shape_of":
        return True
    return op.type in {"add", "sub", "mul", "neg", "slice", "squeeze"} and all(
        _division_free_split_count(value) for value in op.inputs
    )


def _runtime_split_count(g, tensor, cache, prefix):
    """Evaluate split arithmetic as integers without changing shape consumers.

    Tract's symbolic algebra can simplify S - S//2 to S/2. Clone only the
    arithmetic feeding split bounds and cast its leaves before evaluation;
    the original symbolic expressions remain available to reshape and expand.
    """
    if tensor in cache:
        return cache[tensor]
    if tensor.data is not None:
        return tensor
    op = tensor.producer
    out = NTensor(
        g,
        name=f"{prefix}_{tensor.name}_split_i64",
        shape=tensor.shape,
        dtype=np.int64,
    )
    cache[tensor] = out
    if op is not None and op.type in {"add", "sub", "mul", "div", "neg"}:
        inputs = tuple(
            _runtime_split_count(g, value, cache, prefix) for value in op.inputs
        )
        NOperation(
            g, type=op.type, inputs=inputs, outputs=(out,), attribs=op.attribs
        )
    else:
        NOperation(
            g,
            type="tract_core_cast",
            inputs=(tensor,),
            outputs=(out,),
            attribs={"to": "i64"},
        )
    return out


def _dynamic_split_with_sizes(
    g, node, name_to_tensor, sizes, inference_target, **kwargs
):
    """Keep shape-derived split lengths and cumulative offsets at runtime."""
    if (
        not isinstance(inference_target, TractNNEF)
        or inference_target.version < "0.21.7"
    ):
        raise T2NErrorNotImplemented(
            "dynamic split sizes require Tract >= 0.21.7"
        )
    input_node, _, axis_node = node.inputs
    inputs = get_or_add_tensor_variable_in_nnef(g, input_node, name_to_tensor)
    begin = NTensor(
        g,
        name=f"{node.outputs[0].export_name}_split_zero",
        shape=[],
        dtype=np.int64,
        data=np.array(0, dtype=np.int64),
    )
    begin_attr = 0
    runtime_counts = {}
    for out_node, size in zip(node.outputs, sizes, strict=True):
        if not isinstance(size, (PythonConstant, TensorVariable)):
            size = PythonConstant(f"{out_node.export_name}_split_size", size)
        count = get_or_add_tensor_variable_in_nnef(g, size, name_to_tensor)
        symbolic_count = count if _division_free_split_count(count) else None
        count = _runtime_split_count(
            g, count, runtime_counts, node.outputs[0].export_name
        )
        end = NTensor(
            g,
            name=f"{out_node.export_name}_split_end",
            shape=[],
            dtype=np.int64,
        )
        NOperation(g, type="add", inputs=(begin, count), outputs=(end,))
        out = add_tensor_variable_node_as_nnef_tensor(
            g, out_node, name_to_tensor, prevent_variable=True
        )
        length = symbolic_count if symbolic_count is not None else count
        attrs = {
            "axis": pick_axis(input_node, axis_node.data),
            "begin": begin_attr,
            "length": int(length.data.item())
            if length.data is not None
            else nnef.Identifier(length.name),
        }
        cast_and_add_nnef_operation(
            name_to_tensor=name_to_tensor,
            graph=g,
            type="dyn_split_slice",
            inputs=inputs,
            outputs=(out,),
            attribs=attrs,
        )
        if inputs.quant:
            out.quant = inputs.quant
        begin = end
        begin_attr = nnef.Identifier(end.name)
    return ["dyn_split_slice"]


@OP_REGISTRY.register()
def unbind(g, node, name_to_tensor, **kwargs):
    """Unbind is `unstack` in NNEF."""
    input_node, axis_node = node.inputs
    add_multi_output_op(
        g,
        node,
        name_to_tensor,
        "unstack",
        inputs=get_or_add_tensor_variable_in_nnef(
            g, input_node, name_to_tensor
        ),
        attrs={"axis": pick_axis(input_node, axis_node.data)},
        ensure_tuple=False,
    )


@OP_REGISTRY.register(torch_op_ids=["split", "unsafe_split"])
def split(g, node, name_to_tensor, **kwargs):
    """Map PyTorch: `aten::split.Tensor` (and `unsafe_split`) to NNEF.

    `split(self, split_size: int, dim)` produces `ceil(dim_size /
    split_size)` chunks, where every chunk has `split_size` elements
    along `dim` except possibly the last (which holds the remainder).

    `unsafe_split` differs only in autograd semantics around in-place
    writes; inference behaviour is identical so it shares this path.

    The chunk count is fixed by `len(node.outputs)`; each output's
    per-axis size comes from its traced shape, so we walk them and
    emit a `slice` per output (same pattern as `chunk` / `tensor_split`).
    """
    (input_node, split_size_node, axis_node) = node.inputs
    if not isinstance(split_size_node, PythonConstant):
        raise T2NErrorNotImplemented(
            "split requires a statically-known split_size"
        )
    axis = pick_axis(input_node, axis_node.data)
    inputs = get_or_add_tensor_variable_in_nnef(g, input_node, name_to_tensor)
    current_dim_elm_idx = 0
    for out_node in node.outputs:
        out = add_tensor_variable_node_as_nnef_tensor(
            g,
            out_node,
            name_to_tensor,
            prevent_variable=True,
        )
        n_elements = int(out_node.shape[axis])
        cast_and_add_nnef_operation(
            name_to_tensor=name_to_tensor,
            graph=g,
            type="slice",
            inputs=inputs,
            outputs=tuple([out]),
            attribs={
                "axes": [axis],
                "begin": [current_dim_elm_idx],
                "end": [current_dim_elm_idx + n_elements],
                "stride": [1],
            },
        )
        current_dim_elm_idx += n_elements


@OP_REGISTRY.register(torch_op_ids=["chunk", "unsafe_chunk"])
def chunk(g, node, name_to_tensor, **kwargs):
    """Map PyTorch: 'aten:chunk' (and `unsafe_chunk`) to NNEF.

    `unsafe_chunk` has identical inference-time semantics to `chunk`;
    the only difference is the autograd-graph promise around in-place
    writes, which doesn't apply on the export path.
    """
    (input_node, n_chunk_node, axis_node) = node.inputs
    assert n_chunk_node.data == len(node.outputs)
    assert len({tuple(o.shape) for o in node.outputs}) == 1, (
        "all chunk are not equal"
    )
    n_elements = node.outputs[0].shape[axis_node.data]
    current_dim_elm_idx = 0
    inputs = get_or_add_tensor_variable_in_nnef(g, input_node, name_to_tensor)
    for out_node in node.outputs:
        out = add_tensor_variable_node_as_nnef_tensor(
            g,
            out_node,
            name_to_tensor,
            prevent_variable=True,
        )
        cast_and_add_nnef_operation(
            name_to_tensor=name_to_tensor,
            graph=g,
            type="slice",
            inputs=inputs,
            outputs=tuple([out]),
            attribs={
                "axes": [pick_axis(input_node, axis_node.data)],
                "begin": [current_dim_elm_idx],
                "end": [current_dim_elm_idx + n_elements],
                "stride": [1],
            },
        )
        current_dim_elm_idx += n_elements


def _tensor_split_compute_boundaries(dim_size, sections_or_indices):
    """Resolve `indices_or_sections` into a list of split-axis boundaries.

    - int N: split into N chunks. The first `dim_size % N` chunks have
      `ceil(dim_size / N)` elements; the rest have `floor(dim_size / N)`.
      Boundaries are `[k1, k1+k2, ..., k1+...+kN-1]` (length N-1).
    - int list: the values are direct boundary indices (length k);
      torch produces k+1 chunks separated by these.
    """
    if isinstance(sections_or_indices, int):
        n = sections_or_indices
        if n <= 0:
            raise T2NErrorNotImplemented(
                f"tensor_split requires positive sections, got {n}"
            )
        big = dim_size % n
        big_size = (dim_size + n - 1) // n
        small_size = dim_size // n
        sizes = [big_size] * big + [small_size] * (n - big)
        boundaries = []
        cur = 0
        for s in sizes[:-1]:
            cur += s
            boundaries.append(cur)
        return boundaries
    return [int(i) for i in sections_or_indices]


def _emit_axis_tensor_split(
    g, node, name_to_tensor, *, input_node, sections_node, axis, op_label
):
    """Emit one `slice` per output chunk along `axis`.

    Shared between `tensor_split` and the fixed-axis aliases
    `vsplit` / `hsplit` / `dsplit`. Boundaries are pre-computed from
    the static `dim_size`. `axis` is already resolved to a
    non-negative index by the caller.
    """
    dim_size = input_node.shape[axis]
    if not isinstance(dim_size, int):
        raise T2NErrorNotImplemented(
            f"{op_label} on dynamic axis {axis} not supported"
        )

    raw = sections_node.data
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if isinstance(raw, list):
        sections_or_indices = [
            int(x.data) if isinstance(x, PythonConstant) else int(x)
            for x in raw
        ]
    else:
        sections_or_indices = int(raw)
    boundaries = _tensor_split_compute_boundaries(dim_size, sections_or_indices)
    bounds = [0, *boundaries, dim_size]
    assert len(bounds) - 1 == len(node.outputs), (
        f"{op_label}: expected {len(bounds) - 1} outputs, "
        f"got {len(node.outputs)}"
    )

    inputs = get_or_add_tensor_variable_in_nnef(g, input_node, name_to_tensor)
    for out_node, begin, end in zip(
        node.outputs, bounds[:-1], bounds[1:], strict=True
    ):
        out = add_tensor_variable_node_as_nnef_tensor(
            g,
            out_node,
            name_to_tensor,
            prevent_variable=True,
        )
        cast_and_add_nnef_operation(
            name_to_tensor=name_to_tensor,
            graph=g,
            type="slice",
            inputs=inputs,
            outputs=tuple([out]),
            attribs={
                "axes": [axis],
                "begin": [begin],
                "end": [end],
                "stride": [1],
            },
        )


@OP_REGISTRY.register()
def tensor_split(g, node, name_to_tensor, **kwargs):
    """Map PyTorch: 'aten:tensor_split' to NNEF.

    Generalised split that allows uneven sections (unlike `split` /
    `chunk`). Two overloads are supported:

    * `tensor_split(self, sections: int, dim)` -- divide into N
      approximately-equal chunks; the first `dim_size % N` chunks
      take one extra element.
    * `tensor_split(self, indices: int[], dim)` -- split at the
      given boundary indices; produces `len(indices) + 1` chunks.

    Each output is a `slice` of the input along `dim`. Static-axis
    only: the boundaries depend on `dim_size`, which we resolve at
    trace time.
    """
    input_node, sections_node, axis_node = node.inputs
    axis = pick_axis(input_node, axis_node.data)
    _emit_axis_tensor_split(
        g,
        node,
        name_to_tensor,
        input_node=input_node,
        sections_node=sections_node,
        axis=axis,
        op_label="tensor_split",
    )


def _emit_fixed_axis_split(g, node, name_to_tensor, axis, op_label):
    """Shared body for `vsplit` / `hsplit` / `dsplit` (fixed axis 0/1/2)."""
    input_node, sections_node = node.inputs
    _emit_axis_tensor_split(
        g,
        node,
        name_to_tensor,
        input_node=input_node,
        sections_node=sections_node,
        axis=axis,
        op_label=op_label,
    )


@OP_REGISTRY.register()
def vsplit(g, node, name_to_tensor, **kwargs):
    """Map PyTorch: 'aten:vsplit' (`tensor_split` along axis 0) to NNEF."""
    _emit_fixed_axis_split(g, node, name_to_tensor, 0, "vsplit")


@OP_REGISTRY.register()
def hsplit(g, node, name_to_tensor, **kwargs):
    """Map PyTorch: 'aten:hsplit' (`tensor_split` along axis 1) to NNEF."""
    _emit_fixed_axis_split(g, node, name_to_tensor, 1, "hsplit")


@OP_REGISTRY.register()
def dsplit(g, node, name_to_tensor, **kwargs):
    """Map PyTorch: 'aten:dsplit' (`tensor_split` along axis 2) to NNEF."""
    _emit_fixed_axis_split(g, node, name_to_tensor, 2, "dsplit")
