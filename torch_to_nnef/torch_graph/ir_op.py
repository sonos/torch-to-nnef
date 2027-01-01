"""Abstractions used in torch_to_nnef internal graph Operations IR.

(decoupled from PyTorch and NNEF)

The goal is that these elements are:
- extracted/parsed from PyTorch graph operations
- translated to NNEF graph operations

"""

import logging
import typing as T
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum

import torch

from torch_to_nnef.dtypes import (
    SCALAR_TYPE_TO_PYTORCH_TYPE,
    is_quantized_dtype,
    str_to_torch_dtype,
)
from torch_to_nnef.exceptions import (
    T2NErrorIRDataConsistency,
    T2NErrorNotImplemented,
    T2NErrorRuntime,
    T2NErrorTorchCheck,
    T2NErrorTorchOpTranslatedDifferently,
    T2NErrorTorchUnableToTraceData,
)
from torch_to_nnef.op.namespaces import ATEN_STARTID
from torch_to_nnef.tensor import NamedTensor, OpaqueTensorRef
from torch_to_nnef.torch_graph.ir_data import (
    Data,
    TensorVariable,
    TtupleOrVar,
    TupleTensors,
)
from torch_to_nnef.torch_graph.ir_helpers import (
    _expand_containers_if_exists,
    _expand_node_containers_if_exists,
    _extract_op_infos,
    _find_data_node,
    _reconstruct_view_dims,
    _rerouted_parsing,
    dynamic_tensor_list_parse,
)
from torch_to_nnef.torch_graph.ir_module_tracer import TorchModuleTracer
from torch_to_nnef.torch_graph.torch_const import (
    ATEN_ADD,
    ATEN_ADD_,
    ATEN_ADDMM,
    ATEN_ALIAS,
    ATEN_ARANGE,
    ATEN_BADDMM,
    ATEN_BARTLETT_WINDOW,
    ATEN_BUCKETIZE,
    ATEN_CLONE,
    ATEN_CONTIGUOUS_KIND,
    ATEN_CONV1D,
    ATEN_CONV2D,
    ATEN_CONV3D,
    ATEN_CONVOLUTION,
    ATEN_CONVOLUTION_BARE,
    ATEN_CONVOLUTION_MODE,
    ATEN_CUMSUM,
    ATEN_DIV,
    ATEN_DIV_,
    ATEN_EINSUM,
    ATEN_EMBEDDING,
    ATEN_EMPTY,
    ATEN_EMPTY_LIKE,
    ATEN_EXPAND,
    ATEN_FULL,
    ATEN_FULL_LIKE,
    ATEN_GATHER,
    ATEN_GELU,
    ATEN_GROUPED_MM,
    ATEN_INDEX_ADD,
    ATEN_INDEX_COPY,
    ATEN_INDEX_FILL,
    ATEN_INDEX_REDUCE,
    ATEN_INDEX_REDUCE_,
    ATEN_INT,
    ATEN_ISIN,
    ATEN_LINALG_MATRIX_NORM,
    ATEN_LINALG_NORM,
    ATEN_LINALG_VECTOR_NORM,
    ATEN_LINEAR,
    ATEN_LOGSPACE,
    ATEN_MASKED_FILL,
    ATEN_MASKED_FILL_,
    ATEN_MATMUL,
    ATEN_MULTINOMIAL,
    ATEN_NEW_EMPTY,
    ATEN_NEW_ONES,
    ATEN_NEW_ZEROS,
    ATEN_NORM,
    ATEN_ONES_LIKE,
    ATEN_PROD,
    ATEN_QUANTILE,
    ATEN_RAND,
    ATEN_RAND_LIKE,
    ATEN_RANDN,
    ATEN_RANDN_LIKE,
    ATEN_REPEAT_INTERLEAVE,
    ATEN_SCALAR_TENSOR,
    ATEN_SCALED_DOT_PRODUCT_ATTENTION,
    ATEN_SCATTER_REDUCE,
    ATEN_SCATTER_REDUCE_,
    ATEN_SEARCHSORTED,
    ATEN_SELECT,
    ATEN_SIZE_KIND,
    ATEN_SUB,
    ATEN_SUB_,
    ATEN_TO,
    ATEN_TO_COPY,
    ATEN_TRIL_INDICES,
    ATEN_TRIU_INDICES,
    ATEN_VANDER,
    ATEN_VIEW_KIND,
    ATEN_WHERE,
    ATEN_ZERO_LIKE,
    ATEN_ZEROS,
    CALL_KIND,
    LISTTYPE_KIND,
    MAP_TO_TENSOR_FN,
    NONETYPE_KIND,
    NUMTOTENSOR_KIND,
    PYTHONOP_KIND,
    TUPLETYPE_KIND,
    WIRED_CUSTOM_LSTM,
    WIRED_CUSTOM_LSTM_CELL,
)
from torch_to_nnef.utils import ReactiveNamedItemDict

if T.TYPE_CHECKING:
    from torch_to_nnef.op.custom_extractors.base import ExportBinding

LOGGER = logging.getLogger(__name__)

# View/shape ops whose output aliases a constant/opaque input and must not be
# re-materialized as an independent constant. Kept in sync with the "meta"
# allowlist in tensor/opaque.py:trace_tensor_device_for_func (that lists the
# same ops by torch function name; here they are aten:: kinds).
DERIVED_MODULE_ATTR_OPS = {
    ATEN_ALIAS,
    ATEN_CLONE,
    ATEN_CONTIGUOUS_KIND,
    ATEN_EXPAND,
    ATEN_SELECT,
    ATEN_VIEW_KIND,
}


class InputsAlignBetweenAtenAndTorch:
    """Mapping inputs between Python `torch.$1` and cpp `aten::$2`.

    Because function arguments are not 1 to 1
    """

    @classmethod
    def align_inputs(cls, kind: str, args, kwargs):
        map_align = {
            ATEN_ARANGE: cls.aten_arange,
            ATEN_ADDMM: cls.aten_baddmm,
            ATEN_BADDMM: cls.aten_baddmm,
            ATEN_BARTLETT_WINDOW: cls.aten_window_constant,
            ATEN_CUMSUM: cls.aten_cumsum,
            ATEN_EINSUM: cls.aten_einsum,
            ATEN_EMPTY: cls.aten_zero,
            ATEN_EMPTY_LIKE: cls.aten_empty_like,
            ATEN_NEW_EMPTY: cls.aten_new_empty,
            ATEN_FULL: cls.aten_full,
            ATEN_FULL_LIKE: cls.aten_full_like,
            ATEN_GATHER: cls.aten_gather,
            ATEN_GELU: cls.aten_gelu,
            ATEN_INDEX_REDUCE: cls.aten_scatter_reduce,
            ATEN_INDEX_REDUCE_: cls.aten_scatter_reduce,
            ATEN_ISIN: cls.aten_isin,
            ATEN_NORM: cls.aten_norm,
            ATEN_LINALG_MATRIX_NORM: cls.aten_linalg_norm,
            ATEN_LINALG_NORM: cls.aten_linalg_norm,
            ATEN_LINALG_VECTOR_NORM: cls.aten_linalg_norm,
            ATEN_LOGSPACE: cls.aten_logspace,
            ATEN_MASKED_FILL: cls.aten_masked_fill,
            ATEN_MASKED_FILL_: cls.aten_masked_fill,
            ATEN_NEW_ONES: cls.aten_new_ones,
            ATEN_ONES_LIKE: cls.aten_ones_like,
            ATEN_PROD: cls.aten_prod,
            ATEN_QUANTILE: cls.aten_quantile,
            ATEN_REPEAT_INTERLEAVE: cls.aten_repeat_interleave,
            ATEN_SCALAR_TENSOR: cls.aten_scalar_tensor,
            ATEN_SCALED_DOT_PRODUCT_ATTENTION: cls.aten_scaled_dot_product_attention,  # noqa: E501
            ATEN_SCATTER_REDUCE: cls.aten_scatter_reduce,
            ATEN_SCATTER_REDUCE_: cls.aten_scatter_reduce,
            ATEN_TO: cls.aten_to,
            ATEN_TO_COPY: cls.aten_to_copy,
            ATEN_TRIL_INDICES: cls.aten_trilu_indices,
            ATEN_TRIU_INDICES: cls.aten_trilu_indices,
            ATEN_VANDER: cls.aten_vander,
            ATEN_WHERE: cls.aten_where,
            ATEN_NEW_ZEROS: cls.aten_new_zero,
            ATEN_ZEROS: cls.aten_zero,
            ATEN_RAND: cls.aten_zero,
            ATEN_RANDN: cls.aten_zero,
            ATEN_RAND_LIKE: cls.aten_zero,
            ATEN_RANDN_LIKE: cls.aten_zero,
            ATEN_ZERO_LIKE: cls.aten_zero,
            WIRED_CUSTOM_LSTM: cls.wired_custom_lstm,
        }
        to_call = map_align.get(kind)
        if to_call:
            return to_call(args, kwargs)
        return args, kwargs

    @staticmethod
    def aten_quantile(args, kwargs):
        """The interpolation mode is keyword-only in the Python API."""
        if len(args) == 5:
            kwargs["interpolation"] = args[4]
            args = args[:4]
        return args, kwargs

    @staticmethod
    def aten_scatter_reduce(args, kwargs):
        """The JIT stores the keyword-only include_self flag positionally."""
        if len(args) == 6:
            kwargs["include_self"] = args[5]
            args = args[:5]
        return args, kwargs

    @staticmethod
    def wired_custom_lstm(args, kwargs):
        if len(args) > 2:
            args = (args[0], (args[1], args[2]))
        return args, kwargs

    @staticmethod
    def aten_isin(args, kwargs):
        """Pass JIT's positional membership flags as keyword-only arguments."""
        for name, value in zip(
            ("assume_unique", "invert"), args[2:], strict=False
        ):
            kwargs[name] = value
        return args[:2], kwargs

    @staticmethod
    def aten_where(args, kwargs):
        args = list(args)
        args[0] = args[0].bool()
        args = tuple(args)
        return args, kwargs

    @staticmethod
    def aten_gather(args, kwargs):
        # `torch.gather` (and the `aten::gather` overload packet) take
        # `sparse_grad` as a keyword-only argument; the IR hands it to us as a
        # 4th positional. Passing it positionally makes PyTorch's overload
        # resolver flip to the `dimname` overload (`str dim`) and raise an
        # int->str cast error. Route it through the kwarg so the `int dim`
        # overload is selected.
        if len(args) >= 4:
            kwargs["sparse_grad"] = args[3]
            args = tuple(args[:3])
        return args, kwargs

    @staticmethod
    def aten_baddmm(args, kwargs):
        # `beta` / `alpha` are keyword only in the aten schema
        for name, value in zip(("beta", "alpha"), args[3:5], strict=False):
            kwargs[name] = value
        args = list(args[:3])
        return args, kwargs

    @staticmethod
    def aten_scalar_tensor(args, kwargs):
        val, dtype, layout, device, _ = args
        args = (val,)
        kwargs["dtype"] = dtype
        kwargs["layout"] = layout
        kwargs["device"] = device
        return args, kwargs

    @staticmethod
    def aten_zero(args, kwargs):
        """Align `aten::{zeros,empty}` / `aten::zeros_like` with torch.

        The aten signatures are `(size | self, dtype, layout, device, ...)`.
        Only the first argument is passed on positionally; the scalar-type
        code in `dtype`, when set, becomes the `dtype` keyword so the traced
        placeholder carries the requested dtype instead of the default float.
        """
        if len(args) > 1 and isinstance(args[1], int):
            kwargs["dtype"] = SCALAR_TYPE_TO_PYTORCH_TYPE[args[1]]
        args = args[:1]
        return args, kwargs

    @staticmethod
    def aten_new_zero(args, kwargs):
        args = args[:2]
        return args, kwargs

    @staticmethod
    def aten_masked_fill(args, kwargs):
        if len(args) >= 2:
            largs = list(args)
            largs[1] = largs[1].bool()
            args = tuple(largs)
        return args, kwargs

    @staticmethod
    def aten_ones_like(args, kwargs):
        args = args[:1]
        return args, kwargs

    @staticmethod
    def aten_to(args, kwargs):
        if isinstance(args[2], int):
            LOGGER.debug("wrongly `ordered` to parameters")
            args = args[:2]
        return args, kwargs

    @staticmethod
    def aten_to_copy(args, kwargs):
        val, dtype, _, _, _, _, _ = args
        args = (val,)
        kwargs["dtype"] = dtype
        return args, kwargs

    @staticmethod
    def aten_gelu(args, kwargs):
        args = args[:1]  # skip the 'none' param starting torch 1.12.0
        return args, kwargs

    @staticmethod
    def aten_trilu_indices(args, kwargs):
        """`aten::{tril,triu}_indices(row, col, offset, *, dtype, ...)`.

        Only `row` / `col` / `offset` are positional; the rest are
        keyword-only on the aten op. Trim the tail and lift `dtype`
        (kept; layout / device / pin_memory are dropped since trace-
        time evaluation doesn't need them).
        """
        kept = list(args[:3])
        if len(args) >= 4:
            kwargs["dtype"] = args[3]
        return kept, kwargs

    @staticmethod
    def aten_vander(args, kwargs):
        """`aten::vander(self, N, increasing)`.

        `N` may be `None` for the default (= len(self)); torch's
        signature accepts `None` directly so we forward as-is.
        """
        return list(args[:3]), kwargs

    @staticmethod
    def aten_logspace(args, kwargs):
        """`aten::logspace(start, end, steps, base, *, dtype, ...)`.

        First four are positional; the rest are keyword-only on the
        aten op.
        """
        kept = list(args[:4])
        if len(args) >= 5:
            kwargs["dtype"] = args[4]
        return kept, kwargs

    @staticmethod
    def aten_window_constant(args, kwargs):
        """`aten::{bartlett,hann,hamming,blackman,kaiser}_window`.

        Positional: `window_length` (+ `periodic` for the non-Bartlett
        variants); rest is keyword-only on the aten op.
        """
        if len(args) >= 2 and isinstance(args[1], bool):
            kept = list(args[:2])
            tail_start = 2
        else:
            kept = list(args[:1])
            tail_start = 1
        if len(args) > tail_start:
            kwargs["dtype"] = args[tail_start]
        return kept, kwargs

    @staticmethod
    def aten_arange(args, kwargs):
        # ensure there is no args as tesnsor
        args = [a.tolist() if isinstance(a, torch.Tensor) else a for a in args]
        if len(args) >= 4:
            kwargs["dtype"] = args.pop(3)
        return args, kwargs

    @staticmethod
    def aten_full(args, kwargs):
        args = list(args[:2])
        args[0] = [
            a.tolist() if isinstance(a, torch.Tensor) else a for a in args[0]
        ]
        if not isinstance(args[-1], (float, int)):
            args[-1] = args[-1].tolist()
        return args, kwargs

    @staticmethod
    def aten_full_like(args, kwargs):
        # orig, value, *_ = args
        args = args[:2]
        return args, kwargs

    @staticmethod
    def aten_cumsum(args, kwargs):
        args = list(args[:2])
        return args, kwargs

    @staticmethod
    def aten_new_ones(args, kwargs):
        args = list(args[:2])
        return args, kwargs

    @staticmethod
    def aten_prod(args, kwargs):
        args = list(args[:1])
        return args, kwargs

    @staticmethod
    def aten_norm(args, kwargs):
        """Lift dtype out of scalar and dimension norm overloads."""
        if len(args) in (3, 5):
            kwargs["dtype"] = SCALAR_TYPE_TO_PYTORCH_TYPE[args[-1]]
            args = args[:-1]
        return args, kwargs

    @staticmethod
    def aten_linalg_norm(args, kwargs):
        if len(args) > 4 and args[4] is not None:
            dtype = args[4]
            kwargs["dtype"] = (
                SCALAR_TYPE_TO_PYTORCH_TYPE[dtype]
                if isinstance(dtype, int)
                else dtype
            )
        return list(args[:4]), kwargs

    @staticmethod
    def aten_einsum(args, kwargs):
        args = list(args[:2])
        return args, kwargs

    @staticmethod
    def aten_empty_like(args, kwargs):
        args = list(args[:1])
        return args, kwargs

    @staticmethod
    def aten_new_empty(args, kwargs):
        args = list(args[:2])
        return args, kwargs

    @staticmethod
    def aten_scaled_dot_product_attention(args, kwargs):
        args = list(args[:6])
        if len(args) >= 7 and args[6].data is not None:
            kwargs["scale"] = None
        return args, kwargs

    @staticmethod
    def aten_repeat_interleave(args, kwargs):
        assert len(args) == 4
        args = args[:3]
        return args, kwargs


def _infer_shape_embedding_output(
    a: torch.Tensor, b: torch.Tensor
) -> torch.Size:
    """Infer output tensor shape of embedding without executing it."""
    ax = list(a.shape)
    bx = list(b.shape)
    return torch.Size(bx + ax[1:])


def _infer_shape_sdpa(query, key, value) -> torch.Size:
    """Infer `scaled_dot_product_attention` output shape without executing it.

    Output follows the query layout with the value's feature size:
    ``(*query.shape[:-1], value.shape[-1])``. Executing the real op during
    shape inference is both value-sensitive (an inf/nan placeholder mask makes
    the softmax raise) and dtype-sensitive (placeholder q/k/v dtypes need not
    agree, and torch's SDPA rejects mixed dtypes), so short-circuit like the
    other trace-hostile ops.
    """
    del key
    return torch.Size(list(query.shape[:-1]) + [value.shape[-1]])


def _infer_trace_result_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Size:
    """Infer output tensor shape of `aten::matmul` without executing it.

    Delegates to PyTorch's own matmul on `meta` tensors. Meta tensors
    are zero-allocation shape carriers, so this avoids both the cost
    of running the full op and the risk of diverging from PyTorch's
    documented shape rules (rank-1 vector forms, batched broadcasting,
    future rule changes).

    Both placeholders take ONE dtype instead of each operand's own: the
    result shape does not depend on dtype, while torch's meta `bmm` rejects
    a mixed-dtype pair, and placeholder dtypes need not agree here (an f16
    module with a sub-path forced to f32 reaches this with f16 x f32). Same
    reasoning as `_infer_shape_sdpa` above.
    """
    meta_a = torch.empty(tuple(a.shape), device="meta", dtype=torch.float32)
    meta_b = torch.empty(tuple(b.shape), device="meta", dtype=torch.float32)
    return meta_a.matmul(meta_b).shape


def _infer_shape_linear_output(x, w) -> torch.Size:
    """Infer output tensor shape of linear without executing it."""
    ax = list(x.shape)
    wx = list(w.shape)
    # input: (*batch, in_features)
    # weight: (out_features, in_features)
    assert len(ax) >= 1, "linear expects input rank >= 1"
    assert len(wx) == 2, "linear weight must be 2D"
    assert ax[-1] == wx[-1], "in_features mismatch"
    # output: (*batch, out_features)
    return torch.Size(ax[:-1] + [wx[0]])


def _infer_shape_grouped_mm_output(x, w) -> torch.Size:
    """Infer output tensor shape of grouped matmul without executing it."""
    x_shape = list(x.shape)
    w_shape = list(w.shape)
    assert len(x_shape) >= 2, "grouped_mm expects input rank >= 2"
    assert len(w_shape) == 3, "grouped_mm weight must be rank 3"
    assert x_shape[-1] == w_shape[-2], "grouped_mm feature mismatch"
    return torch.Size(x_shape[:-1] + [w_shape[-1]])


def _infer_shape_gather_output(_input, _dim, index) -> torch.Size:
    """Infer output shape of gather without executing overload resolution."""
    return index.shape


def _infer_shape_convolution_output(*args) -> torch.Size:
    """Infer output tensor shape of convolution without executing it.

    Handles both regular and transposed convolutions. ``aten::convolution`` is
    the unified op for both, with the ``transposed`` flag at arg 6 and an
    ``output_padding`` at arg 7. Callers pass at least ``(x, w, bias, stride,
    padding, dilation)``; the optional 7th/8th args are read when present.
    """
    x = args[0]
    w = args[1]
    stride = args[3]
    padding = args[4]
    dilation = args[5]
    transposed = args[6] if len(args) > 6 else False
    output_padding = args[7] if len(args) > 7 else 0
    groups = args[8] if len(args) > 8 else 1

    # Input shape: (N, Cin, *spatial). Weight shape:
    #   regular conv     -> (Cout, Cin/groups, *kernel)
    #   transposed conv  -> (Cin, Cout/groups, *kernel)  (PyTorch convention)
    x_shape = list(x.shape)
    w_shape = list(w.shape)

    assert len(x_shape) >= 3, "convolution expects input rank >= 3"
    assert len(w_shape) >= 3, "convolution weight rank mismatch"

    n = x_shape[0]
    spatial_rank = len(x_shape) - 2
    kernel_shape = w_shape[2:]

    def _normalize(v, dim):
        if isinstance(v, int):
            return [v] * dim
        return list(v)

    # ``conv{1,2,3}d`` accept string padding modes ``"valid"`` (no padding)
    # and ``"same"`` (output spatial size == input spatial size, stride 1).
    # These reach us verbatim, so resolve them before numeric normalization.
    same_padding = padding == "same"
    if isinstance(padding, str):
        padding = 0

    stride = _normalize(stride, spatial_rank)
    padding = _normalize(padding, spatial_rank)
    dilation = _normalize(dilation, spatial_rank)
    output_padding = _normalize(output_padding, spatial_rank)

    if transposed:
        # PyTorch transposed conv: weight is (Cin, Cout/groups, *kernel),
        # so the actual ``Cout`` is ``w_shape[1] * groups``. Plain
        # ``w_shape[1]`` only matches when ``groups == 1``: for the
        # depthwise upsample in Mimi (``groups == in_channels``) we'd
        # otherwise infer ``Cout = 1`` and downstream LayerNorm chokes.
        cout = w_shape[1] * groups
        out_spatial = []
        for i in range(spatial_rank):
            in_size = x_shape[2 + i]
            k = kernel_shape[i]
            s = stride[i]
            p = padding[i]
            d = dilation[i]
            op = output_padding[i]
            # out = (in - 1) * s - 2p + d*(k-1) + output_padding + 1
            out_dim = (in_size - 1) * s - 2 * p + d * (k - 1) + op + 1
            assert out_dim > 0, "invalid transposed convolution output size"
            out_spatial.append(out_dim)
    else:
        cout = w_shape[0]
        out_spatial = []
        for i in range(spatial_rank):
            in_size = x_shape[2 + i]
            k = kernel_shape[i]
            s = stride[i]
            p = padding[i]
            d = dilation[i]
            if same_padding:
                # ``padding="same"`` keeps the spatial size unchanged.
                out_dim = in_size
            else:
                # PyTorch formula:
                # out = floor((in + 2p - d*(k-1) - 1) / s + 1)
                out_dim = ((in_size + 2 * p - d * (k - 1) - 1) // s) + 1
            assert out_dim > 0, "invalid convolution output size"
            out_spatial.append(out_dim)

    return torch.Size([n, cout, *out_spatial])


def _build_empty_tensor_from_infer_trace(
    fn_infer_trace: T.Callable, inputs, qte_inputs_to_use: int
) -> torch.Tensor:
    """Build a finite placeholder of the inferred dtype and shape.

    Only the shape/dtype matter for inference, but this placeholder is fed
    forward to rule-less ops that get executed (e.g. attention/softmax), so it
    must be finite: ``torch.empty`` returns uninitialised memory that -- read
    as ``float16`` -- is routinely ``inf``/``nan`` and makes those downstream
    ops fail at trace time. ``zeros`` keeps it finite (as the name always
    implied).
    """
    infered_shape = fn_infer_trace(*inputs[:qte_inputs_to_use])
    return torch.zeros(infered_shape, dtype=inputs[0].dtype)


def _tensors_share_storage(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Return True when tensors alias the same underlying storage."""
    if left.device.type == "meta" or right.device.type == "meta":
        return False
    if isinstance(left, NamedTensor) or isinstance(right, NamedTensor):
        # A model tensor the exporter named, or a result returned as one.
        # Results derived from it stay constants, as they always have: its
        # storage used to be read through a per-operation copy, so it never
        # matched. Treating it as shared would leave constant data, such
        # as an STFT window cast with `.to()`, without a value.
        return False
    try:
        left_storage = (
            left.untyped_storage()
            if hasattr(left, "untyped_storage")
            else left.storage()
        )
        right_storage = (
            right.untyped_storage()
            if hasattr(right, "untyped_storage")
            else right.storage()
        )
        return left_storage.data_ptr() == right_storage.data_ptr()
    except (AttributeError, RuntimeError):
        return False


@dataclass(frozen=True)
class InferRule:
    fn: T.Optional[T.Callable[..., torch.Size]]
    arity: int
    require_dtype: bool = True
    identity: bool = False


INFER_RULES = {
    NUMTOTENSOR_KIND: InferRule(None, 1, identity=True),
    ATEN_CLONE: InferRule(None, 1, identity=True),
    ATEN_ALIAS: InferRule(None, 1, identity=True),
    # `aten::index_add` has both `int dim` and `str dim` (dimname)
    # overloads. PyTorch's overload resolver flips to dimname when the
    # tracer hands us an int it can't otherwise disambiguate, raising
    # a cast error. The output shape always equals the input shape so
    # we short-circuit shape inference instead of calling op_ref.
    ATEN_INDEX_ADD: InferRule(None, 1, identity=True),
    ATEN_INDEX_COPY: InferRule(None, 1, identity=True),
    ATEN_INDEX_FILL: InferRule(None, 1, identity=True),
    # `aten::bucketize` / `aten::searchsorted`: torch's overload
    # resolver fails on the shape-inference re-execution when the
    # tracer hands all-zero placeholder tensors (the dispatcher
    # picks an overload it can't satisfy). Output shape matches the
    # input argument (`input` for bucketize, `values` for
    # searchsorted): short-circuit instead of calling op_ref.
    ATEN_BUCKETIZE: InferRule(
        lambda inp, *_: inp.shape, 1, require_dtype=False
    ),
    ATEN_SEARCHSORTED: InferRule(
        lambda _seq, vals, *_: vals.shape, 2, require_dtype=False
    ),
    ATEN_EMBEDDING: InferRule(_infer_shape_embedding_output, 2),
    ATEN_SCALED_DOT_PRODUCT_ATTENTION: InferRule(
        _infer_shape_sdpa, 3, require_dtype=False
    ),
    ATEN_MATMUL: InferRule(_infer_trace_result_matmul, 2),
    ATEN_LINEAR: InferRule(_infer_shape_linear_output, 2),
    ATEN_GROUPED_MM: InferRule(_infer_shape_grouped_mm_output, 2),
    ATEN_GATHER: InferRule(_infer_shape_gather_output, 3),
    ATEN_CONVOLUTION_MODE: InferRule(_infer_shape_convolution_output, 6),
    # ``aten::_convolution`` / ``aten::convolution`` carry ``transposed``
    # (arg 6) and ``output_padding`` (arg 7); pass them so the shape inference
    # picks the transposed-conv formula when needed.
    ATEN_CONVOLUTION_BARE: InferRule(_infer_shape_convolution_output, 9),
    ATEN_CONVOLUTION: InferRule(_infer_shape_convolution_output, 9),
    ATEN_CONV1D: InferRule(_infer_shape_convolution_output, 6),
    ATEN_CONV2D: InferRule(_infer_shape_convolution_output, 6),
    ATEN_CONV3D: InferRule(_infer_shape_convolution_output, 6),
}


@dataclass
class TorchOp:
    kind: str
    module_path: str
    inputs: T.List[Data]
    outputs: T.List[TtupleOrVar]
    scope: str
    op_ref: T.Optional[T.Callable]  # multiple ins and outs possible
    call_name: T.Optional[str]
    skip_shape_replay: bool = False
    export_binding: T.Optional["ExportBinding"] = None

    def __hash__(self):
        # cache for speed-up
        if not hasattr(self, "_cached_hash"):
            hs = hash(f"{self.kind}{self.inputs}{self.outputs}")
            self._cached_hash = hs  # pylint: disable=attribute-defined-outside-init
        return self._cached_hash

    @property
    def is_callmethod(self) -> bool:
        return self.kind == CALL_KIND

    @classmethod
    def _parse_outputs(
        cls, node: torch._C.Node, data_nodes: ReactiveNamedItemDict
    ):
        outputs: T.List[TtupleOrVar] = []
        for out_node in node.outputs():  #: torch._C.Value
            if out_node.type().annotation_str != NONETYPE_KIND:
                if out_node.type().kind() == LISTTYPE_KIND:
                    fixed_tensor_list = dynamic_tensor_list_parse(out_node)
                    data_nodes += fixed_tensor_list.data
                    data_nodes.append(fixed_tensor_list)
                    outputs += fixed_tensor_list.data
                elif out_node.type().kind() == TUPLETYPE_KIND:
                    tuple_out = TupleTensors.parse_from_tuple_type(out_node)
                    for tupitem in tuple_out.data:
                        data_nodes.append(tupitem)
                    # ducktyping/factorize tensor_out & tuple_out
                    # lead to mypy complain hence repeated
                    outputs.append(tuple_out)
                    data_nodes.append(tuple_out)
                else:
                    tensor_out = TensorVariable.parse(out_node)
                    outputs.append(tensor_out)
                    data_nodes.append(tensor_out)
        return outputs

    @classmethod
    def parse(
        cls,
        module,
        node: torch._C.Node,
        scope: str,
        data_nodes: ReactiveNamedItemDict,
        traced_module,
    ) -> "TorchOp":
        if node.kind() == PYTHONOP_KIND:
            # pylint: disable-next=import-outside-toplevel
            from torch_to_nnef.op.custom_extractors.moe import MoEFFNExtractor

            block = MoEFFNExtractor.inline_trace_module(node)
            extractor = MoEFFNExtractor.get_by_module(block)
            return extractor.make_op(
                block,
                [_find_data_node(data_nodes, node.input().debugName())],
                cls._parse_outputs(node, data_nodes),
                scope,
            )

        _rerouted_parsing(node, data_nodes, module)
        if node.kind() in [ATEN_INT]:  # , NUMTOTENSOR_KIND
            raise T2NErrorNotImplemented(f"node: {node} should create an ops")
        (
            kind,
            call_name,
            module_getter_ref,
            op_ref,
            inputs,
        ) = _extract_op_infos(module, data_nodes, node, traced_module)

        outputs = cls._parse_outputs(node, data_nodes)

        if not outputs:
            raise T2NErrorTorchOpTranslatedDifferently(
                "Avoid reccording no return operations"
            )

        return cls(
            kind=kind,
            inputs=inputs,
            outputs=outputs,
            scope=scope,
            module_path=module_getter_ref,
            op_ref=op_ref,
            call_name=call_name,
        )

    def update_call_op_arg_kwargs(self, args):
        """Custom adaptation to call aten fn with torch exposed py fn."""
        kwargs = {}
        if self.kind in (ATEN_DIV, ATEN_DIV_) and len(args) >= 3:
            kwargs["rounding_mode"] = args[2]
            args = args[:-1]
            self.op_ref = torch.div
        # `aten::add` / `aten::sub` (and their in-place `_` forms)
        # carry `alpha` as the third positional input in PyTorch's IR.
        # The python `torch.add` / `torch.sub` signatures take it as
        # a kwarg-only `Scalar` and raise a schema-match error if a
        # third positional arg is passed. `call_op` is a tracing-only
        # re-execution to recover output shape/dtype, so routing the
        # in-place variants through the out-of-place op is safe (the
        # in-place semantics aren't needed at trace time).
        if (
            self.kind in (ATEN_ADD, ATEN_ADD_, ATEN_SUB, ATEN_SUB_)
            and len(args) >= 3
        ):
            kwargs["alpha"] = args[2]
            args = args[:2]
            self.op_ref = (
                torch.add if self.kind in (ATEN_ADD, ATEN_ADD_) else torch.sub
            )
        # In-place ops (`aten::*_`, but not double-underscore dunders
        # like `aten::__and__`) mutate their first input in place. During
        # IR construction we re-execute each op via `call_op` to recover
        # output shape/dtype, but the input tensor's `_traced_data` may
        # be shared across IR nodes (e.g. einops' shape-product chain
        # reuses the same scalar tensor across `mul_` calls). Routing
        # through the out-of-place equivalent gives the same result
        # without mutating the input. The in-place semantics aren't
        # needed at trace time.
        #
        # Generic strip: `aten::foo_` -> `torch.foo` when the resolved
        # out-of-place callable exists. Falls back to the in-place
        # op_ref otherwise (e.g. ops with no out-of-place form). Covers
        # mul_, div_, pow_, clamp_, sqrt_, exp_, and any future `_`
        # in-place op without needing per-op enumeration.
        if (
            self.kind.startswith(ATEN_STARTID)
            and self.kind.endswith("_")
            and not self.kind.endswith("__")
        ):
            outplace_name = self.kind[len(ATEN_STARTID) : -1]
            outplace_fn = getattr(torch, outplace_name, None)
            if outplace_fn is not None and callable(outplace_fn):
                self.op_ref = outplace_fn
        # }
        args, kwargs = InputsAlignBetweenAtenAndTorch.align_inputs(
            self.kind, args, kwargs
        )
        return args, kwargs

    def call_op(self):
        """Produce operation output based on traced inputs with real torch call.

        This operation call is done via self.args arguments (for now).
        Which means that we need to have all args needed in parameters order,
        following at least 1 underling torch operation signature.

        NOTE: we use a different approach than original torch.onnx which pass
        parameter by keyword arguments, this is due to the fact that we are not
        aware of argument name being provided in exported graph (
            from what we understand torch.onnx solve this via explicit
            rerouting of all signatures, which might be a bit bulky
            in most case
        ).

        """
        if self.kind == ATEN_MULTINOMIAL:
            # Shape replay uses zero-filled weights, an invalid distribution.
            weights, count = self.args[:2]
            return weights.new_zeros(
                (*weights.shape[:-1], count), dtype=torch.long
            )
        if self.op_ref is not None:
            if self.kind in MAP_TO_TENSOR_FN:
                args = self.args
                tensor = args[0]
                subargs = args[1:]
                if self.kind == ATEN_VIEW_KIND and None in subargs[0]:
                    # custom reconstruction of missing dimensions infos
                    subargs = list(subargs)
                    subargs[0] = _reconstruct_view_dims(
                        tensor.shape, subargs[0]
                    )
                    self.inputs[1].data.set_data(subargs[0])
                    subargs = tuple(subargs)
                return getattr(tensor, self.kind.removeprefix(ATEN_STARTID))(
                    *subargs
                )

            # hacky/bad way to pass argument that are named argument only {
            args, kwargs = self.update_call_op_arg_kwargs(self.args)

            try:
                with torch.no_grad(), torch.inference_mode():
                    return self.op_ref(*args, **kwargs)
            except RuntimeError as exp:
                raise T2NErrorRuntime(
                    f"running {self.op_ref}(args={args}, kwargs={kwargs})"
                ) from exp
        raise T2NErrorNotImplemented(self)

    @property
    def has_constant_inputs(self) -> bool:
        for input_node in self.inputs:
            if input_node.is_constant:
                continue
            return False
        return True

    def output_aliases_constant_input(self, result: torch.Tensor) -> bool:
        """Detect view-like results derived from constant inputs.

        These outputs should keep shape/dtype metadata, but should not be
        recorded as new constants. Otherwise a graph like Granite MoE's packed
        expert weight `select`s serializes every expert slice as an independent
        tensor in addition to the original packed parameter.
        """
        for input_node in self.inputs:
            input_data = getattr(input_node, "data", None)
            if not getattr(input_node, "module_attr", False):
                continue
            if self.kind in DERIVED_MODULE_ATTR_OPS and (
                input_data is None
                or (
                    isinstance(input_data, OpaqueTensorRef)
                    and result.device.type == "meta"
                )
            ):
                return True
            if isinstance(input_data, torch.Tensor) and (
                _tensors_share_storage(result, input_data)
            ):
                return True
        return False

    @property
    def args(self) -> T.Tuple[T.Any, ...]:
        return tuple(_.tracing_data for _ in self.inputs)

    def _infer_trace_result(self, approx: bool = True):
        """Infer empty tensor of correct shape and dtype as output.

        This is a best-effort inference based on input shapes and dtypes,
        and operator semantics.

        This allows to have a trace of the output tensor without
        executing the actual operation, which speed-up significantly
        the tracing process.
        """
        if not approx:
            return self.call_op()

        rule = INFER_RULES.get(self.kind)
        if rule is None:
            return self.call_op()

        if rule.identity:
            return self.args[0]

        if rule.require_dtype:
            for arg in self.args[: rule.arity]:
                if (
                    arg is not None
                    and isinstance(arg, TensorVariable)
                    and not hasattr(arg, "dtype")
                ):
                    return self.call_op()

        # The placeholder below only carries shape/dtype (uninitialised
        # memory). When every input is constant the caller constant-folds this
        # output via `set_data`, so it must be the REAL value: bake it with
        # `call_op` instead, otherwise the garbage placeholder becomes the
        # folded constant (silently wrong, e.g. Qwen3-VL `pos_embed(idx)`).
        # `rule.fn is None` is folded in here rather than tested separately:
        # both cases fall back to the real op, and only identity rules omit
        # `fn`, so that arm is unreachable today.
        if self.has_constant_inputs or rule.fn is None:
            return self.call_op()

        return _build_empty_tensor_from_infer_trace(
            rule.fn, self.args, rule.arity
        )

    # pylint: disable-next=too-many-branches
    def realise_output_type_and_size(self, approx: bool = True) -> bool:
        """Trace output and try to find type shape and constant realisation."""
        # Unresolved outputs (missing types, or integer values that
        # downstream indexing needs) still fall back to the replay.
        if self.skip_shape_replay and all(
            output.tracable
            for output in _expand_node_containers_if_exists(
                self.outputs, filter_container=True
            )
        ):
            return True
        if self.kind == CALL_KIND:
            return False
        # nn.LSTMCell carries an `(input, hx)` Python signature where `hx` is
        # a tuple. The IR flattens that to `(input, h, c)` (and reorders
        # them positionally), so calling `op_ref(*self.args)` to infer
        # shapes raises a TypeError. The LSTMCellExtractor sets shapes on
        # its outputs explicitly so this fallback is unnecessary anyway.
        if self.kind == WIRED_CUSTOM_LSTM_CELL:
            return False

        if not all(_.tracable for _ in self.inputs):
            return False

        if isinstance(self.op_ref, TorchModuleTracer):
            self.op_ref.args = self.args

        # generate all data and call ops to infer missing infos
        try:
            results = self._infer_trace_result()
        except T2NErrorTorchUnableToTraceData:
            return False

        if isinstance(results, int):
            results = torch.tensor(results, dtype=torch.int64)

        if isinstance(results, torch.Tensor):
            results = (results,)

        output_nodes = list(
            _expand_node_containers_if_exists(
                self.outputs, filter_container=True
            )
        )
        output_values = list(
            _expand_containers_if_exists(results, filter_container=True)
        )
        if len(output_nodes) != len(output_values):
            raise T2NErrorTorchCheck(
                "Arity Missmatch between extracted from graph "
                f"len({len(output_nodes)}) and the one experienced "
                f"in tracing simulation len({len(output_values)}) "
                f"for {self.op_ref}"
            )
        for data_node, result in zip(output_nodes, output_values, strict=False):
            result_is_meta_tensor = (
                isinstance(result, torch.Tensor)
                and result.device.type == "meta"
            )
            result_aliases_constant_input = isinstance(
                result, torch.Tensor
            ) and self.output_aliases_constant_input(result)
            if result_aliases_constant_input:
                data_node.module_attr = True
            if (
                self.has_constant_inputs
                and not result_aliases_constant_input
                and not result_is_meta_tensor
            ):
                try:
                    if data_node.data is None or not (
                        data_node.data.shape == result.shape
                        and data_node.data.dtype == result.dtype
                    ):
                        data_node.set_data(result)
                except T2NErrorIRDataConsistency:
                    logging.debug(
                        "Conflicting TensorVariable specification "
                        "data for %s with result %s, "
                        " trusting result from realise_output_type_and_size",
                        data_node,
                        result,
                    )
                    data_node.dtype = result.dtype
                    data_node.shape = list(result.shape)
                    data_node.set_data(result)
            if isinstance(data_node, TensorVariable) and result is not None:
                if self.kind == ATEN_SIZE_KIND:
                    # note this is a special case where we fix variable value
                    data_node.set_data(result)
                if isinstance(result, torch.Tensor):
                    data_node.dtype = result.dtype
                    data_node.shape = list(result.shape)
                    if (
                        data_node.needs_trace_values
                        and not result_is_meta_tensor
                    ):
                        data_node._traced_data = result

                    if is_quantized_dtype(result.dtype):
                        data_node.quant = {
                            "scale": result.q_scale(),
                            "zero_point": result.q_zero_point(),
                        }
                else:
                    if isinstance(result, int):
                        data_node.dtype = str_to_torch_dtype("int")
                        data_node.shape = []
                        data_node._traced_data = result
                    elif isinstance(result, float):
                        data_node.dtype = str_to_torch_dtype("float")
                        data_node.shape = []
                    else:
                        raise T2NErrorNotImplemented(result)
        return True

    def __repr__(self):
        body = f"\tkind={self.kind}\n"
        inputs = "".join(f"\t\t{input_},\n" for input_ in self.inputs)
        body += f"\tinputs=(\n{inputs}\n\t)\n"

        outputs = "".join(f"\t\t{output},\n" for output in self.outputs)
        body += f"\toutputs=(\n{outputs}\t)\n"
        return f"TorchOp(\n{body}\n)".replace("\t", " " * 2)


class CacheDataNodeTarget(str, Enum):
    INPUTS = "inputs"
    OUTPUTS = "outputs"
    ALL = "all"


class CacheDataToOpsNode:
    def __init__(self, target: CacheDataNodeTarget, ops: T.Sequence[TorchOp]):
        self.target = target
        self._map: T.Dict[Data, T.List[TorchOp]] = defaultdict(list)
        self.build_cache(ops)

    def build_cache(self, ops):
        y_inputs = self.target in [
            CacheDataNodeTarget.ALL,
            CacheDataNodeTarget.INPUTS,
        ]
        y_outputs = self.target in [
            CacheDataNodeTarget.ALL,
            CacheDataNodeTarget.OUTPUTS,
        ]
        for op in ops:
            if y_inputs:
                for inp in _expand_node_containers_if_exists(op.inputs):
                    self._map[inp].append(op)
            if y_outputs:
                for out in _expand_node_containers_if_exists(op.outputs):
                    self._map[out].append(op)

    def get(self, data_node: Data):
        return self._map[data_node]
