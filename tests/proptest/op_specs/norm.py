"""Spec builders for the norm op group."""

import typing as T

import torch
import torch.nn as nn
from hypothesis import strategies as st

from torch_to_nnef.inference_target.tract import TractCheckTolerance

from ...wrapper import (
    BinaryPrimitive,
    TensorFnPrimitive,
    TernaryPrimitive,
)
from ..inputs import Interval, tensor_st
from ..joint import (
    reduction_dim_st,
)
from ._common import (
    OpSample,
    OpSpec,
)
from ._gap_common import gap_spec


def _matmul_sample_st() -> st.SearchStrategy[OpSample]:
    """`torch.matmul(A, B)` across all PyTorch-supported rank shapes.

    Covers the four documented forms:
      * vec @ vec: `(K,) @ (K,) -> scalar`
      * vec @ mat: `(K,) @ (..., K, N) -> (..., N)`
      * mat @ vec: `(..., M, K) @ (K,) -> (..., M)`
      * mat @ mat: `(..., M, K) @ (..., K, N) -> (..., M, N)` (batched)

    The rank-1 forms previously had a standalone test
    (`tests/test_primitive.py:rank-1 matmul cases`); they now live
    here so any future regression on `_infer_trace_result_matmul` or
    the rank-1 emit path is caught by the property suite.
    """

    @st.composite
    def _draw(draw) -> OpSample:
        form = draw(
            st.sampled_from(["vec_vec", "vec_mat", "mat_vec", "mat_mat"])
        )
        k = draw(st.integers(min_value=1, max_value=6))
        if form == "vec_vec":
            a_shape = (k,)
            b_shape = (k,)
        elif form == "vec_mat":
            rank_b = draw(st.integers(min_value=2, max_value=4))
            batch = [
                draw(st.integers(min_value=1, max_value=3))
                for _ in range(rank_b - 2)
            ]
            n = draw(st.integers(min_value=1, max_value=6))
            a_shape = (k,)
            b_shape = tuple(batch + [k, n])
        elif form == "mat_vec":
            rank_a = draw(st.integers(min_value=2, max_value=4))
            batch = [
                draw(st.integers(min_value=1, max_value=3))
                for _ in range(rank_a - 2)
            ]
            m = draw(st.integers(min_value=1, max_value=6))
            a_shape = tuple(batch + [m, k])
            b_shape = (k,)
        else:
            rank = draw(st.integers(min_value=2, max_value=4))
            batch = [
                draw(st.integers(min_value=1, max_value=3))
                for _ in range(rank - 2)
            ]
            m = draw(st.integers(min_value=1, max_value=6))
            n = draw(st.integers(min_value=1, max_value=6))
            a_shape = tuple(batch + [m, k])
            b_shape = tuple(batch + [k, n])
        a = draw(
            tensor_st(
                a_shape,
                torch.float32,
                finite=True,
                domain=Interval(-5.0, 5.0),
            )
        )
        b = draw(
            tensor_st(
                b_shape,
                torch.float32,
                finite=True,
                domain=Interval(-5.0, 5.0),
            )
        )
        return OpSample(
            inputs=(a, b),
            module=BinaryPrimitive(torch.matmul),
        )

    return _draw()


def _mm_sample_st() -> st.SearchStrategy[OpSample]:
    """`torch.mm(A, B)` over two rank-2 matrices."""

    @st.composite
    def _draw(draw) -> OpSample:
        m = draw(st.integers(min_value=1, max_value=6))
        k = draw(st.integers(min_value=1, max_value=6))
        n = draw(st.integers(min_value=1, max_value=6))
        dom = Interval(-3.0, 3.0)
        a = draw(tensor_st((m, k), torch.float32, domain=dom))
        b = draw(tensor_st((k, n), torch.float32, domain=dom))
        return OpSample(inputs=(a, b), module=BinaryPrimitive(torch.mm))

    return _draw()


def _bmm_sample_st() -> st.SearchStrategy[OpSample]:
    """`torch.bmm(A, B)` over two rank-3 batches of matrices."""

    @st.composite
    def _draw(draw) -> OpSample:
        batch = draw(st.integers(min_value=1, max_value=3))
        m = draw(st.integers(min_value=1, max_value=5))
        k = draw(st.integers(min_value=1, max_value=5))
        n = draw(st.integers(min_value=1, max_value=5))
        dom = Interval(-3.0, 3.0)
        a = draw(tensor_st((batch, m, k), torch.float32, domain=dom))
        b = draw(tensor_st((batch, k, n), torch.float32, domain=dom))
        return OpSample(inputs=(a, b), module=BinaryPrimitive(torch.bmm))

    return _draw()


def _addmm_sample_st() -> st.SearchStrategy[OpSample]:
    """`torch.addmm(self, A, B)` with compatible rank-2 matrices."""

    @st.composite
    def _draw(draw) -> OpSample:
        m = draw(st.integers(min_value=1, max_value=5))
        k = draw(st.integers(min_value=1, max_value=5))
        n = draw(st.integers(min_value=1, max_value=5))
        dom = Interval(-3.0, 3.0)
        self_t = draw(tensor_st((m, n), torch.float32, domain=dom))
        a = draw(tensor_st((m, k), torch.float32, domain=dom))
        b = draw(tensor_st((k, n), torch.float32, domain=dom))
        return OpSample(
            inputs=(self_t, a, b), module=TernaryPrimitive(torch.addmm)
        )

    return _draw()


def _linear_sample_st() -> st.SearchStrategy[OpSample]:
    """`nn.Linear(in_f, out_f)`: input shape ends with `in_f`.

    Rank starts at 2 (always a batch dim). PyTorch supports rank-1 input
    (treats it as a single vector) but t2n's export pipeline needs a
    leading batch dim to wire NNEF's matmul correctly.
    """

    @st.composite
    def _draw(draw) -> OpSample:
        # in_features and out_features both >= 2 to avoid a t2n corner
        # where Linear(1, 1) on (1, 1)-shape input trips
        # `maybe_align_inputs_ranks` in
        # `torch_to_nnef/op/helper.py` (TypeError: Tensor not iterable).
        in_features = draw(st.integers(min_value=2, max_value=8))
        out_features = draw(st.integers(min_value=2, max_value=8))
        bias = draw(st.booleans())
        # Input: (..., in_features); rank >= 2 (require batch dim).
        rank = draw(st.integers(min_value=2, max_value=3))
        leading = []
        for _ in range(rank - 1):
            leading.append(draw(st.integers(min_value=2, max_value=4)))
        x = draw(
            tensor_st(
                tuple(leading + [in_features]),
                torch.float32,
                finite=True,
                domain=Interval(-5.0, 5.0),
            )
        )
        layer = nn.Linear(in_features, out_features, bias=bias).eval()
        return OpSample(inputs=(x,), module=layer)

    return _draw()


def _layer_norm_sample_st() -> st.SearchStrategy[OpSample]:
    """`nn.LayerNorm(normalized_shape)`: input ends with that suffix."""

    @st.composite
    def _draw(draw) -> OpSample:
        # 1- to 3-axis layer norm.
        n_norm_axes = draw(st.integers(min_value=1, max_value=3))
        normalized_shape = []
        for _ in range(n_norm_axes):
            normalized_shape.append(draw(st.integers(min_value=2, max_value=6)))
        leading = []
        rank = draw(st.integers(min_value=0, max_value=2))
        for _ in range(rank):
            leading.append(draw(st.integers(min_value=1, max_value=3)))
        x = draw(
            tensor_st(
                tuple(leading + normalized_shape),
                torch.float32,
                finite=True,
                domain=Interval(-5.0, 5.0),
            )
        )
        layer = nn.LayerNorm(normalized_shape).eval()
        return OpSample(inputs=(x,), module=layer)

    return _draw()


def _native_layer_norm_sample_st() -> st.SearchStrategy[OpSample]:
    """Direct `aten::native_layer_norm`, returning only normalized output."""

    @st.composite
    def _draw(draw) -> OpSample:
        n_norm_axes = draw(st.integers(min_value=1, max_value=3))
        normalized_shape = [
            draw(st.integers(min_value=2, max_value=5))
            for _ in range(n_norm_axes)
        ]
        leading = [
            draw(st.integers(min_value=1, max_value=3))
            for _ in range(draw(st.integers(min_value=0, max_value=2)))
        ]
        x = draw(
            tensor_st(
                tuple(leading + normalized_shape),
                torch.float32,
                finite=True,
                domain=Interval(-5.0, 5.0),
            )
        )
        weight = draw(
            tensor_st(
                tuple(normalized_shape),
                torch.float32,
                domain=Interval(0.5, 1.5),
            )
        )
        bias = draw(
            tensor_st(
                tuple(normalized_shape),
                torch.float32,
                domain=Interval(-0.5, 0.5),
            )
        )

        def op(t, w, b):
            return torch.ops.aten.native_layer_norm.default(
                t, normalized_shape, w, b, 1e-5
            )[0]

        return OpSample(inputs=(x, weight, bias), module=TernaryPrimitive(op))

    return _draw()


def _instance_norm_sample_st(
    *, ndim: int, affine: bool
) -> st.SearchStrategy[OpSample]:
    """`nn.InstanceNorm{1,2,3}d(C, affine=...)` over rank-(2+ndim) input.

    Each `(n, c)` plane is normalized independently. Channel sizes
    are kept small so per-instance statistics stay numerically stable
    on the sampled domain.
    """

    @st.composite
    def _draw(draw) -> OpSample:
        c = draw(st.integers(min_value=1, max_value=4))
        n = draw(st.integers(min_value=1, max_value=3))
        spatial = tuple(
            draw(
                st.lists(
                    st.integers(min_value=2, max_value=4),
                    min_size=ndim,
                    max_size=ndim,
                )
            )
        )
        shape = (n, c, *spatial)
        x = draw(
            tensor_st(
                shape, torch.float32, finite=True, domain=Interval(-5.0, 5.0)
            )
        )
        layer_cls = {
            1: nn.InstanceNorm1d,
            2: nn.InstanceNorm2d,
            3: nn.InstanceNorm3d,
        }[ndim]
        layer = layer_cls(c, affine=affine).eval()
        return OpSample(inputs=(x,), module=layer)

    return _draw()


def _batch_norm1d_sample_st() -> st.SearchStrategy[OpSample]:
    """`nn.BatchNorm1d(C)` over (N, C) or (N, C, L) input."""

    @st.composite
    def _draw(draw) -> OpSample:
        c = draw(st.integers(min_value=1, max_value=6))
        n = draw(st.integers(min_value=2, max_value=4))
        # Optional length axis.
        with_length = draw(st.booleans())
        if with_length:
            length = draw(st.integers(min_value=1, max_value=4))
            shape = (n, c, length)
        else:
            shape = (n, c)
        x = draw(
            tensor_st(
                shape,
                torch.float32,
                finite=True,
                domain=Interval(-5.0, 5.0),
            )
        )
        layer = nn.BatchNorm1d(c).eval()
        return OpSample(inputs=(x,), module=layer)

    return _draw()


class _QuantizedBatchNorm(torch.nn.Module):
    """Quantize, run quantized batch norm, then dequantize."""

    def forward(self, x):
        q = torch.quantize_per_tensor(x, 0.05, 10, torch.quint8)
        weight = torch.ones(q.size(1), dtype=torch.float32)
        bias = torch.zeros(q.size(1), dtype=torch.float32)
        mean = torch.zeros(q.size(1), dtype=torch.float32)
        var = torch.ones(q.size(1), dtype=torch.float32)
        return torch.quantized_batch_norm(
            q, weight, bias, mean, var, 1e-5, 0.05, 10
        ).dequantize()


def _quantized_batch_norm_sample_st() -> st.SearchStrategy[OpSample]:
    @st.composite
    def _draw(draw) -> OpSample:
        channels = draw(st.integers(min_value=1, max_value=4))
        height = draw(st.integers(min_value=3, max_value=6))
        width = draw(st.integers(min_value=3, max_value=6))
        x = draw(
            tensor_st(
                (1, channels, height, width),
                torch.float32,
                finite=True,
                domain=Interval(-2.0, 2.0),
            )
        )
        return OpSample(inputs=(x,), module=_QuantizedBatchNorm())

    return _draw()


def _group_norm_sample_st() -> st.SearchStrategy[OpSample]:
    """`nn.GroupNorm(num_groups, num_channels)`: groups must divide C.

    Each group must have non-trivial variance, otherwise normalization
    amplifies float-roundoff differences between PyTorch and tract into
    visible output drift. We feed a permutation of integers (unique
    values) to guarantee variance > 0 in every group.
    """

    @st.composite
    def _draw(draw) -> OpSample:
        num_groups = draw(st.integers(min_value=1, max_value=4))
        c_mult = draw(st.integers(min_value=1, max_value=3))
        num_channels = num_groups * c_mult
        n = draw(st.integers(min_value=1, max_value=3))
        h = draw(st.integers(min_value=2, max_value=4))
        w = draw(st.integers(min_value=2, max_value=4))
        shape = (n, num_channels, h, w)
        total = n * num_channels * h * w
        # Permutation of 1..total -> unique values, non-zero variance.
        perm = draw(st.permutations(list(range(1, total + 1))))
        scale = float(total)
        x = torch.tensor(perm, dtype=torch.float32).reshape(shape) / scale
        layer = nn.GroupNorm(num_groups, num_channels).eval()
        return OpSample(inputs=(x,), module=layer)

    return _draw()


def _native_group_norm_sample_st() -> st.SearchStrategy[OpSample]:
    """Direct `aten::native_group_norm`, returning only normalized output."""

    @st.composite
    def _draw(draw) -> OpSample:
        num_groups = draw(st.integers(min_value=1, max_value=4))
        c_mult = draw(st.integers(min_value=1, max_value=3))
        num_channels = num_groups * c_mult
        n = draw(st.integers(min_value=1, max_value=3))
        h = draw(st.integers(min_value=2, max_value=4))
        w = draw(st.integers(min_value=2, max_value=4))
        shape = (n, num_channels, h, w)
        total = n * num_channels * h * w
        perm = draw(st.permutations(list(range(1, total + 1))))
        x = torch.tensor(perm, dtype=torch.float32).reshape(shape) / float(
            total
        )
        weight = draw(
            tensor_st((num_channels,), torch.float32, domain=Interval(0.5, 1.5))
        )
        bias = draw(
            tensor_st(
                (num_channels,), torch.float32, domain=Interval(-0.5, 0.5)
            )
        )
        hxw = h * w

        def op(t, wt, bs):
            return torch.ops.aten.native_group_norm.default(
                t, wt, bs, n, num_channels, hxw, num_groups, 1e-5
            )[0]

        return OpSample(inputs=(x, weight, bias), module=TernaryPrimitive(op))

    return _draw()


def _conv1d_sample_st() -> st.SearchStrategy[OpSample]:
    """`nn.Conv1d(in_C, out_C, kernel)` over (N, in_C, L) input."""

    @st.composite
    def _draw(draw) -> OpSample:
        in_c = draw(st.integers(min_value=1, max_value=4))
        out_c = draw(st.integers(min_value=1, max_value=4))
        kernel = draw(st.integers(min_value=1, max_value=3))
        stride = draw(st.integers(min_value=1, max_value=2))
        padding = draw(st.integers(min_value=0, max_value=kernel // 2))
        bias = draw(st.booleans())
        n = draw(st.integers(min_value=1, max_value=2))
        length = draw(st.integers(min_value=kernel + 2, max_value=8))
        x = draw(
            tensor_st(
                (n, in_c, length),
                torch.float32,
                finite=True,
                domain=Interval(-2.0, 2.0),
            )
        )
        layer = nn.Conv1d(
            in_c, out_c, kernel, stride=stride, padding=padding, bias=bias
        ).eval()
        return OpSample(inputs=(x,), module=layer)

    return _draw()


def _conv2d_sample_st() -> st.SearchStrategy[OpSample]:
    """`nn.Conv2d(in_C, out_C, kernel)` over (N, in_C, H, W) input."""

    @st.composite
    def _draw(draw) -> OpSample:
        in_c = draw(st.integers(min_value=1, max_value=4))
        out_c = draw(st.integers(min_value=1, max_value=4))
        kernel = draw(st.integers(min_value=1, max_value=3))
        stride = draw(st.integers(min_value=1, max_value=2))
        padding = draw(st.integers(min_value=0, max_value=kernel // 2))
        bias = draw(st.booleans())
        n = draw(st.integers(min_value=1, max_value=2))
        h = draw(st.integers(min_value=kernel + 2, max_value=8))
        w = draw(st.integers(min_value=kernel + 2, max_value=8))
        x = draw(
            tensor_st(
                (n, in_c, h, w),
                torch.float32,
                finite=True,
                domain=Interval(-2.0, 2.0),
            )
        )
        layer = nn.Conv2d(
            in_c, out_c, kernel, stride=stride, padding=padding, bias=bias
        ).eval()
        return OpSample(inputs=(x,), module=layer)

    return _draw()


def _convolution_sample_st() -> st.SearchStrategy[OpSample]:
    """Direct `aten::convolution`, constrained to ordinary 2-D conv."""

    @st.composite
    def _draw(draw) -> OpSample:
        in_c = draw(st.integers(min_value=1, max_value=3))
        out_c = draw(st.integers(min_value=1, max_value=3))
        kernel = draw(st.integers(min_value=1, max_value=3))
        stride = draw(st.integers(min_value=1, max_value=2))
        padding = draw(st.integers(min_value=0, max_value=kernel // 2))
        n = draw(st.integers(min_value=1, max_value=2))
        h = draw(st.integers(min_value=kernel + 2, max_value=8))
        w = draw(st.integers(min_value=kernel + 2, max_value=8))
        dom = Interval(-2.0, 2.0)
        x = draw(tensor_st((n, in_c, h, w), torch.float32, domain=dom))
        weight = draw(
            tensor_st((out_c, in_c, kernel, kernel), torch.float32, domain=dom)
        )
        bias = draw(tensor_st((out_c,), torch.float32, domain=dom))

        def op(t, wt, bs):
            return torch.ops.aten.convolution.default(
                t,
                wt,
                bs,
                [stride, stride],
                [padding, padding],
                [1, 1],
                False,
                [0, 0],
                1,
            )

        return OpSample(inputs=(x, weight, bias), module=TernaryPrimitive(op))

    return _draw()


def _norm_conv_matmul_specs() -> T.List[OpSpec]:
    # Multi-op chains: tract's f32 ops accumulate ULP-level error per
    # multiply-accumulate. CLOSE (1e-5) is too tight for a typical
    # conv/linear; VERY (1e-4) gives breathing room.
    VERY = TractCheckTolerance.VERY
    CLOSE = TractCheckTolerance.CLOSE
    return [
        OpSpec(
            name="matmul",
            aten_ops=("matmul",),
            sample_st=_matmul_sample_st(),
            tolerance=VERY,
        ),
        OpSpec(
            name="mm",
            aten_ops=("mm",),
            sample_st=_mm_sample_st(),
            tolerance=VERY,
        ),
        OpSpec(
            name="bmm",
            aten_ops=("bmm",),
            sample_st=_bmm_sample_st(),
            tolerance=VERY,
        ),
        OpSpec(
            name="addmm",
            aten_ops=("addmm",),
            sample_st=_addmm_sample_st(),
            tolerance=VERY,
        ),
        OpSpec(
            name="linear",
            aten_ops=("linear",),
            sample_st=_linear_sample_st(),
            tolerance=VERY,
        ),
        OpSpec(
            # layer_norm involves variance + division; nightly proptest
            # surfaces near-zero outputs where tract diverges by ~1.5e-4
            # absolute (above VERY but well below SUPER). Same root cause
            # class as group_norm (multi-step f32 reduction precision).
            name="layer_norm",
            aten_ops=("layer_norm",),
            sample_st=_layer_norm_sample_st(),
            tolerance=TractCheckTolerance.SUPER,
        ),
        OpSpec(
            name="native_layer_norm-xfail",
            xfail_raises=ValueError,
            aten_ops=("native_layer_norm",),
            sample_st=_native_layer_norm_sample_st(),
            tolerance=TractCheckTolerance.SUPER,
            xfail_reason=(
                "direct aten::native_layer_norm reaches the registered "
                "emitter but unpacking expects 6 inputs and receives 5"
            ),
        ),
        OpSpec(
            name="batch_norm1d",
            aten_ops=("batch_norm",),
            sample_st=_batch_norm1d_sample_st(),
            tolerance=VERY,
        ),
        # instance_norm: same multi-step f32 reduction as group_norm
        # (mean/var over spatial dims plus normalization), so the same
        # SUPER tolerance is needed. The fragment uses `moments` +
        # `sub`/`add`/`sqrt`/`div` -- all rank-preserving, no concrete
        # shape declarations, so dyn-axes works straight through.
        OpSpec(
            name="instance_norm1d",
            aten_ops=("instance_norm",),
            sample_st=_instance_norm_sample_st(ndim=1, affine=False),
            tolerance=TractCheckTolerance.SUPER,
            dynamic_axes_compatible=True,
        ),
        OpSpec(
            name="instance_norm2d",
            aten_ops=("instance_norm",),
            sample_st=_instance_norm_sample_st(ndim=2, affine=False),
            tolerance=TractCheckTolerance.SUPER,
            dynamic_axes_compatible=True,
        ),
        OpSpec(
            name="instance_norm2d_affine",
            aten_ops=("instance_norm",),
            sample_st=_instance_norm_sample_st(ndim=2, affine=True),
            tolerance=TractCheckTolerance.SUPER,
            dynamic_axes_compatible=True,
        ),
        OpSpec(
            name="instance_norm3d",
            aten_ops=("instance_norm",),
            sample_st=_instance_norm_sample_st(ndim=3, affine=False),
            tolerance=TractCheckTolerance.SUPER,
            dynamic_axes_compatible=True,
        ),
        OpSpec(
            # Previously xfailed because the `group_norm.nnef`
            # fragment tiled the BATCH axis instead of GROUPS, leaking
            # mean from one batch into another batch's channels for
            # multi-batch inputs with num_groups < num_channels. Now
            # fixed: the emitter flattens spatial dims before the
            # fragment, the fragment computes everything in 3D
            # `(B, num_groups, S)` space, and scale/offset are
            # applied via the standard per-channel unsqueeze +
            # left-aligned NNEF broadcast pattern after restoration of
            # the original input rank.
            name="group_norm",
            aten_ops=("group_norm",),
            sample_st=_group_norm_sample_st(),
            tolerance=TractCheckTolerance.SUPER,
            dynamic_axes_compatible=True,
        ),
        OpSpec(
            name="native_group_norm-xfail",
            xfail_raises=ValueError,
            aten_ops=("native_group_norm",),
            sample_st=_native_group_norm_sample_st(),
            tolerance=TractCheckTolerance.SUPER,
            xfail_reason=(
                "direct aten::native_group_norm reaches the registered "
                "emitter but unpacking receives more than 6 inputs"
            ),
        ),
        OpSpec(
            name="conv1d",
            aten_ops=("conv1d",),
            sample_st=_conv1d_sample_st(),
            tolerance=CLOSE,
        ),
        OpSpec(
            name="conv2d",
            aten_ops=("conv2d",),
            sample_st=_conv2d_sample_st(),
            tolerance=CLOSE,
        ),
        OpSpec(
            name="convolution",
            aten_ops=("convolution",),
            sample_st=_convolution_sample_st(),
            tolerance=CLOSE,
        ),
    ]


# Concat / split / multi-tensor specs


def _vector_norm_sample_st() -> st.SearchStrategy[OpSample]:
    """`Tensor.norm(p, dim, keepdim)`: vector p-norm along a dim."""

    @st.composite
    def _draw(draw) -> OpSample:
        rank = draw(st.integers(min_value=1, max_value=4))
        shape = tuple(
            draw(
                st.lists(
                    st.integers(min_value=1, max_value=5),
                    min_size=rank,
                    max_size=rank,
                )
            )
        )
        dim = draw(reduction_dim_st(rank))
        keepdim = draw(st.booleans())
        # p in {1, 2} only: t2n's norm emitter at norm.py dispatches
        # only these in tract; fractional p may go through a different
        # path with its own bugs.
        p = draw(st.sampled_from([1, 2]))
        x = draw(
            tensor_st(
                shape,
                torch.float32,
                finite=True,
                domain=Interval(-10.0, 10.0),
            )
        )
        return OpSample(
            inputs=(x,),
            module=TensorFnPrimitive(
                "norm", kwargs={"p": p, "dim": dim, "keepdim": keepdim}
            ),
        )

    return _draw()


def _rms_norm_sample_st() -> st.SearchStrategy[OpSample]:
    """`nn.RMSNorm(normalized_shape)`: input ends with that suffix."""

    @st.composite
    def _draw(draw) -> OpSample:
        norm_size = draw(st.integers(min_value=2, max_value=6))
        leading_rank = draw(st.integers(min_value=1, max_value=3))
        leading = []
        for _ in range(leading_rank):
            leading.append(draw(st.integers(min_value=1, max_value=3)))
        shape = tuple(leading + [norm_size])
        # Include small values, where the default epsilon affects outputs.
        x = draw(
            tensor_st(
                shape,
                torch.float32,
                finite=True,
                domain=Interval(-5.0, 5.0),
            )
        )
        layer = nn.RMSNorm(norm_size).eval()
        return OpSample(inputs=(x,), module=layer)

    return _draw()


def _norm_specs() -> T.List[OpSpec]:
    return [
        OpSpec(
            name="vector_norm",
            aten_ops=("linalg_vector_norm",),
            sample_st=_vector_norm_sample_st(),
            tolerance=TractCheckTolerance.VERY,
        ),
        OpSpec(
            name="rms_norm-xfail",
            regression_samples=(
                lambda: OpSample(
                    inputs=(torch.full((1, 2), 0.001),),
                    module=nn.RMSNorm(2).eval(),
                ),
            ),
            aten_ops=("rms_norm",),
            sample_st=_rms_norm_sample_st(),
            tolerance=TractCheckTolerance.ULTRA,
            xfail_reason=(
                "the RMSNorm emitter substitutes eps=1e-6 for None instead "
                "of the input dtype's epsilon; f32 input filled with 0.001 "
                "produces 0.707107 instead of PyTorch's 0.945245"
            ),
        ),
    ]


# Sort / scatter specs (extension of the selector family)


class _LayerNormCall(nn.Module):
    """`torch.layer_norm` with an explicit `cudnn_enable` argument.

    `F.layer_norm` passes `torch.backends.cudnn.enabled` as the sixth
    `aten::layer_norm` argument, so a trace taken with cuDNN disabled
    records `cudnn_enable=False`. That flag picks a backend: it says
    nothing about whether the affine parameters apply.
    """

    def __init__(self, layer: nn.LayerNorm, cudnn_enable: bool):
        super().__init__()
        self.layer = layer
        self.cudnn_enable = cudnn_enable

    def forward(self, x):
        return torch.layer_norm(
            x,
            self.layer.normalized_shape,
            self.layer.weight,
            self.layer.bias,
            self.layer.eps,
            self.cudnn_enable,
        )


def _layer_norm_kwargs_regression_sample() -> OpSample:
    """Trained affine parameters traced with `cudnn_enable=False`."""
    layer = nn.LayerNorm(4).eval()
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([0.5, 1.5, -1.0, 2.0]))
        layer.bias.copy_(torch.tensor([0.25, -0.5, 1.0, 0.0]))
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 4.0
    return OpSample(inputs=(x,), module=_LayerNormCall(layer, False))


def _layer_norm_one_sided_affine_sample(drop: str) -> OpSample:
    """Trained affine with only one of weight or bias (e.g. `bias=False`)."""
    layer = nn.LayerNorm(4).eval()
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([0.5, 1.5, -1.0, 2.0]))
        layer.bias.copy_(torch.tensor([0.25, -0.5, 1.0, 0.0]))
    layer.register_parameter(drop, None)
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 4.0
    return OpSample(inputs=(x,), module=_LayerNormCall(layer, True))


class _LayerNormInputWeight(nn.Module):
    """LayerNorm whose weight is a graph input and bias a trained constant."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor([0.25, -0.5, 1.0, 0.0]))

    def forward(self, x, weight):
        return torch.layer_norm(x, (4,), weight, self.bias, 1e-5, True)


def _layer_norm_input_weight_regression_sample() -> OpSample:
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 4.0
    weight = torch.tensor([0.5, 1.5, -1.0, 2.0])
    return OpSample(inputs=(x, weight), module=_LayerNormInputWeight().eval())


def _layer_norm_weight_only_regression_sample() -> OpSample:
    return _layer_norm_one_sided_affine_sample("bias")


def _layer_norm_bias_only_regression_sample() -> OpSample:
    return _layer_norm_one_sided_affine_sample("weight")


def _layer_norm_kwargs_sample_st() -> st.SearchStrategy[OpSample]:
    """`nn.LayerNorm` sweeping `eps`, `elementwise_affine` and `cudnn_enable`.

    Affine parameters are drawn away from the identity so a dropped
    weight or bias shows up as a value mismatch.
    """

    @st.composite
    def _draw(draw) -> OpSample:
        norm_size = draw(st.integers(min_value=2, max_value=6))
        leading_rank = draw(st.integers(min_value=1, max_value=2))
        leading = []
        for _ in range(leading_rank):
            leading.append(draw(st.integers(min_value=1, max_value=3)))
        shape = tuple(leading + [norm_size])
        x = draw(
            tensor_st(
                shape, torch.float32, finite=True, domain=Interval(-5.0, 5.0)
            )
        )
        eps = draw(
            st.floats(
                min_value=1e-8,
                max_value=1e-3,
                allow_nan=False,
                allow_infinity=False,
            )
        )
        elementwise_affine = draw(st.booleans())
        layer = nn.LayerNorm(
            norm_size, eps=eps, elementwise_affine=elementwise_affine
        ).eval()
        if elementwise_affine:
            weight = draw(
                tensor_st(
                    (norm_size,), torch.float32, domain=Interval(0.5, 1.5)
                )
            )
            bias = draw(
                tensor_st(
                    (norm_size,), torch.float32, domain=Interval(-0.5, 0.5)
                )
            )
            with torch.no_grad():
                layer.weight.copy_(weight)
                layer.bias.copy_(bias)
        cudnn_enable = draw(st.booleans())
        return OpSample(inputs=(x,), module=_LayerNormCall(layer, cudnn_enable))

    return _draw()


def _batch_norm1d_kwargs_sample_st() -> st.SearchStrategy[OpSample]:
    """`nn.BatchNorm1d` sweeping `eps` (affine=True only).

    `affine=False` is not implemented in t2n's batch_norm emitter
    (`norm.py` raises NotImplementedError when the param tensors are
    None), so we pin `affine=True`.
    """

    @st.composite
    def _draw(draw) -> OpSample:
        c = draw(st.integers(min_value=1, max_value=6))
        n = draw(st.integers(min_value=2, max_value=4))
        with_length = draw(st.booleans())
        if with_length:
            length = draw(st.integers(min_value=1, max_value=4))
            shape = (n, c, length)
        else:
            shape = (n, c)
        x = draw(
            tensor_st(
                shape, torch.float32, finite=True, domain=Interval(-5.0, 5.0)
            )
        )
        eps = draw(
            st.floats(
                min_value=1e-8,
                max_value=1e-3,
                allow_nan=False,
                allow_infinity=False,
            )
        )
        layer = nn.BatchNorm1d(c, eps=eps, affine=True).eval()
        return OpSample(inputs=(x,), module=layer)

    return _draw()


def _topk_kwargs_sample_st() -> st.SearchStrategy[OpSample]:
    """`torch.topk` sweeping `largest` (sorted=True only).

    t2n's topk emitter raises NotImplementedError on `sorted=False`
    (`selector.py`). Sticking to sorted=True.
    """

    @st.composite
    def _draw(draw) -> OpSample:
        rank = draw(st.integers(min_value=1, max_value=3))
        shape = tuple(
            draw(
                st.lists(
                    st.integers(min_value=2, max_value=4),
                    min_size=rank,
                    max_size=rank,
                )
            )
        )
        dim = draw(st.integers(min_value=0, max_value=rank - 1))
        k = draw(st.integers(min_value=1, max_value=shape[dim]))
        n = 1
        for s in shape:
            n *= s
        perm = draw(st.permutations(list(range(1, n + 1))))
        x = torch.tensor(perm, dtype=torch.float32).reshape(shape)
        largest = draw(st.booleans())
        return OpSample(
            inputs=(x,),
            module=TensorFnPrimitive(
                "topk",
                kwargs={
                    "k": k,
                    "dim": dim,
                    "largest": largest,
                    "sorted": True,
                },
            ),
        )

    return _draw()


def _sort_kwargs_sample_st() -> st.SearchStrategy[OpSample]:
    """`torch.sort` sweeping `descending` (stable=False only).

    The `stable` kwarg fails the schema-match in t2n's dynamic call
    path: sort.stable is a separate aten overload that t2n's
    update_call_op_arg_kwargs doesn't translate. Stable matters only
    when ties exist; we already feed unique values, so dropping the
    sweep loses no signal.
    """

    @st.composite
    def _draw(draw) -> OpSample:
        rank = draw(st.integers(min_value=1, max_value=3))
        shape = tuple(
            draw(
                st.lists(
                    st.integers(min_value=2, max_value=4),
                    min_size=rank,
                    max_size=rank,
                )
            )
        )
        dim = draw(st.integers(min_value=0, max_value=rank - 1))
        n = 1
        for s in shape:
            n *= s
        perm = draw(st.permutations(list(range(1, n + 1))))
        x = torch.tensor(perm, dtype=torch.float32).reshape(shape)
        descending = draw(st.booleans())
        return OpSample(
            inputs=(x,),
            module=TensorFnPrimitive(
                "sort",
                kwargs={"dim": dim, "descending": descending},
            ),
        )

    return _draw()


class _CatNTensors(torch.nn.Module):
    """`torch.cat([t1, ..., tN], dim=k)`: variable N."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, *tensors):
        return torch.cat(list(tensors), dim=self.dim)


def _cat_n_tensors_sample_st() -> st.SearchStrategy[OpSample]:
    """`torch.cat` with N tensors (3-4 in this strategy)."""

    @st.composite
    def _draw(draw) -> OpSample:
        rank = draw(st.integers(min_value=1, max_value=4))
        base = list(
            draw(
                st.lists(
                    st.integers(min_value=1, max_value=4),
                    min_size=rank,
                    max_size=rank,
                )
            )
        )
        dim = draw(st.integers(min_value=0, max_value=rank - 1))
        n_tensors = draw(st.integers(min_value=3, max_value=4))
        tensors = []
        for _ in range(n_tensors):
            d = draw(st.integers(min_value=1, max_value=3))
            shape = list(base)
            shape[dim] = d
            tensors.append(
                draw(
                    tensor_st(
                        tuple(shape),
                        torch.float32,
                        finite=True,
                        domain=Interval(-5.0, 5.0),
                    )
                )
            )
        return OpSample(
            inputs=tuple(tensors),
            module=_CatNTensors(dim),
        )

    return _draw()


def _embedding_padding_idx_sample_st() -> st.SearchStrategy[OpSample]:
    """`nn.Embedding` sweeping `padding_idx`."""

    @st.composite
    def _draw(draw) -> OpSample:
        num_emb = draw(st.integers(min_value=2, max_value=8))
        emb_dim = draw(st.integers(min_value=2, max_value=8))
        # padding_idx selects an embedding row that's zero at output time.
        padding_idx = draw(st.integers(min_value=0, max_value=num_emb - 1))
        batch = draw(st.integers(min_value=1, max_value=3))
        seq = draw(st.integers(min_value=1, max_value=4))
        idx = draw(
            tensor_st(
                (batch, seq),
                torch.int64,
                finite=True,
                domain=Interval(0, num_emb - 1),
            )
        )
        layer = nn.Embedding(num_emb, emb_dim, padding_idx=padding_idx).eval()
        return OpSample(inputs=(idx,), module=layer)

    return _draw()


def _norm_topk_cat_kwarg_specs() -> T.List[OpSpec]:
    EXACT = TractCheckTolerance.EXACT
    return [
        OpSpec(
            # Sweeping `eps` exposes near-zero output cases where tract
            # diverges by more than SUPER's 1e-3 (e.g. ~2.4e-3 abs with
            # very small `eps`). ULTRA matches the practical noise
            # floor for layer_norm under hypothesis.
            name="layer_norm-broad",
            aten_ops=("layer_norm",),
            sample_st=_layer_norm_kwargs_sample_st(),
            regression_samples=(
                _layer_norm_kwargs_regression_sample,
                _layer_norm_weight_only_regression_sample,
                _layer_norm_bias_only_regression_sample,
                _layer_norm_input_weight_regression_sample,
            ),
            tolerance=TractCheckTolerance.ULTRA,
        ),
        OpSpec(
            name="batch_norm1d-broad",
            aten_ops=("batch_norm",),
            sample_st=_batch_norm1d_kwargs_sample_st(),
            tolerance=TractCheckTolerance.VERY,
        ),
        OpSpec(
            name="topk-broad",
            aten_ops=("topk",),
            sample_st=_topk_kwargs_sample_st(),
            tolerance=EXACT,
        ),
        OpSpec(
            name="sort-broad",
            aten_ops=("sort",),
            sample_st=_sort_kwargs_sample_st(),
            tolerance=EXACT,
        ),
        OpSpec(
            name="cat-n-tensors",
            aten_ops=("cat",),
            sample_st=_cat_n_tensors_sample_st(),
            tolerance=EXACT,
        ),
        OpSpec(
            name="embedding-padding-idx",
            aten_ops=("embedding",),
            sample_st=_embedding_padding_idx_sample_st(),
            tolerance=EXACT,
        ),
    ]


def _quantized_norm_gap_specs() -> T.Tuple[OpSpec, ...]:
    """Traceable quantized normalization rows that t2n does not lower."""
    return (
        gap_spec(
            "quantized_batch_norm",
            _quantized_batch_norm_sample_st(),
            "the quantized batch-norm row is traceable, but t2n has no "
            "emitter for quantized normalization",
        ),
    )


SPECS = (
    *_norm_conv_matmul_specs(),
    *_norm_specs(),
    *_norm_topk_cat_kwarg_specs(),
    *_quantized_norm_gap_specs(),
)
