"""Multi-size dynamic-axis soundness tests.

Each model is exported ONCE with a symbolic axis (traced at one size), then the
SAME graph is run through tract at several concrete sizes. This is what catches
a wrongly-baked dynamic axis: a mis-classified axis is correct at the traced
size but wrong at a different size, which a single-size ``check_io`` cannot
detect. These guard the per-axis dynamic-shape tracking
(``torch_to_nnef.torch_graph.dynamic_axes``).
"""

import tarfile
import tempfile
from pathlib import Path

import pytest
import torch
from torch import nn

from torch_to_nnef import export_model_to_nnef
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.inference_target.tract import TractCheckTolerance, build_io

from .utils import TRACT_INFERENCES_TO_TESTS_APPROX


def _skip_below_dynamic_split_tract():
    if TRACT_INFERENCES_TO_TESTS_APPROX[0].version < "0.21.8":
        pytest.skip("dynamic split sizes need tract >= 0.21.8")


def _assert_dynamic_correct(model, make_input, dynamic_axes, sizes):
    """Export once (symbolic) then assert tract matches torch at each size.

    Returns the exported `graph.nnef` text for structural assertions.
    """
    model = model.eval()
    base = TRACT_INFERENCES_TO_TESTS_APPROX[0]
    if base.version <= "0.21.5":
        pytest.skip("dynamic slice/shape needs tract > 0.21.5")
    target = TractNNEF(
        version=base.version, check_io=False, dynamic_axes=dynamic_axes
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmpd = Path(tmp)
        first = make_input(sizes[0])
        in_names, out_names = build_io(
            model, first, tmpd / "i0.npz", tmpd / "o0.npz"
        )
        nnef = tmpd / "model.nnef.tgz"
        export_model_to_nnef(
            model=model,
            args=first,
            file_path_export=nnef,
            inference_target=target,
            input_names=in_names,
            output_names=out_names,
        )
        for k, size in enumerate(sizes):
            inp = make_input(size)
            ipath, opath = tmpd / f"i{k}.npz", tmpd / f"o{k}.npz"
            build_io(model, inp, ipath, opath, in_names, out_names)
            target.tract_cli.assert_io(
                nnef,
                ipath,
                opath,
                check_tolerance=TractCheckTolerance.APPROXIMATE,
            )
        with tarfile.open(nnef) as archive:
            return archive.extractfile("graph.nnef").read().decode()


class StaticAxisSplit(nn.Module):
    """`x.shape[-1] // 2` split on a static last axis; axis 1 is dynamic."""

    def forward(self, x):  # (B, S, F): S dynamic, F static
        f = x.shape[-1]
        half = f // 2
        a, b = torch.split(x, [half, f - half], dim=-1)
        return a + b


def test_split_on_static_axis_under_dynamic():
    _assert_dynamic_correct(
        StaticAxisSplit(),
        lambda s: torch.rand(1, s, 8),
        {"input_0": {1: "S"}},
        sizes=[12, 20, 5],
    )


class ReshapeSizeDerived(nn.Module):
    """Reshape whose dims are size-derived from a dynamic axis traced as 1."""

    def forward(self, x):  # (B, T, C): B dynamic (traced B=1)
        b, t, c = x.shape
        return x.reshape(b, t * c)


def test_reshape_size_derived_batch_one():
    _assert_dynamic_correct(
        ReshapeSizeDerived(),
        lambda b: torch.rand(b, 4, 3),
        {"input_0": {0: "B"}},
        sizes=[1, 3, 2],
    )


class TransposeThenConvReshape(nn.Module):
    """transpose moves the dynamic axis; a later conv width stays symbolic.

    Mirrors issue #18: `-1` in the reshape must resolve dynamically, which
    requires the transpose rule to move the dynamic axis correctly.
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 10, 3)
        self.linear = nn.Linear(80, 10)

    def forward(self, x):  # (B, S, 10): S dynamic
        x = x.transpose(1, 2).unsqueeze(1)
        x = self.conv(x)
        b, width = x.shape[0], x.shape[3]
        x = x.transpose(1, 3).reshape([b, width, -1])
        return self.linear(x)


def test_transpose_then_conv_reshape():
    _assert_dynamic_correct(
        TransposeThenConvReshape(),
        lambda s: torch.rand(1, s, 10),
        {"input_0": {1: "S"}},
        sizes=[1000, 1500],
    )


class TwoLayerAttention(nn.Module):
    """Two self-attention layers (view->transpose->matmul) over a dynamic seq.

    Exercises the matmul/bmm + transpose + view(literal-head-dims) rules across
    layers: `head_dim` (a literal reshape dim) must stay static so per-head
    reshapes fold, while the sequence axis stays symbolic.
    """

    def __init__(self, d=16, h=2):
        super().__init__()
        self.h, self.hd = h, d // h
        self.blocks = nn.ModuleList(
            nn.ModuleDict({k: nn.Linear(d, d) for k in "qkvo"})
            for _ in range(2)
        )

    def _attn(self, x, blk):
        b, s, _ = x.shape

        def heads(t):
            return t.view(b, s, self.h, self.hd).transpose(1, 2)

        q, k, v = heads(blk["q"](x)), heads(blk["k"](x)), heads(blk["v"](x))
        scores = (q @ k.transpose(-1, -2)) / (self.hd**0.5)
        out = scores.softmax(-1) @ v
        out = out.transpose(1, 2).reshape(b, s, self.h * self.hd)
        return blk["o"](out)

    def forward(self, x):  # (B, S, d): S dynamic
        for blk in self.blocks:
            x = x + self._attn(x, blk)
        return x


def test_two_layer_attention_dynamic_seq():
    _assert_dynamic_correct(
        TwoLayerAttention(),
        lambda s: torch.rand(1, s, 16),
        {"input_0": {1: "S"}},
        sizes=[8, 16, 4],
    )


class ReusedStaticSize(nn.Module):
    """A static size is used in tensor arithmetic before a mixed reshape."""

    def forward(self, x):
        batch, seq, features = x.shape
        flat = x.reshape(batch * seq, features)
        return flat.reshape(seq, batch, features)


def test_static_size_reused_in_dynamic_reshape():
    _assert_dynamic_correct(
        ReusedStaticSize(),
        lambda s: torch.rand(4, s, 8),
        {"input_0": {1: "S"}},
        sizes=[16, 7, 1],
    )


class DynamicMultiheadAttention(nn.Module):
    """PyTorch MHA reuses its static batch size in the output reshape."""

    def __init__(self, heads, causal):
        super().__init__()
        self.heads = heads
        self.causal = causal
        self.attention = nn.MultiheadAttention(64, heads)

    def forward(self, query, key, value):
        q, k, v = (x.transpose(0, 1) for x in (query, key, value))
        mask = None
        if self.causal:
            mask = torch.triu(
                torch.ones(
                    (query.shape[0] * self.heads, q.shape[0], k.shape[0]),
                    dtype=torch.bool,
                    device=query.device,
                ),
                diagonal=1,
            )
        output, _ = self.attention(q, k, v, attn_mask=mask, need_weights=False)
        return output.transpose(0, 1)


@pytest.mark.skipif(
    not hasattr(torch.nn.functional, "scaled_dot_product_attention"),
    reason="MHA's SDPA path requires PyTorch >= 2.0",
)
@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize("causal", [False, True])
def test_multihead_attention_dynamic_sequence(heads, causal):
    _assert_dynamic_correct(
        DynamicMultiheadAttention(heads, causal),
        lambda s: tuple(torch.rand(4, s, 64) for _ in range(3)),
        {f"input_{i}": {1: "S"} for i in range(3)},
        sizes=[16, 7, 1],
    )


class SelectFromEnd(nn.Module):
    """`x[:, index]` with a negative index on the dynamic axis."""

    def __init__(self, index):
        super().__init__()
        self.index = index

    def forward(self, x):  # (B, S, C): S dynamic
        return x[:, self.index] * 2.0


@pytest.mark.parametrize("index", [-1, -2])
def test_select_negative_index_on_dynamic_axis(index):
    _assert_dynamic_correct(
        SelectFromEnd(index),
        lambda s: torch.rand(1, s, 8),
        {"input_0": {1: "S"}},
        sizes=[2, 7, 3],
    )


class TypedArange(nn.Module):
    """`arange` of a requested dtype over a dynamic length, used unconverted."""

    def forward(self, x):  # (S,), S dynamic
        return x - torch.arange(x.shape[0], dtype=x.dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int32])
def test_arange_keeps_requested_dtype(dtype):
    _assert_dynamic_correct(
        TypedArange(),
        lambda s: (torch.rand(s) * 100).to(dtype),
        {"input_0": {0: "S"}},
        sizes=[12, 20, 5],
    )


class SplitShapeSizes(nn.Module):
    """Split sizes derived from a dynamic axis, with empty sections."""

    def __init__(self, axis, sections):
        super().__init__()
        self.axis = axis
        self.sections = sections

    def forward(self, x):
        length = x.shape[self.axis]
        if self.sections == "empty":
            sizes = [0, 1, length - 1, 0]
        else:
            part = length // self.sections
            sizes = [part] * (self.sections - 1)
            sizes.append(length - part * (self.sections - 1))
        return torch.split(x, sizes, dim=self.axis)


@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.bool])
def test_split_empty_sections_on_dynamic_axis(axis, dtype):
    _skip_below_dynamic_split_tract()

    def make_input(length):
        shape = (length, 3) if axis == 0 else (3, length)
        x = torch.arange(3 * length).reshape(shape)
        if dtype == torch.bool:
            return x % 2 == 0
        return (x + 2**40 if dtype == torch.int64 else x).to(dtype)

    _assert_dynamic_correct(
        SplitShapeSizes(axis, "empty"),
        make_input,
        {"input_0": {axis % 2: "S"}},
        sizes=[5, 1, 2, 8],
    )


@pytest.mark.parametrize("sections", [2, 3])
def test_split_remainder_on_dynamic_axis(sections):
    _skip_below_dynamic_split_tract()
    _assert_dynamic_correct(
        SplitShapeSizes(1, sections),
        lambda s: torch.rand(2, s, 4),
        {"input_0": {1: "S"}},
        sizes=[7, 3, 16, 11],
    )


class WhereShapeScalar(nn.Module):
    """`where` mixing an int64 tensor with a dynamic size scalar."""

    def forward(self, x):  # (S,), S dynamic
        return torch.where(x > 0, x, x.shape[0])


def test_where_with_dynamic_size_scalar():
    _assert_dynamic_correct(
        WhereShapeScalar(),
        lambda s: torch.arange(s) - s // 2,
        {"input_0": {0: "S"}},
        sizes=[6, 3, 11],
    )


class WhereLiteralScalar(nn.Module):
    def forward(self, x):  # (S,), S dynamic
        return torch.where(x > 0, x, 3)


class WhereReducedScalar(nn.Module):
    def forward(self, x):  # (S,), S dynamic
        return torch.where(x > 0, x, x.max())


class WhereArithmeticLiteral(nn.Module):
    def __init__(self, branch):
        super().__init__()
        self.branch = branch

    def forward(self, x):  # (S,), S dynamic
        return torch.where(x > 0, self.branch(x), -1)


@pytest.mark.parametrize(
    "model",
    [
        WhereLiteralScalar(),
        WhereReducedScalar(),
        WhereArithmeticLiteral(lambda x: x * 2),
        WhereArithmeticLiteral(lambda x: x - 1),
        WhereArithmeticLiteral(lambda x: torch.arange(x.shape[0]) * 2),
        WhereArithmeticLiteral(lambda x: x * 2 + x.shape[0]),
    ],
    ids=[
        "literal",
        "reduced",
        "mul_literal",
        "sub_literal",
        "arange_mul",
        "mul_plus_size",
    ],
)
def test_where_int64_branches_cast(model):
    """Tract may type any i64 branch as TDim: every i64 branch is cast."""
    graph = _assert_dynamic_correct(
        model,
        lambda s: torch.arange(s) - s // 2,
        {"input_0": {0: "S"}},
        sizes=[6, 3, 9],
    )
    assert graph.count("tract_core_cast") >= 2


class WhereArangeSizeScalar(nn.Module):
    def forward(self, x):  # (S,), S dynamic
        positions = torch.arange(x.shape[0])
        return torch.where(positions > 1, positions, x.shape[0])


def test_where_fed_by_arange_keeps_size_branch_uncast():
    """Casting the size branch makes Tract 0.23 return the arange branch.

    Tract then rejects the select (`I64 vs TDim`) instead of silently
    returning wrong values.
    """
    base = TRACT_INFERENCES_TO_TESTS_APPROX[0]
    target = TractNNEF(
        version=base.version,
        check_io=False,
        dynamic_axes={"input_0": {0: "S"}},
    )
    with tempfile.TemporaryDirectory() as tmp:
        nnef = Path(tmp) / "model.nnef.tgz"
        export_model_to_nnef(
            model=WhereArangeSizeScalar().eval(),
            args=(torch.zeros(6, dtype=torch.long),),
            file_path_export=nnef,
            inference_target=target,
            input_names=["input_0"],
            output_names=["output_0"],
        )
        with tarfile.open(nnef) as archive:
            graph = archive.extractfile("graph.nnef").read().decode()
    assert "tract_core_cast" not in graph


class WhereArangeLengthMask(nn.Module):
    def forward(self, x):  # (S,), S dynamic
        return torch.where(torch.arange(x.shape[0]) < x, x, x.shape[0] - 1)


def test_where_arange_against_tensor_casts_size_branch():
    """`arange` compared with a tensor is fine: the size branch is cast."""
    graph = _assert_dynamic_correct(
        WhereArangeLengthMask(),
        lambda s: torch.arange(s) - s // 2,
        {"input_0": {0: "S"}},
        sizes=[6, 3, 11],
    )
    assert "tract_core_cast" in graph


class PaddingAttention(nn.Module):
    """SDPA with a key-padding mask carrying a singleton query axis."""

    def forward(self, query, key, value, mask):
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask
        )


@pytest.mark.skipif(
    not hasattr(torch.nn.functional, "scaled_dot_product_attention"),
    reason="SDPA requires PyTorch >= 2.0",
)
@pytest.mark.parametrize(
    "mask_query,mask_axes,sizes",
    [
        # Key-padding mask: singleton query axis tiled by the query length.
        (lambda t: 1, {3: "T"}, [5, 2, 9]),
        # Full mask traced at length 1: its query axis is dynamic, so the
        # tile factor is `query / mask_query`, not the query length alone.
        (lambda t: t, {2: "T", 3: "T"}, [1, 5, 3]),
    ],
    ids=["key_padding", "full_mask_traced_at_1"],
)
def test_attention_mask_query_broadcast_dynamic_sequence(
    mask_query, mask_axes, sizes
):
    _assert_dynamic_correct(
        PaddingAttention(),
        lambda t: (
            *(torch.randn(2, 2, t, 4) for _ in range(3)),
            torch.randn(2, 2, mask_query(t), t),
        ),
        {
            "input_0": {2: "T"},
            "input_1": {2: "T"},
            "input_2": {2: "T"},
            "input_3": mask_axes,
        },
        sizes=sizes,
    )


class StaticQueryZerosMask(nn.Module):
    """A mask built from mixed static and dynamic sizes, as in HF models."""

    def forward(self, query, key, value):
        mask = torch.zeros(1, 1, query.shape[2], key.shape[2])
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask
        )


@pytest.mark.skipif(
    not hasattr(torch.nn.functional, "scaled_dot_product_attention"),
    reason="SDPA requires PyTorch >= 2.0",
)
def test_attention_factory_mask_with_static_query():
    _assert_dynamic_correct(
        StaticQueryZerosMask(),
        lambda t: (
            torch.randn(1, 2, 3, 4),
            torch.randn(1, 2, t, 4),
            torch.randn(1, 2, t, 4),
        ),
        {"input_1": {2: "T"}, "input_2": {2: "T"}},
        sizes=[5, 2, 9],
    )


class SliceAssignedFactoryMask(nn.Module):
    """A factory mask written through a slice before SDPA (HF pattern)."""

    def forward(self, query, key, value):
        mask = torch.full((query.shape[2], key.shape[2]), 0.0)
        mask[:, :1] = -1e4
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask
        )


@pytest.mark.skipif(
    not hasattr(torch.nn.functional, "scaled_dot_product_attention"),
    reason="SDPA requires PyTorch >= 2.0",
)
def test_attention_slice_assigned_factory_mask():
    _assert_dynamic_correct(
        SliceAssignedFactoryMask(),
        lambda t: (
            torch.randn(1, 2, 3, 4),
            torch.randn(1, 2, t, 4),
            torch.randn(1, 2, t, 4),
        ),
        {"input_1": {2: "T"}, "input_2": {2: "T"}},
        sizes=[5, 2, 9],
    )


class FillThroughDynamicView(nn.Module):
    def forward(self, x):  # (1, 2, S, 4), S dynamic
        mask = torch.zeros(3, x.shape[2]) + x.sum()
        mask[:, :1].fill_(3.0)
        return mask * 2.0


def test_fill_through_view_on_dynamic_axis():
    _assert_dynamic_correct(
        FillThroughDynamicView(),
        lambda s: torch.randn(1, 2, s, 4),
        {"input_0": {2: "S"}},
        sizes=[5, 2, 9],
    )


class WriteThroughViewOnDynamicAxis(nn.Module):
    """A write through a view of an axis whose runtime size differs."""

    def __init__(self, write):
        super().__init__()
        self.write = write

    def forward(self, x):  # (2, S), S dynamic
        return self.write(x)


def _factory_head_fill(x):
    mask = torch.full((x.shape[0], x.shape[1]), -1e4)
    mask[:, :2] = 0.0
    return mask + x


def _factory_middle_fill(x):
    mask = torch.zeros(x.shape[0], x.shape[1])
    mask[:, 1:3] = 7.0
    return mask + x


def _factory_last_column(x):
    mask = torch.zeros(x.shape[0], x.shape[1])
    mask[:, -1] = 1.0
    return mask * x


def _negative_slice_noop(x):
    buf = x * 1.0
    buf[:, -2:].relu_()
    return buf


def _negative_select_mul(x):
    buf = x * 1.0
    buf[:, -1].mul_(3.0)
    return buf


def _negative_select_copy(x):
    buf = x * 1.0
    buf[:, -2] = 5.0
    return buf


def _new_empty_fill(x):
    buf = x.new_empty(x.shape[1], 5).fill_(2.0)
    buf[:, 1:3] = 7.0
    return buf * x[0, :, None]


def _runtime_bound(x):
    buf = torch.ones(2, 16)
    buf[:, : x.shape[1]] += 1.0
    return buf + x.sum()


def _slice_scatter_default_start(x):
    return torch.slice_scatter(x, x[:, :2] * 0.0, 1, end=2)


def _slice_scatter_default_end(x):
    return torch.slice_scatter(x, x[:, 2:] * 0.0, 1, start=2)


def _negative_select_static_axis(x):
    buf = torch.cat([x, x * 2.0], 0)  # (4, S): axis 0 stays static
    buf[2, :].fill_(7.0)
    buf.add_(1.5)
    buf[-4, :].add_(x.mean())
    return buf


@pytest.mark.parametrize(
    "write",
    [
        _factory_head_fill,
        _factory_middle_fill,
        _factory_last_column,
        _negative_slice_noop,
        _negative_select_mul,
        _negative_select_copy,
        _new_empty_fill,
        _runtime_bound,
        _negative_select_static_axis,
        _slice_scatter_default_start,
        _slice_scatter_default_end,
    ],
    ids=[
        "factory_head_fill",
        "factory_middle_fill",
        "factory_last_column",
        "negative_slice_noop",
        "negative_select_mul",
        "negative_select_copy",
        "new_empty_fill",
        "runtime_bound",
        "negative_select_static_axis",
        "slice_scatter_default_start",
        "slice_scatter_default_end",
    ],
)
def test_write_through_view_on_dynamic_axis(write):
    """Bounds of a written view count from the runtime size of the axis."""
    torch_major = int(torch.__version__.split(".", 1)[0])
    default_bound = (_slice_scatter_default_start, _slice_scatter_default_end)
    if write in default_bound and torch_major < 2:
        pytest.skip("eager torch 1.x slice_scatter mishandles a None bound")
    _assert_dynamic_correct(
        WriteThroughViewOnDynamicAxis(write),
        lambda s: torch.randn(2, s),
        {"input_0": {1: "S"}},
        sizes=[4, 3, 7],
    )


def _rows_written_in_turn(x):
    buf = torch.stack([x, x * 2.0])
    head, tail = buf[0], buf[1]
    tail[:, 0] = 1.0
    head[:, 1] = 2.0
    return head, tail, buf


def _view_of_row_after_row_write(x):
    buf = x * 1.0
    row = buf[1]
    rest = row[2:]
    buf[1, :2] = 0.0
    rest.add_(1.0)
    return buf, row


@pytest.mark.parametrize(
    "write",
    [_rows_written_in_turn, _view_of_row_after_row_write],
    ids=["rows_written_in_turn", "view_of_row_after_row_write"],
)
def test_scatter_extents_add_up_on_dynamic_axis(write):
    """Scatter slabs rejoin a dynamic axis with extents Tract can add up."""
    if TRACT_INFERENCES_TO_TESTS_APPROX[0].version < "0.23.0":
        pytest.skip("Tract < 0.23 cannot simplify the clipped extents")
    _assert_dynamic_correct(
        WriteThroughViewOnDynamicAxis(write),
        lambda s: torch.randn(2, s),
        {"input_0": {1: "S"}},
        sizes=[4, 3, 7],
    )


def test_select_write_at_runtime_index_is_rejected():
    """A select write at a size-derived index fails loudly."""

    def write(x):
        buf = x * 1.0
        buf[:, x.shape[1] - 1] = 3.0
        return buf

    with pytest.raises(T2NErrorNotImplemented, match="computed at runtime"):
        _assert_dynamic_correct(
            WriteThroughViewOnDynamicAxis(write),
            lambda s: torch.randn(2, s),
            {"input_0": {1: "S"}},
            sizes=[4],
        )


class FactoryConsumer(nn.Module):
    """Ops reading the static extents of a mixed-size factory output."""

    def __init__(self, consume):
        super().__init__()
        self.consume = consume

    def forward(self, x):  # (2, S), S dynamic
        return self.consume(torch.ones(4, x.shape[1]), x)


@pytest.mark.parametrize(
    "consume",
    [
        lambda ones, x: ones.var(0) + x[0],
        lambda ones, x: ones.std(0) + x[0],
        lambda ones, x: torch.ones(4, 1).expand_as(ones) + x[0],
        lambda ones, x: ones.sum(0) + x[0],
    ],
    ids=["var", "std", "expand_as", "sum"],
)
def test_factory_keeps_static_extents(consume):
    _assert_dynamic_correct(
        FactoryConsumer(consume),
        lambda s: torch.randn(2, s),
        {"input_0": {1: "S"}},
        sizes=[6, 3, 11],
    )


class ShapeFactories(nn.Module):
    """`*_like` factories over dynamic and static output extents."""

    def __init__(self, stride):
        super().__init__()
        self.conv = nn.Conv1d(4, 8, 3, padding=1, stride=stride)

    def forward(self, x):
        y = self.conv(x)
        pooled = y.mean(-1)
        return (
            y + torch.ones_like(y),
            pooled + torch.zeros_like(pooled),
            x * torch.full_like(x, 2.0),
        )


@pytest.mark.parametrize("stride", [1, 2])
def test_like_factories_on_dynamic_axis(stride):
    graph = _assert_dynamic_correct(
        ShapeFactories(stride),
        lambda s: torch.randn(2, 4, s),
        {"input_0": {2: "S"}},
        sizes=[8, 1 if stride == 1 else 3, 17],
    )
    # `full_like(x)` only queries the dynamic time extent of `x`; its
    # static batch and channel extents become literal tile repeats.
    assert "input_0_shape_2 = slice(" in graph
    assert "input_0_shape_0 = slice(" not in graph
    assert "input_0_shape_1 = slice(" not in graph


class WideOnesLike(nn.Module):
    def forward(self, x):
        return x + torch.ones_like(x)


class WideOnesMixedSizes(nn.Module):
    def forward(self, x):
        return x + torch.ones(4, 512, x.shape[2])


@pytest.mark.parametrize(
    "model", [WideOnesLike(), WideOnesMixedSizes()], ids=["ones_like", "ones"]
)
def test_factory_constant_stays_one_element(model):
    """Static extents are tiled, not stored in the expanded constant."""
    _assert_dynamic_correct(
        model,
        lambda s: torch.randn(4, 512, s),
        {"input_0": {2: "S"}},
        sizes=[5, 2, 9],
    )
    target = TractNNEF(
        version=TRACT_INFERENCES_TO_TESTS_APPROX[0].version,
        check_io=False,
        dynamic_axes={"input_0": {2: "S"}},
    )
    with tempfile.TemporaryDirectory() as tmp:
        nnef = Path(tmp) / "model.nnef.tgz"
        export_model_to_nnef(
            model=model.eval(),
            args=(torch.randn(4, 512, 5),),
            file_path_export=nnef,
            inference_target=target,
            input_names=["input_0"],
            output_names=["output_0"],
        )
        with tarfile.open(nnef) as archive:
            sizes = {
                member.name: member.size
                for member in archive.getmembers()
                if member.name.endswith(".dat")
            }
    # A 4 x 512 float32 constant would weigh 8 KiB.
    assert sizes
    assert max(sizes.values()) < 1024, sizes


class _LayerNormOneSidedInput(nn.Module):
    """LayerNorm over a dynamic axis with one affine side fed as input."""

    def __init__(self, side: str):
        super().__init__()
        self.side = side

    def forward(self, x, param):
        size = x.shape[-1]
        if self.side == "weight":
            return torch.layer_norm(x, (size,), param, None, 1e-5, True)
        return torch.layer_norm(x, (size,), None, param, 1e-5, True)


@pytest.mark.parametrize("side", ["weight", "bias"])
def test_layer_norm_one_sided_input_on_dynamic_axis(side):
    """The synthesized identity must broadcast over the dynamic axis."""
    _assert_dynamic_correct(
        _LayerNormOneSidedInput(side),
        lambda s: (torch.randn(2, s), torch.randn(s) + 2),
        {"input_0": {1: "N"}, "input_1": {0: "N"}},
        [4, 7],
    )
