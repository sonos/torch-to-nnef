import pytest
import torch

from tests.utils import TRACT_INFERENCES_TO_TESTS_APPROX, check_model_io_test


class InPlaceCopyIntoZerosBuffer(torch.nn.Module):
    """In-place copy_ into a lazily created zeros buffer.

    This is the exact pattern of HF transformers linear-attention caches
    (`LinearAttentionLayer.lazy_initialization` + `update_conv_state` /
    `update_recurrent_state`): a `torch.zeros` buffer is created, then
    `copy_`d into, then read back. The traced value flowing out of
    `aten::copy_` must be the SOURCE, not the destination's pre-write
    zeros.
    """

    def forward(self, x):
        buf = torch.zeros(1, 3)
        buf.copy_(x[:, -3:])
        y = buf * 2.0
        state = torch.zeros_like(x[:, :1])
        state.copy_(y[:, :1] + 1.0)
        return y, state


class InPlaceCopyWithDtypeCast(torch.nn.Module):
    """`copy_` casts the source to the destination dtype."""

    def forward(self, x):
        buf = torch.zeros(1, 3, dtype=torch.float16)
        buf.copy_(x[:, -3:])
        return buf.float() * 2.0


def _skip_if_scatter_declutter_bug(inference_target):
    """Skip when tract cannot declutter the scatter these graphs emit.

    The `*_scatter` write lowers to a sliced assignment whose declutter trips
    tract's own PushSliceUp pass before 0.23 (`Error at stage "declutter" ->
    running pass PushSliceUp -> Condition failed: boundaries[0] ==
    0.to_dim()`). The 0.23 line handles it, so only the legacy target is
    skipped rather than dropping the coverage entirely. Same shape as the
    tract-0.22.1 skip in `packages/llm/tests/test_llm_cli.py`.
    """
    if inference_target.version < "0.23.0":
        pytest.skip("tract PushSliceUp declutter bug (fixed in the 0.23 line)")


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_copy_inplace_into_zeros_buffer(inference_target):
    _skip_if_scatter_declutter_bug(inference_target)
    inp = torch.arange(6.0).reshape(1, 6)
    check_model_io_test(
        model=InPlaceCopyIntoZerosBuffer(),
        test_input=inp,
        inference_target=inference_target,
    )


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_copy_inplace_with_dtype_cast(inference_target):
    inp = torch.arange(6.0).reshape(1, 6)
    check_model_io_test(
        model=InPlaceCopyWithDtypeCast(),
        test_input=inp,
        inference_target=inference_target,
    )


class IndexedWriteIntoZerosBuffer(torch.nn.Module):
    """Indexed write through a view chain, read back via the parent.

    This is HF's gated-delta-rule output pattern
    (`core_attn_out[:, :, i] = ...` then reading `core_attn_out`): the
    write goes through slice/select views, so the tracer does NOT
    SSA-rename the parent read; `functionalize_view_inplace_copy` must
    rewrite it into select_scatter/slice_scatter.
    """

    def forward(self, x):
        buf = torch.zeros(1, 4, 1, 16)
        buf[:, :, 0] = x.squeeze(2) * 2.0
        return buf.transpose(1, 2) + 1.0


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_indexed_write_into_zeros_buffer(inference_target):
    _skip_if_scatter_declutter_bug(inference_target)
    inp = torch.ones(1, 4, 1, 16)
    check_model_io_test(
        model=IndexedWriteIntoZerosBuffer(),
        test_input=inp,
        inference_target=inference_target,
    )


class InPlaceOpThroughView(torch.nn.Module):
    """A non-`copy_` in-place op through a slice/select view.

    `mask[:, :1] = -1e4` traces as `slice` + `fill_`; `buf[:, 0] += 1` as
    `select` + `add_`. Like `copy_`, the write must reach later reads of
    the parent buffer.
    """

    def __init__(self, write):
        super().__init__()
        self.write = write

    def forward(self, x):
        buf = torch.zeros(3, 5) + x.sum()
        self.write(buf)
        return buf * 2.0


def _assign(buf):
    buf[:, :1] = -1e4


def _assign_select(buf):
    buf[:, 0] = 7.0


@pytest.mark.parametrize(
    "write",
    [
        _assign,
        _assign_select,
        lambda buf: buf[:, 1:3].zero_(),
        lambda buf: buf[:, 0].add_(1.0),
        lambda buf: buf[1].mul_(-3.0),
        lambda buf: buf[:, :2].masked_fill_(buf[:, :2] > 0, 9.0),
    ],
    ids=["fill_slice", "fill_select", "zero_", "add_", "mul_", "masked_fill_"],
)
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_inplace_op_through_view(inference_target, write):
    check_model_io_test(
        model=InPlaceOpThroughView(write),
        test_input=torch.ones(2, 4),
        inference_target=inference_target,
    )


class ViewsTakenBeforeWrites(torch.nn.Module):
    """Two views of one buffer taken first, then written in turn."""

    def forward(self, x):
        buf = x.clone()
        first, second = buf[:, :2], buf[:, 1:3]
        first.fill_(1.0)
        second.add_(10.0)
        return buf * 2.0, second + 0.0


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_inplace_ops_through_views_taken_before_writes(inference_target):
    check_model_io_test(
        model=ViewsTakenBeforeWrites(),
        test_input=torch.arange(12.0).reshape(3, 4),
        inference_target=inference_target,
    )


class OutOfPlaceDunderOnView(torch.nn.Module):
    """`__and__` / `__rshift__` end with `_` but do not write their input."""

    def forward(self, mask, packed):
        return (
            (mask[:, :2] & mask[:, 2:]).float(),
            mask.float().sum(1),
            packed[:, 0] >> 4,
            packed.sum(1),
        )


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_out_of_place_dunder_on_view_keeps_parent(inference_target):
    check_model_io_test(
        model=OutOfPlaceDunderOnView(),
        test_input=(
            torch.tensor(
                [[True, False, True, True], [False, True, True, False]]
            ),
            torch.tensor([[200, 17], [31, 255]]),
        ),
        inference_target=inference_target,
    )


class SiblingReadAfterWrite(torch.nn.Module):
    """Only a sibling view taken before the write is read afterwards."""

    def forward(self, x):
        buf = x * 1.0
        head = buf[:, :3]
        buf[:, 1:].add_(10.0)
        return head * 1.0


class DirectWriteAfterView(torch.nn.Module):
    """A view taken before a direct write of its buffer reads it after."""

    def forward(self, x):
        buf = x * 1.0
        head = buf[:, :2]
        buf.mul_(-2.0)
        return head * 1.0, buf + 0.0


class ViewReadBetweenDirectWrites(torch.nn.Module):
    """A view read between direct writes sees each of them in turn."""

    def forward(self, x):
        buf = x * 1.0
        views = [buf[:, i % 4] for i in range(3)]
        buf.mul_(-2.0)
        mid = views[0] * 1.0
        buf.add_(1.0)
        buf.add_(1.0)
        return mid, torch.stack(views), buf + 0.0


class DisjointWritesThenOverlap(torch.nn.Module):
    """Disjoint views written in turn, then a write through an old view.

    `columns[2]` is taken before the writes to the other columns and must
    still write into the buffer that holds them.
    """

    def forward(self, x):
        buf = x * 1.0
        columns = [buf[:, i] for i in range(4)]
        columns[0].fill_(1.0)
        columns[1].add_(columns[0])
        columns[3].mul_(-1.0)
        columns[2].copy_(columns[1] * 3.0)
        return buf * 1.0


@pytest.mark.parametrize(
    "model",
    [
        SiblingReadAfterWrite(),
        DirectWriteAfterView(),
        ViewReadBetweenDirectWrites(),
        DisjointWritesThenOverlap(),
    ],
    ids=[
        "sibling_read",
        "direct_write",
        "read_between_direct_writes",
        "disjoint_then_old_view",
    ],
)
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_views_see_earlier_writes_to_their_buffer(inference_target, model):
    if isinstance(model, DisjointWritesThenOverlap):
        _skip_if_scatter_declutter_bug(inference_target)
    check_model_io_test(
        model=model,
        test_input=torch.arange(12.0).reshape(3, 4),
        inference_target=inference_target,
    )
