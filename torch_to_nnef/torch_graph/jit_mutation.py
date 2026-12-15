"""Functionalize in-place writes done through views in traced JIT graphs.

`torch.jit.trace` SSA-renames reads of a tensor mutated DIRECTLY by an
in-place op (later reads point at the op's output value), but a mutation
done THROUGH A VIEW (`buf[:, :, i] = x`, traced as `slice`/`select` +
`aten::copy_`) leaves later reads of the parent buffer pointing at the
pre-write value. Executing eagerly this is invisible (memory aliasing),
but any purely functional backend such as NNEF silently loses the write.
HF transformers hits this pattern in every recurrent/linear-attention
model (`core_attn_out[:, :, i] = ...`, cache `copy_` updates, ...).

`functionalize_view_inplace_copy` rewrites each such `aten::copy_` into
the functional `aten::select_scatter` / `aten::slice_scatter` chain and
re-points every later reader of the root buffer (and of the intermediate
view values) at the updated value. Other in-place ops through such a view
(`buf[:, :1] = -1e4` traced as `fill_`, `zero_`, `add_`, `masked_fill_`,
...) are kept: exported functionally, their output is the updated view
value, which the same scatter chain writes back into the root.

Writes that cannot be expressed this way (strided slices, view chains
through transpose/reshape/... aliases) are left untouched; when the
pre-write value is observably read afterwards, a loud warning names the
offending source location (e.g. HF `apply_interleaved_mrope`, whose
lost write is numerically a no-op for text-only position ids).
"""

import logging
import typing as T

import torch

from torch_to_nnef.torch_graph.torch_const import (
    ATEN_COPY_,
    ATEN_SELECT,
    ATEN_SELECT_SCATTER,
    ATEN_SLICE,
    ATEN_SLICE_SCATTER,
    CONSTANT_KIND,
)

LOGGER = logging.getLogger(__name__)

_SCATTERABLE_VIEW_KINDS = (ATEN_SLICE, ATEN_SELECT)


def _node_order(graph) -> T.Dict[T.Any, int]:
    return {n: i for i, n in enumerate(graph.nodes())}


def _later_uses(value, node, order, fresh=frozenset()):
    """Uses of `value` topologically after `node` (graph Return included).

    `fresh` holds nodes created by the rewrite itself: they represent
    the write and must never be re-pointed at their own result.
    """
    node_pos = order[node]
    return [
        u
        for u in value.uses()
        if u.user not in fresh
        # a user absent from the order map is the graph Return node,
        # which reads the final value: always "after".
        and (u.user not in order or order[u.user] > node_pos)
    ]


def _const_int(value) -> T.Optional[int]:
    if value.node().kind() != CONSTANT_KIND:
        return None
    ivalue = value.toIValue()
    return ivalue if isinstance(ivalue, int) else None


def _chain_is_scatterable(views) -> bool:
    for view in views:
        if view.kind() == ATEN_SLICE and _const_int(view.inputsAt(4)) != 1:
            return False
    return True


def _write_is_observable(node, views, root, order) -> bool:
    if _later_uses(root, node, order):
        return True
    return any(_later_uses(v.output(), node, order) for v in views)


# In-place ops that change metadata or nothing, not the viewed data.
_NON_WRITING_INPLACE = {
    f"aten::{name}_"
    for name in (
        "as_strided",
        "detach",
        "requires_grad",
        "resize",
        "resize_as",
        "set",
        "squeeze",
        "swapaxes",
        "swapdims",
        "t",
        "transpose",
        "unsqueeze",
    )
}


def _writes_view_data(node) -> bool:
    """Whether `node` is an in-place op, other than `copy_`, on its input 0.

    Its output must keep the view's shape to be scattered back.
    """
    kind = node.kind()
    # `__and__`, `__lshift__`, ... are out-of-place.
    inplace = kind.endswith("_") and not kind.endswith("__")
    if (
        not (kind.startswith("aten::") and inplace)
        or kind == ATEN_COPY_
        or kind in _NON_WRITING_INPLACE
        or node.inputsSize() == 0
    ):
        return False
    out_type, dst_type = node.output().type(), node.inputsAt(0).type()
    if not isinstance(out_type, torch.TensorType) or not isinstance(
        dst_type, torch.TensorType
    ):
        return False
    return out_type.sizes() == dst_type.sizes()


def _rewrite_one(graph, node, views, root, src, order) -> None:
    """Emit the scatter chain for one in-place write through `views`.

    For `copy_(view_of_root, src)` the copy is replaced by the chain. Any
    other in-place op is kept, and its output, the updated view value, is
    scattered back into the root right after it.
    """
    fresh = set()
    keep_node = node.kind() != ATEN_COPY_
    anchor = node

    def insert(new_node):
        nonlocal anchor
        if keep_node:
            new_node.insertAfter(anchor)
            anchor = new_node
        else:
            new_node.insertBefore(node)

    # Build the functional update bottom-up: innermost view first.
    # views[0] produces the copy_ destination, views[-1] reads root.
    updated = src
    for view in views:
        parent_val = view.inputsAt(0)
        if view.kind() == ATEN_SELECT:
            new_node = graph.create(
                ATEN_SELECT_SCATTER,
                [parent_val, updated, view.inputsAt(1), view.inputsAt(2)],
            )
        else:  # aten::slice
            new_node = graph.create(
                ATEN_SLICE_SCATTER,
                [
                    parent_val,
                    updated,
                    view.inputsAt(1),
                    view.inputsAt(2),
                    view.inputsAt(3),
                    view.inputsAt(4),
                ],
            )
        insert(new_node)
        new_node.output().setType(parent_val.type())
        fresh.add(new_node)
        updated = new_node.output()
    new_root = updated

    # Re-point later readers of the root at the updated buffer.
    for use in _later_uses(root, node, order, fresh):
        use.user.replaceInputWith(root, new_root)

    # Later readers of any slice/select view of the root taken before the
    # write (the written chain, the copy_ output which is the tracer's
    # post-write alias of the destination view, and sibling views such as
    # `k = cache[0]` written after `v = cache[1]` is) must see the written
    # data: rebuild those views on the updated root.
    clones = {}

    def rebuild(view):
        if view not in clones:
            parent = view.inputsAt(0)
            parent_node = parent.node()
            base = new_root if parent is root else rebuild(parent_node)
            clone = graph.create(
                view.kind(),
                [base]
                + [view.inputsAt(i) for i in range(1, view.inputsSize())],
            )
            insert(clone)
            clone.output().setType(view.output().type())
            fresh.add(clone)
            clones[view] = clone.output()
        return clones[view]

    rebuilt_for_dst = rebuild(views[0])
    pending = [root]
    while pending:
        value = pending.pop()
        for use in list(value.uses()):
            view = use.user
            if (
                view in fresh
                or view.kind() not in _SCATTERABLE_VIEW_KINDS
                or use.offset != 0
                or view not in order
                or order[view] > order[node]
            ):
                continue
            pending.append(view.output())
            later = _later_uses(view.output(), node, order, fresh)
            if later:
                rebuilt = rebuild(view)
                for later_use in later:
                    later_use.user.replaceInputWith(view.output(), rebuilt)

    if keep_node:
        for use in _later_uses(node.output(), node, order, fresh):
            use.user.replaceInputWith(node.output(), rebuilt_for_dst)
        return
    node.output().replaceAllUsesWith(rebuilt_for_dst)
    node.destroy()


def functionalize_view_inplace_copy(graph) -> int:
    """Rewrite in-place writes through slice/select views into scatters.

    Returns the number of writes rewritten (`aten::copy_`, `fill_`,
    `add_`, ...). Chains that
    cannot be functionalized (strided slice, non-slice/select alias in
    the chain root) are left as-is; if their pre-write value is read
    afterwards a warning names the write's source location, since the
    exported graph then keeps the pre-write data.
    """
    n_rewritten = 0
    warned: T.Set[str] = set()
    # In-place ops other than `copy_` stay in the graph once rewritten.
    done: T.Set[T.Any] = set()
    while True:
        order = _node_order(graph)
        target = None
        for node in graph.nodes():
            is_copy = node.kind() == ATEN_COPY_
            if not is_copy and (node in done or not _writes_view_data(node)):
                continue
            dst = node.inputsAt(0)
            views = []
            cur = dst
            while cur.node().kind() in _SCATTERABLE_VIEW_KINDS:
                views.append(cur.node())
                cur = cur.node().inputsAt(0)
            if not views:
                # Direct (non-view) destination: the tracer SSA-renames
                # later reads to this node's output, which the aten
                # `copy` handler aliases to the source. Nothing to do.
                continue
            root = cur
            if not _chain_is_scatterable(views):
                if _write_is_observable(node, views, root, order):
                    loc = str(node.sourceRange()).split("\n", 1)[0]
                    if loc not in warned:
                        warned.add(loc)
                        LOGGER.warning(
                            "in-place write through a non-functionalizable "
                            "view chain (strided slice); the exported graph "
                            "keeps the PRE-write value for later readers. "
                            "Source: %s",
                            loc,
                        )
                continue
            if not is_copy and not _write_is_observable(
                node, views, root, order
            ):
                continue
            src = node.inputsAt(1) if is_copy else None
            target = (node, views, root, src)
            break
        if target is None:
            break
        node, views, root, src = target
        if src is None:
            src = node.output()
            done.add(node)
        _rewrite_one(graph, node, views, root, src, order)
        n_rewritten += 1

    if n_rewritten:
        torch._C._jit_pass_dce(graph)
        LOGGER.info(
            "functionalized %d in-place writes through views "
            "(select_scatter/slice_scatter)",
            n_rewritten,
        )
    return n_rewritten
