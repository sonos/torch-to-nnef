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

Each written buffer keeps the list of values it took. Views taken before
a write, of any of those values, are rebuilt on the updated value when
they are read afterwards, unless they provably read a region disjoint
from the write (constant, non-negative bounds). A direct write of the
buffer (`b.mul_(2)`) also gets views taken before it rebuilt. A write
through a view of an older value is rebased onto the latest one so it
keeps the earlier writes.

Writes that cannot be expressed this way (strided slices, view chains
through transpose/reshape/... aliases) are left untouched; when the
pre-write value is observably read afterwards, a loud warning names the
offending source location (e.g. HF `apply_interleaved_mrope`, whose
lost write is numerically a no-op for text-only position ids).
"""

import logging
import typing as T

import torch

from torch_to_nnef.op.namespaces import ATEN_STARTID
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


_UNKNOWN = object()


def _const_bound(value, default):
    """Constant int of `value`, `default` for a constant None, else unknown."""
    if value.node().kind() != CONSTANT_KIND:
        return _UNKNOWN
    ivalue = value.toIValue()
    if ivalue is None:
        return default
    return ivalue if isinstance(ivalue, int) else _UNKNOWN


def _view_extent(view):
    """`(dim, begin, end)` a view reads from its parent, when provable.

    Only constant, non-negative bounds and dims are resolved: negative
    ones depend on the runtime size of the axis.
    """
    dim = _const_bound(view.inputsAt(1), _UNKNOWN)
    if view.kind() == ATEN_SELECT:
        begin = _const_bound(view.inputsAt(2), _UNKNOWN)
        end = begin + 1 if isinstance(begin, int) else _UNKNOWN
    elif _const_bound(view.inputsAt(4), 1) == 1:
        begin = _const_bound(view.inputsAt(2), 0)
        end = _const_bound(view.inputsAt(3), None)
    else:
        return None
    bounds = (dim, begin) if end is None else (dim, begin, end)
    if not all(isinstance(b, int) and b >= 0 for b in bounds):
        return None
    return dim, begin, end


def _views_disjoint(view_a, view_b) -> bool:
    """Whether two views of the same parent provably share no element."""
    extent_a, extent_b = _view_extent(view_a), _view_extent(view_b)
    if extent_a is None or extent_b is None or extent_a[0] != extent_b[0]:
        return False
    _, begin_a, end_a = extent_a
    _, begin_b, end_b = extent_b
    return (end_a is not None and end_a <= begin_b) or (
        end_b is not None and end_b <= begin_a
    )


def _same_view(view_a, view_b) -> bool:
    """Whether two views of equivalent parents read the same region."""
    if view_a is view_b:
        return True
    if (
        view_a.kind() != view_b.kind()
        or view_a.inputsSize() != view_b.inputsSize()
    ):
        return False
    for i in range(1, view_a.inputsSize()):
        in_a, in_b = view_a.inputsAt(i), view_b.inputsAt(i)
        if in_a is in_b:
            continue
        bound_a = _const_bound(in_a, None)
        if bound_a is _UNKNOWN or bound_a != _const_bound(in_b, None):
            return False
    return True


def _views_before(versions, node, order, written=None):
    """Slice/select views of the buffer, transitively, created before `node`.

    `versions` are the values the buffer took so far, oldest first: a view
    taken before an earlier write still reads an older one. With
    `written`, the view chain the write goes through (innermost first),
    views provably disjoint from it are left out with their own views:
    they never see the write. Chains are compared level by level from the
    buffer while they read the same region (`buf[:, i]` traces as a full
    slice then a select).
    """
    written_chain = list(reversed(written)) if written else []
    found = []
    seen = set()
    live: T.Dict[T.Any, bool] = {}

    def is_live(view) -> bool:
        if view not in live:
            out = view.output()
            live[view] = bool(_later_uses(out, node, order)) or any(
                u.user.kind() in _SCATTERABLE_VIEW_KINDS
                and u.offset == 0
                and u.user in order
                and order[u.user] < order[node]
                and is_live(u.user)
                for u in out.uses()
            )
        return live[view]

    # (value, depth, still equivalent to the written chain at that depth)
    pending = [(version, 0, True) for version in versions]
    while pending:
        value, depth, on_chain = pending.pop()
        for use in value.uses():
            view = use.user
            if (
                view in seen
                or view.kind() not in _SCATTERABLE_VIEW_KINDS
                or use.offset != 0
                or view not in order
                or order[view] > order[node]
            ):
                continue
            seen.add(view)
            if not is_live(view):
                # Neither this view nor any view of it is read after the
                # write: irrelevant to it.
                continue
            follows = False
            if on_chain and depth < len(written_chain):
                ref = written_chain[depth]
                if _same_view(view, ref):
                    follows = True
                elif _views_disjoint(view, ref):
                    continue
            found.append(view)
            pending.append((view.output(), depth + 1, follows))
    return found


def _write_is_observable(node, views, versions, order) -> bool:
    """Whether data written by `node` through `views` is read later.

    That is a later read of the buffer itself, or of any view of it taken
    before the write that is not provably disjoint from it (the written
    chain or a sibling such as `a` in
    `a = buf[:, :3]; buf[:, 1:].add_(10); return a`): both alias the
    written memory in eager PyTorch.
    """
    if any(_later_uses(version, node, order) for version in versions):
        return True
    return any(
        _later_uses(view.output(), node, order)
        for view in _views_before(versions, node, order, written=views)
    )


# In-place ops that change metadata or nothing, not the viewed data.
_NON_WRITING_INPLACE = {
    f"{ATEN_STARTID}{name}_"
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
        not (kind.startswith(ATEN_STARTID) and inplace)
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


def _view_rebuilder(graph, versions, new_root, fresh, insert):
    """`rebuild(view)`: the same view chain, read from `new_root`."""
    version_set = set(versions)
    clones = {}

    def rebuild(view):
        if view not in clones:
            parent = view.inputsAt(0)
            base = new_root if parent in version_set else rebuild(parent.node())
            clone = graph.create(
                view.kind(),
                [base]
                + [view.inputsAt(i) for i in range(1, view.inputsSize())],
            )
            clone.output().setType(view.output().type())
            fresh.add(clone)
            insert(clone)
            clones[view] = clone.output()
        return clones[view]

    return rebuild


def _rebuild_later_views(
    node, versions, order, written, fresh, rebuild, until=None
):
    """Re-point later readers of views taken before the write `node`.

    Any slice/select view of the buffer taken before the write and not
    provably disjoint from it (the written chain, the write's output which
    is the tracer's post-write alias of the destination view, and siblings
    such as `k = cache[0]` written after `v = cache[1]` is) must see the
    written data: its later readers get the view rebuilt on the updated
    value. With `until`, only readers placed before that position are
    re-pointed.
    """
    for view in _views_before(versions, node, order, written=written):
        later = _later_uses(view.output(), node, order, fresh)
        if until is not None:
            later = [
                u for u in later if u.user in order and order[u.user] < until
            ]
        if later:
            rebuilt = rebuild(view)
            for later_use in later:
                later_use.user.replaceInputWith(view.output(), rebuilt)


def _rewrite_direct_write(graph, node, versions, order) -> bool:
    """Make views taken before a direct write of the buffer see it.

    The tracer already re-points later reads of the buffer itself at the
    write's output, but a view taken before the write (`a = b[:, :2];
    b.mul_(2); return a`) still reads the old value. Readers after the
    next direct write are left to that write, so a view read once after
    many writes is rebuilt once, not at each of them. Returns whether
    anything changed.
    """
    next_writes = [
        order[u.user]
        for u in node.output().uses()
        if u.offset == 0
        and u.user in order
        and order[u.user] > order[node]
        and (u.user.kind() == ATEN_COPY_ or _writes_view_data(u.user))
    ]
    fresh = set()
    anchor = node

    def insert(new_node):
        nonlocal anchor
        new_node.insertAfter(anchor)
        anchor = new_node

    rebuild = _view_rebuilder(graph, versions, node.output(), fresh, insert)
    _rebuild_later_views(
        node,
        versions,
        order,
        None,
        fresh,
        rebuild,
        until=min(next_writes) if next_writes else None,
    )
    return bool(fresh)


def _rewrite_one(graph, node, views, versions, src, order):
    """Emit the scatter chain for one in-place write through `views`.

    For `copy_(view_of_root, src)` the copy is replaced by the chain. Any
    other in-place op is kept, and its output, the updated view value, is
    scattered back into the buffer right after it. Returns the buffer's
    new value.
    """
    fresh = set()
    keep_node = node.kind() != ATEN_COPY_
    anchor = node
    root = versions[-1]

    def insert(new_node):
        nonlocal anchor
        if keep_node:
            new_node.insertAfter(anchor)
            anchor = new_node
        else:
            new_node.insertBefore(node)

    def clone_view(view, base):
        clone = graph.create(
            view.kind(),
            [base] + [view.inputsAt(i) for i in range(1, view.inputsSize())],
        )
        clone.output().setType(view.output().type())
        fresh.add(clone)
        return clone

    if views[-1].inputsAt(0) is not root:
        # The chain was taken from an older value of the buffer, before a
        # write it is disjoint from: read the same region from the latest
        # value so this write does not drop the earlier one.
        base = root
        rebased = []
        for view in reversed(views):
            clone = clone_view(view, base)
            clone.insertBefore(node)
            rebased.append(clone)
            base = clone.output()
        node.replaceInput(0, base)
        views = list(reversed(rebased))

    # Build the functional update bottom-up: innermost view first.
    # views[0] produces the write destination, views[-1] reads root.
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

    # Re-point later readers of the buffer at its updated value.
    for version in versions:
        for use in _later_uses(version, node, order, fresh):
            use.user.replaceInputWith(version, new_root)

    rebuild = _view_rebuilder(graph, versions, new_root, fresh, insert)
    rebuilt_for_dst = rebuild(views[0])
    _rebuild_later_views(node, versions, order, views, fresh, rebuild)

    if keep_node:
        for use in _later_uses(node.output(), node, order, fresh):
            use.user.replaceInputWith(node.output(), rebuilt_for_dst)
    else:
        node.output().replaceAllUsesWith(rebuilt_for_dst)
        node.destroy()
    return new_root


def functionalize_view_inplace_copy(graph) -> int:
    """Rewrite in-place writes through slice/select views into scatters.

    Returns the number of writes rewritten (`aten::copy_`, `fill_`,
    `add_`, ...). Chains that cannot be functionalized (strided slice,
    non-slice/select alias in the chain root) are left as-is; if their
    pre-write value is read afterwards a warning names the write's source
    location, since the exported graph then keeps the pre-write data.
    """
    n_rewritten = 0
    warned: T.Set[str] = set()
    # Each written buffer's successive values, oldest first, shared by
    # every one of them.
    versions_of: T.Dict[T.Any, T.List[T.Any]] = {}
    order = _node_order(graph)
    # One forward pass: a rewrite only inserts nodes next to the write and
    # re-points readers AFTER it, so writes already visited stay valid and
    # the nodes it creates (scatters, rebuilt views) never write in place.
    for node in list(graph.nodes()):
        is_copy = node.kind() == ATEN_COPY_
        if not is_copy and not _writes_view_data(node):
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
            # `copy` handler aliases to the source. Only views taken
            # before the write still need to see it.
            versions = versions_of.get(dst, [dst])
            if _rewrite_direct_write(graph, node, versions, order):
                n_rewritten += 1
                order = _node_order(graph)
            if node.output() not in versions:
                versions.append(node.output())
            for version in versions:
                versions_of[version] = versions
            continue
        versions = versions_of.get(cur, [cur])
        if not _chain_is_scatterable(views):
            if _write_is_observable(node, views, versions, order):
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
            node, views, versions, order
        ):
            continue
        # In-place ops other than `copy_` stay in the graph: their output
        # is the updated view value.
        src = node.inputsAt(1) if is_copy else node.output()
        new_root = _rewrite_one(graph, node, views, versions, src, order)
        versions.append(new_root)
        for version in versions:
            versions_of[version] = versions
        n_rewritten += 1
        order = _node_order(graph)

    if n_rewritten:
        torch._C._jit_pass_dce(graph)
        LOGGER.info(
            "functionalized %d in-place writes through views "
            "(select_scatter/slice_scatter)",
            n_rewritten,
        )
    return n_rewritten
