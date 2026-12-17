"""Shared utilities for JIT graph traversal and qualname parsing.

These small helpers are used by `jit_inline`, `jit_passes`, and the
recursive parser in `ir_helpers`. Centralized here to avoid duplication.
They also give TorchScript entry points that work across torch versions.
"""

from __future__ import annotations

import importlib
import threading
import typing as T
import warnings

import torch

from torch_to_nnef.exceptions import T2NErrorNotImplemented

# torch 2.16 drops `torch.jit.trace`, `torch.jit.script`, `torch.jit.freeze`,
# `torch.jit.load` and `torch.jit.save` from the public namespace
# (TorchScript is deprecated) but keeps their implementations in private
# modules. Prefer the public
# names while they exist, then the private ones; a later torch may remove
# both, which the `auto` frontend handles by capturing with torch.export.


def _resolve_jit_fn(name: str, private_module: str):
    fn = getattr(torch.jit, name, None)
    if fn is not None:
        return fn
    try:
        module = importlib.import_module(f"torch.jit.{private_module}")
    except ImportError:
        return None
    return getattr(module, name, None)


_JIT_TRACE = _resolve_jit_fn("trace", "_trace")
_JIT_SCRIPT = _resolve_jit_fn("script", "_script")
_JIT_FREEZE = _resolve_jit_fn("freeze", "_freeze")
_JIT_LOAD = _resolve_jit_fn("load", "_serialization")
_JIT_SAVE = _resolve_jit_fn("save", "_serialization")

# warnings that only say TorchScript is going away, which users of
# torch-to-nnef cannot act on: "is deprecated" up to Python 3.13, "is not
# supported in Python 3.14+ and may break" from Python 3.14
_JIT_DEPRECATION = r"`torch\.jit\.\w+` is (deprecated|not supported in Python)"
# `catch_warnings` swaps the process-wide filter list: two threads tracing at
# once could restore each other's list and leave the ignore filter on. This
# lock serializes torch-to-nnef's own calls. A process-wide filter cannot be
# scoped instead: torch attributes these warnings to its dynamo wrapper,
# for torch-to-nnef's calls and a user's own alike.
_JIT_WARNINGS_LOCK = threading.RLock()


# the type survives the public names, but read it the same safe way
_SCRIPT_MODULE = getattr(torch.jit, "ScriptModule", None)


def is_script_module(model) -> bool:
    """Whether ``model`` is a ``torch.jit.ScriptModule``, False without one."""
    return _SCRIPT_MODULE is not None and isinstance(model, _SCRIPT_MODULE)


def jit_trace_available() -> bool:
    """Whether this torch still has a TorchScript tracer, public or not."""
    return _JIT_TRACE is not None


def _require_jit_fn(fn, name: str):
    if fn is None:
        raise T2NErrorNotImplemented(
            f"torch {torch.__version__} has no torch.jit.{name}: export with "
            "frontend='torch_export' (or the default 'auto')"
        )


def require_jit_trace() -> None:
    """Raise ``T2NErrorNotImplemented`` when this torch cannot trace."""
    _require_jit_fn(_JIT_TRACE, "trace")


def _call_jit_fn(fn, name: str, args, kwargs):
    _require_jit_fn(fn, name)
    with _JIT_WARNINGS_LOCK, warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=_JIT_DEPRECATION, category=FutureWarning
        )
        return fn(*args, **kwargs)


def jit_trace(*args, **kwargs):
    """``torch.jit.trace``, also on torch versions that no longer export it."""
    return _call_jit_fn(_JIT_TRACE, "trace", args, kwargs)


def jit_script(*args, **kwargs):
    """``torch.jit.script``, also on torch versions that no longer export it."""
    return _call_jit_fn(_JIT_SCRIPT, "script", args, kwargs)


def jit_freeze(*args, **kwargs):
    """``torch.jit.freeze``, also on torch versions that no longer export it."""
    return _call_jit_fn(_JIT_FREEZE, "freeze", args, kwargs)


def jit_load(*args, **kwargs):
    """``torch.jit.load``, also on torch versions that no longer export it."""
    return _call_jit_fn(_JIT_LOAD, "load", args, kwargs)


def jit_save(*args, **kwargs):
    """``torch.jit.save``, also on torch versions that no longer export it."""
    return _call_jit_fn(_JIT_SAVE, "save", args, kwargs)


def walk_nodes(graph_or_block) -> T.Iterator[torch._C.Node]:
    """Yield nodes recursively, descending into prim::If / prim::Loop blocks."""
    for node in graph_or_block.nodes():
        yield node
        for blk in node.blocks():
            yield from walk_nodes(blk)


def parse_jit_qualname(qualname: str) -> T.Tuple[str, str]:
    """Return ``(module_path, class_name)`` for a `__torch__.*` qualname.

    Strips the `__torch__.` prefix and `___torch_mangle_*` mangling
    segments; the trailing path component is the class name and the
    rest is the import path. Returns ``("", "")`` when `qualname` is
    not a `__torch__.*` class reference.

    Examples:
        ``"__torch__.vad.model.SileroBlock"`` ->
        ``("vad.model", "SileroBlock")``

        ``"__torch__.torch.nn.modules.rnn.___torch_mangle_8.LSTM"`` ->
        ``("torch.nn.modules.rnn", "LSTM")``
    """
    if not qualname.startswith("__torch__."):
        return "", ""
    parts = [
        p
        for p in qualname[len("__torch__.") :].split(".")
        if "___torch_mangle_" not in p
    ]
    if len(parts) < 2:
        return "", ""
    return ".".join(parts[:-1]), parts[-1]
