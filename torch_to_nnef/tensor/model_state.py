"""Preserve PyTorch module state across export and verification."""

import contextlib
import logging
from enum import Enum

import torch

from torch_to_nnef.tensor.named import NamedTensor
from torch_to_nnef.tensor.opaque import OpaqueTensor, OpaqueTensorRef
from torch_to_nnef.utils import torch_version

LOGGER = logging.getLogger(__name__)


class BufferRestore(str, Enum):
    """Choose how export restores buffer values its forward passes change.

    Exporting runs the model: an eager probe for the output structure, the
    JIT trace, and the reference outputs of an output check. A forward can
    update registered buffers in place (step counters, streaming state,
    caches). These values are restored after export, successful or not,
    according to this setting. Gradient flags and training modes are
    restored in every case, as that costs no copy, and so are the
    registrations the exporter wraps or swaps. Python side effects of the
    forward stay as after any call: attributes it sets, child modules it
    creates and tensors it assigns over a buffer. A cache a forward fills
    in place once, next to a flag saying so, is a buffer value like any
    other: pass OFF to keep it.
    """

    ON_WRITE = "on_write"
    """Copy a buffer only when the eager probe is about to write to it.

    The eager probe is the only pass that runs on the model's plain
    buffers. Right after it, the exporter wraps every tensor as a
    NamedTensor. A NamedTensor shares its buffer's storage: reads run on
    it, but its `__torch_function__` hands an operation that writes in
    place a clone, and returns a copy of any view of that storage, so
    writes in the JIT trace and the output check land on copies.
    torch.export traces on fake tensors. So memory grows only with the
    buffers the probe writes, usually a few small ones or none, and large
    read-only buffers such as GPTQ or AWQ quantized weights are never
    copied. Without an eager probe (`skip_eager_forward`, or a meta
    forward after a failed probe), nothing is copied.

    Writes are seen through PyTorch's dispatcher, at about 2 µs per
    operation of the probe only. Not seen, in the probe: writes through
    `tensor.numpy()`, raw pointers in a C extension, or a custom op that
    does not declare the inputs it mutates. Not caught, in later passes:
    writes that skip `__torch_function__`, such as a C extension, code
    under `torch._C.DisableTorchFunction`, writes through `tensor.numpy()`
    or a custom op that writes an operand without an in-place name, which
    reach the real buffer. A missed write that updates the buffer's
    version counter is reported in a warning, without restoring. Use COPY
    for any of these.

    On PyTorch before 2.6, where tensor subclasses cannot be created
    under a dispatch mode, it acts as OFF and warns: copying every buffer
    instead could double the memory of a large quantized model. Pass COPY
    there to restore buffer values.
    """

    COPY = "copy"
    """Copy every buffer before export runs the model.

    Catches every kind of write, at the cost of one extra copy of all the
    buffers, on their device, for the whole export.
    """

    OFF = "off"
    """Copy nothing: values written during export stay in the model.

    For pipelines that load a model only to export it.
    """


def _has_data(tensor) -> bool:
    if isinstance(tensor, (OpaqueTensor, OpaqueTensorRef)):
        return False
    uninitialized = getattr(torch.nn.parameter, "UninitializedTensorMixin", ())
    if uninitialized and isinstance(tensor, uninitialized):
        return False
    if tensor.device.type == "meta":
        return False
    # Sparse and other layouts lack the comparison the restore relies on.
    if tensor.layout != torch.strided:
        return False
    try:
        # pylint: disable-next=import-outside-toplevel
        from torch._subclasses.fake_tensor import FakeTensor
    except ImportError:
        return True
    return not isinstance(tensor, FakeTensor)


def _version(tensor):
    try:
        return tensor._version
    except RuntimeError:
        # Inference tensors have no version counter.
        return None


def _snapshot_buffer_values(modules, copy_now: bool = True):
    """Record each registered buffer once, before a forward may mutate it.

    The registered tensors stay in place, so attributes, views and parameters
    sharing them keep seeing one tensor. Only the buffer itself is copied,
    never the larger tensor it may be a view of. Each record is a mutable
    `[value, original, saved, version]`. With copy_now the copy is taken
    here and held for the whole export. Without it `saved` stays None until
    a write is seen; None at restore means no write was seen, and `version`
    then detects a write that went unseen.
    """
    snapshots = {}
    with torch.no_grad():
        for module in modules:
            for value in module._buffers.values():
                if value is None or not _has_data(value):
                    continue
                if id(value) not in snapshots:
                    # detach keeps the original storage, offset and strides
                    # alive even if forward replaces the buffer's .data.
                    # It also shares the version counter.
                    original = value.detach()
                    snapshots[id(value)] = [
                        value,
                        original,
                        value.clone() if copy_now else None,
                        _version(original),
                    ]
    return list(snapshots.values())


def _storage_key(tensor):
    """Identify the memory a tensor writes to, or None for no real memory."""
    try:
        return tensor.untyped_storage().data_ptr()
    except (RuntimeError, NotImplementedError, AttributeError):
        # Fake, meta and some subclass tensors have no addressable storage.
        return None


def _write_tracking_supported() -> bool:
    # Before 2.6, a tensor made under a Python dispatch mode cannot become
    # a subclass: lazy modules fail to create their UninitializedBuffer,
    # and quantized or offloaded tensors fail to wrap their data.
    if torch_version() < "2.6.0":
        return False
    try:
        # pylint: disable-next=import-outside-toplevel,unused-import
        from torch.utils._python_dispatch import TorchDispatchMode  # noqa
    except ImportError:
        return False
    return hasattr(torch.Tensor, "untyped_storage")


def _make_write_tracker():
    """Build the dispatch mode lazily: older PyTorch lacks its base class."""
    # pylint: disable-next=import-outside-toplevel
    from torch.utils._python_dispatch import TorchDispatchMode

    class _WriteTracker(TorchDispatchMode):
        """Copy a buffer the first time an operation writes to its memory.

        Operations reach `__torch_dispatch__` below autograd and the JIT
        tracer, so a copy taken here never shows up in autograd history.
        Writes are found from the operator schema (`Tensor(a!)` arguments),
        which covers in-place ops, `out=` arguments, `copy_`, `resize_` and
        `set_`, and through any view or `.data` alias, since they share the
        buffer's storage.

        It is only active around the eager probe: tensors created under a
        Python dispatch mode cannot be re-wrapped as a tensor subclass, and
        the exporter wraps tensors as NamedTensor before tracing.
        """

        def __init__(self):
            super().__init__()
            self._by_storage = {}
            self._written_args = {}

        def track(self, records):
            for record in records:
                key = _storage_key(record[1])
                if key is not None:
                    # Empty storages all report address 0: copying each
                    # of them on a write there is harmless and free.
                    self._by_storage.setdefault(key, []).append(record)

        def _written(self, func):
            written = self._written_args.get(func)
            if written is None:
                schema = getattr(func, "_schema", None)
                written = tuple(
                    (index, argument.name)
                    for index, argument in enumerate(
                        schema.arguments if schema is not None else ()
                    )
                    if argument.alias_info is not None
                    and argument.alias_info.is_write
                )
                self._written_args[func] = written
            return written

        def _save(self, value):
            if isinstance(value, (list, tuple)):
                for item in value:
                    self._save(item)
                return
            if not isinstance(value, torch.Tensor):
                return
            for record in self._by_storage.get(_storage_key(value), ()):
                if record[2] is None:
                    # Copy the original view: forward may have rebound
                    # the buffer's .data before writing to the old memory.
                    record[2] = record[1].clone()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            for index, name in self._written(func):
                self._save(
                    args[index] if index < len(args) else kwargs.get(name)
                )
            return func(*args, **kwargs)

    return _WriteTracker()


def _same_buffer_values(value, saved) -> bool:
    # Copying even an unchanged NaN would invalidate pending backward passes.
    if torch.equal(value, saved):
        return True
    if value.is_complex():
        value, saved = torch.view_as_real(value), torch.view_as_real(saved)
    return value.is_floating_point() and torch.allclose(
        value, saved, rtol=0, atol=0, equal_nan=True
    )


def _restore_buffer_values(snapshots) -> None:
    # Compare values rather than version counters: an update through
    # `.data` bypasses the counter, and inference tensors have none.
    for value, original, saved, version in snapshots:
        mode = (
            torch.inference_mode()
            if getattr(value, "is_inference", lambda: False)()
            else torch.no_grad()
        )
        try:
            with mode:
                try:
                    same_view = (
                        value.dtype == original.dtype
                        and value.is_set_to(original)
                    )
                except (RuntimeError, NotImplementedError):
                    # QuantizedCPU and some devices lack is_set_to.
                    same_view = False
                if not same_view:
                    value.data = original
                if saved is None:
                    # No write was seen. Report one the probe missed.
                    if version is not None and _version(original) != version:
                        LOGGER.warning(
                            "a %s buffer of shape %s was updated outside the"
                            " eager probe and cannot be restored; pass"
                            " restore_buffers='copy' to restore it",
                            value.dtype,
                            tuple(value.shape),
                        )
                    continue
                try:
                    changed = not _same_buffer_values(value, saved)
                except (RuntimeError, NotImplementedError):
                    # Some dtypes and devices lack eq; copying is still safe.
                    changed = True
                if changed:
                    value.copy_(saved)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            LOGGER.warning(
                "could not restore a %s buffer of shape %s after export: %s",
                value.dtype,
                tuple(value.shape),
                exc,
            )


def _restore_recurrent_caches(recurrent_caches):
    for module, name, cache in recurrent_caches:
        setattr(module, name, cache)


def _enable_buffer_updates(modules, originals):
    # A normal eager forward cannot update an inference tensor in place.
    # Give it a writable alias with the same storage, offset and strides.
    # Every restore mode needs it, OFF included: the probe runs outside
    # inference mode even when the model was built inside it. Fills
    # `originals` with each view and its buffer, by the view's id. Holding
    # the view keeps its id from being reused by a tensor the forward
    # assigns once the view is replaced. A buffer that cannot be aliased,
    # such as a quantized or nested tensor, stays as it is. Returns whether
    # one does: the probe must then run in inference mode to write to it.
    views = {}
    read_only = set()
    with torch.inference_mode(False), torch.no_grad():
        for module in modules:
            for value in module._buffers.values():
                # Uninitialized lazy buffers reject is_inference().
                if (
                    not isinstance(value, torch.Tensor)
                    or id(value) in views
                    or not _has_data(value)
                    or not getattr(value, "is_inference", lambda: False)()
                ):
                    continue
                if value.is_quantized:
                    read_only.add(id(value))
                    continue
                try:
                    views[id(value)] = torch.empty(
                        0, dtype=value.dtype, device=value.device
                    ).set_(value)
                except (RuntimeError, TypeError, NotImplementedError) as exc:
                    LOGGER.info("inference buffer stays read-only: %s", exc)
                    read_only.add(id(value))
    for module in modules:
        for name, value in list(module._buffers.items()):
            if id(value) in views:
                view = views[id(value)]
                try:
                    module._buffers[name] = view
                except (RuntimeError, TypeError) as exc:
                    LOGGER.info("inference buffer stays read-only: %s", exc)
                    read_only.add(id(value))
                    continue
                originals[id(view)] = (view, value)
    return bool(read_only)


_MISSING = object()


def _unwrapped(value):
    # The exporter wraps tensors in place after the probe: see through it.
    while True:
        if isinstance(value, NamedTensor):
            value = value._fp_tensor
        elif isinstance(value, OpaqueTensorRef):
            value = value.opaque_tensor
        else:
            return value


def _is_placeholder(tensor) -> bool:
    # Fake and meta tensors carry no data: only a fake or meta pass of the
    # exporter can have registered them.
    if not isinstance(tensor, torch.Tensor):
        return False
    if tensor.device.type == "meta":
        return True
    try:
        # pylint: disable-next=import-outside-toplevel
        from torch._subclasses.fake_tensor import FakeTensor
    except ImportError:
        return False
    return isinstance(tensor, FakeTensor)


def _built_by_forward(tensor) -> bool:
    # Exact types: NamedTensor, fake and meta tensors are the exporter's.
    return type(tensor) in (torch.Tensor, torch.nn.Parameter) and _has_data(
        tensor
    )


def _restore_registrations(slots, originals):
    """Take the exporter's changes off parameter and buffer registrations.

    A registration that still holds its tensor, wrapped by the exporter or
    swapped for a writable view of an inference buffer, gets it back. A
    real tensor the forward assigned stays, unwrapped, as after any call:
    a forward may build a cache once and set a flag saying so. Anything
    else, such as a fake or meta tensor, goes back to what was registered,
    and a fake or meta tensor under a new name is unregistered.
    """
    for mapping, before in slots:
        for name, value in list(mapping.items()):
            old = before.get(name, _MISSING)
            plain = _unwrapped(value)
            if isinstance(value, NamedTensor) and hasattr(
                value, "_inplace_source"
            ):
                source = value._inplace_source
                if originals.get(id(source), (None, source))[1] is old:
                    plain = old
            view, original = originals.get(id(plain), (None, None))
            if view is plain:
                plain = original
            if plain is not old and _built_by_forward(plain):
                mapping[name] = plain
            elif old is not _MISSING:
                mapping[name] = old
            elif _is_placeholder(plain):
                # A fake or meta pass registered it: nothing to go back to.
                del mapping[name]
            elif value is not plain:
                mapping[name] = plain
        for name, old in before.items():
            if name not in mapping:
                mapping[name] = old


def _restore_attribute_wrappers(attributes):
    """Take the exporter's name wrappers off plain tensor attributes.

    Other attribute changes are the forward's, and stay as after any call.
    """
    for module, before in attributes:
        current = vars(module)
        for name, old in before.items():
            value = current.get(name, _MISSING)
            if value is not old and _unwrapped(value) is old:
                current[name] = old


class ModelState:
    """Track what an export may change on a model, to restore it on exit.

    Created by `preserve_model_state`. The exporter calls
    `track_new_state` after a forward that may register new children,
    and `watch_writes` around the eager probe.
    """

    def __init__(self, model, buffer_restore, restore):
        if buffer_restore == BufferRestore.ON_WRITE and (
            not _write_tracking_supported()
        ):
            # Copying every buffer instead could double the memory of large
            # quantized models, where exports used to fit.
            if any(True for _ in model.buffers()):
                LOGGER.warning(
                    "this PyTorch cannot track buffer writes: buffer values"
                    " the export updates in place are not restored; pass"
                    " restore_buffers='copy' to restore them"
                )
            buffer_restore = BufferRestore.OFF
        self._model = model
        self._buffer_restore = buffer_restore
        self._restore = restore
        self._seen = set()
        self._records = []
        # An inference buffer without a writable alias: the eager probe
        # runs in inference mode so that the forward can still update it.
        self.read_only_inference_buffers = False
        self._tracker = (
            _make_write_tracker()
            if buffer_restore == BufferRestore.ON_WRITE
            else None
        )

    def track_new_state(self):
        """Capture modules and trainable parameters not tracked yet."""
        # Capture only additions. The first snapshot must still restore
        # existing buffers to their values before the eager forward.
        modules = [m for m in self._model.modules() if id(m) not in self._seen]
        self._seen.update(id(m) for m in modules)
        # Previously tracked parameters already have gradients disabled.
        trainable = [p for p in self._model.parameters() if p.requires_grad]
        if not (modules or trainable):
            return
        snapshots = (
            []
            if self._buffer_restore == BufferRestore.OFF
            else _snapshot_buffer_values(
                modules, copy_now=self._buffer_restore == BufferRestore.COPY
            )
        )
        self._records.extend(snapshots)
        if self._tracker is not None:
            self._tracker.track(snapshots)
        if self._restore.enter_context(
            _preserve_modules(modules, trainable, snapshots)
        ):
            self.read_only_inference_buffers = True

    @contextlib.contextmanager
    def watch_writes(self):
        """Copy buffers on their first write while the eager probe runs."""
        if self._tracker is None:
            yield
            return
        with self._tracker:
            yield


@contextlib.contextmanager
def preserve_model_state(
    model, buffer_restore: BufferRestore = BufferRestore.ON_WRITE
):
    """Keep original bindings, including aliases, without copying weights.

    Yields the `ModelState` that the exporter drives during export.
    """
    with contextlib.ExitStack() as restore:
        state = ModelState(model, BufferRestore(buffer_restore), restore)
        state.track_new_state()
        yield state


@contextlib.contextmanager
def _preserve_modules(modules, trainable, snapshots):
    # Frozen ScriptModules can have no training attribute.
    modes = [(module, getattr(module, "training", None)) for module in modules]
    # items() and `in`, not iteration: scripted modules' mappings lack it.
    slots = [
        (mapping, dict(mapping.items()))
        for module, _ in modes
        for mapping in (module._parameters, module._buffers)
    ]
    attributes = [(module, dict(vars(module))) for module, _ in modes]
    # RNNBase caches parameter references outside the registration maps.
    # A forward with named weights can rebuild both lists during tracing.
    recurrent_caches = [
        (module, name, getattr(module, name))
        for module, _ in modes
        if isinstance(module, torch.nn.RNNBase)
        for name in ("_flat_weights", "_flat_weight_refs")
        if hasattr(module, name)
    ]

    def restore_grads():
        # Inference parameters allow enabling gradients only in inference
        # mode. Uninitialized parameters reject is_inference() entirely.
        with torch.inference_mode():
            for param in trainable:
                guarded(setattr, param, "requires_grad", True)

    def restore_modes():
        # train() recurses and would overwrite mixed train/eval modes.
        for module, training in modes:
            if training is not None:
                module.training = training

    # ExitStack runs every step even when one raises, last registered first.
    def guarded(step, *args):
        # Keep restoring independent state and preserve the original error.
        try:
            step(*args)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            LOGGER.warning(
                "could not restore model state after export: %s", exc
            )

    with contextlib.ExitStack() as restore:
        restore.callback(guarded, restore_modes)
        restore.callback(guarded, restore_grads)
        originals = {}
        restore.callback(guarded, _restore_attribute_wrappers, attributes)
        restore.callback(guarded, _restore_registrations, slots, originals)
        restore.callback(guarded, _restore_recurrent_caches, recurrent_caches)
        restore.callback(guarded, _restore_buffer_values, snapshots)
        read_only = _enable_buffer_updates(modules, originals)
        for param in trainable:
            param.requires_grad = False
        yield read_only
