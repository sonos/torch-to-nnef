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
    according to this setting. Parameter and buffer registrations, gradient
    flags and training modes are restored in every case, as that costs no
    copy.
    """

    ON_WRITE = "on_write"
    """Copy a buffer only when the eager probe is about to write to it.

    The eager probe is the only pass that runs on the model's plain
    buffers. Right after it, the exporter wraps every tensor as a
    NamedTensor. A NamedTensor shares its buffer's storage, but its
    `__torch_function__` hands each operation a clone, so in-place writes
    in the JIT trace and the output check land on that clone.
    torch.export traces on fake tensors. So memory grows only with the
    buffers the probe writes, usually a few small ones or none, and large
    read-only buffers such as GPTQ or AWQ quantized weights are never
    copied. Without an eager probe (`skip_eager_forward`, or a meta
    forward after a failed probe), nothing is copied.

    Writes are seen through PyTorch's dispatcher, at about 2 µs per
    operation of the probe only. Not seen, in the probe: writes through
    `tensor.numpy()`, raw pointers in a C extension, or a custom op that
    does not declare the inputs it mutates. Not caught, in later passes:
    writes that skip `__torch_function__`, such as a C extension or code
    under `torch._C.DisableTorchFunction`, which reach the real buffer. A
    missed write that updates the buffer's version counter is reported in
    a warning, without restoring. Use COPY for any of these.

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


def _restore_slots(slots, recurrent_caches):
    for mapping, original in slots:
        # The forward may register a cache once and remember it did, so
        # keep new entries; only take off the exporter's name wrapper.
        for name, tensor in list(mapping.items()):
            if original.get(name) is None and isinstance(tensor, NamedTensor):
                mapping[name] = tensor._fp_tensor
        for name, tensor in original.items():
            # A None placeholder can be initialized alongside a built flag.
            if tensor is not None or name not in mapping:
                mapping[name] = tensor
    for module, name, cache in recurrent_caches:
        setattr(module, name, cache)


def _enable_buffer_updates(modules):
    # A normal eager forward cannot update an inference tensor in place.
    # Give it a writable alias with the same storage, offset and strides.
    # Every restore mode needs it, OFF included: the probe runs outside
    # inference mode even when the model was built inside it.
    with torch.inference_mode(False), torch.no_grad():
        views = {
            id(value): torch.empty(
                0, dtype=value.dtype, device=value.device
            ).set_(value)
            for module in modules
            for value in module._buffers.values()
            if isinstance(value, torch.Tensor)
            and _has_data(value)
            and getattr(value, "is_inference", lambda: False)()
            and not value.is_quantized
        }
    if views:
        for module in modules:
            for name, value in list(module._buffers.items()):
                if id(value) in views:
                    module._buffers[name] = views[id(value)]
    return {id(view) for view in views.values()}


# Attributes the exporter itself changes around the probe.
_EXPORTER_ATTRIBUTES = frozenset(("training", "_flat_weights"))


def _plain_attributes(module):
    return {
        name: value
        for name, value in vars(module).items()
        if name not in _EXPORTER_ATTRIBUTES
    }


def _attributes_changed(module, before) -> bool:
    after = _plain_attributes(module)
    return after.keys() != before.keys() or any(
        after[name] is not value for name, value in before.items()
    )


def _keep_probe_registrations(modules, aliases):
    """Keep what the eager probe built in place of a registered tensor.

    A forward can build its state once: replace a placeholder buffer and
    set a flag saying it did. Restoring the old tensor would leave the
    flag pointing to an empty cache, so the tensor stays when the forward
    also changed a plain attribute of that module. A forward that only
    reassigns its state (`self.state = self.state + x`) changes no such
    attribute, and its original buffer is restored. Only the forward's
    own tensors are kept, never the exporter's wrappers, aliases or fake
    weights.
    """
    for module, before, slots in modules:
        if not _attributes_changed(module, before):
            continue
        _keep_registrations(slots, aliases)


def _keep_registrations(slots, aliases):
    for mapping, original in slots:
        for name, tensor in mapping.items():
            if (
                name in original
                and tensor is not original[name]
                # Exact types: NamedTensor and fake tensors are the exporter's.
                and type(tensor) in (torch.Tensor, torch.nn.Parameter)
                and id(tensor) not in aliases
                and _has_data(tensor)
            ):
                original[name] = tensor


class ModelState:
    """Track what an export may change on a model, to restore it on exit.

    Created by `preserve_model_state`. The exporter calls
    `track_new_state` after a forward that may register new children,
    `watch_writes` around the eager probe, and `keep_probe_registrations`
    once the eager probe is done.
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
        self._module_slots = []
        self._aliases = set()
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
        module_slots, aliases = self._restore.enter_context(
            _preserve_modules(modules, trainable, snapshots)
        )
        self._module_slots.extend(module_slots)
        self._aliases.update(aliases)

    def keep_probe_registrations(self):
        """Keep tensors the eager probe built over existing ones."""
        _keep_probe_registrations(self._module_slots, self._aliases)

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
    mappings = [
        mapping
        for module, _ in modes
        for mapping in (module._parameters, module._buffers)
    ]
    slots = [(mapping, dict(mapping.items())) for mapping in mappings]
    # Per module, with its plain attributes before any forward.
    module_slots = [
        (module, _plain_attributes(module), slots[2 * index : 2 * index + 2])
        for index, (module, _) in enumerate(modes)
    ]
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
        restore.callback(guarded, _restore_slots, slots, recurrent_caches)
        restore.callback(guarded, _restore_buffer_values, snapshots)
        aliases = _enable_buffer_updates(modules)
        for param in trainable:
            param.requires_grad = False
        yield module_slots, aliases
