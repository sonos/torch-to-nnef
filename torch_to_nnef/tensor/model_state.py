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
    restored in every case, as that costs no copy, and so are each module's
    registrations and plain attributes, except setup the forward does once
    (building or filling a layer or a cache with a flag saying so), which
    stays with its buffer values so the model keeps matching the export.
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


def _restore_recurrent_caches(recurrent_caches):
    for module, name, cache in recurrent_caches:
        setattr(module, name, cache)


def _enable_buffer_updates(modules, originals):
    # A normal eager forward cannot update an inference tensor in place.
    # Give it a writable alias with the same storage, offset and strides.
    # Every restore mode needs it, OFF included: the probe runs outside
    # inference mode even when the model was built inside it. Fills
    # `originals` with each view's buffer, by the view's id.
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
    for module in modules:
        for name, value in list(module._buffers.items()):
            if id(value) in views:
                view = views[id(value)]
                originals[id(view)] = value
                module._buffers[name] = view


# Attributes restored on their own: modes and RNN weight caches.
_EXPORTER_ATTRIBUTES = frozenset(
    ("training", "_flat_weights", "_flat_weight_refs")
)

# Values compared by equality: a forward may rebuild them on every call.
_VALUE_TYPES = (
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    type(None),
    torch.Size,
    torch.dtype,
    torch.device,
)


def _module_state(module):
    """A module's plain attributes and registrations, by name."""
    attributes = {
        name: value
        for name, value in vars(module).items()
        if name not in _EXPORTER_ATTRIBUTES
    }
    return (
        attributes,
        dict(module._parameters),
        dict(module._buffers),
        dict(module._modules),
    )


def _unwrapped(value):
    # The exporter wraps tensors in place after the probe: see through it.
    while True:
        if isinstance(value, NamedTensor):
            value = value._fp_tensor
        elif isinstance(value, OpaqueTensorRef):
            value = value.opaque_tensor
        else:
            return value


def _same_value(value, other) -> bool:
    value = _unwrapped(value)
    if value is other:
        return True
    if (
        isinstance(value, torch.Tensor)
        and type(other) in (bool, int, float)
        and _has_data(value)
        and value.dim() == 0
    ):
        # JIT tracing reads sizes, such as x.shape[0], as 0-dim tensors.
        return bool(value.item() == other)
    if type(value) is not type(other):
        return False
    # Containers a forward rebuilds each call, such as a shape it records.
    if isinstance(value, (tuple, list)):
        return len(value) == len(other) and all(
            _same_value(item, other_item)
            for item, other_item in zip(value, other)  # noqa: B905
        )
    if isinstance(value, dict):
        return value.keys() == other.keys() and all(
            _same_value(item, other[key]) for key, item in value.items()
        )
    return isinstance(value, _VALUE_TYPES) and bool(value == other)


def _same_state(state, other) -> bool:
    return all(
        mapping.keys() == other_mapping.keys()
        and all(
            _same_value(value, other_mapping[name])
            for name, value in mapping.items()
        )
        # Both are the four mappings of `_module_state`.
        for mapping, other_mapping in zip(state, other)  # noqa: B905
    )


def _apply_state(module, state, originals):
    attributes, parameters, buffers, modules = state
    # Writable views of inference buffers go back to the buffers.
    buffers = {
        name: originals.get(id(value), value) for name, value in buffers.items()
    }
    current = vars(module)
    for name in [name for name in current if name not in attributes]:
        if name not in _EXPORTER_ATTRIBUTES:
            del current[name]
    for name, value in attributes.items():
        if current.get(name, _MISSING) is not value:
            current[name] = value
    for mapping, saved in (
        (module._parameters, parameters),
        (module._buffers, buffers),
        (module._modules, modules),
    ):
        for name in [name for name in mapping if name not in saved]:
            del mapping[name]
        mapping.update(saved)


_MISSING = object()


def _did_setup(module, before, after_probe) -> bool:
    """Tell whether the eager probe did setup that the module keeps.

    The eager probe is the first real call, and the second call is the JIT
    trace, or a second eager forward for torch.export, which runs no Python
    side effect on the module. A module the probe changed and the second
    call left as the probe made it did setup there, such as building a
    layer or a cache with a flag saying so. A module whose state changed
    again keeps per-call state, such as a step counter or a reassigned
    buffer. With no second call, after_probe is None and nothing is setup.
    """
    return (
        after_probe is not None
        and not _same_state(after_probe, before)
        and _same_state(_module_state(module), after_probe)
    )


def _restore(records, snapshots, recurrent_caches, originals):
    """Put each module back as before the export, or as the probe left it.

    A module that did setup keeps it, buffer values included, as a forward
    can fill a cache in place: the model still matches the exported graph
    and does not rebuild it with new random weights. Any other module goes
    back to its state before the export: buffer values, attributes and
    registrations together. Either way the exporter's own wrappers come
    off. Values are rebound, not copied: an attribute's object that a
    forward mutates in place, such as a list, keeps the change. A child
    the probe created has no state from before its first call: it stays
    as the probe left it.
    """
    targets = []
    for module, before, after_probe in records:
        try:
            setup = _did_setup(module, before, after_probe)
        except Exception:  # pylint: disable=broad-exception-caught
            setup = False
        targets.append((module, after_probe if setup else before, setup))
    kept = {
        id(value)
        for _, state, setup in targets
        if setup
        for value in state[2].values()
    }
    _restore_buffer_values(
        [record for record in snapshots if id(record[0]) not in kept]
    )
    try:
        _restore_recurrent_caches(recurrent_caches)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        LOGGER.warning("could not restore RNN weight caches: %s", exc)
    for module, state, _ in targets:
        # One module failing to restore must not stop the others.
        try:
            _apply_state(module, state, originals)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            LOGGER.warning(
                "could not restore the state of a %s after export: %s",
                type(module).__name__,
                exc,
            )


class ModelState:
    """Track what an export may change on a model, to restore it on exit.

    Created by `preserve_model_state`. The exporter calls
    `track_new_state` after a forward that may register new children,
    `watch_writes` around eager forwards, `probe_done` right after the
    eager probe, and `forward_repeated` once a second call ran the forward
    on the same modules.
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
        self._module_records = []
        self._after_probe = []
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
        self._module_records.extend(
            self._restore.enter_context(
                _preserve_modules(modules, trainable, snapshots)
            )
        )

    def probe_done(self) -> bool:
        """Record each module as the eager probe left it.

        Returns whether the probe changed any module: only then can the
        second call tell setup from per-call state.
        """
        self._after_probe = [
            (record, _module_state(record[0]))
            for record in self._module_records
        ]
        return any(
            not _same_state(state, record[1])
            for record, state in self._after_probe
        )

    def forward_repeated(self):
        """Compare with the probe at exit: see `_did_setup`.

        Without this call, such as when the export fails before the second
        call, every module goes back to its state before the export.
        """
        for record, state in self._after_probe:
            record[2] = state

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
    # Per module: its state before any forward, then after the eager probe.
    # Scripted modules keep compiled state that no forward rebinds.
    records = [
        [module, _module_state(module), None]
        for module, _ in modes
        if not isinstance(module, torch.jit.ScriptModule)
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
        originals = {}
        restore.callback(
            guarded, _restore, records, snapshots, recurrent_caches, originals
        )
        _enable_buffer_updates(modules, originals)
        for param in trainable:
            param.requires_grad = False
        yield records
