"""Preserve PyTorch module state across export and verification."""

import contextlib
import logging

import torch

from torch_to_nnef.tensor.named import NamedTensor
from torch_to_nnef.tensor.opaque import OpaqueTensor, OpaqueTensorRef

LOGGER = logging.getLogger(__name__)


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


def _snapshot_buffer_values(modules):
    """Copy each registered buffer once, before a forward may mutate it.

    The registered tensors stay in place, so attributes, views and parameters
    sharing them keep seeing one tensor. Only the buffer itself is copied,
    never the larger tensor it may be a view of. This holds one extra copy of
    the buffers for the duration of the export.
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
                    snapshots[id(value)] = (
                        value,
                        value.detach(),
                        value.clone(),
                    )
    return list(snapshots.values())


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
    for value, original, saved in snapshots:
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


def _enable_buffer_updates(modules, snapshots):
    # A normal eager forward cannot update an inference tensor in place.
    # Give it a writable alias with the same storage, offset and strides.
    with torch.inference_mode(False), torch.no_grad():
        views = {
            id(value): torch.empty(
                0, dtype=value.dtype, device=value.device
            ).set_(value)
            for value, _, _ in snapshots
            if getattr(value, "is_inference", lambda: False)()
            and not value.is_quantized
        }
    if views:
        for module in modules:
            for name, value in list(module._buffers.items()):
                if id(value) in views:
                    module._buffers[name] = views[id(value)]


@contextlib.contextmanager
def preserve_model_state(model, snapshot_buffers: bool = True):
    """Keep original bindings, including aliases, without copying weights."""
    seen = set()
    with contextlib.ExitStack() as restore:

        def track_new_state():
            # Capture only additions. The first snapshot must still restore
            # existing buffers to their values before the eager forward.
            modules = [m for m in model.modules() if id(m) not in seen]
            seen.update(id(m) for m in modules)
            # Previously tracked parameters already have gradients disabled.
            trainable = [p for p in model.parameters() if p.requires_grad]
            if modules or trainable:
                restore.enter_context(
                    _preserve_modules(modules, trainable, snapshot_buffers)
                )

        track_new_state()
        yield track_new_state


@contextlib.contextmanager
def _preserve_modules(modules, trainable, snapshot_buffers):
    # Frozen ScriptModules can have no training attribute.
    modes = [(module, getattr(module, "training", None)) for module in modules]
    mappings = [
        mapping
        for module, _ in modes
        for mapping in (module._parameters, module._buffers)
    ]
    slots = [(mapping, dict(mapping.items())) for mapping in mappings]
    # RNNBase caches parameter references outside the registration maps.
    # A forward with named weights can rebuild both lists during tracing.
    recurrent_caches = [
        (module, name, getattr(module, name))
        for module, _ in modes
        if isinstance(module, torch.nn.RNNBase)
        for name in ("_flat_weights", "_flat_weight_refs")
        if hasattr(module, name)
    ]
    snapshots = _snapshot_buffer_values(modules) if snapshot_buffers else []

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
        _enable_buffer_updates(modules, snapshots)
        for param in trainable:
            param.requires_grad = False
        yield
