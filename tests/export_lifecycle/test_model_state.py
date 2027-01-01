"""Exports leave the caller's buffers, gradients and modes as they were."""

import operator

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tests.export_lifecycle._helpers import (
    LateScale,
    _BuildsCacheOnce,
    _fail,
)
from torch_to_nnef import (
    BufferRestore,
    Frontend,
    KhronosNNEF,
    TractNNEF,
    export_model_to_nnef,
)
from torch_to_nnef.exceptions import (
    T2NErrorNotImplemented,
)
from torch_to_nnef.tensor import model_state
from torch_to_nnef.tensor.named import NamedTensor
from torch_to_nnef.torch_graph import jit_utils
from torch_to_nnef.utils import torch_version

_requires_write_tracking = pytest.mark.skipif(
    not model_state._write_tracking_supported(),
    reason="on_write restores no buffer value without write tracking",
)


@pytest.mark.parametrize(
    "frontend",
    [
        Frontend.JIT,
        pytest.param(
            Frontend.TORCH_EXPORT,
            marks=pytest.mark.skipif(
                torch_version() < "2.6.0", reason="requires torch.export"
            ),
        ),
    ],
)
def test_model_reusable_after_export(tmp_path, frontend, monkeypatch):
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4), nn.BatchNorm1d(4))
    model[1].weight = model[0].weight
    model[0].bias.requires_grad_(False)
    model[2].eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    params = list(model.parameters())
    grads = [p.requires_grad for p in params]
    buffers = list(model.buffers())
    modes = [m.training for m in model.modules()]
    x = torch.randn(3, 4)
    target = TractNNEF.latest()

    def export():
        export_model_to_nnef(
            model, x, tmp_path / "model.nnef", target, frontend=frontend
        )

    def check_state():
        assert [m.training for m in model.modules()] == modes
        assert [p.requires_grad for p in model.parameters()] == grads
        assert [id(p) for p in model.parameters()] == list(map(id, params))
        assert [id(b) for b in model.buffers()] == list(map(id, buffers))
        assert model[0].weight is model[1].weight

    export()
    check_state()
    with monkeypatch.context() as patch:
        patch.setattr(target, "post_export", _fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            export()
    check_state()
    export()
    check_state()
    before = model[2].bias.detach().clone()
    model(x).sum().backward()
    optimizer.step()
    assert not torch.equal(before, model[2].bias)


@pytest.mark.parametrize("restore", ["on_write", "off"])
def test_state_built_once_stays_consistent(tmp_path, restore):
    model = _BuildsCacheOnce()
    target = TractNNEF.latest()
    target.check_io = False
    export_model_to_nnef(
        model,
        torch.ones(4),
        tmp_path / "model.nnef",
        target,
        restore_buffers=restore,
    )
    # The trace left the cache and its flag as the probe built them: setup.
    assert model.ready
    assert type(model.cache) is torch.Tensor
    assert tuple(model.cache.shape) == (4,)
    assert torch.equal(model(torch.ones(4)), torch.full((4,), 2.0))


def test_recurrent_cache_restored(tmp_path):
    model = nn.GRU(3, 3)
    weights = list(model._flat_weights)
    export_model_to_nnef(
        model, torch.randn(4, 2, 3), tmp_path / "rnn.nnef", TractNNEF.latest()
    )
    assert list(map(id, model._flat_weights)) == list(map(id, weights))


class Counter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("counter", torch.zeros(()))

    def forward(self, x):
        self.counter.add_(1)
        return x + 1


class AugmentedCounter(Counter):
    def forward(self, x):
        self.counter += 1
        return x + 1


@pytest.mark.parametrize("counter", [Counter, AugmentedCounter])
@pytest.mark.parametrize(
    "restore",
    [pytest.param("on_write", marks=_requires_write_tracking), "copy"],
)
@pytest.mark.parametrize("fail", [False, True])
def test_inplace_buffer_update_is_private(
    tmp_path, monkeypatch, fail, counter, restore
):
    model = counter()
    original = model.counter
    target = TractNNEF.latest()

    def export():
        export_model_to_nnef(
            model,
            torch.ones(2),
            tmp_path / "counter.nnef",
            target,
            restore_buffers=restore,
            frontend=Frontend.JIT,
        )

    if fail:
        monkeypatch.setattr(target, "post_export", _fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            export()
    else:
        export()
    assert model.counter is original
    assert original.item() == 0


@pytest.mark.skipif(torch_version() < "2.6.0", reason="requires torch.export")
def test_rejected_buffer_mutation_preserves_value(tmp_path):
    model = Counter()
    original = model.counter
    with pytest.raises(T2NErrorNotImplemented, match="BUFFER_MUTATION"):
        export_model_to_nnef(
            model,
            torch.ones(2),
            tmp_path / "counter.nnef",
            TractNNEF.latest(),
            frontend=Frontend.TORCH_EXPORT,
        )
    assert model.counter is original
    assert original.item() == 0


class Window(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("state", torch.zeros(4))
        self.register_buffer("head", self.state[:2])
        self.alias = self.state

    def forward(self, x):
        self.state.add_(x)
        return x + self.head.sum()


@_requires_write_tracking
def test_buffer_restore_keeps_views_and_aliases(tmp_path):
    model = Window()
    state, head = model.state, model.head
    export_model_to_nnef(
        model,
        torch.ones(4),
        tmp_path / "window.nnef",
        TractNNEF.latest(),
        frontend=Frontend.JIT,
    )
    assert model.state is state and model.head is head and model.alias is state
    assert head.data_ptr() == state.data_ptr()
    assert not state.any()
    state.add_(1)
    assert head.sum().item() == 2


def test_lazy_module_exports(tmp_path):
    model = nn.Sequential(nn.Linear(4, 4), nn.LazyBatchNorm1d()).eval()
    export_model_to_nnef(
        model, torch.randn(3, 4), tmp_path / "lazy.nnef", TractNNEF.latest()
    )


@pytest.mark.skipif(torch_version() < "2.6.0", reason="requires torch.export")
def test_fake_weight_export_does_not_copy_buffers(tmp_path, monkeypatch):
    monkeypatch.setattr(model_state, "_snapshot_buffer_values", _fail)
    model = nn.BatchNorm1d(4).eval()
    target = TractNNEF.latest()
    target.check_io = False  # no eager reference outputs to compare
    export_model_to_nnef(
        model,
        torch.randn(3, 4),
        tmp_path / "bn.nnef",
        target,
        frontend=Frontend.TORCH_EXPORT,
        skip_eager_forward=True,
    )


class DataCounter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("counter", torch.zeros(4))

    def forward(self, x):
        self.counter.data.add_(1)
        return x + 1


@_requires_write_tracking
@pytest.mark.parametrize("inference", [False, True])
def test_buffer_restore_without_version_counter(tmp_path, inference):
    """`.data` updates and inference tensors bypass the version counter."""
    if inference:
        with torch.inference_mode():
            model = Counter()
    else:
        model = DataCounter()
    export_model_to_nnef(
        model,
        torch.ones(2) if inference else torch.ones(4),
        tmp_path / "counter.nnef",
        TractNNEF.latest(),
        frontend=Frontend.JIT,
    )
    assert not model.counter.any()


def test_view_buffer_snapshot_copies_only_the_view(monkeypatch):
    big = torch.zeros(1000)
    module = nn.Module()
    module.register_buffer("head", big[:2])
    clones = []
    clone = torch.Tensor.clone

    def counting_clone(tensor, *args, **kwargs):
        clones.append(tensor.numel())
        return clone(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", counting_clone)
    snapshots = model_state._snapshot_buffer_values([module])
    assert clones == [2]
    big[:2] = 5
    model_state._restore_buffer_values(snapshots)
    assert not big.any()


class GrowingCache(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("cache", torch.zeros(4))
        self.linear = nn.Linear(4, 4)

    def forward(self, x):
        self.cache.data = torch.cat([self.cache, x])
        return self.linear(x)


@_requires_write_tracking
def test_buffer_shape_change_is_restored(tmp_path):
    model = GrowingCache().train()
    cache = model.cache
    # Tracing rejects the rebinding; the eager forward already grew the cache.
    with pytest.raises(Exception, match="TensorRef.data"):
        export_model_to_nnef(
            model,
            torch.ones(4),
            tmp_path / "cache.nnef",
            TractNNEF.latest(),
            frontend=Frontend.JIT,
        )
    assert model.cache is cache
    assert cache.shape == (4,) and not cache.any()
    assert model.training and model.linear.weight.requires_grad


def test_sparse_buffer_does_not_break_restore():
    module = nn.Module()
    module.register_buffer("adj", torch.eye(3).to_sparse())
    module.register_buffer("dense", torch.zeros(3))
    snapshots = model_state._snapshot_buffer_values([module])
    module.dense.add_(1)
    model_state._restore_buffer_values(snapshots)
    assert module.adj.is_sparse and not module.dense.any()


class EmptyCache(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("cache", torch.zeros(0))

    def forward(self, x):
        self.cache.data = torch.cat([self.cache, x])
        return x + 1


def test_empty_buffer_grown_by_forward_is_restored():
    module = EmptyCache()
    snapshots = model_state._snapshot_buffer_values([module])
    module(torch.ones(4))
    model_state._restore_buffer_values(snapshots)
    assert module.cache.shape == (0,)


class LateBuffer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)
        self.built = False

    def forward(self, x):
        if not self.built:
            self.register_buffer("table", torch.ones(4))
            self.built = True
        return self.linear(x) + self.table


def test_registrations_added_by_forward_are_kept_unwrapped(tmp_path):
    model = LateBuffer()
    export_model_to_nnef(
        model, torch.randn(2, 4), tmp_path / "late.nnef", TractNNEF.latest()
    )
    assert type(model.table) is torch.Tensor
    model(torch.randn(2, 4))


@pytest.mark.parametrize("inference", [False, True])
def test_lazy_module_stays_trainable(tmp_path, inference):
    model = nn.Sequential(nn.LazyLinear(3))
    with torch.inference_mode(inference):
        export_model_to_nnef(
            model, torch.randn(2, 4), tmp_path / "lazy.nnef", TractNNEF.latest()
        )
    weight = model[0].weight
    assert not weight.is_inference() and weight.requires_grad
    model(torch.randn(2, 4)).sum().backward()
    assert weight.grad is not None


@pytest.mark.skipif(torch_version() < "2.6.0", reason="requires torch.export")
def test_check_io_forward_keeps_buffer_snapshots(tmp_path, monkeypatch):
    """The output check may run the real model, even without eager forward."""
    monkeypatch.setattr(model_state, "_snapshot_buffer_values", _fail)
    with pytest.raises(RuntimeError, match="injected failure"):
        export_model_to_nnef(
            Counter(),
            torch.ones(2),
            tmp_path / "counter.nnef",
            TractNNEF.latest(),
            frontend=Frontend.TORCH_EXPORT,
            skip_eager_forward=True,
        )


@_requires_write_tracking
def test_restore_failure_does_not_fail_export(tmp_path, monkeypatch, caplog):
    def broken_copy(self, *args, **kwargs):
        raise TypeError("copy not supported")

    model = Counter()
    original = model.counter
    target = TractNNEF.latest()
    path = tmp_path / "counter.nnef"
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "copy_", broken_copy, raising=True)
        try:
            exported = export_model_to_nnef(
                model, torch.ones(2), path, target, frontend=Frontend.JIT
            )
        except RuntimeError as exc:
            pytest.skip(f"copy_ needed before the restore: {exc}")
    assert exported.exists()
    assert model.counter is original
    assert "could not restore" in caplog.text


def test_unchanged_nan_buffer_preserves_pending_backward(tmp_path):
    model = nn.ReLU()
    model.register_buffer("scale", torch.tensor([2.0, float("nan")]))
    x = torch.ones(2, requires_grad=True)
    loss = (x * model.scale).sum()

    export_model_to_nnef(
        model,
        x.detach(),
        tmp_path / "relu.nnef",
        TractNNEF.latest(),
        frontend=Frontend.JIT,
    )

    loss.backward()
    assert x.grad[0] == 2 and x.grad[1].isnan()


@_requires_write_tracking
@pytest.mark.parametrize("size", [2, 4])
def test_failed_export_restores_rebound_buffer_view(tmp_path, size):
    class Rebind(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("base", torch.arange(6.0))
            self.register_buffer("view", self.base[1::3])

        def forward(self, x):
            self.view.data = self.view.clone() if size == 2 else x.clone()
            raise RuntimeError("failed after rebinding")

    model = Rebind()
    view = model.view
    with pytest.raises(RuntimeError, match="failed after rebinding"):
        export_model_to_nnef(
            model,
            torch.ones(size),
            tmp_path / "view.nnef",
            TractNNEF.latest(),
            frontend=Frontend.JIT,
        )
    assert model.view is view
    assert view.is_set_to(model.base[1::3])
    model.base.add_(1)
    assert view.tolist() == [2.0, 5.0]


def test_quantized_buffer_restored_without_is_set_to():
    model = nn.Module()
    buf = torch.quantize_per_tensor(torch.ones(2), 0.1, 0, torch.qint8)
    model.register_buffer("buf", buf)
    # A write outside any forward is only covered by an up-front copy.
    with model_state.preserve_model_state(
        model, model_state.BufferRestore.COPY
    ):
        buf.copy_(
            torch.quantize_per_tensor(torch.zeros(2), 0.1, 0, torch.qint8)
        )
    assert torch.equal(buf.dequantize(), torch.ones(2))


def test_early_failure_restores_lazy_and_regular_gradients(tmp_path):
    class EarlyFailure(nn.Module):
        def __init__(self):
            super().__init__()
            self.lazy = nn.LazyLinear(2)
            self.linear = nn.Linear(2, 2)

        def forward(self, x):
            raise RuntimeError("before materialization")

    model = EarlyFailure()
    with pytest.raises(RuntimeError, match="before materialization"):
        export_model_to_nnef(
            model, torch.ones(2, 2), tmp_path / "lazy.nnef", TractNNEF.latest()
        )
    assert model.lazy.has_uninitialized_params()
    assert all(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("fail", [False, True])
def test_inference_parameter_grad_flags(tmp_path, monkeypatch, fail):
    with torch.inference_mode():
        model = nn.Linear(2, 2)
        model.bias.requires_grad = False
    target = TractNNEF.latest()

    def export():
        export_model_to_nnef(
            model, torch.ones(2, 2), tmp_path / "linear.nnef", target
        )

    if fail:
        monkeypatch.setattr(target, "post_export", _fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            export()
    else:
        export()
    assert model.weight.requires_grad and not model.bias.requires_grad


def test_failed_grad_restore_does_not_skip_other_parameters(caplog):
    class RejectRestore(nn.Parameter):
        def __setattr__(self, name, value):
            if name == "requires_grad" and value:
                raise RuntimeError("gradient flag is locked")
            super().__setattr__(name, value)

    model = nn.Linear(2, 2)
    model.weight = RejectRestore(model.weight.detach())
    with (
        pytest.raises(RuntimeError, match="injected failure"),
        model_state.preserve_model_state(model),
    ):
        _fail()
    assert model.bias.requires_grad
    assert "gradient flag is locked" in caplog.text


@pytest.mark.parametrize("placeholder", [False, True])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("frontend", [Frontend.JIT, Frontend.TORCH_EXPORT])
def test_materialized_buffer_supports_backward(
    tmp_path, monkeypatch, placeholder, fail, frontend
):
    if frontend == Frontend.TORCH_EXPORT and torch_version() < "2.6.0":
        pytest.skip("requires torch.export")
    model = LateScale(placeholder)
    target = TractNNEF.latest()

    def export():
        export_model_to_nnef(
            model,
            torch.ones(2, 4),
            tmp_path / "scale.nnef",
            target,
            frontend=frontend,
        )

    if fail:
        monkeypatch.setattr(target, "post_export", _fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            export()
    else:
        export()
    assert model.built and type(model.scale) is torch.Tensor
    x = torch.ones(2, 4, requires_grad=True)
    model(x).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


class _CounterWithLargeState(nn.Module):
    """A counter the forward updates next to a large read-only buffer."""

    def __init__(self):
        super().__init__()
        self.register_buffer("counter", torch.zeros(()))
        self.register_buffer("table", torch.randn(256, 4))

    def forward(self, x):
        self.counter.add_(1)
        return x + self.table[0]


def _spy_records(monkeypatch):
    records = []
    snapshot = model_state._snapshot_buffer_values

    def spy(modules, copy_now=True):
        result = snapshot(modules, copy_now)
        records.extend(result)
        return result

    monkeypatch.setattr(model_state, "_snapshot_buffer_values", spy)
    return records


def _copied(records):
    return sorted(
        tuple(record[0].shape) for record in records if record[2] is not None
    )


@pytest.mark.parametrize(
    ("restore", "copied", "counter"),
    [
        pytest.param(
            BufferRestore.ON_WRITE, [()], 0, marks=_requires_write_tracking
        ),
        ("copy", [(), (256, 4)], 0),
        ("off", [], None),
    ],
)
def test_restore_buffers_copies_only_what_it_needs(
    tmp_path, monkeypatch, restore, copied, counter
):
    records = _spy_records(monkeypatch)
    model = _CounterWithLargeState()
    original = model.counter
    target = TractNNEF.latest()
    target.check_io = False
    export_model_to_nnef(
        model,
        torch.ones(2, 4),
        tmp_path / "counter.nnef",
        target,
        frontend=Frontend.JIT,
        restore_buffers=restore,
    )
    # Registrations are restored either way; only the values depend on it.
    assert model.counter is original
    assert _copied(records) == copied
    if counter is None:
        assert original.item() > 0
    else:
        assert original.item() == counter


@_requires_write_tracking
def test_on_write_sees_writes_through_data_and_views(tmp_path, monkeypatch):
    class Aliased(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("state", torch.zeros(4))
            self.register_buffer("table", torch.ones(64, 4))

        def forward(self, x):
            self.state.data.add_(1)
            self.state[:2].mul_(3)
            return x + self.state + self.table[0]

    records = _spy_records(monkeypatch)
    model = Aliased()
    target = TractNNEF.latest()
    target.check_io = False
    export_model_to_nnef(model, torch.ones(4), tmp_path / "model.nnef", target)
    assert _copied(records) == [(4,)]
    assert torch.equal(model.state, torch.zeros(4))


class _CounterWithUnusedState(nn.Module):
    """Meta-safe forward: the large buffer is registered but never read."""

    def __init__(self):
        super().__init__()
        self.register_buffer("counter", torch.zeros(()))
        self.register_buffer("table", torch.randn(256, 4))

    def forward(self, x):
        self.counter.add_(1)
        return x + 1


@_requires_write_tracking
def test_on_write_watches_the_meta_forward(tmp_path, monkeypatch):
    records = _spy_records(monkeypatch)
    model = _CounterWithUnusedState()
    target = TractNNEF.latest()
    target.check_io = False
    export_model_to_nnef(
        model,
        torch.ones(2, 4),
        tmp_path / "counter.nnef",
        target,
        frontend=Frontend.JIT,
        skip_eager_forward=True,
    )
    # The meta forward still updates the real counter, and is watched; the
    # trace writes to NamedTensor clones only. The table is never copied.
    assert _copied(records) == [()]
    assert model.counter.item() == 0


@pytest.mark.skipif(torch_version() < "2.6.0", reason="requires torch.export")
@_requires_write_tracking
def test_fake_weight_probe_with_check_copies_nothing(tmp_path, monkeypatch):
    # The Khronos check runs the model for its reference outputs, on
    # NamedTensors: the large buffer never needs a copy.
    records = _spy_records(monkeypatch)
    model = nn.Linear(4, 3).eval()
    model.register_buffer("table", torch.randn(256, 4))
    export_model_to_nnef(
        model,
        torch.ones(2, 4),
        tmp_path / "linear.nnef",
        KhronosNNEF.latest(),
        frontend=Frontend.TORCH_EXPORT,
        skip_eager_forward=True,
    )
    assert records
    assert _copied(records) == []


def test_off_updates_buffers_of_an_inference_model(tmp_path):
    with torch.inference_mode():
        model = _CounterWithUnusedState()
    target = TractNNEF.latest()
    target.check_io = False
    export_model_to_nnef(
        model,
        torch.ones(2, 4),
        tmp_path / "counter.nnef",
        target,
        frontend=Frontend.JIT,
        restore_buffers="off",
    )
    assert model.counter.is_inference()
    assert model.counter.item() == 1


class _ReplacesInferenceBuffers(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("first", torch.zeros(2))
        self.register_buffer("second", torch.zeros(2))

    def forward(self, x):
        # Freeing the writable alias of `first` lets the next tensor take
        # its id.
        self.first = x + 1
        self.second = x + 2
        return x


def test_tensors_assigned_over_inference_buffers_are_kept():
    with torch.inference_mode():
        model = _ReplacesInferenceBuffers()
    first, second = model.first, model.second
    with model_state.preserve_model_state(model):
        model(torch.ones(2))
    assert model.first is not first
    assert model.second is not second
    assert torch.equal(model.first, torch.full((2,), 2.0))
    assert torch.equal(model.second, torch.full((2,), 3.0))


class _WritesQuantizedBuffer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "last",
            torch.quantize_per_tensor(torch.zeros(4), 0.1, 0, torch.quint8),
        )

        self.modes = []

    def forward(self, x):
        self.modes.append(torch.is_inference_mode_enabled())
        self.last.copy_(torch.quantize_per_tensor(x, 0.1, 0, torch.quint8))
        return x * 2


def test_inference_buffer_without_alias_is_written_in_inference_mode(
    tmp_path,
):
    # A quantized buffer gets no writable alias: the probe runs once, in
    # inference mode, instead of failing or running twice.
    with torch.inference_mode():
        model = _WritesQuantizedBuffer()
    target = KhronosNNEF.latest()
    target.check_io = False
    export_model_to_nnef(model, torch.ones(4), tmp_path / "q.nnef", target)
    assert list(tmp_path.glob("q.nnef*"))
    assert model.modes[0] is True


class _ScalesInputInPlace(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(3, 3)

    def forward(self, x):
        x.mul_(2)
        return self.lin(x)


def test_export_inside_inference_mode_updates_inputs_in_place(tmp_path):
    target = KhronosNNEF.latest()
    target.check_io = False
    with torch.inference_mode():
        export_model_to_nnef(
            _ScalesInputInPlace().eval(),
            torch.ones(2, 3),
            tmp_path / "scale.nnef",
            target,
        )
    assert list(tmp_path.glob("scale.nnef*"))


def test_placeholder_registered_under_new_name_is_dropped():
    model = nn.Linear(2, 2)
    with model_state.preserve_model_state(model):
        # As a meta pass on the model itself would register it.
        model.register_buffer("table", torch.ones(4, device="meta"))
    assert "table" not in model._buffers


def test_inference_buffer_without_storage_stays_read_only():
    # A nested tensor cannot be aliased: it is left alone, and the other
    # inference buffers stay writable during the forward.
    with torch.inference_mode():
        model = _CounterWithUnusedState()
        ragged = torch.nested.nested_tensor([torch.ones(2), torch.ones(3)])
        model.register_buffer("ragged", ragged)
    with model_state.preserve_model_state(
        model, buffer_restore=model_state.BufferRestore.OFF
    ):
        model(torch.ones(4))
    assert model.ragged is ragged
    assert model.counter.is_inference()
    assert model.counter.item() == 1


class _WritesOnSecondCall(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("calls", torch.zeros(()))
        self.register_buffer("late", torch.zeros(()))

    def forward(self, x):
        if self.calls.item() > 0:
            self.late.add_(1)
        self.calls.add_(1)
        return x + 1


@_requires_write_tracking
def test_later_passes_never_write_real_buffers(tmp_path, caplog):
    # The trace runs on the exporter's NamedTensor copies: a write that
    # only happens from the second call never reaches the model.
    model = _WritesOnSecondCall()
    target = TractNNEF.latest()
    target.check_io = False
    export_model_to_nnef(model, torch.ones(2), tmp_path / "model.nnef", target)
    assert model.calls.item() == 0
    assert model.late.item() == 0
    assert "restore_buffers='copy'" not in caplog.text


def _count_named_clones(monkeypatch):
    calls = []
    clone = NamedTensor.clone

    def counting(self, *args, **kwargs):
        calls.append(self.nnef_name)
        return clone(self, *args, **kwargs)

    monkeypatch.setattr(NamedTensor, "clone", counting)
    return calls


def test_named_tensor_reads_copy_nothing(monkeypatch):
    calls = _count_named_clones(monkeypatch)
    real = torch.arange(6.0).reshape(2, 3)
    named = NamedTensor(real, nnef_name="w")
    assert torch.equal(named.sum(), real.sum())
    assert torch.equal(F.linear(torch.ones(1, 3), named), real.sum(1)[None])
    assert torch.equal(named.contiguous(), real)
    assert not calls


def test_export_reads_weights_without_copies(tmp_path, monkeypatch):
    # The trace and the output check read every weight: none is copied.
    calls = _count_named_clones(monkeypatch)
    export_model_to_nnef(
        nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2)).eval(),
        torch.randn(2, 4),
        tmp_path / "model.nnef",
        TractNNEF.latest(),
    )
    assert not calls


class _CastWindowStft(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(64))

    def forward(self, x):
        window = self.window.to(dtype=torch.float, device=x.device)
        return torch.stft(x, 64, 16, window=window, return_complex=True).abs()


def test_buffer_cast_to_its_own_dtype_stays_constant_data(tmp_path):
    # `.to()` to its own dtype returns the buffer itself, sharing its
    # memory: the STFT window must still reach the graph as constant data.
    export_model_to_nnef(
        _CastWindowStft().eval(),
        torch.randn(1, 400),
        tmp_path / "model.nnef",
        TractNNEF.latest(),
    )


@pytest.mark.parametrize(
    "write",
    [
        lambda n: n.add_(1),
        lambda n: operator.setitem(n, 0, 5.0),
        lambda n: operator.iadd(n, 1),
        lambda n: torch.add(n, 1, out=n),
        lambda n: F.hardtanh(n, 1.0, 2.0, inplace=True),
        lambda n: n[:2].add_(1),
        lambda n: n.view(3, 1).t().mul_(2),
        lambda n: n.unbind(0)[0].add_(1),
        lambda n: F.batch_norm(
            torch.randn(4, 3), n, torch.ones(3), training=True
        ),
        lambda n: torch.ops.aten.add_.Tensor(n, torch.ones(3)),
        lambda n: torch.ops.aten.add.out(n, 1, out=n),
    ],
    ids=[
        "inplace",
        "setitem",
        "iadd",
        "out",
        "inplace_kwarg",
        "slice_view",
        "transposed_view",
        "unbind_view",
        "running_stats",
        "op_overload",
        "op_overload_out",
    ],
)
def test_named_tensor_writes_never_reach_the_wrapped_tensor(write):
    # Reads share the wrapped memory, so every way to write it must land
    # on a copy: the trace and the output check run the model this way.
    real = torch.zeros(3)
    write(NamedTensor(real, nnef_name="w"))
    assert torch.equal(real, torch.zeros(3))


@pytest.mark.parametrize("bag", [False, True])
def test_embedding_max_norm_leaves_the_wrapped_weight(bag):
    # `max_norm` renormalizes the looked-up rows of the weight in place.
    real = torch.full((4, 3), 5.0)
    weight = NamedTensor(real, nnef_name="e")
    indices = torch.tensor([[0, 1]])
    if bag:
        F.embedding_bag(indices, weight, max_norm=1.0)
    else:
        F.embedding(indices, weight, max_norm=1.0)
    assert torch.equal(real, torch.full((4, 3), 5.0))


def test_expanded_weight_stays_a_view_of_a_small_copy():
    # `cls_token.expand(B, -1, -1)`: copying the expanded result would
    # allocate B rows. Only the small source is copied.
    real = torch.ones(1, 4)
    expanded = NamedTensor(real, nnef_name="c").expand(1000, 4)
    assert expanded.stride() == (0, 1)
    assert (
        expanded.untyped_storage().nbytes() == real.untyped_storage().nbytes()
    )
    assert expanded.untyped_storage().data_ptr() != real.data_ptr()


def test_without_write_tracking_on_write_restores_nothing(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(model_state, "_write_tracking_supported", lambda: False)
    records = _spy_records(monkeypatch)
    model = _CounterWithLargeState()
    target = TractNNEF.latest()
    target.check_io = False
    export_model_to_nnef(
        model, torch.ones(2, 4), tmp_path / "counter.nnef", target
    )
    # No copy at all, as before buffer restoring: only a warning.
    assert records == []
    assert model.counter.item() > 0
    assert "restore_buffers='copy'" in caplog.text


@_requires_write_tracking
def test_on_write_reports_an_unseen_write(caplog):
    model = nn.Module()
    model.register_buffer("state", torch.zeros(2))
    with model_state.preserve_model_state(model):
        # Outside watch_writes, as a write the probe did not make.
        model.state.add_(1)
    assert torch.equal(model.state, torch.ones(2))
    assert "restore_buffers='copy'" in caplog.text


class _ScriptedCounterWithBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("state", torch.zeros(3))

    def forward(self, x):
        self.state.add_(1.0)
        # A data-dependent branch, which hardening folds by running it.
        if bool(x.sum() > 0):
            return x + self.state
        return x - self.state


@_requires_write_tracking
def test_hardening_a_scripted_model_restores_its_buffers(tmp_path, caplog):
    model = jit_utils.jit_script(_ScriptedCounterWithBranch())
    target = KhronosNNEF.latest()
    target.check_io = False
    export_model_to_nnef(model, torch.ones(3), tmp_path / "s.nnef", target)
    assert torch.equal(model.state, torch.zeros(3))
    assert "restore_buffers='copy'" not in caplog.text


def test_copy_restores_writes_the_probe_missed(tmp_path):
    model = _WritesOnSecondCall()
    target = TractNNEF.latest()
    target.check_io = False
    export_model_to_nnef(
        model,
        torch.ones(2),
        tmp_path / "model.nnef",
        target,
        restore_buffers="copy",
    )
    assert model.calls.item() == 0
    assert model.late.item() == 0
