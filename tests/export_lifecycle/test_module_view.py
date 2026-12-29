"""Fake-weight probes run on a private view of the caller's modules."""

import collections
import functools
import os
import types
import weakref

import pytest
import torch
from torch import nn

from tests.export_lifecycle._helpers import (
    LateScale,
    _BuildsCacheOnce,
    _fail,
)
from torch_to_nnef import (
    BufferRestore,
    Frontend,
    TractNNEF,
    export_model_to_nnef,
)
from torch_to_nnef.model_wrapper import (
    ModuleViewEscapeError,
    isolated_module_view,
    module_view_isolates,
)
from torch_to_nnef.utils import torch_version


class _BuildsCacheFromInput(_BuildsCacheOnce):
    def forward(self, x):
        if not self.ready:
            self.cache = torch.ones_like(x)
            self.ready = True
        return x + self.cache


def test_state_built_without_eager_probe_stays_consistent(tmp_path):
    model = _BuildsCacheFromInput()
    target = TractNNEF.latest()
    target.check_io = False
    export_model_to_nnef(
        model,
        torch.ones(4),
        tmp_path / "model.nnef",
        target,
        skip_eager_forward=True,
    )
    # The trace built it: it stays next to its flag, unwrapped.
    assert model.ready
    assert type(model.cache) is torch.Tensor
    assert torch.equal(model(torch.ones(4)), torch.full((4,), 2.0))


@pytest.mark.skipif(torch_version() < "2.6.0", reason="requires torch.export")
@pytest.mark.parametrize("placeholder", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_fake_execution_keeps_caller_uninitialized(tmp_path, placeholder, fail):
    layer = LateScale(placeholder, fail=fail)
    model = nn.Sequential(layer)
    target = TractNNEF.latest()
    target.check_io = False

    def export():
        export_model_to_nnef(
            model,
            torch.ones(2, 4),
            tmp_path / "fake.nnef",
            target,
            frontend=Frontend.TORCH_EXPORT,
            skip_eager_forward=True,
        )

    if fail:
        with pytest.raises(RuntimeError, match="injected failure"):
            export()
    else:
        export()
    assert not layer.built and getattr(layer, "scale", None) is None
    assert ("scale" in layer._buffers) == placeholder
    layer.fail = False
    x = torch.ones(2, 4, requires_grad=True)
    model(x).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


@pytest.mark.skipif(torch_version() < "2.6.0", reason="requires torch.export")
def test_fake_probe_uses_private_shared_caches(tmp_path):
    class Cached(nn.Module):
        def __init__(self):
            super().__init__()
            self.cache = {"values": []}
            self.values = self.cache["values"]

        def forward(self, x):
            self.values.append(x)
            assert self.values is self.cache["values"]
            _fail()

    layer = Cached()
    model = nn.Sequential(layer, layer)
    target = TractNNEF.latest()
    target.check_io = False
    with pytest.raises(RuntimeError, match="injected failure"):
        export_model_to_nnef(
            model,
            torch.ones(2, 4),
            tmp_path / "cache.nnef",
            target,
            frontend=Frontend.TORCH_EXPORT,
            skip_eager_forward=True,
        )
    assert layer.cache == {"values": []}


@pytest.mark.parametrize("skip", [False, True])
def test_meta_probe_keeps_caller_cache_empty(tmp_path, monkeypatch, skip):
    class Cache(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", None)
            self.calls = []

        def forward(self, x):
            self.calls.append(x.device.type)
            if not x.is_meta:
                raise RuntimeError("force meta fallback")
            self.scale = torch.ones_like(x)
            return x * self.scale

    model = Cache()
    target = TractNNEF.latest()
    monkeypatch.setattr(target, "pre_trace", _fail)
    with pytest.raises(RuntimeError, match="injected failure"):
        export_model_to_nnef(
            model,
            torch.ones(2, 4),
            tmp_path / "cache.nnef",
            target,
            frontend=Frontend.JIT,
            skip_eager_forward=skip,
        )
    assert model.scale is None
    assert model.calls == ([] if skip else ["cpu"])


@pytest.mark.parametrize("frontend", [Frontend.JIT, Frontend.TORCH_EXPORT])
@pytest.mark.parametrize("fail", [False, True])
def test_late_child_keeps_trainable_parameters(
    tmp_path, monkeypatch, frontend, fail
):
    if frontend == Frontend.TORCH_EXPORT and torch_version() < "2.6.0":
        pytest.skip("requires torch.export")

    class LateChild(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = None

        def forward(self, x):
            if self.layer is None:
                self.layer = nn.Linear(4, 3)
                self.layer.bias.requires_grad_(False)
            return self.layer(x)

    model = LateChild()
    target = TractNNEF.latest()

    def export():
        export_model_to_nnef(
            model,
            torch.ones(2, 4),
            tmp_path / "late.nnef",
            target,
            frontend=frontend,
        )

    if fail:
        monkeypatch.setattr(target, "post_export", _fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            export()
    else:
        export()
    weight = model.layer.weight
    assert type(weight) is nn.Parameter and weight.requires_grad
    assert not model.layer.bias.requires_grad
    model(torch.ones(2, 4)).sum().backward()
    assert torch.equal(weight.grad, torch.full_like(weight, 2.0))


@pytest.mark.skipif(torch_version() < "2.6.0", reason="requires torch.export")
@pytest.mark.parametrize("fail", [False, True])
def test_bound_hook_uses_private_owner(tmp_path, fail):
    class Hooked(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = []
            self.child = nn.ReLU()
            self.child.register_forward_pre_hook(self.remember)

        def remember(self, module, inputs):
            self.seen.append(inputs[0])

        def forward(self, x):
            out = self.child(x)
            if fail:
                _fail()
            return out

    model = Hooked()
    target = TractNNEF.latest()
    target.check_io = False

    def export():
        export_model_to_nnef(
            model,
            torch.ones(2, 4),
            tmp_path / "hook.nnef",
            target,
            frontend=Frontend.TORCH_EXPORT,
            skip_eager_forward=True,
        )

    if fail:
        with pytest.raises(RuntimeError, match="injected failure"):
            export()
    else:
        export()
    assert model.seen == []
    x = torch.ones(2, 4)
    model.child(x)
    assert model.seen[0] is x


class ScriptedProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return x + 1


def test_scripted_meta_probe_has_private_state():
    from torch_to_nnef.model_wrapper import infer_outputs_via_forward
    from torch_to_nnef.torch_graph.jit_utils import jit_script

    model = jit_script(ScriptedProbe())
    result = infer_outputs_via_forward(model, (torch.ones(2),), True)
    assert result.is_meta
    assert model.calls == 0


def test_jit_meta_probe_does_not_poison_real_trace(tmp_path):
    class Scale(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", None)

        def forward(self, x):
            if self.scale is None:
                self.scale = torch.ones_like(x)
            return x * self.scale

    model = Scale()
    target = TractNNEF.latest()
    target.check_io = False
    path = export_model_to_nnef(
        model,
        torch.ones(2, 4),
        tmp_path / "scale.nnef",
        target,
        frontend=Frontend.JIT,
        skip_eager_forward=True,
    )
    assert path.exists()
    x = torch.ones(2, 4, requires_grad=True)
    model(x).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


class _Double(nn.Module):
    def forward(self, weight):
        return weight * 2


class _ParametrizedConv(nn.Module):
    def __init__(self):
        super().__init__()
        # Any parametrization refuses copy(), as weight_norm does. This one
        # also exists on torch 1.13, which lacks parametrizations.weight_norm.
        self.conv = nn.Conv1d(2, 2, 3)
        nn.utils.parametrize.register_parametrization(
            self.conv, "weight", _Double()
        )

    def forward(self, x):
        return self.conv(x)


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
def test_parametrized_module_exports_without_eager_forward(tmp_path, frontend):
    # Parametrized modules refuse copy(): views must not depend on it.
    model = _ParametrizedConv().eval()
    x = torch.randn(1, 2, 8)
    expected = model(x)
    target = TractNNEF.latest()
    target.check_io = False
    export_model_to_nnef(
        model,
        x,
        tmp_path / "model.nnef",
        target,
        frontend=frontend,
        skip_eager_forward=True,
    )
    assert nn.utils.parametrize.is_parametrized(model.conv, "weight")
    assert torch.equal(model(x), expected)


def _hook_forward(record):
    # Mirrors accelerate's add_hook_to_module: forward becomes
    # partial(new_forward, module), calling the module's `_old_forward`.
    def new_forward(module, *args, **kwargs):
        record.append(module)
        return module._old_forward(*args, **kwargs)

    return new_forward


def test_view_rebinds_partial_forward():
    record = []
    layer = nn.Linear(2, 2)
    layer._old_forward = layer.forward
    layer.forward = functools.partial(_hook_forward(record), layer)
    view = isolated_module_view(layer)
    view._parameters["weight"] = nn.Parameter(torch.zeros(2, 2))
    view._parameters["bias"] = nn.Parameter(torch.zeros(2))
    assert torch.equal(view(torch.ones(1, 2)), torch.zeros(1, 2))
    assert record == [view]
    assert layer.weight.abs().sum() > 0


@pytest.mark.skipif(torch_version() < "2.6.0", reason="requires torch.export")
def test_fake_probe_never_runs_hooked_caller_module(tmp_path):
    record = []
    layer = nn.Linear(4, 3)
    layer._old_forward = layer.forward
    layer.forward = functools.partial(_hook_forward(record), layer)
    model = nn.Sequential(layer).eval()
    target = TractNNEF.latest()
    target.check_io = False
    export_model_to_nnef(
        model,
        torch.randn(2, 4),
        tmp_path / "model.nnef",
        target,
        frontend=Frontend.TORCH_EXPORT,
        skip_eager_forward=True,
    )
    assert record
    assert all(module is not layer for module in record)


class _ClosureForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("offset", torch.ones(1))
        owner = self

        def forward(x):
            # Reaches the module through a closure, not through `self`.
            return x + owner.offset

        self.forward = forward


@pytest.mark.skipif(torch_version() < "2.6.0", reason="requires torch.export")
def test_class_forward_closing_over_child_is_not_isolated(tmp_path):
    from torch_to_nnef.model_wrapper import infer_outputs_via_forward

    class Child(nn.Module):
        def forward(self, x):
            if not self.built:
                self.scale = torch.ones_like(x)
                self.built = True
            return x * self.scale

    child = Child()
    child.built = False
    child.register_buffer("scale", None)

    class Parent(nn.Module):
        def forward(self, x):
            return child(x)

    model = Parent()
    model.child = child
    assert not module_view_isolates(model)

    infer_outputs_via_forward(model, (torch.ones(4),), True)
    assert child.scale is None
    assert not child.built
    target = TractNNEF.latest()
    target.check_io = False
    path = export_model_to_nnef(
        model,
        torch.ones(4),
        tmp_path / "closure.nnef",
        target,
        frontend=Frontend.TORCH_EXPORT,
        skip_eager_forward=True,
    )
    assert path.is_file()
    assert child.scale is None
    assert not child.built


def test_closure_over_module_is_not_isolated():
    model = nn.Sequential(_ClosureForward())
    with pytest.raises(ModuleViewEscapeError, match="closes over a module"):
        isolated_module_view(model)
    assert not module_view_isolates(model)


@pytest.mark.skipif(torch_version() < "2.6.0", reason="requires torch.export")
def test_closure_forward_probe_keeps_buffer_snapshots(tmp_path, monkeypatch):
    from torch_to_nnef import export as export_module

    snapshots = []
    preserve = export_module.preserve_model_state

    def spy(model, buffer_restore):
        snapshots.append(buffer_restore)
        return preserve(model, buffer_restore=buffer_restore)

    monkeypatch.setattr(export_module, "preserve_model_state", spy)
    layer = _ClosureForward()
    model = nn.Sequential(layer).eval()
    target = TractNNEF.latest()
    target.check_io = False
    x = torch.randn(2, 4)
    path = export_model_to_nnef(
        model,
        x,
        tmp_path / "model.nnef",
        target,
        frontend=Frontend.TORCH_EXPORT,
        skip_eager_forward=True,
    )
    # The probe ran on the model itself, so its buffers must be restorable.
    assert snapshots == [BufferRestore.ON_WRITE]
    assert path.is_file()
    assert torch.equal(layer.offset, torch.ones(1))
    assert torch.equal(model(x), x + 1)


def _wrap_saved_forward(module, store):
    # A common monkeypatch: save the bound forward, then call it from a
    # closure. The closure holds only the method, never the module itself.
    saved = store(module.forward)

    def wrapped(*args):
        call = saved[0] if isinstance(saved, list) else saved
        if isinstance(call, functools.partial):
            return call(*args)
        return call(*args)

    module.forward = wrapped
    return module


@pytest.mark.parametrize(
    "store",
    [
        lambda method: method,
        lambda method: [method],
        lambda method: functools.partial(method),
    ],
    ids=["bound_method", "list_of_methods", "partial"],
)
def test_closure_over_saved_forward_is_not_isolated(store):
    model = nn.Sequential(_wrap_saved_forward(nn.Linear(2, 2), store))
    with pytest.raises(ModuleViewEscapeError, match="closes over a module"):
        isolated_module_view(model)
    assert not module_view_isolates(model)


def test_closure_over_unrelated_state_is_isolated():
    scale = [2.0]
    layer = nn.Linear(2, 2)

    def forward(x):
        return nn.functional.linear(x, layer_weight[0]) * scale[0]

    layer_weight = [torch.ones(2, 2)]
    layer.forward = forward
    assert module_view_isolates(nn.Sequential(layer))


_GLOBAL_SAVED_FORWARD = None


def _global_saved_forward(*args):
    return _GLOBAL_SAVED_FORWARD(*args)


def test_global_saved_forward_is_not_isolated(monkeypatch):
    layer = nn.Linear(2, 2)
    monkeypatch.setitem(globals(), "_GLOBAL_SAVED_FORWARD", layer.forward)
    layer.forward = _global_saved_forward
    assert not module_view_isolates(nn.Sequential(layer))


def _reads_os(x):
    return x if os.sep else -x


def _reads_attribute(x):
    # An attribute name, not the global of the same name.
    return x._GLOBAL_SAVED_FORWARD


@pytest.mark.parametrize("function", [_reads_os, _reads_attribute])
def test_names_a_function_does_not_load_are_not_searched(monkeypatch, function):
    # The model is reachable from `os` through `sys.modules` and this
    # test module, and from a global named like the attribute.
    layer = nn.Linear(2, 2)
    monkeypatch.setitem(globals(), "_GLOBAL_SAVED_FORWARD", layer)
    layer.fn = function
    assert module_view_isolates(nn.Sequential(layer))


def _global_in_lambda(*args):
    # The global is read by the lambda's own code, not by this function's.
    return (lambda: _GLOBAL_SAVED_FORWARD)()(*args)


def test_global_read_in_nested_code_is_not_isolated(monkeypatch):
    layer = nn.Linear(2, 2)
    monkeypatch.setitem(globals(), "_GLOBAL_SAVED_FORWARD", layer.forward)
    layer.forward = _global_in_lambda
    assert not module_view_isolates(nn.Sequential(layer))


class _Delegate:
    def __init__(self, target):
        self.target = target

    def __call__(self, *args):
        return self.target(*args)

    def run(self, *args):
        return self.target(*args)


@pytest.mark.parametrize(
    "replace",
    [lambda delegate: delegate, lambda delegate: delegate.run],
    ids=["callable_object", "helper_method"],
)
def test_callable_reaching_module_is_not_isolated(replace):
    layer, outer = nn.Linear(2, 2), nn.Identity()
    outer.forward = replace(_Delegate(layer))
    model = nn.Sequential(layer, outer)
    with pytest.raises(ModuleViewEscapeError, match="reaches a module"):
        isolated_module_view(model)
    assert not module_view_isolates(model)


@pytest.mark.parametrize(
    "refer",
    [weakref.ref, lambda module: types.SimpleNamespace(root=module)],
    ids=["weakref", "holder"],
)
def test_reference_to_parent_is_not_isolated(refer):
    layer, child = nn.Linear(2, 2), nn.Identity()
    model = nn.Sequential(layer, child)
    child.owner = refer(model)
    with pytest.raises(ModuleViewEscapeError, match="module of the exported"):
        isolated_module_view(model)
    assert not module_view_isolates(model)


_Pair = collections.namedtuple("_Pair", ["encoder"])


@pytest.mark.parametrize(
    "hold",
    [
        lambda module: collections.defaultdict(list, encoder=module),
        _Pair,
    ],
    ids=["defaultdict", "namedtuple"],
)
def test_container_subclass_holding_a_module_is_not_isolated(hold):
    layer, child = nn.Linear(2, 2), nn.Identity()
    child.registry = hold(layer)
    model = nn.Sequential(layer, child)
    with pytest.raises(ModuleViewEscapeError, match="reaches a module"):
        isolated_module_view(model)


_GLOBAL_CHILD = None


def _forward_through_global(self, x):
    return _GLOBAL_CHILD(x)


def test_method_reading_a_submodule_global_is_not_isolated(monkeypatch):
    # The owner is rebound to the view, but the global stays the caller's.
    root = nn.Sequential(nn.Linear(2, 2))
    monkeypatch.setitem(globals(), "_GLOBAL_CHILD", root[0])
    root.forward = types.MethodType(_forward_through_global, root)
    assert not module_view_isolates(root)


def test_set_holding_a_module_is_not_isolated():
    layer, child = nn.Linear(2, 2), nn.Identity()
    child.group = {layer}
    assert not module_view_isolates(nn.Sequential(layer, child))


def test_long_object_chain_does_not_exhaust_the_stack():
    chain = None
    for _ in range(5000):
        chain = types.SimpleNamespace(next=chain)
    layer = nn.Linear(2, 2)
    layer.chain = chain
    assert module_view_isolates(nn.Sequential(layer))


def test_nested_holder_of_parent_is_not_isolated():
    layer, child = nn.Linear(2, 2), nn.Identity()
    model = nn.Sequential(layer, child)
    child.ctx = types.SimpleNamespace(inner=types.SimpleNamespace(root=model))
    assert not module_view_isolates(model)


_HOLDER_MODULE = None


def _reads_module_attribute(x):
    return _HOLDER_MODULE.MODEL(x)


def test_model_read_through_a_python_module_is_not_isolated(monkeypatch):
    layer = nn.Linear(2, 2)
    holder = types.ModuleType("holder")
    holder.MODEL = layer
    monkeypatch.setitem(globals(), "_HOLDER_MODULE", holder)
    layer.fn = _reads_module_attribute
    assert not module_view_isolates(nn.Sequential(layer))


def test_holder_of_unrelated_state_is_isolated():
    layer = nn.Linear(2, 2)
    layer.config = types.SimpleNamespace(width=2, scale=torch.ones(1))
    assert module_view_isolates(nn.Sequential(layer))


def test_callable_hook_on_unrelated_state_is_isolated():
    layer = nn.Linear(2, 2)
    layer.register_forward_pre_hook(_Delegate(lambda inputs: inputs))
    assert module_view_isolates(nn.Sequential(layer))
