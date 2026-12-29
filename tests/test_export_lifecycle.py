"""Exports preserve the caller's model and the last usable artifact."""

import collections
import errno
import functools
import os
import tarfile
import types
import weakref
from pathlib import Path

import pytest
import torch
from torch import nn

from torch_to_nnef import (
    BufferRestore,
    Frontend,
    KhronosNNEF,
    OnCheckFailure,
    TractNNEF,
    export_model_to_nnef,
)
from torch_to_nnef.exceptions import (
    T2NErrorInvalidArgument,
    T2NErrorIOPytorchTractNotISO,
    T2NErrorKhronosInterpreterDiffValue,
    T2NErrorKhronosNNEFModuleLoad,
    T2NErrorNotImplemented,
    T2NErrorTractCheckUnsupported,
    T2NErrorTractDownload,
)
from torch_to_nnef.inference_target import khronos
from torch_to_nnef.model_wrapper import (
    ModuleViewEscapeError,
    isolated_module_view,
    module_view_isolates,
)
from torch_to_nnef.nnef_io import publication, writer
from torch_to_nnef.tensor import model_state
from torch_to_nnef.torch_graph import jit_utils
from torch_to_nnef.utils import torch_version

_requires_write_tracking = pytest.mark.skipif(
    not model_state._write_tracking_supported(),
    reason="on_write restores no buffer value without write tracking",
)


def _fail(*args, **kwargs):
    raise RuntimeError("injected failure")


def _fail_check(*args, **kwargs):
    raise T2NErrorIOPytorchTractNotISO("injected check failure")


@pytest.mark.parametrize("compression", [None, 0, 1])
@pytest.mark.parametrize("failure", ["tensor", "graph", "verification"])
def test_failed_export_never_publishes(
    tmp_path, monkeypatch, compression, failure
):
    target = TractNNEF.latest()
    path = tmp_path / "model.nnef"

    def export():
        # Keeping applies to verification only; serialization never keeps.
        return export_model_to_nnef(
            nn.Linear(4, 3).eval(),
            torch.randn(2, 4),
            path,
            target,
            compression_level=compression,
            on_check_failure=OnCheckFailure.DISCARD,
        )

    if compression is not None:
        previous = export()
        original = previous.read_bytes()

    if failure == "verification":
        monkeypatch.setattr(target, "post_export", _fail)
    elif failure == "tensor":
        monkeypatch.setattr(writer, "write_nnef_tensor", _fail)
    else:
        monkeypatch.setattr(writer, "_print", _fail)
    with pytest.raises(RuntimeError, match="injected failure"):
        export()
    if compression is None:
        assert not list(tmp_path.iterdir())
    else:
        assert list(tmp_path.iterdir()) == [previous]
        assert previous.read_bytes() == original


def test_directory_reuse_preserves_existing_files(tmp_path):
    path = tmp_path / "model.nnef"
    path.mkdir(mode=0o700)
    target = TractNNEF.latest()

    def export(width):
        return export_model_to_nnef(
            nn.Linear(width, 3).eval(),
            torch.randn(2, width),
            path,
            target,
            compression_level=None,
        )

    assert export(4) == path
    assert path.stat().st_mode & 0o777 == 0o700
    (path / "export_contract.json").write_text("{}")
    before = {p.name: p.read_bytes() for p in path.iterdir()}
    with pytest.raises(T2NErrorInvalidArgument, match="must be empty"):
        export(5)
    assert {p.name: p.read_bytes() for p in path.iterdir()} == before


def test_nonempty_directory_rejected_before_forward(tmp_path):
    path = tmp_path / "model.nnef"
    path.mkdir()
    (path / "keep").write_text("user file")
    model = nn.Linear(4, 3)
    model.register_forward_pre_hook(_fail)
    with pytest.raises(T2NErrorInvalidArgument, match="must be empty"):
        export_model_to_nnef(
            model,
            torch.randn(2, 4),
            path,
            TractNNEF.latest(),
            compression_level=None,
        )
    assert [p.name for p in path.iterdir()] == ["keep"]


def test_existing_directory_is_written_in_place(tmp_path, monkeypatch):
    real = tmp_path / "big_disk"
    real.mkdir()
    link = tmp_path / "model.nnef"
    link.symlink_to(real, target_is_directory=True)
    target = TractNNEF.latest()

    def export():
        return export_model_to_nnef(
            nn.Linear(4, 3).eval(),
            torch.randn(2, 4),
            link,
            target,
            compression_level=None,
        )

    with monkeypatch.context() as patch:
        patch.setattr(target, "post_export", _fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            export()
    assert link.is_symlink()
    assert not list(real.iterdir())
    assert export() == link
    assert link.is_symlink()
    assert (real / "graph.nnef").is_file()
    assert not [p for p in real.iterdir() if p.name.startswith(".nnef-")]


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


class _BuildsCacheOnce(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("cache", torch.zeros(0))
        self.ready = False

    def forward(self, x):
        if not self.ready:
            self.cache = torch.ones(4)
            self.ready = True
        return x + self.cache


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


def test_recurrent_cache_restored(tmp_path):
    model = nn.GRU(3, 3)
    weights = list(model._flat_weights)
    export_model_to_nnef(
        model, torch.randn(4, 2, 3), tmp_path / "rnn.nnef", TractNNEF.latest()
    )
    assert list(map(id, model._flat_weights)) == list(map(id, weights))


def test_invalid_path_skips_forward_and_preserves_gradients(tmp_path):
    model = nn.Linear(4, 3)
    model.register_forward_pre_hook(_fail)
    with pytest.raises(T2NErrorInvalidArgument, match="file_path_export"):
        export_model_to_nnef(
            model, torch.randn(2, 4), tmp_path / "invalid", TractNNEF.latest()
        )
    assert model.weight.requires_grad


@pytest.mark.parametrize("compression", [0, 1])
def test_archive_failure_preserves_previous_file(
    tmp_path, compression, monkeypatch
):
    path = tmp_path / ("model.nnef.tgz" if compression else "model.nnef.tar")
    path.write_bytes(b"previous")
    monkeypatch.setattr(writer.tarfile.TarFile, "add", _fail)
    with pytest.raises(RuntimeError, match="injected failure"):
        export_model_to_nnef(
            nn.Linear(4, 3),
            torch.randn(2, 4),
            path,
            TractNNEF.latest(),
            compression_level=compression,
        )
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def test_directory_changed_during_verification(tmp_path, monkeypatch):
    path = tmp_path / "model.nnef"
    path.mkdir()
    target = TractNNEF.latest()

    def late_writer(*args, **kwargs):
        (path / "graph.nnef").write_bytes(b"other writer")

    monkeypatch.setattr(target, "post_export", late_writer)
    with pytest.raises(T2NErrorInvalidArgument, match="changed during export"):
        export_model_to_nnef(
            nn.Linear(4, 3),
            torch.randn(2, 4),
            path,
            target,
            compression_level=None,
        )
    assert list(path.iterdir()) == [path / "graph.nnef"]
    assert (path / "graph.nnef").read_bytes() == b"other writer"


@pytest.mark.parametrize("failure", ["disk", "collision", "replacement"])
def test_directory_publication_rollback(tmp_path, monkeypatch, failure):
    path = tmp_path / "model.nnef"
    path.mkdir()
    target = TractNNEF.latest()
    link = publication.os.link
    entries = []

    def interrupted_link(source, dest):
        entries.append(dest)
        if dest.name == "graph.nnef":
            if failure == "collision":
                dest.write_bytes(b"other writer")
            else:
                if failure == "replacement":
                    entries[0].unlink()
                    entries[0].write_bytes(b"other writer")
                raise OSError("disk full")
        link(source, dest)

    with monkeypatch.context() as patch:
        patch.setattr(publication.os, "link", interrupted_link)
        with pytest.raises(
            FileExistsError if failure == "collision" else OSError
        ):
            export_model_to_nnef(
                nn.Linear(4, 3),
                torch.randn(2, 4),
                path,
                target,
                compression_level=None,
            )
    assert {p.name for p in entries[:-1]} == {"bias.dat", "weight.dat"}
    assert entries[-1].name == "graph.nnef"
    if failure == "disk":
        assert not list(path.iterdir())
        assert (
            export_model_to_nnef(
                nn.Linear(4, 3),
                torch.randn(2, 4),
                path,
                target,
                compression_level=None,
            )
            == path
        )
    else:
        other = entries[-1] if failure == "collision" else entries[0]
        assert list(path.iterdir()) == [other]
        assert other.read_bytes() == b"other writer"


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


def _export_linear(path, compression=None, model=None):
    return export_model_to_nnef(
        model if model is not None else nn.Linear(4, 3).eval(),
        torch.randn(2, 4),
        path,
        TractNNEF.latest(),
        compression_level=compression,
    )


@pytest.mark.parametrize("compression", [None, 0])
def test_khronos_check_reads_staged_export(tmp_path, compression):
    path = tmp_path / "model.nnef"
    export_model_to_nnef(
        nn.Linear(4, 3).eval(),
        torch.randn(2, 4),
        path,
        KhronosNNEF.latest(),
        compression_level=compression,
    )
    published = path if compression is None else tmp_path / "model.nnef.tar"
    assert [p.name for p in tmp_path.iterdir()] == [published.name]
    assert published.is_dir() == (compression is None)


def test_khronos_debug_bundle_from_directory_export(tmp_path, monkeypatch):
    monkeypatch.setattr(khronos, "NNEFModule", _fail)
    bundle = tmp_path / "bundle"
    with pytest.raises(T2NErrorKhronosNNEFModuleLoad):
        export_model_to_nnef(
            nn.Linear(4, 3).eval(),
            torch.randn(2, 4),
            tmp_path / "model.nnef",
            KhronosNNEF.latest(),
            compression_level=None,
            debug_bundle_path=bundle,
            on_check_failure=OnCheckFailure.DISCARD,
        )
    assert (bundle / "nnef" / "graph.nnef").is_file()


def test_khronos_preserves_unrelated_debug_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(khronos, "NNEFModule", _fail)
    bundle = tmp_path / "bundle"
    unrelated = bundle / "nnef" / "notes"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("keep")
    with pytest.raises(T2NErrorKhronosNNEFModuleLoad):
        export_model_to_nnef(
            nn.Linear(4, 3),
            torch.randn(2, 4),
            tmp_path / "model.nnef",
            KhronosNNEF.latest(),
            debug_bundle_path=bundle,
        )
    assert unrelated.read_text() == "keep"


def test_khronos_rerun_with_same_debug_bundle_keeps_check_error(
    tmp_path, monkeypatch
):
    # The second failure finds the first bundle in place: the check error
    # and the kept artifact must survive it.
    monkeypatch.setattr(khronos, "NNEFModule", _fail)
    bundle = tmp_path / "bundle"
    for compression in (0, None):
        with pytest.raises(T2NErrorKhronosNNEFModuleLoad):
            export_model_to_nnef(
                nn.Linear(4, 3).eval(),
                torch.randn(2, 4),
                tmp_path / "model.nnef",
                KhronosNNEF.latest(),
                compression_level=compression,
                debug_bundle_path=bundle,
            )
    assert not (bundle / "nnef" / "model.nnef.tar").exists()
    assert (tmp_path / "model.check-failed.nnef.tar").is_file()
    assert (bundle / "nnef" / "graph.nnef").is_file()


@pytest.mark.parametrize("compression", [None, 1])
def test_debug_bundle_cannot_replace_destination(tmp_path, compression):
    path = tmp_path / "model.nnef.tgz"
    if compression:
        path.write_bytes(b"previous")
    with pytest.raises(T2NErrorInvalidArgument, match="debug_bundle_path"):
        export_model_to_nnef(
            nn.Linear(4, 3),
            torch.ones(2, 4),
            path,
            TractNNEF.latest(),
            compression_level=compression,
            debug_bundle_path=path,
        )
    if compression:
        assert path.read_bytes() == b"previous"
    else:
        assert not list(tmp_path.iterdir())


class _RejectingInterpreter:
    def __init__(self, behaviour):
        self.behaviour = behaviour

    def __call__(self, *args):
        if self.behaviour == "broadcast":
            return (torch.zeros(1, 3),)
        if self.behaviour == "empty":
            return ()
        if self.behaviour == "unsupported":
            raise AssertionError("Unsupported operation: example")
        if self.behaviour == "crash":
            raise RuntimeError("interpreter crashed")
        return (torch.zeros(5, 7),)


@pytest.mark.parametrize(
    "behaviour", ["crash", "shape", "unsupported", "empty", "broadcast"]
)
def test_khronos_interpreter_rejection_keeps_artifact(
    tmp_path, monkeypatch, behaviour
):
    # The check ran: a crash or an output that cannot be compared is a failed
    # check, so `keep` must keep it.
    monkeypatch.setattr(
        khronos, "NNEFModule", lambda _: _RejectingInterpreter(behaviour)
    )
    with pytest.raises(T2NErrorKhronosInterpreterDiffValue):
        export_model_to_nnef(
            nn.Linear(4, 3, bias=False).eval(),
            torch.zeros(2, 4),
            tmp_path / "model.nnef",
            KhronosNNEF.latest(),
            compression_level=0,
        )
    assert [p.name for p in tmp_path.iterdir()] == [
        "model.check-failed.nnef.tar"
    ]


def test_tract_check_of_inputs_as_outputs_is_unsupported(tmp_path):
    # Tract cannot run a graph whose outputs are its inputs: that is a check
    # that could not run, not a failed one.
    names = [types.SimpleNamespace(name="input_0")]
    graph = types.SimpleNamespace(inputs=names, outputs=names)
    target = TractNNEF.latest()
    target.check_io = True
    with pytest.raises(T2NErrorTractCheckUnsupported):
        target.post_export(None, graph, tmp_path / "model.nnef.tar")


@pytest.mark.parametrize("compression", [None, 0, 1])
def test_wrong_destination_kind_rejected_before_forward(tmp_path, compression):
    path = tmp_path / "model.nnef"
    if compression is None:
        path.write_bytes(b"user file")
    else:
        (tmp_path / f"model.nnef.{'tgz' if compression else 'tar'}").mkdir()
    model = nn.Linear(4, 3)
    model.register_forward_pre_hook(_fail)
    with pytest.raises(T2NErrorInvalidArgument, match="directory"):
        _export_linear(path, compression, model)


def test_stale_staging_inside_destination_is_named(tmp_path):
    path = tmp_path / "model.nnef"
    stale = path / ".nnef-killed"
    stale.mkdir(parents=True)
    with pytest.raises(T2NErrorInvalidArgument, match="can be deleted"):
        _export_linear(path)
    assert [p.name for p in path.iterdir()] == [".nnef-killed"]


@pytest.mark.parametrize("fail", [False, True])
def test_directory_publication_without_hard_links(tmp_path, monkeypatch, fail):
    path = tmp_path / "model.nnef"
    path.mkdir()
    copy = publication.shutil.copyfileobj

    def no_link(source, dest):
        raise OSError(errno.EPERM, "Operation not permitted")

    def failing_copy(source, dest, *args, **kwargs):
        if Path(dest.name) == path / "graph.nnef":
            dest.write(b"partial")
            raise OSError("disk full")
        return copy(source, dest, *args, **kwargs)

    monkeypatch.setattr(publication.os, "link", no_link)
    if fail:
        monkeypatch.setattr(publication.shutil, "copyfileobj", failing_copy)
        with pytest.raises(OSError, match="disk full"):
            _export_linear(path)
        assert not list(path.iterdir())
    else:
        assert _export_linear(path) == path
        assert {p.name for p in path.iterdir()} == {
            "bias.dat",
            "graph.nnef",
            "weight.dat",
        }
        assert (path / "graph.nnef").stat().st_size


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


def test_killed_export_staging_stays_outside_the_artifact(tmp_path):
    path = tmp_path / "model.nnef"
    path.mkdir()
    stale = tmp_path / ".nnef-killed"
    (stale / "model.nnef").mkdir(parents=True)
    assert _export_linear(path) == path
    assert stale.is_dir()
    assert not [p for p in path.iterdir() if p.name.startswith(".nnef-")]


def test_new_directory_never_replaces_concurrent_one(tmp_path, monkeypatch):
    path = tmp_path / "model.nnef"
    target = TractNNEF.latest()

    def concurrent_mkdir(*args, **kwargs):
        path.mkdir()
        (path / "notes.txt").write_text("other writer")

    monkeypatch.setattr(target, "post_export", concurrent_mkdir)
    with pytest.raises(T2NErrorInvalidArgument, match="must be empty"):
        export_model_to_nnef(
            nn.Linear(4, 3),
            torch.randn(2, 4),
            path,
            target,
            compression_level=None,
        )
    assert [p.name for p in path.iterdir()] == ["notes.txt"]


@pytest.mark.skipif(os.name == "nt", reason="Windows locks open files")
@pytest.mark.parametrize("fail", [False, True])
def test_concurrent_replacement_during_copy(tmp_path, monkeypatch, fail):
    path = tmp_path / "model.nnef"
    path.mkdir()
    graph = path / "graph.nnef"
    other = tmp_path / "other"
    other.write_bytes(b"other writer")
    copy = publication.shutil.copyfileobj

    def no_link(source, dest):
        raise OSError(errno.EPERM, "Operation not permitted")

    def replace_during_copy(source, dest, *args, **kwargs):
        if Path(dest.name) == graph:
            other.replace(graph)
            if fail:
                raise OSError("disk full")
        return copy(source, dest, *args, **kwargs)

    monkeypatch.setattr(publication.os, "link", no_link)
    monkeypatch.setattr(publication.shutil, "copyfileobj", replace_during_copy)
    with pytest.raises(OSError if fail else T2NErrorInvalidArgument):
        _export_linear(path)
    assert list(path.iterdir()) == [graph]
    assert graph.read_bytes() == b"other writer"


def test_cross_mount_link_falls_back_to_copy(tmp_path, monkeypatch):
    path = tmp_path / "model.nnef"
    path.mkdir()

    def cross_device(source, dest):
        raise OSError(errno.EXDEV, "Cross-device link")

    monkeypatch.setattr(publication.os, "link", cross_device)
    assert _export_linear(path) == path
    assert {p.name for p in path.iterdir()} == {
        "bias.dat",
        "graph.nnef",
        "weight.dat",
    }
    # The exclusive copy uses the same creation mask as a normal export.
    staged_mode = 0o666 & ~_umask()
    assert (path / "graph.nnef").stat().st_mode & 0o777 == staged_mode


def _umask():
    mask = os.umask(0)
    os.umask(mask)
    return mask


def test_sparse_buffer_does_not_break_restore():
    module = nn.Module()
    module.register_buffer("adj", torch.eye(3).to_sparse())
    module.register_buffer("dense", torch.zeros(3))
    snapshots = model_state._snapshot_buffer_values([module])
    module.dense.add_(1)
    model_state._restore_buffer_values(snapshots)
    assert module.adj.is_sparse and not module.dense.any()


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_unwritable_parent_stages_inside_destination(tmp_path):
    parent = tmp_path / "shared"
    path = parent / "model.nnef"
    path.mkdir(parents=True)
    parent.chmod(0o555)
    try:
        if os.access(parent, os.W_OK):
            pytest.skip("running with permissions that ignore modes")
        assert _export_linear(path) == path
        assert (path / "graph.nnef").is_file()
        assert not [p for p in path.iterdir() if p.name.startswith(".nnef-")]
    finally:
        parent.chmod(0o755)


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


@pytest.mark.parametrize("compression", [None, 1])
def test_dangling_symlink_rejected_before_forward(tmp_path, compression):
    path = tmp_path / "model.nnef"
    link = path if compression is None else tmp_path / "model.nnef.tgz"
    link.symlink_to(tmp_path / "gone")
    model = nn.Linear(4, 3)
    model.register_forward_pre_hook(_fail)
    with pytest.raises(T2NErrorInvalidArgument, match="missing target"):
        _export_linear(path, compression, model)


def test_failed_verification_names_destination(tmp_path, monkeypatch, caplog):
    target = TractNNEF.latest()
    monkeypatch.setattr(target, "post_export", _fail_check)
    path = tmp_path / "model.nnef"
    with pytest.raises(T2NErrorIOPytorchTractNotISO, match="injected check"):
        export_model_to_nnef(
            nn.Linear(4, 3),
            torch.randn(2, 4),
            path,
            target,
            compression_level=None,
            on_check_failure="discard",
        )
    assert f"nothing was published to {path}" in caplog.text
    assert "on_check_failure='keep'" in caplog.text
    assert "debug_bundle_path" in caplog.text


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


def test_staging_cleanup_failure_does_not_fail_export(
    tmp_path, monkeypatch, caplog
):
    rmtree = publication.shutil.rmtree

    def stuck_rmtree(path, *args, **kwargs):
        if ".nnef-" not in str(path):
            rmtree(path, *args, **kwargs)

    monkeypatch.setattr(publication.shutil, "rmtree", stuck_rmtree)
    path = tmp_path / "model.nnef"
    assert _export_linear(path, compression=1) == tmp_path / "model.nnef.tgz"
    assert "could not remove export staging folder" in caplog.text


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


@pytest.mark.parametrize("compression", [None, 0, 1])
def test_training_mode_exit_failure_does_not_publish(
    tmp_path, monkeypatch, compression
):
    model = nn.Linear(2, 2)
    target = TractNNEF.latest()
    path = tmp_path / "model.nnef"
    if compression is not None:
        path = path.with_suffix(
            ".nnef.tar" if compression == 0 else ".nnef.tgz"
        )
        path.write_bytes(b"previous archive")

    def verified(*args, **kwargs):
        monkeypatch.setattr(model, "train", _fail)

    monkeypatch.setattr(target, "post_export", verified)
    with pytest.raises(RuntimeError, match="injected failure"):
        export_model_to_nnef(
            model,
            torch.ones(2, 2),
            path,
            target,
            compression_level=compression,
            frontend=Frontend.JIT,
        )
    assert model.training and model.weight.requires_grad
    if compression is None:
        assert not path.exists()
    else:
        assert path.read_bytes() == b"previous archive"
    assert not list(tmp_path.glob(".nnef-*"))


def test_replaced_hard_link_is_not_registered_for_rollback(
    tmp_path, monkeypatch
):
    path = tmp_path / "model.nnef"
    path.mkdir()
    graph = path / "graph.nnef"
    link = os.link

    def replace_after_link(source, dest):
        link(source, dest)
        if dest == graph:
            dest.unlink()
            dest.write_bytes(b"other writer")

    monkeypatch.setattr(publication.os, "link", replace_after_link)
    with pytest.raises(
        T2NErrorInvalidArgument, match="changed during publication"
    ):
        _export_linear(path)
    assert list(path.iterdir()) == [graph]
    assert graph.read_bytes() == b"other writer"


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


class LateScale(nn.Module):
    def __init__(self, placeholder, fail=False):
        super().__init__()
        self.built = False
        self.fail = fail
        if placeholder:
            self.register_buffer("scale", None)

    def forward(self, x):
        if not self.built:
            self.register_buffer("scale", torch.ones(4))
            self.built = True
        if self.fail:
            _fail()
        return x * self.scale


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


@pytest.mark.parametrize("compression", [None, 0, 1])
@pytest.mark.parametrize("packed", [False, True])
def test_tract_debug_bundle_preserves_artifact(
    tmp_path, monkeypatch, compression, packed
):
    from torch_to_nnef.inference_target import tract

    target = TractNNEF.latest()
    error = tract.T2NErrorTract("verification failed")

    def mismatch(*args, **kwargs):
        raise error

    monkeypatch.setattr(type(target.tract_cli), "assert_io", mismatch)
    monkeypatch.setattr(tract, "dump_environment_versions", lambda *args: None)
    monkeypatch.setattr(
        tract,
        "debug_dumper_pytorch_to_onnx_to_nnef",
        lambda *args, **kwargs: False,
    )
    debug = tmp_path / ("debug.tgz" if packed else "debug")
    with pytest.raises(tract.T2NErrorTract) as caught:
        export_model_to_nnef(
            nn.Linear(4, 3),
            torch.ones(2, 4),
            tmp_path / "model.nnef",
            target,
            compression_level=compression,
            debug_bundle_path=debug,
            on_check_failure=OnCheckFailure.DISCARD,
        )
    assert caught.value is error
    bundle = debug / "torch_to_nnef"
    archive = "model.nnef.tgz" if compression else "model.nnef.tar"
    if packed:
        with tarfile.open(debug, "r:gz") as saved:
            names = saved.getnames()
            assert f"debug/torch_to_nnef/{archive}" in names
            assert "debug/torch_to_nnef/graph.nnef" in names
        assert list(tmp_path.iterdir()) == [debug]
        return
    assert (bundle / archive).is_file()
    assert (bundle / "graph.nnef").is_file()
    assert (bundle / "weight.dat").is_file()
    assert archive in (bundle / "run.sh").read_text()
    assert list(tmp_path.iterdir()) == [debug]


def test_debug_bundle_failure_preserves_tract_error(
    tmp_path, monkeypatch, caplog
):
    from torch_to_nnef.inference_target import tract

    target = TractNNEF.latest()
    error = tract.T2NErrorTract("verification failed")

    def mismatch(*args, **kwargs):
        raise error

    monkeypatch.setattr(type(target.tract_cli), "assert_io", mismatch)
    monkeypatch.setattr(tract, "dump_environment_versions", _fail)
    with pytest.raises(tract.T2NErrorTract) as caught:
        export_model_to_nnef(
            nn.Linear(4, 3),
            torch.ones(2, 4),
            tmp_path / "model.nnef",
            target,
            debug_bundle_path=tmp_path / "debug",
        )
    assert caught.value is error
    assert "injected failure" in caplog.text
    assert (tmp_path / "debug" / "torch_to_nnef" / "run.sh").is_file()
    assert not (tmp_path / "model.nnef.tar").exists()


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


def _failed_check_export(path, compression, policy=OnCheckFailure.KEEP):
    target = TractNNEF.latest()
    target.post_export = _fail_check
    return export_model_to_nnef(
        nn.Linear(4, 3).eval(),
        torch.randn(2, 4),
        path,
        target,
        compression_level=compression,
        on_check_failure=policy,
    )


@pytest.mark.parametrize(
    ("compression", "kept_name"),
    [
        (None, "model.check-failed.nnef"),
        (0, "model.check-failed.nnef.tar"),
        (1, "model.check-failed.nnef.tgz"),
    ],
)
def test_failed_check_keeps_artifact_beside_destination(
    tmp_path, compression, kept_name
):
    path = tmp_path / "model.nnef"
    if compression is not None:
        previous = _export_linear(path, compression)
        original = previous.read_bytes()
    with pytest.raises(
        T2NErrorIOPytorchTractNotISO, match="injected check"
    ) as caught:
        _failed_check_export(path, compression)
    kept = tmp_path / kept_name
    if compression is None:
        assert sorted(p.name for p in tmp_path.iterdir()) == [kept_name]
        assert (kept / "graph.nnef").is_file()
    else:
        assert sorted(tmp_path.iterdir()) == sorted([kept, previous])
        assert previous.read_bytes() == original
        with tarfile.open(kept) as archive:
            assert "graph.nnef" in archive.getnames()
    notes = getattr(caught.value, "__notes__", None)
    if notes is not None:
        assert any(str(kept) in note for note in notes)


@pytest.mark.parametrize("compression", [0, 1])
def test_failed_check_replaces_earlier_failed_archive(tmp_path, compression):
    path = tmp_path / "model.nnef"
    suffix = ".tgz" if compression else ".tar"
    kept = tmp_path / f"model.check-failed.nnef{suffix}"
    kept.write_bytes(b"stale")
    with pytest.raises(T2NErrorIOPytorchTractNotISO, match="injected check"):
        _failed_check_export(path, compression)
    assert sorted(p.name for p in tmp_path.iterdir()) == [kept.name]
    assert tarfile.is_tarfile(kept)


def test_failed_check_never_merges_into_earlier_failed_directory(tmp_path):
    path = tmp_path / "model.nnef"
    earlier = tmp_path / "model.check-failed.nnef"
    earlier.mkdir()
    (earlier / "user.txt").write_text("keep me")
    with pytest.raises(T2NErrorIOPytorchTractNotISO, match="injected check"):
        _failed_check_export(path, None)
    assert sorted(p.name for p in earlier.iterdir()) == ["user.txt"]
    assert (earlier / "user.txt").read_text() == "keep me"
    assert (tmp_path / "model.check-failed_1.nnef" / "graph.nnef").is_file()
    assert not path.exists()


def test_failed_check_fills_an_empty_failed_directory(tmp_path):
    path = tmp_path / "model.nnef"
    (tmp_path / "model.check-failed.nnef").mkdir()
    with pytest.raises(T2NErrorIOPytorchTractNotISO, match="injected check"):
        _failed_check_export(path, None)
    assert (tmp_path / "model.check-failed.nnef" / "graph.nnef").is_file()
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "model.check-failed.nnef"
    ]


@pytest.mark.parametrize("compression", [None, 0])
def test_failed_check_discard_leaves_nothing(tmp_path, compression):
    with pytest.raises(T2NErrorIOPytorchTractNotISO, match="injected check"):
        _failed_check_export(tmp_path / "model.nnef", compression, "discard")
    assert not list(tmp_path.iterdir())


def test_failed_keep_still_raises_check_error(tmp_path, monkeypatch, caplog):
    def refuse(*args, **kwargs):
        raise OSError(errno.EXDEV, "cross-device")

    monkeypatch.setattr(publication.os, "replace", refuse)
    with pytest.raises(T2NErrorIOPytorchTractNotISO, match="injected check"):
        _failed_check_export(tmp_path / "model.nnef", 0)
    assert not list(tmp_path.iterdir())
    assert "could not keep the artifact" in caplog.text
    assert "staged artifact" in caplog.text


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("injected failure"),
        T2NErrorTractDownload("offline"),
        T2NErrorTractCheckUnsupported("inputs as outputs"),
    ],
    ids=["bug", "download", "unsupported"],
)
def test_check_that_could_not_run_keeps_nothing(tmp_path, caplog, error):
    # No check ran: a `.check-failed` artifact would claim one did.
    def unverified(*args, **kwargs):
        raise error

    target = TractNNEF.latest()
    target.post_export = unverified
    with pytest.raises(type(error)):
        export_model_to_nnef(
            nn.Linear(4, 3).eval(),
            torch.randn(2, 4),
            tmp_path / "model.nnef",
            target,
            compression_level=0,
        )
    assert not list(tmp_path.iterdir())
    assert "could not be verified" in caplog.text


def test_unknown_check_failure_policy_rejected_before_forward(tmp_path):
    model = nn.Linear(4, 3)
    model.register_forward_pre_hook(_fail)
    with pytest.raises(T2NErrorInvalidArgument, match="on_check_failure"):
        export_model_to_nnef(
            model,
            torch.randn(2, 4),
            tmp_path / "model.nnef",
            TractNNEF.latest(),
            on_check_failure="publish",
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("name", "kept"),
    [
        ("model.nnef", "model.check-failed.nnef"),
        ("model.nnef.tgz", "model.check-failed.nnef.tgz"),
        ("model.v2.nnef.tar", "model.v2.check-failed.nnef.tar"),
    ],
)
def test_check_failed_name_keeps_nnef_ending(tmp_path, name, kept):
    kind = None if name.endswith(".nnef") else name.rsplit(".", 1)[1]
    assert publication.check_failed_destination(tmp_path / name, kind) == (
        tmp_path / kept
    )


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


def test_rerun_replaces_packed_debug_bundle(tmp_path, monkeypatch):
    from torch_to_nnef.inference_target import tract

    target = TractNNEF.latest()
    monkeypatch.setattr(tract, "dump_environment_versions", lambda *args: None)
    monkeypatch.setattr(
        tract,
        "debug_dumper_pytorch_to_onnx_to_nnef",
        lambda *args, **kwargs: False,
    )
    debug = tmp_path / "debug.tgz"
    for message in ("first run", "second run"):

        def mismatch(*args, message=message, **kwargs):
            raise tract.T2NErrorTract(message)

        monkeypatch.setattr(type(target.tract_cli), "assert_io", mismatch)
        with pytest.raises(tract.T2NErrorTract, match=message):
            export_model_to_nnef(
                nn.Linear(4, 3),
                torch.ones(2, 4),
                tmp_path / "model.nnef",
                target,
                debug_bundle_path=debug,
                on_check_failure=OnCheckFailure.DISCARD,
            )
    # A stale bundle would make the user replay the first run's artifact.
    with tarfile.open(debug, "r:gz") as saved:
        log = saved.extractfile("debug/torch_to_nnef/io_iso_error.log")
        assert log.read().decode() == "second run"
    assert list(tmp_path.iterdir()) == [debug]


def test_directory_debug_bundle_has_members_at_root(tmp_path, monkeypatch):
    from torch_to_nnef.inference_target import tract

    target = TractNNEF.latest()
    monkeypatch.setattr(tract, "dump_environment_versions", lambda *args: None)
    monkeypatch.setattr(
        tract,
        "debug_dumper_pytorch_to_onnx_to_nnef",
        lambda *args, **kwargs: False,
    )

    def mismatch(*args, **kwargs):
        raise tract.T2NErrorTract("mismatch")

    monkeypatch.setattr(type(target.tract_cli), "assert_io", mismatch)
    with pytest.raises(tract.T2NErrorTract):
        export_model_to_nnef(
            nn.Linear(4, 3),
            torch.ones(2, 4),
            tmp_path / "model.nnef",
            target,
            compression_level=None,
            debug_bundle_path=tmp_path / "debug",
            on_check_failure=OnCheckFailure.DISCARD,
        )
    archive = tmp_path / "debug" / "torch_to_nnef" / "model.nnef.tar"
    with tarfile.open(archive) as saved:
        names = saved.getnames()
    # The replay loads the archive as the writer packs it: no './' prefix.
    assert "graph.nnef" in names
    assert not [name for name in names if name.startswith(".")]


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
