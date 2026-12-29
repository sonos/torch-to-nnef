"""A failed output check keeps or discards the artifact, never publishes it."""

import errno
import tarfile
import types

import pytest
import torch
from torch import nn

from tests.export_lifecycle._helpers import (
    _export_linear,
    _fail,
    _fail_check,
)
from torch_to_nnef import (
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
    T2NErrorTractCheckUnsupported,
    T2NErrorTractDownload,
)
from torch_to_nnef.inference_target import khronos
from torch_to_nnef.nnef_io import publication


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
