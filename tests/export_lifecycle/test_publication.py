"""Exports publish atomically and never damage the previous artifact."""

import errno
import os
from pathlib import Path

import pytest
import torch
from torch import nn

from tests.export_lifecycle._helpers import (
    _export_linear,
    _fail,
    _fail_check,
)
from torch_to_nnef import (
    Frontend,
    OnCheckFailure,
    TractNNEF,
    export_model_to_nnef,
)
from torch_to_nnef.exceptions import (
    T2NErrorInvalidArgument,
    T2NErrorIOPytorchTractNotISO,
)
from torch_to_nnef.nnef_io import publication, writer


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
