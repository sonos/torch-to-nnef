"""Exports preserve the caller's model and the last usable artifact."""

import pytest
import torch
from torch import nn

from torch_to_nnef import Frontend, TractNNEF, export_model_to_nnef
from torch_to_nnef.exceptions import T2NErrorInvalidArgument
from torch_to_nnef.nnef_io import writer
from torch_to_nnef.utils import torch_version


def _fail(*args, **kwargs):
    raise RuntimeError("injected failure")


@pytest.mark.parametrize("compression", [None, 0, 1])
@pytest.mark.parametrize("failure", ["tensor", "graph", "verification"])
def test_failed_export_never_publishes(
    tmp_path, monkeypatch, compression, failure
):
    target = TractNNEF.latest()
    path = tmp_path / "model.nnef"

    def export():
        return export_model_to_nnef(
            nn.Linear(4, 3).eval(),
            torch.randn(2, 4),
            path,
            target,
            compression_level=compression,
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
