"""The default 'auto' frontend and TorchScript entry points across torch."""

import logging
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch

import torch_to_nnef
from torch_to_nnef import Frontend, TractNNEF, export_model_to_nnef
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.frontend import resolve_frontend
from torch_to_nnef.torch_graph import harden_jit_for_export, jit_utils
from torch_to_nnef.utils import torch_version


@pytest.fixture
def no_jit_tracer(monkeypatch):
    """A torch whose TorchScript tracer is gone, public and private."""
    monkeypatch.setattr(jit_utils, "_JIT_TRACE", None)


def test_jit_entry_points_resolve_on_this_torch():
    assert jit_utils.jit_trace_available()
    traced = jit_utils.jit_trace(torch.nn.Linear(2, 2), (torch.randn(1, 2),))
    frozen = jit_utils.jit_freeze(traced.eval())
    assert isinstance(frozen, torch.jit.ScriptModule)
    assert isinstance(
        jit_utils.jit_script(torch.nn.ReLU()), torch.jit.ScriptModule
    )


def test_auto_is_jit_while_torch_can_trace():
    model = torch.nn.Linear(2, 2)
    assert resolve_frontend(Frontend.AUTO, model) == Frontend.JIT


def test_explicit_frontends_are_kept(no_jit_tracer):
    model = torch.nn.Linear(2, 2)
    for frontend in (Frontend.JIT, Frontend.TORCH_EXPORT):
        assert resolve_frontend(frontend, model, ((),)) == frontend


def test_auto_picks_torch_export_for_export_dynamic_shapes():
    model = torch.nn.Linear(2, 2)
    resolved = resolve_frontend(Frontend.AUTO, model, ({0: "B"},))
    assert resolved == Frontend.TORCH_EXPORT


def test_auto_falls_back_to_torch_export_without_jit_tracer(
    no_jit_tracer, caplog
):
    with caplog.at_level(logging.WARNING, logger="torch_to_nnef.frontend"):
        resolved = resolve_frontend(Frontend.AUTO, torch.nn.Linear(2, 2))
    assert resolved == Frontend.TORCH_EXPORT
    assert "has no TorchScript tracer" in caplog.text


def test_auto_keeps_jit_for_script_modules_without_jit_tracer(
    no_jit_tracer,
):
    scripted = jit_utils.jit_script(torch.nn.ReLU())
    assert resolve_frontend(Frontend.AUTO, scripted) == Frontend.JIT


def test_jit_trace_without_tracer_names_the_way_out(no_jit_tracer):
    with pytest.raises(T2NErrorNotImplemented, match="torch_export"):
        jit_utils.jit_trace(torch.nn.Linear(2, 2), (torch.randn(1, 2),))


@pytest.mark.skipif(
    torch_version() < "2.6.0", reason="torch.export frontend requires 2.6"
)
def test_default_export_works_without_jit_tracer(no_jit_tracer, tmp_path):
    export_path = export_model_to_nnef(
        torch.nn.Linear(4, 3).eval(),
        (torch.randn(2, 4),),
        tmp_path / "model.nnef.tgz",
        TractNNEF.latest(),
    )
    assert export_path.exists()


def test_explicit_jit_export_without_tracer_raises(no_jit_tracer, tmp_path):
    with pytest.raises(T2NErrorNotImplemented, match="torch_export"):
        export_model_to_nnef(
            torch.nn.Linear(4, 3).eval(),
            (torch.randn(2, 4),),
            tmp_path / "model.nnef.tgz",
            TractNNEF.latest(),
            frontend=Frontend.JIT,
        )


@pytest.fixture
def no_torchscript(monkeypatch, no_jit_tracer):
    """A torch with no TorchScript at all, ScriptModule type included."""
    monkeypatch.setattr(jit_utils, "_SCRIPT_MODULE", None)


def test_auto_falls_back_to_torch_export_without_torchscript(no_torchscript):
    resolved = resolve_frontend(Frontend.AUTO, torch.nn.Linear(2, 2))
    assert resolved == Frontend.TORCH_EXPORT


def test_auto_exports_script_module_without_jit_tracer(no_jit_tracer, tmp_path):
    scripted = jit_utils.jit_script(torch.nn.Linear(4, 3).eval())
    export_path = export_model_to_nnef(
        scripted,
        (torch.randn(2, 4),),
        tmp_path / "model.nnef.tgz",
        TractNNEF.latest(),
    )
    assert export_path.exists()


def test_harden_inlines_without_jit_freeze(monkeypatch):
    monkeypatch.setattr(jit_utils, "_JIT_FREEZE", None)
    scripted = jit_utils.jit_script(torch.nn.Linear(4, 3).eval())
    diagnostics = {}
    harden_jit_for_export(
        scripted, (torch.randn(2, 4),), diagnostics=diagnostics
    )
    assert diagnostics["froze"] is False
    assert "inline_unresolvable_submodules" in diagnostics


def test_auto_keeps_jit_for_empty_export_dynamic_shapes():
    model = torch.nn.Linear(2, 2)
    for empty in ({}, (), []):
        assert resolve_frontend(Frontend.AUTO, model, empty) == Frontend.JIT


@pytest.mark.parametrize(
    "message",
    [
        # Python <= 3.13
        "`torch.jit.trace` is deprecated. Please switch to `torch.compile` "
        "or `torch.export`.",
        # Python >= 3.14
        "`torch.jit.trace_method` is not supported in Python 3.14+ and may "
        "break. Please switch to `torch.compile` or `torch.export`.",
    ],
)
def test_jit_deprecation_filter_matches_torch_messages(message):
    assert re.match(jit_utils._JIT_DEPRECATION, message)


def test_jit_trace_hides_torchscript_deprecation(monkeypatch):
    def noisy_trace(*args, **kwargs):
        warnings.warn(
            "`torch.jit.trace` is not supported in Python 3.14+ and may "
            "break. Please switch to `torch.compile` or `torch.export`.",
            FutureWarning,
            stacklevel=2,
        )
        warnings.warn("unrelated", FutureWarning, stacklevel=2)
        return "traced"

    monkeypatch.setattr(jit_utils, "_JIT_TRACE", noisy_trace)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert jit_utils.jit_trace() == "traced"
    assert [str(w.message) for w in caught] == ["unrelated"]


def test_jit_save_and_load_round_trip(tmp_path):
    scripted = jit_utils.jit_script(torch.nn.Linear(4, 3).eval())
    jit_utils.jit_save(scripted, tmp_path / "model.jit")
    loaded = jit_utils.jit_load(tmp_path / "model.jit").eval()
    x = torch.randn(2, 4)
    torch.testing.assert_close(loaded(x), scripted(x))


@pytest.mark.parametrize("empty", [{}, (), []])
def test_default_export_accepts_empty_export_dynamic_shapes(empty, tmp_path):
    export_path = export_model_to_nnef(
        torch.nn.Linear(4, 3).eval(),
        (torch.randn(2, 4),),
        tmp_path / "model.nnef.tgz",
        TractNNEF.latest(),
        export_dynamic_shapes=empty,
    )
    assert export_path.exists()


def test_concurrent_jit_calls_restore_warning_filters():
    """Scoped warning filters do not leak when t2n traces from threads."""
    from concurrent.futures import ThreadPoolExecutor

    model = torch.nn.Linear(2, 2).eval()
    before = list(warnings.filters)
    with ThreadPoolExecutor(max_workers=4) as pool:
        traced = list(
            pool.map(
                lambda _: jit_utils.jit_trace(model, (torch.randn(1, 2),)),
                range(8),
            )
        )
    assert len(traced) == 8
    assert warnings.filters == before


# torch.onnx without its TorchScript exporter, as on a torch that drops
# TorchScript: these helpers belong to that exporter and go with it.
_WITHOUT_TORCHSCRIPT_ONNX = """
import sys

import torch
import torch.onnx
import torch.onnx.utils

for module, name in (
    (torch.onnx, "TrainingMode"),
    (torch.onnx.utils, "select_model_mode_for_export"),
    (torch.onnx.utils, "_validate_dynamic_axes"),
):
    if hasattr(module, name):
        delattr(module, name)

from torch_to_nnef import TractNNEF, export_model_to_nnef

model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout())
export_model_to_nnef(
    model.train(),
    (torch.randn(2, 4),),
    sys.argv[1],
    TractNNEF.latest().with_dynamic_axes({"input_0": {0: "B"}}),
    input_names=["input_0"],
)
assert model.training and model[1].training
"""


def test_export_without_torchscript_onnx_helpers(tmp_path):
    path = tmp_path / "model.nnef.tgz"
    root = Path(torch_to_nnef.__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", _WITHOUT_TORCHSCRIPT_ONNX, str(path)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root)},
        check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert path.exists()


class _Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.TransformerEncoderLayer(
            16, 2, 32, batch_first=True
        )

    def forward(self, x):
        return self.layer(x)


class _Recurrent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = torch.nn.LSTM(8, 16, batch_first=True)

    def forward(self, x):
        return self.lstm(x)[0]


@pytest.fixture
def torchscript_tripwire(monkeypatch, no_torchscript):
    """Fail on any TorchScript entry point, public or private."""

    def tripped(*args, **kwargs):
        raise AssertionError("TorchScript was called")

    for name in ("_JIT_SCRIPT", "_JIT_FREEZE", "_JIT_LOAD", "_JIT_SAVE"):
        monkeypatch.setattr(jit_utils, name, None)
    for owner, names in (
        (torch.jit, ("trace", "trace_module", "script", "freeze")),
        (getattr(torch.jit, "_trace", None), ("trace", "trace_module")),
        (getattr(torch.jit, "_script", None), ("script",)),
        (getattr(torch.jit, "_freeze", None), ("freeze",)),
    ):
        for name in names:
            if owner is not None and hasattr(owner, name):
                monkeypatch.setattr(owner, name, tripped)


@pytest.mark.skipif(
    torch_version() < "2.6.0", reason="torch.export frontend requires 2.6"
)
@pytest.mark.parametrize(
    ("model", "inputs", "export_dynamic_shapes"),
    [
        (
            torch.nn.Sequential(
                torch.nn.Conv2d(3, 8, 3),
                torch.nn.BatchNorm2d(8),
                torch.nn.ReLU(),
            ),
            (torch.randn(1, 3, 16, 16),),
            None,
        ),
        (_Encoder(), (torch.randn(1, 5, 16),), None),
        (_Recurrent(), (torch.randn(1, 7, 8),), None),
        (torch.nn.Linear(4, 3), (torch.randn(2, 4),), "B"),
    ],
    ids=["cnn", "transformer_encoder", "lstm", "dynamic_batch"],
)
def test_default_export_never_reaches_torchscript(
    torchscript_tripwire, tmp_path, model, inputs, export_dynamic_shapes
):
    if export_dynamic_shapes is not None:
        export_dynamic_shapes = ({0: torch.export.Dim(export_dynamic_shapes)},)
    export_path = export_model_to_nnef(
        model.eval(),
        inputs,
        tmp_path / "model.nnef.tgz",
        TractNNEF.latest(),
        export_dynamic_shapes=export_dynamic_shapes,
    )
    assert export_path.exists()
