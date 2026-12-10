"""Numerical streaming qualification across capture frontends."""

import subprocess

import numpy as np
import pytest
import torch

from torch_to_nnef import (
    Frontend,
    export_model_to_nnef,
    validate_export_inputs,
)
from torch_to_nnef.utils import torch_version

from .utils import TRACT_INFERENCES_TO_TESTS_APPROX


class CausalAudio(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(2, 3, 3)

    def forward(self, chunk, history):
        signal = torch.cat((history, chunk), dim=-1)
        return self.conv(signal).tanh(), signal[:, :, -2:]


class WholeAudio(torch.nn.Module):
    def __init__(self, audio):
        super().__init__()
        self.audio = audio

    def forward(self, signal):
        return self.audio.conv(torch.nn.functional.pad(signal, (2, 0))).tanh()


@pytest.fixture(params=list(Frontend))
def frontend(request):
    if request.param == Frontend.TORCH_EXPORT and torch_version() < "2.6.0":
        pytest.skip("torch.export frontend requires 2.6")
    return request.param


def _run(target, path, tmp_path, inputs, pulse=None):
    np.savez(tmp_path / "inputs.npz", **inputs)
    cmd = target.tract_cli.run_save_outputs_cmd_str(
        path, tmp_path / "inputs.npz", tmp_path / "actual.npz"
    )
    if pulse is not None:
        idx = cmd.index("run")
        cmd[idx:idx] = ["--pulse", f"S={pulse}"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    with np.load(tmp_path / "actual.npz") as outputs:
        return {key: outputs[key] for key in outputs.files}


@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_audio_chained_history(tmp_path, frontend, target):
    torch.manual_seed(42)
    model = CausalAudio().eval()
    if frontend == Frontend.JIT:
        target = target.with_dynamic_axes({"signal": {2: "S"}})
    path = export_model_to_nnef(
        model,
        (torch.randn(1, 2, 5), torch.randn(1, 2, 2)),
        tmp_path / "stateful.nnef.tgz",
        target,
        frontend=frontend,
        input_names=["signal", "history"],
        output_names=["audio", "next_history"],
        # Bound the tail-slice contract explicitly: PyTorch 2.6 generates
        # an int64 upper-bound guard for the open-ended slice.
        export_dynamic_shapes=(
            ({2: torch.export.Dim("S", min=1, max=4096)}, None)
            if frontend == Frontend.TORCH_EXPORT
            else None
        ),
    )
    # Reset to a different nonzero history for each stream. Feed back Tract's
    # actual state, including chunks shorter than the history window.
    for chunks in ((1, 4, 2, 7, 3), (6, 1, 1, 5)):
        signal = torch.randn(1, 2, sum(chunks))
        history = torch.randn(1, 2, 2)
        with torch.no_grad():
            expected, final_history = model(signal, history)
        if frontend == Frontend.TORCH_EXPORT:
            validate_export_inputs(path, (signal, history))
        whole = _run(
            target,
            path,
            tmp_path,
            {"signal": signal.numpy(), "history": history.numpy()},
        )
        np.testing.assert_allclose(
            whole["audio"], expected.numpy(), atol=1e-5, rtol=1e-5
        )
        np.testing.assert_array_equal(
            whole["next_history"], final_history.numpy()
        )
        actual_history = history.numpy()
        outputs = []
        offset = 0
        for size in chunks:
            chunk = signal[:, :, offset : offset + size]
            if frontend == Frontend.TORCH_EXPORT:
                validate_export_inputs(
                    path, (chunk, torch.from_numpy(actual_history))
                )
            actual = _run(
                target,
                path,
                tmp_path,
                {"signal": chunk.numpy(), "history": actual_history},
            )
            outputs.append(actual["audio"])
            actual_history = actual["next_history"]
            offset += size
            np.testing.assert_array_equal(
                actual_history,
                torch.cat((history, signal[:, :, :offset]), dim=2)[
                    :, :, -2:
                ].numpy(),
            )
        np.testing.assert_allclose(
            np.concatenate(outputs, axis=2),
            expected.numpy(),
            atol=1e-5,
            rtol=1e-5,
        )
        np.testing.assert_array_equal(actual_history, final_history.numpy())


@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize("pulse", [1, 4, 8])
def test_audio_native_pulse(tmp_path, frontend, target, pulse):
    torch.manual_seed(42)
    model = WholeAudio(CausalAudio()).eval()
    target = target.with_dynamic_axes({"signal": {2: "S"}})
    path = export_model_to_nnef(
        model,
        (torch.randn(1, 2, 5),),
        tmp_path / "whole.nnef.tgz",
        target,
        frontend=frontend,
        input_names=["signal"],
        output_names=["audio"],
    )
    for length in (3, 19, 32):
        signal = torch.randn(1, 2, length)
        with torch.no_grad():
            expected = model(signal).numpy()
        if frontend == Frontend.TORCH_EXPORT:
            validate_export_inputs(path, (signal,))
        inputs = {"signal": signal.numpy()}
        whole = _run(target, path, tmp_path, inputs)
        np.testing.assert_allclose(
            whole["audio"], expected, atol=1e-5, rtol=1e-5
        )
        actual = _run(target, path, tmp_path, inputs, pulse)
        turns = (
            [actual["audio"]]
            if len(actual) == 1
            else [actual[f"turn_{i}/audio"] for i in range(len(actual))]
        )
        if length > pulse:
            assert len(turns) > 1
        assert all(value.shape == (1, 3, pulse) for value in turns)
        joined = np.concatenate(turns, axis=2)
        assert joined.shape[2] >= length
        # This causal, stride-one graph has zero output delay. Only discard
        # padding beyond the real signal; do not discard its partial pulse.
        np.testing.assert_allclose(
            joined[:, :, :length], expected, atol=1e-5, rtol=1e-5
        )
