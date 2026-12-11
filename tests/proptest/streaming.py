"""Shared streaming execution checks for fixed and generated cases."""

import re
import subprocess

import numpy as np
import torch

from torch_to_nnef import Frontend, export_model_to_nnef, validate_export_inputs


class CausalAudio(torch.nn.Module):
    def __init__(self, dilation=1, stride=1):
        super().__init__()
        self.history_size = 2 * dilation
        self.conv = torch.nn.Conv1d(2, 3, 3, dilation=dilation, stride=stride)

    def forward(self, chunk, history):
        signal = torch.cat((history, chunk), dim=-1)
        return self.conv(signal).tanh(), signal[:, :, -self.history_size :]


class WholeAudio(torch.nn.Module):
    def __init__(self, audio, centered=False):
        super().__init__()
        self.audio = audio
        context = audio.history_size
        self.padding = (
            (context // 2, context // 2) if centered else (context, 0)
        )

    def forward(self, signal):
        return self.audio.conv(
            torch.nn.functional.pad(signal, self.padding)
        ).tanh()


def _run(target, path, tmp_path, inputs, pulse=None, symbol="S"):
    np.savez(tmp_path / "inputs.npz", **inputs)
    cmd = target.tract_cli.run_save_outputs_cmd_str(
        path, tmp_path / "inputs.npz", tmp_path / "actual.npz"
    )
    if pulse is not None:
        idx = cmd.index("run")
        cmd[idx:idx] = ["--pulse", f"{symbol}={pulse}"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    with np.load(tmp_path / "actual.npz") as outputs:
        return {key: outputs[key] for key in outputs.files}


def check_chained_history(
    tmp_path,
    frontend,
    target,
    dilation,
    streams=((1, 4, 2, 7, 3), (6, 1, 1, 5)),
    seed=42,
):
    torch.manual_seed(seed)
    model = CausalAudio(dilation=dilation).eval()
    if frontend == Frontend.JIT:
        target = target.with_dynamic_axes({"signal": {2: "S"}})
    path = export_model_to_nnef(
        model,
        (torch.randn(1, 2, 5), torch.randn(1, 2, model.history_size)),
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
    for chunks in streams:
        signal = torch.randn(1, 2, sum(chunks))
        history = torch.randn(1, 2, model.history_size)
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
                    :, :, -model.history_size :
                ].numpy(),
            )
        np.testing.assert_allclose(
            np.concatenate(outputs, axis=2),
            expected.numpy(),
            atol=1e-5,
            rtol=1e-5,
        )
        np.testing.assert_array_equal(actual_history, final_history.numpy())


class PulseTailMissing(AssertionError):
    """The CLI did not schedule enough turns for the complete output."""


def check_native_pulse(
    tmp_path,
    frontend,
    target,
    dilation,
    stride,
    pulse,
    centered,
    automatic_tail=False,
    lengths=None,
    seed=42,
):
    torch.manual_seed(seed)
    model = WholeAudio(CausalAudio(dilation, stride), centered).eval()
    if frontend == Frontend.JIT or stride == 1:
        target = target.with_dynamic_axes({"signal": {2: "S"}})
    symbol = (
        "export_0" if frontend == Frontend.TORCH_EXPORT and stride > 1 else "S"
    )
    path = export_model_to_nnef(
        model,
        (torch.randn(1, 2, 9),),
        tmp_path / "whole.nnef.tgz",
        target,
        frontend=frontend,
        input_names=["signal"],
        output_names=["audio"],
        export_dynamic_shapes=(
            ({2: torch.export.Dim("S", min=stride + 1, max=4096)},)
            if frontend == Frontend.TORCH_EXPORT and stride > 1
            else None
        ),
    )
    cmd = target.tract_cli.run_save_outputs_cmd_str(
        path, tmp_path / "inputs.npz", tmp_path / "actual.npz"
    )
    cmd = cmd[: cmd.index("run")] + [
        "--pulse",
        f"{symbol}={pulse}",
        "dump",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    summary = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)
    match = re.search(r"pulse.delay: 1,I64 (\d+)", summary)
    assert match, summary
    delay = int(match.group(1))
    assert "pulse.input_axes: 1,I64 2" in summary
    assert "pulse.output_axes: 1,I64 2" in summary
    for length in lengths or (stride + 1, 19, 32):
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
        # Supply enough zero tail to flush the declared delay and the last
        # strided output. Tract CLI's automatic split can undercount turns.
        output_length = (length + stride - 1) // stride
        turns_needed = (delay + output_length + pulse // stride - 1) // (
            pulse // stride
        )
        padded = np.pad(
            signal.numpy(), ((0, 0), (0, 0), (0, turns_needed * pulse - length))
        )
        if automatic_tail or (stride == 1 and not centered):
            padded = signal.numpy()
        actual = _run(target, path, tmp_path, {"signal": padded}, pulse, symbol)
        turns = (
            [actual["audio"]]
            if len(actual) == 1
            else [actual[f"turn_{i}/audio"] for i in range(len(actual))]
        )
        assert all(value.shape == (1, 3, pulse // stride) for value in turns)
        joined = np.concatenate(turns, axis=2)
        assert expected.shape[2] == output_length
        if joined.shape[2] < delay + output_length:
            raise PulseTailMissing(
                f"{joined.shape[2]} frames available; "
                f"need {delay + output_length}"
            )
        # Use declared output delay, never infer alignment from the reference.
        # Preserve every real output, including the final partial pulse.
        np.testing.assert_allclose(
            joined[:, :, delay : delay + output_length],
            expected,
            atol=1e-5,
            rtol=1e-5,
        )
