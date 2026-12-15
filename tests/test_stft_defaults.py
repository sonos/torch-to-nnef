"""Public and ATen STFT defaults across static and dynamic time axes."""

import math
import subprocess

import numpy as np
import pytest
import torch

from tests.proptest.comparator import assert_outputs_close_nan_aware
from tests.test_symbolic_window_ops import _check_dynamic
from tests.utils import TRACT_INFERENCES_TO_TESTS_APPROX
from torch_to_nnef import TractNNEF, export_model_to_nnef


class STFT(torch.nn.Module):
    def __init__(
        self,
        *,
        direct=False,
        centered_schema=False,
        center=False,
        window=False,
        win_length=None,
        normalized=False,
        onesided=None,
        dtype=torch.float32,
        align=None,
        return_complex=True,
        complex_input=False,
    ):
        super().__init__()
        self.complex_input = complex_input
        self.return_complex = return_complex
        self.direct, self.centered_schema = direct, centered_schema
        self.center, self.win_length = center, win_length
        self.normalized, self.onesided, self.align = normalized, onesided, align
        self.register_buffer(
            "window",
            torch.hann_window(win_length or 8, dtype=dtype) if window else None,
        )

    def forward(self, x):
        if self.complex_input:
            x = torch.view_as_complex(torch.stack((x, x * 0.5), dim=-1))
        if self.direct:
            args = [x, 8, None, self.win_length, self.window]
            if self.centered_schema:
                args += [self.center, "reflect"]
            args += [self.normalized, self.onesided, self.return_complex]
            if self.align is not None:
                args += [self.align]
            op = (
                torch.ops.aten.stft.center
                if self.centered_schema
                else torch.ops.aten.stft.default
            )
            y = op(*args)
        else:
            kwargs = (
                {} if self.align is None else {"align_to_window": self.align}
            )
            y = torch.stft(
                x,
                8,
                win_length=self.win_length,
                window=self.window,
                center=self.center,
                normalized=self.normalized,
                onesided=self.onesided,
                return_complex=self.return_complex,
                **kwargs,
            )
        return torch.view_as_real(y) if self.return_complex else y


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize(
    "window,win_length", [(False, None), (False, 4), (True, 4)]
)
@pytest.mark.parametrize("normalized,onesided", [(False, None), (True, False)])
def test_stft_defaults(center, window, win_length, normalized, onesided):
    assert_outputs_close_nan_aware(
        STFT(
            center=center,
            window=window,
            win_length=win_length,
            normalized=normalized,
            onesided=onesided,
        ),
        (torch.randn(2, 32),),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize(
    "centered_schema,center", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_stft_direct(centered_schema, center, dtype):
    assert_outputs_close_nan_aware(
        STFT(
            direct=True,
            centered_schema=centered_schema,
            center=center,
            dtype=dtype,
            normalized=True,
        ),
        (torch.randn(32, dtype=dtype),),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("center", [False, True])
def test_stft_defaults_dynamic(tmp_path, center):
    _check_dynamic(
        tmp_path,
        STFT(center=center, win_length=4),
        [(torch.randn(2, n),) for n in (32, 48, 20)],
        {"input_0": {1: "T"}},
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("align", [False, True])
def test_stft_align_to_window(align):
    if "align_to_window" not in str(torch.ops.aten.stft.default._schema):
        pytest.skip("PyTorch does not expose align_to_window")
    assert_outputs_close_nan_aware(
        STFT(win_length=4, window=True, align=align),
        (torch.randn(32),),
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("center", [False, True])
def test_stft_direct_center_dynamic(tmp_path, center):
    _check_dynamic(
        tmp_path,
        STFT(direct=True, centered_schema=True, center=center),
        [(torch.randn(n),) for n in (32, 48, 20)],
        {"input_0": {0: "T"}},
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("direct", [False, True])
def test_stft_real_output(direct):
    assert_outputs_close_nan_aware(
        STFT(direct=direct, return_complex=False),
        (torch.randn(32),),
        TractNNEF.latest(),
    )


def test_stft_float64_window():
    assert_outputs_close_nan_aware(
        STFT(window=True, dtype=torch.float64, normalized=True),
        (torch.randn(32),),
        TractNNEF.latest(),
    )


def test_stft_complex_default_onesided():
    assert_outputs_close_nan_aware(
        STFT(complex_input=True),
        (torch.randn(32),),
        TractNNEF.latest(),
    )


class ISTFTRoundTrip(torch.nn.Module):
    def __init__(self, n_fft, hop_length, center=True, window="hann"):
        super().__init__()
        self.n_fft, self.hop_length, self.center = n_fft, hop_length, center
        build = {"hann": torch.hann_window, "hamming": torch.hamming_window}
        self.register_buffer("window", build[window](n_fft))

    def forward(self, x):
        kwargs = {
            "n_fft": self.n_fft,
            "hop_length": self.hop_length,
            "window": self.window,
            "center": self.center,
        }
        spec = torch.stft(x, return_complex=True, **kwargs)
        return torch.istft(spec, **kwargs)


# Hann vanishes at its edges, so torch rejects it for `center=False`.
ISTFT_DYNAMIC_CASES = [
    (16, 4, True, "hann"),
    (16, 3, True, "hann"),
    (12, 5, True, "hann"),
    (8, 4, True, "hann"),
    (16, 4, False, "hamming"),
    (12, 5, False, "hamming"),
    (8, 4, False, "hamming"),
]


@pytest.mark.parametrize("n_fft,hop,center,window", ISTFT_DYNAMIC_CASES)
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize(
    "inference_target",
    TRACT_INFERENCES_TO_TESTS_APPROX,
    ids=lambda target: f"tract_{target.version}",
)
def test_istft_dynamic_overlap(
    tmp_path, n_fft, hop, center, window, batch, inference_target
):
    # Replay lengths chosen so istft covers the whole signal (torch drops
    # the trailing partial hop otherwise).
    lengths = [(k - 1) * hop + (0 if center else n_fft) for k in (17, 9, 30)]
    shape = (lambda n: (2, n)) if batch else (lambda n: (n,))
    _check_dynamic(
        tmp_path,
        ISTFTRoundTrip(n_fft, hop, center=center, window=window),
        [(torch.randn(*shape(n)),) for n in lengths],
        {"input_0": {int(batch): "T"}},
        inference_target,
    )


def _vorbis_window(n):
    i = torch.arange(n, dtype=torch.float32)
    return torch.sin(math.pi / 2 * torch.sin(math.pi * (i + 0.5) / n) ** 2)


class PulsedRoundTrip(torch.nn.Module):
    """`center=False` stft to istft, optionally front-padded by `pre_pad`."""

    def __init__(self, n_fft, hop_length, window, pre_pad=0):
        super().__init__()
        self.n_fft, self.hop_length, self.pre_pad = n_fft, hop_length, pre_pad
        self.register_buffer("window", window)

    def forward(self, x):
        if self.pre_pad:
            x = torch.nn.functional.pad(x, (self.pre_pad, 0))
        kwargs = {
            "n_fft": self.n_fft,
            "hop_length": self.hop_length,
            "window": self.window,
            "center": False,
        }
        spec = torch.stft(x, return_complex=True, **kwargs)
        y = torch.istft(spec, **kwargs)
        return y[..., self.pre_pad :]


def _run_tract(cli, model_path, inputs_path, outputs_path, pulse=None):
    cmd = cli.run_save_outputs_cmd_str(model_path, inputs_path, outputs_path)
    if pulse is not None:
        run_at = cmd.index("run")
        cmd[run_at:run_at] = ["--pulse", f"STREAM={pulse}"]
    subprocess.run(cmd, check=True, capture_output=True)
    outputs = np.load(outputs_path)
    turns = sorted(
        (k for k in outputs.files if k.endswith("/output")),
        key=lambda k: int(k.split("/")[0].removeprefix("turn_")),
    )
    if not turns:
        return outputs["output"]
    return np.concatenate([outputs[k] for k in turns], axis=-1)


# Hamming 16/4 overlaps four frames per sample, 16/3 has a hop that does
# not divide `n_fft`; the vorbis 320/160 cases
# mirror the DPDFNet streaming export, with and without its one-hop pad.
PULSE_CASES = [
    ("hamming_16_4", 16, 4, torch.hamming_window(16), 0),
    ("hamming_16_3", 16, 3, torch.hamming_window(16), 0),
    ("vorbis_320_160", 320, 160, _vorbis_window(320), 0),
    ("vorbis_320_160_pad", 320, 160, _vorbis_window(320), 160),
]


@pytest.mark.parametrize(
    "n_fft,hop,window,pre_pad",
    [case[1:] for case in PULSE_CASES],
    ids=[case[0] for case in PULSE_CASES],
)
def test_istft_pulse_matches_batch(tmp_path, n_fft, hop, window, pre_pad):
    model = PulsedRoundTrip(n_fft, hop, window, pre_pad=pre_pad).eval()
    torch.manual_seed(0)
    audio = torch.randn(1, 40 * hop)
    target = TractNNEF(
        TractNNEF.latest_version(),
        check_io=False,
        dynamic_axes={"input_0": {1: "STREAM"}},
    )
    model_path = tmp_path / "model.nnef.tgz"
    with torch.no_grad():
        export_model_to_nnef(
            model=model,
            args=(audio,),
            file_path_export=model_path,
            inference_target=target,
            input_names=["input_0"],
            output_names=["output"],
        )
    inputs_path = tmp_path / "inputs.npz"
    np.savez(inputs_path, input_0=audio.numpy())
    cli = target.tract_cli
    batch = _run_tract(cli, model_path, inputs_path, tmp_path / "batch.npz")
    # Loose: vorbis edge samples divide by a window^2 near 1e-9.
    with torch.no_grad():
        np.testing.assert_allclose(batch, model(audio).numpy(), atol=1e-2)
    for pulse in (hop, 2 * hop):
        pulsed = _run_tract(
            cli, model_path, inputs_path, tmp_path / "pulse.npz", pulse=pulse
        )
        # Overlap-add waits for a frame to complete: `n_fft - hop` samples,
        # rounded up to whole hops.
        ola_delay = math.ceil((n_fft - hop) / hop) * hop
        delay = ola_delay + pre_pad
        aligned = pulsed[..., delay : delay + batch.shape[-1]]
        # Tract stops the bound stream before the last frame's tail: those
        # samples must stay bounded, not match.
        kept = batch.shape[-1] - ola_delay
        np.testing.assert_allclose(
            aligned[..., :kept], batch[..., :kept], atol=1e-4, rtol=1e-4
        )
        assert np.isfinite(pulsed).all()
        assert np.abs(pulsed).max() <= 2 * np.abs(batch).max()
