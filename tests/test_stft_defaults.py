"""Public and ATen STFT defaults across static and dynamic time axes."""

import pytest
import torch

from tests.proptest.comparator import assert_outputs_close_nan_aware
from tests.test_symbolic_window_ops import _check_dynamic
from torch_to_nnef import TractNNEF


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
def test_istft_dynamic_overlap(tmp_path, n_fft, hop, center, window, batch):
    # Replay lengths chosen so istft covers the whole signal (torch drops
    # the trailing partial hop otherwise).
    lengths = [(k - 1) * hop + (0 if center else n_fft) for k in (17, 9, 30)]
    shape = (lambda n: (2, n)) if batch else (lambda n: (n,))
    _check_dynamic(
        tmp_path,
        ISTFTRoundTrip(n_fft, hop, center=center, window=window),
        [(torch.randn(*shape(n)),) for n in lengths],
        {"input_0": {int(batch): "T"}},
        TractNNEF.latest(),
    )
