"""Measured export-zoo capture failures, never lowering failures.

Exact test IDs and error text keep unrelated failures visible. PyTorch 2.6
has its own measured series. Later releases capture an example size of one
as a dynamic size, so only requests whose full range cannot be captured are
marked there. See docs/contributing/export_e2e_parity.md for the supported
alternative contracts.
"""

import re

import pytest

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.torch_graph.export_capture import size_oblivious_capture
from torch_to_nnef.utils import torch_version

CAPTURE_FAILURES = {
    (
        "torch_export capture failed (no JIT fallback): Constraints v"
        "iolated (S)!"
    ): (
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.22.1>__LambdaOp()(torch.float32[1, 2, 1,"
        " 4])0]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.22.1>__LambdaOp()(torch.float32[1, 2, 1,"
        " 4])1]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.22.1>__LambdaOp()(torch.float32[2, 1])0]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.22.1>__LambdaOp()(torch.float32[2, 1])1]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.22.1>__LambdaOp()(torch.float32[2, 1])2]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.22.1>__LambdaOp()(torch.float32[2, 1])3]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.22.1>__UnfoldOverStreamLast()(torch.floa"
        "t32[2, 12])]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.22.1>__UnfoldOverStreamMiddle()(torch.fl"
        "oat32[2, 12, 4])]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.23.12>__LambdaOp()(torch.float32[1, 2, 1"
        ", 4])0]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.23.12>__LambdaOp()(torch.float32[1, 2, 1"
        ", 4])1]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.23.12>__LambdaOp()(torch.float32[2, 1])0"
        "]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.23.12>__LambdaOp()(torch.float32[2, 1])1"
        "]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.23.12>__LambdaOp()(torch.float32[2, 1])2"
        "]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.23.12>__LambdaOp()(torch.float32[2, 1])3"
        "]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.23.12>__UnfoldOverStreamLast()(torch.flo"
        "at32[2, 12])]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.23.12>__UnfoldOverStreamMiddle()(torch.f"
        "loat32[2, 12, 4])]",
    ),
    "torch_export capture failed (no JIT fallback): aten._fft_r2c.default": (
        "tests/test_fft.py::test_audio_replay_istft[torch_export-1-in"
        "ference_target0]",
        "tests/test_fft.py::test_audio_replay_istft[torch_export-1-in"
        "ference_target1]",
        "tests/test_fft.py::test_audio_replay_istft[torch_export-2-in"
        "ference_target0]",
        "tests/test_fft.py::test_audio_replay_istft[torch_export-2-in"
        "ference_target1]",
        "tests/test_fft.py::test_audio_replay_istft[torch_export-None"
        "-inference_target0]",
        "tests/test_fft.py::test_audio_replay_istft[torch_export-None"
        "-inference_target1]",
        "tests/test_fft.py::test_complex_and_fft_export[torch_export-"
        "<TractNNEF 0.22.1>__MyISTFT()(torch.float32[1, 64])3]",
        "tests/test_fft.py::test_complex_and_fft_export[torch_export-"
        "<TractNNEF 0.23.12>__MyISTFT()(torch.float32[1, 64])3]",
    ),
    (
        "torch_export capture failed (no JIT fallback): view_as_real "
        "is only supported for complex tensors"
    ): (
        "tests/test_mod.py::test_audio_replay_filterbank[torch_export"
        "-inference_target0]",
        "tests/test_mod.py::test_audio_replay_filterbank[torch_export"
        "-inference_target1]",
        "tests/test_mod.py::test_complex_and_fft_export[torch_export-"
        "<TractNNEF 0.22.1>__FilterbankFeatures()(torch.float32[1, 16"
        "000], torch.int64[1], )]",
        "tests/test_mod.py::test_complex_and_fft_export[torch_export-"
        "<TractNNEF 0.23.12>__FilterbankFeatures()(torch.float32[1, 1"
        "6000], torch.int64[1], )]",
    ),
}


def _on_both_targets(test, case):
    return tuple(
        f"{test}[torch_export-<TractNNEF {version}>__{case}]"
        for version in ("0.22.1", "0.23.12")
    )


_VIOLATED = (
    "torch_export capture failed (no JIT fallback): Constraints violated"
)
_DYNAMIC_AXES = "tests/test_dynamic_axes.py::test_dynamic_axes_exports"

# Each request covers sizes that capture cannot represent: eager unfold needs
# three elements and capture four for the middle axis, ISTFT needs five
# samples, the Filterbank featurizer branches on a batch of one, and
# expanding S to 2*S is only valid for lengths zero and one.
INVALID_REQUESTS = {
    f"{_VIOLATED} (S)!": (
        *_on_both_targets(_DYNAMIC_AXES, "LambdaOp()(torch.float32[2, 1])3"),
        *_on_both_targets(
            _DYNAMIC_AXES, "UnfoldOverStreamLast()(torch.float32[2, 12])"
        ),
        *_on_both_targets(
            _DYNAMIC_AXES, "UnfoldOverStreamMiddle()(torch.float32[2, 12, 4])"
        ),
    ),
    f"{_VIOLATED} (STREAM)!": _on_both_targets(
        "tests/test_fft.py::test_complex_and_fft_export",
        "MyISTFT()(torch.float32[1, 64])3",
    ),
    f"{_VIOLATED} (B, S)!": _on_both_targets(
        "tests/test_mod.py::test_complex_and_fft_export",
        "FilterbankFeatures()(torch.float32[1, 16000], torch.int64[1], )",
    ),
}


def mark_known_export_failures(items):
    if torch_version() < "2.6.0":
        return
    if size_oblivious_capture() is None:
        failures = CAPTURE_FAILURES
        reason = "PyTorch 2.6 capture limitation; see export_e2e_parity.md"
    else:
        failures = INVALID_REQUESTS
        reason = "Request covers sizes capture cannot represent"
    markers = {
        nodeid: pytest.mark.xfail(
            reason=reason,
            strict=True,
            raises=pytest.RaisesExc(
                T2NErrorNotImplemented, match="^" + re.escape(error)
            ),
        )
        for error, nodeids in failures.items()
        for nodeid in nodeids
    }
    for item in items:
        if marker := markers.get(item.nodeid):
            item.add_marker(marker)
