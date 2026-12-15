"""Measured PyTorch 2.6 export-zoo capture failures, never lowering failures.

Exact test IDs and error text keep unrelated failures visible. Only the
measured 2.6 series is marked; newer capture engines must qualify normally.
See docs/contributing/export_e2e_parity.md for supported alternative contracts.
"""

import re

import pytest

from torch_to_nnef.exceptions import T2NErrorNotImplemented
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
        "export-<TractNNEF 0.23.11>__LambdaOp()(torch.float32[1, 2, 1"
        ", 4])0]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.23.11>__LambdaOp()(torch.float32[1, 2, 1"
        ", 4])1]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.23.11>__LambdaOp()(torch.float32[2, 1])0"
        "]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.23.11>__LambdaOp()(torch.float32[2, 1])1"
        "]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.23.11>__LambdaOp()(torch.float32[2, 1])2"
        "]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.23.11>__LambdaOp()(torch.float32[2, 1])3"
        "]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.23.11>__UnfoldOverStreamLast()(torch.flo"
        "at32[2, 12])]",
        "tests/test_dynamic_axes.py::test_dynamic_axes_exports[torch_"
        "export-<TractNNEF 0.23.11>__UnfoldOverStreamMiddle()(torch.f"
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
        "<TractNNEF 0.23.11>__MyISTFT()(torch.float32[1, 64])3]",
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
        "<TractNNEF 0.23.11>__FilterbankFeatures()(torch.float32[1, 1"
        "6000], torch.int64[1], )]",
    ),
}


def mark_known_export_failures(items):
    if not "2.6.0" <= torch_version() < "2.7.0":
        return
    markers = {
        nodeid: pytest.mark.xfail(
            reason="PyTorch 2.6 capture limitation; see export_e2e_parity.md",
            strict=True,
            raises=pytest.RaisesExc(
                T2NErrorNotImplemented, match="^" + re.escape(error)
            ),
        )
        for error, nodeids in CAPTURE_FAILURES.items()
        for nodeid in nodeids
    }
    for item in items:
        if marker := markers.get(item.nodeid):
            item.add_marker(marker)
