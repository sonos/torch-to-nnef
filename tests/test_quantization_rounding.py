"""PyTorch quantizer rounding order, independently of native layer kernels."""

import pytest
import torch
from torch import nn

from torch_to_nnef import TractNNEF
from torch_to_nnef.frontend import CAPTURE_FRONTENDS
from torch_to_nnef.inference_target.tract import TractCheckTolerance
from torch_to_nnef.utils import torch_version

from .test_export_frontend import run_cases

pytestmark = pytest.mark.skipif(
    torch_version() < "2.6.0",
    reason="paired frontend quantization requires 2.6",
)


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
@pytest.mark.parametrize("version", ["0.22.1", "0.23.11"])
@pytest.mark.parametrize("zero_point", [0, 1, 126, 127, 128, 255])
@pytest.mark.parametrize("scale", [0.25, 0.1])
def test_quantizer_half_steps(tmp_path, frontend, version, zero_point, scale):
    model = nn.Sequential(
        nn.quantized.Quantize(scale, zero_point, torch.quint8),
        nn.quantized.DeQuantize(),
    ).eval()
    steps = torch.tensor(
        [
            -300,
            -128.5,
            -127.5,
            -2.5,
            -1.5,
            -0.5,
            0.5,
            1.5,
            2.5,
            126.5,
            127.5,
            254.5,
            255.5,
            300,
        ]
    )
    ties = steps * scale
    cases = [
        (ties.unsqueeze(0),),
        (
            torch.nextafter(
                ties, torch.full_like(ties, -float("inf"))
            ).unsqueeze(0),
        ),
        (
            torch.nextafter(
                ties, torch.full_like(ties, float("inf"))
            ).unsqueeze(0),
        ),
    ]
    run_cases(
        tmp_path,
        model,
        cases,
        frontend=frontend,
        target=TractNNEF(
            version=version, check_io_tolerance=TractCheckTolerance.EXACT
        ),
    )
