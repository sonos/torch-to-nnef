"""Fixed streaming regressions across capture frontends."""

import pytest

from torch_to_nnef import Frontend
from torch_to_nnef.frontend import CAPTURE_FRONTENDS
from torch_to_nnef.utils import torch_version

from .proptest.streaming import (
    PulseTailMissing,
    check_chained_history,
    check_native_pulse,
)
from .utils import TRACT_INFERENCES_TO_TESTS_APPROX


@pytest.fixture(params=list(CAPTURE_FRONTENDS))
def frontend(request):
    if request.param == Frontend.TORCH_EXPORT and torch_version() < "2.6.0":
        pytest.skip("torch.export frontend requires 2.6")
    return request.param


@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize("dilation", [1, 3])
def test_audio_chained_history(tmp_path, frontend, target, dilation):
    check_chained_history(tmp_path, frontend, target, dilation)


@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize(
    "dilation,stride,pulse,centered",
    [
        (1, 1, 1, False),
        (1, 1, 4, False),
        (1, 1, 8, False),
        (3, 1, 1, False),
        (3, 1, 4, False),
        (1, 2, 2, False),
        (2, 2, 2, False),
        (3, 2, 4, False),
        (2, 3, 6, False),
        (1, 2, 2, True),
        (3, 1, 4, True),
        (3, 2, 4, True),
    ],
)
def test_audio_native_pulse(
    tmp_path, frontend, target, dilation, stride, pulse, centered
):
    check_native_pulse(
        tmp_path, frontend, target, dilation, stride, pulse, centered
    )


@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.xfail(
    strict=True,
    raises=PulseTailMissing,
    reason="Tract CLI automatic strided pulse scheduling truncates the tail",
)
def test_cli_strided_tail(tmp_path, frontend, target):
    check_native_pulse(
        tmp_path, frontend, target, 2, 3, 6, False, automatic_tail=True
    )
