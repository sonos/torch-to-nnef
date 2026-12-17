"""Generate streaming contracts and replay each artifact across inputs."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given
from hypothesis import strategies as st

from torch_to_nnef import Frontend
from torch_to_nnef.frontend import CAPTURE_FRONTENDS
from torch_to_nnef.utils import torch_version

from .proptest.streaming import check_chained_history, check_native_pulse
from .utils import TRACT_INFERENCES_TO_TESTS_APPROX

pytestmark = pytest.mark.proptest


def pytest_generate_tests(metafunc):
    selected = metafunc.config.getoption("proptest_frontend")
    frontends = (
        CAPTURE_FRONTENDS if selected == "both" else (Frontend(selected),)
    )
    metafunc.parametrize("frontend", frontends)


@pytest.fixture(autouse=True)
def require_frontend(frontend):
    if frontend == Frontend.TORCH_EXPORT and torch_version() < "2.6.0":
        pytest.skip("torch.export frontend requires 2.6")


@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_streaming_history_property(frontend, target):
    @given(
        dilation=st.integers(1, 4),
        streams=st.lists(
            st.lists(st.integers(1, 12), min_size=2, max_size=6),
            min_size=2,
            max_size=3,
        ),
        seed=st.integers(0, 65535),
    )
    def check(dilation, streams, seed):
        with TemporaryDirectory(prefix="t2n-stream-") as directory:
            check_chained_history(
                Path(directory), frontend, target, dilation, streams, seed
            )

    check()


@st.composite
def pulse_cases(draw):
    stride = draw(st.integers(1, 3))
    return {
        "dilation": draw(st.integers(1, 4)),
        "stride": stride,
        "pulse": stride * draw(st.integers(1, 8)),
        "centered": draw(st.booleans()),
        "lengths": draw(
            st.lists(
                st.integers(stride + 1, 96),
                min_size=2,
                max_size=4,
                unique=True,
            )
        ),
        "seed": draw(st.integers(0, 65535)),
    }


@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_streaming_pulse_property(frontend, target):
    @given(case=pulse_cases())
    def check(case):
        with TemporaryDirectory(prefix="t2n-pulse-") as directory:
            check_native_pulse(Path(directory), frontend, target, **case)

    check()
