"""Generate bounded shape contracts and replay each exported artifact."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given
from hypothesis import strategies as st

from torch_to_nnef import Frontend, TractNNEF
from torch_to_nnef.frontend import CAPTURE_FRONTENDS
from torch_to_nnef.utils import torch_version

from .proptest.dynamic_replay import check_replay

pytestmark = pytest.mark.proptest


def pytest_generate_tests(metafunc):
    selected = metafunc.config.getoption("proptest_frontend")
    frontends = (
        CAPTURE_FRONTENDS if selected == "both" else (Frontend(selected),)
    )
    metafunc.parametrize("frontend", frontends, ids=lambda value: value.value)


@pytest.mark.parametrize(
    "kind,minimum",
    [
        ("reshape", 0),
        ("slice", 0),
        ("split", 1),
        ("broadcast", 0),
        ("reduce", 0),
    ],
)
def test_dynamic_replay_property(frontend, kind, minimum):
    if torch_version() < "2.6.0":
        pytest.skip("explicit paired shape contracts require PyTorch 2.6")

    @given(data=st.data(), offset=st.integers(-8, 8))
    def check(data, offset):
        capture = data.draw(st.integers(max(minimum, 3), 7), label="capture")
        maximum = capture + data.draw(
            st.integers(1, 4), label="range_extension"
        )
        extra = data.draw(
            st.lists(
                st.tuples(st.integers(0, 4), st.integers(minimum, maximum)),
                min_size=1,
                max_size=3,
            ),
            label="replay_shapes",
        )
        sizes = [(3, capture), (1, minimum), (4, maximum), (0, capture), *extra]
        if minimum == 0:
            sizes += [(2, 1), (2, 0), (0, 0)]
        with TemporaryDirectory(prefix="t2n-dynamic-replay-") as directory:
            check_replay(
                Path(directory),
                kind,
                frontend,
                TractNNEF.latest(),
                sizes,
                (minimum, maximum),
                offset,
            )

    check()
