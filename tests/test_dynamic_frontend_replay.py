"""Fixed boundary regressions for same-artifact dynamic frontend replay."""

import pytest

from torch_to_nnef import Frontend
from torch_to_nnef.exceptions import T2NErrorIOPytorchTractNotISO
from torch_to_nnef.utils import torch_version

from .proptest.dynamic_replay import check_replay
from .utils import TRACT_INFERENCES_TO_TESTS_APPROX

pytestmark = pytest.mark.skipif(
    torch_version() < "2.6.0", reason="paired dynamic contracts require 2.6"
)


@pytest.mark.parametrize("frontend", list(Frontend))
@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize(
    "kind,minimum",
    [
        ("reshape", 1),
        ("slice", 3),
        ("split", 2),
        ("broadcast", 0),
        ("reduce", 0),
    ],
)
def test_dynamic_primitive_replay(tmp_path, kind, minimum, frontend, target):
    sizes = [(3, 5), (1, minimum), (4, 8), (2, 3), (0, 5)]
    if minimum == 0:
        sizes += [(2, 1), (2, 0), (0, 0)]
    check_replay(tmp_path, kind, frontend, target, sizes, (minimum, 8))


@pytest.mark.parametrize("frontend", list(Frontend))
@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_reshape_empty_replay(tmp_path, frontend, target, request):
    if target.version == "0.22.1":
        request.node.add_marker(
            pytest.mark.xfail(
                strict=True,
                raises=pytest.RaisesExc(
                    T2NErrorIOPytorchTractNotISO,
                    match="Remove a non-1 axis: axis 2 in 1,0,4,F32",
                ),
                reason="Tract 0.22.1 cannot merge the zero-length reshape axis",
            )
        )
    check_replay(
        tmp_path,
        "reshape",
        frontend,
        target,
        [(3, 5), (1, 0), (2, 0), (0, 0)],
        (0, 8),
    )


@pytest.mark.parametrize("frontend", list(Frontend))
@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize("kind,minimum", [("slice", 0), ("split", 1)])
def test_slice_split_edge_replay(
    tmp_path, frontend, target, kind, minimum, request
):
    if kind == "split":
        request.node.add_marker(
            pytest.mark.xfail(
                strict=True,
                raises=pytest.RaisesExc(
                    T2NErrorIOPytorchTractNotISO,
                    match=(
                        r"Invalid slicing range 1\.\.1 on axis 1 "
                        r"for 1,1,4,F32"
                    ),
                ),
                reason="Tract rejects split sections becoming empty at runtime",
            )
        )
    check_replay(
        tmp_path,
        kind,
        frontend,
        target,
        [(3, 5), (2, 2), (1, 1)] + ([(1, 0)] if minimum == 0 else []),
        (minimum, 8),
    )
