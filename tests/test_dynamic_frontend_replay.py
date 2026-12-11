"""Fixed boundary regressions for same-artifact dynamic frontend replay."""

import pytest
import torch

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
def test_slice_split_edge_replay(tmp_path, frontend, target, kind, minimum):
    check_replay(
        tmp_path,
        kind,
        frontend,
        target,
        [(3, 5), (2, 2), (1, 1)] + ([(1, 0)] if minimum == 0 else []),
        (minimum, 8),
    )


class SplitBoundary(torch.nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        return torch.split(x, [0, 1, x.shape[self.axis] - 1, 0], dim=self.axis)


@pytest.mark.parametrize("frontend", list(Frontend))
@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.bool])
def test_split_empty_positions_and_dtypes(
    tmp_path, frontend, target, axis, dtype
):
    from .test_export_frontend import run_cases

    cases = []
    for length in (5, 1, 2, 8):
        shape = (length, 3) if axis == 0 else (3, length)
        x = torch.arange(3 * length).reshape(shape)
        if dtype == torch.bool:
            x = x % 2 == 0
        elif dtype == torch.int64:
            x += 2**40
        cases.append((x.to(dtype),))
    dimension = axis % 2
    run_cases(
        tmp_path,
        SplitBoundary(axis),
        cases,
        frontend=frontend,
        target=target,
        shapes=({dimension: torch.export.Dim("S", min=1, max=8)},)
        if frontend == Frontend.TORCH_EXPORT
        else None,
        axes={"input_0": {dimension: "S"}}
        if frontend == Frontend.JIT
        else None,
    )
