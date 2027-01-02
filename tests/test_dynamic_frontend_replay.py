"""Fixed boundary regressions for same-artifact dynamic frontend replay."""

import pytest
import torch

from torch_to_nnef import Frontend
from torch_to_nnef.exceptions import (
    T2NErrorIOPytorchTractNotISO,
    T2NErrorNotImplemented,
)
from torch_to_nnef.frontend import CAPTURE_FRONTENDS
from torch_to_nnef.torch_graph.export_capture import size_oblivious_capture
from torch_to_nnef.utils import torch_version

from .proptest.dynamic_replay import check_replay
from .utils import TRACT_INFERENCES_TO_TESTS_APPROX

pytestmark = pytest.mark.skipif(
    torch_version() < "2.6.0", reason="paired dynamic contracts require 2.6"
)


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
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


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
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


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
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


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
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


class DynamicComposition(torch.nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def forward(self, x):
        batch, length, _ = x.shape
        if self.kind == "slice_reshape_reduce":
            tail = x[:, -2:, :]
            return tail.reshape(batch, tail.shape[1], 2, 2).sum(dim=-1)
        rest = length - 1
        head, tail = torch.split(x, [1, rest], dim=1)
        if self.kind == "split_transform_concat":
            return torch.cat((tail * 2 + 1, head - 3), dim=1)
        expanded = head.expand(batch, rest, 4)
        return tail.reshape(batch, rest, 2, 2) + expanded.reshape(
            batch, rest, 2, 2
        )


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize(
    "boundary", [False, True], ids=["interior", "boundary"]
)
@pytest.mark.parametrize(
    "kind,minimum,guard",
    [
        ("split_transform_concat", 1, r"\(\(-1\).*!= 1"),
        ("slice_reshape_reduce", 0, r"\(4\*.*!= 8"),
        ("shared_split_reshape_expand", 1, r"S = Dim\('S', min=3, max=8\)"),
    ],
    ids=["split_concat", "slice_reduce", "shared_shape"],
)
def test_dynamic_composition_replay(
    tmp_path, frontend, target, boundary, kind, minimum, guard, request
):
    error = None
    if boundary and frontend == Frontend.TORCH_EXPORT:
        error, match = (
            T2NErrorNotImplemented,
            "(?s)Constraints violated.*" + guard,
        )
        # Later PyTorch captures a size of one as a dynamic size: the split
        # boundary then replays. Depending on the release, the slice boundary
        # is still rejected or kept as a runtime assertion that the contract
        # rejects as narrowing.
        size_oblivious = size_oblivious_capture() is not None
        if size_oblivious and kind == "split_transform_concat":
            error = None
        elif size_oblivious and kind == "slice_reshape_reduce":
            match = (
                f"(?s)Constraints violated.*{guard}"
                "|narrowed requested shape contract.* S >= 2"
            )
    if error is not None:
        request.node.add_marker(
            pytest.mark.xfail(
                strict=True,
                raises=pytest.RaisesExc(error, match=match),
                reason="PyTorch rejects the explicit boundary domain",
            )
        )
    minimum = minimum if boundary else 3
    sizes = [(3, 5), (1, minimum), (4, 8), (0, 3), (3, 5)]
    if boundary:
        sizes += [(2, 2), (2, 1)]
    check_replay(
        tmp_path,
        kind,
        frontend,
        target,
        sizes,
        (minimum, 8),
        model=DynamicComposition(kind),
    )
