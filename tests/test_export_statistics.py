"""Statistical capture metadata, runtime values and host contracts."""

import tarfile

import pytest
import torch

from torch_to_nnef import (
    Frontend,
    TractNNEF,
    export_model_to_nnef,
    validate_export_inputs,
)
from torch_to_nnef.exceptions import (
    T2NErrorInvalidArgument,
    T2NErrorNotImplemented,
)
from torch_to_nnef.frontend import CAPTURE_FRONTENDS
from torch_to_nnef.inference_target.tract import TractCheckTolerance
from torch_to_nnef.op.namespaces import T2N_EXPORT_NAMESPACE
from torch_to_nnef.utils import torch_version

from .test_export_frontend import run_cases
from .wrapper import BinaryPrimitive, UnaryPrimitive

pytestmark = pytest.mark.skipif(
    torch_version() < "2.6.0", reason="export needs PyTorch 2.6"
)


def test_bincount_fractional_downstream(tmp_path):
    # The dtype must be right during capture, not patched only at the emitter:
    # otherwise downstream computations would inherit the wrong fake dtype.
    model = BinaryPrimitive(lambda x, w: torch.bincount(x, w).square())
    cases = [(torch.tensor([0]), torch.tensor([v])) for v in (1.5, 2.25, -0.5)]
    path = run_cases(
        tmp_path,
        model,
        cases,
        target=TractNNEF.latest().with_check_io_tolerance(
            TractCheckTolerance.EXACT
        ),
    )
    with tarfile.open(path) as archive:
        assert (
            T2N_EXPORT_NAMESPACE
            not in archive.extractfile("graph.nnef").read().decode()
        )


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64])
@pytest.mark.parametrize("minlength", [0, 7])
def test_weighted_bincount_replay(tmp_path, frontend, dtype, minlength):
    model = BinaryPrimitive(
        lambda x, w: torch.bincount(x, w, minlength=minlength)
    )
    cases = [
        (torch.tensor(x), torch.tensor(w, dtype=dtype))
        for x, w in [
            ([0, 0, 2], [1.5, -0.5, 2.25]),
            ([4, 1], [-2.25, 0.5]),
            ([1, 0, 0, 6, 6], [1, 2, 3, 0.5, -1.5]),
        ]
    ]
    kwargs = {"axes": {"input_0": {0: "N"}, "input_1": {0: "N"}}}
    if frontend == Frontend.TORCH_EXPORT:
        length = torch.export.Dim("N", min=2, max=6)
        kwargs = {"shapes": ({0: length}, {0: length})}
    run_cases(tmp_path, model, cases, frontend=frontend, **kwargs)


@pytest.mark.parametrize("empty", [False, True])
def test_bincount_unweighted(tmp_path, empty):
    model = UnaryPrimitive(lambda x: torch.bincount(x, minlength=3))
    cases = [
        (torch.tensor(v, dtype=torch.int64),)
        for v in ([[], []] if empty else [[0, 2, 2], [6, 0, 1]])
    ]
    path = run_cases(tmp_path, model, cases)
    if not empty:
        with pytest.raises(T2NErrorInvalidArgument, match="data constraint"):
            validate_export_inputs(path, (torch.tensor([-1, 2, 2]),))


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
@pytest.mark.parametrize(
    "indices",
    [lambda x: x.argmax(-1), lambda x: (x > 0).sum(-1) + 1],
    ids=["argmax", "shifted_count"],
)
def test_bincount_computed_indices(tmp_path, frontend, indices):
    # Indices computed in the graph cannot be checked on the host: the
    # contract must not reject the export for it.
    model = UnaryPrimitive(lambda x: torch.bincount(indices(x), minlength=4))
    cases = [(torch.randn(3, 5),), (torch.randn(6, 5),)]
    kwargs = {"axes": {"input_0": {0: "N"}}}
    if frontend == Frontend.TORCH_EXPORT:
        kwargs = {"shapes": ({0: torch.export.Dim("N", min=1, max=8)},)}
    run_cases(tmp_path, model, cases, frontend=frontend, **kwargs)


def test_bincount_weighted_empty_rejected(tmp_path):
    model = BinaryPrimitive(lambda x, w: torch.bincount(x, w))
    with pytest.raises(T2NErrorNotImplemented):
        export_model_to_nnef(
            model,
            (torch.empty(0, dtype=torch.int64), torch.empty(0)),
            tmp_path / "empty.nnef.tar",
            TractNNEF.latest(),
            frontend=Frontend.TORCH_EXPORT,
        )


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
@pytest.mark.parametrize(
    "mode", ["linear", "lower", "higher", "nearest", "midpoint"]
)
@pytest.mark.parametrize("vector", [False, True])
def test_quantile_replay(tmp_path, frontend, mode, vector):
    model = BinaryPrimitive(
        lambda x, q: torch.quantile(
            x, q, dim=1, keepdim=True, interpolation=mode
        )
    )
    cases = []
    for size, q in [(4, [0.25, 0.75]), (7, [0.0, 1.0]), (2, [0.5, 0.5])]:
        values = torch.arange(2 * size, dtype=torch.float64).reshape(2, size)
        cases.append(
            (
                values.flip(1),
                torch.tensor(q if vector else q[0], dtype=torch.float64),
            )
        )
    kwargs = {"axes": {"input_0": {1: "N"}}}
    if frontend == Frontend.TORCH_EXPORT:
        kwargs = {"shapes": ({1: torch.export.Dim("N", min=2, max=8)}, {})}
    path = run_cases(tmp_path, model, cases, frontend=frontend, **kwargs)
    if frontend == Frontend.TORCH_EXPORT:
        for bad in (-0.1, 1.1, float("nan")):
            q = torch.full_like(cases[0][1], bad)
            with pytest.raises(
                T2NErrorInvalidArgument, match="data constraint"
            ):
                validate_export_inputs(path, (cases[0][0], q))
            with pytest.raises(
                T2NErrorInvalidArgument, match="data constraint"
            ):
                validate_export_inputs(path, (cases[0][0].numpy(), q.numpy()))


@pytest.mark.parametrize("q", [0.5, torch.tensor([0.0, 1.0]), torch.empty(0)])
def test_quantile_constant_q(tmp_path, q):
    model = UnaryPrimitive(lambda x: torch.quantile(x, q))
    run_cases(
        tmp_path,
        model,
        [(torch.tensor([3.0, 1.0, 2.0]),), (torch.tensor([8.0, -1.0, 4.0]),)],
    )


@pytest.mark.parametrize("kind", ["quantile", "weighted", "unweighted"])
def test_statistics_fake_metadata(kind):
    from torch_to_nnef.torch_graph.export_statistics import (
        capture_bincount,
        capture_quantile,
    )

    if kind == "quantile":
        op, args = (
            capture_quantile,
            (
                torch.randn(2, 3),
                torch.tensor([0.0, 0.5, 1.0]),
                1,
                True,
                "linear",
            ),
        )
    else:
        op = capture_bincount
        args = (
            torch.tensor([0, 2, 2]),
            torch.tensor([1.5, -0.5, 2.25]) if kind == "weighted" else None,
            4,
        )
    torch.library.opcheck(
        op, args, test_utils=("test_schema", "test_faketensor")
    )


def test_quantile_dynamic_q_length(tmp_path):
    model = BinaryPrimitive(lambda x, q: torch.quantile(x, q, dim=0))
    cases = [
        (torch.arange(8.0).reshape(4, 2), torch.linspace(0, 1, n))
        for n in (3, 1, 4, 0)
    ]
    run_cases(
        tmp_path,
        model,
        cases,
        shapes=({}, {0: torch.export.Dim("Q", min=0, max=4)}),
    )


def test_weighted_bincount_rejects_empty_replay(tmp_path):
    model = BinaryPrimitive(lambda x, w: torch.bincount(x, w))
    length = torch.export.Dim("N", min=1, max=5)
    path = run_cases(
        tmp_path,
        model,
        [(torch.tensor([0, 1, 1]), torch.tensor([1.5, 0.5, -0.5]))],
        shapes=({0: length}, {0: length}),
    )
    with pytest.raises(T2NErrorInvalidArgument):
        validate_export_inputs(
            path, (torch.empty(0, dtype=torch.int64), torch.empty(0))
        )


@pytest.mark.parametrize("api", ["method", "aten", "keyword"])
def test_quantile_api_variants(tmp_path, api):
    def apply(x):
        if api == "method":
            return x.quantile(0.5)
        if api == "aten":
            return torch.ops.aten.quantile.scalar(x, 0.5)
        return torch.quantile(input=x, q=0.5)

    run_cases(
        tmp_path, UnaryPrimitive(apply), [(torch.tensor([1.0, 3.0, 2.0]),)]
    )


def test_bincount_dynamic_empty_replay(tmp_path):
    model = UnaryPrimitive(lambda x: torch.bincount(x))
    cases = [
        (torch.tensor(v, dtype=torch.int64),)
        for v in ([0, 2, 2], [], [4], [1, 0])
    ]
    run_cases(
        tmp_path,
        model,
        cases,
        shapes=({0: torch.export.Dim("N", min=0, max=6)},),
    )
