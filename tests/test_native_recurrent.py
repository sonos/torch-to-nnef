import tarfile

import pytest
import torch

from tests.utils import check_model_io_test
from torch_to_nnef.inference_target import TractNNEF


def _check(model, inputs, op, version=None):
    def inspect_graph(_, path):
        with tarfile.open(path) as archive:
            graph = archive.extractfile("graph.nnef").read().decode()
        assert f" = {op}(" in graph

    target = TractNNEF.latest() if version is None else TractNNEF(version)
    check_model_io_test(
        model, inputs, target, callback_post_export=inspect_graph
    )


@pytest.mark.parametrize("kind", ["gru", "lstm"])
@pytest.mark.parametrize("bidi", [False, True])
def test_native_sequence(kind, bidi):
    class Sequence(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seq = getattr(torch.nn, kind.upper())(
                3,
                5,
                num_layers=2,
                batch_first=True,
                bidirectional=bidi,
                bias=bidi,
            )

        def forward(self, x):
            y, state = self.seq(x)
            if kind == "gru":
                return y, state
            return y, state[0], state[1]

    _check(Sequence(), (torch.randn(2, 7, 3),), f"tract_core_{kind}_seq")


@pytest.mark.parametrize("kind", ["gru", "lstm"])
@pytest.mark.parametrize("bias", [False, True])
def test_native_cell(kind, bias):
    class Step(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cell = getattr(torch.nn, kind.upper() + "Cell")(
                3, 5, bias=bias
            )

        def forward(self, x, h):
            if kind == "gru":
                return self.cell(x, h)
            return self.cell(x, (h, h + 1))

    _check(
        Step(),
        (torch.randn(2, 3), torch.randn(2, 5)),
        f"tract_core_{kind}_epilogue",
    )


def test_gru_implicit_state():
    _check(
        torch.nn.Sequential(torch.nn.GRUCell(3, 5)),
        (torch.randn(2, 3),),
        "tract_core_gru_epilogue",
    )


def test_unbatched_gru_cell():
    _check(
        torch.nn.Sequential(torch.nn.GRUCell(3, 5)),
        (torch.randn(3),),
        "tract_core_gru_epilogue",
    )


@pytest.mark.parametrize(
    "version,op",
    [
        ("0.22.1", "gru_cell"),
        ("0.23.5", "gru_cell"),
        ("0.23.6", "tract_core_gru_epilogue"),
    ],
)
def test_gru_cell_version_gate(version, op):
    _check(
        torch.nn.Sequential(torch.nn.GRUCell(3, 5)),
        (torch.randn(2, 3),),
        op,
        version,
    )
