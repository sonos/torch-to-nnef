"""Capture shape proofs simplify lowering without freezing runtime sizes."""

import tarfile

import pytest
import torch

from torch_to_nnef import Frontend
from torch_to_nnef.frontend import CAPTURE_FRONTENDS
from torch_to_nnef.torch_graph.dynamic_axes import compute_dynamic_axis_map
from torch_to_nnef.torch_graph.ir_data import TensorVariable
from torch_to_nnef.torch_graph.ir_graph import TorchModuleIRGraph
from torch_to_nnef.torch_graph.ir_op import TorchOp
from torch_to_nnef.utils import torch_version

from .test_export_frontend import run_cases


def test_static_facts_refine_unknown_operations_before_consumers():
    graph = TorchModuleIRGraph(None)
    source = TensorVariable("source", None, [2, 8, 8], torch.float32)
    proved = TensorVariable(
        "proved",
        None,
        [2, 8, 8],
        torch.float32,
        static_axes=frozenset({0, 1}),
    )
    unknown = TensorVariable("unknown", None, [2, 8, 8], torch.float32)
    consumer = TensorVariable("consumer", None, [2, 8, 8], torch.float32)
    graph.inputs = [source]
    graph.op_nodes = [
        TorchOp(
            "aten::unknown", "", [source], [proved, unknown], "", None, None
        ),
        TorchOp("aten::relu", "", [proved], [consumer], "", None, None),
    ]
    axes = compute_dynamic_axis_map(graph, {"source": {2: "S"}})
    assert axes["proved"] == axes["consumer"] == {2}
    # Identical example sizes do not constitute a proof.
    assert axes["unknown"] == {0, 1, 2}


class ShapeFactories(torch.nn.Module):
    def __init__(self, stride=1):
        super().__init__()
        self.conv = torch.nn.Conv1d(4, 8, 3, padding=1, stride=stride)

    def forward(self, x):
        y = self.conv(x)
        pooled = y.mean(-1)
        return (
            y + torch.ones_like(y),
            pooled + torch.zeros_like(pooled),
            y.argsort(dim=1),
        )


@pytest.mark.skipif(torch_version() < "2.6.0", reason="export requires 2.6")
@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
@pytest.mark.parametrize("stride", [1, 2])
def test_shape_facts_replay_and_aten_serialization(tmp_path, frontend, stride):
    torch.manual_seed(42)
    model = ShapeFactories(stride).eval()
    minimum = 1 if stride == 1 else 3
    path = run_cases(
        tmp_path,
        model,
        [(torch.randn(2, 4, size),) for size in (8, minimum, 17)],
        frontend=frontend,
        axes={"input_0": {2: "S"}} if frontend == Frontend.JIT else None,
        shapes=({2: torch.export.Dim("S", min=minimum, max=32)},)
        if frontend == Frontend.TORCH_EXPORT
        else None,
    )
    with tarfile.open(path) as archive:
        graph = archive.extractfile("graph.nnef").read().decode()
    if frontend == Frontend.TORCH_EXPORT:
        # Only the varying time extent of ones_like needs a shape query.
        # zeros_like's reduced shape and argsort's channel count are static.
        body = graph.split("graph network", 1)[-1]
        assert body.count("= tract_core_shape_of(") == 1
