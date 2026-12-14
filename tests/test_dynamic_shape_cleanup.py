"""Dynamic-value invalidation must handle full-model graph depth."""

import torch

from torch_to_nnef import TractNNEF
from torch_to_nnef.nnef_graph import TorchToNGraphExtractor
from torch_to_nnef.torch_graph.ir_data import PythonConstant, TensorVariable
from torch_to_nnef.torch_graph.ir_graph import TorchModuleIRGraph
from torch_to_nnef.torch_graph.ir_op import TorchOp


def test_deep_dynamic_shape_cleanup_preserves_static_branch():
    graph = TorchModuleIRGraph(None)
    signal = TensorVariable("signal", None, [3, 4], torch.float32)
    graph.inputs = [signal]

    def append(kind, inputs, value):
        output = PythonConstant(f"value_{len(graph.op_nodes)}", value)
        graph.op_nodes.append(
            TorchOp(kind, "", inputs, [output], "", None, None)
        )
        return output

    dynamic = append("aten::size", [signal, PythonConstant("axis_0", 0)], 3)
    static = append("aten::size", [signal, PythonConstant("axis_1", 1)], 4)
    static_result = append("aten::neg", [static], -4)
    affected = [dynamic]
    # Deeper than the default Python recursion limit.
    for _ in range(1500):
        dynamic = append("aten::neg", [dynamic], 3)
        affected.append(dynamic)
    # A shared descendant must still be invalidated, with static inputs intact.
    merged = append("aten::add", [dynamic, static_result], -1)
    graph.outputs = [merged, static_result]
    # Bypass tracing: only the cleanup pass over a hand-built IR is tested.
    extractor = TorchToNGraphExtractor.__new__(TorchToNGraphExtractor)
    extractor._torch_ir_graph = graph
    extractor._inference_target = TractNNEF(
        TractNNEF.latest().version, check_io=False
    ).with_dynamic_axes({"signal": {0: "S"}})
    extractor._if_dyn_shape_may_remove_resolved_dim(graph.op_nodes)
    assert all(value.data is None for value in [*affected, merged])
    assert static.data == 4
    assert static_result.data == -4
