"""Tests internals torch graph intermediate representation."""

import pytest
import torch
from torch import nn

from torch_to_nnef.torch_graph.ir_data import (
    FixedTensorList,
    PythonConstant,
    TensorVariable,
    TupleTensors,
)
from torch_to_nnef.torch_graph.ir_graph import TorchModuleIRGraph
from torch_to_nnef.torch_graph.ir_op import TorchOp
from torch_to_nnef.utils import ReactiveNamedItemDict


def _op(name, inputs, outputs):
    return TorchOp(
        kind="aten::test",
        module_path="",
        inputs=inputs,
        outputs=outputs,
        scope="",
        op_ref=None,
        call_name=name,
    )


def _tensor(name):
    return TensorVariable(name=name, data=None, shape=[1], dtype=torch.float32)


@pytest.mark.parametrize("container", [FixedTensorList, TupleTensors])
def test_filter_keeps_shared_dependencies_and_containers(container):
    graph = TorchModuleIRGraph.__new__(TorchModuleIRGraph)
    x, unused, shared, left, right, out, dead = map(
        _tensor, ["x", "unused", "shared", "left", "right", "out", "dead"]
    )
    pair = container(name="pair", data=[left, right])
    graph.inputs = [x, unused]
    graph.outputs = [out]
    graph.data_nodes = ReactiveNamedItemDict(
        [x, unused, shared, left, right, pair, out, dead]
    )
    live_ops = [
        _op("shared", [x], [shared]),
        _op("split", [shared], [left, right]),
        _op("join", [pair], [out]),
    ]
    graph.op_nodes = [*live_ops, _op("dead", [shared], [dead])]
    graph._filter_nodes_not_in_trace_between_inputs_and_outputs()
    assert graph.op_nodes == live_ops
    assert {node.name for node in graph.data_nodes} == {
        "x",
        "unused",
        "shared",
        "left",
        "right",
        "pair",
        "out",
    }


def test_filter_does_not_scan_all_live_tensors_for_each_operation():
    class CountedTensor(TensorVariable):
        comparisons = 0
        __hash__ = TensorVariable.__hash__

        def __eq__(self, other):
            type(self).comparisons += 1
            return super().__eq__(other)

    graph = TorchModuleIRGraph.__new__(TorchModuleIRGraph)
    x = _tensor("x")
    outputs = [
        CountedTensor(
            name=f"out_{i}", data=None, shape=[1], dtype=torch.float32
        )
        for i in range(200)
    ]
    graph.inputs = [x]
    graph.outputs = outputs
    graph.data_nodes = ReactiveNamedItemDict([x, *outputs])
    graph.op_nodes = [_op(str(i), [x], [out]) for i, out in enumerate(outputs)]
    CountedTensor.comparisons = 0
    graph._filter_nodes_not_in_trace_between_inputs_and_outputs()
    assert len(graph.op_nodes) == len(outputs)
    # Count comparisons instead of timing: a scan across the live set takes
    # at least ~20,000 here, even when every operation is already reachable.
    assert CountedTensor.comparisons < 2000


def test_filter_out_useless_nodes():
    mdl = nn.Sequential(nn.Linear(10, 20), nn.GRU(20, 5, batch_first=True))
    args = (torch.rand(1, 100, 10),)
    tth = TorchModuleIRGraph(mdl, args)

    bob_in = PythonConstant(name="bob_in", data=100)
    tth.data_nodes.append(bob_in)
    bob_out = TensorVariable(
        name="bob_out",
        data=None,
        shape=[10, 1],
        dtype=torch.float32,
        quant=None,
    )
    tth.data_nodes.append(bob_out)
    tth.op_nodes.append(
        TorchOp(
            kind="aten::bob",
            module_path="",
            # we link to up node
            inputs=[tth.data_nodes[0], bob_in],
            outputs=[bob_out],
            scope="",
            op_ref=None,
            call_name="bob",
        )
    )
    tth._filter_nodes_not_in_trace_between_inputs_and_outputs()
    assert not any(
        dnode.name in ["bob_in", "bob_out"] for dnode in tth.data_nodes
    )
    assert not any(op_node.kind == "aten::bob" for op_node in tth.op_nodes)
