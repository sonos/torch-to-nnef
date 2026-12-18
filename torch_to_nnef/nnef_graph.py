"""Core parsing and NNEF transformation module."""

import logging
import os
import string
import typing as T

import numpy as np
import torch
from nnef_tools.model import Graph as NGraph
from nnef_tools.model import Tensor as NTensor

from torch_to_nnef.exceptions import (
    T2NErrorIoQuantity,
    T2NErrorIR,
    T2NErrorNotImplemented,
    T2NErrorTorchNotFoundOp,
)
from torch_to_nnef.inference_target import InferenceTarget, TractNNEF
from torch_to_nnef.op.aten import aten_ops_registry, aten_to_nnef_tensor_and_ops
from torch_to_nnef.op.aten.matmul import finalize_block_weight_uses
from torch_to_nnef.op.custom_extractors import (
    CUSTOMOP_KIND,
    ModuleInfoExtractor,
)
from torch_to_nnef.op.custom_extractors.moe import MoEFFNExtractor
from torch_to_nnef.op.extras import t2n_extra_to_nnef_tensor_and_ops
from torch_to_nnef.op.fragment import FRAGMENTS, Fragment
from torch_to_nnef.op.helper import (
    add_nnef_operation,
    get_or_add_tensor_variable_in_nnef,
)
from torch_to_nnef.op.quantized import quantized_node_to_nnef_tensor_and_ops
from torch_to_nnef.torch_graph import (
    MAP_TO_NOP,
    Data,
    TensorVariable,
    TorchModuleTracer,
    module_tracer_into_ir_graph,
)
from torch_to_nnef.torch_graph.dynamic_axes import (
    compute_dynamic_axis_map,
    size_query_is_dynamic,
)
from torch_to_nnef.torch_graph.ir_data import cleanup_data_name
from torch_to_nnef.torch_graph.ir_naming import (
    DEFAULT_VARNAME_SCHEME,
    VariableNamingScheme,
)
from torch_to_nnef.torch_graph.ir_op import (
    CacheDataNodeTarget,
    CacheDataToOpsNode,
)
from torch_to_nnef.torch_graph.torch_const import ATEN_SIZE_KIND
from torch_to_nnef.utils import dedup_list

LOGGER = logging.getLogger(__name__)


class TorchToNGraphExtractor:
    """Extract PyTorch Graph and build associated nnef_tools.model.Graph."""

    def __init__(
        self,
        model: torch.nn.Module,
        args: T.Tuple[torch.Tensor, ...],
        inference_target: InferenceTarget,
        nnef_variable_naming_scheme: VariableNamingScheme = DEFAULT_VARNAME_SCHEME,  # noqa: E501
        forced_inputs_names: T.Optional[T.List[str]] = None,
        forced_outputs_names: T.Optional[T.List[str]] = None,
        check_io_names_qte_match: bool = True,
        ir_graph=None,
    ):
        self.model = model
        LOGGER.info("start to translate PyTorch to internal IR")
        if ir_graph is None:
            tracer = TorchModuleTracer(model, args=args)
            # Finish tracing (including opaque retries) before extraction
            # so any eager shape fallback sees the original modules.
            with MoEFFNExtractor.capture_for_nnef(model):
                _ = tracer.traced_module
            self._torch_ir_graph = module_tracer_into_ir_graph(
                tracer,
                forced_inputs_names=forced_inputs_names,
                forced_outputs_names=forced_outputs_names,
                nnef_variable_naming_scheme=nnef_variable_naming_scheme,
                is_root_module=True,
            )
        else:
            self._torch_ir_graph = ir_graph
        LOGGER.info("translated PyTorch to internal IR")
        self._forced_inputs_names = forced_inputs_names
        self._forced_outputs_names = forced_outputs_names
        self._check_io_names_qte_match = check_io_names_qte_match
        self._inference_target = inference_target
        self.g = NGraph("network")
        self.activated_custom_fragment_keys: T.Set[T.Union[str, Fragment]] = (
            set()
        )

    def active_fragments(self) -> T.Tuple[T.List[str], T.Dict[str, str]]:
        """Resolve the extensions and definitions used by the parsed graph."""
        extensions: T.List[str] = []
        definitions: T.Dict[str, str] = {}
        for key in self.activated_custom_fragment_keys:
            fragment = FRAGMENTS[key] if isinstance(key, str) else key
            name = key if isinstance(key, str) else fragment.name
            extensions.extend(fragment.extensions)
            definitions[name] = fragment.definition
        return dedup_list(extensions), definitions

    def _op_nodes_to_nnef_operation(self, node, name_to_tensor, null_ref):
        if node.kind.startswith("aten::"):
            return aten_to_nnef_tensor_and_ops(
                self.g,
                node,
                name_to_tensor,
                null_ref,
                torch_graph=self._torch_ir_graph,
                inference_target=self._inference_target,
            )
        if node.kind.startswith("t2n_extra::"):
            return t2n_extra_to_nnef_tensor_and_ops(
                self.g,
                node,
                name_to_tensor,
                null_ref,
                torch_graph=self._torch_ir_graph,
                inference_target=self._inference_target,
            )
        if node.kind.startswith("prim::") and node.kind in MAP_TO_NOP:
            assert len(node.inputs) == 1 and len(node.outputs) == 1
            self._torch_ir_graph.remap_node(node.outputs[0], node.inputs[0])
            return []

        if node.kind.startswith("quantized::"):
            return quantized_node_to_nnef_tensor_and_ops(
                self.g,
                node,
                name_to_tensor,
                null_ref,
                torch_graph=self._torch_ir_graph,
                inference_target=self._inference_target,
            )
        if node.kind.startswith(CUSTOMOP_KIND):
            return ModuleInfoExtractor.get_by_kind(node.kind).convert_to_nnef(
                self.g,
                node,
                name_to_tensor=name_to_tensor,
                null_ref=null_ref,
                torch_graph=self._torch_ir_graph,
                inference_target=self._inference_target,
            )

        raise T2NErrorNotImplemented(
            f"NNEF operation for {node} not implemented"
        )

    def _if_dyn_shape_may_remove_resolved_dim(self, operators_nodes):
        # NOTE: cleanup all resolved output of torch tensor.size(axis) if
        # is dynamic shape to avoid number hard translated

        LOGGER.debug(
            "start to build input cache for forward_clean_values_for_dyn_axes"
        )
        input_data_to_ops_node = CacheDataToOpsNode(
            target=CacheDataNodeTarget.INPUTS,
            ops=self._torch_ir_graph.op_nodes,
        )
        LOGGER.debug("done input cache for forward_clean_values_for_dyn_axes")
        explored_user_op_nodes = set()

        def forward_clean_values_for_dyn_axes(op_node):
            """Forward clean in all child nodes."""
            pending = [op_node]
            while pending:
                current = pending.pop()
                if id(current) in explored_user_op_nodes:
                    continue
                explored_user_op_nodes.add(id(current))
                for output in current.outputs:
                    output.set_data(None)
                for output in current.outputs:
                    try:
                        pending.extend(input_data_to_ops_node.get(output))
                    except T2NErrorTorchNotFoundOp:
                        if output not in self._torch_ir_graph.outputs:
                            raise

        if (
            isinstance(self._inference_target, TractNNEF)
            and self._inference_target.dynamic_axes
        ):
            dyn_map = compute_dynamic_axis_map(
                self._torch_ir_graph,
                self._inference_target.dynamic_axes,
            )
            self._torch_ir_graph.dynamic_axis_map = dyn_map
            for op_node in operators_nodes:
                if op_node.kind != ATEN_SIZE_KIND:
                    continue
                input_node, axis_node = op_node.inputs
                # only force dynamic the size queries that actually read a
                # symbolic axis; a static axis keeps its traced constant so
                # shape arithmetic (e.g. split sizes) still folds.
                if size_query_is_dynamic(dyn_map, input_node, axis_node.data):
                    forward_clean_values_for_dyn_axes(op_node)
        LOGGER.debug("done all forward_clean_values_for_dyn_axes")

    def _add_operators(self, name_to_tensor, null_ref):
        def is_missing(node: Data):
            if node.export_name in name_to_tensor:
                return False
            if node.is_container and any(
                is_missing(subnode) for subnode in node.data
            ):
                return True

            if not isinstance(node, TensorVariable) or node.data is not None:  # noqa: SIM103
                return False
            return True

        _mem_log = os.environ.get("T2N_LOG_CONVERT_MEMORY") == "1"
        if _mem_log:
            # `resource` is Unix-only and this whole block is debug-gated, so
            # keep the import off the module's import path.
            # pylint: disable-next=import-outside-toplevel
            import resource as _resource

            def _rss_gb():
                return _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss / (
                    1 << 30
                )

            _last_rss = [_rss_gb()]

        operators_nodes = self._torch_ir_graph.op_nodes[:]
        self._if_dyn_shape_may_remove_resolved_dim(operators_nodes)
        while operators_nodes:
            done_nodes = []
            for op_node in operators_nodes:
                # op_node inputs are already realised
                if any(is_missing(_) for _ in op_node.inputs):
                    continue
                custom_fragments = self._op_nodes_to_nnef_operation(
                    op_node, name_to_tensor, null_ref=null_ref
                )
                if _mem_log:
                    rss = _rss_gb()
                    if rss - _last_rss[0] > 0.25:
                        LOGGER.warning(
                            "convert memory +%.2fGB (peak %.2fGB) at %s %s",
                            rss - _last_rss[0],
                            rss,
                            op_node.kind,
                            [o.name for o in op_node.outputs][:1],
                        )
                        _last_rss[0] = rss
                if custom_fragments:
                    self.activated_custom_fragment_keys.update(custom_fragments)
                done_nodes.append(op_node)
            if len(done_nodes) == 0 and operators_nodes:
                self._torch_ir_graph.printall()
                print(
                    "unable to realise operators with outputs",
                    [out.name for op in operators_nodes for out in op.outputs],
                )
                raise T2NErrorIR("DAG seems impossible to unfold")
            operators_nodes = [
                _ for _ in operators_nodes if _ not in done_nodes
            ]

    def build_nnef_graph(self):
        LOGGER.info("start to translate internal IR to NNEF Graph object")
        # Promote every complex-dtype IR tensor to the view-tagged layout
        # used across t2n (IR rank = logical_rank + 1, trailing axis of
        # size 2 carrying re/im, dtype complex64/128). PyTorch's tracer
        # reports complex tensors at the logical rank; generic ops like
        # `mul`, `add`, `transpose` that copy `node.outputs[0].shape`
        # from the tracer would otherwise leak rank-N tensors into a
        # NNEF graph whose storage is rank N+1. Running this once up
        # front lets every downstream emitter rely on the invariant
        # `complex_dtype => IR rank == storage rank == logical + 1`.
        #
        # The promotion is unconditional: heuristics on `shape[-1] == 2`
        # are unsafe because a logical complex tensor whose last axis
        # happens to be 2 (e.g. `rfft` of a length-2 signal) is then
        # indistinguishable from an already-tagged one. Producer
        # handlers (`fft`, `stft`, `complex`, `polar`, ...) must
        # therefore NOT re-promote `node.outputs[0].shape` themselves.
        for tv in self._torch_ir_graph.data_nodes:
            if (
                isinstance(tv, TensorVariable)
                and tv.dtype in (torch.complex64, torch.complex128)
                and isinstance(tv.shape, list)
            ):
                tv.shape = list(tv.shape) + [2]
        null = NTensor(
            self.g,
            name="",
            shape=(),
            dtype=np.float32,
            data=np.zeros(shape=(), dtype=np.float32),
        )
        name_to_tensor: T.Dict[str, NTensor] = {}
        ginputs = []
        for node in self._torch_ir_graph.inputs:
            op, custom_fragments = aten_ops_registry.get("external")(
                self.g,
                node,
                name_to_tensor,
                inference_target=self._inference_target,
            )
            ginputs.append(op)
            if custom_fragments:
                self.activated_custom_fragment_keys.update(custom_fragments)

        self._add_operators(name_to_tensor, null_ref=null)

        self.g.inputs = ginputs
        if self._forced_inputs_names is not None:
            assert len(self._forced_inputs_names) > 0
            if self._check_io_names_qte_match and len(
                self._forced_inputs_names
            ) != len(self.g.inputs):
                self._torch_ir_graph.printall()
                raise T2NErrorIoQuantity(
                    "miss-aligned quantity of `input_names`: "
                    f"{len(self._forced_inputs_names)}"
                    " and quantity of inputs in NNEF graph: "
                    f"{len(self.g.inputs)}\n"
                    f"\t- with input_names: {self._forced_inputs_names}\n"
                    f"\t- with graph inputs: {self.g.inputs}"
                )
            # still needed since some .remap_node in ._add_operators may araise
            for inode, new_name in zip(
                self.g.inputs, self._forced_inputs_names, strict=False
            ):
                inode.name = new_name

        self.g.outputs = [
            self._output_tensor(_, name_to_tensor)
            for _ in self._torch_ir_graph.outputs
        ]
        for output in self.g.outputs:
            # A one-element constant returned as an output is otherwise
            # inlined as a literal and left without a producer.
            if (
                output.producer is None
                and output not in self.g.inputs
                and output.data is not None
            ):
                add_nnef_operation(
                    graph=self.g,
                    type="variable",
                    inputs=None,
                    outputs=output,
                    attribs={
                        "label": getattr(output.data, "nnef_name", None)
                        or output.name,
                        "shape": list(output.shape),
                        "dtype": output.dtype,
                    },
                )
                # Ops built earlier may already read this tensor: define it
                # first so the graph stays topologically sorted.
                self.g.move_operation(len(self.g.operations) - 1, 0)
        finalize_block_weight_uses(self.g)
        if self._forced_outputs_names is not None:
            # only allow at least 1 output
            assert len(self._forced_outputs_names) > 0
            if self._check_io_names_qte_match and len(
                self._forced_outputs_names
            ) != len(self.g.outputs):
                raise T2NErrorIoQuantity(
                    "miss-aligned quantity of `output_names`: "
                    f"{len(self._forced_outputs_names)}"
                    " and quantity of outputs in NNEF graph: "
                    f"{len(self.g.outputs)}\n"
                    f"\t- with output_names: {self._forced_outputs_names}\n"
                    f"\t- with graph outputs: {self.g.outputs}"
                )
            # still needed since some .remap_node in ._add_operators may araise
            original_outputs = list(self.g.outputs)
            named_outputs = []
            for onode, new_name in zip(
                original_outputs, self._forced_outputs_names, strict=False
            ):
                if onode.name == new_name:
                    named_outputs.append(onode)
                    continue
                if (
                    onode.name in self._forced_inputs_names
                    or sum(t is onode for t in original_outputs) > 1
                ):
                    # Create an explicit pass-through op so the output becomes
                    # a distinct named tensor without renaming the input or
                    # the other outputs sharing this tensor.
                    LOGGER.info(
                        "Output tensor '%s' is an input or a repeated output. "
                        "Adding identity alias '%s' to avoid shadowing.",
                        onode.name,
                        new_name,
                    )
                    alias = NTensor(
                        self.g,
                        name=new_name,
                        shape=onode.shape,
                        dtype=onode.dtype,
                    )
                    add_nnef_operation(
                        graph=self.g,
                        type="identity",
                        inputs=(onode,),
                        outputs=(alias,),
                        attribs={},
                    )
                    named_outputs.append(alias)
                else:
                    onode.name = new_name
                    named_outputs.append(onode)
            self.g.outputs = named_outputs
        LOGGER.info("translated internal IR to NNEF Graph object sucessfully")

    def _output_tensor(self, node, name_to_tensor) -> NTensor:
        """NNEF tensor for one graph output, defining it if needed."""
        if node.export_name in name_to_tensor:
            return name_to_tensor[node.export_name]
        shared = None
        if hasattr(node.data, "nnef_name"):
            data_name = cleanup_data_name(node.data.nnef_name)
            if data_name[0] in string.digits:
                data_name = f"_{data_name}"
            shared = name_to_tensor.get(data_name)
            if shared is not None and not self._holds_data(shared, node.data):
                # The name is taken by another tensor (an activation, another
                # output or another buffer): this data needs its own variable.
                shared = None
        if shared is None:
            return get_or_add_tensor_variable_in_nnef(
                self.g,
                node,
                name_to_tensor,
                force_full_output_tensor_name=node.export_name,
            )
        # A parameter or buffer that ops already read: alias the existing
        # variable instead of defining its data a second time.
        if shared.producer is None and shared not in self.g.inputs:
            # One-element data read by ops is inlined as a literal: define
            # it as a variable, first, so the alias has something to read.
            add_nnef_operation(
                graph=self.g,
                type="variable",
                inputs=None,
                outputs=shared,
                attribs={
                    "label": node.data.nnef_name,
                    "shape": list(shared.shape),
                    "dtype": shared.dtype,
                },
            )
            self.g.move_operation(len(self.g.operations) - 1, 0)
        alias = NTensor(
            self.g,
            name=node.export_name,
            shape=shared.shape,
            dtype=shared.dtype,
        )
        add_nnef_operation(
            graph=self.g,
            type="identity",
            inputs=(shared,),
            outputs=(alias,),
            attribs={},
        )
        name_to_tensor[node.export_name] = alias
        return alias

    @staticmethod
    def _holds_data(tensor: NTensor, data) -> bool:
        """Whether `tensor` is a constant holding exactly `data`."""
        if tensor.producer is not None and tensor.producer.type != "variable":
            return False
        held = tensor.data
        if held is None:
            return False
        if held is data:
            return True
        try:
            held = torch.as_tensor(held)
        except (TypeError, RuntimeError, ValueError):
            return False
        return (
            held.shape == data.shape
            and held.dtype == data.dtype
            and torch.equal(held, data)
        )

    def parse(self) -> NGraph:
        self.build_nnef_graph()
        return self.g
