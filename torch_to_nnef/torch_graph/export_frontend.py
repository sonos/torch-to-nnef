"""Experimental torch.export capture adapter for the existing TorchOp/Data IR.

This module constructs IR only. NNEF lowering remains in the shared emitters.
No capture or adapter failure falls back to JIT.
"""

import logging
import operator
from contextlib import nullcontext

import torch

from torch_to_nnef.dtypes import SCALAR_TYPE_TO_PYTORCH_TYPE
from torch_to_nnef.exceptions import (
    T2NErrorInvalidArgument,
    T2NErrorNotImplemented,
)
from torch_to_nnef.op.namespaces import ATEN_STARTID, T2N_EXPORT_STARTID
from torch_to_nnef.tensor import OpaqueTensorRef
from torch_to_nnef.torch_graph.export_capture import (
    SIZE_OBLIVIOUS,
    SkipFullSlices,
    capture_program,
    example_shape_mismatch,
    size_oblivious_capture,
    specializes_request,
)
from torch_to_nnef.torch_graph.export_modules import (
    detach_unused_outputs,
    extractable_modules,
    module_calls,
    observe_settings,
)
from torch_to_nnef.torch_graph.export_shapes import (
    ExportShapeContract,
    export_shape_spec,
)
from torch_to_nnef.torch_graph.export_weights import (
    fake_model_weights,
    plain_named_weights,
)
from torch_to_nnef.torch_graph.ir_data import (
    FixedTensorList,
    PythonConstant,
    TensorVariable,
)
from torch_to_nnef.torch_graph.ir_graph import TorchModuleIRGraph
from torch_to_nnef.torch_graph.ir_naming import (
    apply_nnef_variable_naming_scheme,
)
from torch_to_nnef.torch_graph.ir_op import TorchOp
from torch_to_nnef.torch_graph.jit_utils import is_script_module
from torch_to_nnef.utils import torch_version

LOGGER = logging.getLogger(__name__)

_EXPORT_TO_ATEN = {
    T2N_EXPORT_STARTID + name: ATEN_STARTID + name
    for name in ("bincount", "quantile", "gru", "lstm", "rnn_relu", "rnn_tanh")
}
_DTYPE_IDS = {
    value: key for key, value in enumerate(SCALAR_TYPE_TO_PYTORCH_TYPE)
}


# Layout operations on native quantized codes keep their parameters. Only the
# quantization capture carrier produces quint8 tensors on this path.
_QUANTIZED_LAYOUT_KINDS = {
    "aten::view",
    "aten::reshape",
    "aten::permute",
    "aten::transpose",
    "aten::squeeze",
    "aten::unsqueeze",
    "aten::clone",
    "aten::slice",
    "aten::select",
    "aten::alias",
}


def _keep_quantization(kind, inputs, outputs):
    source = inputs[0] if inputs else None
    if (
        kind not in _QUANTIZED_LAYOUT_KINDS
        or len(outputs) != 1
        or not isinstance(source, TensorVariable)
        or source.quant is None
        or source.dtype != torch.quint8
    ):
        return
    outputs[0].dtype = source.dtype
    outputs[0].quant = dict(source.quant)


class ExportIRGraph(TorchModuleIRGraph):
    """Use existing IR graph operations without constructing a JIT tracer."""

    def __init__(self):
        super().__init__(torch_module_tracer=None, is_root_module=True)

    def printall(self):
        LOGGER.error(
            "torch.export IR: inputs=%s; outputs=%s; ops=%s",
            [x.name for x in self.inputs],
            [x.name for x in self.outputs],
            [(op.kind, [x.name for x in op.outputs]) for op in self.op_nodes],
        )


class _CaptureWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *args):
        return self.model(*args)


class ExportIRBuilder:
    """Convert FX values and schema-ordered ATen calls into existing IR."""

    def __init__(
        self, program, args, input_names, output_names, contract, calls=None
    ):
        self.program = program
        self.module_calls = calls or {}
        self.args = args
        self.input_names = input_names
        self.output_names = output_names
        self.graph = ExportIRGraph()
        self.values = {}
        self.graph.shape_contract = contract
        self.symbol_values = contract.values.copy()
        self.counter = 0

    def add(self, data):
        self.graph.data_nodes.append(data)
        return data

    def constant(self, value):
        self.counter += 1
        name = f"export_constant_{self.counter}"
        if isinstance(value, torch.dtype):
            value = _DTYPE_IDS[value]
        if isinstance(value, torch.Tensor):
            return self.add(
                TensorVariable(name, value, list(value.shape), value.dtype)
            )
        return self.add(PythonConstant(name, value))

    def resolve(self, value):
        if isinstance(value, torch.fx.Node):
            return self.values[value]
        if isinstance(value, (tuple, list)):
            items = [self.resolve(x) for x in value]
            if all(isinstance(x, PythonConstant) for x in items):
                return self.constant([x.data for x in items])
            self.counter += 1
            return self.add(
                FixedTensorList(f"export_list_{self.counter}", items)
            )
        return self.constant(value)

    def shape(self, value):
        result = []
        for dim in value.shape:
            if isinstance(dim, int):
                result.append(dim)
            else:
                expression = dim.node.expr.subs(self.symbol_values)
                if expression.free_symbols:
                    result.append(None)
                else:
                    result.append(int(expression))
        return result

    def output_value(self, name, value):
        if isinstance(value, torch.Tensor):
            return self.add(
                TensorVariable(
                    name,
                    None,
                    self.shape(value),
                    value.dtype,
                    static_axes=frozenset(
                        axis
                        for axis, dim in enumerate(value.shape)
                        if isinstance(dim, int)
                    ),
                )
            )
        if isinstance(value, (tuple, list)):
            return tuple(
                self.output_value(f"{name}_{i}", x) for i, x in enumerate(value)
            )
        if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            dtype = (
                torch.int64
                if isinstance(value, torch.SymInt)
                else torch.float32
            )
            if isinstance(value, torch.SymBool):
                dtype = torch.bool
            # Symbolic Python numbers are scalars, not length-one vectors.
            # This must match size/select lowering's squeezed NNEF value.
            return self.add(TensorVariable(name, None, [], dtype))
        return self.constant(value)

    def placeholder(self, node, spec, user_index):
        kind = spec.kind.name
        if kind == "USER_INPUT":
            value = self.args[user_index]
            if not isinstance(value, torch.Tensor):
                raise T2NErrorNotImplemented(
                    "torch_export requires flattened tensor inputs"
                )
            for dim, actual in zip(
                node.meta["val"].shape, value.shape, strict=True
            ):
                if isinstance(dim, torch.SymInt) and dim.node.expr.is_Symbol:
                    self.symbol_values[dim.node.expr] = int(actual)
            data = self.add(
                TensorVariable(
                    self.input_names[user_index],
                    None,
                    list(value.shape),
                    value.dtype,
                    static_axes=frozenset(
                        axis
                        for axis, dim in enumerate(node.meta["val"].shape)
                        if isinstance(dim, int)
                    ),
                )
            )
            self.graph.inputs.append(data)
            user_index += 1
        elif kind in ("PARAMETER", "BUFFER", "CONSTANT_TENSOR"):
            source = self.program.state_dict
            if spec.target not in source:
                source = self.program.constants
            value = source[spec.target]
            name = spec.target.removeprefix("model.")
            if name[0].isdigit():
                # Sequential/ModuleList paths start with an index. Emitters
                # derive NNEF identifiers from this name, so keep it valid,
                # as JIT debug names do (e.g. "_1.bias").
                name = f"_{name}"
            # Inputs and outputs own their names: an output `b` is a copy of
            # buffer `b`, so the stored tensor needs a distinct identifier.
            while name in self.input_names or name in self.output_names:
                name = f"{name}_value"
            data = self.add(
                TensorVariable(
                    name,
                    value,
                    list(value.shape),
                    value.dtype,
                    module_attr=True,
                )
            )
        else:
            raise T2NErrorNotImplemented(f"torch_export input kind {kind}")
        self.values[node] = data
        return user_index

    def call(self, node):
        # pylint: disable-next=import-outside-toplevel
        from torch_to_nnef.torch_graph.export_quantization import normalize_call

        if not normalize_call(self, node):
            self._call_aten(node)

    def _call_aten(self, node):
        # Dispatch mirrors FX/ATen node categories.
        # pylint: disable=too-many-branches
        if node in self.graph.shape_contract.scalar_bindings:
            self._bind_scalar(node)
            return
        if node.target is operator.getitem:
            source = self.resolve(node.args[0])
            if not isinstance(source, (tuple, list)):
                raise T2NErrorNotImplemented(
                    f"torch_export getitem on {type(source).__name__}"
                )
            self.values[node] = source[node.args[1]]
            return
        scalar_ops = {
            operator.add: "add",
            operator.sub: "sub",
            operator.mul: "mul",
            operator.floordiv: "floor_divide",
            operator.truediv: "div",
            operator.mod: "remainder",
            operator.eq: "eq",
            operator.ne: "ne",
            operator.lt: "lt",
            operator.le: "le",
            operator.gt: "gt",
            operator.ge: "ge",
        }
        if node.target in scalar_ops:
            value = self.output_value(node.name, node.meta["val"])
            self.values[node] = value
            self.graph.op_nodes.append(
                TorchOp(
                    ATEN_STARTID + scalar_ops[node.target],
                    "",
                    [self.resolve(x) for x in node.args],
                    [value],
                    "",
                    node.target,
                    None,
                )
            )
            return
        if str(node.target) == "aten.sym_constrain_range_for_size.default":
            if (
                node.kwargs.get("min") not in (None, 0)
                or node.kwargs.get("max") is not None
            ):
                raise T2NErrorNotImplemented(
                    "Non-default symbolic size constraint"
                )
            # A tensor extent is intrinsically a nonnegative size. The
            # ExportedProgram range is metadata, not an ordinary ATen op.
            self.values[node] = self.constant(None)
            return
        if str(node.target) == "aten._assert_scalar.default":
            condition = node.args[0]
            if isinstance(condition, torch.fx.Node):
                condition = condition.meta["val"]
            self.graph.shape_contract.assert_shape(
                condition,
                host_checked=node in self.graph.shape_contract.host_asserts,
            )
            self.values[node] = self.constant(None)
            return
        schema = getattr(node.target, "_schema", None)
        if schema is None:
            raise T2NErrorNotImplemented(f"torch_export target {node.target}")
        kind = _EXPORT_TO_ATEN.get(schema.name, schema.name)
        kind = {
            "aten::_unsafe_view": "aten::view",
            "aten::lift_fresh_copy": "aten::clone",
            # Both extract a single tensor element as a scalar. Keep its
            # runtime value through the shared scalar/tensor IR alias.
            "aten::item": "aten::ScalarImplicit",
            "aten::_conj_physical": "aten::conj_physical",
        }.get(kind, kind)
        raw = {}
        for index, arg in enumerate(schema.arguments):
            if index < len(node.args):
                raw[arg.name] = node.args[index]
            elif arg.name in node.kwargs:
                raw[arg.name] = node.kwargs[arg.name]
            elif arg.has_default_value():
                raw[arg.name] = arg.default_value
            else:
                raise T2NErrorNotImplemented(
                    f"torch_export missing {kind}.{arg.name}"
                )
        if kind == "aten::_assert_tensor_metadata":
            self._assert_metadata(node, raw)
            # Device is a capture placement, not an NNEF execution constraint.
            self.values[node] = self.constant(None)
            return
        inputs = [self.resolve(x) for x in raw.values()]
        value = self.output_value(node.name, node.meta.get("val"))
        outputs = list(value) if isinstance(value, tuple) else [value]
        self.values[node] = value
        kind, inputs = self._normalize_call(kind, raw, inputs)
        _keep_quantization(kind, inputs, outputs)
        self.graph.op_nodes.append(
            TorchOp(
                kind=kind,
                module_path="",
                inputs=inputs,
                outputs=outputs,
                scope="",
                op_ref=node.target,
                call_name=None,
            )
        )

    def _bind_scalar(self, node):
        binding = self.graph.shape_contract.scalar_bindings[node]
        if isinstance(binding, int):
            self.values[node] = self.constant(binding)
            return
        # A host-validated equality ties this scalar to an input axis.
        # Emit the size query even if FX places it after the item().
        value = self.output_value(node.name, node.meta["val"])
        self.values[node] = value
        self.graph.op_nodes.append(
            TorchOp(
                "aten::size",
                "",
                [self.resolve(x) for x in binding.args],
                [value],
                "",
                binding.target,
                None,
            )
        )

    def _assert_metadata(self, node, raw):
        value = node.args[0].meta["val"]
        for key, actual in (
            ("dtype", value.dtype),
            ("layout", value.layout),
            ("size", list(value.shape)),
            ("stride", list(value.stride())),
        ):
            expected = raw.get(key)
            if expected is not None and expected != actual:
                raise T2NErrorNotImplemented(
                    f"Unproven tensor metadata assertion: {key}"
                )

    def _normalize_call(self, kind, raw, inputs):
        if kind in ("aten::clone", "aten::contiguous"):
            inputs = inputs[:1]
        elif kind == "aten::ones":
            inputs = inputs[:1] if raw.get("dtype") is None else inputs[:2]
        elif kind in ("aten::elu", "aten::expand"):
            inputs = inputs[:2]
        elif kind == "aten::arange":
            inputs = [
                self.resolve(raw.get(k, default))
                for k, default in (
                    ("start", 0),
                    ("end", None),
                    ("step", 1),
                    ("dtype", None),
                )
            ]
        elif kind == "aten::slice":
            # ATen accepts None bounds; shared lowering uses JIT's sentinels.
            if raw["start"] is None:
                inputs[2] = self.constant(0)
            if raw["end"] is None:
                inputs[3] = self.constant(9223372036854775807)
        elif kind == "aten::sym_size":
            kind = "aten::size"
        elif kind == "aten::convolution":
            kind = "aten::_convolution"
            inputs += [self.constant(False) for _ in range(4)]
        return kind, inputs

    def _required_nodes(self):
        # Assertions are validated against the contract before pruning their
        # scalar-only dependency chains. Those chains are not model outputs.
        needed = set()

        def require(node):
            if node in needed:
                return
            needed.add(node)
            call = self.module_calls.get(node)
            for parent in call.inputs if call else node.all_input_nodes:
                require(parent)

        contract = self.graph.shape_contract
        for node in self.program.graph.nodes:
            if str(node.target) == "aten._assert_scalar.default":
                condition = node.args[0]
                contract.assert_shape(
                    condition.meta["val"]
                    if isinstance(condition, torch.fx.Node)
                    else condition,
                    host_checked=node in contract.host_asserts,
                )
            elif node.op == "output" or node.is_impure():
                require(node)
        return needed

    def build(self):
        # Side effects are not ordinary model outputs. Never silently omit them.
        for spec in self.program.graph_signature.output_specs:
            if spec.kind.name != "USER_OUTPUT":
                raise T2NErrorNotImplemented(
                    f"torch_export output kind {spec.kind.name}; "
                    f"use explicit state inputs/outputs"
                )
        needed = self._required_nodes()
        specs = iter(self.program.graph_signature.input_specs)
        user_index = 0
        for node in self.program.graph.nodes:
            try:
                if node.op == "placeholder":
                    user_index = self.placeholder(node, next(specs), user_index)
                elif node.op == "call_function":
                    if node in needed:
                        if node in self.module_calls:
                            self.module_calls[node].emit(self)
                        else:
                            self.call(node)
                elif node.op == "output":
                    values = [self.resolve(x) for x in node.args[0]]
                    if not all(isinstance(x, TensorVariable) for x in values):
                        raise T2NErrorNotImplemented(
                            "torch_export requires tensor outputs"
                        )
                    # Preserve duplicate, constant and identity outputs.
                    for name, value in zip(
                        self.output_names, values, strict=True
                    ):
                        out = self.add(
                            TensorVariable(name, None, value.shape, value.dtype)
                        )
                        self.graph.op_nodes.append(
                            TorchOp(
                                "aten::clone",
                                "",
                                [value],
                                [out],
                                "",
                                torch.clone,
                                None,
                            )
                        )
                        self.graph.outputs.append(out)
                else:
                    raise T2NErrorNotImplemented(
                        f"torch_export FX node kind {node.op}"
                    )
            except Exception as exc:
                raise T2NErrorNotImplemented(
                    f"torch_export adapter failed at {node.name} "
                    f"({node.target}): {exc}"
                ) from exc
        return self.graph


def capture_export_ir(
    model,
    args,
    input_names,
    output_names,
    inference_target,
    *,
    dynamic_shapes=None,
    naming_scheme="natural_verbose",
):
    """Capture without JIT fallback, then reuse the existing IR and emitters."""
    if torch_version() < "2.6.0":
        raise T2NErrorNotImplemented(
            "torch_export frontend requires PyTorch >= 2.6"
        )
    if is_script_module(model):
        raise T2NErrorNotImplemented(
            "torch_export requires an eager nn.Module, not TorchScript"
        )
    requested_axes = getattr(inference_target, "dynamic_axes", None) or {}
    capture_shapes = export_shape_spec(
        args, input_names, requested_axes, dynamic_shapes
    )
    decompositions = _decompositions()
    capture = _capture_decomposed(model, args, capture_shapes, decompositions)
    if capture["size_oblivious"] and specializes_request(
        capture["program"], capture_shapes
    ):
        # Decomposition traces the program again, and later PyTorch then
        # specializes sizes of one that a size-oblivious capture kept. The
        # ShapeEnv records that specialization, so capture again and keep
        # decomposition size-oblivious too. Only on demand: size-oblivious
        # decomposition in other releases keeps data-dependent assertions
        # the contract cannot validate.
        capture = _capture_decomposed(
            model,
            args,
            capture_shapes,
            decompositions,
            size_oblivious_decomposition=True,
        )
    program = capture["program"]
    size_oblivious = capture["size_oblivious"]
    mismatch = example_shape_mismatch(program) if size_oblivious else None
    if mismatch is not None:
        raise T2NErrorNotImplemented(
            f"torch_export size-oblivious decomposition {mismatch}"
        )
    stable_modules = capture["stable_modules"]
    unused = capture["unused"]
    originals = capture["originals"]
    named_originals = capture["named_originals"]
    calls = module_calls(program, stable_modules, unused, inference_target)
    program.state_dict.update(originals)
    program.state_dict.update(named_originals)
    # Validate generated dynamic_axes Dims like explicit requests: PyTorch
    # currently rejects their narrowing itself, but the contract should not
    # depend on it.
    requested_shapes = (
        dynamic_shapes
        if dynamic_shapes is not None
        else (capture_shapes[0] if capture_shapes is not None else None)
    )
    contract = ExportShapeContract(
        program,
        args,
        input_names,
        requested_axes,
        requested_shapes,
        size_oblivious=size_oblivious,
    )
    # Symbolic dimensions lower to tract_symbol/tract_assert extensions.
    # Checked after capture: AUTO requests that specialize remain portable.
    # pylint: disable-next=import-outside-toplevel
    from torch_to_nnef.inference_target import TractNNEF

    if contract.symbols and not isinstance(inference_target, TractNNEF):
        raise T2NErrorInvalidArgument(
            "torch_export dynamic dimensions require a TractNNEF target, "
            f"got {inference_target}"
        )
    graph = ExportIRBuilder(
        program, args, input_names, output_names, contract, calls
    ).build()
    # Shape contracts key input axes by their public names. Match the JIT
    # frontend's protection before renaming intermediate values, otherwise
    # e.g. input_1 becomes input_2 and its size queries appear static.
    graph.data_nodes.protect_item_names(input_names)
    graph.data_nodes.protect_item_names(output_names)
    apply_nnef_variable_naming_scheme(graph, naming_scheme)
    return graph


def _decompositions():
    """Functionalize local mutation and decompose only native norm variants.

    Their tuple outputs cannot use the high-level shared norm emitters.
    Avoid the default table, which expands other high-level operators.
    """
    # pylint: disable-next=import-outside-toplevel
    from torch._decomp import get_decompositions

    native_norms = [
        torch.ops.aten._native_batch_norm_legit_no_training.default,
        torch.ops.aten.native_layer_norm.default,
        torch.ops.aten.native_group_norm.default,
    ]
    decompositions = get_decompositions(native_norms)
    decompositions[torch.ops.aten.native_group_norm.default] = (
        _native_group_norm
    )
    decompositions[
        torch.ops.aten._native_batch_norm_legit_no_training.default
    ] = _native_batch_norm_eval
    return decompositions


def _capture_decomposed(
    model,
    args,
    capture_shapes,
    decompositions,
    size_oblivious_decomposition=False,
):
    """Capture the model, then detach unused outputs and decompose."""
    # pylint: disable=import-outside-toplevel
    # Lazy import keeps custom-op registration off the legacy JIT path.
    from torch_to_nnef.torch_graph.export_rnn import PreserveRNN

    try:
        from torch_to_nnef.torch_graph.export_quantization import (
            PreserveNativeQuantization,
            capture_view,
        )
        from torch_to_nnef.torch_graph.export_statistics import (
            PreserveStatistics,
        )

        wrapper = _CaptureWrapper(capture_view(model))
        modules = extractable_modules(wrapper)
        opaque = any(isinstance(p, OpaqueTensorRef) for p in model.parameters())
        context = (
            fake_model_weights(wrapper, args)
            if opaque
            else nullcontext((args, {}))
        )
        # pylint: disable-next=confusing-with-statement
        with (
            context as (capture_args, originals),
            observe_settings(modules) as stable_modules,
            plain_named_weights(wrapper) as named_originals,
            PreserveNativeQuantization(),
            PreserveStatistics(),
            PreserveRNN() if capture_shapes is not None else nullcontext(),
            SkipFullSlices() if capture_shapes is not None else nullcontext(),
        ):
            program = capture_program(
                wrapper, capture_args, capture_shapes, tuple(modules)
            )
            size_oblivious = bool(program.graph_module.meta.get(SIZE_OBLIVIOUS))
    except Exception as exc:
        raise T2NErrorNotImplemented(
            f"torch_export capture failed (no JIT fallback): {exc}"
        ) from exc
    unused = detach_unused_outputs(program, modules)
    with (
        size_oblivious_capture()
        if size_oblivious and size_oblivious_decomposition
        else None
    ) or nullcontext():
        program = program.run_decompositions(decompositions)
    return {
        "program": program,
        "size_oblivious": size_oblivious,
        "stable_modules": stable_modules,
        "unused": unused,
        "originals": originals,
        "named_originals": named_originals,
    }


def _native_group_norm(x, weight, bias, n, c, spatial, groups, eps):
    """Functional group norm with all three outputs and no strided views."""
    grouped = x.reshape(n, groups, -1)
    mean = grouped.mean(dim=-1, keepdim=True)
    centered = grouped - mean
    rstd = (centered.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    result = (centered * rstd).reshape(x.shape)
    parameter_shape = [1, c] + [1] * (x.ndim - 2)
    if weight is not None:
        result = result * weight.reshape(parameter_shape)
    if bias is not None:
        result = result + bias.reshape(parameter_shape)
    return result, mean.reshape(n, groups), rstd.reshape(n, groups)


def _native_batch_norm_eval(x, weight, bias, mean, variance, momentum, eps):
    """Eval batch norm without invoking the mutable native batch norm op."""
    shape = [1, x.shape[1]] + [1] * (x.ndim - 2)
    result = (x - mean.reshape(shape)) * (variance + eps).rsqrt().reshape(shape)
    if weight is not None:
        result = result * weight.reshape(shape)
    if bias is not None:
        result = result + bias.reshape(shape)
    empty = x.new_empty((0,))
    return result, empty, empty
