"""Bind preserved torch.export calls to registered module extractors."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch

from torch_to_nnef.op.custom_extractors import (
    ExportBinding,
    ModuleInfoExtractor,
)


def extractable_modules(wrapper):
    """Match the JIT registry by exact class, preferring outer boundaries."""
    hooks = torch.nn.modules.module
    if hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
        return {}
    registry = ModuleInfoExtractor.export_registry()
    result = {}
    for path, module in wrapper.named_modules():
        extractor = registry.get(type(module))
        if extractor is None:
            continue
        if type(module).forward is not extractor.REGISTERED_FORWARD:
            continue
        if any(path.startswith(parent + ".") for parent in result):
            continue
        # A hook can change what crosses the registered boundary.
        if any(
            "forward" in vars(child)
            or child._forward_hooks
            or child._forward_pre_hooks
            for child in module.modules()
        ):
            continue
        result[path] = (module, extractor)
    return result


@contextmanager
def observe_settings(modules):
    """Use a shared module reference only for stable scalar configuration."""
    stable = modules.copy()
    observations = {}
    with ExitStack() as stack:
        for path, (module, extractor) in modules.items():
            if extractor.EXPORT_SETTINGS is None:
                continue
            observations[path] = []

            def record(layer, _args, key=path):
                observations[key].append(modules[key][1].export_settings(layer))

            stack.enter_context(module.register_forward_pre_hook(record))
        yield stable
    # Match every invocation against the settings the emitter will read.
    # This also covers temporary changes restored before forward returns.
    for path, values in observations.items():
        module, extractor = modules[path]
        current = extractor.export_settings(module)
        if (
            current is None
            or not values
            or any(value != current for value in values)
        ):
            del stable[path]


@dataclass(frozen=True)
class ModuleCall:
    """One invocation in Python argument and result order."""

    binding: ExportBinding
    module: torch.nn.Module
    path: str
    inputs: tuple
    outputs: tuple

    def emit(self, builder):
        # A caller may use just one result or use them in reverse order.
        if self.outputs[0] in builder.values:
            return
        inputs = [builder.resolve(arg) for arg in self.inputs]
        outputs = [
            builder.output_value(out.name, out.meta["val"])
            for out in self.outputs
        ]
        builder.values.update(zip(self.outputs, outputs, strict=True))
        op = self.binding.extractor().make_op(
            self.module, inputs, outputs, scope=self.path
        )
        op.export_binding = self.binding
        builder.graph.op_nodes.append(op)


def _tensor_args(args, nodes):
    values = tuple(nodes.get(getattr(arg, "name", None)) for arg in args)
    if all(
        value is not None and isinstance(value.meta.get("val"), torch.Tensor)
        for value in values
    ):
        return values
    return ()


def _owned_output(node, path):
    stack = node.meta.get("nn_module_stack", {})
    return (
        node.op == "call_function"
        and not node.is_impure()
        and any(fqn == path for fqn, _ in stack.values())
    )


def detach_unused_outputs(program, modules):
    """Save unused tensor metadata before decomposition deletes dead nodes.

    PyTorch 2.6 verifies the preserved signatures after dead code elimination.
    A stale TensorArgument there makes even a valid program fail verification.
    """
    if not modules:
        return {}

    # A user can itself be dead. Walk backward from outputs and effects
    # without changing the FX graph that PyTorch still needs to decompose.
    live = set()
    for node in reversed(program.graph.nodes):
        if node in live or node.op == "output" or node.is_impure():
            live.add(node)
            live.update(node.all_input_nodes)

    unused = {}
    nodes = {node.name: node for node in program.graph.nodes}
    for entry in program.module_call_graph:
        signature = entry.signature
        if not entry.fqn or not signature:
            continue
        inputs = _tensor_args(signature.inputs, nodes)
        outputs = _tensor_args(signature.outputs, nodes)
        # Discard the whole signature if decomposition would leave dangling
        # inputs or no usable result. The traced ATen graph remains intact.
        if (
            not inputs
            or not live.issuperset(inputs)
            or live.isdisjoint(outputs)
        ):
            entry.signature = None
            continue
        for i, node in reversed(list(enumerate(outputs))):
            if node not in live:
                unused.setdefault(entry.fqn, {})[i] = node
                signature.outputs.pop(i)
    return unused


def module_calls(program, modules, unused, inference_target):
    """Keep normal ATen lowering for missing, ambiguous or aliased results."""
    calls = {}
    if not modules:
        return calls
    nodes = {node.name: node for node in program.graph.nodes}
    order = {node: i for i, node in enumerate(nodes.values())}
    for entry in program.module_call_graph:
        # PyTorch names successive invocations layer, layer@1, layer@2...
        prefix, _, suffix = entry.fqn.rpartition("@")
        path = prefix if prefix and suffix.isdigit() else entry.fqn
        signature = entry.signature
        if path not in modules or signature is None:
            continue
        # An extractor expects positional arguments in forward order.
        if signature.in_spec is None:
            continue
        args, kwargs = signature.in_spec.unflatten(signature.inputs)
        if kwargs or any(isinstance(arg, (tuple, list, dict)) for arg in args):
            continue
        inputs = _tensor_args(signature.inputs, nodes)
        outputs = _tensor_args(signature.outputs, nodes)
        if not inputs or not outputs:
            continue
        if len(set(outputs)) != len(outputs):
            continue
        if max(order[n] for n in inputs) >= min(order[n] for n in outputs):
            continue
        if any(out in calls or not _owned_output(out, path) for out in outputs):
            continue
        module, extractor = modules[path]
        ordered = list(outputs)
        for i, node in sorted(unused.get(entry.fqn, {}).items()):
            ordered.insert(i, node)
        binding = extractor.bind_export_call(
            module,
            tuple(n.meta["val"] for n in inputs),
            tuple(n.meta["val"] for n in ordered),
            inference_target,
        )
        if binding is None:
            continue
        call = ModuleCall(binding, module, entry.fqn, inputs, tuple(ordered))
        calls.update(dict.fromkeys(outputs, call))
    return calls
