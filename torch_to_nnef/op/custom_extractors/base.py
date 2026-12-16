import threading
import typing as T
from contextlib import contextmanager
from contextvars import ContextVar
from unittest.mock import patch

import torch
from torch import nn

from torch_to_nnef.exceptions import (
    T2NErrorMisuse,
    T2NErrorNotFoundModuleExtractor,
    T2NErrorNotImplemented,
)

CUSTOMOP_KIND = "wired_custom::"

_PLACEHOLDER_PATCH_LOCK = threading.RLock()


class _NNEFCapture:
    """Track trace placeholders emitted during one NNEF capture."""

    def __init__(self):
        self.placeholders: T.Dict[int, nn.Module] = {}
        # Extracted, or dropped as a dead call: no placeholder body left.
        self.resolved: T.Set[int] = set()

    def check_placeholders_resolved(self):
        missing = [
            type(module).__name__
            for key, module in self.placeholders.items()
            if key not in self.resolved
        ]
        if missing:
            raise T2NErrorMisuse(
                "trace placeholders were never replaced by their extractor "
                f"for modules {missing}: the exported graph would compute "
                "the placeholder instead of the module"
            )


class _ModuleInfoRegistery(type):
    """Allow extract in NNEF behavior from specific nn.Module."""

    MODULE_CLASS: T.Optional[T.Type[nn.Module]] = None

    REGISTRY: T.Dict[T.Type[nn.Module], "_ModuleInfoRegistery"] = {}

    def __new__(cls, name, bases, attrs):
        # instantiate a new type corresponding to the type
        # of class being defined
        # this is currently RegisterBase but in child classes
        # will be the child class
        new_cls = type.__new__(cls, name, bases, attrs)
        if new_cls.MODULE_CLASS is not None:
            cls.REGISTRY[new_cls.MODULE_CLASS] = new_cls
        return new_cls

    @classmethod
    def get_registry(cls):
        return dict(cls.REGISTRY)


class ModuleInfoExtractor(metaclass=_ModuleInfoRegistery):
    """Class to take manual control of NNEF expansion of a nn.Module.

    You need to subclass it, and set MODULE_CLASS according to your
    targeted module.

    Then write .convert_to_nnef according to your need.

    """

    MODULE_CLASS: T.Optional[T.Type[nn.Module]] = None

    # Skip the eager shape replay of the module once its outputs are shaped
    # and typed. Extractors that set it bind outputs without calling the
    # module; the replay still runs when an output stays unresolved.
    SKIP_SHAPE_REPLAY = False
    # The extractor reads only the module and its call boundary types, never
    # the traced body, so `call_with_trace_placeholder` may stand in for it.
    ALLOWS_TRACE_PLACEHOLDER = False
    _capture: ContextVar[T.Optional[_NNEFCapture]] = ContextVar(
        "t2n_custom_extraction", default=None
    )

    @classmethod
    @contextmanager
    def capture_for_nnef(cls):
        """Scope in which registered modules are lowered by extractors.

        Trace placeholders are only allowed inside it. On exit every
        module traced through a placeholder must have been extracted or
        dropped as a dead call, otherwise its placeholder body would reach
        the exported graph.
        """
        capture = _NNEFCapture()
        token = cls._capture.set(capture)
        try:
            yield
        finally:
            cls._capture.reset(token)
        capture.check_placeholders_resolved()

    @classmethod
    def is_capturing(cls, module: nn.Module) -> bool:
        """Whether *module* is lowered by an extractor of this class."""
        return cls._capture.get() is not None and issubclass(
            cls.get_registry().get(type(module), object), cls
        )

    @classmethod
    def call_with_trace_placeholder(
        cls,
        module: nn.Module,
        *args,
        placeholder: T.Callable[..., T.Any],
        **kwargs,
    ):
        """Call *module*, tracing *placeholder* as its body during capture.

        The extractor replaces the whole module call and reads its weights
        directly, so its real forward is dead work in the trace and can
        fail or page weights in on placeholder activations. *placeholder*
        must return the forward's outputs in the same order, with the same
        types and shapes. Outside an NNEF capture the real forward runs, so
        a standalone `torch.jit.trace` keeps the true numerics.
        """
        # pylint: disable-next=import-outside-toplevel
        from torch_to_nnef.torch_graph.ir_module_tracer import CHECK_TRACE

        capture = cls._capture.get()
        if (
            capture is None
            # check_trace compares the trace with an eager run.
            or CHECK_TRACE
            or not torch.jit.is_tracing()
            or not cls.is_capturing(module)
        ):
            return module(*args, **kwargs)
        extractor_cls = cls.get_registry()[type(module)]
        if not extractor_cls.ALLOWS_TRACE_PLACEHOLDER:
            raise T2NErrorMisuse(
                f"{extractor_cls.__name__} derives outputs from the traced "
                f"body of {type(module).__name__}: it accepts no trace "
                "placeholder"
            )
        capture.placeholders[id(module)] = module
        forward = module.forward

        def placeholder_forward(*f_args, **f_kwargs):
            # The instance is shared: other threads keep the real forward.
            if cls._capture.get() is capture and torch.jit.is_tracing():
                return placeholder(*f_args, **f_kwargs)
            return forward(*f_args, **f_kwargs)

        # Concurrent patches of one instance would restore each other's
        # forward out of order and leave a stale wrapper on the module.
        patched = patch.object(module, "forward", placeholder_forward)
        with _PLACEHOLDER_PATCH_LOCK, patched:
            return module(*args, **kwargs)

    @classmethod
    def resolve_dropped_call(cls, module: nn.Module):
        """Record that a dead call of *module* left the traced graph.

        Its body is never parsed, so placeholders traced anywhere below
        it are gone with it. A set is enough: such a submodule belongs to
        the traced root, so JIT gives each of its live calls its own
        CallMethod, which reaches the extractor wherever it is called from.
        """
        capture = cls._capture.get()
        if capture is None:
            return
        for submodule in module.modules():
            if id(submodule) in capture.placeholders:
                capture.resolved.add(id(submodule))

    @classmethod
    def has_pending_placeholders(cls) -> bool:
        capture = cls._capture.get()
        return capture is not None and bool(capture.placeholders)

    def __init__(self):
        if self.MODULE_CLASS is None:
            raise T2NErrorNotImplemented(
                f"Need to specify MODULE_CLASS in class {self.__class__}"
            )

    @classmethod
    def get_by_kind(cls, kind: str):
        """Get ModuleInfoExtractor by kind in torch_to_nnef internal IR."""
        classname = kind.replace(CUSTOMOP_KIND, "")
        extractor_cls = {
            str(k.__name__): v for k, v in cls.get_registry().items()
        }.get(classname)
        if extractor_cls is not None:
            return extractor_cls()
        raise T2NErrorNotFoundModuleExtractor(classname)

    @classmethod
    def get_by_module(cls, module: nn.Module):
        """Search if the module is one of the MODULE_CLASS registered.

        return appropriate ModuleInfoExtractor subclass if found
        """
        extractor_cls = cls.get_registry().get(module.__class__)
        if extractor_cls is not None:
            return extractor_cls()
        raise T2NErrorNotFoundModuleExtractor(module.__class__)

    def generate_in_torch_graph(self, torch_graph, *args, **kwargs):
        """Internal method called by torch_to_nnef ir_graph."""
        # ensure empty at first
        assert torch_graph.inputs == []
        assert torch_graph.data_nodes.is_empty()
        assert torch_graph.op_nodes == []
        assert torch_graph.outputs == []
        self._generate_in_torch_graph(torch_graph, *args, **kwargs)
        capture = self._capture.get()
        key = id(torch_graph.tracer.mod)
        # `placeholders` keeps its modules alive, so their ids stay unique.
        if capture is not None and key in capture.placeholders:
            capture.resolved.add(key)
        # ensure correctly populated graph
        # assert torch_graph.inputs <== exception for QTensor
        assert torch_graph.data_nodes
        assert torch_graph.op_nodes
        assert torch_graph.outputs

    @property
    def _cname_slug(self) -> str:
        if self.MODULE_CLASS:
            return self.MODULE_CLASS.__name__
        return "NotSetted"

    @staticmethod
    def _call_original_mod_with_args(mod, *args):
        """Allow to reformat args in sub class.

        ie: in LSTM there is a difference between
            - jit lstm with flat arguments tensors
            - LSTM python interface with states tensors in a tuple
        """
        return mod(*args)

    def ordered_args(self, torch_graph):
        """Odered args for the module call.

        Sometimes torch jit may reorder inputs.
        compared to targeted python ops
        in such case ordering need to be re-addressed
        """
        return torch_graph.tracer.args

    @staticmethod
    def _expand_results(results):
        expanded_results = []
        for result in results:
            if isinstance(result, (tuple, list)):
                for sub_result in result:
                    expanded_results.append(sub_result)
            else:
                expanded_results.append(result)
        return expanded_results

    def _extract_outputs(self, torch_graph, provided_outputs, results):
        # pylint: disable-next=import-outside-toplevel
        from torch_to_nnef import torch_graph as tg

        expanded_results = self._expand_results(results)
        outputs = []
        # ugly hack in case provided multi output operators
        # with TupleTensors packing
        if (
            provided_outputs is not None
            and isinstance(
                provided_outputs[0],
                tg.ir_data.TupleTensors,
            )
            and len(provided_outputs) == 1
        ):
            provided_outputs = provided_outputs[0].data
        # in case of prim::CallMethod
        # it can happen than pytorch jit.trace
        # optimize graph by removing unused
        # output from a function call
        # if this function call is hooked via ModuleInfoExtractor
        # then it become the responssability of
        # .convert_to_nnef to provide right output
        gouts = list(torch_graph.tracer.traced_module.graph.outputs())
        go_kind = gouts[0].type().kind()
        if len(gouts) == 1 and go_kind == "TupleType":
            gouts = list(gouts[0].node().inputs())
        elif not all(go.type().kind() == "TensorType" for go in gouts):
            raise T2NErrorNotImplemented([go.type().kind() for go in gouts])
        if len({go.node() for go in gouts}) == 1:
            # All outputs come from one multi-output producer (e.g.
            # `aten::lstm`): `offset()` identifies which of its outputs
            # survived (jit prunes tuple items the caller ignores).
            used_outputs_order = [_.offset() for _ in gouts]
        else:
            # Independent producers packed into a python tuple. The
            # tracer's module-boundary tuple is in value ESCAPE order,
            # not python return order, and `offset()` is each value's
            # index within its own producer (typically all 0). Align by
            # traced shapes: used_outputs_order[j] = the eager-result
            # index matching boundary position j.
            g_sizes = [
                tuple(go.type().sizes()) if go.type().sizes() else None
                for go in gouts
            ]
            r_sizes = [tuple(r.shape) for r in expanded_results]
            if g_sizes == r_sizes or any(s is None for s in g_sizes):
                used_outputs_order = list(range(len(gouts)))
            else:
                remaining = list(range(len(expanded_results)))
                used_outputs_order = []
                for g_size in g_sizes:
                    match = [i for i in remaining if r_sizes[i] == g_size]
                    if len(match) != 1:
                        raise T2NErrorNotImplemented(
                            "cannot align traced module-boundary outputs "
                            f"{g_sizes} with eager results {r_sizes}: "
                            "ambiguous or missing shape match"
                        )
                    used_outputs_order.append(match[0])
                    remaining.remove(match[0])
        # When `len(gouts) > len(provided_outputs)` the submodule's IR
        # exposes more outputs than the caller binds. Common shape: an
        # `nn.GRU` returns `(output, h_n)` and the caller writes
        # `out, _ = gru(x)`, so `h_n` is dead from the upstream's
        # perspective but still appears in the submodule's trace. The
        # extra IR slots get placeholder TensorVariables so the submodule
        # graph stays well-formed; downstream optimisation drops the
        # references the caller never reads.
        for idx, result in enumerate(expanded_results):
            tensor_variable = None
            if provided_outputs and idx in used_outputs_order:
                po_ix = used_outputs_order.index(idx)
                if po_ix < len(provided_outputs):
                    tensor_variable = provided_outputs[po_ix]
            if tensor_variable is None:
                tensor_variable = tg.TensorVariable(
                    name=f"{self._cname_slug}_output_{idx}",
                    shape=list(result.shape),
                    dtype=result.dtype,
                    quant=None,  # would probably need better handling
                    data=None,
                )
            outputs.append(tensor_variable)
        return [outputs[uidx] for uidx in used_outputs_order], outputs

    def _extract_inputs(self, provided_inputs, o_args):
        # pylint: disable-next=import-outside-toplevel
        from torch_to_nnef import torch_graph as tg

        inputs = []
        for idx, arg in enumerate(o_args):
            if provided_inputs:
                tensor_variable = provided_inputs[idx]
            else:
                if arg is None:
                    continue
                tensor_variable = tg.TensorVariable(
                    name=f"{self._cname_slug}_input_{idx}",
                    shape=list(arg.shape),
                    dtype=arg.dtype,
                    quant=None,  # would probably need better handling
                    data=None,
                )
            inputs.append(tensor_variable)
        return inputs

    def _infer_outputs(self, torch_graph, provided_outputs, o_args):
        # in case of rnn 2nd parameter is a tuple of states
        results = self._call_original_mod_with_args(
            torch_graph.tracer.mod, *o_args
        )

        if isinstance(results, torch.Tensor):
            results = (results,)

        return self._extract_outputs(torch_graph, provided_outputs, results)

    def _generate_in_torch_graph(
        self, torch_graph, provided_inputs, provided_outputs
    ):
        # pylint: disable-next=import-outside-toplevel
        from torch_to_nnef import torch_graph as tg

        o_args = self.ordered_args(torch_graph)
        inputs = self._extract_inputs(provided_inputs, o_args)
        ordered_outputs, outputs = self._infer_outputs(
            torch_graph, provided_outputs, o_args
        )
        torch_graph.inputs = inputs
        torch_graph.outputs = ordered_outputs
        torch_graph.data_nodes = inputs + outputs
        torch_graph.op_nodes.append(
            tg.TorchOp(
                kind=f"{CUSTOMOP_KIND}{self._cname_slug}",
                inputs=inputs,
                outputs=outputs,
                op_ref=torch_graph.tracer.mod,
                call_name=self._cname_slug,
                skip_shape_replay=self.SKIP_SHAPE_REPLAY,
                module_path="",
                scope="",
            )
        )

    def convert_to_nnef(
        self,
        g,
        node,
        name_to_tensor,
        null_ref,
        torch_graph,
        inference_target,
        **kwargs,
    ):
        """Control NNEF content to be written for each MODULE_CLASS.

        This happen at macro level when converting from
        internal IR to NNEF IR stage.

        This is the Core method to overwrite in subclass.

        It is no different than any op implemented in `torch_to_nnef`
        in the module
        """
        raise T2NErrorNotImplemented()
