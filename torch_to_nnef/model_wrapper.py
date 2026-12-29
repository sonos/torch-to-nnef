"""Wrap model to bypass limitation of torch_to_nnef internals.

ie: Cases where inputs or outputs of a model contains:
    tuples, list, dicts, Object.

"""

import contextlib
import dis
import functools
import logging as log
import typing as T
import weakref
from collections import OrderedDict
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from types import CodeType, FunctionType, MethodType, ModuleType

import numpy as np
import torch
from torch import nn
from torch.onnx import TrainingMode  # type: ignore
from torch.onnx.utils import select_model_mode_for_export  # type: ignore
from torch.utils._pytree import tree_map

from torch_to_nnef.exceptions import (
    T2NErrorInvalidArgument,
    T2NErrorNotImplemented,
)
from torch_to_nnef.utils import (
    blank_from_init,
    ensure_tuple_io,
    flatten_dict_tuple_or_list,
)

LOGGER = log.getLogger(__name__)


def insert_fixed_nontraceable_args(flat_args, input_infos):
    """Re-insert non-tensor constant values into the flat args list.

    During flattening, non-tensor elements (ints, bools, …) are recorded in
    *input_infos* but excluded from the dynamic *flat_args*.  This function
    splices them back at the correct positions so that *flat_args* aligns 1-1
    with *input_infos* again.
    """
    flat_args = list(flat_args[:])
    for idx, (_, _, elm) in enumerate(input_infos):
        if not isinstance(elm, torch.Tensor):
            flat_args.insert(idx, elm)
    return tuple(flat_args)


def build_structured_inputs(flat_args, input_infos):
    """Rebuild structured inputs from a flat args sequence.

    Args:
        flat_args: Flat sequence of tensor values (non-tensor constants are
            automatically re-inserted from *input_infos*).
        input_infos: Flattened element descriptors produced by
            :func:`flatten_dict_tuple_or_list`: each entry is
            ``(types, indexes, original_value)``.

    Returns:
        Tuple of structured arguments matching the original model signature.
    """
    if not input_infos:
        return flat_args

    full_args = insert_fixed_nontraceable_args(flat_args, input_infos)
    inps: list = []
    for (types, indexes, _), arg in zip(input_infos, full_args, strict=False):
        cur_struct = inps
        for typ, next_typ, idx in zip(
            types, list(types[1:]) + [None], indexes, strict=False
        ):
            if typ in (list, tuple):
                if idx >= len(cur_struct):
                    cur_struct += [None] * (idx + 1 - len(cur_struct))
                assert idx < len(cur_struct)
            elif typ is dict:
                cur_struct[idx] = None
            if next_typ is tuple:
                next_typ = list
            if isinstance(idx, str) and hasattr(cur_struct, idx):
                setattr(cur_struct, idx, arg)
                cur_struct = getattr(cur_struct, idx)
                continue
            if cur_struct[idx] is None:
                cur_struct[idx] = (
                    blank_from_init(next_typ) if next_typ is not None else arg
                )
            cur_struct = cur_struct[idx]

    return tupleize_structure(inps, input_infos)


def tupleize_structure(inps, input_infos):
    """Convert mutable lists back to tuples where the original had tuples.

    During reconstruction lists are used because tuples are immutable.
    This pass converts them back based on the type information recorded in
    *input_infos*.
    """
    tup_indexes: set = set()
    for types, i, _ in input_infos:
        for idx, typ in enumerate(types):
            if typ is tuple:
                tup_indexes.add(i[:idx])
    tup_indexes_sorted = sorted(list(tup_indexes), key=len)

    for idxes in tup_indexes_sorted:
        if not idxes:
            continue
        cur_struct = inps
        for idx in idxes[:-1]:
            cur_struct = cur_struct[idx]
        cur_struct[idxes[-1]] = tuple(cur_struct[idxes[-1]])
    return tuple(inps)


def flatten_structured_outputs(struct_output, output_infos):
    """Flatten structured model outputs to a flat list of tensors.

    If the output is already a simple tuple of tensors, it is returned as-is.
    """
    if not output_infos:
        return struct_output

    if (
        len(output_infos) == 1
        and len(output_infos[0][0]) == 1
        and output_infos[0][0][0] is tuple
    ):
        return struct_output

    return [
        o
        for _, _, o in flatten_dict_tuple_or_list(struct_output)
        if isinstance(o, torch.Tensor)
    ]


class WrapStructIO(nn.Module):
    """Once traced it should be nop in final graph."""

    def __init__(self, model: nn.Module, input_infos, output_infos) -> None:
        super().__init__()
        self.model = model
        self.input_infos = input_infos
        self.output_infos = output_infos

    def forward(self, *flat_args):
        struct_args = build_structured_inputs(flat_args, self.input_infos)
        struct_outputs = self.model(*struct_args)
        return flatten_structured_outputs(struct_outputs, self.output_infos)


def build_new_names_and_elements(
    original_names: T.Optional[T.List[str]],
    # Collection, not Iterable: the body calls len() on it.
    elms: T.Collection,
    default_element_name_tmpl: str,
):
    """Build names of elements based on containers parents.

    Usecase 1:.
        provide:
            original_names: ['input', "a"]
            elms: [[tensor, tensor, tensor], {"arm": tensor, "head": tensor}]
    Expected output names:
        ["input_0", input_1", "input_2", "a", "head"]

    Usecase 2: (undefined names)
        provide:
            original_names: ['plop']
            elms: [[tensor, tensor, tensor], tensor, tensor]
    Expected output names:
        ["plop_0", plop_1", "plop_2",
          default_element_name_tmpl %ix=1,
          default_element_name_tmpl %ix=2
        ]

    Usecase 3: (dict with prefix)
        provide:
            original_names: ['a', 'dic']
            elms: [tensor, {"arm": tensor, "head": tensor}]
    Expected output names:
        ["a", "dic_arm", "dic_head"]
    """
    if original_names is None:
        original_names = []

    provided_names = original_names[:]
    if len(original_names) != len(elms):
        offset = len(original_names)
        for i in range(len(elms) - offset):
            provided_names.append(default_element_name_tmpl.format(i + offset))
    flat_elms = flatten_dict_tuple_or_list(elms)
    new_names = []
    new_elms = []
    new_flat_elms = []
    for _, idxes, elm in flat_elms:
        root_idx, *rest_idxes = idxes
        if not isinstance(root_idx, int):
            raise T2NErrorNotImplemented(
                "'build_new_names_and_elements' do only support iterable "
                "as elements not dict like"
            )

        str_idxes = "_".join(str(_) for _ in rest_idxes)
        root_name = provided_names[root_idx]
        if root_name and str_idxes:
            str_idxes = "_" + str_idxes
        if not isinstance(elm, torch.Tensor):
            ix_str = ""
            # Not `i`: that name is already bound to an int by the range()
            # loop above, and these indexes are int-or-str.
            for idx in idxes:
                val = f"'{idx}'" if isinstance(idx, str) else idx
                ix_str += f"[{val}]"
            LOGGER.warning(
                "Can only keep trace dynamic for torch.Tensor inputs/outputs  "
                "rest is CONSTANTIZED like: "
                "'%s' value: %s at index: %s "
                "(if its a container we assume no torch.Tensor inside)",
                root_name,
                elm,
                ix_str,
            )
            continue
        new_names.append(root_name + str_idxes if str_idxes else root_name)
        new_elms.append(elm)
        new_flat_elms.append((_, idxes, elm))

    # Guard against duplicate flat names: they would produce a broken
    # graph (ambiguous IO in NNEF, broken outputs_keep filtering, etc.).
    seen: dict[str, int] = {}
    for n in new_names:
        seen[n] = seen.get(n, 0) + 1
    dupes = sorted(n for n, c in seen.items() if c > 1)
    if dupes:
        raise T2NErrorNotImplemented(
            "Flattening produced duplicate names: "
            + ", ".join(f"'{d}'" for d in dupes)
            + ". This happens when a raw name like 'x_0' collides with "
            "a generated suffix from container 'x'. "
            "Rename the model outputs/inputs to avoid the collision."
        )

    return new_names, new_elms, flat_elms, new_flat_elms


def has_sub_containers(flat_elms):
    return any(len(t) > 1 for t, _, _ in flat_elms)


def has_non_tensor_elements(flat_elms):
    return any(not isinstance(e, torch.Tensor) for _, _, e in flat_elms)


@dataclass()
class UnfoldModelInfo:
    """Hold model input/output structure information."""

    model: nn.Module
    original_inputs: T.Tuple[torch.Tensor]
    original_outputs: T.List[torch.Tensor]
    # what will be exported as io for the final NNEF graph,
    # since container are not supported {
    flat_inputs: T.Tuple[torch.Tensor]
    flat_outputs: T.Tuple[torch.Tensor]
    input_names: T.List[str]
    output_names: T.List[str]

    # }

    @property
    def original_model(self) -> nn.Module:
        if isinstance(self.model, WrapStructIO):
            return self.model.model
        return self.model

    def validate(self):
        assert len(self.input_names) == len(self.flat_inputs), (
            "input names length mismatch:"
            f"{len(self.input_names)} != {len(self.flat_inputs)}"
        )
        assert len(self.output_names) == len(self.flat_outputs), (
            "output names length mismatch:"
            f"{len(self.output_names)} != {len(self.flat_outputs)}. "
            f"with output names: {self.output_names}"
        )

    def write_input_npz(self, filepath: Path, tract_compat: bool = False):
        self._write_tensor_npz(
            names=self.input_names,
            tensors=self.flat_inputs,
            filepath=filepath,
            tract_compat=tract_compat,
        )

    def write_output_npz(self, filepath: Path, tract_compat: bool = False):
        self._write_tensor_npz(
            names=self.output_names,
            tensors=self.flat_outputs,
            filepath=filepath,
            tract_compat=tract_compat,
        )

    def _write_tensor_npz(
        self,
        *,
        names: T.Sequence[str],
        tensors: T.Sequence[torch.Tensor],
        filepath: Path,
        tract_compat: bool = False,
    ) -> None:
        def cast(val: torch.Tensor):
            if val.dtype in (torch.float16, torch.bfloat16):
                val = val.to(torch.float32)
            return val.detach().numpy()

        payload = {
            name: (cast(t) if tract_compat else t)
            for name, t in zip(names, tensors, strict=False)
        }
        np.savez(filepath, **payload)


def cast_tensor_if_int(inp: T.Any) -> torch.Tensor:
    if isinstance(inp, int):
        return torch.tensor(inp)
    return inp


def unfold_model_io(model, args, outs, input_names, output_names):
    if isinstance(model, WrapStructIO):
        raise T2NErrorNotImplemented(
            "Model is already wrapped with 'WrapStructIO', "
            "double wrapping is not supported."
        )
    if not isinstance(model, nn.Module):
        raise T2NErrorNotImplemented(
            "Only 'nn.Module' model type is supported for unfolding, "
            f"got '{type(model)}'."
        )

    if isinstance(outs, torch.Tensor):
        outs = (outs,)

    new_input_names, args, flat_args, new_flat_args = (
        build_new_names_and_elements(
            input_names, args, default_element_name_tmpl="input_{}"
        )
    )
    if new_input_names != input_names:
        LOGGER.warning(
            "Graph inputs have been flattened so NNEF inputs are: %s",
            new_input_names,
        )
        input_names = new_input_names

    new_output_names, _, flat_outs, new_flat_outs = (
        build_new_names_and_elements(
            output_names, outs, default_element_name_tmpl="output_{}"
        )
    )
    if new_output_names != output_names:
        LOGGER.warning(
            "Graph outputs have been flattened so NNEF outputs are: %s",
            new_output_names,
        )
        output_names = new_output_names

    if (
        has_sub_containers(flat_args)
        or has_sub_containers(flat_outs)
        or has_non_tensor_elements(flat_args)
        or has_non_tensor_elements(flat_outs)
    ):
        model = WrapStructIO(model, flat_args, flat_outs)
        model.eval()
    return UnfoldModelInfo(
        model=model,
        original_inputs=tuple(args),
        original_outputs=outs,
        flat_inputs=tuple(cast_tensor_if_int(_[2]) for _ in new_flat_args),
        flat_outputs=tuple(cast_tensor_if_int(_[2]) for _ in new_flat_outs),
        input_names=input_names,
        output_names=output_names,
    )


class ModuleViewEscapeError(RuntimeError):
    """A module holds a callable the isolated view cannot rebind."""


def _blank_module(module):
    """Create an instance of module's class without running any constructor.

    `copy()` goes through `__reduce_ex__`, which parametrized modules (such
    as `nn.utils.parametrizations.weight_norm`) refuse on purpose so that
    pickling them must use `state_dict()`. The view only needs an empty
    instance of the same class: the caller fills its `__dict__` with private
    containers, and that dictionary is all `copy()` would have restored for
    a regular module. Slots live outside `__dict__`, so they are copied here.
    """
    view = object.__new__(type(module))
    for cls in type(module).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        for slot in (slots,) if isinstance(slots, str) else slots:
            if slot in ("__dict__", "__weakref__"):
                continue
            with contextlib.suppress(AttributeError):
                object.__setattr__(
                    view, slot, object.__getattribute__(module, slot)
                )
    return view


def _closure_refs(func: FunctionType):
    """Yield what a function captured: cells, defaults and named globals.

    Globals count too: a script-level `orig = model.forward` used inside a
    replacement forward reaches the module just like a closure cell. Only
    names the code loads as globals are looked up, not attribute names
    such as `self.model`. A false positive only turns isolation off, which
    is the safe fallback.
    """
    for cell in func.__closure__ or ():
        try:
            yield cell.cell_contents
        except ValueError:  # an empty cell, not yet assigned
            continue
    yield from func.__defaults__ or ()
    yield from (func.__kwdefaults__ or {}).values()
    # Lambdas and comprehensions (before Python 3.12) compile to nested
    # code objects: the globals they read are not in the outer co_names.
    codes = [func.__code__]
    while codes:
        code = codes.pop()
        codes.extend(c for c in code.co_consts if isinstance(c, CodeType))
        for instruction in dis.get_instructions(code):
            name = instruction.argval
            if (
                instruction.opname not in ("LOAD_GLOBAL", "LOAD_NAME")
                or name not in func.__globals__
            ):
                continue
            value = func.__globals__[name]
            yield value
            if isinstance(value, ModuleType):
                # `mymod.MODEL`: follow only the attribute names the code
                # reads, never the whole Python module.
                attributes = vars(value)
                yield from (
                    attributes[attr]
                    for attr in code.co_names
                    if attr in attributes
                )


def _attributes(value):
    """Return the attributes code that reaches value can read."""
    if isinstance(value, (type, ModuleType, torch.Tensor)):
        # Classes and Python modules lead to the whole import graph.
        return ()
    try:
        return tuple(vars(value).values())
    except TypeError:  # no __dict__
        return ()


def _reaches_module(value, module_ids, seen) -> bool:
    """Tell whether calling or reading value can reach a module by identity.

    A closure rarely holds the module itself: a wrapper typically saves
    `orig = module.forward` and captures that bound method, or a partial,
    or a list of them. Follow those references, including nested closures,
    so such a wrapper is not mistaken for one the view isolates. Calling a
    bound method or a callable object runs code that can read any attribute
    of its owner, and a holder object can be nested in another, so the
    attributes of every object are searched too. Classes and Python modules
    are not: they would lead to the whole import graph. The walk keeps its
    own stack: a long chain of objects must not exhaust Python's.
    """
    stack = [value]
    while stack:
        value = stack.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if id(value) in module_ids:
            return True
        if isinstance(value, MethodType):
            stack.extend(
                (value.__self__, value.__func__, *_attributes(value.__self__))
            )
        elif isinstance(value, functools.partial):
            stack.extend((value.func, *value.args, *value.keywords.values()))
        elif isinstance(value, FunctionType):
            stack.extend(_closure_refs(value))
        elif isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            stack.extend(value)
        elif isinstance(value, weakref.ref):
            stack.append(value())
        else:
            stack.extend(_attributes(value))
    return False


def _check_class_forwards(modules, private):
    """Check each class-defined forward once for references to the caller."""
    checked = set()
    for module in modules:
        if "forward" in vars(module):
            continue
        # A normal class method is absent from vars(module). Its closure
        # and globals are shared even when Python binds it to the view.
        forward = module.forward
        forward = getattr(forward, "__func__", forward)
        if isinstance(forward, FunctionType) and forward not in checked:
            private(forward)
            checked.add(forward)


def isolated_module_view(model):
    """Isolate metadata-only execution without copying weights.

    Raises:
        ModuleViewEscapeError: if a module stores a callable that reaches
            a module of the tree, such as a closure over it, a callable
            object holding it or a method of such an object. Running it
            would reach the caller's
            module instead of the view, so the caller must not rely on the
            view for isolation (see `module_view_isolates`).
    """
    # pylint: disable-next=import-outside-toplevel
    from torch_to_nnef.torch_graph.jit_utils import is_script_module

    # ScriptModule's native copy owns its attribute slots. Reassigning its
    # Python wrappers would reconnect those slots to the original module.
    modules = list(model.modules())
    module_ids = {id(module) for module in modules}
    memo = {
        id(module): copy(getattr(module, "_actual_script_module", module))
        if is_script_module(module)
        else _blank_module(module)
        for module in modules
    }

    def private(value):
        if id(value) in memo:
            return memo[id(value)]
        # Only rebuild built-in containers. Subclasses such as named tuples
        # can have custom constructors and must retain their type.
        kind = type(value)
        if kind is MethodType and id(value.__self__) in memo:
            # Hooks and cached methods can be bound to a different module
            # in this tree. Leave external callback owners untouched. Only
            # the owner is rebound: what the function itself reads, such as
            # a global naming a submodule, stays the caller's.
            if any(
                _reaches_module(ref, module_ids, set())
                for ref in _closure_refs(value.__func__)
            ):
                raise ModuleViewEscapeError(
                    f"{value.__func__.__qualname__} reads a module of the"
                    " exported model"
                )
            memo[id(value)] = MethodType(
                value.__func__, memo[id(value.__self__)]
            )
        elif kind is functools.partial:
            # accelerate's add_hook_to_module replaces `forward` with
            # `partial(new_forward, module)`: without rebinding, the view
            # would run the caller's module with its real weights.
            memo[id(value)] = functools.partial(
                private(value.func),
                *private(value.args),
                **private(value.keywords),
            )
        elif kind is FunctionType and any(
            _reaches_module(ref, module_ids, set())
            for ref in _closure_refs(value)
        ):
            # A closure cannot be rebound to the view without rewriting
            # its cells, which other references to the function share.
            raise ModuleViewEscapeError(
                f"{value.__qualname__} closes over a module of the exported"
                " model"
            )
        elif kind in (dict, OrderedDict):
            result = kind()
            memo[id(value)] = result
            result.update((key, private(item)) for key, item in value.items())
        elif kind is list:
            result = []
            memo[id(value)] = result
            result.extend(private(item) for item in value)
        elif kind is set and not _reaches_module(value, module_ids, set()):
            memo[id(value)] = value.copy()
        elif kind is tuple:
            memo[id(value)] = tuple(private(item) for item in value)
        elif kind is not FunctionType and _reaches_module(
            value, module_ids, set()
        ):
            # Anything else is shared with the caller, so it must not reach
            # the caller's modules: a callable object such as `forward =
            # Wrapper(module)`, a method of a helper holding the module, a
            # weak reference, a holder such as `SimpleNamespace(root=...)`,
            # or a container subclass such as a defaultdict or namedtuple.
            raise ModuleViewEscapeError(
                f"{kind.__qualname__} instance reaches a module of the"
                " exported model"
            )
        else:
            # Tensor payloads (including offloaded weights) stay shared.
            return value
        return memo[id(value)]

    python_modules = [m for m in modules if not is_script_module(m)]
    _check_class_forwards(python_modules, private)
    for module in python_modules:
        view = memo[id(module)]
        for name, value in vars(module).items():
            vars(view)[name] = private(value)
    return memo[id(model)]


@contextlib.contextmanager
def temporary_module_state(model):
    """Run a metadata probe on the original owners with temporary attributes.

    A closure may require the original module identities. Give those modules
    private registration maps so fake caches and their initialization flags
    disappear together before capture. Tensor payloads remain shared.
    """
    with contextlib.ExitStack() as restore:
        for module in model.modules():
            state = vars(module).copy()
            for name in (
                "_parameters",
                "_buffers",
                "_modules",
                "_non_persistent_buffers_set",
            ):
                state[name] = copy(state[name])
            restore.callback(
                object.__setattr__, module, "__dict__", vars(module)
            )
            object.__setattr__(module, "__dict__", state)
        yield


def module_view_isolates(model) -> bool:
    """Tell whether `isolated_module_view` can isolate this model.

    When it cannot, metadata-only passes run on the model itself, as they
    did before views existed, and buffer snapshots must stay on so that the
    model state is restored afterwards. Building the view costs one shallow
    copy per module and no tensor data.
    """
    try:
        isolated_module_view(model)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        # An escape, or an object the view cannot copy: either way, fall
        # back to the model itself.
        LOGGER.info("metadata-only forward runs on the model itself: %s", exc)
        return False
    return True


def _writable_copy(value):
    if isinstance(value, torch.Tensor) and value.is_inference():
        with torch.inference_mode(False):
            return value.clone()
    return value


def _try_forward(model, args, inference=False):
    # Forward can create persistent buffers and lazy weights. They must
    # remain usable by autograd even when the caller enabled inference mode.
    with (
        select_model_mode_for_export(model, TrainingMode.EVAL),
        torch.inference_mode(inference),
        torch.no_grad(),
    ):
        return model(*args)


def infer_outputs_via_forward(
    model: torch.nn.Module,
    args: T.Tuple[T.Any, ...],
    skip_eager_forward: bool,
    inference_mode: bool = False,
):
    """Infer the output structure with eager or metadata-only inputs.

    inference_mode runs the forward in inference mode, for a model holding
    inference buffers it can only update there.
    """
    args = ensure_tuple_io(args)
    if not inference_mode:
        # Inputs made in inference mode can only be updated there, and a
        # probe in inference mode would make what the forward creates, such
        # as lazy weights, inference tensors too. Probe on normal copies of
        # them instead, which also keeps in-place updates off the caller's.
        args = tree_map(_writable_copy, args)

    def _to_meta(a):
        if isinstance(a, torch.Tensor):
            return torch.empty_like(a, device="meta")
        return a

    def _meta_forward():
        try:
            view = isolated_module_view(model)
        except Exception:  # pylint: disable=broad-exception-caught
            view = model
        # Made outside the caller's inference mode unless the probe runs in
        # it, so that the forward can update them in place.
        with torch.inference_mode(inference_mode):
            meta_args = tuple(_to_meta(a) for a in args)
        state = (
            temporary_module_state(model)
            if view is model
            else contextlib.nullcontext()
        )
        with state:
            return _try_forward(view, meta_args, inference=inference_mode)

    if skip_eager_forward:
        try:
            return _meta_forward()
        except (
            RuntimeError,
            ValueError,
            TypeError,
            AttributeError,
            NotImplementedError,
        ) as err:
            raise T2NErrorInvalidArgument(
                "skip_eager_forward requested but meta forward failed; "
                "provide CPU/meta kernels for custom ops or disable "
                "the flag."
            ) from err

    try:
        return _try_forward(model, args, inference=inference_mode)
    except (
        RuntimeError,
        ValueError,
        TypeError,
        AttributeError,
        NotImplementedError,
    ) as eager_err:
        try:
            outs = _meta_forward()
            LOGGER.info(
                "Eager forward failed; fell back to meta forward: %s", eager_err
            )
            return outs
        except (
            RuntimeError,
            ValueError,
            TypeError,
            AttributeError,
            NotImplementedError,
        ) as meta_err:
            raise eager_err from meta_err


def check_io_names(
    input_names: T.Optional[T.List[str]],
    output_names: T.Optional[T.List[str]],
    allow_same_io_names: bool = False,
):
    """Validate name uniqueness and handle overlapping inputs and outputs."""
    if input_names and len(set(input_names)) != len(input_names):
        raise T2NErrorInvalidArgument(
            "Each str in input_names must be different"
        )

    if output_names and len(set(output_names)) != len(output_names):
        raise T2NErrorInvalidArgument(
            "Each str in output_names must be different"
        )

    if (
        input_names
        and output_names
        and len(set(output_names + input_names))
        != len(input_names + output_names)
    ):
        collisions = sorted(set(input_names).intersection(set(output_names)))
        if allow_same_io_names:
            LOGGER.warning(
                "Input and output names overlap: %s. This may cause variable "
                "shadowing in inference engines, leading to misbinding, "
                "incorrect dynamic-shape facts, or optimizer "
                "mis-simplification. "
                "Prefer distinct IO names or rename outputs at export.",
                collisions,
            )
        else:
            raise T2NErrorInvalidArgument(
                "input_names and output_names must be different "
                "(else it could lead to wrong simplification of the graph)"
            )
