"""Storage-free capture views, with original weights rebound after capture."""

from collections import OrderedDict
from contextlib import contextmanager
from copy import copy

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._pytree import tree_map_only

from torch_to_nnef.tensor import NamedTensor


def isolated_module_view(model):
    """Isolate fake execution without copying weights."""
    # Keep shared submodules and container aliases shared within the view.
    # A shallow module copy alone lets a forward append fakes to real caches.
    memo = {id(module): copy(module) for module in model.modules()}

    def private(value):
        if id(value) in memo:
            return memo[id(value)]
        # Only rebuild built-in containers. Subclasses such as named tuples
        # can have custom constructors and must retain their type.
        kind = type(value)
        if kind in (dict, OrderedDict):
            result = kind()
            memo[id(value)] = result
            result.update((key, private(item)) for key, item in value.items())
        elif kind is list:
            result = []
            memo[id(value)] = result
            result.extend(private(item) for item in value)
        elif kind is set:
            memo[id(value)] = value.copy()
        elif kind is tuple:
            memo[id(value)] = tuple(private(item) for item in value)
        else:
            # Tensor payloads (including offloaded weights) stay shared.
            return value
        return memo[id(value)]

    for module in model.modules():
        view = memo[id(module)]
        for name, value in vars(module).items():
            vars(view)[name] = private(value)
    return memo[id(model)]


@contextmanager
def fake_model_weights(model, args):
    """Temporarily use plain fake tensors without reading opaque payloads."""
    originals = {}
    replacements = {}
    slots = []
    mode = FakeTensorMode(allow_non_fake_inputs=True)
    metadata = []
    for path, module in model.named_modules():
        for mapping in (module._parameters, module._buffers):
            for name, value in list(mapping.items()):
                if value is None:
                    continue
                key = f"{path}.{name}" if path else name
                originals[key] = value
                metadata.append(
                    (
                        mapping,
                        name,
                        value,
                        tuple(value.shape),
                        value.dtype,
                        value.device,
                        mapping is module._parameters,
                    )
                )
    # Inputs may be nested (tuples, lists, dicts of tensors).
    args = tree_map_only(
        torch.Tensor, lambda x: x.as_subclass(torch.Tensor), tuple(args)
    )
    try:
        with mode:
            for (
                mapping,
                name,
                value,
                shape,
                dtype,
                device,
                parameter,
            ) in metadata:
                if id(value) not in replacements:
                    replacements[id(value)] = torch.empty(
                        shape, dtype=dtype, device=device
                    )
                if parameter and not isinstance(
                    replacements[id(value)], torch.nn.Parameter
                ):
                    replacements[id(value)] = torch.nn.Parameter(
                        replacements[id(value)], requires_grad=False
                    )
                slots.append((mapping, name, value))
                mapping[name] = replacements[id(value)]
            fake_args = tree_map_only(torch.Tensor, mode.from_tensor, args)
            yield fake_args, originals
    finally:
        for mapping, name, value in reversed(slots):
            mapping[name] = value


@contextmanager
def plain_named_weights(model):
    """Keep naming wrappers out of Dynamo; restore originals after capture."""
    originals = {}
    slots = []
    try:
        for path, module in model.named_modules():
            for mapping in (module._parameters, module._buffers):
                for name, value in list(mapping.items()):
                    if isinstance(value, NamedTensor):
                        key = f"{path}.{name}" if path else name
                        originals[key] = value
                        slots.append((mapping, name, value))
                        mapping[name] = value._fp_tensor
        yield originals
    finally:
        for mapping, name, value in reversed(slots):
            mapping[name] = value
