"""Storage-free capture views, with original weights rebound after capture."""

from contextlib import contextmanager

import torch
from torch._subclasses.fake_tensor import FakeTensorMode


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
    args = tuple(x.as_subclass(torch.Tensor) for x in args)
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
            fake_args = tuple(mode.from_tensor(x) for x in args)
            yield fake_args, originals
    finally:
        for mapping, name, value in reversed(slots):
            mapping[name] = value
