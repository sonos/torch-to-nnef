"""Replay the public Parakeet exports, including decoder state feedback."""

import numpy as np
import pytest
import torch
from tests.proptest.streaming import _run

from torch_to_nnef import Frontend, validate_export_inputs
from torch_to_nnef.exceptions import T2NErrorInvalidArgument
from torch_to_nnef.model_wrapper import build_new_names_and_elements


def shape_contracts(batch_one=False):
    batch = torch.export.Dim("BATCH", min=2, max=6)
    shapes = {
        "preprocessor": (
            {0: torch.export.Dim("INPUT_SIGNAL__TIME", min=320, max=64000)},
        ),
        "encoder": (
            {1: 4 * torch.export.Dim("ENCODER_FRAMES", min=4, max=256)},
        ),
        "decoder": ({0: batch}, {1: batch}, {1: batch}),
        "joint": (
            None,
            {0: torch.export.Dim("DECODER_OUTPUTS__BATCH", min=2, max=6)},
        ),
    }

    if batch_one:
        shapes["preprocessor"] += (None,)
        shapes["encoder"] += (None,)
        shapes["decoder"] = (None, None, None)
        shapes["joint"] = (None, None)
    return shapes


def _replay_inputs(name, args, size, batch_one):
    samples = []
    for index, value in enumerate(args):
        shape = list(value.shape)
        if name == "preprocessor" and index == 0:
            shape[0] = size
        elif name == "encoder" and index == 0:
            shape[1] = size
        elif name == "decoder" and not batch_one:
            shape[0 if index == 0 else 1] = size
        elif name == "joint" and index == 1 and not batch_one:
            shape[0] = size
        samples.append(
            torch.randn(shape, dtype=value.dtype)
            if value.is_floating_point()
            else torch.zeros(shape, dtype=value.dtype)
        )
    if batch_one and name in ("preprocessor", "encoder"):
        # Replay varying valid lengths independently of physical width.
        samples[1].fill_(size - (1600 if name == "preprocessor" else 9))
    return samples


def check_subnet(path, kwargs, frontend, batch_one=False):
    """Replay three sizes and independently feed back decoder state."""
    name = path.name.split(".")[0]
    sizes = {
        "preprocessor": (32000, 16000, 64000),
        "encoder": (256, 64, 512),
        "decoder": (3, 2, 6),
        "joint": (3, 2, 6),
    }[name]
    if batch_one and name in ("decoder", "joint"):
        sizes = (1,)
    target, model = kwargs["inference_target"], kwargs["model"]
    for size in sizes:
        samples = _replay_inputs(name, kwargs["args"], size, batch_one)
        expected_inputs = [value.clone() for value in samples]
        for step in range(3 if name == "decoder" else 1):
            if name == "decoder":
                samples[0].fill_(step)
                expected_inputs[0].fill_(step)
            if frontend == Frontend.TORCH_EXPORT:
                validate_export_inputs(path, samples)
            with torch.no_grad():
                expected = model(*expected_inputs)
            if isinstance(expected, torch.Tensor):
                expected = (expected,)
            names, values, _, _ = build_new_names_and_elements(
                kwargs["output_names"],
                expected,
                default_element_name_tmpl="output_{}",
            )
            actual = _run(
                target,
                path,
                path.parent,
                {
                    key: value.numpy()
                    for key, value in zip(
                        kwargs["input_names"], samples, strict=True
                    )
                },
            )
            for key, value in zip(names, values, strict=True):
                np.testing.assert_allclose(
                    actual[key],
                    value.numpy(),
                    atol=1e-4,
                    rtol=1e-4,
                    err_msg=f"{name}, size={size}, step={step}, output={key}",
                )
            if name == "decoder":
                samples[1:] = [
                    torch.from_numpy(actual[key]) for key in names[1:]
                ]
                expected_inputs[1:] = values[1:]

    if frontend == Frontend.TORCH_EXPORT and name == "encoder":
        # The declared subsampling contract must reject a nonmultiple of four.
        with pytest.raises(T2NErrorInvalidArgument):
            validate_export_inputs(
                path,
                (torch.randn(128, 65), torch.tensor(60))
                if batch_one
                else (torch.randn(128, 65),),
            )
