"""Export-once driver with explicit contracts for fixed and generated replay."""

import json
import tarfile

import pytest
import torch
from torch import nn

from tests.test_export_frontend import run_cases
from torch_to_nnef import Frontend, validate_export_inputs
from torch_to_nnef.exceptions import T2NErrorInvalidArgument


class DynamicPrimitive(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def forward(self, x, other=None):
        if self.kind == "reshape":
            return x.reshape(x.shape[0], x.shape[1] * 4)
        if self.kind == "slice":
            return x[:, -2:, :]
        if self.kind == "split":
            return torch.split(x, [1, x.shape[1] - 1], dim=1)
        if self.kind == "broadcast":
            return x + other
        return x.sum(dim=1), x.sum(dim=2, keepdim=True)


def make_inputs(kind, batch, length, offset=0):
    x = torch.arange(batch * length * 4, dtype=torch.float32)
    x = x.reshape(batch, length, 4) / 8 + offset
    if kind == "broadcast":
        other = torch.arange(batch * 4, dtype=torch.float32).reshape(
            batch, 1, 4
        )
        return x, other + 2 * offset
    return (x,)


def check_replay(
    tmp_path, kind, frontend, target, sizes, bounds, offset=0, *, model=None
):
    minimum, maximum = bounds
    axes = {"input_0": {0: "B", 1: "S"}}
    batch = torch.export.Dim("B", min=0, max=4)
    length = torch.export.Dim("S", min=minimum, max=maximum)
    shapes = ({0: batch, 1: length},)
    if kind == "broadcast":
        axes["input_1"] = {0: "B"}
        shapes += ({0: batch},)
    cases = [
        make_inputs(kind, b, s, offset + index / 4)
        for index, (b, s) in enumerate(sizes)
    ]
    path = run_cases(
        tmp_path,
        DynamicPrimitive(kind) if model is None else model,
        cases,
        frontend=frontend,
        target=target,
        axes=axes if frontend == Frontend.JIT else None,
        shapes=shapes if frontend == Frontend.TORCH_EXPORT else None,
    )
    # Numerical replay must be accompanied by an explicit contract: AUTO
    # inference or accidental specialization cannot satisfy this check.
    if frontend == Frontend.TORCH_EXPORT:
        with tarfile.open(path) as archive:
            contract = json.load(archive.extractfile("export_contract.json"))
        for index, shape in enumerate(shapes):
            for axis in shape:
                assert isinstance(
                    contract["inputs"][index]["shape"][axis], dict
                )
        for b, s in ((5, minimum), (2, maximum + 1)):
            with pytest.raises(T2NErrorInvalidArgument):
                validate_export_inputs(path, make_inputs(kind, b, s))
        if minimum:
            with pytest.raises(T2NErrorInvalidArgument):
                validate_export_inputs(path, make_inputs(kind, 2, minimum - 1))
        if kind == "broadcast":
            x, _ = make_inputs(kind, 2, minimum)
            _, other = make_inputs(kind, 3, minimum)
            with pytest.raises(T2NErrorInvalidArgument):
                validate_export_inputs(path, (x, other))
    return path
