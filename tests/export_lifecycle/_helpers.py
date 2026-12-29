"""Helpers shared by the export lifecycle tests."""

import torch
from torch import nn

from torch_to_nnef import (
    TractNNEF,
    export_model_to_nnef,
)
from torch_to_nnef.exceptions import (
    T2NErrorIOPytorchTractNotISO,
)


def _fail(*args, **kwargs):
    raise RuntimeError("injected failure")


def _fail_check(*args, **kwargs):
    raise T2NErrorIOPytorchTractNotISO("injected check failure")


class _BuildsCacheOnce(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("cache", torch.zeros(0))
        self.ready = False

    def forward(self, x):
        if not self.ready:
            self.cache = torch.ones(4)
            self.ready = True
        return x + self.cache


def _export_linear(path, compression=None, model=None):
    return export_model_to_nnef(
        model if model is not None else nn.Linear(4, 3).eval(),
        torch.randn(2, 4),
        path,
        TractNNEF.latest(),
        compression_level=compression,
    )


class LateScale(nn.Module):
    def __init__(self, placeholder, fail=False):
        super().__init__()
        self.built = False
        self.fail = fail
        if placeholder:
            self.register_buffer("scale", None)

    def forward(self, x):
        if not self.built:
            self.register_buffer("scale", torch.ones(4))
            self.built = True
        if self.fail:
            _fail()
        return x * self.scale
