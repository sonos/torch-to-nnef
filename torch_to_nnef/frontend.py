"""Capture frontends supported by the exporter."""

from enum import Enum


class Frontend(str, Enum):
    """Select graph capture while sharing the same IR and NNEF lowering."""

    JIT = "jit"
    TORCH_EXPORT = "torch_export"
