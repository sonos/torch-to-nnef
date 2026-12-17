"""Capture frontends supported by the exporter."""

import logging
from enum import Enum

LOGGER = logging.getLogger(__name__)


class Frontend(str, Enum):
    """Select graph capture while sharing the same IR and NNEF lowering."""

    AUTO = "auto"
    JIT = "jit"
    TORCH_EXPORT = "torch_export"


# the frontends that capture a graph themselves, which AUTO picks between
CAPTURE_FRONTENDS = (Frontend.JIT, Frontend.TORCH_EXPORT)


def resolve_frontend(
    frontend: Frontend, model, export_dynamic_shapes=None
) -> Frontend:
    """Pick the capture frontend that ``Frontend.AUTO`` stands for.

    torch.export when ``export_dynamic_shapes`` is given, as only it reads
    them. Otherwise JIT while this torch can trace with TorchScript, or when
    ``model`` is already a ``torch.jit.ScriptModule``, and torch.export on a
    torch whose TorchScript tracer is gone. An explicit frontend is kept.
    """
    if frontend != Frontend.AUTO:
        return frontend
    if export_dynamic_shapes is not None:
        return Frontend.TORCH_EXPORT
    # pylint: disable-next=import-outside-toplevel
    import torch

    # pylint: disable-next=import-outside-toplevel
    from torch_to_nnef.torch_graph.jit_utils import (
        is_script_module,
        jit_trace_available,
    )

    if jit_trace_available() or is_script_module(model):
        return Frontend.JIT
    LOGGER.warning(
        "torch %s has no TorchScript tracer: exporting with the experimental "
        "'torch_export' frontend, which does not yet support every model "
        "the 'jit' frontend does",
        torch.__version__,
    )
    return Frontend.TORCH_EXPORT
