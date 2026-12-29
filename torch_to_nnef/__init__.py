"""Top-level package for torch_to_nnef."""

__author__ = """Julien Balian"""
__email__ = "julien.balian@sonos.com"
__version__ = "0.27.0"

from torch_to_nnef.export import (
    export_model_to_nnef,
    export_tensors_from_disk_to_nnef,
    export_tensors_to_nnef,
)
from torch_to_nnef.export_contract import validate_export_inputs
from torch_to_nnef.frontend import Frontend
from torch_to_nnef.inference_target import KhronosNNEF, TractNNEF
from torch_to_nnef.nnef_io.publication import OnCheckFailure
from torch_to_nnef.tensor.model_state import BufferRestore
from torch_to_nnef.torch_graph import harden_jit_for_export
from torch_to_nnef.utils import SemanticVersion

VERSION = SemanticVersion.from_str(__version__)

__all__ = [
    "BufferRestore",
    "Frontend",
    "OnCheckFailure",
    "export_model_to_nnef",
    "validate_export_inputs",
    "export_tensors_to_nnef",
    "export_tensors_from_disk_to_nnef",
    "harden_jit_for_export",
    "TractNNEF",
    "KhronosNNEF",
    "__author__",
    "__email__",
    "__version__",
    "VERSION",
]
