import json
import logging as log
import shutil
import subprocess
import tempfile
import typing as T
from pathlib import Path

import ml_dtypes
import torch
from nnef_tools.interpreter.pytorch import NNEFModule
from nnef_tools.model import Graph as NGraph

from torch_to_nnef.exceptions import (
    T2NErrorKhronosInterpreterDiffValue,
    T2NErrorKhronosNNEFModuleLoad,
    T2NErrorNotImplemented,
)
from torch_to_nnef.inference_target.base import InferenceTarget
from torch_to_nnef.model_wrapper import UnfoldModelInfo
from torch_to_nnef.utils import SemanticVersion, cd

LOGGER = log.getLogger(__name__)


class KhronosNNEF(InferenceTarget):
    """Khronos Specification compliant NNEF asset build.

    in case of check_io=True
        we perform evaluation against nnef_tool nnef to pytorch converter.
        And access original and reloaded pytorch model provide same outputs

    """

    OFFICIAL_SUPPORTED_VERSIONS = [
        SemanticVersion.from_str(version)
        for version in [
            "1.0.5",
        ]
    ]

    @classmethod
    def latest(cls):
        return cls(cls.OFFICIAL_SUPPORTED_VERSIONS[0])

    def __init__(
        self, version: T.Union[SemanticVersion, str], check_io: bool = True
    ):
        super().__init__(version, check_io)

    def post_trace(self, nnef_graph, active_custom_extensions):
        """Reject storage types not defined by the Khronos specification."""
        if any(t.dtype == ml_dtypes.bfloat16 for t in nnef_graph.tensors):
            # pylint: disable-next=import-outside-toplevel
            from torch_to_nnef.inference_target.tract import BF16_MIN_VERSION

            raise T2NErrorNotImplemented(
                "Khronos NNEF does not support bfloat16 tensors; cast the "
                "model and inputs to float16/float32, or use TractNNEF "
                f"with tract >= {BF16_MIN_VERSION}"
            )

    def post_export(
        self,
        model_info: UnfoldModelInfo,
        nnef_graph: NGraph,
        exported_filepath: Path,
        debug_bundle_path: T.Optional[Path] = None,
    ):
        """Check io via the Torch interpreter of NNEF-Tools."""
        if self.check_io:
            with tempfile.TemporaryDirectory() as tmp:
                if exported_filepath.is_dir():
                    # A directory export (compression_level=None) is read
                    # as is: tar cannot extract it.
                    td = str(exported_filepath)
                else:
                    td = tmp
                    # reader decompression ill written in nnef-tools
                    # so uncompress here to avoid issue
                    with cd(td):
                        # Handle both plain .tar and .tgz archives.
                        path_str = str(exported_filepath)
                        gz = path_str.endswith((".tgz", ".tar.gz"))
                        cmd = ["tar", "-xzf" if gz else "-xf", path_str]
                        subprocess.check_output(cmd)
                try:
                    nnef_mod = NNEFModule(td)
                except (
                    AssertionError,
                    RuntimeError,
                    ValueError,
                    OSError,
                    TypeError,
                ) as exp:
                    self._maybe_dump_debug_bundle(
                        debug_bundle_path, td, exported_filepath
                    )
                    raise T2NErrorKhronosNNEFModuleLoad(
                        "unable to instanciate NNEFModule"
                    ) from exp
                try:
                    interpreter_outs = nnef_mod(*model_info.original_inputs)
                except (
                    AssertionError,
                    RuntimeError,
                    ValueError,
                    TypeError,
                ) as exp:
                    # The check ran and the interpreter rejected the graph:
                    # report it as a check failure, not as unverified.
                    self._maybe_dump_debug_bundle(
                        debug_bundle_path, td, exported_filepath
                    )
                    raise T2NErrorKhronosInterpreterDiffValue(
                        "NNEF interpreter failed to run the export"
                    ) from exp
                reference_outs = model_info.original_model(
                    *model_info.original_inputs
                )
                if not isinstance(reference_outs, tuple):
                    reference_outs = (reference_outs,)
                if len(reference_outs) != len(interpreter_outs):
                    self._maybe_dump_debug_bundle(
                        debug_bundle_path, td, exported_filepath
                    )
                    raise T2NErrorKhronosInterpreterDiffValue(
                        f"expected {len(reference_outs)} outputs, "
                        f"got {len(interpreter_outs)}"
                    )
                for idx, (ref, obs) in enumerate(
                    zip(reference_outs, interpreter_outs, strict=True)
                ):
                    try:
                        same = ref.shape == obs.shape and torch.allclose(
                            ref, obs, equal_nan=True
                        )
                    except (AttributeError, RuntimeError, TypeError) as exp:
                        self._maybe_dump_debug_bundle(
                            debug_bundle_path, td, exported_filepath
                        )
                        raise T2NErrorKhronosInterpreterDiffValue(
                            f"outputs[{idx}] cannot be compared: "
                            f"expected:{ref} but got: {obs}"
                        ) from exp
                    if not same:
                        self._maybe_dump_debug_bundle(
                            debug_bundle_path, td, exported_filepath
                        )
                        raise T2NErrorKhronosInterpreterDiffValue(
                            f"outputs[{idx}] is different "
                            f"expected:{ref} but got: {obs}"
                        )

    def _maybe_dump_debug_bundle(
        self,
        debug_bundle_path: T.Optional[Path],
        td: str,
        exported_filepath: Path,
    ):
        if not debug_bundle_path:
            return
        # The check error that follows must reach the caller: a bundle that
        # cannot be written is only logged.
        try:
            debug_bundle_path.mkdir(exist_ok=True, parents=True)
            target = debug_bundle_path / "nnef"
            metadata = debug_bundle_path / "engine.json"
            if target.exists() and not (
                metadata.is_file() and (target / "graph.nnef").is_file()
            ):
                LOGGER.warning("refusing to replace unrelated path: %s", target)
                return
            with metadata.open("w", encoding="utf8") as fh:
                json.dump(
                    {
                        "inference_target": str(self.__class__.__name__),
                        "inference_version": self.version.to_str(),
                    },
                    fh,
                )
            with tempfile.TemporaryDirectory(dir=debug_bundle_path) as tmp:
                fresh = Path(tmp) / "new"
                previous = Path(tmp) / "previous"
                shutil.copytree(td, fresh)
                if not exported_filepath.is_dir():
                    shutil.copy(exported_filepath, fresh)
                # Replace only the generated subtree. Keep the last complete
                # bundle available if preparing the new one fails.
                if target.exists():
                    target.rename(previous)
                try:
                    fresh.rename(target)
                except OSError:
                    if previous.exists():
                        previous.rename(target)
                    raise
        except OSError as exc:
            LOGGER.warning("could not write the debug bundle: %s", exc)
