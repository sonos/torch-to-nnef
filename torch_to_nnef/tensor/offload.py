"""OffLoad Tensor.

Tensor subclass to work around memories limit on various devices
by offloading on disk or on a different 'memory' than final one.

It holds an internal memory storage (permanent) and a temporary
    instantiation at each operation accessing it on targeted device.

## HuggingFace 'accelerate' difference

This is different than HuggingFace 'accelerate' that would
spread once the layout of your network accross the different
devices available, but preventing to move data to other device afterward.

Indeed we use the torch "Tensor" API instead of the torch.device("meta")
allowing to hold more informations such as the final targeted device
(and other stuff).

This avoid us to have any need for the Hooking system done in accelerate,
and skip need to align data flow graph by pre&post casting.

In short it is transparent for end-user that can use those like read-only
device movable tensors (mutation support could be envisioned if needed).

"""

import atexit
import gc
import json
import logging
import os
import re
import shutil
import tempfile
import typing as T
import uuid
import warnings
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from itertools import count
from pathlib import Path

import torch
from torch import nn
from torch._tensor import _convert
from torch.jit import TracerWarning
from torch.overrides import get_default_nowrap_functions

from torch_to_nnef.exceptions import T2NErrorMisuse
from torch_to_nnef.tensor.opaque import (
    OpaqueTensor,
    SupportsOffloadState,
    resolve_offload_state,
)
from torch_to_nnef.tensor.updater import ModTensorUpdater
from torch_to_nnef.utils import (
    select_ctx_disable_torch_fn,
    torch_safe_load,
    torch_version,
)

AUTO_DEVICE_MAP_KEY = "t2n_auto"
ON_DISK_DEVICE_MAP_KEY = "t2n_offload_disk"

MODEL_NAME = "pytorch_model"
WEIGHTS_NAME = f"{MODEL_NAME}.bin"
SAFE_MODEL_NAME = "model"
SAFE_WEIGHTS_NAME = f"{SAFE_MODEL_NAME}.safetensors"


TDEVICE = T.Union[int, str, torch.device]


def new_offload_dir(
    parent: T.Optional[Path] = None, prefix: str = "t2n_offload_"
) -> Path:
    """Create a fresh offload directory, removed when the process exits.

    Offloaded payloads are unlinked when their tensor is collected, but
    tensors still alive at interpreter shutdown are not always collected,
    so their files and the directory itself would otherwise stay behind.

    Args:
        parent: directory to create it in (created if missing), for example
            a disk with room for the offloaded weights. Defaults to the
            system temporary directory.
        prefix: name prefix of the created directory.
    """
    if parent is not None:
        # absolute, so payload paths and the exit cleanup survive a chdir
        parent = Path(parent).resolve()
        parent.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


LOGGER = logging.getLogger(__name__)


class _WeightConverterLike(T.Protocol):
    source_patterns: T.Sequence[str]
    target_patterns: T.Sequence[str]

    def rename_source_key(
        self, source_key: str
    ) -> T.Tuple[str, T.Optional[str]]:
        """Rename a checkpoint source key to a target model key."""

    def add_tensor(
        self,
        target_key: str,
        source_key: str,
        source_pattern: str,
        tensor: torch.Tensor,
    ) -> None:
        """Collect one source tensor for later conversion."""

    def convert(self, layer_name: str, **kwargs) -> T.Mapping[str, T.Any]:
        """Convert collected tensors to one or more target tensors."""


class _MatchedWeightConverter(T.NamedTuple):
    renamed_key: str
    converter: T.Optional[_WeightConverterLike]
    source_pattern: T.Optional[str]


def _dot_natural_key(key: str):
    return [
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", key)
    ]


def _is_pure_renaming(converter: _WeightConverterLike) -> bool:
    """Whether ``converter`` only renames keys (a ``WeightRenaming``).

    transformers applies these renames to every checkpoint key before
    matching converters and never calls their ``convert``. Recognized by
    class name so this module does not import transformers.
    """
    return any(
        cls.__name__ == "WeightRenaming" for cls in type(converter).__mro__
    )


class _WeightConversionCollector:
    def __init__(
        self,
        *,
        model: nn.Module,
        model_keys: T.Set[str],
        checkpoint_files: T.Sequence[Path],
        checkpoint_key_to_file: T.Optional[T.Mapping[str, str]],
        weight_converters: T.Sequence[_WeightConverterLike],
        hf_quantizer: T.Optional[T.Any],
        unexpected_keys: T.Set[str],
        set_param: T.Callable[[str, torch.Tensor], None],
    ):
        self.model = model
        self.model_keys = model_keys
        self.renamings = [c for c in weight_converters if _is_pure_renaming(c)]
        self.weight_converters = [
            c for c in weight_converters if not _is_pure_renaming(c)
        ]
        self.hf_quantizer = hf_quantizer
        self.unexpected_keys = unexpected_keys
        self.set_param = set_param
        self.converted_params_to_load: T.Dict[
            str, T.List[T.Tuple[int, str, str, T.Any]]
        ] = {}
        self.converted_templates: T.Dict[str, _WeightConverterLike] = {}
        self.unsupported_same_key_conversions: T.Dict[
            str, T.Tuple[str, str]
        ] = {}
        self.base_model_prefix = getattr(model, "base_model_prefix", None)
        all_checkpoint_keys = self._all_checkpoint_keys(
            checkpoint_files, checkpoint_key_to_file
        )
        if self.weight_converters and all_checkpoint_keys is None:
            raise T2NErrorMisuse(
                "weight_converters require an indexed checkpoint or "
                "safetensors files so source tensors can be grouped before "
                "conversion"
            )
        self.checkpoint_key_rank = {}
        self.converted_expected_counts: T.Optional[T.Dict[str, "Counter"]] = (
            None
        )
        if all_checkpoint_keys is not None:
            all_checkpoint_keys = [
                self.apply_renamings(key) for key in all_checkpoint_keys
            ]
            self.checkpoint_key_rank = {
                key: rank for rank, key in enumerate(all_checkpoint_keys)
            }
            self.converted_expected_counts = {}
            converted_source_keys: T.Dict[str, T.List[T.Tuple[str, T.Any]]] = {}
            for key in all_checkpoint_keys:
                match = self.rename_source_key(key)
                if (
                    match.source_pattern is None
                    or match.converter is None
                    or match.renamed_key not in self.model_keys
                ):
                    continue
                self.converted_expected_counts.setdefault(
                    match.renamed_key, Counter()
                )[match.source_pattern] += 1
                converted_source_keys.setdefault(match.renamed_key, []).append(
                    (key, match.converter)
                )
            self.convertible_keys = {
                renamed_key
                for renamed_key, matches in converted_source_keys.items()
                if self._has_conversion_evidence(
                    renamed_key, [source_key for source_key, _ in matches]
                )
            }
            self.unsupported_same_key_conversions = {
                renamed_key: (source_key, converter.__class__.__name__)
                for renamed_key, matches in converted_source_keys.items()
                if renamed_key not in self.convertible_keys
                for source_key, converter in matches
                if self._is_ambiguous_same_key_conversion(
                    renamed_key, source_key, converter
                )
            }
        else:
            self.convertible_keys = set()
        self.fallback_rank = count(len(self.checkpoint_key_rank))

    @staticmethod
    def checkpoint_file_keys(checkpoint_file):
        if not checkpoint_file.name.endswith(".safetensors"):
            return None
        # pylint: disable-next=import-outside-toplevel
        import safetensors

        with safetensors.safe_open(checkpoint_file, framework="pt") as f:
            return list(f.keys())

    def _all_checkpoint_keys(self, checkpoint_files, checkpoint_key_to_file):
        if not self.weight_converters:
            return None
        if checkpoint_key_to_file is not None:
            return sorted(checkpoint_key_to_file.keys(), key=_dot_natural_key)
        if not all(
            file.name.endswith(".safetensors") for file in checkpoint_files
        ):
            return None
        keys = []
        for checkpoint_file in checkpoint_files:
            file_keys = self.checkpoint_file_keys(checkpoint_file)
            if file_keys is None:
                return None
            keys.extend(file_keys)
        return sorted(keys, key=_dot_natural_key)

    def apply_renamings(self, source_key):
        """Apply every pure renaming to a checkpoint key, in order."""
        for renaming in self.renamings:
            source_key, _ = renaming.rename_source_key(source_key)
        return source_key

    def rename_source_key(self, source_key):
        renamed_key = source_key
        converter = None
        source_pattern = None
        for candidate in self.weight_converters:
            renamed_key, source_pattern = candidate.rename_source_key(
                renamed_key
            )
            if source_pattern is not None:
                converter = candidate
                break
        if self.base_model_prefix:
            prefix = f"{self.base_model_prefix}."
            if renamed_key.startswith(prefix):
                unprefixed = renamed_key[len(prefix) :]
                if unprefixed in self.model_keys:
                    renamed_key = unprefixed
            else:
                prefixed = f"{self.base_model_prefix}.{renamed_key}"
                if prefixed in self.model_keys:
                    renamed_key = prefixed
        return _MatchedWeightConverter(renamed_key, converter, source_pattern)

    def normalize_model_key(self, source_key):
        if not self.base_model_prefix:
            return source_key
        prefix = f"{self.base_model_prefix}."
        if source_key.startswith(prefix):
            unprefixed = source_key[len(prefix) :]
            if unprefixed in self.model_keys:
                return unprefixed
        else:
            prefixed = f"{self.base_model_prefix}.{source_key}"
            if prefixed in self.model_keys:
                return prefixed
        return source_key

    def _has_conversion_evidence(self, renamed_key, source_keys):
        """Whether this target is structurally a conversion.

        This keeps broad patterns such as ``weight`` from capturing ordinary
        dense weights, without keeping per-quantizer allow/deny lists.
        """
        expected_counts = self.converted_expected_counts[renamed_key]
        return (
            len(expected_counts) > 1
            or len(source_keys) > 1
            or any(
                self.normalize_model_key(key) != renamed_key
                for key in source_keys
            )
        )

    def _is_ambiguous_same_key_conversion(
        self, renamed_key, source_key, converter
    ):
        """Whether direct-loading would silently bypass a matched converter."""
        return (
            len(converter.source_patterns) == 1
            and len(converter.target_patterns) == 1
            and self.normalize_model_key(source_key) == renamed_key
        )

    def rank_for_key(self, key):
        if key in self.checkpoint_key_rank:
            return self.checkpoint_key_rank[key]
        return next(self.fallback_rank)

    def converter_inputs_complete(self, renamed_key):
        entries = self.converted_params_to_load[renamed_key]
        template = self.converted_templates[renamed_key]
        collected_counts = Counter(entry[2] for entry in entries)
        expected_counts = (
            self.converted_expected_counts.get(renamed_key)
            if self.converted_expected_counts is not None
            else None
        )
        expected_patterns = (
            expected_counts.keys()
            if expected_counts is not None
            else template.source_patterns
        )
        for source_pattern in expected_patterns:
            expected = (
                expected_counts.get(source_pattern, 0) if expected_counts else 1
            )
            if expected <= 0 or collected_counts[source_pattern] < expected:
                return False
        return True

    def convert_collected_param(self, renamed_key):
        entries = self.converted_params_to_load.pop(renamed_key)
        template = self.converted_templates.pop(renamed_key)
        converter = deepcopy(template)
        for _rank, param_name, source_pattern, param in sorted(
            entries,
            key=lambda entry: (
                entry[0],
                _dot_natural_key(entry[1]),
                entry[2],
            ),
        ):
            converter.add_tensor(
                renamed_key,
                param_name,
                source_pattern,
                param,
            )
        try:
            converted_tensors = converter.convert(
                renamed_key,
                model=self.model,
                config=getattr(self.model, "config", None),
                hf_quantizer=self.hf_quantizer,
            )
            # Transformers 5.0 returned (tensors, conversion_errors).
            # Later versions return the tensor mapping directly.
            if isinstance(converted_tensors, tuple):
                converted_tensors, conversion_errors = converted_tensors
                if conversion_errors:
                    raise T2NErrorMisuse(str(conversion_errors))
        except Exception as exc:
            raise T2NErrorMisuse(
                f"failed to convert checkpoint tensors for '{renamed_key}': "
                f"{exc}"
            ) from exc
        for target_name, param in converted_tensors.items():
            param = param[0] if isinstance(param, list) else param
            self.set_param(target_name, param)
        del converted_tensors
        gc.collect()

    def collect(self, param_name, param):
        match = self.rename_source_key(param_name)
        if match.source_pattern is None or match.converter is None:
            return False

        if match.renamed_key in self.model_keys:
            if match.renamed_key not in self.convertible_keys:
                if match.renamed_key in self.unsupported_same_key_conversions:
                    source_key, converter_name = (
                        self.unsupported_same_key_conversions[match.renamed_key]
                    )
                    raise T2NErrorMisuse(
                        "unsupported weight converter for custom offload "
                        f"dispatch: '{converter_name}' maps '{source_key}' to "
                        f"the same model key '{match.renamed_key}' without "
                        "checkpoint-level structural evidence. Use the "
                        "standard transformers loader for this quantizer, or "
                        "provide a checkpoint whose converted tensors are "
                        "structurally distinguishable."
                    )
                return False
            self.converted_templates.setdefault(
                match.renamed_key, match.converter
            )
            self.converted_params_to_load.setdefault(
                match.renamed_key, []
            ).append(
                (
                    self.rank_for_key(param_name),
                    param_name,
                    match.source_pattern,
                    param,
                )
            )
            if self.converter_inputs_complete(match.renamed_key):
                self.convert_collected_param(match.renamed_key)
            return True

        for target_pattern in match.converter.target_patterns:
            self.unexpected_keys.add(
                match.renamed_key.replace(
                    match.converter.target_patterns[0], target_pattern
                )
            )
        return True

    def finish(self):
        if not self.converted_params_to_load:
            return
        details = {}
        for renamed_key, entries in self.converted_params_to_load.items():
            template = self.converted_templates[renamed_key]
            collected_counts = Counter(entry[2] for entry in entries)
            expected_counts = (
                self.converted_expected_counts.get(renamed_key)
                if self.converted_expected_counts is not None
                else None
            )
            expected_patterns = (
                expected_counts.keys()
                if expected_counts is not None
                else template.source_patterns
            )
            missing = [
                source_pattern
                for source_pattern in expected_patterns
                if collected_counts[source_pattern] == 0
            ]
            details[renamed_key] = missing or list(expected_patterns)
        raise T2NErrorMisuse(
            f"incomplete checkpoint tensors for weight conversion: {details}"
        )


class OffloadedTensor(OpaqueTensor):
    """Tensor subclass that maintains data on disk.

    It hold an virtual internal memory storage (permanent)
    and a temporary instantiation at each operation accessing it
    on targeted device.

    Warning:
        we recommend to version of PyTorch > 1.12 for best compatibility.
    """

    @staticmethod
    def __new__(
        cls,
        elem,
        device,
        *args,
        offload_dir: Path,
        **kwargs,
    ):
        if torch_version() < "1.12.0":
            warnings.warn(
                "OffloadedTensor expect PyTorch aten ops support 'meta' "
                "device tensors (which is very limited before 1.12)",
                stacklevel=2,
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=TracerWarning)
            mk_sub_kwargs = {}
            if torch_version() >= "1.13.0":
                mk_sub_kwargs = {
                    "dispatch_device": True,
                    "device_for_backend_keys": device,
                }
            self = torch.Tensor._make_subclass(
                cls, elem, elem.requires_grad, **mk_sub_kwargs
            )
        if torch_version() >= "2.4.0":
            torch._C._set_warn_deprecated_on_mutable_data_ptr(self)
        assert elem.device.type == "meta", elem.device.type
        device = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        # normalize device.
        if device.type in ["cuda", "xpu"]:
            # pylint: disable-next=import-outside-toplevel
            from torch._subclasses.fake_tensor import init_gpu_context

            init_gpu_context(device)
        devs = []
        if torch_version() > "2.4.0":
            devs = [torch._C._get_privateuse1_backend_name()]
        if (
            device.type
            in [
                "cuda",
                "hpu",
                "xpu",
                "mps",
            ]
            + devs
            and device.index is None
        ):
            if (
                device.type != "mps"
                and getattr(torch, device.type).is_initialized()
            ):
                device = torch.device(
                    f"{device.type}:"
                    f"{getattr(torch, device.type).current_device()}"
                )
            else:
                device = torch.device(f"{device.type}:0")
        self.target_device = device
        return self

    def __init__(
        self,
        elem,
        device,
        offload_dir: Path,
        name: str,
        offloaded_tensor_type: T.Type[torch.Tensor],
        force_gc_collect: bool = False,
        storage_id: T.Optional[str] = None,
    ):
        super().__init__()
        self.elem = elem
        self.target_device = torch.device(device)
        self._name = name
        self.offload_dir = offload_dir
        self.offloaded_tensor_type = offloaded_tensor_type
        self.force_gc_collect = force_gc_collect
        self._storage_id = storage_id

    @property
    def is_meta(self) -> bool:
        """Whether the tensor is on the meta device.

        Always False as the tensor is (off|re)loaded from disk.
        """
        return False

    @property
    def dtype(self) -> torch.dtype:
        return self.elem.dtype

    @property
    def shape(self) -> torch.Size:
        return self.elem.shape

    def __hash__(self):
        """Hash based on name, shape and dtype.

        This is required torch.Tensor are often items of
        sets and dicts that use hash (even in torch).

        """
        return hash((self._name, self.elem.shape, self.elem.dtype))

    def numel(self) -> int:
        return self.elem.numel()

    @property
    def device(self) -> torch.device:
        return self.target_device

    @property
    def offload_path(self):
        return self._offload_path(
            self.offload_dir,
            self._name,
            self.elem.dtype,
            storage_id=self._storage_id,
        )

    @staticmethod
    def _offload_path(
        offload_dir: Path,
        name: str,
        dtype: torch.dtype,
        storage_id: T.Optional[str] = None,
    ) -> Path:
        suffix = f"_{storage_id}" if storage_id is not None else ""
        return offload_dir / f"{name}_{dtype}{suffix}.pt"

    @classmethod
    def from_original_tensor(
        cls,
        tensor: torch.Tensor,
        name: str,
        offload_dir: T.Optional[Path] = None,
        suffix_log_msg: str = "",
    ):
        """Take a torch.Tensor or OpaqueTensor and offload it to disk.

        Args:
            tensor:
                the torch.Tensor or torch_to_nnef.tensor.OpaqueTensor
                to dump on disk
            name:
                the name of the tensor that will be used to create
                the filename store on disk
            offload_dir:
                The directory where this file will be stored (temporarly)
            suffix_log_msg:
                Added message log suffix for context
        """
        if offload_dir is None:
            if not hasattr(cls, "tmp_basedir"):
                cls.tmp_basedir = new_offload_dir(prefix="t2n_offload_disk")
            offload_dir = cls.tmp_basedir
        # A logical tensor name is not a storage identity: independent model or
        # calibration runs routinely reuse names in the same temporary
        # directory.  Keep their payload paths distinct so destruction of an
        # older object cannot unlink (or overwrite) a newer object's data.
        storage_id = uuid.uuid4().hex
        cls._save(tensor, offload_dir, name, storage_id=storage_id)
        off_tensor = cls(
            torch.zeros(tensor.shape, dtype=tensor.dtype, device="meta"),
            tensor.device,
            offload_dir=offload_dir,
            name=name,
            offloaded_tensor_type=type(tensor),
            storage_id=storage_id,
        )
        LOGGER.info(
            "Offloaded param (kept on-disk): '%s' %s", name, suffix_log_msg
        )
        return off_tensor

    def to(self, *args, **kwargs):
        """Change the target device when reloaded in memory.

        Accepts every ``Tensor.to`` signature (positional or keyword device
        and dtype, or another tensor) by parsing them as torch does.
        """
        # Module.to's parser deliberately rejects Tensor.to's copy flag.
        # Remove it from the selected overload before parsing the rest.
        copy_index = (
            2
            if args and isinstance(args[0], (torch.dtype, torch.Tensor))
            else 3
        )
        if len(args) > copy_index:
            if "copy" in kwargs:
                raise TypeError("to() got multiple values for argument 'copy'")
            copy_requested = args[copy_index]
            args = args[:copy_index] + args[copy_index + 1 :]
        else:
            copy_requested = kwargs.pop("copy", False)
        if not isinstance(copy_requested, bool):
            raise TypeError("to() argument 'copy' must be bool")
        device, dtype, *_ = torch._C._nn._parse_to(*args, **kwargs)
        if copy_requested:
            # A distinct storage identity keeps casts/deletion of the copy
            # from modifying or unlinking the source payload.
            # Import locally to keep the offload/residency modules acyclic.
            from torch_to_nnef.tensor.residency import (  # pylint: disable=import-outside-toplevel
                active_tensor_residency,
            )

            residency = active_tensor_residency()
            if residency is not None:
                # The scope device need not match the actual cached entry.
                # Ask the pool for current values, including unflushed writes.
                values = residency[0].read_for_copy(self)
            else:
                values = self._reload_unmanaged(device="cpu")
            values = values.to(device="cpu", dtype=dtype)
            copied = self.from_original_tensor(
                values, self._name, offload_dir=self.offload_dir
            )
            copied.force_gc_collect = self.force_gc_collect
            copied.target_device = (
                device if device is not None else self.target_device
            )
            return copied
        if dtype is not None and dtype != self.elem.dtype:
            tensor = self.reload().to(dtype)
            self._save(
                tensor,
                self.offload_dir,
                self._name,
                storage_id=self._storage_id,
            )
            self.offload_path.unlink()
            self.elem = self.elem.to(dtype)
            self.__dict__["dtype"] = dtype
            LOGGER.info("[casted to %s] offload tensor '%s'", dtype, self._name)
        if device is not None:
            self.target_device = device
        return self

    @property
    def data(self):
        return self

    @data.setter
    def data(self, new_data):
        """Update offloaded tensor by new 'new_data' tensor.

        Observed usage in 'transformers' package when calling:
        - 'resize_token_embeddings' (
          changing the shape of the embedding,
          may cast dtype to bfloat16 in some case
        )

        Args:
            new_data:
                The tensor that will replace it on disk
                assertion are made to ensure same shape, dtype
                as prior
        """
        self.update_values(new_data, strict_shape=False, strict_dtype=False)
        return self

    def set_(self, source: torch.Tensor, *args, **kwargs):
        """Implement tensor-style storage replacement for offloaded payloads.

        ``OffloadedTensor`` uses a meta tensor as its in-memory shell, so
        PyTorch's native ``Tensor.set_`` cannot replace its storage with a CPU
        tensor. Route the common ``param.set_(new_tensor)`` form through the
        offload store instead. This is important for quantizers that update a
        weight in-place before replacing it with a QTensor.
        """
        if args or kwargs:
            raise T2NErrorMisuse(
                "OffloadedTensor.set_ only supports set_(tensor)"
            )
        if not isinstance(source, torch.Tensor):
            raise T2NErrorMisuse(
                "OffloadedTensor.set_ expects a tensor source, "
                f"got {type(source)}"
            )
        self.update_values(source, strict_shape=False, strict_dtype=False)
        return self

    @staticmethod
    def _unwrap_offloaded_value(values: torch.Tensor) -> torch.Tensor:
        while isinstance(values, OffloadedTensor):
            values = values.reload()
        return values

    def update_values(
        self,
        values: torch.Tensor,
        strict_shape: bool = True,
        strict_dtype: bool = True,
    ):
        """Replace offloaded tensor by new 'values' tensor.

        Args:
            values:
                The tensor that will replace it on disk
                assertion are made to ensure same shape, dtype
                as prior
            strict_shape:
                if True (default) the shape of the new tensor
                must be the same as the prior one
            strict_dtype:
                if True (default) the dtype of the new tensor
                must be the same as the prior one
        """
        values = self._unwrap_offloaded_value(values)
        old_offload_path = self.offload_path
        if strict_shape:
            assert self.elem.shape == values.shape
        if strict_dtype:
            assert self.elem.dtype == values.dtype, (
                self.elem.dtype,
                values.dtype,
            )
            assert self._offload_path(
                self.offload_dir,
                self._name,
                values.dtype,
                storage_id=self._storage_id,
            ).exists()
        # update elem accordingly to new shape/dtype
        if (not strict_dtype and self.elem.dtype != values.dtype) or (
            not strict_shape and self.elem.shape != values.shape
        ):
            # we need to remove the prior file
            self.elem = torch.zeros(
                values.shape, dtype=values.dtype, device="meta"
            )

        self.offloaded_tensor_type = type(values)
        OffloadedTensor._save(
            values,
            self.offload_dir,
            self._name,
            storage_id=self._storage_id,
        )
        if old_offload_path != self.offload_path and old_offload_path.exists():
            old_offload_path.unlink()
        LOGGER.debug("updated values: '%s'", self._name)

    @classmethod
    def _save(cls, tensor, offload_dir, name, storage_id=None):
        dtype = tensor.dtype
        # Compact state is only reloadable through the OpaqueTensor branch of
        # reload(); gate the save on the same condition so a non-opaque
        # SupportsOffloadState is pickled plainly instead of being written as a
        # compact dict that reload() could not rebuild.
        if isinstance(tensor, OpaqueTensor) and isinstance(
            tensor, SupportsOffloadState
        ):
            tensor = tensor.to_offload_state()
        return torch.save(
            tensor,
            cls._offload_path(
                offload_dir,
                name,
                dtype,
                storage_id=storage_id,
            ),
        )

    def reload(self, device: T.Optional[TDEVICE] = None):
        """Reload the stored value on ``device``.

        The optional override does not change the tensor's configured target
        device. This lets a residency manager stage the same payload on a
        worker-selected device without mutating shared tensor state.
        """
        # Import locally to keep the offload/residency modules acyclic.
        from torch_to_nnef.tensor.residency import (  # pylint: disable=import-outside-toplevel
            active_tensor_residency,
        )

        active_residency = active_tensor_residency()
        if active_residency is not None:
            residency_pool, scope_device = active_residency
            target_device = (
                torch.device(device)
                if device is not None
                else scope_device or self.target_device
            )
            return residency_pool.resolve(self, device=target_device)
        return self._reload_unmanaged(device=device)

    def _reload_unmanaged(
        self, device: T.Optional[TDEVICE] = None
    ) -> torch.Tensor:
        """Reload without consulting the active residency scope."""
        if LOGGER.isEnabledFor(logging.DEBUG):
            nbytes = self.numel() * self.dtype.itemsize
            LOGGER.debug(
                "reload %.2f MiB for %s",
                nbytes / (1 << 20),
                self._name,
            )
        target_device = (
            self.target_device if device is None else torch.device(device)
        )
        if issubclass(self.offloaded_tensor_type, OpaqueTensor):
            load_kwargs = {}
            if torch_version() >= "1.13.0":
                load_kwargs["weights_only"] = False
            loaded = torch.load(self.offload_path, **load_kwargs)
            state_cls = resolve_offload_state(loaded)
            if state_cls is not None:
                return state_cls.from_offload_state(
                    loaded, target_device=target_device
                )
            return loaded.to(target_device)
        return torch_safe_load(self.offload_path).to(target_device)

    def write_qtensor_in_file(
        self,
        dirpath: T.Union[str, Path],
        label: str,
        inference_target=None,
    ) -> bool:
        if not issubclass(self.offloaded_tensor_type, OpaqueTensor):
            return False
        load_kwargs = {}
        if torch_version() >= "1.13.0":
            load_kwargs["weights_only"] = False
        loaded = torch.load(
            self.offload_path, map_location="cpu", **load_kwargs
        )
        state_cls = resolve_offload_state(loaded)
        if state_cls is None:
            return False
        state_cls.write_offload_state_in_file(
            loaded, dirpath, label, inference_target=inference_target
        )
        return True

    def _to_base_tensor(self) -> torch.Tensor:
        return self.reload()

    def __repr__(self, *, tensor_contents=None):
        return (
            f"<OffloadedTensor name='{self._name}', "
            f"device='{self.target_device}', "
            f"offload_dir='{self.offload_dir}', "
            f"offloaded_tensor_type='{self.offloaded_tensor_type.__name__}' >"
        )

    def __del__(self):
        """Remove parameter from disk."""
        if self.offload_path.exists():
            self.offload_path.unlink()

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        """Custom __torch_function__.

        This __torch_function__ implementation wraps subclasses such that
        methods called on subclasses return a subclass instance instead of
        a ``torch.Tensor`` instance.
        we modify it so it's always reference torch.Tensor.
        """
        if kwargs is None:
            kwargs = {}

        with select_ctx_disable_torch_fn():
            skip_expansion = func in get_default_nowrap_functions().union(
                {cls.__repr__}
            ) or any(
                _ in str(func)
                for _ in ["'__get__'", "'__set__'", "Tensor.__reduce_ex__"]
            )
            if not skip_expansion:
                new_args = []
                for a in args:
                    while isinstance(a, OpaqueTensor):
                        a = a.to_base_tensor()
                    new_args.append(a)
                args = new_args
                new_kwargs = {}
                for k, v in kwargs.items():
                    while isinstance(v, OpaqueTensor):
                        v = v.to_base_tensor()
                    new_kwargs[k] = v
                kwargs = new_kwargs
            ret = func(*args, **kwargs)
            if isinstance(args[0], OpaqueTensor) and args[0].force_gc_collect:
                gc.collect()
            if skip_expansion:
                return ret
            # important modification
            # do not propagate this qtype
            return _convert(ret, torch.Tensor)


def safe_load_file(
    filename: T.Union[str, os.PathLike],
    device: TDEVICE = "cpu",
    offload_dir: T.Optional[Path] = None,
    apply_offload: bool = False,
) -> T.Dict[str, torch.Tensor]:
    """Loads a safetensors file into torch format.

    Args:
        filename (`str`, or `os.PathLike`):
            The name of the file which contains the tensors
        device (`Union[str, int]`, *optional*, defaults to `cpu`):
            The device where the tensors need to be located after load.
            available options are all regular torch device locations.
        offload_dir: Path
            location where tensor with device disk will be offloaded
        apply_offload:
            if offload is applyied or left to cpu

    Returns:
        `Dict[str, torch.Tensor]`: dictionary that contains name as key,
        value as `torch.Tensor`

    Example:
    ```python
    from safetensors.torch import load_file

    file_path = "./my_folder/bert.safetensors"
    loaded = load_file(file_path)
    ```
    """
    # pylint: disable-next=import-outside-toplevel
    import safetensors

    result = {}

    with safetensors.safe_open(
        filename, framework="pt", device=maybe_extract_target_device(device)
    ) as f:
        for k in f.keys():  # noqa: SIM118
            v = f.get_tensor(k)
            if apply_offload:
                v = maybe_load_offload_tensor(v, device, k, offload_dir)
            result[k] = v
    return result


def maybe_extract_target_device(device: TDEVICE) -> TDEVICE:
    if isinstance(device, str):
        real_device = device.split("_")[-1]
        if "disk" in real_device:
            real_device = "cpu"
        return real_device
    return device


def maybe_load_offload_tensor(
    value: torch.Tensor,
    device: TDEVICE,
    original_tensor_name: str,
    offload_dir: T.Optional[Path],
) -> torch.Tensor:
    if (
        isinstance(device, str)
        and device.startswith("disk")
        and not isinstance(value, OffloadedTensor)
    ):
        offloaded_value = OffloadedTensor.from_original_tensor(
            value, original_tensor_name, offload_dir
        ).to(maybe_extract_target_device(device))
        return offloaded_value
    return value


def load_state_dict(
    checkpoint_file,
    device_map=None,
    offload_dir: T.Optional[Path] = None,
    apply_offload: bool = False,
):
    """Load a checkpoint from a given file.

    If the checkpoint is in the safetensors format and a device map is passed,
    the weights can be fast-loaded directly on the GPU.

    Args:
        checkpoint_file (`str`): The path to the checkpoint to load.
        device_map (`Dict[str, Union[int, str, torch.device]]`, *optional*):
            A map that specifies where each submodule should go.
            It doesn't need to be refined to each parameter/buffer
            name, once a given module name is inside, every submodule of
            it will be sent to the same device.
        offload_dir: Path *optional*
            Offload directory to store tensors
        apply_offload: bool
            if activated it will offload each loaded tensor as soon as possible
            (we disable it in most case to allow set_module_tensor_to_device
            dtype casting in memory directly)
    """
    if not checkpoint_file.name.endswith(".safetensors"):
        return torch_safe_load(
            checkpoint_file, map_location=torch.device("cpu")
        )
    # pylint: disable-next=import-outside-toplevel
    import safetensors

    with safetensors.safe_open(checkpoint_file, framework="pt") as f:
        metadata = f.metadata()
        weight_names = f.keys()

    if metadata is None:
        LOGGER.warning(
            "The safetensors archive passed at %s does not contain metadata. "
            "Make sure to save your model with the `save_pretrained` method. "
            "Defaulting to 'pt' metadata.",
            checkpoint_file,
            stacklevel=2,
        )
        metadata = {"format": "pt"}

    if metadata.get("format") not in ["pt", "tf", "flax"]:
        raise T2NErrorMisuse(
            f"The safetensors archive passed at {checkpoint_file} does not "
            "contain the valid metadata. "
            "Make sure you save your model with the `save_pretrained` method."
        )
    if metadata["format"] != "pt":
        raise T2NErrorMisuse(
            f"The checkpoint passed was saved with {metadata['format']}, "
            "we need a the pt format."
        )
    if device_map is None:
        return safe_load_file(
            checkpoint_file,
            offload_dir=offload_dir,
            apply_offload=apply_offload,
        )

    # if we only have one device we can load everything directly
    if len(set(device_map.values())) == 1:
        device = list(device_map.values())[0]
        target_device = device

        return safe_load_file(
            checkpoint_file,
            device=target_device,
            offload_dir=offload_dir,
            apply_offload=apply_offload,
        )

    devices = list(set(device_map.values()) - {"disk"})
    # cpu device should always exist as fallback option
    if "cpu" not in devices:
        devices.append("cpu")

    # For each device, get the weights that go there
    device_weights: T.Dict[str, T.List[str]] = {
        device: [] for device in devices
    }
    for module_name, device in device_map.items():
        if device in devices:
            device_weights[device].extend(
                [
                    k
                    for k in weight_names
                    if k == module_name or k.startswith(module_name + ".")
                ]
            )

    # all weights that haven't defined a device should be loaded on CPU
    device_weights["cpu"].extend(
        [k for k in weight_names if k not in sum(device_weights.values(), [])]
    )
    tensors = {}
    for device in devices:
        target_device = device
        with safetensors.safe_open(
            checkpoint_file, framework="pt", device=target_device
        ) as f:
            for key in device_weights[device]:
                v = f.get_tensor(key)
                if apply_offload:
                    v = maybe_load_offload_tensor(
                        v,
                        device,
                        key,
                        offload_dir=offload_dir,
                    )
                tensors[key] = v

    return tensors


# pylint: disable-next=too-many-branches,too-many-statements
def t2n_load_checkpoint_and_dispatch(
    model: nn.Module,
    checkpoint: Path,
    device_map: T.Optional[
        T.Union[str, T.Dict[str, T.Union[str, int, torch.device]]]
    ],
    offload_dir: Path,
    strict: bool = False,
    offload_at_load_state_dict: bool = False,
    weight_converters: T.Optional[T.Sequence[_WeightConverterLike]] = None,
    hf_quantizer: T.Optional[T.Any] = None,
):
    """Allow to offload as soon as possible.

    This may be beneficial in some rare case where
    partitioned safetensors file are too big for RAM
    else it's better to offload after
    dtype cast in set_module_tensor_to_device.

    Args:
        model: Model skeleton to populate.
        checkpoint: Checkpoint file, checkpoint index, or checkpoint directory.
        device_map: Device placement map, ``t2n_auto``, ``t2n_offload_disk``,
            or ``None`` to use ``load_state_dict`` directly.
        offload_dir: Directory used to store disk-offloaded tensors.
        strict: Whether to enforce strict checkpoint/model key matching.
        offload_at_load_state_dict: Whether each tensor should be offloaded as
            soon as it is read from the checkpoint.
        weight_converters: Optional Hugging Face load-time weight converters to
            apply while dispatching. The custom offload path supports
            converters whose checkpoint tensors are structurally
            distinguishable from their dense target, such as multiple source
            tensors or renamed packed tensors for one model key. Single-source
            converters that map a source key to the same model key are rejected
            instead of silently direct-loading serialized quantized data.
        hf_quantizer: Optional Hugging Face quantizer passed through to
            converter operations.

    """
    if isinstance(device_map, str):
        if device_map == AUTO_DEVICE_MAP_KEY:
            # pylint: disable-next=import-outside-toplevel
            import accelerate

            device_map = accelerate.infer_auto_device_map(model)
        elif device_map == ON_DISK_DEVICE_MAP_KEY:
            device_map = {"": "disk_cpu"}

    weight_converters = list(weight_converters or [])
    if device_map is None and weight_converters:
        raise T2NErrorMisuse(
            "weight_converters require a device_map in "
            "t2n_load_checkpoint_and_dispatch"
        )

    checkpoint_files = None
    index_filename = None
    checkpoint_key_to_file = None
    if checkpoint.is_file():
        if str(checkpoint).endswith(".json"):
            index_filename = checkpoint
        else:
            checkpoint_files = [checkpoint]
    elif checkpoint.is_dir():
        # check if the whole state dict is present
        potential_state_bin = [
            f for f in checkpoint.iterdir() if f.name == WEIGHTS_NAME
        ]
        potential_state_safetensor = [
            f for f in checkpoint.iterdir() if f.name == SAFE_WEIGHTS_NAME
        ]
        if len(potential_state_bin) == 1:
            checkpoint_files = [potential_state_bin[0]]
        elif len(potential_state_safetensor) == 1:
            checkpoint_files = [potential_state_safetensor[0]]
        else:
            # otherwise check for sharded checkpoints
            potential_index = [
                f
                for f in checkpoint.iterdir()
                if f.name.endswith(".index.json")
            ]
            if len(potential_index) == 0:
                raise T2NErrorMisuse(
                    f"{checkpoint} is not a folder containing a `.index.json`"
                    f" file or a {WEIGHTS_NAME} or a {SAFE_WEIGHTS_NAME} file"
                )
            if len(potential_index) != 1:
                raise T2NErrorMisuse(
                    f"{checkpoint} containing more than one `.index.json` file,"
                    " delete the irrelevant ones."
                )
            index_filename = potential_index[0]
    else:
        raise T2NErrorMisuse(
            "`checkpoint` should be the path to a file containing "
            "a whole state dict, or the index of a sharded "
            "checkpoint, or a folder containing a sharded checkpoint or "
            f"the whole state dict, but got {checkpoint}."
        )
    if index_filename is not None:
        checkpoint_folder = index_filename.parent
        with index_filename.open() as f:
            index = json.loads(f.read())

        if "weight_map" in index:
            index = index["weight_map"]
        checkpoint_key_to_file = index
        checkpoint_files = sorted(list(set(index.values())))
        checkpoint_files = [checkpoint_folder / f for f in checkpoint_files]
    unexpected_keys: T.Set[str] = set()
    model_keys = set(model.state_dict().keys())
    assert checkpoint_files is not None

    # Multimodal checkpoints loaded into a sub-model class store that
    # sub-model's weights under an extra path segment (e.g. a
    # `Qwen3_5MoeForConditionalGeneration` checkpoint keeps the text
    # weights under `model.language_model.*` while the text-only
    # `Qwen3_5MoeForCausalLM` expects `model.*`). `from_pretrained`
    # resolves this internally; this manual dispatch must do the same:
    # a checkpoint key absent from the model is retried with exactly one
    # dotted segment dropped.
    _rename_cache: T.Dict[str, str] = {}

    def remap_checkpoint_key(key: str) -> str:
        if key in model_keys:
            return key
        if key in _rename_cache:
            return _rename_cache[key]
        parts = key.split(".")
        renamed = key
        for i in range(len(parts)):
            cand = ".".join(parts[:i] + parts[i + 1 :])
            if cand in model_keys:
                renamed = cand
                break
        _rename_cache[key] = renamed
        if renamed != key:
            LOGGER.debug("checkpoint key %s loaded as %s", key, renamed)
        return renamed

    mod_updater = ModTensorUpdater(
        model,
        add_parameter_if_unset=True,
        add_buffers=True,
        add_unregistred_tensor=True,
    )

    def param_device_for(param_name):
        module_name = param_name
        while len(module_name) > 0 and module_name not in device_map:
            module_name = ".".join(module_name.split(".")[:-1])
        if module_name == "" and "" not in device_map:
            raise T2NErrorMisuse(f"{param_name} doesn't have any device set.")
        return device_map[module_name]

    def set_param(param_name, param):
        set_module_tensor_to_device(
            mod_updater,
            param_name,
            param_device_for(param_name),
            value=param,
            dtype=None,
            offload_dir=offload_dir,
        )

    converter_collector = _WeightConversionCollector(
        model=model,
        model_keys=model_keys,
        checkpoint_files=checkpoint_files,
        checkpoint_key_to_file=checkpoint_key_to_file,
        weight_converters=weight_converters,
        hf_quantizer=hf_quantizer,
        unexpected_keys=unexpected_keys,
        set_param=set_param,
    )

    for checkpoint_file in checkpoint_files:
        loaded_checkpoint = load_state_dict(
            checkpoint_file,
            device_map=device_map,
            offload_dir=offload_dir,
            apply_offload=offload_at_load_state_dict,
        )
        if device_map is None:
            model.load_state_dict(loaded_checkpoint, strict=strict)
            unexpected_keys.update(set(loaded_checkpoint.keys()) - model_keys)
        else:
            for param_name in sorted(
                list(loaded_checkpoint.keys()), key=_dot_natural_key
            ):
                param = loaded_checkpoint.pop(param_name)
                # skip SCB parameter (for 8-bit serialization)
                if "SCB" in param_name:
                    LOGGER.error("unsupported SCB param")
                    continue

                param_name = remap_checkpoint_key(
                    converter_collector.apply_renamings(param_name)
                )

                if converter_collector.collect(param_name, param):
                    continue

                if param_name not in model_keys:
                    unexpected_keys.add(param_name)
                    if not strict:
                        continue  # Skip loading this parameter.

                set_param(param_name, param)
        # Force Python to clean up.
        del loaded_checkpoint
        gc.collect()
    converter_collector.finish()
    ignore_patterns = getattr(model, "_keys_to_ignore_on_load_unexpected", None)
    if ignore_patterns:
        unexpected_keys = {
            key
            for key in unexpected_keys
            if not any(re.search(pattern, key) for pattern in ignore_patterns)
        }
    if not strict and len(unexpected_keys) > 0:
        LOGGER.warning(
            "Some weights of the model checkpoint at %s were not used when"
            " initializing %s: %s. "
            "This may or may not be an issue - make sure that the checkpoint "
            "does not have unnecessary parameters, "
            "or that the model definition "
            "correctly corresponds to the checkpoint.",
            checkpoint,
            model.__class__.__name__,
            unexpected_keys,
            stacklevel=2,
        )


def set_module_tensor_to_device(
    mod_updater: ModTensorUpdater,
    tensor_name: str,
    device: TDEVICE,
    value: T.Optional[torch.Tensor] = None,
    dtype: T.Optional[T.Union[str, torch.dtype]] = None,
    offload_dir: T.Optional[Path] = None,
):
    """A helper function to set a given tensor (parameter of buffer) to device.

    (
        note that doing `param.to(device)` creates a new tensor not linked
        to the parameter, which is why we need this function
    ).

    Args:
        mod_updater (`ModTensorUpdater`):
            The module updater instance that contains the module
        tensor_name (`str`):
            The full name of the parameter/buffer.
        device (`int`, `str` or `torch.device`):
            The device on which to set the tensor.
        value (`torch.Tensor`, *optional*):
            The value of the tensor (useful when going from the meta device to
            any other device).
        dtype (`torch.dtype`, *optional*):
            If set, the value of the parameter will be cast to this `dtype`.
            Otherwise, `value` will be cast to the dtype
            of the existing parameter in the model.
        offload_dir:
            The directory where tensor offloaded on disk will be stored.
    """
    # Recurse if needed
    original_tensor_name = tensor_name
    old_value = mod_updater.get_by_name(tensor_name)
    param_cls = type(old_value)

    if value is None:
        raise T2NErrorMisuse("Missing value")
    # We can expect mismatches when using bnb 4bit since Params4bit will reshape
    # and pack the weights.
    # In other cases, we want to make sure we're not loading checkpoints
    # that do not match the config.
    if old_value.shape != value.shape and param_cls.__name__ != "Params4bit":
        raise T2NErrorMisuse(
            f'Trying to set a tensor of shape {value.shape} in "{tensor_name}" '
            f"(which has shape {old_value.shape}), this looks incorrect."
        )

    # For compatibility with PyTorch load_state_dict which converts
    # state dict dtype to existing dtype in model
    if dtype is None:
        value = value.to(old_value.dtype)
    elif not str(value.dtype).startswith(
        ("torch.uint", "torch.int", "torch.bool")
    ):
        value = value.to(dtype)

    new_value = maybe_load_offload_tensor(
        value, device, original_tensor_name, offload_dir
    )
    # since dtype may be diferent
    # enforce_tensor_consistency=False
    mod_updater.update_by_name(
        tensor_name, new_value, enforce_tensor_consistency=False
    )


@contextmanager
def ctx_maybe_load_from_disk_as_offloaded(
    offload_dir: T.Optional[T.Union[str, Path]] = None,
):
    """Context manager to force safetensors/torch_load to offload to disk.

    Example:
    ```python
    with ctx_load_from_disk_as_offloaded():
        if filename.endswith(".safetensors"):
            adapters_weights = safe_load_file(filename, device="cpu")
        else:
            adapters_weights = torch_load(
                filename,
                map_location=torch.device(device)
            )
    ```
    will offload every tensor to disk as soon as possible.

    """
    if offload_dir is None:
        yield  # nothing to do
        return

    # A distinct name: reusing the parameter keeps its declared
    # Union[str, Path, None] type inside the closures below.
    offload_path = Path(offload_dir)

    # pylint: disable-next=import-outside-toplevel
    import safetensors.torch

    def custom_safe_load_file(
        filename: T.Union[str, os.PathLike],
        device: TDEVICE = "cpu",
        **kwargs,
    ) -> T.Dict[str, torch.Tensor]:
        if isinstance(device, str):
            if not device.startswith("disk"):
                device = f"disk_{device}"
        else:
            raise T2NErrorMisuse(
                "Only string device are supported in this context"
            )

        return safe_load_file(
            filename,
            device=device,
            offload_dir=offload_path,
            # Unconditionally true: the None case returned early above.
            apply_offload=True,
            **kwargs,
        )

    def custom_torch_load(fp, *args, **kwargs):
        # NOTE: we could do better in the future by
        # creating dedicated torch Storage for offloaded tensor.
        # Then applying `torch.serialization.register_package`.
        # This would avoid to load all tensor in memory during
        # the unpickling process.
        loaded = torch.original_load(fp, *args, **kwargs)
        if fp.resolve().is_relative_to(offload_path.resolve()):
            return loaded  # this tensor is already offloaded on disk.
        if isinstance(loaded, torch.Tensor):
            tensor_hash = hash(loaded)
            name = (
                loaded._name
                if hasattr(loaded, "_name")
                else f"unknown_{tensor_hash}"
            )
            return maybe_load_offload_tensor(
                loaded, f"disk_{loaded.device}", name, offload_path
            )
        if isinstance(loaded, dict):
            tensors = {}
            for k, v in loaded.items():
                tensors[k] = maybe_load_offload_tensor(
                    v, f"disk_{v.device}", k, offload_path
                )
            return tensors
        LOGGER.warning(
            "ctx_maybe_load_from_disk_as_offloaded: unsupported type %s"
            " (not offloaded) ",
            type(loaded),
        )
        return loaded

    safetensors.torch.original_load_file = safetensors.torch.load_file
    safetensors.torch.load_file = custom_safe_load_file
    # alter pickle reload in torch.load so that torch.Tensor
    # are reloaded with OffloadedTensor.
    torch.original_load = torch.load
    torch.load = custom_torch_load
    try:
        # pylint: disable-next=import-outside-toplevel
        import peft.utils.save_and_load

        peft.utils.save_and_load.original_safe_load_file = (
            peft.utils.save_and_load.safe_load_file
        )
        peft.utils.save_and_load.safe_load_file = custom_safe_load_file
    except ImportError:
        pass
    try:
        yield
    finally:
        safetensors.torch.load_file = safetensors.torch.original_load_file
        del safetensors.torch.original_load_file
        torch.load = torch.original_load
        del torch.original_load
        try:
            peft.utils.save_and_load.safe_load_file = (
                peft.utils.save_and_load.original_safe_load_file
            )
            del peft.utils.save_and_load.original_safe_load_file
        except ImportError:
            pass
