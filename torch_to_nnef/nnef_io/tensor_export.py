"""Read PyTorch checkpoints and export standalone NNEF tensor files."""

import logging
import typing as T
from pathlib import Path

import numpy as np
import torch
from nnef_tools.model import Graph

from torch_to_nnef.dtypes import is_quantized_dtype, torch_to_numpy
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import InferenceTarget
from torch_to_nnef.inference_target.tract import BF16_MIN_VERSION, TractNNEF
from torch_to_nnef.nnef_io.writer import (
    write_nnef_tensor,
    write_tensor_quantization_infos,
)
from torch_to_nnef.op.quantized import torch_qtensor_to_ntensor
from torch_to_nnef.tensor import OpaqueTensorRef, QTensor
from torch_to_nnef.tensor.offload import OffloadedTensor
from torch_to_nnef.utils import torch_safe_load

LOGGER = logging.getLogger(__name__)

_Tensor = T.TypeVar("_Tensor", bound=torch.Tensor)


def _default_filter_key(key):
    return True


def iter_torch_tensors_from_disk(
    store_filepath: Path,
    filter_key: T.Optional[T.Callable[[str], bool]] = None,
    map_location: T.Union[str, torch.device] = "cpu",
) -> T.Iterator[T.Tuple[str, _Tensor]]:
    """Iter on torch tensors from disk .safetensors, .pt, pth, .bin.

    Args:
        store_filepath: path to the container file holding PyTorch tensors
            (.pt, .pth, .bin and .safetensors)
        filter_key:
            if set, this function filter over tensor by name
            stored in those format
        map_location:
            device mapping used by torch.load for .pt/.pth/.bin files
            (default: "cpu").

    Yields:
       provide each tensor that are validated by filter within store filepath
       one at a time as tuple with name first then the torch.Tensor itself

    """
    if filter_key is None:
        filter_key = _default_filter_key

    if store_filepath.name.endswith(".safetensors"):
        # pylint: disable-next=import-outside-toplevel
        from safetensors import safe_open

        with safe_open(store_filepath, framework="pt", device="cpu") as fh:
            for key in fh.keys():  # noqa: SIM118
                if filter_key(key):
                    yield key, fh.get_tensor(key)
    elif any(store_filepath.name.endswith(_) for _ in [".pt", ".pth", ".bin"]):
        # Always load tensors to the requested device (default CPU) to avoid
        # device-specific state and environments lacking CUDA.
        res = torch_safe_load(store_filepath, map_location=map_location)
        if isinstance(res, torch.nn.Module):
            for key, tensor in res.named_parameters():
                if filter_key(key):
                    yield key, tensor
        elif hasattr(res, "items"):
            for key, tensor in res.items():
                if not filter_key(key):
                    continue
                if isinstance(tensor, torch.Tensor):
                    yield key, tensor
                else:
                    LOGGER.warning(
                        "Skipping non-tensor entry from state dict: %s "
                        "(type=%s)",
                        key,
                        type(tensor),
                    )
        else:
            raise T2NErrorNotImplemented(type(res))


def export_tensors_from_disk_to_nnef(
    store_filepath: T.Union[Path, str],  # either statedict or safetensors
    output_dir: T.Union[Path, str],
    filter_key: T.Optional[T.Callable[[str], bool]] = None,
    fn_check_found_tensors: T.Optional[
        T.Callable[[T.Dict[str, _Tensor]], bool]
    ] = None,
    map_location: T.Union[str, torch.device] = "cpu",
    inference_target: T.Optional[InferenceTarget] = None,
) -> T.Dict[str, _Tensor]:
    """Export any statedict or safetensors file torch.Tensors to NNEF .dat file.

    Args:
        store_filepath:
            the filepath that hold the .safetensors , .pt or .bin
            containing the state dict
        output_dir:
            directory to dump the NNEF tensor .dat files
        filter_key:
            An optional function to filter specific keys to be exported
        fn_check_found_tensors:
            post checking function to ensure all requested tensors have
            effectively been dumped
        map_location:
            device mapping used by torch.load for .pt/.pth/.bin files
            (default: "cpu").
        inference_target:
            optional target the files are written for, see
            `export_tensors_to_nnef`.

    Returns:
        a dict of tensor name as key and torch.Tensor values,
            identical to `torch_to_nnef.export.export_tensors_to_nnef`

    Examples:
        Simple filtered example

        >>> import tempfile
        >>> from torch import nn
        >>> class Mod(nn.Module):
        ...     def __init__(self):
        ...         super().__init__()
        ...         self.a = nn.Linear(1, 5)
        ...         self.b = nn.Linear(5, 1)
        ...
        ...     def forward(self, x):
        ...         return self.b(self.a(x))
        >>> mod = Mod()
        >>> pt_path = tempfile.mktemp(suffix=".pt")
        >>> nnef_dir = tempfile.mkdtemp(suffix="_nnef")
        >>> torch.save(mod.state_dict(), pt_path)
        >>> def check(ts):
        ...     assert all(_.startswith("a.") for _ in ts)
        >>> exported_tensors = export_tensors_from_disk_to_nnef(
        ...     pt_path,
        ...     nnef_dir,
        ...     lambda x: x.startswith("a."),
        ...     check
        ... )
        >>> list(exported_tensors.keys())
        ['a.weight', 'a.bias']
    """
    if isinstance(output_dir, str):
        output_dir = Path(output_dir)
    if isinstance(store_filepath, str):
        store_filepath = Path(store_filepath)
    to_export = {}
    for key, tensor in iter_torch_tensors_from_disk(  # type: ignore
        store_filepath, filter_key, map_location
    ):
        to_export[key] = tensor

    if fn_check_found_tensors is not None:
        fn_check_found_tensors(to_export)
    return export_tensors_to_nnef(
        to_export, output_dir, inference_target=inference_target
    )


def _is_quantized_tensor(tensor) -> bool:
    """Quantized tensors (offloaded or not) are written in their own format."""
    if isinstance(tensor, OffloadedTensor):
        return issubclass(tensor.offloaded_tensor_type, QTensor)
    return isinstance(tensor, (QTensor, OpaqueTensorRef))


def _check_bf16_tensors_supported(
    name_to_torch_tensors: T.Dict[str, _Tensor],
    inference_target: T.Optional[InferenceTarget],
) -> None:
    """Reject bf16 `.dat` files the targeted engine can not load."""
    # quantized tensors report their dequantized dtype but are written in
    # their own tract format, not as bf16 `.dat` files.
    if not any(
        getattr(_, "dtype", None) == torch.bfloat16
        for _ in name_to_torch_tensors.values()
        if not _is_quantized_tensor(_)
    ):
        return
    if inference_target is None:
        LOGGER.warning(
            "bfloat16 tensors are written as tract vendor bf16 .dat files: "
            "they need tract >= %s to load (pass `inference_target` to check)",
            BF16_MIN_VERSION,
        )
        return
    if not isinstance(inference_target, TractNNEF):
        raise T2NErrorNotImplemented(
            f"{inference_target} does not support bfloat16 tensors; use "
            f"TractNNEF with tract >= {BF16_MIN_VERSION}"
        )
    if inference_target.version < BF16_MIN_VERSION:
        raise T2NErrorNotImplemented(
            f"bfloat16 tensors need tract >= {BF16_MIN_VERSION} "
            f"(targeting {inference_target.version})"
        )


def export_tensors_to_nnef(
    name_to_torch_tensors: T.Dict[str, _Tensor],
    output_dir: Path,
    inference_target: T.Optional[InferenceTarget] = None,
) -> T.Dict[str, _Tensor]:
    """Export any torch.Tensors list to NNEF .dat file.

    bfloat16 tensors are written with tract's vendor bf16 item type, which
    only tract >= 0.23.12 loads.

    Args:
        name_to_torch_tensors: dict
            A map of name (that will be used to define .dat filename)
            and tensor values (that can also be special torch_to_nnef tensors)
        output_dir:
            directory to dump the NNEF tensor .dat files
        inference_target:
            optional target the files are written for: when given, bfloat16
            tensors are rejected before anything is written unless it is
            tract >= 0.23.12.

    Returns:
        a dict of tensor name as key and torch.Tensor values,
            identical to `torch_to_nnef.export.export_tensors_to_nnef`

    Examples:
        Simple example

        >>> import tempfile
        >>> from torch import nn
        >>> class Mod(nn.Module):
        ...     def __init__(self):
        ...         super().__init__()
        ...         self.a = nn.Linear(1, 5)
        ...         self.b = nn.Linear(5, 1)
        ...
        ...     def forward(self, x):
        ...         return self.b(self.a(x))
        >>> mod = Mod()
        >>> nnef_dir = tempfile.mkdtemp(suffix="_nnef")
        >>> exported_tensors = export_tensors_to_nnef(
        ...     {k: v for k, v in mod.named_parameters() if k.startswith("b.")},
        ...     nnef_dir,
        ... )
        >>> list(exported_tensors.keys())
        ['b.weight', 'b.bias']
    """
    if isinstance(output_dir, str):
        output_dir = Path(output_dir)
    assert output_dir.exists(), output_dir
    _check_bf16_tensors_supported(name_to_torch_tensors, inference_target)
    for tensor_name, tensor in name_to_torch_tensors.items():
        if isinstance(tensor, (QTensor, OpaqueTensorRef)):
            if isinstance(tensor, OpaqueTensorRef):
                tensor = tensor.q_tensor
            tensor.write_in_file(output_dir, tensor_name)
        else:
            is_qtype = is_quantized_dtype(tensor.dtype)
            np_tensor = torch_to_numpy(tensor.cpu())
            if is_qtype:
                nnef_tensor = torch_qtensor_to_ntensor(
                    Graph(), tensor, tensor_name
                )
                if tensor.dtype == torch.quint8:
                    quant_filename = output_dir / "graph.quant"
                    with quant_filename.open("a", encoding="utf8") as fh:
                        write_tensor_quantization_infos(nnef_tensor, fh)
                else:
                    # NOTE: 2024-10-14: no engine support
                    # other torch built-in Q dtype
                    raise T2NErrorNotImplemented(tensor.dtype)
            filename = f"{tensor_name}.dat"
            write_nnef_tensor(
                np.asarray(np_tensor, order="C"),
                output_dir / filename,
                quantized=is_qtype,
            )
    return name_to_torch_tensors
