"""Code borrowed from `nnef_tools` Khronos group package.

original module fullname `nnef_tools.io.nnef.writer`

This module is adapted with following goals:

- 1. Handling special Tract quantization variables storage with custom .dat
  data storage format
- 2. in `torch_to_nnef` transformation to numpy array of torch
tensor is postponed to just before serialization. this avoid COPY to stay
in memory (
    so the 'nnef.Graph' and data hold tensor of different kind
    than initially intended by Khronos group developpers
). This is crucial to export large models.

Also some minimal adaptation like code style have been done be pythonic.
(force utf8 encoding, avoid builtin redefinition, use fstring, simple expr ...)

"""

import contextlib
import errno
import gc
import json
import logging
import os
import shutil
import tarfile
import tempfile
import typing as T
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows: stale staging folders are left for the user
    fcntl = None  # type: ignore[assignment]

import ml_dtypes
import nnef
import numpy as np
import torch
from nnef_tools.model import Tensor
from nnef_tools.utils.types import as_str, from_numpy

from torch_to_nnef.dtypes import torch_to_numpy
from torch_to_nnef.exceptions import T2NError, T2NErrorInvalidArgument
from torch_to_nnef.inference_target.base import InferenceTarget
from torch_to_nnef.inference_target.khronos import KhronosNNEF
from torch_to_nnef.inference_target.tract import TractNNEF
from torch_to_nnef.nnef_io.tensor import DatBinHeader
from torch_to_nnef.tensor.offload import OffloadedTensor
from torch_to_nnef.tensor.opaque import OpaqueTensor
from torch_to_nnef.utils import torch_safe_load

LOGGER = logging.getLogger(__name__)

_DtypeFromNumpy = {
    np.float16: "scalar",
    ml_dtypes.bfloat16: "scalar",
    np.float32: "scalar",
    np.float64: "scalar",
    np.int8: "integer",
    np.uint8: "integer",
    np.int16: "integer",
    np.uint16: "integer",
    np.int32: "integer",
    np.uint32: "integer",
    np.int64: "integer",
    np.uint64: "integer",
    np.bool_: "logical",
}


_DtypeFromPyType = {
    str: "string",
    float: "scalar",
    int: "integer",
    bool: "logical",
    None: "dtype",
}


def maybe_torch_to_np(tensor):
    if isinstance(tensor, torch.Tensor):
        return torch_to_numpy(tensor)
    return tensor


def _inline_literal(data):
    """NNEF literal for constant data written inline in the graph.

    ``nnef_tools`` has no bfloat16 entry: like other float literals, a bf16
    one is written as a plain number.
    """
    data = maybe_torch_to_np(data)
    if isinstance(data, np.ndarray) and data.dtype == ml_dtypes.bfloat16:
        return from_numpy(data, float)
    return from_numpy(data)


def _nnef_dtype(dtype):
    return (
        _DtypeFromNumpy[dtype.type if isinstance(dtype, np.dtype) else dtype]
        if dtype is not None
        else None
    )


def _print(
    graph,
    file,
    extensions,
    fragments,
    version_custom_ops,
    annotate_shapes,
    inference_target: T.Optional[InferenceTarget] = None,
):
    assert graph.is_sorted(), "graph must be topologically sorted"
    assert all(
        tensor.name is not None
        or (tensor.producer is None and tensor.data is not None)
        for tensor in graph.tensors
    ), "all tensors must have names"
    assert all(
        all(s is not None for s in op.attribs["shape"])
        for op in graph.operations
        if op.type == "external"
    ), "external ops must not contain undefined shapes"

    print(nnef.format_version((1, 0)), file=file)
    if len(extensions):
        print(file=file)
        print(nnef.format_extensions(extensions), file=file)
    if fragments:
        print(file=file)
        print(fragments, file=file)
    print(file=file)

    graph_name = as_str(graph.name) if graph.name is not None else "G"
    graph_inputs = [as_str(item.name) for item in graph.inputs]
    graph_outputs = [as_str(item.name) for item in graph.outputs]

    graph_str = (
        f"graph {graph_name}({', '.join(graph_inputs)}) -> "
        f"({', '.join(graph_outputs)})"
    )
    print(graph_str, file=file)
    print("{", file=file)

    versions: T.Dict[str, int] = {}
    for op in graph.operations:
        assert all(isinstance(item, Tensor) for item in op.outputs)

        # Bound under separate names: rebinding the generator to a tuple
        # made the variable two different types.
        input_items = (
            (
                (
                    _inline_literal(item.data)
                    if item.producer is None
                    else nnef.Identifier(as_str(item.name))
                )
                if isinstance(item, Tensor)
                else item
            )
            for item in op.inputs
        )
        inputs = (
            tuple(input_items)
            if isinstance(op.inputs, tuple)
            else (list(input_items),)
        )

        output_items = (
            nnef.Identifier(as_str(item.name)) for item in op.outputs
        )
        outputs = (
            tuple(output_items)
            if isinstance(op.outputs, tuple)
            else (list(output_items),)
        )

        attribs = {as_str(key): value for key, value in op.attribs.items()}

        name = (
            _next_version(op.type, versions)
            if op.type not in nnef.StandardOperations and version_custom_ops
            else op.type
        )

        dtype = attribs.get("dtype")
        if dtype is not None:
            dtype = _nnef_dtype(dtype)
            del attribs["dtype"]

        for key, value in attribs.items():
            if isinstance(value, (type, np.dtype)):
                attribs[key] = _nnef_dtype(value)

        # Special-case pass-through op to generate a simple assignment for Tract
        if (
            op.type == "identity"
            and len(op.inputs) == 1
            and len(op.outputs) == 1
        ):
            in_name = as_str(op.inputs[0].name)
            out_name = as_str(op.outputs[0].name)
            if isinstance(inference_target, TractNNEF):
                invocation = f"{out_name} = {in_name}"
            else:
                raise T2NError(
                    "Encountered identity pass-through in graph. This explicit "
                    "alias is only supported for TractNNEF. Collision: "
                    f"input '{in_name}' -> output '{out_name}'. "
                    "Please use distinct IO names or export targeting "
                    "TractNNEF."
                )
        else:
            invocation = nnef.format_invocation(
                name=name,
                dtype=dtype,
                attribs=attribs,
                inputs=inputs,
                outputs=outputs,
            )
        annotation = (
            "    # "
            + ", ".join(
                _nnef_dtype(output.dtype) + str(output.shape)
                for output in op.outputs
            )
            if annotate_shapes
            else ""
        )

        print(f"    {invocation};{annotation}", file=file)

    print("}", file=file)


def write_nnef_tensor(array, filename, quantized):
    directory = os.path.dirname(filename)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)

    with open(filename, "wb") as file:
        if array.dtype == ml_dtypes.bfloat16:
            if quantized:
                raise T2NError("bfloat16 tensors can not carry quantization")
            header = DatBinHeader.build_tract_bf16(array.shape)
            file.write(header.to_bytes())
            file.write(np.ascontiguousarray(array).tobytes())
        else:
            nnef.write_tensor(file=file, tensor=array, quantized=quantized)


def write_offloaded_tensor(tensor, filename, quantized):
    if issubclass(tensor.offloaded_tensor_type, OpaqueTensor):
        raise T2NError(
            "cannot write opaque offloaded tensor as a plain NNEF variable; "
            "it must be handled by a custom writer"
        )
    loaded = torch_safe_load(tensor.offload_path, map_location="cpu")
    if not isinstance(loaded, torch.Tensor):
        raise T2NError(
            "offloaded NNEF variable payload must reload as a torch.Tensor, "
            f"got {type(loaded)}"
        )
    try:
        write_nnef_tensor(
            np.asarray(maybe_torch_to_np(loaded), order="C"),
            filename,
            quantized=quantized,
        )
    finally:
        del loaded
        gc.collect()


def write_tensor_quantization_infos(tensor, file):
    assert tensor.quant is not None
    op_name = tensor.quant["op-name"]
    attribs = ", ".join(
        f"{k} = {_printable_value(v)}"
        for k, v in tensor.quant.items()
        if k != "op-name" and v is not None
    )
    if attribs:
        print(
            f'"{tensor.name}": {op_name}({attribs});',
            file=file,
        )


def _write_quantization(graph, file):
    for tensor in graph.tensors:
        if tensor.quant:
            write_tensor_quantization_infos(tensor, file)


def _printable_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def _next_version(name, versions):
    version = versions.get(name, 0) + 1
    versions[name] = version
    return f"{name}_v{version}"


def _generate_custom_fragments(graph, fragments, version):
    versions = {} if version else None
    return "\n".join(
        _generate_fragment(op, versions)
        for op in graph.operations
        if op.type not in nnef.StandardOperations and op.type not in fragments
    )


def _generate_fragment(op, versions):
    attribs = {
        key: _make_attrib_type(value) for key, value in op.attribs.items()
    }
    inputs = [_make_tensor_type(value) for value in op.inputs]
    outputs = [_make_tensor_type(value) for value in op.outputs]
    dtype = _nnef_dtype(op.attribs.get("dtype"))
    name = _next_version(op.type, versions) if versions is not None else op.type

    return (
        "fragment "
        + _fragment_signature(name, dtype, attribs, inputs, outputs)
        + ";"
    )


def _fragment_signature(name, dtype, attribs, inputs, outputs):
    txt = name
    if dtype is not None:
        txt += "<" + dtype + ">"
    txt += "( "
    txt += _types_str([f"_I{i + 1}" for i in range(len(inputs))], inputs, True)
    if len(inputs) and len(attribs):
        txt += ", "
    txt += _types_str(attribs.keys(), attribs.values(), False)
    txt += " ) -> ( "
    txt += _types_str(
        [f"_O{i + 1}" for i in range(len(outputs))], outputs, True
    )
    txt += " )"
    return txt


def _make_attrib_type(value):
    repeated = False
    if isinstance(value, list):
        if len(value) == 0:
            return None, False
        tp = type(value[0])
        if not all(isinstance(v, tp) for v in value):
            return None, False
        repeated = True
        value = value[0]

    if not isinstance(value, (float, int, bool, str)):
        return None, False

    return _DtypeFromPyType[type(value)], repeated


def _make_tensor_type(value):
    repeated = False
    if isinstance(value, list):
        if len(value) == 0:
            return None, False
        dtype = value[0].dtype
        if not all(v.dtype == dtype for v in value):
            return None, False
        repeated = True
        value = value[0]

    return _nnef_dtype(value.dtype), repeated


def _types_str(names, items, tensor):
    return ", ".join(
        name
        + ": "
        + (f"tensor<{type}>" if tensor else type)
        + ("[]" if repeated else "")
        for name, (type, repeated) in zip(names, items, strict=False)
    )


def _contract_first(names):
    """Put the export contract first, keeping other members in order.

    Hosts then read it without decompressing the weights stored after it.
    """
    return sorted(names, key=lambda name: name != "export_contract.json")


def export_destination(
    base: Path, compression: T.Optional[int], archive_format: T.Optional[str]
) -> T.Tuple[Path, T.Optional[str]]:
    """Return the published path and archive kind (None for a directory)."""
    if compression is None:
        return base, None
    kind = archive_format or ("tar" if compression == 0 else "tgz")
    return Path(f"{base}.{kind}"), kind


_STAGING_PREFIX = ".nnef-"
_STAGING_LOCK = ".lock"
# Filesystems such as exFAT, FAT, SMB or some FUSE and overlay mounts refuse
# hard links with one of these.
_NO_LINK_ERRNOS = {
    errno.EPERM,
    errno.EACCES,
    errno.EINVAL,
    errno.EXDEV,
    errno.ENOTSUP,
    errno.EOPNOTSUPP,
    errno.ENOSYS,
    errno.EMLINK,
}


def _user_entries(directory: Path) -> T.List[Path]:
    """Entries of directory, ignoring the exporter's own staging entries."""
    return [
        p for p in directory.iterdir() if not p.name.startswith(_STAGING_PREFIX)
    ]


def _try_lock(path: Path):
    """Return an open, exclusively locked file, or None if held elsewhere."""
    file = open(path, "a", encoding="utf8")  # noqa: SIM115
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        file.close()
        return None
    return file


def _remove_stale_staging(directory: Path) -> None:
    """Remove staging folders whose export was killed.

    A running export holds the lock in its staging folder, so only folders
    with a lock nobody holds are removed, and never anything else.
    """
    if fcntl is None:
        return
    for entry in directory.glob(_STAGING_PREFIX + "*"):
        lock = entry / _STAGING_LOCK
        if entry.is_symlink() or not lock.is_file():
            continue
        held = _try_lock(lock)
        if held is None:
            continue
        with held:
            LOGGER.info("removing stale export staging folder: %s", entry)
            shutil.rmtree(entry, ignore_errors=True)


@contextlib.contextmanager
def _staging_directory(parent: Path):
    """A locked staging folder in parent, removed on exit."""
    with tempfile.TemporaryDirectory(dir=parent, prefix=_STAGING_PREFIX) as tmp:
        if fcntl is None:
            yield Path(tmp)
            return
        # Lock under another name first: a concurrent cleanup only trusts a
        # `.lock`, which must never be seen unlocked while this export runs.
        pending = Path(tmp) / (_STAGING_LOCK + ".new")
        lock = _try_lock(pending)
        assert lock is not None, "a new staging folder cannot be locked"
        with lock:
            os.rename(pending, Path(tmp) / _STAGING_LOCK)
            yield Path(tmp)


def check_export_destination(destination: Path, kind: T.Optional[str]) -> None:
    """Reject a destination that publishing would fail on or merge into."""
    if kind is None:
        if destination.exists() and not destination.is_dir():
            raise T2NErrorInvalidArgument(
                f"Export directory path is not a directory: {destination}"
            )
        if destination.is_dir():
            # A directory can contain user files. Never merge or delete them.
            entries = _user_entries(destination)
            if entries:
                names = ", ".join(sorted(p.name for p in entries)[:5])
                raise T2NErrorInvalidArgument(
                    f"Export directory must be empty: {destination}"
                    f" (contains {names})"
                )
    elif destination.is_dir():
        raise T2NErrorInvalidArgument(
            f"Export archive path is a directory: {destination}"
        )


def _place_file(source: Path, target: Path) -> None:
    """Publish source at target without replacing an existing file."""
    try:
        # The staging tree is on the same filesystem. link() creates a
        # complete file exclusively, even if a writer races the check.
        os.link(source, target)
        return
    except OSError as exc:
        if exc.errno not in _NO_LINK_ERRNOS:
            raise
    # Claim the name exclusively, then rename the complete file over the
    # placeholder: still no overwrite, without needing hard links.
    os.close(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    try:
        try:
            os.replace(source, target)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            # A bind mount can share the device yet refuse to rename across
            # it: copy next to the target, then rename within the target.
            fd, partial = tempfile.mkstemp(
                dir=target.parent, prefix=_STAGING_PREFIX, suffix=".partial"
            )
            os.close(fd)
            try:
                shutil.copyfile(source, partial)
                # mkstemp creates 0600; keep the mode the staged file had.
                shutil.copymode(source, partial)
                os.replace(partial, target)
            except BaseException:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(partial)
                raise
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            target.unlink()
        raise


def _publish_new_directory(staged: Path, destination: Path) -> None:
    """Publish staged as destination in one rename, never replacing one."""
    try:
        if os.name == "nt":
            # Windows rename never replaces a directory, and cannot rename
            # over the empty one a claim would create.
            os.rename(staged, destination)
            return
        # Claim the name: a POSIX rename would silently replace an empty
        # directory another process created meanwhile.
        destination.mkdir()
    except FileExistsError:
        # Keep the identity of a directory created meanwhile, if empty.
        check_export_destination(destination, None)
        _publish_directory(staged, destination)
        return
    try:
        os.replace(staged, destination)
    except OSError as exc:
        with contextlib.suppress(OSError):
            destination.rmdir()
        raise T2NErrorInvalidArgument(
            f"Export directory changed during export: {destination}"
        ) from exc


def _publish_directory(staged: Path, destination: Path) -> None:
    """Publish the graph last without replacing late arrivals."""
    # A second export or an unrelated file may have appeared during
    # verification. Staging folders, ours included, are not user entries.
    if _user_entries(destination):
        raise T2NErrorInvalidArgument(
            f"Export directory changed during export: {destination}"
        )

    def undo_file(published, target):
        # A concurrent writer may already have replaced our file.
        with contextlib.suppress(FileNotFoundError):
            if os.path.samestat(published, target.lstat()):
                target.unlink()

    def undo_directory(target):
        # Never recursively remove a directory another writer populated.
        with contextlib.suppress(OSError):
            target.rmdir()

    with contextlib.ExitStack() as rollback:
        graph = staged / "graph.nnef"
        for source in sorted(staged.rglob("*"), key=lambda p: p == graph):
            target = destination / source.relative_to(staged)
            if source.is_dir():
                target.mkdir()
                rollback.callback(undo_directory, target)
            else:
                _place_file(source, target)
                rollback.callback(undo_file, target.lstat(), target)
        rollback.pop_all()


class Writer:
    def __init__(
        self,
        compression=None,
        extensions=None,
        fragments=None,
        generate_custom_fragments=False,
        version_custom_fragments=True,
        annotate_shapes=False,
        inference_target: T.Optional[InferenceTarget] = None,
        archive_format: T.Optional[str] = None,
        export_contract=None,
    ):
        if inference_target is None:
            inference_target = KhronosNNEF.latest()
        self._compression = compression
        self._extensions = extensions or []
        self._fragments = fragments or {}
        self._generate_custom_fragments = generate_custom_fragments
        self._version_custom_fragments = version_custom_fragments
        self._annotate_shapes = annotate_shapes
        self._inference_target = inference_target
        # archive_format: one of None|'tar'|'tgz'
        self._archive_format = archive_format
        self._export_contract = export_contract

    def _write_tensors_from_operators(self, graph, folder):
        for op in graph.operations:
            if op.type == "variable":
                if op.attribs.pop("custom_datatype", "") == "quant_tensor":
                    qtensor = op.output.qtensor
                    if isinstance(qtensor, OffloadedTensor):
                        label = op.attribs["label"]
                        if qtensor.write_qtensor_in_file(
                            folder, label, self._inference_target
                        ):
                            LOGGER.info("written qtensor: '%s'", label)
                            del qtensor
                            gc.collect()
                            continue
                    while isinstance(qtensor, OffloadedTensor):
                        qtensor = qtensor.to_base_tensor()
                    label = op.attribs["label"]
                    qtensor.write_in_file(folder, label, self._inference_target)
                    LOGGER.info("written qtensor: '%s'", label)
                    del qtensor
                    gc.collect()
                else:
                    filename = op.attribs["label"] + ".dat"
                    output_data = op.output.data
                    if isinstance(output_data, OffloadedTensor):
                        write_offloaded_tensor(
                            output_data,
                            os.path.join(folder, filename),
                            quantized=bool(op.output.quant),
                        )
                        LOGGER.info(
                            "written offloaded tensor: '%s'",
                            op.attribs["label"],
                        )
                        continue
                    if (
                        isinstance(output_data, torch.Tensor)
                        and output_data.device.type == "meta"
                    ):
                        raise T2NError(
                            "cannot write meta tensor as NNEF variable "
                            f"'{op.attribs['label']}' with shape "
                            f"{tuple(output_data.shape)}"
                        )
                    write_nnef_tensor(
                        np.asarray(maybe_torch_to_np(output_data), order="C"),
                        os.path.join(folder, filename),
                        quantized=bool(op.output.quant),
                    )

    def __call__(self, graph, path):
        with self.stage(graph, Path(path)):
            pass

    @contextlib.contextmanager
    def stage(self, graph, base: Path):
        """Publish only after serialization and caller validation succeed."""
        destination, kind = export_destination(
            base, self._compression, self._archive_format
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        check_export_destination(destination, kind)
        # An existing directory may be a mount point or a symlink: renaming
        # over it would fail or replace the link, so its entries are moved
        # in. Staging stays next to it, out of the artifact, unless it lives
        # on another device: then only staging inside keeps moves cheap.
        in_place = kind is None and destination.is_dir()
        parent = destination.parent.absolute()
        if in_place and (
            destination.stat().st_dev != parent.stat().st_dev
            or not os.access(parent, os.W_OK | os.X_OK)
        ):
            # Another device, or a parent the user may not write to.
            parent = destination
        _remove_stale_staging(parent)
        with _staging_directory(parent) as tmp:
            staged = tmp / destination.name
            if kind is None:
                staged.mkdir()
                self._emit_graph_files(graph, str(staged))
            else:
                with tempfile.TemporaryDirectory(prefix="nnef_") as folder:
                    self._emit_graph_files(graph, folder)
                    if kind == "tar":
                        self._write_plain_tar(folder, str(staged))
                    else:
                        self._write_tgz(folder, str(staged), self._compression)
            yield staged, destination
            if in_place:
                _publish_directory(staged, destination)
            elif kind is None:
                _publish_new_directory(staged, destination)
            else:
                os.replace(staged, destination)
        LOGGER.info(
            "published NNEF %s: %s",
            "directory" if kind is None else kind,
            destination,
        )

    def _emit_graph_files(self, graph, folder: str) -> None:
        self._write_tensors_from_operators(graph, folder)
        if self._export_contract is not None:
            with open(
                os.path.join(folder, "export_contract.json"),
                "w",
                encoding="utf8",
            ) as file:
                json.dump(self._export_contract, file, indent=2)

        fragments = "".join(text for _, text in self._fragments.items())
        if self._generate_custom_fragments:
            customs = _generate_custom_fragments(
                graph,
                fragments=self._fragments,
                version=self._version_custom_fragments,
            )
            if fragments and customs:
                fragments += "\n"
            fragments += customs

        if len(fragments) and not isinstance(self._inference_target, TractNNEF):
            if "KHR_enable_fragment_definitions" not in self._extensions:
                self._extensions.append("KHR_enable_fragment_definitions")
            if "KHR_enable_operator_expressions" not in self._extensions:
                self._extensions.append("KHR_enable_operator_expressions")

        graph_filename = os.path.join(folder, "graph.nnef")
        with open(graph_filename, "w", encoding="utf8") as file:
            _print(
                graph,
                file,
                extensions=self._extensions,
                fragments=fragments,
                version_custom_ops=self._generate_custom_fragments
                and self._version_custom_fragments,
                annotate_shapes=self._annotate_shapes,
                inference_target=self._inference_target,
            )

        if any(tensor.quant for tensor in graph.tensors):
            quant_filename = os.path.join(folder, "graph.quant")
            with open(quant_filename, "w", encoding="utf8") as file:
                _write_quantization(graph, file)

    def _write_plain_tar(self, src_folder: str, dest_archive: str) -> None:
        """Write a tar archive with members at root (no leading './')."""
        with tarfile.open(dest_archive, mode="w") as tf:
            for root, _, files in os.walk(src_folder):
                for fname in _contract_first(files):
                    fpath = os.path.join(root, fname)
                    arcname = os.path.relpath(fpath, src_folder)
                    tf.add(fpath, arcname=arcname)

    @staticmethod
    def _write_tgz(src_folder: str, dest_archive: str, level: int) -> None:
        """Write a gzip tar archive with top-level entries at its root."""
        with tarfile.open(dest_archive, "w:gz", compresslevel=level) as tf:
            for name in _contract_first(os.listdir(src_folder)):
                tf.add(os.path.join(src_folder, name), arcname=name)

    @staticmethod
    def _used_operators(graph, dependencies):
        used = {op.type for op in graph.operations}
        count = len(used)
        changed = True
        while changed:
            for key, deps in dependencies.items():
                if key in used:
                    used.update(deps)

            changed = len(used) > count
            count = len(used)

        return used
