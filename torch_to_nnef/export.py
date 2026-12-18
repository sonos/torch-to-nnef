import contextlib
import importlib
import logging as log
import os
import typing as T
from collections.abc import KeysView, ValuesView
from copy import copy
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np
import torch
from nnef_tools.model import Graph
from torch.onnx import TrainingMode  # type: ignore
from torch.onnx.utils import select_model_mode_for_export  # type: ignore

from torch_to_nnef.dtypes import is_quantized_dtype, torch_to_numpy
from torch_to_nnef.exceptions import (
    T2NErrorInvalidArgument,
    T2NErrorNotImplemented,
)
from torch_to_nnef.frontend import Frontend, resolve_frontend
from torch_to_nnef.inference_target import InferenceTarget
from torch_to_nnef.inference_target.tract import BF16_MIN_VERSION, TractNNEF
from torch_to_nnef.log import set_lib_log_level
from torch_to_nnef.model_wrapper import unfold_model_io
from torch_to_nnef.nnef_graph import TorchToNGraphExtractor
from torch_to_nnef.nnef_io.writer import Writer as NNEFWriter
from torch_to_nnef.nnef_io.writer import (
    check_export_destination,
    export_destination,
    write_nnef_tensor,
    write_tensor_quantization_infos,
)
from torch_to_nnef.op.fragment import FRAGMENTS, Fragment
from torch_to_nnef.op.quantized import torch_qtensor_to_ntensor
from torch_to_nnef.tensor import (
    NamedTensor,
    OpaqueTensorRef,
    QTensor,
    apply_name_to_tensor_in_module,
    set_opaque_tensor_in_params_as_ref,
)
from torch_to_nnef.tensor.offload import OffloadedTensor
from torch_to_nnef.tensor.opaque import OpaqueTensor
from torch_to_nnef.torch_graph import harden_jit_for_export
from torch_to_nnef.torch_graph.ir_naming import (
    DEFAULT_VARNAME_SCHEME,
    VariableNamingScheme,
)
from torch_to_nnef.torch_graph.jit_utils import is_script_module
from torch_to_nnef.utils import (
    dedup_list,
    ensure_tuple_io,
    torch_safe_load,
    torch_version,
)

LOGGER = log.getLogger(__name__)


def _gather_extra_modules(
    load_extra_op_modules: T.Optional[T.List[str]],
    discover_extra_entrypoints: bool,
):
    mods: T.List[str] = []
    if load_extra_op_modules:
        mods.extend(load_extra_op_modules)
    env_mods = os.environ.get("TORCH_TO_NNEF_EXTRA_MODULES")
    if env_mods:
        mods.extend([m.strip() for m in env_mods.split(",") if m.strip()])
    if discover_extra_entrypoints:
        eps = importlib_metadata.entry_points()
        group: T.Iterable[T.Any]
        if hasattr(eps, "select"):
            group = eps.select(group="torch_to_nnef.extras")
        else:
            # importlib.metadata before 3.10 returned a plain dict.
            group = eps.get(  # type: ignore[attr-defined]
                "torch_to_nnef.extras", []
            )
        for ep in group:
            val: str = (
                getattr(ep, "value", None) or getattr(ep, "module", "") or ""
            )
            mod_path = val.split(":", 1)[0]
            if mod_path:
                mods.append(mod_path)
    return dedup_list(mods)


def _import_extra_modules(mods_to_import: T.List[str], strict: bool) -> None:
    if mods_to_import:
        LOGGER.debug("Extra-op handler modules to import: %s", mods_to_import)
    for mod in mods_to_import:
        try:
            importlib.import_module(mod)
            LOGGER.info("Loaded extra op module: %s", mod)
        except (ImportError, ModuleNotFoundError) as err:  # pragma: no cover
            msg = f"Failed to import extra op module '{mod}': {err}"
            if strict:
                raise T2NErrorInvalidArgument(msg) from err
            LOGGER.warning(msg)


def _infer_outputs_via_forward(
    model: torch.nn.Module,
    args: T.Tuple[T.Any, ...],
    skip_eager_forward: bool,
):
    args = ensure_tuple_io(args)

    # Lazy parameters materialize in this forward. Under inference mode they
    # would become inference tensors that can never be trained again.
    lazy = getattr(torch.nn.modules.lazy, "LazyModuleMixin", None)
    materializes = lazy is not None and any(
        isinstance(m, lazy) and m.has_uninitialized_params()
        for m in model.modules()
    )

    def _try_forward(_model, _args):
        with (
            select_model_mode_for_export(_model, TrainingMode.EVAL),
            torch.no_grad(),
            contextlib.nullcontext()
            if materializes
            else torch.inference_mode(),
        ):
            return _model(*_args)

    def _to_meta(a):
        if isinstance(a, torch.Tensor):
            return torch.empty_like(a, device="meta")
        return a

    if skip_eager_forward:
        try:
            return _try_forward(model, tuple(_to_meta(a) for a in args))
        except (
            RuntimeError,
            ValueError,
            TypeError,
            AttributeError,
            NotImplementedError,
        ) as err:
            raise T2NErrorInvalidArgument(
                "skip_eager_forward requested but meta forward failed; "
                "provide CPU/meta kernels for custom ops or disable "
                "the flag."
            ) from err

    try:
        return _try_forward(model, args)
    except (
        RuntimeError,
        ValueError,
        TypeError,
        AttributeError,
        NotImplementedError,
    ) as eager_err:
        try:
            outs = _try_forward(model, tuple(_to_meta(a) for a in args))
            LOGGER.info(
                "Eager forward failed; fell back to meta forward: %s", eager_err
            )
            return outs
        except (
            RuntimeError,
            ValueError,
            TypeError,
            AttributeError,
            NotImplementedError,
        ) as meta_err:
            raise eager_err from meta_err


def _has_data(tensor) -> bool:
    if isinstance(tensor, (OpaqueTensor, OpaqueTensorRef)):
        return False
    uninitialized = getattr(torch.nn.parameter, "UninitializedTensorMixin", ())
    if uninitialized and isinstance(tensor, uninitialized):
        return False
    if tensor.device.type == "meta":
        return False
    # Sparse and other layouts lack the comparison the restore relies on.
    if tensor.layout != torch.strided:
        return False
    try:
        # pylint: disable-next=import-outside-toplevel
        from torch._subclasses.fake_tensor import FakeTensor
    except ImportError:
        return True
    return not isinstance(tensor, FakeTensor)


def _snapshot_buffer_values(modules):
    """Copy each registered buffer once, before a forward may mutate it.

    The registered tensors stay in place, so attributes, views and parameters
    sharing them keep seeing one tensor. Only the buffer itself is copied,
    never the larger tensor it may be a view of. This holds one extra copy of
    the buffers for the duration of the export.
    """
    snapshots = {}
    with torch.no_grad():
        for module in modules:
            for value in module._buffers.values():
                if value is None or not _has_data(value):
                    continue
                if id(value) not in snapshots:
                    snapshots[id(value)] = (value, value.clone())
    return list(snapshots.values())


def _restore_buffer_values(snapshots) -> None:
    # Compare values rather than version counters: an update through
    # `.data` bypasses the counter, and inference tensors have none.
    for value, saved in snapshots:
        mode = (
            torch.inference_mode()
            if getattr(value, "is_inference", lambda: False)()
            else torch.no_grad()
        )
        # The artifact may already be published: a buffer that cannot be
        # restored is reported, not turned into a failed export.
        try:
            with mode:
                if (
                    value.shape != saved.shape
                    or value.dtype != saved.dtype
                    or value.device != saved.device
                ):
                    # The forward rebound the storage, e.g. through `.data`.
                    value.data = saved
                    continue
                try:
                    changed = not torch.equal(value, saved)
                except (RuntimeError, NotImplementedError):
                    # Some dtypes and devices lack eq; copying is still safe.
                    changed = True
                if changed:
                    value.copy_(saved)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            LOGGER.warning(
                "could not restore a %s buffer of shape %s after export: %s",
                value.dtype,
                tuple(value.shape),
                exc,
            )


@contextlib.contextmanager
def _preserve_model_state(model, snapshot_buffers: bool = True):
    """Keep original bindings, including aliases, without copying weights."""
    # Frozen ScriptModules can have no training attribute.
    modes = [
        (module, getattr(module, "training", None))
        for module in model.modules()
    ]
    mappings = [
        mapping
        for module, _ in modes
        for mapping in (module._parameters, module._buffers)
    ]
    slots = [(mapping, dict(mapping.items())) for mapping in mappings]
    # RNNBase caches parameter references outside the registration maps.
    # A forward with named weights can rebuild both lists during tracing.
    recurrent_caches = [
        (module, name, getattr(module, name))
        for module, _ in modes
        if isinstance(module, torch.nn.RNNBase)
        for name in ("_flat_weights", "_flat_weight_refs")
        if hasattr(module, name)
    ]
    trainable = [p for p in model.parameters() if p.requires_grad]
    # The eager forward can update buffers even when capture later fails.
    snapshots = (
        _snapshot_buffer_values(module for module, _ in modes)
        if snapshot_buffers
        else []
    )

    def restore_slots():
        for mapping, original in slots:
            # The forward may register a cache once and remember it did, so
            # keep new entries; only take off the exporter's name wrapper.
            for name, tensor in list(mapping.items()):
                if name not in original and isinstance(tensor, NamedTensor):
                    mapping[name] = tensor._fp_tensor
            for name, tensor in original.items():
                mapping[name] = tensor
        for module, name, cache in recurrent_caches:
            setattr(module, name, cache)

    def restore_grads():
        for param in trainable:
            # A lazy parameter materializes in the eager forward, under
            # inference mode, and an inference tensor cannot require grad.
            if not getattr(param, "is_inference", lambda: False)():
                param.requires_grad = True

    def restore_modes():
        # train() recurses and would overwrite mixed train/eval modes.
        for module, training in modes:
            if training is not None:
                module.training = training

    # ExitStack runs every step even when one raises, last registered first.
    def guarded(step, *args):
        # The artifact may already be published: report a step that fails
        # instead of turning a good export into an error.
        try:
            step(*args)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            LOGGER.warning(
                "could not restore model state after export: %s", exc
            )

    with contextlib.ExitStack() as restore:
        restore.callback(guarded, restore_modes)
        restore.callback(guarded, restore_grads)
        restore.callback(guarded, restore_slots)
        restore.callback(guarded, _restore_buffer_values, snapshots)
        for param in trainable:
            param.requires_grad = False
        yield


def export_model_to_nnef(
    model: torch.nn.Module,
    args,  # args pushed with *args in forward of module
    file_path_export: T.Union[Path, str],
    inference_target: InferenceTarget,
    input_names: T.Optional[T.List[str]] = None,
    output_names: T.Optional[T.List[str]] = None,
    compression_level: T.Optional[int] = 0,
    log_level: int = log.INFO,
    nnef_variable_naming_scheme: VariableNamingScheme = DEFAULT_VARNAME_SCHEME,
    check_io_names_qte_match: bool = True,
    debug_bundle_path: T.Optional[Path] = None,
    custom_extensions: T.Optional[T.List[str]] = None,
    allow_same_io_names: bool = False,
    auto_harden_jit: bool = True,
    load_extra_op_modules: T.Optional[T.List[str]] = None,
    discover_extra_entrypoints: bool = False,
    strict_extra_imports: bool = False,
    skip_eager_forward: bool = False,
    frontend: T.Union[Frontend, str] = Frontend.AUTO,
    export_dynamic_shapes=None,
) -> Path:
    """Main entrypoint of this library.

    Export any torch.nn.Module to NNEF file format archive

    Args:
        model: a nn.Module that have a `.forward` function
            with only tensor arguments and outputs
            (no tuple, list, dict or objects)
            Only this function will be serialized.
            Export uses temporary copies of ordinary registered buffers.
            The forward must not mutate parameters or opaque weights.

        args: a flat ordered list of tensors for each forward inputs of `model`
            this list can not be of dynamic size (at serialization it will be
            fixed to quantity of tensor provided)
            WARNING! tensor size in args will increase export time so take that
            in consideration for dynamic axes

        file_path_export: target path for the exported model.
            Accepted forms are:
            - ".../model.nnef" → base path; creates:
                • new or empty directory when `compression_level is None`
                • archive "model.nnef.tar" when `compression_level == 0`
                • archive "model.nnef.tgz" when `compression_level in 1..9`
            - ".../model.nnef.tgz" or ".../model.nnef.tar" → base name
              "model.nnef"; a directory when `compression_level is None`,
              otherwise an archive in the format the suffix names
              (`compression_level` then only sets the gzip level of .tgz;
              ".nnef.tar" with `compression_level` in 1..9 is rejected).
            Paths without a ".nnef" suffix are rejected.

        inference_target:
            can be `torch_to_nnef.TractNNEF` or `torch_to_nnef.KhronosNNEF`
            for each you can specify version targeted:
            - KhronosNNEF is the least maintained so far,
                and is checked against nnef-tools PyTorch interpreter
            - TractNNEF is our main focus at SONOS,
              it is checked against tract inference engine
              among key paramters there is
                feature_flags: Optional[Set[str]],
                that may contains tract specifics
                dynamic_axes: Optional
                  By default the exported model will have
                  the shapes of all input and output tensors set
                  to exactly match those given in args.
                  To specify axes of tensors as dynamic
                  (i.e. known only at runtime)
                  set dynamic_axes to a dict with schema:
                      KEY (str):
                        an input or output name. Each name must also
                        be provided in input_names or output_names.
                      VALUE (dict or list): If a dict, keys are axis indices
                        and values are axis names. If a list, each element is
                        an axis index.


        input_names: Optional list of names for args, it replaces
            variable inputs names traced from graph
            (if set it must have the same size as number of args)

        output_names: Optional list of names for outputs of `model.forward`,
            it replaces variable output names traced from graph
            (if set it must have the same size as number of outputs)

        compression_level: Optional[int] = 0
            If None, writes an uncompressed `.nnef` directory.
            If 0, writes an uncompressed tar archive `.nnef.tar`.
            If 1..9, writes a gzip-compressed tar archive `.nnef.tgz` with the
            given compression level.

        log_level: int,
            logger level for `torch_to_nnef` following Python
            standard logging level can be set to:
            INFO, WARN, DEBUG ...

        nnef_variable_naming_scheme:
            Possible choices NNEF variables naming schemes are:
            - "raw": Taking variable names from traced graph debugName directly
            - "natural_verbose": that try to provide nn.Module exported
              variable naming consistency
            - "natural_verbose_camel": that try to provide nn.Module exported
              variable naming consistency but with more consice camelCase
              variable pattern
            - "numeric": that try to be as concise as possible

        check_io_names_qte_match: (default: True)
            During the tracing process of the torch graph
            One or more input provided can be removed if not contributing to
            generate outputs while check_io_names_qte_match is True we ensure
            that this input and output quantity remain constant with numbers in
            `input_names` and `output_names`.

        debug_bundle_path: Optional[Path]
            if specified it should create an archive bundle with all needed
            information to allow easier debug.

        custom_extensions: Optional[List[str]]
            allow to add a set of extensions as defined in
            (https://registry.khronos.org/NNEF/specs/1.0/nnef-1.0.5.html)
            Useful to set specific extensions like for example:
            'extension tract_assert S >= 0'
            those assertion allows to add limitation on dynamic shapes
            that are not expressed in traced graph
            (like for example maximum number of tokens for an LLM)
        allow_same_io_names: bool
            by default input and output names must be different
            to avoid simplification of the graph that would
            merge those tensors silently.
            If you really want to have same names for inputs
            and outputs set this flag to True.
            Some libs like 'nvidia/nemo' use this pattern.
            (note that it only make sense if it's a no operation)

        frontend: Frontend or str (default: Frontend.AUTO)
            Frontend.AUTO captures with TorchScript (Frontend.JIT) while the
            installed torch can, and otherwise falls back, with a warning, to
            Frontend.TORCH_EXPORT, which it also picks when
            export_dynamic_shapes is not empty. Frontend.JIT raises on a torch
            without a TorchScript tracer for an eager module; a
            torch.jit.ScriptModule input needs no tracer.
            Use Frontend.TORCH_EXPORT for the experimental capture adapter
            (PyTorch >= 2.6). It shares the existing IR and lowering, rejects
            unsupported capture, and never falls back to JIT. Validate the
            saved input contract before runtime execution, including tensor
            value constraints on models with static input shapes.

        export_dynamic_shapes: optional tuple
            torch.export dynamic shape specifications for flattened inputs.
            Alternative to target.dynamic_axes, only with "torch_export"
            (which the default "auto" frontend then selects).
            Call validate_export_inputs before executing dynamic artifacts;
            Tract symbolic assertions are not runtime guards.

        auto_harden_jit: bool (default: True)
            When `model` is a `torch.jit.ScriptModule`, automatically
            run `harden_jit_for_export` to specialize its graph for the
            given example inputs (freeze + size folds + constant folds
            + tuple round-trip + data-dependent If fold). Each pass is
            a no-op on graphs that don't carry the relevant pattern, so
            the wrapper is safe to apply unconditionally; turn it off
            to drive the chain manually for fine-grained control.

        load_extra_op_modules: Optional[List[str]]
            Optional list of Python module paths to import before
            tracing/export. Importing a module that calls
            `torch_to_nnef.op.extras.register("<name>")` registers a
            handler for `t2n_extra::<name>` custom ops so they are
            translated during export. You can also provide the same list
            via the `TORCH_TO_NNEF_EXTRA_MODULES` environment variable
            (comma-separated).

        discover_extra_entrypoints: bool (default: False)
            Auto-discover and import installed plugins that declare a
            Python entry point under the `torch_to_nnef.extras` group. The
            entry point value should be a module path that performs the
            `extras.register` calls on import.

        strict_extra_imports: bool (default: False)
            If True, fail the export when an extra-op module fails to import
            (from `load_extra_op_modules`, env var, or entry points). When
            False, log a warning and continue.

        skip_eager_forward: bool (default: False)
            Skip running a real eager forward to infer outputs and attempt a
            meta-only forward instead (meta tensors). When False, exporter runs
            an eager forward and falls back to a meta forward if the eager run
            fails (e.g., a `t2n_extra` op lacks a CPU kernel).

    Returns:
        Path: the path to the exported artifact.
            - If `compression_level is None`: returns the
              `.nnef` directory path.
            - If `compression_level == 0`: returns the
              `.nnef.tar` archive path.
            - If `compression_level in 1..9`: returns the
              `.nnef.tgz` archive path.

    Raises:
        torch_to_nnef.exceptions.T2NError
            If something fail during the export process we try to provide
            dedicated exceptions (easier to control programmatically)

    Examples:
        For example this function can be used to export
        as simple perceptron model:

        >>> import os
        >>> import tarfile
        >>> import tempfile
        >>> from torch import nn
        >>> mod = nn.Sequential(nn.Linear(1, 5), nn.ReLU())
        >>> export_path = tempfile.mktemp(suffix=".nnef.tgz")
        >>> inference_target = TractNNEF.latest()
        >>> _ = export_model_to_nnef(
        ...   mod,
        ...   torch.rand(3, 1),
        ...   export_path,
        ...   inference_target,
        ...   compression_level=0,
        ...   input_names=["inp"],
        ...   output_names=["out"]
        ... )
        >>> os.chdir(export_path.rsplit("/", maxsplit=1)[0])
        >>> tarfile.open(export_path).extract("graph.nnef")
        >>> "graph network(inp) -> (out)" in open("graph.nnef").read()
        True

    """
    try:
        frontend = Frontend(frontend)
    except (ValueError, TypeError) as exc:
        raise T2NErrorInvalidArgument(
            f"Unknown frontend: {frontend!r}"
        ) from exc
    # an empty spec asks for no dynamic shapes, as resolve_frontend reads it
    if not export_dynamic_shapes:
        export_dynamic_shapes = None
    frontend = resolve_frontend(frontend, model, export_dynamic_shapes)
    if frontend == Frontend.JIT and export_dynamic_shapes is not None:
        raise T2NErrorInvalidArgument(
            "export_dynamic_shapes requires frontend='torch_export'"
        )
    if isinstance(file_path_export, str):
        file_path_export = Path(file_path_export)
    set_lib_log_level(log_level)
    if isinstance(input_names, KeysView):
        input_names = list(input_names)
    if isinstance(output_names, KeysView):
        output_names = list(output_names)
    args = tuple(args) if isinstance(args, ValuesView) else args
    # Normalise single-Tensor inputs to a tuple immediately to keep IO handling
    # consistent across torch versions and tracing paths.
    args = ensure_tuple_io(args)

    if custom_extensions is not None and not isinstance(
        custom_extensions, list
    ):
        raise T2NErrorInvalidArgument(
            "custom extensions should be a list, because some extensions "
            "may be order sensitive (in tract)."
        )

    LOGGER.info(
        "start parse PyTorch model to be exported at %s", file_path_export
    )
    if not any(s == ".nnef" for s in file_path_export.suffixes):
        raise T2NErrorInvalidArgument(
            "`file_path_export` should end with '.nnef', '.nnef.tar' or"
            f" '.nnef.tgz', but found: {file_path_export.suffixes}"
        )
    if file_path_export.suffix == ".tar" and compression_level:
        raise T2NErrorInvalidArgument(
            "`file_path_export` ends with '.tar' (uncompressed archive) but"
            f" compression_level={compression_level} was requested: use"
            " '.nnef.tgz' to compress, or compression_level=0"
        )
    nnef_exp_file_path, archive_format = _compute_archive_settings(
        file_path_export, compression_level
    )
    # Fail before tracing, which can take minutes on large models.
    check_export_destination(
        *export_destination(
            nnef_exp_file_path, compression_level, archive_format
        )
    )

    _check_io_names(input_names, output_names, allow_same_io_names)

    # Optionally load external custom-op handler modules. Handlers registered
    # via `torch_to_nnef.op.extras.register` become available once their
    # defining module is imported. This can be driven via the function
    # parameter or the `TORCH_TO_NNEF_EXTRA_MODULES` environment variable
    # (comma-separated list of module paths).
    mods_to_import: T.List[str] = []
    # Disallow custom-op module usage on legacy torch versions that don't
    # expose the `torch.library` surface (authors often define ops at import).
    supports_t2n_custom = (
        torch_version() >= "2.0.0"
        and hasattr(torch, "library")
        and hasattr(torch.library, "Library")
    )
    if not supports_t2n_custom:
        requested = (
            bool(load_extra_op_modules)
            or bool(os.environ.get("TORCH_TO_NNEF_EXTRA_MODULES"))
            or bool(discover_extra_entrypoints)
        )
        if requested:
            raise T2NErrorInvalidArgument(
                "Custom-op handler modules requested but torch < 2.0.0 or "
                "missing torch.library API. Upgrade torch or run without "
                "custom-op modules."
            )
    mods_to_import = _gather_extra_modules(
        load_extra_op_modules, discover_extra_entrypoints
    )
    _import_extra_modules(mods_to_import, strict_extra_imports)

    # torch.export traces on fake tensors, so with no eager forward nothing
    # touches the real buffers and copying them would only cost memory. An
    # output check may still run the real model to get reference outputs.
    with _preserve_model_state(
        model,
        snapshot_buffers=not (
            frontend == Frontend.TORCH_EXPORT
            and skip_eager_forward
            and not getattr(inference_target, "check_io", False)
        ),
    ):
        # Auto-apply the JIT-only export hardening chain when the input is
        # a `torch.jit.ScriptModule`. The chain is a no-op on already-clean
        # graphs, so the only cost on a well-behaved JIT artifact is the
        # graph walk; on artifacts whose Python source isn't on the import
        # path (e.g. `silero_vad.jit`) it's the difference between a
        # successful export and a `ModuleNotFoundError`. Opt out via
        # `auto_harden_jit=False` to drive the chain manually.
        if (
            frontend == Frontend.JIT
            and auto_harden_jit
            and is_script_module(model)
        ):
            LOGGER.info(
                "Detected torch.jit.ScriptModule; auto-applying "
                "harden_jit_for_export. Pass auto_harden_jit=False to "
                "drive the chain manually."
            )
            model = harden_jit_for_export(model, args)

        # Run forward once to capture outputs under safe modes
        if frontend == Frontend.TORCH_EXPORT and skip_eager_forward:
            # pylint: disable-next=import-outside-toplevel
            from torch_to_nnef.torch_graph.export_weights import (
                fake_model_weights,
            )

            with fake_model_weights(model, ensure_tuple_io(args)) as (
                fake_args,
                _,
            ):
                outs = _infer_outputs_via_forward(model, fake_args, False)
        else:
            outs = _infer_outputs_via_forward(model, args, skip_eager_forward)
        # Normalize and validate IO names and shapes
        apply_name_to_tensor_in_module(model)
        outs = ensure_tuple_io(outs)

        with (
            _unsupported_module_alerter(inference_target),
            select_model_mode_for_export(model, TrainingMode.EVAL),
        ):
            model_info = _unfold_and_prepare_model_io(
                model, args, outs, input_names, output_names
            )
            input_names = model_info.input_names
            output_names = model_info.output_names

            (
                nnef_graph,
                active_custom_extensions,
                active_custom_fragments,
            ) = _build_nnef_graph_and_fragments(
                model_info,
                model,
                inference_target,
                nnef_variable_naming_scheme,
                check_io_names_qte_match,
                input_names,
                output_names,
                custom_extensions,
                frontend=frontend,
                export_dynamic_shapes=export_dynamic_shapes,
            )

            writer = NNEFWriter(
                compression=compression_level,
                fragments=active_custom_fragments,
                generate_custom_fragments=False,
                extensions=list(active_custom_extensions),
                version_custom_fragments=None,
                inference_target=inference_target,
                archive_format=archive_format,
                export_contract=getattr(nnef_graph, "export_contract", None),
            )
            with (
                writer.stage(nnef_graph, nnef_exp_file_path) as (
                    staged,
                    exported_filepath,
                ),
                _fixed_backend(),
            ):
                try:
                    inference_target.post_export(
                        model_info,
                        nnef_graph,
                        staged,
                        debug_bundle_path=debug_bundle_path,
                    )
                except Exception:
                    # Errors name the staged copy, which is deleted on exit.
                    LOGGER.error(
                        "export verification failed: nothing was published to"
                        " %s and the staged artifact %s is removed%s",
                        exported_filepath,
                        staged,
                        ""
                        if debug_bundle_path
                        else "; pass debug_bundle_path to keep a copy",
                    )
                    raise
            _log_extensions_and_success(
                active_custom_extensions, inference_target, exported_filepath
            )
    return exported_filepath


def _unfold_and_prepare_model_io(
    model: torch.nn.Module,
    args: T.Tuple[T.Any, ...],
    outs: T.Tuple[T.Any, ...],
    input_names: T.Optional[T.List[str]],
    output_names: T.Optional[T.List[str]],
):
    """Unfold IO structures and set opaque tensor params as references."""
    set_opaque_tensor_in_params_as_ref(model)
    model_info = unfold_model_io(model, args, outs, input_names, output_names)
    return model_info


def _build_nnef_graph_and_fragments(
    model_info,
    model: torch.nn.Module,
    inference_target: InferenceTarget,
    nnef_variable_naming_scheme: VariableNamingScheme,
    check_io_names_qte_match: bool,
    input_names: T.Optional[T.List[str]],
    output_names: T.Optional[T.List[str]],
    custom_extensions: T.Optional[T.List[str]],
    frontend: Frontend = Frontend.JIT,
    export_dynamic_shapes=None,
):
    """Build the NNEF graph, collect active extensions and fragments."""
    inference_target.pre_trace(model, input_names, output_names)

    ir_graph = None
    if frontend == Frontend.TORCH_EXPORT:
        # Import lazily: the JIT path remains usable on old PyTorch releases.
        # pylint: disable-next=import-outside-toplevel
        from torch_to_nnef.torch_graph.export_frontend import capture_export_ir

        ir_graph = capture_export_ir(
            model_info.model,
            model_info.flat_inputs,
            input_names,
            output_names,
            inference_target,
            dynamic_shapes=export_dynamic_shapes,
            naming_scheme=nnef_variable_naming_scheme,
        )

    if ir_graph is not None:
        inference_target = copy(inference_target)
        inference_target.dynamic_axes = ir_graph.shape_contract.axes

    graph_extractor = TorchToNGraphExtractor(
        model_info.model,
        model_info.flat_inputs,
        inference_target=inference_target,
        nnef_variable_naming_scheme=nnef_variable_naming_scheme,
        check_io_names_qte_match=check_io_names_qte_match,
        forced_inputs_names=input_names,
        forced_outputs_names=output_names,
        ir_graph=ir_graph,
    )
    nnef_graph = graph_extractor.parse()

    active_custom_extensions = _get_active_custom_extensions(graph_extractor)
    if ir_graph is not None:
        # Input expressions may be derived, not bare symbol names. Apply the
        # capture contract directly rather than declaring expressions as names.
        inference_target.dynamic_axes = {}
    inference_target.post_trace(nnef_graph, active_custom_extensions)
    if ir_graph is not None:
        ir_graph.shape_contract.apply(nnef_graph, active_custom_extensions)
        nnef_graph.export_contract = ir_graph.shape_contract.manifest()
        if (
            ir_graph.shape_contract.axes
            or ir_graph.shape_contract.data_conditions
        ):
            LOGGER.warning(
                "Experimental torch_export: call validate_export_inputs "
                "before execution; tract_assert is not a runtime guard. "
                "The shape contract is stored in export_contract.json."
            )
    if custom_extensions is not None:
        active_custom_extensions = dedup_list(
            active_custom_extensions + custom_extensions
        )

    active_custom_fragments = inference_target.specific_fragments(model)
    active_custom_fragments.update(
        _get_active_custom_fragments(graph_extractor)
    )
    del graph_extractor
    return nnef_graph, active_custom_extensions, active_custom_fragments


def _compute_archive_settings(
    file_path_export: Path, compression_level: T.Optional[int]
) -> T.Tuple[Path, T.Optional[str]]:
    """Decide writer path and archive format."""
    nnef_exp_file_path = _real_export_path(file_path_export, compression_level)
    original_suffixes = file_path_export.suffixes
    wants_tgz = any(s == ".tgz" for s in original_suffixes)
    wants_tar = file_path_export.suffix == ".tar"
    archive_format = None
    if compression_level is not None:
        if wants_tgz:
            archive_format = "tgz"
        elif wants_tar:
            archive_format = "tar"
        else:
            archive_format = (
                "tgz"
                if (compression_level and compression_level > 0)
                else "tar"
            )
    return nnef_exp_file_path, archive_format


def _log_extensions_and_success(
    active_custom_extensions, inference_target, nnef_exp_file_path: Path
) -> None:
    if "tract_registry tract_onnx" in active_custom_extensions:
        LOGGER.warning(
            "This export uses nonzero-based selection and requires the "
            "tract_onnx registry. Enable --nnef-tract-onnx in the Tract CLI "
            "or register tract-onnx-opl in your custom runtime."
        )
    if len(active_custom_extensions) > 0:
        LOGGER.info(
            (
                "The exported NNEF model need special custom extensions "
                "such as %s, be sure to use the inference engine you "
                "specified: %s"
            ),
            active_custom_extensions,
            inference_target,
        )
    LOGGER.info(
        "model exported successfully as NNEF at: %s", nnef_exp_file_path
    )


def _check_io_names(
    input_names: T.Optional[T.List[str]],
    output_names: T.Optional[T.List[str]],
    allow_same_io_names: bool = False,
):
    if input_names and len(set(input_names)) != len(input_names):
        raise T2NErrorInvalidArgument(
            "Each str in input_names must be different"
        )

    if output_names and len(set(output_names)) != len(output_names):
        raise T2NErrorInvalidArgument(
            "Each str in output_names must be different"
        )

    if (
        input_names
        and output_names
        and len(set(output_names + input_names))
        != len(input_names + output_names)
    ):
        collisions = sorted(set(input_names).intersection(set(output_names)))
        if allow_same_io_names:
            LOGGER.warning(
                "Input and output names overlap: %s. This may cause variable "
                "shadowing in inference engines, leading to misbinding, "
                "incorrect dynamic-shape facts, or optimizer "
                "mis-simplification. "
                "Prefer distinct IO names or rename outputs at export.",
                collisions,
            )
        else:
            raise T2NErrorInvalidArgument(
                "input_names and output_names must be different "
                "(else it could lead to wrong simplification of the graph)"
            )


def _real_export_path(
    file_path_export: Path, compression_level: T.Optional[int] = None
) -> Path:
    """Canonicalize the working export path used by the NNEF writer.

    If the target path ends with `.tgz` or `.tar` (i.e., a user passed
    `.../model.nnef.tgz` or `.../model.nnef.tar`),
    always treat it as the base `.../model.nnef` path for the writer, regardless
    of `compression_level`. This lets callers use the suffix to express intent
    for the final artifact format, while the writer always receives the base
    directory path (it appends the archive extension itself).
    """
    nnef_exp_file_path = Path(file_path_export)
    # Strip only the last suffix if it's an archive extension
    # (e.g., model.nnef.tgz -> model.nnef, model.nnef.tar -> model.nnef)
    if nnef_exp_file_path.suffix in (".tgz", ".tar"):
        nnef_exp_file_path = nnef_exp_file_path.with_suffix("")
    return nnef_exp_file_path


def _get_active_custom_extensions(graph_extractor):
    return dedup_list(
        [
            ext
            for _ in graph_extractor.activated_custom_fragment_keys
            for ext in (FRAGMENTS[_] if isinstance(_, str) else _).extensions
        ]
    )


def _get_active_custom_fragments(graph_extractor):
    active_custom_fragments = {}
    for _ in graph_extractor.activated_custom_fragment_keys:
        if isinstance(_, Fragment):
            active_custom_fragments[_.name] = _.definition
        else:
            active_custom_fragments[_] = FRAGMENTS[_].definition
    return active_custom_fragments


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


@contextlib.contextmanager
def _unsupported_module_alerter(inference_target: InferenceTarget):
    """Temporarily raise for unsupported nn.utils.rnn utilities.

    Notes:
    - This performs a process-wide monkeypatch during export and restores
      originals on exit. It is not thread-safe; avoid concurrent exports.
    - The patching only applies when targeting TractNNEF.
    """

    class UnsupportedRaise:
        def __init__(self, msg) -> None:
            self.msg = msg

        def __call__(self, *args: T.Any, **kwds: T.Any) -> T.Any:
            raise T2NErrorNotImplemented(self.msg)

    orig_pack = None
    orig_pad = None
    did_patch_pack = False
    did_patch_pad = False

    if isinstance(inference_target, TractNNEF):
        # Patch pack_padded_sequence
        rnnmod = getattr(torch.nn.utils, "rnn", None)
        if rnnmod is not None and hasattr(rnnmod, "pack_padded_sequence"):
            orig_pack = rnnmod.pack_padded_sequence
            rnnmod.pack_padded_sequence = UnsupportedRaise(
                "'nn.utils.rnn.pack_padded_sequence' not supported by "
                "tract yet. Contribution welcome."
            )
            did_patch_pack = True
        # Patch pad_packed_sequence
        if rnnmod is not None and hasattr(rnnmod, "pad_packed_sequence"):
            orig_pad = rnnmod.pad_packed_sequence
            rnnmod.pad_packed_sequence = UnsupportedRaise(
                "'nn.utils.rnn.pad_packed_sequence' not supported by tract yet."
                " Contribution welcome."
            )
            did_patch_pad = True
    try:
        yield
    finally:
        if isinstance(inference_target, TractNNEF):
            rnnmod = getattr(torch.nn.utils, "rnn", None)
            if rnnmod is not None:
                if did_patch_pack and orig_pack is not None:
                    rnnmod.pack_padded_sequence = orig_pack
                if did_patch_pad and orig_pad is not None:
                    rnnmod.pad_packed_sequence = orig_pad


@contextlib.contextmanager
def _fixed_backend():
    """Controled backend in order to limit volatility of kernel selection.

    Useful in case of checks between PyTorch and targeted inference
    outputs.

    """
    if torch_version() >= "2.3.0":
        # pylint: disable-next=import-outside-toplevel
        from torch.nn.attention import SDPBackend, sdpa_kernel

        kwargs = {}
        if torch_version() >= "2.6.0":
            kwargs["set_priority"] = True

        with sdpa_kernel(
            [SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION], **kwargs
        ):
            yield None
    else:
        yield None
