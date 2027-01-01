"""Coordinate PyTorch model capture, NNEF serialization and verification."""

import contextlib
import logging as log
import typing as T
from collections.abc import KeysView, ValuesView
from copy import copy
from enum import Enum
from pathlib import Path

import torch
from torch.onnx import TrainingMode  # type: ignore
from torch.onnx.utils import select_model_mode_for_export  # type: ignore

from torch_to_nnef.exceptions import (
    T2NErrorInvalidArgument,
    T2NErrorKhronosInterpreterDiffValue,
    T2NErrorKhronosNNEFModuleLoad,
    T2NErrorNotImplemented,
    T2NErrorTract,
    T2NErrorTractCheckUnsupported,
    T2NErrorTractDownload,
)
from torch_to_nnef.frontend import Frontend, resolve_frontend
from torch_to_nnef.inference_target import InferenceTarget
from torch_to_nnef.inference_target.tract import TractNNEF
from torch_to_nnef.log import set_lib_log_level
from torch_to_nnef.model_wrapper import (
    check_io_names,
    infer_outputs_via_forward,
    isolated_module_view,
    module_view_isolates,
    temporary_module_state,
    unfold_model_io,
)
from torch_to_nnef.nnef_graph import TorchToNGraphExtractor
from torch_to_nnef.nnef_io.publication import (
    OnCheckFailure,
    check_export_destination,
    keep_failed_export,
)
from torch_to_nnef.nnef_io.tensor_export import (
    export_tensors_from_disk_to_nnef,
    export_tensors_to_nnef,
    iter_torch_tensors_from_disk,
)
from torch_to_nnef.nnef_io.writer import Writer as NNEFWriter
from torch_to_nnef.nnef_io.writer import (
    compute_archive_settings,
    export_destination,
)
from torch_to_nnef.op.loader import load_extra_ops
from torch_to_nnef.tensor import (
    apply_name_to_tensor_in_module,
    set_opaque_tensor_in_params_as_ref,
)
from torch_to_nnef.tensor.model_state import (
    BufferRestore,
    preserve_model_state,
)
from torch_to_nnef.torch_graph import harden_jit_for_export
from torch_to_nnef.torch_graph.ir_naming import (
    DEFAULT_VARNAME_SCHEME,
    VariableNamingScheme,
)
from torch_to_nnef.torch_graph.jit_utils import is_script_module
from torch_to_nnef.utils import (
    dedup_list,
    ensure_tuple_io,
    torch_version,
)

__all__ = [
    "export_model_to_nnef",
    "export_tensors_from_disk_to_nnef",
    "export_tensors_to_nnef",
    "iter_torch_tensors_from_disk",
]

LOGGER = log.getLogger(__name__)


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
    on_check_failure: T.Union[OnCheckFailure, str] = OnCheckFailure.KEEP,
    restore_buffers: T.Union[BufferRestore, str] = BufferRestore.ON_WRITE,
) -> Path:
    """Main entrypoint of this library.

    Export any torch.nn.Module to NNEF file format archive

    Args:
        model: a nn.Module that have a `.forward` function
            with only tensor arguments and outputs
            (no tuple, list, dict or objects)
            Only this function will be serialized.
            Export uses temporary copies of ordinary registered buffers
            (see `restore_buffers`). The forward must not mutate parameters
            or opaque weights.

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
            information to allow easier debug. Keep the bundle and its
            unpacked directory outside the export destination.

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

        restore_buffers: BufferRestore or str
            (default: BufferRestore.ON_WRITE)
            How buffer values the export's forward passes change in place
            (step counters, streaming state, caches) are restored afterwards.
            BufferRestore.ON_WRITE copies a buffer only when an operation is
            about to write to it, so large read-only buffers such as GPTQ or
            AWQ quantized weights cost no memory. BufferRestore.COPY copies
            every buffer up front, for forwards that write through numpy or a
            C extension, which ON_WRITE cannot see. BufferRestore.OFF copies
            nothing and leaves written values in the model. Gradient flags
            and training modes are restored in every case, and so are the
            registrations the exporter wraps or swaps. Python side effects
            of the forward stay as after any call: attributes it sets,
            child modules it creates and tensors it assigns over a buffer.

        on_check_failure: OnCheckFailure or str (default: OnCheckFailure.KEEP)
            What happens to the artifact when the inference target's output
            check (such as `check_io`) fails. The export raises either way
            and never publishes to `file_path_export`.
            OnCheckFailure.KEEP publishes it beside the destination with a
            `.check-failed` marker before `.nnef`, for example
            `model.check-failed.nnef.tgz`, replacing an earlier failed
            archive; a nonempty failed directory moves to the next name,
            such as `model.check-failed_1.nnef`. If it cannot be kept (a
            read-only parent, or staging on another device), it is removed
            with a warning. OnCheckFailure.DISCARD always removes it.
            Serialization failures always remove the incomplete artifact.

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
    frontend = _parse_enum(Frontend, frontend, "frontend")
    # an empty spec asks for no dynamic shapes, as resolve_frontend reads it
    if not export_dynamic_shapes:
        export_dynamic_shapes = None
    frontend = resolve_frontend(frontend, model, export_dynamic_shapes)
    if frontend == Frontend.JIT and export_dynamic_shapes is not None:
        raise T2NErrorInvalidArgument(
            "export_dynamic_shapes requires frontend='torch_export'"
        )
    on_check_failure = _parse_enum(
        OnCheckFailure, on_check_failure, "on_check_failure"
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
    nnef_exp_file_path, archive_format = compute_archive_settings(
        file_path_export, compression_level
    )
    # Fail before tracing, which can take minutes on large models.
    destination, kind = export_destination(
        nnef_exp_file_path, compression_level, archive_format
    )
    check_export_destination(destination, kind)
    if debug_bundle_path is not None:
        debug_bundle_path = Path(debug_bundle_path)
        # Tract also creates an unpacked directory before packing a bundle.
        paths = [debug_bundle_path]
        if isinstance(inference_target, TractNNEF):
            paths.append(debug_bundle_path.with_suffix(""))
        if any(
            path.resolve().is_relative_to(destination.resolve())
            for path in paths
        ):
            raise T2NErrorInvalidArgument(
                f"debug_bundle_path must be outside {destination}"
            )

    check_io_names(input_names, output_names, allow_same_io_names)

    load_extra_ops(
        load_extra_op_modules, discover_extra_entrypoints, strict_extra_imports
    )

    # torch.export traces on fake tensors, so with no eager forward nothing
    # touches the real buffers and copying them would only cost memory. An
    # output check may still run the real model to get reference outputs,
    # and a model the view cannot isolate runs its probe on itself.
    fake_weights = frontend == Frontend.TORCH_EXPORT and skip_eager_forward
    isolate = fake_weights and module_view_isolates(model)
    buffer_restore = _resolve_buffer_restore(
        restore_buffers,
        runs_real_model=not isolate
        or getattr(inference_target, "check_io", False),
    )
    # Enter the writer only once the graph is ready, but exit it last.
    # A failure while leaving eval mode must discard the staged artifact.
    with (
        contextlib.ExitStack() as publication,
        preserve_model_state(
            model, buffer_restore=buffer_restore
        ) as model_state,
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
            # Folding interprets the graph on the caller's buffers: copy
            # them on their first write, as during the eager probe.
            with model_state.watch_writes():
                model = harden_jit_for_export(model, args)

        model, outs = _probe_outputs(
            model,
            args,
            fake_weights=fake_weights,
            isolate=isolate,
            skip_eager_forward=skip_eager_forward,
            model_state=model_state,
        )
        apply_name_to_tensor_in_module(model)
        outs = ensure_tuple_io(outs)

        with (
            _unsupported_module_alerter(inference_target),
            select_model_mode_for_export(model, TrainingMode.EVAL),
        ):
            set_opaque_tensor_in_params_as_ref(model)
            model_info = unfold_model_io(
                model, args, outs, input_names, output_names
            )
            input_names = model_info.input_names
            output_names = model_info.output_names

            # PyTorch 2.6 can set initialization flags during capture.
            # Discard them before running a real reference forward.
            capture_state = (
                temporary_module_state(model)
                if fake_weights and not isolate
                else contextlib.nullcontext()
            )
            with capture_state:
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
            staged, exported_filepath = publication.enter_context(
                writer.stage(nnef_graph, nnef_exp_file_path)
            )
            with _fixed_backend():
                try:
                    inference_target.post_export(
                        model_info,
                        nnef_graph,
                        staged,
                        debug_bundle_path=debug_bundle_path,
                    )
                except Exception as exc:
                    _handle_check_failure(
                        exc,
                        on_check_failure,
                        staged,
                        exported_filepath,
                        debug_bundle_path,
                    )
                    raise
    _log_extensions_and_success(
        active_custom_extensions, inference_target, exported_filepath
    )
    return exported_filepath


def _probe_outputs(
    model,
    args,
    fake_weights: bool,
    isolate: bool,
    skip_eager_forward: bool,
    model_state,
):
    """Run forward once to capture outputs under safe modes.

    Returns the module to capture, which is an isolated view when the
    probe ran on fake weights through one, and the probe outputs.
    """
    if not fake_weights:
        # The eager probe is the only forward on plain buffers: copy them
        # on their first write there. Later passes run on NamedTensors,
        # which clone an operand an op writes to, and copy views of it, so
        # their writes stay off the real buffers.
        with model_state.watch_writes():
            outs = infer_outputs_via_forward(
                model,
                args,
                skip_eager_forward,
                inference_mode=model_state.read_only_inference_buffers,
            )
        # New trainable children the forward created are tracked too.
        model_state.track_new_state()
        return model, outs

    # Fake weights write nothing real, and the capture and the output
    # check run on NamedTensors: no buffer needs a copy here.
    # pylint: disable-next=import-outside-toplevel
    from torch_to_nnef.torch_graph.export_weights import fake_model_weights

    if not isolate:
        # A forward closing over the caller's module would bypass a view's
        # fake weights and run real ones. Probe the model itself instead:
        # fake_model_weights restores the weights it swaps, and the caller
        # keeps buffer snapshots on for this case.
        with (
            temporary_module_state(model),
            fake_model_weights(model, args) as (fake_args, _),
        ):
            outs = infer_outputs_via_forward(model, fake_args, False)
        model_state.track_new_state()
        return model, outs

    # Neither the probe nor capture may retain fake registrations or
    # initialization flags on the caller or on the other pass.
    probe = isolated_module_view(model)
    with fake_model_weights(probe, args) as (fake_args, _):
        outs = infer_outputs_via_forward(probe, fake_args, False)
    del probe
    return isolated_module_view(model), outs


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

    active_custom_extensions, definitions = graph_extractor.active_fragments()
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
    active_custom_fragments.update(definitions)
    del graph_extractor
    return nnef_graph, active_custom_extensions, active_custom_fragments


_E = T.TypeVar("_E", bound=Enum)


def _parse_enum(kind: T.Type[_E], value, name: str) -> _E:
    """Accept an enum member or its string value, naming valid choices."""
    try:
        return kind(value)
    except (ValueError, TypeError) as exc:
        raise T2NErrorInvalidArgument(
            f"Unknown {name}: {value!r}, expected one of"
            f" {[member.value for member in kind]}"
        ) from exc


def _resolve_buffer_restore(
    restore_buffers, runs_real_model: bool
) -> BufferRestore:
    """Validate the setting, and skip tracking when nothing can write."""
    buffer_restore = _parse_enum(
        BufferRestore, restore_buffers, "restore_buffers"
    )
    # torch.export with no eager forward traces on fake tensors, so the real
    # buffers are never written. An output check still runs the real model
    # for its reference outputs.
    return buffer_restore if runs_real_model else BufferRestore.OFF


def _is_check_failure(exc: BaseException) -> bool:
    """Tell whether the output check ran and rejected the artifact.

    Other errors, such as a failed Tract download, a missing binary or a
    bug, mean that no check ran: the artifact is unverified, not failed.
    """
    if isinstance(exc, (T2NErrorTractDownload, T2NErrorTractCheckUnsupported)):
        return False
    return isinstance(
        exc,
        (
            T2NErrorTract,
            T2NErrorKhronosNNEFModuleLoad,
            T2NErrorKhronosInterpreterDiffValue,
        ),
    )


def _handle_check_failure(
    exc: BaseException,
    on_check_failure: OnCheckFailure,
    staged: Path,
    exported_filepath: Path,
    debug_bundle_path: T.Optional[Path],
) -> None:
    """Keep or discard an artifact that failed verification, and say so."""
    if not _is_check_failure(exc):
        message = (
            f"export could not be verified: nothing was published to"
            f" {exported_filepath} and the staged artifact {staged} is"
            " removed"
        )
        LOGGER.error(message)
        if hasattr(exc, "add_note"):
            exc.add_note(message)
        return
    kept = None
    if on_check_failure == OnCheckFailure.KEEP:
        kept = keep_failed_export(staged, exported_filepath)
    if kept is not None:
        message = (
            f"export verification failed: nothing was published to"
            f" {exported_filepath}; the unverified artifact is kept at {kept}"
        )
    else:
        # Errors name the staged copy, which is deleted on exit.
        message = (
            f"export verification failed: nothing was published to"
            f" {exported_filepath} and the staged artifact {staged} is removed"
        )
        if on_check_failure == OnCheckFailure.DISCARD:
            message += "; pass on_check_failure='keep' to keep it"
        if not debug_bundle_path:
            message += "; pass debug_bundle_path to keep a replayable copy"
    LOGGER.error(message)
    # Logs can be muted by log_level: the error itself names the outcome.
    if hasattr(exc, "add_note"):
        exc.add_note(message)


def _log_extensions_and_success(
    active_custom_extensions, inference_target, nnef_exp_file_path: Path
) -> None:
    if "tract_registry tract_onnx" in active_custom_extensions:
        LOGGER.warning(
            "This export requires the "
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
