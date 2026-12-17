"""Joint export of multimodal transformer models to NNEF.

A multimodal model is exported as two (or more) coordinated NNEF graphs:

- the decoder graph (the existing :class:`LLMExporter` path) which consumes
  modality embeddings as inputs, and
- one encoder graph per modality (vision tower / audio tower + projector) which
  produces those embeddings from raw modality input.

The graphs share an
:class:`~torch_to_nnef_llm.models.handlers.base.EmbeddingContract` and are tied
together at export time by a ``multimodal.json`` manifest so a downstream
runtime can chain them.
"""

import copy
import inspect
import json
import logging
import typing as T
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import torch

from torch_to_nnef.exceptions import T2NErrorConsistency, T2NErrorMisuse
from torch_to_nnef.export import export_model_to_nnef
from torch_to_nnef.inference_target.tract import (
    TractCheckTolerance,
    TractNNEF,
)
from torch_to_nnef.torch_graph.ir_naming import VariableNamingScheme
from torch_to_nnef_llm.config import DtypeStr, ExportDirStruct
from torch_to_nnef_llm.exporter import (
    DEFAULT_HF_DOWNLOAD_N_RETRIES,
    HALF_TYPES,
    LM_VAR_SCHEME,
    TYPE_OPTIONAL_DEVICE_MAP,
    LLMExporter,
    _check_quantize_moe_experts,
    _normalize_dump_kwargs,
    _resolve_attn_implementation,
    mark_moe_experts_from_options,
)
from torch_to_nnef_llm.models.base import BaseEncoder, update_forward_signature
from torch_to_nnef_llm.models.handlers import (
    EmbeddingContract,
    EncoderHandler,
    MultiModalArchitectureHandler,
    get_encoder_handlers,
)

LOGGER = logging.getLogger(__name__)

#: Manifest filename tying the encoder graphs to the decoder graph.
MANIFEST_NAME = "multimodal.json"

#: Sub-directory holding the decoder graph inside the export directory.
DECODER_DIRNAME = "decoder"

#: Above this parameter count, ``check_io`` roughly doubles peak RAM (the torch
#: model stays resident while the tract subprocess loads the NNEF), so we warn.
LARGE_MODEL_CHECK_IO_WARN_PARAMS = 2_000_000_000

#: tract check tolerances ordered loosest-last. Encoders/fp16 need a looser
#: preset than the decoder default, but we never *tighten* below a tolerance the
#: caller explicitly chose, so overrides take the looser of the two.
_TOLERANCE_BY_LOOSENESS = (
    TractCheckTolerance.EXACT,
    TractCheckTolerance.APPROXIMATE,
    TractCheckTolerance.CLOSE,
    TractCheckTolerance.VERY,
    TractCheckTolerance.SUPER,
    TractCheckTolerance.ULTRA,
)


def _loosest_tolerance(
    a: TractCheckTolerance, b: TractCheckTolerance
) -> TractCheckTolerance:
    """Return whichever of ``a``/``b`` tolerates the larger difference."""
    rank = {t: i for i, t in enumerate(_TOLERANCE_BY_LOOSENESS)}
    a, b = TractCheckTolerance(a), TractCheckTolerance(b)
    return a if rank[a] >= rank[b] else b


@dataclass
class EncoderArtifact:
    """One exported encoder graph plus the contracts it satisfies."""

    label: str
    rel_path: str
    contracts: T.List[EmbeddingContract]
    #: optional host-side input contract (how to shape/pad the processor output
    #: before feeding this encoder graph); surfaced in the manifest so a runtime
    #: cannot silently mis-feed a reshaped/padded input. ``None`` = feed the
    #: processor tensor as-is.
    input_contract: T.Optional[T.Dict[str, T.Any]] = None


def build_manifest(
    *,
    config,
    decoder_rel_path: str,
    encoders: T.List[EncoderArtifact],
    inputs_dtype_str: str,
) -> T.Dict[str, T.Any]:
    """Build the ``multimodal.json`` payload (pure, no I/O).

    ``config`` is the HuggingFace model config; placeholder token ids are read
    from it via each contract's ``placeholder_token_id_attr``.
    """
    encoder_entries: T.List[T.Dict[str, T.Any]] = []
    injection_layers: T.Dict[str, T.List[int]] = {}
    for artifact in encoders:
        for contract in artifact.contracts:
            placeholder_token_id = getattr(
                config, contract.placeholder_token_id_attr, None
            )
            if placeholder_token_id is None:
                raise T2NErrorConsistency(
                    f"config has no '{contract.placeholder_token_id_attr}' for "
                    f"the {contract.modality!r} contract: the decoder cannot "
                    "splice embeddings without a placeholder token id"
                )
            entry: T.Dict[str, T.Any] = {
                "modality": contract.modality,
                "path": artifact.rel_path,
                "placeholder_token_id": placeholder_token_id,
            }
            if artifact.input_contract is not None:
                entry["input"] = artifact.input_contract
            entry["outputs"] = [
                {
                    "name": contract.output_name,
                    "feeds": contract.input_name,
                    "shape": [
                        contract.dynamic_axis,
                        contract.hidden_size,
                    ],
                    "dtype": inputs_dtype_str,
                }
            ]
            if contract.injection_layers:
                # DeepStack: extra residual streams injected at the given
                # decoder layer indices. The i-th stream is emitted by the
                # encoder as ``out_<modality>_deepstack_<i>`` and fed to the
                # decoder input ``in_<modality>_deepstack_<i>``, injected at
                # ``injection_layers[i]``. They have their own token axis.
                deepstack_axis = (
                    contract.deepstack_dynamic_axis or contract.dynamic_axis
                )
                entry["deepstack"] = [
                    {
                        "layer": layer,
                        "name": contract.deepstack_output_name(i),
                        "feeds": contract.deepstack_input_name(i),
                        "shape": [deepstack_axis, contract.hidden_size],
                        "dtype": inputs_dtype_str,
                    }
                    for i, layer in enumerate(contract.injection_layers)
                ]
                injection_layers[contract.modality] = list(
                    contract.injection_layers
                )
            encoder_entries.append(entry)
    manifest: T.Dict[str, T.Any] = {
        "decoder": {"path": decoder_rel_path},
        "encoders": encoder_entries,
    }
    if injection_layers:
        manifest["injection_layers"] = injection_layers
    return manifest


def _prefer_sdpa_attention(module: torch.nn.Module) -> T.Callable[[], None]:
    """Switch a module's eager attention to SDPA in place, return an undo.

    Vision towers (e.g. SigLIP/Idefics3) default to eager attention, which
    overflows in fp16 (its explicit QK^T/softmax) and which
    ``force_attention_inner_in_f32`` cannot reach (that flag only rewrites the
    SDPA op). The attention forward dispatches on the config's
    ``_attn_implementation`` at call time, so flipping it to ``"sdpa"`` routes
    both the torch reference
    (CPU SDPA upcasts internally to f32) and the exported graph (the f32 SDPA
    fragment) through the numerically stable path.

    Returns a callable that restores every flipped config, so the caller can
    undo the mutation in a ``finally`` and not leave the shared model altered.
    """
    flipped: T.List[T.Any] = []
    for sub in module.modules():
        config = getattr(sub, "config", None)
        if (
            config is not None
            and getattr(config, "_attn_implementation", None) == "eager"
        ):
            config._attn_implementation = "sdpa"
            flipped.append(config)

    def _restore() -> None:
        for config in flipped:
            config._attn_implementation = "eager"

    return _restore


class MultiModalExporter:
    """Orchestrate joint export of a multimodal model's encoder(s) + decoder."""

    def __init__(self, decoder_exporter: LLMExporter):
        self.decoder_exporter = decoder_exporter
        self.config_helper = decoder_exporter.model_infos
        model_type = self.config_helper.conf.model_type
        encoder_handler_classes = get_encoder_handlers(model_type)
        self.encoder_handlers: T.List[EncoderHandler] = [
            cls()
            for cls in encoder_handler_classes
            if cls.is_available(self.config_helper.conf)
        ]
        self.handler = MultiModalArchitectureHandler(
            decoder_handler=self.config_helper.handler,
            encoder_handlers=self.encoder_handlers,
        )

    @classmethod
    def load(cls, *args, **kwargs) -> "MultiModalExporter":
        """Load like :meth:`LLMExporter.load`, returning a joint exporter.

        Defaults ``force_module_dtype`` to f32. bfloat16 (the native dtype of
        most multimodal checkpoints) exports, but needs tract >= 0.23.12 to
        run, so ``check_io`` can not verify it yet; CPU f16 hits layer-norm /
        attention issues, so f32 is the only dtype that reliably verifies
        today.
        f32 makes a multi-billion-param model heavy (see the check_io RAM
        warning in ``export``); pass ``no_verify=True`` for large models to skip
        the tract subprocess, or export on a larger-RAM host.
        """
        kwargs.setdefault("force_module_dtype", "f32")
        return cls(LLMExporter.load(*args, **kwargs))

    @property
    def hf_model_causal(self):
        return self.decoder_exporter.hf_model_causal

    @cached_property
    def contracts(self) -> T.List[EmbeddingContract]:
        return self.handler.contracts(self.config_helper)

    def _export_one_encoder(
        self,
        handler: EncoderHandler,
        inference_target: TractNNEF,
        export_dirpath: Path,
        naming_scheme: VariableNamingScheme,
        is_half: bool,
    ) -> EncoderArtifact:
        label = handler.MODALITY
        model_dir = export_dirpath / label
        model_dir.mkdir(parents=True, exist_ok=True)

        # per-encoder copy: each encoder sets its own dynamic_axes/tolerance and
        # must not leak them onto the decoder target or a sibling encoder.
        inference_target = copy.deepcopy(inference_target)

        handler.prepare_model_for_export(self.hf_model_causal)
        encoder_module = handler.get_encoder_module(self.hf_model_causal)
        # `export()` already routed fp16 models to SDPA and set the f32
        # accumulation flags on the target; here we only pick the check
        # tolerance (``is_half`` is the model-level dtype decided once in
        # `export`) and let a tower opt out of f32 linear accumulation (the
        # audio conformer trips a tract `-O` mis-compile with it on).
        if is_half and not handler.F16_FORCE_LINEAR_ACCUM_IN_F32:
            inference_target.force_linear_accumulation_in_f32 = False
        wrapper = BaseEncoder(encoder_module, handler)
        io_spec = handler.build_input_spec(
            config_helper=self.config_helper,
            inputs_dtype=self.decoder_exporter.inputs_dtype,
        )
        update_forward_signature(wrapper, io_spec)
        inference_target.dynamic_axes = io_spec.dynamic_axes
        # Encoder towers accumulate more f32 attention drift than the decoder,
        # so each encoder handler declares its own check_io tolerance; fp16
        # towers additionally accumulate fp16 rounding through the deep stack
        # and need the loosest tract tolerance to verify. Loosen only: never
        # tighten below a tolerance the caller explicitly set.
        if inference_target.check_io:
            required = handler.CHECK_IO_TOLERANCE
            if is_half:
                required = TractCheckTolerance.ULTRA
            inference_target.check_io_tolerance = _loosest_tolerance(
                inference_target.check_io_tolerance, required
            )

        # NOTE: encoder towers export uncompressed on purpose. Weight
        # compression (e.g. Q4_0) is applied to the LLM decoder only, via
        # `dump_with_inference_target`; the vision/audio towers are small and
        # the LLM-oriented compression schemes are not meant for them.
        LOGGER.info("exporting '%s' encoder graph", label)
        export_model_to_nnef(
            model=wrapper,
            args=io_spec.inputs,
            inference_target=inference_target,
            file_path_export=model_dir / "model.nnef.tgz",
            input_names=io_spec.input_names,
            output_names=io_spec.output_names,
            nnef_variable_naming_scheme=naming_scheme,
            custom_extensions=[
                f"tract_assert {assertion}"
                for assertion in handler.TRACT_ASSERTS
            ]
            or None,
        )
        return EncoderArtifact(
            label=label,
            rel_path=f"{label}/model.nnef.tgz",
            contracts=handler.contracts(self.config_helper),
            input_contract=handler.manifest_input_contract(self.config_helper),
        )

    def _write_manifest(
        self,
        export_dirpath: Path,
        encoders: T.List[EncoderArtifact],
    ) -> Path:
        manifest = build_manifest(
            config=self.hf_model_causal.config,
            decoder_rel_path=f"{DECODER_DIRNAME}/model.nnef.tgz",
            encoders=encoders,
            inputs_dtype_str=DtypeStr.from_torch_dtype(
                self.decoder_exporter.inputs_dtype
            ).value,
        )
        manifest_path = export_dirpath / MANIFEST_NAME
        with manifest_path.open("w", encoding="utf8") as fh:
            json.dump(manifest, fh, indent=2)
        return manifest_path

    def export(
        self,
        export_dirpath: T.Union[str, Path],
        inference_target: TractNNEF,
        naming_scheme: VariableNamingScheme = LM_VAR_SCHEME,
        **decoder_kwargs,
    ) -> Path:
        """Export the decoder graph, each encoder graph, and the manifest.

        Note: this consumes ``self.hf_model_causal``. Handlers force eager
        attention on the model's configs via ``prepare_model_for_export`` and
        that is intentionally left in place (the exporter is one-shot); only the
        fp16 SDPA flip is restored. Build a fresh exporter to export again.
        """
        export_dirpath = Path(export_dirpath)
        # copy the caller's target: export sets fp16 flags, tolerance and
        # per-graph dynamic_axes on it, and must not mutate the object the
        # caller passed (they may reuse it for a later export).
        inference_target = copy.deepcopy(inference_target)
        if not self.encoder_handlers:
            model_type = self.config_helper.conf.model_type
            raise T2NErrorMisuse(
                f"'{model_type}' has no registered encoder handler, so it is "
                "not a supported multimodal architecture: the export has no "
                "encoder tower to produce and would degrade to a decoder-only "
                "graph. Use `t2n_export_llm_to_tract` (dump_llm) for a "
                "text/decoder-only export."
            )
        # the projected encoder embeddings are spliced into the decoder token
        # sequence, so their hidden size must equal the decoder's; catch a
        # config mismatch here instead of at a confusing downstream shape error.
        decoder_hidden = self.config_helper.decoder_conf.hidden_size
        for contract in self.contracts:
            if contract.hidden_size != decoder_hidden:
                raise T2NErrorConsistency(
                    f"{contract.modality!r} encoder hidden_size "
                    f"{contract.hidden_size} != decoder hidden_size "
                    f"{decoder_hidden}: projected embeddings cannot be spliced "
                    "into the decoder sequence"
                )
        export_dirpath.mkdir(parents=True, exist_ok=True)

        # fp16/bf16 decoder + towers: eager attention overflows in fp16 (its
        # explicit QK^T/softmax) and `force_attention_inner_in_f32` only covers
        # the SDPA op, so route the whole model to SDPA and keep normalization,
        # attention and matmul accumulation in f32. Both the torch reference
        # (CPU SDPA upcasts internally) and the exported graph then agree, and
        # the deep fp16 stacks verify against tract at its loosest tolerance --
        # so fp16 export is checkable end to end (halving RAM vs f32).
        is_half = any(
            p.dtype in HALF_TYPES for p in self.hf_model_causal.parameters()
        )
        restore_attn: T.Optional[T.Callable[[], None]] = None
        if is_half:
            restore_attn = _prefer_sdpa_attention(self.hf_model_causal)
            inference_target.force_norm_in_f32 = True
            inference_target.force_attention_inner_in_f32 = True
            inference_target.force_linear_accumulation_in_f32 = True
            if inference_target.check_io:
                inference_target.check_io_tolerance = _loosest_tolerance(
                    inference_target.check_io_tolerance,
                    TractCheckTolerance.ULTRA,
                )

        n_params = self.decoder_exporter.model_n_params
        if (
            getattr(inference_target, "check_io", False)
            and not is_half
            and n_params > LARGE_MODEL_CHECK_IO_WARN_PARAMS
        ):
            LOGGER.warning(
                "check_io on a %.1fB-param f32 model: peak RAM is roughly 2x "
                "the weight size because the torch model stays resident while "
                "the tract subprocess loads the NNEF. Pass `-dt f16` to halve "
                "RAM (verified), no_verify=True to skip the tract check, or "
                "export on a larger-RAM host.",
                n_params / 1e9,
            )

        # FLAT so the decoder graph lands at decoder/model.nnef.tgz, matching
        # the manifest path (DEEP would nest it under decoder/model/).
        decoder_kwargs.setdefault("export_dir_struct", ExportDirStruct.FLAT)
        # restore the fp16 SDPA flip even if a graph fails to export, so the
        # shared model is left as the caller handed it over.
        try:
            self.decoder_exporter.dump_with_inference_target(
                inference_target=inference_target,
                export_dirpath=export_dirpath / DECODER_DIRNAME,
                naming_scheme=naming_scheme,
                **decoder_kwargs,
            )
            encoders = [
                self._export_one_encoder(
                    handler,
                    inference_target,
                    export_dirpath,
                    naming_scheme,
                    is_half,
                )
                for handler in self.encoder_handlers
            ]
            manifest_path = self._write_manifest(export_dirpath, encoders)
        finally:
            if restore_attn is not None:
                restore_attn()
        LOGGER.info("wrote multimodal manifest: %s", manifest_path)
        return export_dirpath


def _split_inference_target_kwargs(exporter, dump_kwargs):
    """Route flat dump kwargs to ``build_inference_target`` vs the dump call.

    ``dump_multimodal`` gets one flat kwarg set (shared with the LLM CLI) but
    must build the inference target before calling ``export``. Rather than
    hardcode which kwargs the target consumes (a list that silently rots when a
    new inference-target option is added in t2n core), derive it from the two
    method signatures:

    - a ``build_inference_target`` parameter the decoder dump does NOT also
      accept is target-only and is consumed here (popped from ``dump_kwargs``);
    - a parameter both accept (``no_verify``, ``compression_*``) is passed to
      the target AND left in ``dump_kwargs`` for the dump.

    A new target parameter added in core is then routed automatically.
    """
    decoder = exporter.decoder_exporter
    target_params = set(
        inspect.signature(decoder.build_inference_target).parameters
    )
    dump_params = set(
        inspect.signature(decoder.dump_with_inference_target).parameters
    )
    target_kwargs = {
        key: dump_kwargs[key] for key in target_params if key in dump_kwargs
    }
    for key in target_params - dump_params:  # target-only: consume it
        dump_kwargs.pop(key, None)
    return target_kwargs


def dump_multimodal(
    model_slug: T.Optional[str] = None,
    local_dir: T.Optional[Path] = None,
    force_module_dtype: T.Optional[DtypeStr] = None,
    force_inputs_dtype: T.Optional[DtypeStr] = None,
    merge_peft: T.Optional[bool] = None,
    num_logits_to_keep: T.Union[int, str] = 1,
    device_map: TYPE_OPTIONAL_DEVICE_MAP = None,
    hf_download_n_retries: int = DEFAULT_HF_DOWNLOAD_N_RETRIES,
    trust_remote_code: bool = True,
    upcast_quant: T.Optional[T.Sequence[str]] = None,
    attn_implementation: T.Optional[str] = None,
    experts_implementation: T.Optional[str] = "auto",
    quantize_moe_experts: T.Optional[str] = None,
    moe_expert_layout: T.Optional[str] = None,
    offload_dir: T.Optional[Path] = None,
    **kwargs,
) -> T.Tuple[Path, "MultiModalExporter"]:
    """Export a multimodal model as coordinated NNEF graphs + a manifest.

    Mirrors :func:`~torch_to_nnef_llm.exporter.dump_llm`, but loads via
    :class:`MultiModalExporter` and writes the vision/audio encoder graph(s),
    the LLM decoder graph, and a ``multimodal.json`` manifest tying them
    together. ``quantize_moe_experts``, ``moe_expert_layout`` and
    ``offload_dir`` apply to the decoder as in ``dump_llm``.
    """
    # fail before loading a large checkpoint
    _check_quantize_moe_experts(quantize_moe_experts)
    attn_implementation = _resolve_attn_implementation(
        attn_implementation,
        kwargs.get("reify_sdpa_operator"),
    )
    exporter = MultiModalExporter.load(
        model_slug,
        local_dir,
        force_module_dtype=force_module_dtype,
        force_inputs_dtype=force_inputs_dtype,
        merge_peft=merge_peft,
        num_logits_to_keep=num_logits_to_keep,
        device_map=device_map,
        hf_download_n_retries=hf_download_n_retries,
        trust_remote_code=trust_remote_code,
        upcast_quant=upcast_quant,
        attn_implementation=attn_implementation,
        experts_implementation=experts_implementation,
        offload_dir=offload_dir,
    )
    mark_moe_experts_from_options(
        exporter.decoder_exporter, quantize_moe_experts, moe_expert_layout
    )
    dump_kwargs = _normalize_dump_kwargs(kwargs)
    target_kwargs = _split_inference_target_kwargs(exporter, dump_kwargs)
    inference_target = exporter.decoder_exporter.build_inference_target(
        **target_kwargs
    )
    # the manifest records the decoder at ``decoder/model.nnef.tgz``; force the
    # FLAT layout so the graph lands there (DEEP would nest it one level down).
    dump_kwargs.pop("export_dir_struct", None)
    if "export_dirpath" not in dump_kwargs:
        raise T2NErrorMisuse("dump_multimodal requires 'export_dirpath'")
    export_dirpath = dump_kwargs.pop("export_dirpath")
    exporter.export(
        export_dirpath=export_dirpath,
        inference_target=inference_target,
        **dump_kwargs,
    )
    # export_dirpath is required above, so it is always set here.
    return (Path(export_dirpath), exporter)
