"""Export any huggingface transformers LLM to tract NNEF.

With options to compress it to Q4_0 and use float16

"""

import argparse
import json
import logging
import typing as T
from pathlib import Path

from torch_to_nnef.compress import dynamic_load_registry
from torch_to_nnef.exceptions import T2NErrorInvalidArgument
from torch_to_nnef.inference_target.tract import TractCheckTolerance
from torch_to_nnef.log import init_log
from torch_to_nnef.torch_graph.ir_naming import VariableNamingScheme
from torch_to_nnef_llm.config import (
    DtypeStr,
    ExportDirStruct,
    LlamaSlugs,
    OpenELMSlugs,
    PHISlugs,
)
from torch_to_nnef_llm.exporter import DEFAULT_HF_DOWNLOAD_N_RETRIES, dump_llm
from torch_to_nnef_llm.models.base import DYNAMIC_LOGITS_TO_KEEP
from torch_to_nnef_llm.multimodal_exporter import dump_multimodal

LOGGER = logging.getLogger(__name__)


def _num_logits_to_keep(value: str) -> T.Union[int, str]:
    """Accept an int row count or DYNAMIC_LOGITS_TO_KEEP (runtime input)."""
    if value == DYNAMIC_LOGITS_TO_KEEP:
        return value
    return int(value)


def parser_cli(  # pylint: disable=too-many-positional-arguments
    fn_parser_adder: T.Optional[
        T.Callable[[argparse.ArgumentParser], None]
    ] = None,
    description=__doc__,
    with_dump_with_tokenizer_and_conf: bool = True,
    with_test_display_token_gens: bool = True,
    # usefull to set False if just use `prep_exporter`
    with_export_args: bool = True,
    other_model_id_args: T.Optional[T.List[T.Tuple[str, str]]] = None,
):
    loader_parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        add_help=False,
    )
    full_parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    slug_examples = ", ".join(
        [
            f"'{_.value}'"
            for slugs_enums in [LlamaSlugs, PHISlugs, OpenELMSlugs]
            for _ in slugs_enums
        ]
    )
    for parser in [loader_parser, full_parser]:
        if with_export_args:
            parser.add_argument(
                "-e",
                "--export-dirpath",
                required=True,
                help="export dir path to dump tokenizer infos, model "
                "config.json, model.nnef.tgz",
            )

        parser.add_argument(
            "-s",
            "--model-slug",
            help="huggingface slug (web-page 'endpoint') to "
            f"export for example ({slug_examples})",
        )
        parser.add_argument(
            "-dt",
            "--force-module-dtype",
            choices=[ds.value for ds in DtypeStr],
            help="apply `model = model.to(force_module_dtype)` ."
            " If `force-module-dtype` is float16 or bfloat16 "
            " inputs are forced to the same dtype."
            " If force-module-dtype is unset no `.to` will be applied "
            "(which may be wished for mixed-precision model)",
        )
        parser.add_argument(
            "-idt",
            "--force-inputs-dtype",
            choices=[ds.value for ds in DtypeStr],
            help="Force inputs float dtype (and ONLY the input)"
            "in case your model is custom mixed precision "
            "else we encourage you to use directly `--force-module-dtype`",
        )
        parser.add_argument(
            "-mp",
            "--merge-peft",
            action="store_true",
            help="If provided model is `PeftModel` from `peft`. "
            "If weight are not yet merged it will call/replace "
            "model with .merge_and_unload() ",
        )
        parser.add_argument(
            "--compression-registry",
            default="torch_to_nnef.compress.DEFAULT_COMPRESSION",
            help="Compression registry to load "
            "(should be a Dict[str, Callable(model, args)]), "
            "can be specified to load arbitrary compression library.",
        )
        parser.add_argument(
            "-d",
            "--local-dir",
            help="local dir containing .safetensors compatible with openELM"
            " model size specified in slug",
        )

        parser.add_argument(
            "-f32-attn",
            "--force-f32-attention",
            action="store_true",
            help="force f32 to happen in f32 even if f16 in rest of network",
        )

        parser.add_argument(
            "-f32-lin-acc",
            "--force-f32-linear-accumulator",
            action="store_true",
            help="force f32 to happen in linear(f16,f16)",
        )

        parser.add_argument(
            "-f32-norm",
            "--force-f32-normalization",
            action="store_true",
            help="force f32 to happen in all builtin torch normalization layers"
            "(batch_norm, norm, linalg_vector_norm, linalg_norm, layer_norm, "
            "group_norm, weight_norm)",
        )

        parser.add_argument(
            "--reify-sdpa-operator",
            action="store_true",
            help="enable conversion of scaled_dot_product_attention "
            "to tract_transformers_sdpa. When "
            "--transformers-attn-implementation is left on auto, this also "
            "loads the model with sdpa attention so the trace contains "
            "scaled_dot_product_attention. This is an experimental feature.",
        )

        parser.add_argument(
            "--transformers-attn-implementation",
            dest="attn_implementation",
            choices=["auto", "eager", "sdpa"],
            default="auto",
            help="attention implementation passed to Transformers at model "
            "load. Mirrors the Transformers attn_implementation option. "
            "auto keeps torch-to-nnef's safe default, except that "
            "--reify-sdpa-operator implies sdpa.",
        )

        parser.add_argument(
            "--transformers-experts-implementation",
            dest="experts_implementation",
            default="auto",
            help="expert dispatch implementation selected through "
            "Transformers' experts interface. 'auto' selects torch-to-nnef's "
            "export-safe MoE default; 'model' leaves the model default "
            "unchanged. This has no effect for architectures without "
            "Transformers MoE expert implementation fields. Explicit values "
            "are validated against the installed Transformers registry, for "
            "example batched_mm or grouped_mm.",
        )

        parser.add_argument(
            "--upcast-quant",
            default=None,
            help="opt-in: dequantize a natively-quantized model (mxfp4, fp8, "
            "bitsandbytes, ...) to dense float before export, since tract "
            "cannot ingest those formats. Comma-separated transformers quant "
            "methods to up-cast (e.g. 'mxfp4', 'mxfp4,fp8') or 'any' for what "
            "the model ships; values are the names from transformers' "
            "QuantizationMethod. Combine with -dt to pick the float target, "
            "and optionally -c to re-quantize to a tract-supported scheme.",
        )

        parser.add_argument(
            "--num-logits-to-keep",
            type=_num_logits_to_keep,
            default=1,
            help="number of token logits to keep. An int slices the last N "
            "positions at export (1 is fine for classical inference, 0 keeps "
            "all). 'dynamic' instead exposes logits_to_keep as a runtime input "
            "so one export serves both prefill (1) and speculative decode "
            "(k+1) without re-exporting.",
        )

        parser.add_argument(
            "--hf-download-n-retries",
            type=int,
            default=DEFAULT_HF_DOWNLOAD_N_RETRIES,
            help="number of retries (exponential backoff) on transient "
            "Hugging Face download failures (HTTP 429 rate limit / 5xx); "
            "set 0 to disable",
        )

        parser.add_argument(
            "--trust-remote-code",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="forward trust_remote_code to transformers. When enabled "
            "(default, required by models whose architecture ships custom "
            "code on the Hub), loading a model EXECUTES ARBITRARY CODE from "
            "its repository. Pass --no-trust-remote-code to refuse it "
            "(standard architectures load fine without it).",
        )

        parser.add_argument(
            "--device-map",
            help="**device_map** as in huggingface library 'accelerate'."
            " This allow to place different parts of a model, "
            "on different hardware parts. "
            " We also have 2 new possible options: "
            "1. 't2n_offload_disk' that force all parameters to load on disk"
            " instead of memory, using "
            "'torch_to_nnef.tensor.offload.OffloadedTensor'. "
            "At each use, it loads on specific device then offload "
            "(device target can be changed anytime) "
            "2. 't2n_auto' & 'auto' dispatch accross all device "
            "like accelerate 'auto' except on 'disk' will be "
            "remapped to 'torch_to_nnef.tensor.offload.OffloadedTensor' "
            "instead (need 'accelerate' installed). "
            " Also we observed memory allocation issue with 3.13.X and "
            "'QTensor' mix, so for now we recommend 3.12 in those case. "
            "https://huggingface.co/docs/accelerate/en/concept_guides/big_model_inference",
        )

        parser.add_argument(
            "--offload-dir",
            type=Path,
            default=None,
            help="directory in which a disk-offloading --device-map (such as "
            "'t2n_offload_disk') stores the weights, for example a disk with "
            "room for them. They go in a fresh subdirectory removed when the "
            "export process exits. Defaults to the system temporary "
            "directory.",
        )

        parser.add_argument(
            "--quantize-moe-experts",
            choices=["q40"],
            default=None,
            help="quantize the routed experts of every MoE block exported as "
            "tract_moe_ffn to Q4_0 (min-max), keeping the other weights in "
            "the -dt dtype. Unlike -c, routers and the other linear layers "
            "stay unquantized. Combine with --moe-expert-layout linear for "
            "tract's matmul-friendly expert layout.",
        )

        parser.add_argument(
            "--moe-expert-layout",
            choices=["linear", "canonical"],
            default=None,
            help="storage layout of the MoE expert weights in tract_moe_ffn: "
            "'linear' keeps nn.Linear's [out, in] rows, 'canonical' the "
            "operator's default [in, out].",
        )

        parser.add_argument(
            "-tt",
            "--tract-check-io-tolerance",
            default=TractCheckTolerance.APPROXIMATE.value,
            choices=[t.value for t in TractCheckTolerance],
            help="tract check io tolerance level",
        )

        if with_export_args:
            parser.add_argument(
                "-n",
                "--naming-scheme",
                default=VariableNamingScheme.NATURAL_VERBOSE_CAMEL.value,
                choices=[vns.value for vns in VariableNamingScheme],
                help="display debug information",
            )
            parser.add_argument(
                "--tract-specific-path",
                required=False,
                help="tract specific path (instead of latest version)",
            )
            parser.add_argument(
                "--tract-specific-version",
                required=False,
                help="tract specific version",
            )

        if with_test_display_token_gens:
            parser.add_argument(
                "-td",
                "--test-display-token-gens",
                action="store_true",
                help="Generate 50 tokens with model, "
                "and after f16/compression if activated "
                "this is meant as a way to detect spurious precision problems "
                "early",
            )

        if with_dump_with_tokenizer_and_conf and with_export_args:
            parser.add_argument(
                "-dwtac",
                "--dump-with-tokenizer-and-conf",
                action="store_true",
                help="dump tokenizer and conf at same dir as model",
            )
        parser.add_argument(
            "--export-dir-struct",
            default=ExportDirStruct.DEEP,
            choices=[ds.value for ds in ExportDirStruct],
            help="Structure of directories exported",
        )
        parser.add_argument(
            "-sgts",
            "--sample-generation-total-size",
            type=int,
            default=6,
            help="Number of tokens to generate in total "
            "for reference 'modes' samples npz dumped ",
        )
        parser.add_argument(
            "--check-inference-modes",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="dump reference 'modes' samples (prompt, prompt with past, "
            "generation) npz in the export tests dir",
        )
        parser.add_argument(
            "-iaed",
            "--ignore-already-exist-dir",
            action="store_true",
            help="ignore already existing export dir",
        )
        parser.add_argument(
            "-nv",
            "--no-verify",
            action="store_true",
            help="skip all correctness checks of exported model "
            "also take opportunity to reduce RAM usage",
        )
        parser.add_argument(
            "-v",
            "--verbose",
            action="store_true",
            help="display debug information",
        )
        if fn_parser_adder is not None:
            fn_parser_adder(parser)
    # == hack by using 1st parser without help to fill dynamically 2nd parser ==
    args, _ = loader_parser.parse_known_args()
    possible_compression_ids = list(
        dynamic_load_registry(args.compression_registry).keys()
    )
    parser = full_parser
    parser.add_argument(
        "-c",
        "--compression-method",
        choices=possible_compression_ids,
        help="possible compression method to apply on Model before export",
    )
    args = parser.parse_args()
    ref_model_id_args = [
        ("model_slug", "--model-slug"),
        ("local_dir", "--local-dir"),
    ] + (other_model_id_args or [])
    n_flags = sum(
        getattr(args, argname) is not None for argname, _ in ref_model_id_args
    )
    possible_model_id_args = ",".join(
        [f"'{cli_arg_name}'" for _, cli_arg_name in ref_model_id_args]
    )
    if n_flags == 0:
        raise T2NErrorInvalidArgument(
            f"You should provide one among: {possible_model_id_args}"
        )
    if n_flags > 1:
        raise T2NErrorInvalidArgument(
            f"You should only provide one of {possible_model_id_args}"
        )
    return args


def _parse_cli_to_kwargs() -> T.Tuple[T.Dict[str, T.Any], int]:
    """Parse the shared CLI args into ``dump_*`` kwargs + a log level."""
    log = init_log()
    args = parser_cli()
    log_level = log.INFO
    if args.verbose:
        log_level = log.DEBUG
    kwargs = vars(args)
    del kwargs["verbose"]
    if kwargs["device_map"] is not None and "{" in kwargs["device_map"]:
        kwargs["device_map"] = json.loads(kwargs["device_map"])
    # comma-separated CLI string -> list of quant methods for the loader
    if kwargs.get("upcast_quant"):
        kwargs["upcast_quant"] = [
            m.strip() for m in kwargs["upcast_quant"].split(",") if m.strip()
        ]
    if kwargs.get("attn_implementation") == "auto" and kwargs.get(
        "reify_sdpa_operator"
    ):
        kwargs["attn_implementation"] = "sdpa"
    return kwargs, log_level


def main():
    kwargs, log_level = _parse_cli_to_kwargs()
    dump_llm(
        **kwargs,
        log_level=log_level,
    )


def main_multimodal():
    """CLI entry to export a multimodal model (encoder(s) + decoder + manifest).

    Shares every flag with the LLM export CLI; the model_slug/local_dir just
    needs to point at a multimodal checkpoint whose model_type has a registered
    encoder handler.
    """
    kwargs, log_level = _parse_cli_to_kwargs()
    dump_multimodal(
        **kwargs,
        log_level=log_level,
    )


if __name__ == "__main__":
    main()
