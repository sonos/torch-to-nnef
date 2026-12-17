import itertools
import logging
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import pytest
from tests.utils import (
    IS_DEBUG,
    TRACT_INFERENCES_TO_TESTS_APPROX,
    transformers_tract_export_test_condition,
)

from torch_to_nnef.compress import (
    DEFAULT_COMPRESSION,
    compression_min_tract_version,
)
from torch_to_nnef.inference_target.tract import TractCheckTolerance, TractNNEF
from torch_to_nnef.torch_graph.ir_naming import VariableNamingScheme
from torch_to_nnef.utils import torch_version
from torch_to_nnef_llm.cli import _parse_cli_to_kwargs
from torch_to_nnef_llm.config import (
    CUSTOM_CONFIGS,
    REMAP_MODEL_TYPE_TO_TOKENIZER_SLUG,
    ExportDirStruct,
    Gemma3Slugs,
    MistralSlugs,
    PHISlugs,
    Qwen3Slugs,
    SmolSlugs,
    get_tokenizer_from_slug,
    register_raw_model_from_slug,
)
from torch_to_nnef_llm.exporter import dump_llm
from torch_to_nnef_llm.models.base import get_transformers_version

LOGGER = logging.getLogger(__name__)

CAN_RUN_TESTS = True
try:
    from torch_to_nnef_llm.config import LlamaSlugs
    from torch_to_nnef_llm.exporter import LLMExporter

    LLMExporter.load(LlamaSlugs.DUMMY.value)
    CAN_RUN_TESTS = transformers_tract_export_test_condition(TractNNEF.latest())
except ImportError as exp:
    CAN_RUN_TESTS = False
    print("disable test_llm_cli because:", exp)
    pytest.skip(
        reason="disabled since import of transformers failed in some way",
        allow_module_level=True,
    )


# test all tract supported version
# skip 0.21.x: precision issues on GH Actions CI runners (no F16 hw)
SUPPORT_LLM_CLI_OPTS = [
    {"tract_specific_version": _.version}
    for _ in TRACT_INFERENCES_TO_TESTS_APPROX
    if _.version >= "0.22.0"
]

# test all compression version
if torch_version() >= "1.12.0":
    SUPPORT_LLM_CLI_OPTS += [
        {"compression_method": _}
        for _ in DEFAULT_COMPRESSION
        # the dense test models have no MoE experts to quantize: this entry
        # is covered by tests/test_moe.py and tests/test_selected_experts.py
        if _ != "min_max_q4_0_experts"
    ]

# test upcasting
if torch_version() >= "2.4.0":  # good enough f16 support
    SUPPORT_LLM_CLI_OPTS += [
        {
            "force_module_dtype": "f16",
            "force_f32_attention": True,
            "tract_check_io_tolerance": TractCheckTolerance.SUPER,
        },
        {
            "force_module_dtype": "f16",
            "force_f32_linear_accumulator": True,
            "tract_check_io_tolerance": TractCheckTolerance.SUPER,
        },
        {
            "force_module_dtype": "f16",
            "force_f32_normalization": True,
            "tract_check_io_tolerance": TractCheckTolerance.SUPER,
        },
    ]

# test device-map
if torch_version() >= "1.13.0":  # pytorch 'meta' device support ok
    SUPPORT_LLM_CLI_OPTS += [
        # { # to fix: latter
        #     "device_map": "auto",
        # },
        # { # to fix: latter
        #     "device_map": "t2n_auto",
        # },
        {
            "device_map": "t2n_offload_disk",
        },
    ]

# ensure dump with tokenizer works
SUPPORT_LLM_CLI_OPTS += [{"dump_with_tokenizer_and_conf": True}]
SUPPORT_LLM_CLI_OPTS += [{"export_dir_struct": ExportDirStruct.FLAT}]
SUPPORT_LLM_CLI_OPTS += [{"sample_generation_total_size": 8}]
SUPPORT_LLM_CLI_OPTS += [
    {"check_inference_modes": False, "sample_generation_total_size": 0}
]
SUPPORT_LLM_CLI_OPTS += [{"naming_scheme": VariableNamingScheme.NUMERIC}]


def init_test_spec():
    if not CAN_RUN_TESTS:
        return []

    base_llm_slugs_to_test = [
        LlamaSlugs.DUMMY.value,
    ]
    tests_specs = list(
        itertools.product(base_llm_slugs_to_test, SUPPORT_LLM_CLI_OPTS)
    )

    def add_raw_test_spec(slug, additional_options=None):
        nonlocal tests_specs
        options = {
            "force_module_dtype": "f32",
        }
        if additional_options:
            options.update(additional_options)

        try:
            tests_specs += [
                (
                    register_raw_model_from_slug(slug),
                    options,
                )
            ]
        except ValueError as exp:
            LOGGER.warning(
                "disabled test of: '%s' likely because of "
                "transformers version: %s, error: %s",
                slug,
                get_transformers_version().to_str(),
                exp,
            )

    # tests_specs += [
    #     (OpenELMSlugs.MICRO.value, {}),
    # ]

    tests_specs += [
        (PHISlugs.DEBUG.value, {}),
    ]

    if os.environ.get("HF_TOKEN"):
        # gated huggingface repos
        for mdl_slug in [MistralSlugs.DEBUG.value, Gemma3Slugs.TINY.value]:
            try:
                # allow to check access is authorized
                _ = get_tokenizer_from_slug(mdl_slug)
                add_raw_test_spec(mdl_slug)
            except (OSError, ValueError, RuntimeError) as exp:
                # likely missing access or local IO/env issues; skip gated test
                print("skip test since exception:", exp)

    if (
        TractNNEF.latest_version() == "0.21.13"
    ):  # regression existed in 0.21.13 (but fixed between 0.21.13 and 0.22.0)
        add_raw_test_spec(
            SmolSlugs.TINY.value,
            additional_options={"tract_specific_version": "0.21.12"},
        )
        add_raw_test_spec(
            Qwen3Slugs.TINY.value,
            additional_options={"tract_specific_version": "0.21.12"},
        )
    return tests_specs


TESTS_SPECS = init_test_spec()


@pytest.mark.parametrize(
    "model_slug,cli_kwargs",
    TESTS_SPECS,
    ids=[
        ts[0] + "," + ",".join(f"{k}={v}" for k, v in ts[1].items())
        for ts in TESTS_SPECS
    ],
)
def test_export_from_llmexporter(model_slug, cli_kwargs):
    method = cli_kwargs.get("compression_method")
    min_version = (
        compression_min_tract_version(DEFAULT_COMPRESSION[method])
        if method
        else None
    )
    if min_version and TractNNEF.latest_version() < min_version:
        pytest.skip(f"{method} needs tract >= {min_version}")
    # tract 0.22.1 on linux x86 has a PackedF16 bug when force_f32_attention
    # is used (tries to pack F32 tensors as F16).
    if (
        cli_kwargs.get("force_f32_attention")
        and platform.system() == "Linux"
        and TractNNEF.latest_version() == "0.22.1"
    ):
        pytest.skip("tract 0.22.1 PackedF16 bug on linux x86")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        export_dirpath = td / "dump_here"
        model_slug_dirname = model_slug.replace("/", "___")
        cli_kwargs_slug = "__".join(f"{k}={v}" for k, v in cli_kwargs.items())
        dbg_path = (
            Path.cwd()
            / "failed_tests"
            / f"test_llm_cli_{model_slug_dirname}___{cli_kwargs_slug}"
        )
        # Fixed behavior change in: huggingface/transformers 4.53.0: Jun 26
        dump_llm(
            model_slug,
            export_dirpath=export_dirpath,
            debug_bundle_path=(dbg_path if IS_DEBUG else None),
            **cli_kwargs,
        )


def test_llama_export_io_npz():
    llm_exporter = LLMExporter.load(LlamaSlugs.DUMMY.value)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        total_tokens = 6
        (p_in, p_out), (pp_in, pp_out), (tg_in, tg_out) = (
            llm_exporter.dump_all_io_npz_kind(td, size=total_tokens)
        )
        pdic = {**np.load(p_in), **np.load(p_out)}
        ppdic = {**np.load(pp_in), **np.load(pp_out)}
        tgdic = {**np.load(tg_in), **np.load(tg_out)}
        token_gens_and_dic_list = [
            (total_tokens, pdic),
            (total_tokens // 2, ppdic),
            (1, tgdic),
        ]
        for n_tokens, dic in token_gens_and_dic_list:
            assert dic["input_ids"].shape == (1, n_tokens)
            assert dic["outputs"].shape == (1, 1, 32000)
            assert dic["out_cache_key_0"].shape == (1, 2, total_tokens, 4)
            assert dic["out_cache_value_0"].shape == (1, 2, total_tokens, 4)


def test_cli_can_skip_inference_modes(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "t2n_export_llm_to_tract",
            "-s",
            LlamaSlugs.DUMMY.value,
            "-e",
            "unused",
            "--no-check-inference-modes",
        ],
    )
    kwargs, _ = _parse_cli_to_kwargs()
    assert kwargs["check_inference_modes"] is False


@pytest.mark.skipif(
    torch_version() < "2.5.0", reason="SDPA enable_gqa needs torch >= 2.5"
)
def test_reified_sdpa_gqa_keeps_dynamic_query_length(monkeypatch, tmp_path):
    """A single-token GQA trace must not freeze the query length to 1.

    Only transformers versions whose SDPA integration packs single-token
    GQA queries (``pack_gqa``, from 5.23) can freeze it.
    """
    sdpa_attention = pytest.importorskip(
        "transformers.integrations.sdpa_attention"
    )
    if not hasattr(sdpa_attention, "pack_gqa"):
        pytest.skip("transformers does not pack single-token GQA queries")
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(LlamaSlugs.DUMMY.value)
    config.num_key_value_heads = 1
    config.model_type += "__t2n_gqa_debug"
    slug = LlamaSlugs.DUMMY.value + "__t2n_gqa_debug"
    monkeypatch.setitem(CUSTOM_CONFIGS, slug, config)
    monkeypatch.setitem(
        REMAP_MODEL_TYPE_TO_TOKENIZER_SLUG,
        config.model_type,
        LlamaSlugs.DUMMY.value,
    )
    dump_llm(
        slug,
        export_dirpath=tmp_path / "dump_here",
        force_module_dtype="f32",
        reify_sdpa_operator=True,
    )
