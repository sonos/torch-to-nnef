import os
import string
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from tests.utils import (
    TRACT_INFERENCES_TO_TESTS_APPROX,
    check_model_io_test,
    cond_tract_gt_0_22_0,
)

from torch_to_nnef.utils import SemanticVersion

try:
    import nemo
    import nemo.collections.asr as nemo_asr  # noqa: F401
    import sentencepiece as spm
    from omegaconf import OmegaConf

    from torch_to_nnef.inference_target.tract import TractCheckTolerance
    from torch_to_nnef.remodeler import Stage, save_config
    from torch_to_nnef.torch_graph.ir_naming import VariableNamingScheme
    from torch_to_nnef_nemo import (
        PARAKEET_V3_SLUG,
        iter_export_params_for_generic_nemo_asr_model,
    )
    from torch_to_nnef_nemo.axis_registry import (
        AxisSymbolRegistry,
        load_axis_symbol_registry,
    )
    from torch_to_nnef_nemo.config import (
        CompressionConfig,
        NemoExportConfig,
        SubnetSelectionConfig,
    )
    from torch_to_nnef_nemo.constants import (
        LENGTH_INPUT_NAMES,
        LENGTH_OUTPUT_NAMES,
    )
    from torch_to_nnef_nemo.export import export_nemo_from_model
    from torch_to_nnef_nemo.model_loader import (
        FAST_CONFORMER_TDT_LARGE,
        MARBLENET_VAD,
        NEMOTRON_0_6B,
        QUARTZNET,
    )
    from torch_to_nnef_nemo.provider import NemoProvider
    from torch_to_nnef_nemo.registry_utils import (
        auto_populate_output_collapse_dims,
        dump_registry_from_signatures,
        tie_batch_symbols_in_registry,
        validate_registry_against_signatures,
    )
except ImportError as exp:
    print("disable test_nemo because:", exp)
    pytest.skip(
        reason="disabled since import of nemo_asr failed in some way",
        allow_module_level=True,
    )


ASSETS_DIR = Path(__file__).parent / "assets"


def _skip_unless_nemo_tract(inference_target):
    if not (
        cond_tract_gt_0_22_0(inference_target)
        and SemanticVersion.from_str(nemo.__version__) > "2.1.0"
    ):
        pytest.skip(
            "skip test for tract>0.22.0 && nemo>2.1 "
            "since tract needs fix & features"
        )


def _load_asr_model(model_slug):
    """Load a NeMo ASR model, trying ASRModel first then classification."""
    try:
        return nemo_asr.models.ASRModel.from_pretrained(
            model_name=model_slug, map_location=torch.device("cpu")
        )
    except FileNotFoundError:
        pass
    return nemo_asr.models.EncDecClassificationModel.from_pretrained(
        model_name=model_slug, map_location=torch.device("cpu")
    )


def _build_axis_registry(
    asr_model, inference_target, cfg: NemoExportConfig, shape_config=None
):
    """Build axis registry from model discovery or shape config file."""
    provider = NemoProvider(
        inference_target=inference_target,
        skip_preprocessor=cfg.subnet.skip_preprocessor,
        split_joint_decoder=cfg.subnet.split_joint_decoder,
        float_dtype=(
            torch.float16 if cfg.data_type == "float16" else torch.float32
        ),
        only_subnets=cfg.subnet.only_subnets,
    )
    raw_sigs = provider.discover_signatures(asr_model, Stage.RAW)
    if shape_config is None:
        default_reg = dump_registry_from_signatures(raw_sigs)
        return tie_batch_symbols_in_registry(default_reg)
    axis_reg = load_axis_symbol_registry(shape_config)
    validate_registry_against_signatures(raw_sigs, axis_reg)
    return axis_reg


# ---------------------------------------------------------------------------
# Random-weight model helpers
# ---------------------------------------------------------------------------
def _create_minimal_tokenizer(tokenizer_dir: str):
    """Train a tiny sentencepiece BPE tokenizer in *tokenizer_dir*.

    Creates ``tokenizer.model``, ``tokenizer.vocab`` and ``vocab.txt``
    (the latter is expected by NeMo's BPE mixin).
    """
    corpus_path = os.path.join(tokenizer_dir, "corpus.txt")
    with open(corpus_path, "w") as fh:
        for ch in string.ascii_lowercase + string.digits:
            fh.write((ch + " ") * 50 + "\n")
        for i in range(100):
            fh.write(f"hello world foo bar baz {i}\n")

    spm.SentencePieceTrainer.train(
        input=corpus_path,
        model_prefix=os.path.join(tokenizer_dir, "tokenizer"),
        vocab_size=128,
        model_type="bpe",
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
    )

    sp = spm.SentencePieceProcessor()
    sp.Load(os.path.join(tokenizer_dir, "tokenizer.model"))
    with open(os.path.join(tokenizer_dir, "vocab.txt"), "w") as fh:
        for i in range(sp.GetPieceSize()):
            fh.write(sp.IdToPiece(i) + "\n")


def _parakeet_v3_config(tokenizer_dir: str):
    """Configure a reduced-depth Parakeet V3-like model.

    Uses the same key dimensions as ``nvidia/parakeet-tdt-0.6b-v3``
    (128 mel features, 1024 encoder dim, 640 decoder dim, 2 LSTM layers)
    but only 2 conformer encoder layers for speed.
    """
    cfg = OmegaConf.create(
        {
            "sample_rate": 16000,
            "labels": [],
            "preprocessor": {
                "_target_": (
                    "nemo.collections.asr.modules"
                    ".AudioToMelSpectrogramPreprocessor"
                ),
                "sample_rate": 16000,
                "normalize": "per_feature",
                "window_size": 0.025,
                "window_stride": 0.01,
                "window": "hann",
                "features": 128,
                "n_fft": 512,
                "frame_splicing": 1,
                "dither": 1e-5,
                "pad_to": 0,
            },
            "encoder": {
                "_target_": ("nemo.collections.asr.modules.ConformerEncoder"),
                "feat_in": 128,
                "feat_out": -1,
                "n_layers": 2,
                "d_model": 1024,
                "subsampling": "striding",
                "subsampling_factor": 4,
                "subsampling_conv_channels": 1024,
                "ff_expansion_factor": 4,
                "self_attention_model": "rel_pos",
                "n_heads": 8,
                "xscaling": True,
                "untie_biases": True,
                "pos_emb_max_len": 5000,
                "conv_kernel_size": 31,
                "dropout": 0.0,
                "dropout_emb": 0.0,
                "dropout_att": 0.0,
            },
            "decoder": {
                "_target_": ("nemo.collections.asr.modules.RNNTDecoder"),
                "normalization_mode": None,
                "random_state_sampling": False,
                "blank_as_pad": True,
                "prednet": {
                    "pred_hidden": 640,
                    "pred_rnn_layers": 2,
                },
                "vocab_size": 0,
            },
            "joint": {
                "_target_": "nemo.collections.asr.modules.RNNTJoint",
                "log_softmax": None,
                "preserve_memory": False,
                "fused_batch_size": 8,
                "jointnet": {
                    "joint_hidden": 640,
                    "activation": "relu",
                    "encoder_hidden": 1024,
                    "pred_hidden": 640,
                },
                "num_classes": 0,
                "vocabulary": [],
            },
            "tokenizer": {"dir": tokenizer_dir, "type": "bpe"},
            "model_defaults": {
                "enc_hidden": 1024,
                "pred_hidden": 640,
                "joint_hidden": 640,
            },
            "loss": {
                "loss_name": "default",
                "warprnnt_numba_kwargs": {"fastemit_lambda": 0.0},
            },
            "decoding": {
                "strategy": "greedy_batch",
                "greedy": {"max_symbols": 10},
            },
        }
    )
    return cfg


def _create_parakeet_v3_random_weights(tokenizer_dir: str):
    model = nemo_asr.models.EncDecRNNTBPEModel(
        cfg=_parakeet_v3_config(tokenizer_dir), trainer=None
    )
    model.eval()
    return model


def _create_nemotron_random_weights(tokenizer_dir: str):
    """Build NeMo 3's prompt-conditioned streaming RNNT without downloads.

    Architecture settings follow NVIDIA's Nemotron 3.5 0.6B config:
    https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/blob/ea30d66debe3740a08b573244286791d423d6b3e/config.json
    and NeMo v3.0.0's fastconformer_transducer_bpe_streaming_prompt.yaml.
    Encoder depth and vocabulary are reduced; dropout is disabled.
    Uses the upstream training YAML's [70, 6] attention context.
    """
    from nemo.collections.asr.models.rnnt_bpe_models_prompt import (
        EncDecRNNTBPEModelWithPrompt,
    )

    cfg = _parakeet_v3_config(tokenizer_dir)
    cfg.encoder.update(
        {
            "subsampling": "dw_striding",
            "subsampling_factor": 8,
            "subsampling_conv_channels": 256,
            "causal_downsampling": True,
            "use_bias": False,
            "att_context_size": [70, 6],
            "att_context_style": "chunked_limited",
            "xscaling": False,
            "conv_kernel_size": 9,
            "conv_norm_type": "layer_norm",
            "conv_context_size": "causal",
        }
    )
    cfg.model_defaults.update(
        {
            "initialize_prompt_feature": True,
            "num_prompts": 128,
            "norm": "None",
            "prompt_dictionary": {"en-US": 0, "auto": 101},
        }
    )
    model = EncDecRNNTBPEModelWithPrompt(cfg=cfg, trainer=None)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Legacy helper: per-subnet check via iter_export_params (no axis registry)
# ---------------------------------------------------------------------------
def check_export_asr_model_legacy(
    model_slug,
    skip_preprocessor=False,
    check_io_tolerance=None,
):
    inference_target = TRACT_INFERENCES_TO_TESTS_APPROX[0]
    _skip_unless_nemo_tract(inference_target)
    if check_io_tolerance is not None:
        inference_target = inference_target.with_check_io_tolerance(
            check_io_tolerance
        )
    asr_model = _load_asr_model(model_slug)

    # Build default axis registry so batch symbols are unified
    # (e.g. AUDIO_SIGNAL__BATCH and LENGTH__BATCH both become BATCH).
    # Without this, tract can't prove reshape symbol equalities.
    provider = NemoProvider(
        inference_target=inference_target,
        skip_preprocessor=skip_preprocessor,
        split_joint_decoder=False,
        float_dtype=torch.float32,
    )
    raw_sigs = provider.discover_signatures(asr_model, Stage.RAW)
    default_reg = dump_registry_from_signatures(raw_sigs)
    axis_reg = tie_batch_symbols_in_registry(default_reg)

    for export_params in iter_export_params_for_generic_nemo_asr_model(
        asr_model,
        inference_target,
        skip_preprocessor=skip_preprocessor,
        axis_registry=axis_reg,
    ):
        check_model_io_test(
            model=export_params.model,
            test_input=export_params.test_input,
            inference_target=export_params.inference_target,
            input_names=export_params.input_names,
            output_names=export_params.output_names,
            custom_extensions=export_params.custom_extensions,
            check_io_names_qte_match=False,
        )


# ---------------------------------------------------------------------------
# Public API helper: export_nemo_from_model + NemoExportConfig
# ---------------------------------------------------------------------------
def check_export_asr_model(
    model_slug,
    cfg: NemoExportConfig = None,
    shape_config: Path = None,
):
    """Export a NeMo ASR model using the public programmatic API."""
    inference_target = TRACT_INFERENCES_TO_TESTS_APPROX[0]
    _skip_unless_nemo_tract(inference_target)

    if cfg is None:
        cfg = NemoExportConfig()

    asr_model = _load_asr_model(model_slug)
    asr_model.eval()

    axis_reg = _build_axis_registry(
        asr_model, inference_target, cfg, shape_config=shape_config
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        export_dir = Path(tmpdir) / "export"
        export_dir.mkdir()
        export_nemo_from_model(
            model=asr_model,
            target=inference_target,
            export_dir=export_dir,
            axis_reg=axis_reg,
            cfg=cfg,
        )


# ---------------------------------------------------------------------------
# Default export for each model (legacy per-subnet path)
# ---------------------------------------------------------------------------
@pytest.mark.ci_skip
def test_nemo_asr_parakeet_v3():
    check_export_asr_model_legacy(PARAKEET_V3_SLUG)


def test_nemo_asr_marblenet_vad():
    """Lightweight CI smoke test using MarbleNet VAD (~5 MB)."""
    check_export_asr_model_legacy(
        MARBLENET_VAD,
        check_io_tolerance=TractCheckTolerance.APPROXIMATE,
    )


@pytest.mark.ci_skip
@pytest.mark.parametrize(
    "model_slug, check_io_tolerance",
    [
        pytest.param(
            NEMOTRON_0_6B,
            TractCheckTolerance.APPROXIMATE,
            id=NEMOTRON_0_6B,
        ),
        pytest.param(
            QUARTZNET,
            TractCheckTolerance.VERY,
            id=QUARTZNET,
        ),
        pytest.param(
            FAST_CONFORMER_TDT_LARGE,
            TractCheckTolerance.APPROXIMATE,
            id=FAST_CONFORMER_TDT_LARGE,
        ),
    ],
)
def test_nemo_model_export(model_slug, check_io_tolerance):
    check_export_asr_model_legacy(
        model_slug, check_io_tolerance=check_io_tolerance
    )


# ---------------------------------------------------------------------------
# Config variant tests: VAD-heavy for fast iteration
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "model_slug, cfg",
    [
        pytest.param(
            MARBLENET_VAD,
            NemoExportConfig(
                subnet=SubnetSelectionConfig(skip_preprocessor=True),
            ),
            id="vad-skip-preprocessor",
        ),
        pytest.param(
            MARBLENET_VAD,
            NemoExportConfig(data_type="float16"),
            id="vad-float16",
            marks=pytest.mark.skip(reason="float16 export under investigation"),
        ),
        pytest.param(
            MARBLENET_VAD,
            NemoExportConfig(
                subnet=SubnetSelectionConfig(only_subnets=["preprocessor"]),
            ),
            id="vad-only-preprocessor",
        ),
        pytest.param(
            MARBLENET_VAD,
            NemoExportConfig(
                subnet=SubnetSelectionConfig(only_subnets=["encoder"]),
            ),
            id="vad-only-encoder",
        ),
        pytest.param(
            MARBLENET_VAD,
            NemoExportConfig(
                compression=CompressionConfig(compress_method="min_max_q4_0"),
            ),
            id="vad-quant-q4_0",
        ),
        pytest.param(
            MARBLENET_VAD,
            NemoExportConfig(
                compression=CompressionConfig(
                    compress_method="min_max_q4_0_all",
                ),
            ),
            id="vad-quant-q4_0-all",
            marks=pytest.mark.xfail(
                reason="quantized weights cause tract IO mismatch"
            ),
        ),
        pytest.param(
            MARBLENET_VAD,
            NemoExportConfig(naming_scheme=VariableNamingScheme.RAW),
            id="vad-naming-raw",
        ),
        pytest.param(
            MARBLENET_VAD,
            NemoExportConfig(
                compression=CompressionConfig(dump_checked_io=True),
            ),
            id="vad-dump-checked-io",
        ),
        pytest.param(
            FAST_CONFORMER_TDT_LARGE,
            NemoExportConfig(
                subnet=SubnetSelectionConfig(split_joint_decoder=True),
            ),
            id="fast-conformer-split-decoder",
            marks=pytest.mark.ci_skip,
        ),
    ],
)
def test_nemo_export_config_variants(model_slug, cfg):
    check_export_asr_model(model_slug, cfg=cfg)


# ---------------------------------------------------------------------------
# Shape config tests: axis registry loaded from YAML
# ---------------------------------------------------------------------------
@pytest.mark.ci_skip
@pytest.mark.parametrize(
    "model_slug, shape_config, extra_cfg",
    [
        pytest.param(
            PARAKEET_V3_SLUG,
            ASSETS_DIR / "shapes.parakeet.yaml",
            NemoExportConfig(
                subnet=SubnetSelectionConfig(split_joint_decoder=True),
            ),
            id="parakeet-shapes-full",
        ),
        pytest.param(
            MARBLENET_VAD,
            ASSETS_DIR / "shapes.marblenet.collapsed.yaml",
            NemoExportConfig(),
            id="vad-collapsed",
        ),
    ],
)
def test_nemo_export_shape_config(model_slug, shape_config, extra_cfg):
    check_export_asr_model(model_slug, cfg=extra_cfg, shape_config=shape_config)


@pytest.mark.parametrize("model_kind", ["parakeet", "nemotron"])
def test_nemo_export_random_weights(model_kind):
    """Check random-weight subnet outputs in tract with Parakeet's YAML."""
    if (
        model_kind == "nemotron"
        and SemanticVersion.from_str(nemo.__version__) < "3.0.0"
    ):
        pytest.skip("Nemotron prompt model requires NeMo 3")
    torch.manual_seed(0)
    inference_target = TRACT_INFERENCES_TO_TESTS_APPROX[0]
    _skip_unless_nemo_tract(inference_target)

    cfg = NemoExportConfig(
        subnet=SubnetSelectionConfig(split_joint_decoder=True),
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tokenizer_dir = os.path.join(tmpdir, "tokenizer")
        os.makedirs(tokenizer_dir)
        _create_minimal_tokenizer(tokenizer_dir)

        factory = (
            _create_nemotron_random_weights
            if model_kind == "nemotron"
            else _create_parakeet_v3_random_weights
        )
        asr_model = factory(tokenizer_dir)

        shape_config = ASSETS_DIR / "shapes.parakeet.yaml"
        axis_reg = _build_axis_registry(
            asr_model, inference_target, cfg, shape_config=shape_config
        )

        export_dir = Path(tmpdir) / "export"
        export_dir.mkdir()
        export_nemo_from_model(
            model=asr_model,
            target=inference_target,
            export_dir=export_dir,
            axis_reg=axis_reg,
            cfg=cfg,
        )
        expected = {"preprocessor", "encoder", "decoder", "joint"}
        if model_kind == "nemotron":
            expected.add("prompt")
        assert {p.name for p in export_dir.glob("*.nnef.tgz")} == {
            f"{name}.nnef.tgz" for name in expected
        }


def test_auto_populate_output_collapse_follows_fed_back_state_axis():
    """A fed-back state collapses its input's batch axis, not axis 0."""
    registry = AxisSymbolRegistry.empty()
    registry.symbols_per_input = {
        "decoder.targets": {0: "TARGETS__BATCH", 1: "TARGETS__TIME"},
        "decoder.states_0": {1: "STATES_0__BATCH"},
        "decoder_joint.input_states_1": {1: "INPUT_STATES_1__BATCH"},
    }
    registry.input_collapse_dims = {
        "decoder.targets": ["TARGETS__BATCH"],
        "decoder.states_0": ["STATES_0__BATCH"],
        "decoder_joint.input_states_1": ["INPUT_STATES_1__BATCH"],
    }
    registry.outputs_keep_per_subnet = {
        "decoder": ["outputs", "states_0", "lengths"],
        "decoder_joint": ["outputs", "output_states_1"],
    }
    registry.output_collapse_dims = {"decoder.lengths": []}
    auto_populate_output_collapse_dims(registry)
    assert registry.output_collapse_dims == {
        "decoder.outputs": [0],
        "decoder.states_0": [1],
        "decoder.lengths": [],
        "decoder_joint.outputs": [0],
        "decoder_joint.output_states_1": [1],
    }


_BATCH_COLLAPSED_DECODER = """
decoder:
  inputs:
    targets:
      original_shape: [TARGETS__BATCH, TARGETS__TIME]
      collapse_dims: [TARGETS__BATCH]
      eval_symbols:
        TARGETS__TIME: 1
    target_length:
      original_shape: [TARGET_LENGTH__BATCH]
      collapse_dims: [TARGET_LENGTH__BATCH]
      bind_scalar_to_dim_size: targets.TARGETS__TIME
    states_0:
      original_shape: [2, STATES_0__BATCH, 640]
      collapse_dims: [STATES_0__BATCH]
    states_1:
      original_shape: [2, STATES_1__BATCH, 640]
      collapse_dims: [STATES_1__BATCH]
  outputs_keep: [outputs, states_0, states_1]
  outputs:
    outputs:
      collapse_dims: [2]
"""

_BATCH_COLLAPSED_DECODER_JOINT = """
decoder_joint:
  inputs:
    encoder_outputs:
      original_shape: [ENCODER_OUTPUTS__BATCH, 1024, ENCODER_OUTPUTS__TIME]
      collapse_dims: [ENCODER_OUTPUTS__BATCH, ENCODER_OUTPUTS__TIME]
    targets:
      original_shape: [TARGETS__BATCH, TARGETS__TIME]
      collapse_dims: [TARGETS__BATCH]
      eval_symbols:
        TARGETS__TIME: 1
    target_length:
      original_shape: [TARGET_LENGTH__BATCH]
      collapse_dims: [TARGET_LENGTH__BATCH]
      bind_scalar_to_dim_size: targets.TARGETS__TIME
    input_states_1:
      original_shape: [2, INPUT_STATES_1__BATCH, 640]
      collapse_dims: [INPUT_STATES_1__BATCH]
    input_states_2:
      original_shape: [2, INPUT_STATES_2__BATCH, 640]
      collapse_dims: [INPUT_STATES_2__BATCH]
  outputs_keep: [outputs, output_states_1, output_states_2]
"""


@pytest.mark.parametrize(
    "split_joint_decoder,states",
    [
        (True, {"states_0": "states_0_out", "states_1": "states_1_out"}),
        (
            False,
            {
                "input_states_1": "output_states_1",
                "input_states_2": "output_states_2",
            },
        ),
    ],
    ids=["decoder", "decoder_joint"],
)
def test_nemo_export_parakeet_decoder_batch_collapsed_states(
    split_joint_decoder, states
):
    """Batch-collapsed decoder states can be fed back step after step.

    The two-layer prediction net takes `[2, 640]` states; the exported
    decoder must return them as `[2, 640]` too (it returned `[2, 1, 640]`),
    so Tract can be fed its own output states at the next step.
    """
    torch.manual_seed(0)
    inference_target = TRACT_INFERENCES_TO_TESTS_APPROX[0]
    _skip_unless_nemo_tract(inference_target)
    from nemo.core.classes.common import typecheck

    import torch_to_nnef_nemo.export as exporter

    subnet = "decoder" if split_joint_decoder else "decoder_joint"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        tokenizer_dir = tmp / "tokenizer"
        tokenizer_dir.mkdir()
        _create_minimal_tokenizer(str(tokenizer_dir))
        asr_model = _create_parakeet_v3_random_weights(str(tokenizer_dir))
        shape_config = tmp / "shapes.yaml"
        if split_joint_decoder:
            text = (ASSETS_DIR / "shapes.parakeet.yaml").read_text()
            start = text.index("\ndecoder:\n")
            end = text.index("\njoint:\n")
            text = text[:start] + _BATCH_COLLAPSED_DECODER + text[end:]
        else:
            text = _BATCH_COLLAPSED_DECODER_JOINT
        shape_config.write_text(text)
        subnets = SubnetSelectionConfig(split_joint_decoder=split_joint_decoder)
        axis_reg = _build_axis_registry(
            asr_model,
            inference_target,
            NemoExportConfig(subnet=subnets),
            shape_config=shape_config,
        )
        auto_populate_output_collapse_dims(axis_reg)

        captured = {}
        original = exporter.export_model_to_nnef

        def capture(**kwargs):
            captured.update(kwargs)
            return original(**kwargs)

        exporter.export_model_to_nnef = capture
        try:
            export_dir = tmp / "export"
            export_dir.mkdir()
            export_nemo_from_model(
                model=asr_model,
                target=inference_target,
                export_dir=export_dir,
                axis_reg=axis_reg,
                cfg=NemoExportConfig(
                    subnet=SubnetSelectionConfig(
                        split_joint_decoder=split_joint_decoder,
                        only_subnets=[subnet],
                    ),
                ),
            )
        finally:
            exporter.export_model_to_nnef = original

        names = captured["input_names"]
        output_names = captured["output_names"]
        assert set(states.values()) <= set(output_names)
        current = dict(zip(names, captured["args"], strict=True))
        for step in range(3):
            with torch.no_grad(), typecheck.disable_checks():
                expected = dict(
                    zip(
                        output_names,
                        captured["model"](*(current[n] for n in names)),
                        strict=True,
                    )
                )
            inputs, outputs = tmp / f"in{step}.npz", tmp / f"out{step}.npz"
            np.savez(inputs, **{n: current[n].numpy() for n in names})
            subprocess.run(
                inference_target.tract_cli.run_save_outputs_cmd_str(
                    captured["file_path_export"], inputs, outputs
                ),
                check=True,
                capture_output=True,
            )
            got = dict(np.load(outputs))
            for name, value in expected.items():
                np.testing.assert_allclose(
                    got[name], value.numpy(), atol=1e-4, err_msg=name
                )
            for state_in, state_out in states.items():
                assert got[state_out].shape == tuple(current[state_in].shape)
                current[state_in] = torch.from_numpy(got[state_out])
            current["targets"] = torch.randint(
                0, 5, current["targets"].shape, dtype=current["targets"].dtype
            )


@pytest.mark.parametrize("frontend", ["jit", "torch_export"])
@pytest.mark.parametrize("batch_one", [False, True])
def test_parakeet_frontend_replay(tmp_path, monkeypatch, frontend, batch_one):
    """Qualify all four public exports with bounded, caller-chosen contracts."""
    from parakeet_replay import check_subnet, shape_contracts

    import torch_to_nnef_nemo.export as exporter
    from torch_to_nnef import Frontend
    from torch_to_nnef.utils import torch_version

    if torch_version() < "2.11.0":
        pytest.skip("paired Parakeet replay requires newer spectral capture")
    frontend = Frontend(frontend)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    _create_minimal_tokenizer(str(tokenizer))
    model = _create_parakeet_v3_random_weights(str(tokenizer))
    target = TRACT_INFERENCES_TO_TESTS_APPROX[0]
    cfg = NemoExportConfig(
        frontend=frontend,
        subnet=SubnetSelectionConfig(split_joint_decoder=True),
        export_dynamic_shapes=shape_contracts(batch_one)
        if frontend == Frontend.TORCH_EXPORT
        else {},
    )
    shape_file = (
        "shapes.parakeet.batch_one.yaml"
        if batch_one
        else "shapes.parakeet.yaml"
    )
    registry = _build_axis_registry(
        model, target, cfg, shape_config=ASSETS_DIR / shape_file
    )
    original = exporter.export_model_to_nnef
    checked = []

    def export_and_replay(**kwargs):
        path = original(**kwargs)
        check_subnet(path, kwargs, frontend, batch_one)
        checked.append(path.name)
        return path

    monkeypatch.setattr(exporter, "export_model_to_nnef", export_and_replay)
    exporter.export_nemo_from_model(
        model=model,
        target=target,
        export_dir=tmp_path,
        axis_reg=registry,
        cfg=cfg,
    )
    assert checked == [
        f"{name}.nnef.tgz"
        for name in ("preprocessor", "encoder", "decoder", "joint")
    ]


@pytest.mark.ci_skip
def test_nemo_export_vad_batch_collapsed():
    """Export VAD with batch-collapsed dims, bound lengths.

    Builds a collapsed registry from the discovered default,
    exercises BoundaryAdapter (collapse + bind + output filter).
    """
    inference_target = TRACT_INFERENCES_TO_TESTS_APPROX[0]
    _skip_unless_nemo_tract(inference_target)

    cfg = NemoExportConfig()
    asr_model = _load_asr_model(MARBLENET_VAD)
    asr_model.eval()

    # Discover default registry
    provider = NemoProvider(
        inference_target=inference_target,
        skip_preprocessor=False,
        split_joint_decoder=False,
        float_dtype=torch.float32,
    )
    raw_sigs = provider.discover_signatures(asr_model, Stage.RAW)
    default_reg = dump_registry_from_signatures(raw_sigs)
    default_reg = tie_batch_symbols_in_registry(default_reg)

    # Build collapsed registry: collapse all BATCH dims
    collapse_dims = {}
    for qname, axes in default_reg.symbols_per_input.items():
        batch_syms = [
            str(s) for s in axes.values() if str(s).upper().endswith("__BATCH")
        ]
        if batch_syms:
            collapse_dims[qname] = batch_syms

    # Bind scalar: for each length input, bind to the time dim of the
    # corresponding signal input in the same subnet.
    bind_to_dim = {}
    for qname, _axes in default_reg.symbols_per_input.items():
        subnet, _, inp_name = qname.rpartition(".")
        if inp_name not in LENGTH_INPUT_NAMES:
            continue
        for sibling_q, sibling_axes in default_reg.symbols_per_input.items():
            if not sibling_q.startswith(f"{subnet}.") or sibling_q == qname:
                continue
            time_syms = [
                (str(s), sibling_q.split(".", 1)[1])
                for s in sibling_axes.values()
                if str(s).upper().endswith("__TIME")
            ]
            if time_syms:
                sym, sibling_name = time_syms[0]
                bind_to_dim[qname] = f"{sibling_name}.{sym}"
                break

    # Verify every length input got a bind
    length_inputs = [
        q
        for q in default_reg.symbols_per_input
        if q.rpartition(".")[2] in LENGTH_INPUT_NAMES
    ]
    assert set(length_inputs) <= set(bind_to_dim), (
        f"some length inputs have no bind: "
        f"{set(length_inputs) - set(bind_to_dim)}"
    )

    # Strip length outputs: keep only non-length outputs per subnet
    outputs_keep = {}
    for subnet, keep_list in default_reg.outputs_keep_per_subnet.items():
        filtered = [o for o in keep_list if o not in LENGTH_OUTPUT_NAMES]
        if filtered and len(filtered) < len(keep_list):
            outputs_keep[subnet] = filtered
        else:
            outputs_keep[subnet] = keep_list

    collapsed_reg = AxisSymbolRegistry(
        symbols_per_input=default_reg.symbols_per_input,
        rank_per_input=default_reg.rank_per_input,
        bind_to_dim=bind_to_dim,
        input_collapse_dims=collapse_dims,
        renamed_symbols_per_subnet=default_reg.renamed_symbols_per_subnet,
        outputs_keep_per_subnet=outputs_keep,
        original_shape_per_input=default_reg.original_shape_per_input,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        export_dir = Path(tmpdir) / "export"
        export_dir.mkdir()
        export_nemo_from_model(
            model=asr_model,
            target=inference_target,
            export_dir=export_dir,
            axis_reg=collapsed_reg,
            cfg=cfg,
        )


# ---------------------------------------------------------------------------
# Dry-run: dump shape config template and verify round-trip
# ---------------------------------------------------------------------------
@pytest.mark.ci_skip
def test_nemo_dump_shape_config_dry_run():
    """Dump shape config YAML for VAD and verify round-trip."""
    inference_target = TRACT_INFERENCES_TO_TESTS_APPROX[0]
    _skip_unless_nemo_tract(inference_target)

    asr_model = _load_asr_model(MARBLENET_VAD)
    asr_model.eval()

    provider = NemoProvider(
        inference_target=inference_target,
        skip_preprocessor=False,
        split_joint_decoder=False,
        float_dtype=torch.float32,
    )
    raw_sigs = provider.discover_signatures(asr_model, Stage.RAW)
    default_reg = dump_registry_from_signatures(raw_sigs)
    default_reg = tie_batch_symbols_in_registry(default_reg)

    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "shapes.vad.yaml"
        save_config(config_path, default_reg)

        # Verify the YAML is parseable and round-trips
        reloaded_reg = load_axis_symbol_registry(config_path)
        validate_registry_against_signatures(raw_sigs, reloaded_reg)

        # Verify the reloaded registry can be used for export
        export_dir = Path(tmpdir) / "export"
        export_dir.mkdir()
        cfg = NemoExportConfig()
        export_nemo_from_model(
            model=asr_model,
            target=inference_target,
            export_dir=export_dir,
            axis_reg=reloaded_reg,
            cfg=cfg,
        )
