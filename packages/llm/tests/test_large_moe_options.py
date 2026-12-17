"""Offload directory and MoE expert options of the LLM exporters."""

from types import SimpleNamespace

import pytest
from torch import nn

from torch_to_nnef.exceptions import T2NErrorMisuse
from torch_to_nnef.tensor.offload import ON_DISK_DEVICE_MAP_KEY
from torch_to_nnef_llm import loader
from torch_to_nnef_llm.cli import _parse_cli_to_kwargs
from torch_to_nnef_llm.exporter import mark_moe_experts_from_options
from torch_to_nnef_llm.multimodal_exporter import (
    MultiModalExporter,
    dump_multimodal,
)


def test_t2n_offload_stores_weights_under_offload_dir(monkeypatch, tmp_path):
    model = nn.Module()
    calls = {}

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(slug_or_dir, **kwargs):
            return model

    def fake_dispatch(model, checkpoint, **kwargs):
        calls["offload_dir"] = kwargs["offload_dir"]

    monkeypatch.setattr(
        loader, "t2n_load_checkpoint_and_dispatch", fake_dispatch
    )
    raw_from_pretrained = loader._from_pretrained.__wrapped__.__wrapped__
    parent = tmp_path / "big_disk"
    raw_from_pretrained(
        tmp_path,
        _FakeAutoModel,
        transformers=object(),
        huggingface_hub=object(),
        device_map=ON_DISK_DEVICE_MAP_KEY,
        t2n_offload_dir=parent,
    )
    # a fresh directory per load, under the requested one
    assert calls["offload_dir"].parent == parent
    assert calls["offload_dir"].is_dir()


def test_offload_dir_needs_a_device_map(tmp_path):
    with pytest.raises(T2NErrorMisuse, match="offload_dir"):
        loader.load_model("unused/slug", offload_dir=tmp_path)


def test_cli_parses_large_moe_options(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "sys.argv",
        [
            "t2n_export_multimodal_to_tract",
            "-s",
            "unused/slug",
            "-e",
            "unused",
            "--device-map",
            ON_DISK_DEVICE_MAP_KEY,
            "--offload-dir",
            str(tmp_path),
            "--quantize-moe-experts",
            "q40",
            "--moe-expert-layout",
            "linear",
        ],
    )
    kwargs, _ = _parse_cli_to_kwargs()
    assert kwargs["offload_dir"] == tmp_path
    assert kwargs["quantize_moe_experts"] == "q40"
    assert kwargs["moe_expert_layout"] == "linear"


def test_cli_defaults_leave_moe_and_offload_unchanged(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["t2n_export_llm_to_tract", "-s", "unused/slug", "-e", "unused"],
    )
    kwargs, _ = _parse_cli_to_kwargs()
    assert kwargs["offload_dir"] is None
    assert kwargs["quantize_moe_experts"] is None
    assert kwargs["moe_expert_layout"] is None


@pytest.mark.parametrize(
    "quantize, layout, expected",
    [
        (None, None, None),
        ("q40", None, {"quantize_q40": True, "layout": None}),
        ("q40", "linear", {"quantize_q40": True, "layout": "linear"}),
        (None, "linear", {"quantize_q40": False, "layout": "linear"}),
    ],
)
def test_mark_moe_experts_from_options(quantize, layout, expected):
    calls = []
    exporter = SimpleNamespace(
        mark_moe_experts_for_q40=lambda **kw: calls.append(kw) or 3
    )
    marked = mark_moe_experts_from_options(exporter, quantize, layout)
    assert calls == ([] if expected is None else [expected])
    assert marked == (0 if expected is None else 3)


def test_dump_multimodal_rejects_unknown_expert_quantization(monkeypatch):
    def no_load(*args, **kwargs):
        raise AssertionError("validated before loading the model")

    monkeypatch.setattr(MultiModalExporter, "load", no_load)
    with pytest.raises(T2NErrorMisuse, match="quantize_moe_experts"):
        dump_multimodal("unused/slug", quantize_moe_experts="q8")


def test_dump_multimodal_marks_decoder_experts(monkeypatch, tmp_path):
    calls = {}

    class _Stop(Exception):
        pass

    def mark(**kwargs):
        calls["mark"] = kwargs
        raise _Stop  # the export itself is not under test

    decoder = SimpleNamespace(mark_moe_experts_for_q40=mark)

    def fake_load(*args, **kwargs):
        calls["load"] = kwargs
        return SimpleNamespace(decoder_exporter=decoder)

    monkeypatch.setattr(MultiModalExporter, "load", fake_load)
    with pytest.raises(_Stop):
        dump_multimodal(
            "unused/slug",
            device_map=ON_DISK_DEVICE_MAP_KEY,
            offload_dir=tmp_path,
            quantize_moe_experts="q40",
            moe_expert_layout="linear",
        )
    assert calls["load"]["offload_dir"] == tmp_path
    assert calls["mark"] == {"quantize_q40": True, "layout": "linear"}
