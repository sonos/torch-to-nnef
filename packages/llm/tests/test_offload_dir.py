"""Offload directory option of the LLM exporters."""

import pytest
from torch import nn

from torch_to_nnef.exceptions import T2NErrorMisuse
from torch_to_nnef.tensor.offload import ON_DISK_DEVICE_MAP_KEY
from torch_to_nnef_llm import loader
from torch_to_nnef_llm.cli import _parse_cli_to_kwargs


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


def test_cli_parses_offload_dir_and_experts_compression(monkeypatch, tmp_path):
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
            "-c",
            "min_max_q4_0_experts",
        ],
    )
    kwargs, _ = _parse_cli_to_kwargs()
    assert kwargs["offload_dir"] == tmp_path
    assert kwargs["compression_method"] == "min_max_q4_0_experts"


def test_cli_offload_dir_defaults_to_none(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["t2n_export_llm_to_tract", "-s", "unused/slug", "-e", "unused"],
    )
    kwargs, _ = _parse_cli_to_kwargs()
    assert kwargs["offload_dir"] is None


def test_offload_dir_rejected_for_builtin_test_configs(tmp_path):
    from torch_to_nnef_llm.config import CUSTOM_CONFIGS

    if not CUSTOM_CONFIGS:
        pytest.skip("no built-in test config with this transformers")
    with pytest.raises(T2NErrorMisuse, match="built-in test configs"):
        loader.load_model(
            next(iter(CUSTOM_CONFIGS)),
            device_map=ON_DISK_DEVICE_MAP_KEY,
            offload_dir=tmp_path,
        )


def test_offload_dir_rejected_for_peft_fallback(tmp_path):
    # no config.json: load_model would fall back to a PEFT adapter
    (tmp_path / "adapter").mkdir()
    with pytest.raises(T2NErrorMisuse, match="PEFT adapter fallback"):
        loader.load_model(
            local_dir=tmp_path / "adapter",
            device_map=ON_DISK_DEVICE_MAP_KEY,
            offload_dir=tmp_path / "offload",
        )
