import pytest
import torch

from torch_to_nnef_llm import loader

transformers = pytest.importorskip("transformers")


def test_force_module_dtype_keeps_f32_rotary_buffers(tmp_path):
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=100,
    )
    reference = transformers.LlamaForCausalLM(config)
    reference.save_pretrained(tmp_path)

    model = loader.load_model(
        local_dir=tmp_path, force_module_dtype="f16", trust_remote_code=False
    )

    assert model.model.layers[0].self_attn.q_proj.weight.dtype == torch.float16
    inv_freq = model.model.rotary_emb.inv_freq
    assert inv_freq.dtype == torch.float32
    assert torch.equal(inv_freq, reference.model.rotary_emb.inv_freq)


def test_shared_f32_buffer_is_kept_on_every_owner():
    shared = torch.arange(4, dtype=torch.float32)

    class Child(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("inv_freq", shared, persistent=False)

    model = torch.nn.Sequential(Child(), Child())
    model = loader._cast_keeping_f32_buffers(model, torch.float16)
    assert all(m.inv_freq.dtype == torch.float32 for m in model)
    assert model[0].inv_freq is model[1].inv_freq
