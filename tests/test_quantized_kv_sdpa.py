import subprocess
import tarfile

import numpy as np
import pytest
import torch

from torch_to_nnef import Frontend, TractNNEF, export_model_to_nnef
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.utils import torch_version

if torch_version() < "2.6.0":
    pytest.skip(
        "Paired custom operator capture requires PyTorch 2.6+",
        allow_module_level=True,
    )

from torch_to_nnef.op.extras.quantized_kv_sdpa import (
    quantized_kv_sdpa,  # noqa: E402
)


class Decoder(torch.nn.Module):
    def forward(self, q, k, v):
        return quantized_kv_sdpa(q, k, v, 0.125)


def _export(tmp_path, target, frontend):
    return export_model_to_nnef(
        model=Decoder().eval(),
        args=tuple(torch.randn(1, 2, 1, 64) for _ in range(3)),
        file_path_export=tmp_path / "model.nnef.tgz",
        input_names=["q", "k", "v"],
        output_names=["y"],
        inference_target=target,
        frontend=frontend,
    )


@pytest.mark.parametrize("frontend", [Frontend.JIT, Frontend.TORCH_EXPORT])
@pytest.mark.parametrize("version", ["0.23.3", None])
def test_decode(tmp_path, version, frontend):
    target = TractNNEF(version or TractNNEF.latest_version(), check_io=False)
    path = _export(tmp_path, target, frontend)
    with tarfile.open(path) as archive:
        assert (
            b" = tract_transformers_quantized_kv_sdpa("
            in archive.extractfile("graph.nnef").read()
        )
    # Four distinct values make loss of state or accidental reuse visible.
    src = tmp_path / "inputs.npz"
    dst = tmp_path / "outputs.npz"
    # Use exactly representable scores to test cache state independently
    # of quantization error. The two heads have different query weights.
    q = torch.zeros(1, 2, 1, 64)
    q[0, :, 0, 0] = torch.tensor([2.0, -3.0])
    k = torch.zeros(1, 2, 4, 64)
    k[:, :, :, 0] = torch.arange(4)
    v = torch.arange(4.0).view(1, 1, 4, 1).expand(1, 2, 4, 64).contiguous()
    # tract groups consecutive NPZ entries by input name.
    bundle = {
        f"turn_{turn}/{key}": data[:, :, turn : turn + 1].numpy()
        for key, data in (("q", q.expand_as(k)), ("k", k), ("v", v))
        for turn in range(4)
    }
    np.savez(src, **bundle)
    subprocess.run(
        target.tract_cli.run_save_outputs_cmd_str(path, src, dst), check=True
    )
    with np.load(dst) as outputs:
        for i in range(4):
            visible = slice(0, i + 1)
            expected = torch.nn.functional.scaled_dot_product_attention(
                q, k[:, :, visible], v[:, :, visible], scale=0.125
            )
            np.testing.assert_allclose(
                outputs[f"turn_{i}/y"], expected.numpy(), atol=1e-5
            )


def test_old_target(tmp_path):
    with pytest.raises(T2NErrorNotImplemented, match="requires tract"):
        _export(tmp_path, TractNNEF("0.23.1", check_io=False), Frontend.JIT)


def test_prefill_rejected():
    x = torch.zeros(1, 2, 3, 64)
    with pytest.raises(ValueError, match="matching"):
        Decoder()(x, x, x)
