"""`aten::zeros` keeps an explicit `dtype` argument.

The traced placeholder used to drop `dtype` and fall back to float32, so a
half-precision model concatenating a zero row (a feature bank, padding)
promoted everything downstream through f32 casts.
"""

import tarfile
import tempfile
from pathlib import Path

import torch
from torch import nn

from torch_to_nnef.export import export_model_to_nnef
from torch_to_nnef.inference_target import TractNNEF


class _ZeroRowBank(nn.Module):
    def forward(self, x):
        zero = torch.zeros((1, x.shape[-1]), dtype=x.dtype)
        return torch.cat([zero, x], dim=0) * x[:1]


def test_zeros_keep_explicit_dtype():
    model = _ZeroRowBank()
    x = torch.randn(3, 4).half()
    assert model(x).dtype == torch.float16
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "model.nnef.tgz"
        export_model_to_nnef(
            model=model,
            args=(x,),
            file_path_export=out,
            inference_target=TractNNEF(
                version=TractNNEF.latest_version(), check_io=False
            ),
        )
        with tarfile.open(out) as tar:
            graph = tar.extractfile("graph.nnef").read().decode()
    assert "to = 'f32'" not in graph, graph
