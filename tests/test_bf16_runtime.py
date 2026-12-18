"""Run BF16 archives through the first released tract with BF16 kernels."""

import subprocess
import tarfile

import numpy as np
import pytest
import torch
from torch import nn

from tests.utils import tract_target, tract_versions_just_below
from torch_to_nnef import TractNNEF, export_model_to_nnef
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.frontend import Frontend
from torch_to_nnef.inference_target.tract import BF16_MIN_VERSION
from torch_to_nnef.utils import torch_version

# The two capture frontends and CPU BF16 reference kernels are available
# together on the PyTorch 2.6+ jobs. Older jobs retain the graph tests.
pytestmark = pytest.mark.skipif(
    torch_version() < "2.6.0", reason="paired BF16 CPU checks need torch 2.6"
)


@pytest.fixture(params=[Frontend.JIT, Frontend.TORCH_EXPORT])
def frontend(request):
    return request.param


def _run(
    tmp_path, frontend, model, args, *, version=None, reference=None, **options
):
    target = TractNNEF(
        TractNNEF.latest_version() if version is None else version,
        check_io=reference is None,
        **options,
    )
    path = export_model_to_nnef(
        model=model.eval().bfloat16(),
        args=args,
        file_path_export=tmp_path / "model.nnef.tgz",
        input_names=[f"x{i}" for i in range(len(args))],
        output_names=["y"],
        inference_target=target,
        frontend=frontend,
    )
    if reference is not None:
        # Tract accepts BF16 inputs widened to f32 in CLI bundles and
        # saves BF16 results in f32 without changing their values.
        src = tmp_path / "in.npz"
        dst = tmp_path / "out.npz"
        np.savez(
            src, **{f"x{i}": x.float().numpy() for i, x in enumerate(args)}
        )
        subprocess.run(
            target.tract_cli.run_save_outputs_cmd_str(path, src, dst),
            check=True,
        )
        with np.load(dst) as outputs:
            torch.testing.assert_close(
                torch.from_numpy(outputs["y"]),
                reference,
                atol=0.002,
                rtol=0.008,
            )
    with tarfile.open(path) as archive:
        return archive.extractfile("graph.nnef").read().decode()


def _input(*shape):
    return torch.randn(
        *shape, generator=torch.Generator().manual_seed(41)
    ).bfloat16()


class _Pointwise(nn.Module):
    def forward(self, x):
        y = nn.functional.gelu(x) + nn.functional.gelu(x, approximate="tanh")
        return nn.functional.silu(y) + x.pow(3)


@pytest.mark.parametrize(
    "version", sorted({BF16_MIN_VERSION, str(TractNNEF.latest_version())})
)
def test_native_bf16_pointwise(tmp_path, frontend, version):
    graph = _run(
        tmp_path, frontend, _Pointwise(), (_input(4, 16),), version=version
    )
    for op in ("gelu_exact", "gelu_approx", "silu", "pow_const"):
        assert f" = tract_core_{op}(" in graph
    assert "tract_core_cast(" not in graph


@pytest.mark.parametrize("version", tract_versions_just_below(BF16_MIN_VERSION))
def test_no_bf16_before_release(tmp_path, version):
    target = tract_target(version)
    target.check_io = False
    assert not target.supports_pointwise_dtype(torch.bfloat16)
    assert target.supports_pointwise_dtype(torch.float16)
    with pytest.raises(
        T2NErrorNotImplemented, match="bfloat16 tensors need tract"
    ):
        export_model_to_nnef(
            _Pointwise(), (_input(4, 16),), tmp_path / "old.nnef.tgz", target
        )


@pytest.mark.parametrize(
    "make_layer",
    [
        lambda: nn.LayerNorm(16),
        lambda: nn.LayerNorm((8, 16)),
        lambda: nn.GroupNorm(2, 8),
    ],
    ids=["layer", "multi_axis", "group"],
)
def test_centered_bf16_norm(tmp_path, frontend, make_layer):
    layer = make_layer()
    # Rounding the mean near 40 to BF16 loses much of the centered signal.
    with torch.no_grad():
        layer.weight.fill_(0.75)
        layer.bias.fill_(0.125)
    graph = _run(tmp_path, frontend, layer, (_input(2, 8, 16) + 40,))
    assert "datum_type = 'bf16'" in graph


class _Attention(nn.Module):
    def forward(self, q, k, v):
        return nn.functional.scaled_dot_product_attention(q, k, v)


@pytest.mark.parametrize("native", [True, False])
def test_bf16_attention(tmp_path, frontend, native):
    q, k, v = _input(3, 1, 2, 8, 16).unbind()
    # Compare against f32 math on the exact BF16 operands. PyTorch 2.6
    # CPU SDPA can round the logits before softmax on these inputs.
    scores = (q.float() * 8) @ (k.float() * 8).transpose(-1, -2) / 4
    reference = (scores.softmax(-1) @ v.float()).bfloat16().float()
    graph = _run(
        tmp_path,
        frontend,
        _Attention(),
        (q * 8, k * 8, v),
        reify_sdpa_operator=native,
        reference=reference,
    )
    if native:
        call = graph.split(" = tract_transformers_sdpa(")[1].split(";")[0]
        assert "datum_type = 'bf16'" in call
        assert "acc_datum_type = 'f32'" in call
        assert "tract_core_cast(" not in graph
    else:
        assert graph.count('acc="f32"') == 2
        assert 'tract_core_cast(weighted, to="bf16")' in graph


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(64)
        self.qkv = nn.Linear(64, 192)
        self.out = nn.Linear(64, 64)
        self.ff = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64)
        )

    def forward(self, x):
        projected = self.qkv(self.norm(x)).reshape(1, 32, 3, 4, 16)
        q, k, v = projected.permute(2, 0, 3, 1, 4).unbind(0)
        y = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(1, 32, 64))
        return x + self.ff(x)


def test_bf16_transformer_block(tmp_path, frontend):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        model = _Block()
    _run(tmp_path, frontend, model, (_input(1, 32, 64),))


def test_fp16_attention_keeps_earlier_compute_dtype(tmp_path):
    target = TractNNEF("0.23.11", check_io=False)
    path = export_model_to_nnef(
        model=_Attention(),
        args=tuple(_input(3, 1, 2, 8, 16).half().unbind()),
        input_names=["query", "key", "value"],
        output_names=["y"],
        file_path_export=tmp_path / "fp16.nnef.tgz",
        inference_target=target,
    )
    with tarfile.open(path) as archive:
        graph = archive.extractfile("graph.nnef").read().decode()
    assert "acc_datum_type = 'f16'" in graph
