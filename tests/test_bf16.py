"""bfloat16 export: tensors stay bf16 in the graph and in .dat files."""

import tarfile

import ml_dtypes
import numpy as np
import pytest
import torch
from torch import nn

from tests.utils import (
    tract_target,
    tract_versions_just_at_or_above,
    tract_versions_just_below,
)
from torch_to_nnef import export_model_to_nnef
from torch_to_nnef.dtypes import (
    str_to_torch_dtype,
    torch_dtype_to_str,
    torch_to_numpy,
)
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target.tract import BF16_MIN_VERSION
from torch_to_nnef.nnef_io.tensor import DatBinHeader


def _bf16_mlp():
    torch.manual_seed(0)
    return (
        nn.Sequential(nn.Linear(16, 24), nn.GELU(), nn.Linear(24, 8))
        .to(torch.bfloat16)
        .eval()
    )


def _export(tmp_path, model, version):
    target = tract_target(version)
    target.check_io = False
    path = tmp_path / "model.nnef.tgz"
    export_model_to_nnef(
        model=model,
        args=(torch.randn(2, 16).to(torch.bfloat16),),
        file_path_export=path,
        inference_target=target,
        input_names=["x"],
        output_names=["y"],
    )
    with tarfile.open(path) as tar:
        tar.extractall(tmp_path / "nnef", filter="data")
    return tmp_path / "nnef"


def test_bfloat16_dtype_mappings():
    assert str_to_torch_dtype("BFloat16") == torch.bfloat16
    assert torch_dtype_to_str(torch.bfloat16) == "BFloat16"
    tensor = torch.randn(3, 5).to(torch.bfloat16)
    array = torch_to_numpy(tensor)
    assert array.dtype == ml_dtypes.bfloat16
    assert np.array_equal(
        array.view(np.int16), tensor.view(torch.int16).numpy()
    )


def test_bf16_weights_are_written_bit_exact(tmp_path):
    model = _bf16_mlp()
    folder = _export(tmp_path, model, BF16_MIN_VERSION)
    params = dict(model.named_parameters())
    dats = sorted(folder.glob("*.dat"))
    assert len(dats) == len(params)
    for dat in dats:
        with dat.open("rb") as fh:
            header = DatBinHeader.from_dat_file(fh)
            payload = fh.read()
        assert header.torch_dtype_or_custom == torch.bfloat16
        assert header.bits_per_item == 16
        param = params[dat.stem.replace("_", ".")].detach()
        assert tuple(header.dims) == tuple(param.shape)
        assert payload == param.contiguous().view(torch.int16).numpy().tobytes()
    graph = (folder / "graph.nnef").read_text()
    assert "datum_type = 'bf16'" in graph


@pytest.mark.parametrize("version", tract_versions_just_below(BF16_MIN_VERSION))
def test_bf16_rejects_tract_without_bf16(tmp_path, version):
    with pytest.raises(T2NErrorNotImplemented, match="bfloat16"):
        _export(tmp_path, _bf16_mlp(), version)


@pytest.mark.parametrize(
    "version", tract_versions_just_at_or_above(BF16_MIN_VERSION)
)
def test_bf16_accepts_tract_with_bf16(tmp_path, version):
    folder = _export(tmp_path, _bf16_mlp(), version)
    assert list(folder.glob("*.dat"))


def test_f32_export_ignores_bf16_gate(tmp_path):
    model = _bf16_mlp().float()
    target = tract_target("0.22.1")
    target.check_io = False
    export_model_to_nnef(
        model=model,
        args=(torch.randn(2, 16),),
        file_path_export=tmp_path / "model.nnef.tgz",
        inference_target=target,
        input_names=["x"],
        output_names=["y"],
    )
