import subprocess

import numpy as np
import pytest
import torch

from tests.utils import ModelWrapper
from torch_to_nnef import TractNNEF, export_model_to_nnef


def _sample(tmp_path, model, x, version, *, repeat=False):
    target = TractNNEF(version, check_io=False)
    path = export_model_to_nnef(
        model=ModelWrapper(model).eval(),
        args=(x,),
        file_path_export=tmp_path / "model.nnef.tgz",
        input_names=["x"],
        output_names=["draws"],
        inference_target=target,
    )
    src, dst = tmp_path / "input.npz", tmp_path / "out.npz"
    np.savez(src, x=x.numpy())

    def run():
        subprocess.run(
            target.tract_cli.run_save_outputs_cmd_str(path, src, dst),
            check=True,
        )
        with np.load(dst) as data:
            return data[data.files[0]]

    result = run()
    if repeat:
        assert not np.array_equal(result, run()), "Export froze a random draw"
    return result


@pytest.mark.parametrize("version", ["0.22.1", "0.23.11"])
@pytest.mark.parametrize("kind", ["rand", "randn", "rand_like", "randn_like"])
def test_random(tmp_path, version, kind):
    def model(x):
        return x + getattr(torch, kind)(x if kind.endswith("like") else (4096,))

    y = _sample(tmp_path, model, torch.zeros(4096), version, repeat=True)
    assert y.shape == (4096,)
    if kind.startswith("randn"):
        assert abs(y.mean()) < 0.1 and abs(y.std() - 1) < 0.1
    else:
        assert y.min() >= 0 and y.max() < 1 and abs(y.mean() - 0.5) < 0.05


@pytest.mark.parametrize("version", ["0.22.1", "0.23.11"])
@pytest.mark.parametrize("replace", [True, False])
@pytest.mark.parametrize("batched", [True, False])
def test_multinomial(tmp_path, version, replace, batched):
    x = torch.tensor([0.0, 2.0, 3.0])
    if batched:
        x = x.repeat(4, 1)
    y = _sample(
        tmp_path, lambda w: torch.multinomial(w, 2, replace), x, version
    )
    assert y.shape == (*x.shape[:-1], 2) and y.dtype == np.int64
    assert np.isin(y, [1, 2]).all()
    if not replace:
        assert (y[..., 0] != y[..., 1]).all()
