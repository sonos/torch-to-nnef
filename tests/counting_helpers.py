"""Check invalid runtime inputs without evaluating their PyTorch reference."""

import subprocess

import numpy as np

from tests.proptest.comparator import make_no_check_target
from torch_to_nnef import TractNNEF, export_model_to_nnef


def assert_runtime_rejected(tmp_path, model, valid, invalid, axes=None):
    target = make_no_check_target(TractNNEF.latest())
    if axes:
        target = target.with_dynamic_axes(axes)
    names = [f"input_{i}" for i in range(len(valid))]
    path = export_model_to_nnef(
        model,
        valid,
        tmp_path / "model.nnef.tgz",
        input_names=names,
        inference_target=target,
    )
    inputs = tmp_path / "invalid.npz"
    np.savez(
        inputs,
        **{
            name: value.numpy()
            for name, value in zip(names, invalid, strict=True)
        },
    )
    result = subprocess.run(
        target.tract_cli.run_save_outputs_cmd_str(
            path, inputs, tmp_path / "actual.npz"
        ),
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0, "invalid input unexpectedly succeeded"
    stderr = result.stderr.decode()
    assert "bound" in stderr.lower() or "index" in stderr.lower(), stderr
