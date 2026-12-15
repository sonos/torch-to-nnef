"""The checked CLI boundary rejects invalid inputs before spawning Tract."""

import subprocess

import numpy as np
import pytest
import torch

from torch_to_nnef import Frontend, TractNNEF, export_model_to_nnef
from torch_to_nnef.exceptions import T2NErrorInvalidArgument
from torch_to_nnef.utils import torch_version

pytestmark = pytest.mark.skipif(
    torch_version() < "2.6.0", reason="export requires PyTorch >=2.6"
)


def forbid_execution(*args, **kwargs):
    pytest.fail("invalid inputs must not launch Tract")


def test_checked_dynamic_replay_and_rejection(tmp_path, monkeypatch):
    target = TractNNEF.latest()
    path = export_model_to_nnef(
        torch.nn.ReLU(),
        (torch.randn(3, 4),),
        tmp_path / "relu.nnef.tgz",
        target,
        frontend=Frontend.TORCH_EXPORT,
        input_names=["signal"],
        output_names=["result"],
        export_dynamic_shapes=({0: torch.export.Dim("B", min=2, max=6)},),
    )
    for batch in (2, 6):
        value = np.linspace(-2, 2, batch * 4, dtype=np.float32).reshape(
            batch, 4
        )
        actual = target.tract_cli.run_checked(path, {"signal": value})
        assert set(actual) == {"result"}
        np.testing.assert_array_equal(actual["result"], np.maximum(value, 0))

    monkeypatch.setattr(subprocess, "Popen", forbid_execution)
    for inputs in (
        {"signal": np.zeros((7, 4), dtype=np.float32)},
        {"signal": np.zeros((2, 5), dtype=np.float32)},
        {"signal": np.zeros((2, 4), dtype=np.float64)},
        {"wrong_name": np.zeros((2, 4), dtype=np.float32)},
    ):
        with pytest.raises(T2NErrorInvalidArgument):
            target.tract_cli.run_checked(path, inputs)
    with pytest.raises(T2NErrorInvalidArgument, match="contract"):
        target.tract_cli.run_checked(tmp_path, {"signal": value})


class RuntimeQuantile(torch.nn.Module):
    def forward(self, x, q):
        return torch.quantile(x, q)


def test_checked_static_shape_value_constraint(tmp_path, monkeypatch):
    target = TractNNEF.latest()
    path = export_model_to_nnef(
        RuntimeQuantile(),
        (torch.arange(5, dtype=torch.float32), torch.tensor(0.5)),
        tmp_path / "quantile.nnef.tgz",
        target,
        frontend=Frontend.TORCH_EXPORT,
        input_names=["values", "q"],
        output_names=["result"],
    )
    inputs = {
        "values": np.arange(5, dtype=np.float32),
        "q": np.array(0.75, dtype=np.float32),
    }
    actual = target.tract_cli.run_checked(path, inputs)
    np.testing.assert_array_equal(actual["result"], np.array(3.0))
    monkeypatch.setattr(subprocess, "Popen", forbid_execution)
    for invalid in (-0.1, 1.1, np.nan):
        inputs["q"] = np.array(invalid, dtype=np.float32)
        with pytest.raises(T2NErrorInvalidArgument, match="data constraint"):
            target.tract_cli.run_checked(path, inputs)


@pytest.mark.parametrize("suffix", [".nnef.tgz", ".nnef.tar"])
def test_contract_is_read_without_scanning_weights(tmp_path, suffix):
    import tarfile

    from torch_to_nnef import validate_export_inputs

    path = export_model_to_nnef(
        torch.nn.Linear(256, 256),
        (torch.randn(2, 256),),
        # Also covers archive parents that do not exist yet.
        tmp_path / "nested" / "dir" / f"linear{suffix}",
        TractNNEF.latest(),
        frontend=Frontend.TORCH_EXPORT,
        input_names=["signal"],
        output_names=["result"],
        export_dynamic_shapes=({0: torch.export.Dim("B", min=1, max=8)},),
    )
    with tarfile.open(path) as archive:
        assert archive.getnames()[0] == "export_contract.json"
    # Weight payloads follow the contract: a truncated archive still
    # validates because reading stops at the first member.
    truncated = tmp_path / f"truncated{suffix}"
    truncated.write_bytes(path.read_bytes()[: path.stat().st_size // 4])
    inputs = {"signal": np.zeros((3, 256), dtype=np.float32)}
    assert validate_export_inputs(truncated, inputs) == {"B": 3}


def test_contract_found_in_archives_written_contract_last(tmp_path):
    import tarfile

    from torch_to_nnef import validate_export_inputs

    path = export_model_to_nnef(
        torch.nn.ReLU(),
        (torch.randn(2, 4),),
        tmp_path / "relu.nnef.tgz",
        TractNNEF.latest(),
        frontend=Frontend.TORCH_EXPORT,
        input_names=["signal"],
        output_names=["result"],
        export_dynamic_shapes=({0: torch.export.Dim("B", min=1, max=8)},),
    )
    legacy = tmp_path / "legacy.nnef.tgz"
    with tarfile.open(path) as source, tarfile.open(legacy, "w:gz") as dest:
        members = source.getmembers()
        for member in members[1:] + members[:1]:
            dest.addfile(member, source.extractfile(member))
    with tarfile.open(legacy) as archive:
        assert archive.getnames()[-1] == "export_contract.json"
    inputs = {"signal": np.zeros((5, 4), dtype=np.float32)}
    assert validate_export_inputs(legacy, inputs) == {"B": 5}
    with tarfile.open(legacy, "w:gz") as dest, tarfile.open(path) as source:
        for member in source.getmembers()[1:]:
            dest.addfile(member, source.extractfile(member))
    with pytest.raises(T2NErrorInvalidArgument, match="not found"):
        validate_export_inputs(legacy, inputs)


def test_checked_execution_reports_tract_stderr(tmp_path):
    import io
    import tarfile

    from torch_to_nnef.exceptions import T2NErrorTract

    target = TractNNEF.latest()
    path = export_model_to_nnef(
        torch.nn.ReLU(),
        (torch.randn(2, 4),),
        tmp_path / "relu.nnef.tgz",
        target,
        frontend=Frontend.TORCH_EXPORT,
        input_names=["signal"],
        output_names=["result"],
    )
    # Valid inputs reach Tract; a corrupted graph makes the run itself fail.
    broken = tmp_path / "broken.nnef.tgz"
    with tarfile.open(path) as source, tarfile.open(broken, "w:gz") as dest:
        for member in source.getmembers():
            data = source.extractfile(member).read()
            if member.name == "graph.nnef":
                data = data.replace(b"relu(", b"no_such_operator(")
                member.size = len(data)
            dest.addfile(member, io.BytesIO(data))
    inputs = {"signal": np.zeros((2, 4), dtype=np.float32)}
    with pytest.raises(T2NErrorTract, match="no_such_operator"):
        target.tract_cli.run_checked(broken, inputs)


@pytest.mark.parametrize("value", [[[0.0] * 4], 1.5, None])
def test_non_array_inputs_are_invalid_arguments(tmp_path, value):
    from torch_to_nnef import validate_export_inputs

    path = export_model_to_nnef(
        torch.nn.ReLU(),
        (torch.randn(2, 4),),
        tmp_path / "relu.nnef.tgz",
        TractNNEF.latest(),
        frontend=Frontend.TORCH_EXPORT,
        input_names=["signal"],
    )
    with pytest.raises(T2NErrorInvalidArgument, match="tensor or array"):
        validate_export_inputs(path, {"signal": value})
