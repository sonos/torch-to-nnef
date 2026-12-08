"""Unique values, run lengths, and inverse indices."""

import pytest
import torch

from tests.counting_helpers import assert_runtime_rejected
from tests.proptest.comparator import assert_outputs_close_nan_aware
from torch_to_nnef import TractNNEF, export_model_to_nnef
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target.tract import build_io
from torch_to_nnef.utils import torch_version


def _check_dynamic(tmp_path, model, cases, axes, target):
    target = target.with_dynamic_axes(axes)
    ip, op = tmp_path / "inputs.npz", tmp_path / "outputs.npz"
    names, outputs = build_io(model, cases[0], ip, op)
    path = tmp_path / "model.nnef.tgz"
    export_model_to_nnef(
        model,
        cases[0],
        path,
        inference_target=target,
        input_names=names,
        output_names=outputs,
    )
    for case in cases:
        build_io(model, case, ip, op, names, outputs)
        target.tract_cli.assert_io(
            path, ip, op, check_tolerance=target.check_io_tolerance
        )


class Unique(torch.nn.Module):
    def __init__(self, consecutive=True, dim=None, output=None):
        super().__init__()
        self.consecutive, self.dim = consecutive, dim
        self.output = output

    def forward(self, x):
        op = torch.unique_consecutive if self.consecutive else torch.unique
        result = op(x, return_inverse=True, return_counts=True, dim=self.dim)
        return result if self.output is None else result[self.output]


@pytest.mark.parametrize("consecutive", [False, True])
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32, torch.bool])
@pytest.mark.parametrize("values", [[], [2], [2, 2, 1, 1, 2, 3]])
def test_unique(consecutive, dtype, values):
    # Tract CLI cannot write three aliased empty constants to its NPZ.
    for output in [0, 1, 2] if not values else [None]:
        assert_outputs_close_nan_aware(
            Unique(consecutive, output=output),
            (torch.tensor(values, dtype=dtype),),
            TractNNEF.latest(),
        )


@pytest.mark.parametrize("consecutive", [False, True])
def test_unique_dynamic(tmp_path, consecutive):
    _check_dynamic(
        tmp_path,
        Unique(consecutive),
        [
            (torch.tensor(v, dtype=torch.int64),)
            for v in ([2, 2, 1, 1, 2, 3], [1, 1], [], [4], [3, 2, 1])
        ],
        {"input_0": {0: "S"}},
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("consecutive", [False, True])
@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32, torch.bool])
def test_unique_dim(consecutive, dim, dtype):
    x = torch.tensor([[2, 1], [2, 1], [1, 2], [2, 1]], dtype=dtype)
    assert_outputs_close_nan_aware(
        Unique(consecutive, dim), (x,), TractNNEF.latest()
    )


@pytest.mark.parametrize("consecutive", [False, True])
def test_unique_dim_dynamic(tmp_path, consecutive):
    _check_dynamic(
        tmp_path,
        Unique(consecutive, 0),
        [
            (torch.tensor([[2, 1], [2, 1], [1, 2]]),),
            (torch.tensor([[1, 1]]),),
            (torch.empty((0, 2), dtype=torch.int64),),
            (torch.tensor([[3, 2, 1], [1, 2, 3], [3, 2, 1]]),),
        ],
        {"input_0": {0: "N", 1: "D"}},
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("consecutive", [False, True])
@pytest.mark.parametrize("dim", [None, 0, 1, -1])
def test_unique_rank_three(consecutive, dim):
    x = torch.tensor([[[2, 1], [1, 2]], [[2, 1], [1, 2]], [[0, 1], [1, 0]]])
    assert_outputs_close_nan_aware(
        Unique(consecutive, dim), (x.transpose(1, 2),), TractNNEF.latest()
    )


@pytest.mark.parametrize("consecutive", [False, True])
@pytest.mark.parametrize("dim", [None, 0])
def test_unique_special_values(consecutive, dim):
    x = torch.tensor(
        [
            float("nan"),
            2,
            2,
            float("nan"),
            float("inf"),
            -float("inf"),
            -0.0,
            0.0,
        ],
        dtype=torch.float64,
    )
    if not consecutive and (dim is not None or torch_version() < "2.2.0"):
        x = x[~torch.isnan(x)]
    assert_outputs_close_nan_aware(
        Unique(consecutive, dim), (x,), TractNNEF.latest()
    )


class UniqueSchema(torch.nn.Module):
    def __init__(self, schema, inverse, counts, output, sorted_values=False):
        super().__init__()
        self.schema, self.inverse, self.counts, self.output = (
            schema,
            inverse,
            counts,
            output,
        )
        self.sorted_values = sorted_values

    def forward(self, x):
        if self.schema == "_unique":
            result = torch.ops.aten._unique(x, self.sorted_values, self.inverse)
        elif self.schema == "_unique2":
            result = torch.ops.aten._unique2(
                x, self.sorted_values, self.inverse, self.counts
            )
        elif self.schema == "unique_consecutive":
            result = torch.ops.aten.unique_consecutive(
                x, self.inverse, self.counts, None
            )
        elif self.schema == "unique_dim":
            result = torch.ops.aten.unique_dim(
                x, 0, False, self.inverse, self.counts
            )
        else:
            result = torch.ops.aten.unique_dim_consecutive(
                x, 0, self.inverse, self.counts
            )
        return result[self.output]


@pytest.mark.parametrize(
    "schema",
    [
        "_unique",
        "_unique2",
        "unique_consecutive",
        "unique_dim",
        "unique_dim_consecutive",
    ],
)
@pytest.mark.parametrize(
    "flags", [(False, False), (True, False), (False, True), (True, True)]
)
def test_unique_flags(schema, flags):
    for output in range(2 if schema == "_unique" else 3):
        assert_outputs_close_nan_aware(
            UniqueSchema(
                schema, *flags, output, sorted_values=torch_version() < "2.2.0"
            ),
            (torch.tensor([3, 1, 1, 2, 3]),),
            TractNNEF.latest(),
        )


def test_unique_dim_rejects_nan(tmp_path):
    assert_runtime_rejected(
        tmp_path,
        Unique(False, 0, output=0),
        (torch.tensor([[1.0, 2.0], [1.0, 2.0]]),),
        (torch.tensor([[float("nan"), 2.0], [1.0, 2.0]]),),
    )


@pytest.mark.skipif(torch_version() >= "2.2.0", reason="legacy CPU unique only")
def test_unique_legacy_flat_rejects_nan(tmp_path):
    assert_runtime_rejected(
        tmp_path,
        Unique(False, output=0),
        (torch.tensor([1.0, 2.0]),),
        (torch.tensor([float("nan"), 2.0]),),
    )


@pytest.mark.skipif(torch_version() >= "2.2.0", reason="legacy CPU unique only")
@pytest.mark.parametrize("schema", ["_unique", "_unique2"])
def test_unique_legacy_unsorted_rejected(tmp_path, schema):
    with pytest.raises(T2NErrorNotImplemented, match="hash-dependent"):
        export_model_to_nnef(
            UniqueSchema(schema, True, True, 0),
            (torch.tensor([3, 1, 1, 2, 3]),),
            tmp_path / "legacy.nnef.tgz",
            inference_target=TractNNEF.latest(),
        )
