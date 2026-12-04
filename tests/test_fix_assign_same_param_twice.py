import os
import tarfile
import tempfile
from copy import deepcopy
from pathlib import Path

import torch

from torch_to_nnef.compress import (
    compression_min_tract_version,
    dynamic_load_registry,
)
from torch_to_nnef.exceptions import T2NErrorMisuse
from torch_to_nnef.utils import cd

from .utils import (
    TRACT_INFERENCES_TO_TESTS_APPROX,
    check_model_io_test,
    skipif_unsupported_qtensor,
    skipif_unsupported_tensor_updater,
)


# Check no duplicates of weights
class MyModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin0 = torch.nn.Linear(1, 32, bias=False)
        self.lin1 = torch.nn.Linear(32, 32, bias=False)
        self.lin2 = torch.nn.Linear(32, 32, bias=False)

    def forward(self, x):
        x = self.lin0(x)
        x = torch.relu(x)
        x = self.lin1(x)
        x = torch.relu(x)
        x = self.lin2(x)
        x = torch.relu(x)
        return x


def check_no_dup_dat(inference_target, path):
    assert path.exists()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        with cd(td):
            # Robustly extract regardless of .tar or .tgz
            with tarfile.open(path, "r:*") as tf:
                for entry in tf:
                    if os.path.isabs(entry.name) or ".." in entry.name:
                        raise ValueError(
                            f"Illegal tar archive entry: '{entry.name}'"
                        )
                    tf.extract(entry, td)
            dats = list(td.glob("*.dat"))
            if len(dats) != 2:
                names = [_.name for _ in dats]
                raise T2NErrorMisuse(f"too much .dat produced: {names}")


@skipif_unsupported_tensor_updater
def test_issue_dup_if_shared_tensor_export():
    """Test issue with duplicate tensor."""
    latest_tract_inference = deepcopy(TRACT_INFERENCES_TO_TESTS_APPROX[0])
    latest_tract_inference.dynamic_axes = {
        "input_0": {0: "S"},
    }
    mod = MyModule()
    mod.lin1.weight = mod.lin2.weight
    check_model_io_test(
        model=mod,
        test_input=torch.rand(10, 1),
        inference_target=latest_tract_inference,
        callback_post_export=check_no_dup_dat,
    )


@skipif_unsupported_qtensor
@skipif_unsupported_tensor_updater
def test_issue_dup_compress_if_shared_tensor_export():
    """Test issue with duplicate tensor."""
    latest_tract_inference = deepcopy(TRACT_INFERENCES_TO_TESTS_APPROX[0])
    latest_tract_inference.check_io = False
    latest_tract_inference.dynamic_axes = {
        "input_0": {1: "S"},
    }
    registry = dynamic_load_registry(
        "torch_to_nnef.compress.DEFAULT_COMPRESSION"
    )
    for fn in registry.values():
        min_version = compression_min_tract_version(fn)
        if min_version and latest_tract_inference.version < min_version:
            continue  # its matmul kernels need a newer tract
        mod = MyModule()
        mod.lin1.weight = mod.lin2.weight
        # WARNING: if new parameter used it will fail
        # new_test = torch.nn.Parameter(mod.lin2.weight, requires_grad=False)
        mod = fn(mod)
        check_model_io_test(
            model=mod,
            test_input=torch.rand(10, 1),
            inference_target=latest_tract_inference,
            callback_post_export=check_no_dup_dat,
        )
