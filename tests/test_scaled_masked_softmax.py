import pytest
import torch

from tests.utils import check_model_io_test, check_native_tract_op
from torch_to_nnef import Frontend, TractNNEF
from torch_to_nnef.utils import torch_version

if torch_version() < "2.6.0":
    pytest.skip(
        "Paired custom operator capture requires PyTorch 2.6+",
        allow_module_level=True,
    )

from torch_to_nnef.op.extras.scaled_masked_softmax import (
    scaled_masked_softmax,  # noqa: E402
)


@pytest.mark.parametrize(
    "version,rank,boolean,native",
    [
        ("0.21.15", 3, False, False),
        ("0.22.0", 3, False, True),
        ("0.22.1", 4, False, False),
        ("0.22.1", 3, True, False),
        ("0.23.0", 4, True, True),
        (None, 4, False, True),
    ],
)
def test_masked(version, rank, boolean, native):
    x = torch.randn(*([2] * (rank - 1)), 8)
    mask = torch.randn_like(x)
    if boolean:
        mask = mask > 0
        mask[..., 0] = True
    op = (
        "tract_transformers_scaled_masked_softmax"
        if native
        else "scaled_masked_softmax" + ("_bool" if boolean else "")
    )
    check_native_tract_op(
        lambda a, b: scaled_masked_softmax(a, b, 0.5), (x, mask), op, version
    )


def test_export_masked():
    check_model_io_test(
        lambda a, b: scaled_masked_softmax(a, b, 0.25),
        (torch.randn(2, 3, 4, 8), torch.randn(1, 1, 4, 8)),
        TractNNEF.latest(),
        frontend=Frontend.TORCH_EXPORT,
    )


def test_zero_scale():
    check_native_tract_op(
        lambda x, m: scaled_masked_softmax(x, m, 0.0),
        (torch.randn(2, 3, 4), torch.randn(2, 3, 4)),
        "scaled_masked_softmax",
    )
