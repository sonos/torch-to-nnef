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

from torch_to_nnef.op.extras.diag_gather import diag_gather  # noqa: E402


@pytest.mark.parametrize(
    "version,op",
    [
        ("0.23.9", "diag_gather"),
        ("0.23.10", "tract_transformers_diag_gather"),
        (None, "tract_transformers_diag_gather"),
    ],
)
def test_diag_gather(version, op):
    check_native_tract_op(diag_gather, (torch.randn(2, 3, 5, 9),), op, version)


def test_export_diag_gather():
    check_model_io_test(
        diag_gather,
        (torch.randn(2, 3, 5, 9),),
        TractNNEF.latest(),
        frontend=Frontend.TORCH_EXPORT,
    )


def test_bad_relative_width():
    with pytest.raises(ValueError, match="relative scores"):
        diag_gather(torch.randn(4, 6))
