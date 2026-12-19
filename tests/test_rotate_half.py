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

from torch_to_nnef.op.extras.rotate_half import rotate_half  # noqa: E402


@pytest.mark.parametrize(
    "version,op",
    [
        ("0.23.9", "rotate_half"),
        ("0.23.10", "tract_transformers_rotate_half"),
        (None, "tract_transformers_rotate_half"),
    ],
)
def test_rotate_half(version, op):
    check_native_tract_op(rotate_half, (torch.randn(2, 3, 4, 8),), op, version)


def test_export_rotate_half():
    check_model_io_test(
        rotate_half,
        (torch.randn(2, 3, 4, 8),),
        TractNNEF.latest(),
        frontend=Frontend.TORCH_EXPORT,
    )


def test_odd_width():
    with pytest.raises(ValueError, match="even final"):
        rotate_half(torch.randn(2, 5))
