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

from torch_to_nnef.op.extras.apply_rope import apply_rope  # noqa: E402


@pytest.mark.parametrize(
    "version,op",
    [
        ("0.21.15", "apply_rope"),
        ("0.22.0", "tract_transformers_apply_rope"),
        (None, "tract_transformers_apply_rope"),
    ],
)
def test_apply_rope(version, op):
    check_native_tract_op(
        apply_rope,
        (
            torch.randn(2, 3, 4, 8),
            torch.randn(1, 1, 4, 8),
            torch.randn(1, 1, 4, 8),
        ),
        op,
        version,
    )


def test_export_apply_rope():
    check_model_io_test(
        apply_rope,
        (
            torch.randn(2, 3, 4, 8),
            torch.randn(1, 1, 4, 8),
            torch.randn(1, 1, 4, 8),
        ),
        TractNNEF.latest(),
        frontend=Frontend.TORCH_EXPORT,
    )


def test_odd_width():
    with pytest.raises(ValueError, match="even final"):
        apply_rope(torch.randn(2, 5), torch.randn(2, 5), torch.randn(2, 5))
