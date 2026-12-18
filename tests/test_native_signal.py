import pytest
import torch

from tests.utils import check_native_tract_op
from torch_to_nnef.utils import torch_version


@pytest.mark.parametrize("dtype", [torch.float32, torch.int32, torch.float16])
def test_native_cumsum(dtype):
    if dtype == torch.float16 and torch_version() < "2.2.0":
        pytest.skip("No float16 CPU cumsum kernel before PyTorch 2.2")
    check_native_tract_op(
        lambda x: x.cumsum(-2),
        (torch.arange(24).reshape(2, 3, 4).to(dtype),),
        "tract_core_cumsum",
    )


@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("shape", [(9, 6, 2), (2, 9, 6, 2)])
def test_native_istft(shape, center):
    window = torch.hann_window(16) if center else torch.ones(16)

    def model(x):
        return torch.istft(
            torch.view_as_complex(x), 16, 4, window=window, center=center
        )

    check_native_tract_op(model, (torch.randn(shape),), "tract_core_istft")


@pytest.mark.parametrize(
    "version,op",
    [
        ("0.22.1", "tract_cumsum"),
        ("0.23.8", "tract_cumsum"),
        ("0.23.9", "tract_core_cumsum"),
    ],
)
def test_cumsum_version_gate(version, op):
    check_native_tract_op(
        lambda x: x.cumsum(0), (torch.randn(4, 5),), op, version
    )


def test_rectangular_istft():
    def model(x):
        return torch.istft(torch.view_as_complex(x), 16, 4)

    check_native_tract_op(
        model, (torch.randn(2, 9, 10, 2),), "tract_core_istft"
    )
