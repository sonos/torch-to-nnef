"""Real N-dimensional FFT sizing, reconstruction, and normalization."""

import pytest
import torch

from tests.proptest.comparator import assert_outputs_close_nan_aware
from tests.test_symbolic_window_ops import _check_dynamic
from torch_to_nnef import TractNNEF


class RealFFT(torch.nn.Module):
    def __init__(
        self, inverse=False, sizes=None, dims=None, norm=None, packed=True
    ):
        super().__init__()
        self.inverse, self.sizes, self.dims, self.norm, self.packed = (
            inverse,
            sizes,
            dims,
            norm,
            packed,
        )

    def forward(self, x):
        if self.inverse:
            if self.packed:
                x = torch.view_as_complex(x)
            return torch.fft.irfftn(
                x, s=self.sizes, dim=self.dims, norm=self.norm
            )
        return torch.view_as_real(
            torch.fft.rfftn(x, s=self.sizes, dim=self.dims, norm=self.norm)
        )


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("norm", [None, "backward", "forward", "ortho"])
@pytest.mark.parametrize(
    "sizes,dims",
    [
        (None, None),
        (None, (-1, -2)),
        ((3, 5), (-2, -1)),
        ((-1, 5), None),
        ((1,), (-1,)),
        ((2,), (0,)),
    ],
)
def test_real_nd_fft(inverse, dtype, norm, sizes, dims):
    shape = (2, 3, 4, 2) if inverse else (2, 3, 4)
    x = torch.linspace(-1, 1, 48 if inverse else 24, dtype=dtype).reshape(shape)
    assert_outputs_close_nan_aware(
        RealFFT(inverse, sizes, dims, norm), (x,), TractNNEF.latest()
    )


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("norm", ["backward", "forward", "ortho"])
@pytest.mark.parametrize("sizes", [None, (5, 7)])
def test_real_nd_fft_dynamic(tmp_path, inverse, norm, sizes):
    cases = []
    for batch, n, m in [(2, 3, 4), (1, 5, 3), (3, 2, 2)]:
        shape = (batch, n, m, 2) if inverse else (batch, n, m)
        count = batch * n * m * (2 if inverse else 1)
        x = torch.linspace(-1, 1, count).reshape(shape)
        cases.append((x,))
    _check_dynamic(
        tmp_path,
        RealFFT(inverse, sizes, (-2, -1), norm),
        cases,
        {"input_0": {0: "B", 1: "N", 2: "M"}},
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("sizes", [(3, 5), (4, 6), (1, 1)])
@pytest.mark.parametrize("norm", ["backward", "forward", "ortho"])
def test_real_nd_fft_roundtrip(sizes, norm):
    class Roundtrip(torch.nn.Module):
        def forward(self, x):
            spec = torch.fft.rfftn(x, s=sizes, dim=(-2, -1), norm=norm)
            return torch.fft.irfftn(spec, s=sizes, dim=(-2, -1), norm=norm)

    x = torch.linspace(-1, 1, 12).reshape(3, 4)
    assert_outputs_close_nan_aware(Roundtrip(), (x,), TractNNEF.latest())


@pytest.mark.parametrize("inverse", [False, True])
def test_real_nd_fft_real_integer_inputs(inverse):
    x = torch.arange(12).reshape(3, 4)
    assert_outputs_close_nan_aware(
        RealFFT(inverse, packed=False), (x,), TractNNEF.latest()
    )


@pytest.mark.parametrize("inverse", [False, True])
def test_real_nd_fft_noncontiguous(inverse):
    x = (
        torch.linspace(-1, 1, 48).reshape(2, 3, 4, 2)
        if inverse
        else torch.arange(24.0).reshape(2, 3, 4)
    )
    x = x.transpose(0, 1)
    assert_outputs_close_nan_aware(
        RealFFT(inverse, dims=(0, -1), norm="ortho"), (x,), TractNNEF.latest()
    )


@pytest.mark.parametrize("inverse", [False, True])
def test_real_nd_fft_dynamic_sizes_rejected(tmp_path, inverse):
    from torch_to_nnef import export_model_to_nnef
    from torch_to_nnef.exceptions import T2NErrorNotImplemented

    class DynamicSize(torch.nn.Module):
        def forward(self, x):
            if inverse:
                return torch.fft.irfftn(x, s=(x.shape[0] + 1, 5))
            return torch.view_as_real(torch.fft.rfftn(x, s=(x.shape[0] + 1, 5)))

    with pytest.raises(
        T2NErrorNotImplemented, match="sizes must be positive constants"
    ):
        export_model_to_nnef(
            model=DynamicSize(),
            args=(torch.ones(2, 3),),
            file_path_export=tmp_path / "model.nnef.tgz",
            inference_target=TractNNEF.latest().with_dynamic_axes(
                {"input_0": {0: "B"}}
            ),
        )
