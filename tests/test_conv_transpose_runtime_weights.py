"""Runtime deconvolution kernels retain their PyTorch layout outside the op."""

from functools import partial

import pytest
import torch

from tests.test_qtensor import check_tensor_in_nnef_archive
from tests.test_symbolic_window_ops import _check_dynamic
from tests.utils import check_model_io_test
from torch_to_nnef import Frontend, TractNNEF
from torch_to_nnef.nnef_io.tensor import DatBinHeader
from torch_to_nnef.tensor.quant import (
    fp_to_tract_q4_0_with_min_max_calibration,
    fp_to_tract_q8_1_with_min_max_calibration,
)
from torch_to_nnef.utils import torch_version


class RuntimeDeconv(torch.nn.Module):
    def __init__(self, rank, groups, computed, direct, bias):
        super().__init__()
        self.rank = rank
        self.groups = groups
        self.computed = computed
        self.direct = direct
        self.bias = bias

    def forward(self, x, weight, bias):
        kernel = weight * 0.5 if self.computed else weight
        if self.direct:
            op = getattr(torch.ops.aten, f"conv_transpose{self.rank}d")
        else:
            op = getattr(torch.nn.functional, f"conv_transpose{self.rank}d")
        result = op(
            x,
            kernel,
            bias if self.bias else None,
            [2] * self.rank,
            [1] * self.rank,
            [1] * self.rank,
            self.groups,
            [1] * self.rank,
        )
        # Reusing the original kernel catches accidental layout mutation.
        return result + weight.sum() * 0.01 + bias.sum() * 0.01


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize(
    "computed,direct,bias",
    [
        (False, False, True),
        (True, False, False),
        (False, True, True),
    ],
)
def test_runtime_deconv(tmp_path, rank, groups, computed, direct, bias):
    generator = torch.Generator().manual_seed(42)
    cases = [
        (
            torch.randn([1, 4] + [size] * rank, generator=generator),
            torch.randn([4, 2] + [3] * rank, generator=generator),
            torch.randn(2 * groups, generator=generator),
        )
        for size in (4, 6, 3)
    ]
    _check_dynamic(
        tmp_path,
        RuntimeDeconv(rank, groups, computed, direct, bias),
        cases,
        {"input_0": {i + 2: f"S{i}" for i in range(rank)}},
        TractNNEF.latest(),
    )


@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize(
    "quantize,dat_type",
    [
        (
            fp_to_tract_q4_0_with_min_max_calibration,
            DatBinHeader.TractCustomTypes.Q40,
        ),
        (
            fp_to_tract_q8_1_with_min_max_calibration,
            DatBinHeader.TractCustomTypes.Q81,
        ),
    ],
)
@pytest.mark.parametrize(
    "frontend",
    [
        Frontend.JIT,
        pytest.param(
            Frontend.TORCH_EXPORT,
            marks=pytest.mark.skipif(
                torch_version() < "2.6.0",
                reason="torch.export requires PyTorch >= 2.6",
            ),
        ),
    ],
)
def test_constant_quantized_deconv(rank, groups, quantize, dat_type, frontend):
    torch.manual_seed(42)
    model = getattr(torch.nn, f"ConvTranspose{rank}d")(
        4,
        32 * groups,
        [3] * rank,
        groups=groups,
    ).eval()
    model.weight = torch.nn.Parameter(
        quantize(model.weight.detach()),
        requires_grad=False,
    )
    if dat_type == DatBinHeader.TractCustomTypes.Q40:
        # Gather decodes directly to f32, unlike ARM packed matmul's f16
        # intermediate rounding. Match that explicit graph semantics.
        model.weight.specific_machine = "x86"
    quantized_weight = model.weight
    packed_before = quantized_weight.u8_blob.clone()
    check_model_io_test(
        model=model,
        test_input=torch.randn([1, 4] + [3] * rank),
        inference_target=TractNNEF.latest(),
        frontend=frontend,
        callback_post_export=partial(
            check_tensor_in_nnef_archive,
            labels={"weight": {"dtype": dat_type}},
        ),
    )
    assert torch.equal(quantized_weight.u8_blob, packed_before)
