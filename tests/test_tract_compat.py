import pytest
import torch

from tests.utils import check_model_io_test, check_native_tract_op
from torch_to_nnef import Frontend, TractNNEF
from torch_to_nnef.utils import torch_version

FRONTENDS = [
    Frontend.JIT,
    pytest.param(
        Frontend.TORCH_EXPORT,
        marks=pytest.mark.skipif(
            torch_version() < "2.6.0",
            reason="torch.export frontend requires 2.6",
        ),
    ),
]


@pytest.mark.parametrize("frontend", FRONTENDS)
@pytest.mark.parametrize("version", ["0.22.1", "0.23.0"])
@pytest.mark.parametrize(
    "op", [torch.isnan, torch.isinf, torch.isposinf, torch.isneginf]
)
def test_nonfinite(frontend, version, op):
    x = torch.tensor(
        [
            [
                float("nan"),
                float("inf"),
                -float("inf"),
                0.0,
                torch.finfo(torch.float32).max,
            ]
        ]
    )
    check_model_io_test(op, (x,), TractNNEF(version), frontend=frontend)


@pytest.mark.parametrize(
    "version,op",
    [("0.21.14", "log_softmax"), ("0.21.15", "tract_core_log_softmax")],
)
def test_log_softmax_gate(version, op):
    check_native_tract_op(
        torch.nn.LogSoftmax(-1), (torch.randn(2, 7),), op, version
    )


@pytest.mark.parametrize("frontend", FRONTENDS)
@pytest.mark.parametrize(
    "dtype,version",
    [
        (torch.float32, "0.22.1"),
        (torch.float32, "0.23.9"),
        (torch.float16, None),
        (torch.bfloat16, None),
    ],
)
def test_nonaffine_group_norm(frontend, dtype, version):
    if dtype != torch.float32 and torch_version() < "2.6.0":
        pytest.skip("Half-precision CPU GroupNorm coverage runs on torch 2.6+")
    target = TractNNEF(
        version or TractNNEF.latest_version(), force_norm_in_f32=True
    )
    check_model_io_test(
        torch.nn.GroupNorm(2, 4, affine=False),
        (torch.randn(2, 4, 8).to(dtype),),
        target,
        frontend=frontend,
    )
