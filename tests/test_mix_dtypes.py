"""Tests dynamic_axes."""

import os

import pytest
import torch

from tests.wrapper import TorchFnPrimitive
from torch_to_nnef.inference_target.tract import BF16_MIN_VERSION, TractNNEF
from torch_to_nnef.op.helper import (
    DTYPES_EXPECTED_IMPLICIT_CAST_ORDER,
    OPS_IMPLICIT_CAST_BY_OUTPUT_DTYPE,
)

from .utils import (  # noqa: E402
    TRACT_INFERENCES_TO_TESTS_APPROX,
    TestSuiteInferenceExactnessBuilder,
    check_model_io_test,
    set_seed,
)

set_seed(int(os.environ.get("SEED", 25)))


def is_tract(i):
    return isinstance(i, TractNNEF)


class OpWithConstant(torch.nn.Module):
    def __init__(self, op, const):
        super().__init__()
        self.op = op
        self.const = const

    def forward(self, x):
        return getattr(torch, self.op)(self.const, x)


test_suite = TestSuiteInferenceExactnessBuilder(
    TRACT_INFERENCES_TO_TESTS_APPROX
)

# Ops in OPS_IMPLICIT_CAST_BY_OUTPUT_DTYPE taking 2 tensor operands; the
# others are float-result unary ops.
BINARY_OPS = ["mul", "div", "add", "sub", "atan2"]
# NNEF op names that are not torch function names.
TORCH_FN_FOR_NNEF_OP = {"rcp": "reciprocal", "recip": "reciprocal"}
# Integer inputs inside each op domain, away from singular points (0 for
# log or rsqrt, 1 for atanh).
UNIT_DOMAIN_OPS = ["asin", "acos"]
ZERO_DOMAIN_OPS = ["atanh"]

_base_tensor = torch.arange(6).reshape(2, 3)
_unit_tensor = torch.tensor([[0, 1, 0], [1, 0, 1]])
_zero_tensor = torch.zeros(2, 3, dtype=torch.int64)
seen_unary_fns = set()
for op in OPS_IMPLICIT_CAST_BY_OUTPUT_DTYPE:
    if op in ["rsub", "pow"]:
        continue
    if op not in BINARY_OPS:
        torch_fn = TORCH_FN_FOR_NNEF_OP.get(op, op)
        if torch_fn in seen_unary_fns:
            continue
        seen_unary_fns.add(torch_fn)
        if op in UNIT_DOMAIN_OPS:
            base_tensor = _unit_tensor
        elif op in ZERO_DOMAIN_OPS:
            base_tensor = _zero_tensor
        else:
            base_tensor = _base_tensor + 1
        for dtype in DTYPES_EXPECTED_IMPLICIT_CAST_ORDER:
            if torch_fn == "sigmoid" and dtype == torch.float64:
                # tract: "Sigmoid does not support F64"
                continue
            test_suite.add(
                (base_tensor.to(dtype),),
                TorchFnPrimitive(torch_fn),
                inference_conditions=is_tract,
            )
        continue
    # div by 0 is inf or nan depending on the dtype: keep operands non zero.
    base_tensor = _base_tensor + 1 if op in ["div", "atan2"] else _base_tensor
    for idx, dtype in enumerate(DTYPES_EXPECTED_IMPLICIT_CAST_ORDER):
        for other_dtype in DTYPES_EXPECTED_IMPLICIT_CAST_ORDER[idx:]:
            if dtype == other_dtype == torch.bool:
                continue
            if (dtype == torch.bool or other_dtype == torch.bool) and op in [
                "sub"
            ]:
                continue
            test_suite.add(
                (base_tensor.to(dtype), base_tensor.to(other_dtype)),
                TorchFnPrimitive(op),
                inference_conditions=is_tract,
            )
        if op == "atan2":
            # torch.atan2 only accepts tensor operands.
            continue
        if op == "sub" and dtype == torch.bool:
            # torch rejects `-` with a bool tensor.
            continue
        test_suite.add(
            (base_tensor.to(dtype)),
            OpWithConstant(op, 2.0),
            inference_conditions=is_tract,
        )


@pytest.mark.ci_skip
@pytest.mark.parametrize(
    "id,test_input,model,inference_target",
    test_suite.test_samples,
    ids=test_suite.ids,
)
def test_mix_dtype_inputs_ops(id, test_input, model, inference_target):
    """Test simple models."""
    inputs = test_input if isinstance(test_input, tuple) else (test_input,)
    if (
        any(_.dtype == torch.bfloat16 for _ in inputs)
        and inference_target.version < BF16_MIN_VERSION
    ):
        pytest.skip(
            f"bfloat16 needs tract >= {BF16_MIN_VERSION} "
            f"(targeting {inference_target.version})"
        )
    check_model_io_test(
        model=model, test_input=test_input, inference_target=inference_target
    )
