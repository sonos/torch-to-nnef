import pytest
import torch

from tests.utils import (
    TRACT_INFERENCES_TO_TESTS_APPROX,
    TestSuiteInferenceExactnessBuilder,
    check_model_io_test,
)
from tests.wrapper import UnaryPrimitive
from torch_to_nnef.utils import torch_version


def _skip_if_not_tract(inf):
    # Only test on Tract targets; Khronos does not implement cumsum fragment
    from torch_to_nnef.inference_target import TractNNEF

    return isinstance(inf, TractNNEF)


test_suite = TestSuiteInferenceExactnessBuilder(
    TRACT_INFERENCES_TO_TESTS_APPROX
)


# Float tensor cases across typical axes
_inp = torch.arange(24).reshape(2, 3, 4).float()
for axis in [0, 1, 2, -1]:
    test_suite.add(
        (_inp,),
        UnaryPrimitive(lambda x, a=axis: torch.cumsum(x, dim=a)),
        inference_conditions=_skip_if_not_tract,
    )


# Integer tensor cases across typical axes
_inp_i = torch.arange(24).reshape(2, 3, 4)
for axis in [0, 1, 2, -1]:
    test_suite.add(
        (_inp_i,),
        UnaryPrimitive(lambda x, a=axis: torch.cumsum(x, dim=a)),
        inference_conditions=_skip_if_not_tract,
    )


# cumprod across typical axes. Use a small-magnitude float input so the
# running product doesn't blow up.
_inp_p = torch.tensor(
    [
        [[0.5, 1.5, -0.5, 2.0], [0.8, 1.2, 0.9, -1.1], [1.0, 0.7, 1.3, 0.95]],
        [
            [1.1, 0.9, 1.05, 0.85],
            [-1.2, 0.95, 1.15, 1.0],
            [0.6, 1.4, 0.7, 1.25],
        ],
    ],
)
for axis in [0, 1, 2, -1]:
    test_suite.add(
        (_inp_p,),
        UnaryPrimitive(lambda x, a=axis: torch.cumprod(x, dim=a)),
        inference_conditions=_skip_if_not_tract,
    )


class _CumMaxModel(torch.nn.Module):
    """Return both values+indices so the test framework checks both."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.cummax(x, dim=self.dim)
        return out.values, out.indices


class _CumMinModel(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.cummin(x, dim=self.dim)
        return out.values, out.indices


# cummax / cummin across typical axes. Use a varied input that has
# multiple plateaus so tie-breaking exercises (cummax/cummin keep the
# first occurrence on equal values).
_inp_m = torch.tensor(
    [
        [
            [0.5, 1.5, -0.5, 2.0],
            [2.0, 1.2, 0.9, -1.1],
            [1.0, 0.7, 1.3, 0.95],
        ],
        [
            [1.1, 0.9, 1.05, 0.85],
            [-1.2, 0.95, 1.15, 1.0],
            [0.6, 1.4, 0.7, 1.25],
        ],
    ],
)
for axis in [0, 1, 2, -1]:
    test_suite.add(
        (_inp_m,),
        _CumMaxModel(dim=axis),
        inference_conditions=_skip_if_not_tract,
    )
    test_suite.add(
        (_inp_m,),
        _CumMinModel(dim=axis),
        inference_conditions=_skip_if_not_tract,
    )


# The scan runs in the output dtype: promoted (int32 -> int64), requested
# through `dtype=`, or f32 for half precision outputs.
_dtype_cases = [
    (_inp_i.to(torch.int32), lambda x: torch.cumsum(x, dim=-1)),
    (_inp_i.to(torch.bool), lambda x: torch.cumsum(x, dim=-1)),
    (_inp, lambda x: torch.cumsum(x, dim=-1, dtype=torch.float64)),
    (_inp_i, lambda x: torch.cumsum(x, dim=-1, dtype=torch.float32)),
    # inf in the first slice: the scan init must stay 0, not inf - inf
    (torch.tensor([[float("inf"), 1.0, 2.0]]), lambda x: torch.cumsum(x, 1)),
    (torch.tensor([[float("inf"), 1.0, 2.0]]), lambda x: torch.cumprod(x, 1)),
]
if torch_version() >= "2.2.0":  # no f16 CPU cumulative kernels before
    _dtype_cases += [
        # f16 rounds 2049 and up: the input is rounded to f16 before summing
        (_inp_i * 301, lambda x: torch.cumsum(x, -1, dtype=torch.float16)),
        (_inp.half(), lambda x: torch.cumsum(x, dim=-1)),
        (_inp_p.half(), lambda x: torch.cumprod(x, dim=-1)),
        (_inp_p.half(), lambda x: torch.logcumsumexp(x, dim=-1)),
    ]
for inp, model in _dtype_cases:
    test_suite.add(
        (inp,),
        UnaryPrimitive(model),
        inference_conditions=_skip_if_not_tract,
    )


# inf first slice (init must not be NaN) and ties (torch takes the last)
for inp in [
    torch.tensor([[float("inf"), 1.0, 2.0]]),
    torch.tensor([[float("-inf"), float("-inf"), 2.0]]),
    torch.tensor([[1.0, 1.0, 3.0, 3.0, 0.5]]),
    # NaN wins and sticks, like in torch
    torch.tensor([[1.0, float("nan"), 0.5]]),
]:
    test_suite.add(
        (inp,),
        _CumMaxModel(dim=1),
        inference_conditions=_skip_if_not_tract,
    )
    test_suite.add(
        (inp,),
        _CumMinModel(dim=1),
        inference_conditions=_skip_if_not_tract,
    )


@pytest.mark.parametrize(
    "_id,test_input,model,inference_target",
    test_suite.test_samples,
    ids=test_suite.ids,
)
def test_cumsum_export(_id, test_input, model, inference_target):
    check_model_io_test(
        model=model, test_input=test_input, inference_target=inference_target
    )


@pytest.mark.parametrize("model", [_CumMaxModel(dim=1), _CumMinModel(dim=1)])
def test_cum_minmax_rejects_integer_inputs(tmp_path, model):
    from tests.utils import tract_target
    from torch_to_nnef import export_model_to_nnef
    from torch_to_nnef.exceptions import T2NErrorNotImplemented

    target = tract_target("0.23.11")
    target.check_io = False
    with pytest.raises(T2NErrorNotImplemented, match="floating point"):
        export_model_to_nnef(
            model=model,
            args=(torch.arange(6).reshape(2, 3),),
            file_path_export=tmp_path / "model.nnef.tgz",
            inference_target=target,
            input_names=["x"],
            output_names=["values", "indices"],
        )
