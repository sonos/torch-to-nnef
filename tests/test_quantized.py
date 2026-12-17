"""Tests export quantized models."""

import functools
import os
import sys
import typing as T
from contextlib import contextmanager

import numpy as np
import pytest
import torch
import torch.nn.quantized as nnq
from torch import nn

from torch_to_nnef import export_model_to_nnef
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import InferenceTarget, TractNNEF
from torch_to_nnef.inference_target.tract import TractCheckTolerance

from .proptest.comparator import make_no_check_target, run_tract
from .utils import (  # noqa: E402
    TRACT_INFERENCES_TO_TESTS_APPROX,
    TestSuiteInferenceExactnessBuilder,
    check_model_io_test,
    set_seed,
)

if "qnnpack" not in torch.backends.quantized.supported_engines:
    pytest.skip("native quantization requires qnnpack", allow_module_level=True)


@functools.lru_cache(maxsize=None)
def _engine_rejects_weight_offsets(engine: str) -> bool:
    """Whether ``engine`` refuses weights with a nonzero zero point.

    oneDNN, the default engine of torch 2.16 macOS wheels, only packs
    symmetric weights.
    """
    previous = torch.backends.quantized.engine
    torch.backends.quantized.engine = engine
    try:
        weight = torch.quantize_per_tensor(
            torch.ones(2, 2), scale=0.1, zero_point=1, dtype=torch.qint8
        )
        torch.ops.quantized.linear_prepack(weight, None)
    except RuntimeError as exp:
        return "only supports symmetric quantization" in str(exp)
    finally:
        torch.backends.quantized.engine = previous
    return False


@contextmanager
def quantized_engine():
    """Pick qnnpack only on builds without a usable default engine.

    macOS wheels start on "none" up to torch 2.15 and on oneDNN, which
    rejects weights with a nonzero zero point, from torch 2.16; Linux keeps
    its x86/fbgemm default so the suite still covers that engine.
    """
    previous = torch.backends.quantized.engine
    if previous not in ("none", None) and not _engine_rejects_weight_offsets(
        previous
    ):
        yield
        return
    torch.backends.quantized.engine = "qnnpack"
    try:
        yield
    finally:
        # Builds starting on "none" refuse to restore it: keep qnnpack.
        if previous in torch.backends.quantized.supported_engines:
            torch.backends.quantized.engine = previous


@contextmanager
def forced_qnnpack_engine():
    """Run a block on qnnpack even where x86/fbgemm is the default.

    fbgemm without VNNI saturates u8 x s8 pair sums at int16 when the
    activation observer uses the full [0, 255] range, so its reference
    output is engine dependent. qnnpack ships in Linux wheels too.
    """
    previous = torch.backends.quantized.engine
    torch.backends.quantized.engine = "qnnpack"
    try:
        yield
    finally:
        if previous in torch.backends.quantized.supported_engines:
            torch.backends.quantized.engine = previous


@pytest.fixture(autouse=True)
def use_quantized_engine():
    with quantized_engine():
        yield


#
# in some case bug may happen with random at specific seed
# you can alway do this to brute force find failure mode
# in your bash
# $ for i in {0..100}; do  echo $i; SEED=$i DEBUG=1 Q8=1 py.test ||
# echo $i >> failed_seed.log; done;
set_seed(int(os.environ.get("SEED", 2)))  # 3 fail


# with tract 0.18 quantization work only for PyTorch 1.X
# we do not test PyTorch 1.X anymore (only 2.X)
test_suite = TestSuiteInferenceExactnessBuilder(
    [_ for _ in TRACT_INFERENCES_TO_TESTS_APPROX if _.version >= "0.19.0"]
)


class WithQuantDeQuant(torch.quantization.QuantWrapper):
    @classmethod
    def quantize_model_and_stub(
        cls,
        model: nn.Module,
        input_shape: T.Tuple[int, ...],
        representative_data: torch.Tensor,
        safe_margin_percents: int = 200,
        use_ao_quant: bool = True,
        use_static: bool = False,
        quant_engine: str = "qnnpack",
    ):
        model = cls(model)
        if use_ao_quant:
            # import set here to avoid early import that
            # may fail in python3.14 with pytorch 2.9.1
            # ../torch/ao/quantization/quantizer/quantizer.py:85: in <module>
            # EdgeOrNode.__module__ = "..."
            # ^^^^^^^^^^^^^^^^^^^^^
            # E   AttributeError: 'typing.Union' object has no
            # attribute '__module__' and no __dict__ for setting new attributes.
            # Did you mean: '__reduce__'?
            try:
                from torch.quantization import quantize_fx
            except ImportError as e:
                pytest.skip(
                    f"Python: {sys.version} with PyTorch: {torch.__version__}"
                    f": do fail to import quantize_fx: {e}",
                    allow_module_level=True,
                )

            if use_static:
                model_qprep = quantize_fx.prepare_fx(
                    model.eval(),
                    {"": torch.quantization.get_default_qconfig(quant_engine)},
                )
                return quantize_fx.convert_fx(model_qprep)

            model_qat = quantize_fx.prepare_qat_fx(
                model,
                {"": torch.quantization.get_default_qat_qconfig(quant_engine)},
            )
            model_qat.train()
        else:
            if use_static:
                model_fp32_prepared = torch.quantization.prepare(model.eval())
                return torch.quantization.convert(model_fp32_prepared)

            # pylint: disable-next=attribute-defined-outside-init
            model.qconfig = torch.quantization.get_default_qat_qconfig(
                quant_engine
            )
            model_qat = torch.quantization.prepare_qat(model)
            model_qat.train()

        dmax = representative_data.max()
        dmin = representative_data.min()
        drange = (dmax - dmin).abs()

        # add safe margin %
        dmax += drange / 100 * safe_margin_percents
        dmin -= drange / 100 * safe_margin_percents
        scale = (dmax - dmin).abs()
        offset = dmin
        for _ in range(100):
            model_qat(torch.rand(input_shape) * scale + offset)

        if use_ao_quant:
            model_q8 = quantize_fx.convert_fx(model_qat)
        else:
            model_q8 = torch.quantization.convert(model_qat.eval())

        return model_q8

    def forward(self, x):
        x = self.quant(x)
        x = self.module(x)
        return self.dequant(x)


def build_test_tup(
    mod: nn.Module,
    shape: T.Tuple[int, ...] = (1, 2, 1),
    safe_margin_percents: int = 200,
    use_ao_quant: bool = False,
    use_static: bool = False,
):
    reduce_r = 1
    for si in shape:
        reduce_r *= si
    with quantized_engine():
        return (
            torch.arange(reduce_r).reshape(*shape).float(),
            WithQuantDeQuant.quantize_model_and_stub(
                mod,
                input_shape=shape,
                representative_data=torch.arange(reduce_r)
                .reshape(*shape)
                .float(),
                safe_margin_percents=safe_margin_percents,
                use_ao_quant=use_ao_quant,
                use_static=use_static,
            ),
        )


def cond_diff_tract_0_21_0(i):
    return isinstance(i, TractNNEF) and i.version != "0.21.0"


# SEED selected so that it's exact
test_suite.add(
    *build_test_tup(
        nn.Sequential(nn.Conv1d(2, 1, 1, stride=1, bias=False)),
        shape=(1, 2, 1),
    ),
    test_name="single_conv1d_with_kernel_1_no_bias",
    inference_conditions=cond_diff_tract_0_21_0,
)


test_suite.add(
    *build_test_tup(
        nn.intrinsic.ConvBnReLU1d(
            nn.Conv1d(3, 1, kernel_size=3),
            nn.BatchNorm1d(1),
            nn.ReLU(),
        ),
        shape=(1, 3, 4),
    ),
    test_name="fused_conv1d_bn_relu_with_kernel3",
)


def cond_tract_not_within_0_20_0_and_0_20_7(i):
    return isinstance(i, TractNNEF) and (
        i.version < "0.20.0" or i.version > "0.20.7"
    )


# tract regression
test_suite.add(
    *build_test_tup(nn.Linear(2, 1, bias=True), shape=(1, 2)),
    test_name="single_linear_with_bias",
    inference_conditions=cond_tract_not_within_0_20_0_and_0_20_7,
)

test_suite.add(
    *build_test_tup(nn.Linear(2, 1, bias=False), shape=(1, 2)),
    test_name="single_linear_no_bias",
    inference_conditions=cond_tract_not_within_0_20_0_and_0_20_7,
)

test_suite.add(
    *build_test_tup(
        nn.intrinsic.LinearReLU(nn.Linear(2, 2, bias=True), nn.ReLU()),
        shape=(1, 2),
    ),
    test_name="linear_with_bias_and_relu",
    inference_conditions=cond_tract_not_within_0_20_0_and_0_20_7,
)

test_suite.add(
    *build_test_tup(
        nn.Conv2d(2, 2, kernel_size=(2, 3), bias=False), shape=(1, 2, 3, 4)
    ),
    test_name="single_conv2d_kernel_2_3_no_bias",
    inference_conditions=cond_tract_not_within_0_20_0_and_0_20_7,
)

# test_suite.add(
#     *build_test_tup(
#         nn.intrinsic.ConvBnReLU2d(
#             nn.Conv2d(2, 2, kernel_size=(2, 3), bias=False),
#             nn.BatchNorm2d(2),
#             nn.ReLU(),
#         ),
#         shape=(1, 2, 3, 4),
#     ),
#     test_name="single_conv2d_bn_relu",
# )


def qcheck(
    module: nn.Module,
    inp: torch.Tensor,
    inference_target: InferenceTarget,
    frontend,
):
    """Check basic ptq export align with tract."""
    model = torch.quantization.QuantWrapper(module)
    qconfig = torch.quantization.get_default_qconfig("qnnpack")
    model.qconfig = qconfig
    model = torch.quantization.prepare(model)
    # input selected to avoid issue
    model(inp)
    model(inp)
    model(inp)
    # model(torch.arange(6).reshape(2, 3).float() * 2)
    model_int8 = torch.quantization.convert(model).eval()
    # true optimal formulation is:
    #
    # https://github.com/pytorch/pytorch/blob/8182fce76913f70822158f1c394be217122e66f6/aten/src/ATen/native/quantized/cpu/kernels/QuantizedOpKernels.cpp#L1410
    check_model_io_test(
        model=model_int8,
        test_input=(inp,),
        inference_target=inference_target,
        frontend=frontend,
    )


class DummyMathExample(nn.Module):
    def __init__(self, math_op: str):
        super().__init__()
        self.math_op = math_op
        self.op_f = nnq.FloatFunctional()

    def forward(self, x):
        return getattr(self.op_f, self.math_op)(x, x)


def _test_math_binary(
    op_name: str,
    values: T.List[float],
    inference_target: InferenceTarget,
    frontend,
):
    inp = torch.tensor(values).reshape(2, 3).float()
    qcheck(DummyMathExample(op_name), inp, inference_target, frontend)


def cond_ge_tract_0_21_3(i):  # tract PR on quant accuracy merged
    return isinstance(i, TractNNEF) and i.version >= "0.21.3"


@pytest.mark.parametrize(
    "inference_target",
    [_ for _ in TRACT_INFERENCES_TO_TESTS_APPROX if cond_ge_tract_0_21_3(_)],
)
def test_quantize_dummy_add(inference_target, e2e_frontend):
    _test_math_binary(
        "add", [0, 2, 4, 8, 16, 8], inference_target, e2e_frontend
    )


class QuantizedBinaryOnGrid(nn.Module):
    """Quantized binary op whose float inputs sit exactly on the code grid."""

    IN_QPARAMS = (0.05, 128)
    OUT_QPARAMS = (0.1, 128)

    def __init__(self, op_name: str):
        super().__init__()
        self.op_name = op_name

    def forward(self, x, y):
        scale, zero_point = self.IN_QPARAMS
        qx = torch.quantize_per_tensor(x, scale, zero_point, torch.quint8)
        qy = torch.quantize_per_tensor(y, scale, zero_point, torch.quint8)
        out = getattr(torch.ops.quantized, self.op_name)(
            qx, qy, *self.OUT_QPARAMS
        )
        return out.dequantize()


@pytest.mark.parametrize("broadcast", [False, True])
@pytest.mark.parametrize("op_name", ["add", "mul"])
@pytest.mark.parametrize("engine", torch.backends.quantized.supported_engines)
def test_quantized_binary_ties_within_one_code(
    op_name, engine, broadcast, tmp_path
):
    """Every (a, b) uint8 code pair matches PyTorch, except QNNPACK add.

    With scale 0.05 in and 0.1 out, half of the add results are exact ties.
    QNNPACK's same-shape quint8 add rounds them half away from zero in fixed
    point while tract rounds the float requantization half to even, so one
    code of difference is expected there only (see the quantization
    tutorial). Every other engine, broadcast add and mul are bit exact.
    """
    scale, zero_point = QuantizedBinaryOnGrid.IN_QPARAMS
    codes = (torch.arange(256) - zero_point).float() * scale
    if broadcast:
        x, y = codes.reshape(256, 1), codes.reshape(1, 256)
    else:
        x = codes.repeat_interleave(256).reshape(256, 256)
        y = codes.repeat(256).reshape(256, 256)
    model = QuantizedBinaryOnGrid(op_name).eval()
    previous_engine = torch.backends.quantized.engine
    torch.backends.quantized.engine = engine
    try:
        expected = model(x, y).numpy()
        target = make_no_check_target(TractNNEF.latest())
        archive = export_model_to_nnef(
            model,
            (x, y),
            tmp_path / "model.nnef.tgz",
            inference_target=target,
            input_names=["x", "y"],
            output_names=["out"],
        )
    finally:
        torch.backends.quantized.engine = previous_engine
    inputs = tmp_path / "inputs.npz"
    outputs = tmp_path / "outputs.npz"
    np.savez(inputs, x=x.numpy(), y=y.numpy())
    run_tract(
        target.tract_cli.run_save_outputs_cmd_str(archive, inputs, outputs)
    )
    obtained = np.load(outputs)["out"]
    out_scale = QuantizedBinaryOnGrid.OUT_QPARAMS[0]
    code_diff = np.rint(np.abs(obtained - expected) / out_scale)
    if engine == "qnnpack" and op_name == "add" and not broadcast:
        # The only fixed-point kernel: ties (and some near ties) round
        # differently, by exactly one code. A zero difference would mean the
        # documented behaviour changed.
        assert code_diff.max() == 1, code_diff.max()
        assert code_diff.any()
    else:
        # Same float or integer-product recipe as tract: bit exact.
        assert not code_diff.any(), (code_diff.max(), code_diff.mean())


@pytest.mark.parametrize(
    "inference_target",
    [_ for _ in TRACT_INFERENCES_TO_TESTS_APPROX if cond_ge_tract_0_21_3(_)],
)
def test_quantize_dummy_add_relu(inference_target, e2e_frontend):
    # Negative sums must clamp at the output zero point, not at code 0.
    _test_math_binary(
        "add_relu", [-8, -2, -0.5, 0, 4, 8], inference_target, e2e_frontend
    )


@pytest.mark.parametrize(
    "inference_target",
    [_ for _ in TRACT_INFERENCES_TO_TESTS_APPROX if cond_ge_tract_0_21_3(_)],
)
def test_quantize_dummy_mul(inference_target, e2e_frontend):
    _test_math_binary(
        "mul", [0, 2, 4, 8, 16, 8], inference_target, e2e_frontend
    )


@pytest.mark.parametrize(
    "inference_target",
    [_ for _ in TRACT_INFERENCES_TO_TESTS_APPROX if cond_ge_tract_0_21_3(_)],
)
def test_quantize_dummy_mul_1(inference_target, e2e_frontend):
    _test_math_binary(
        "mul", [0, 1.51, 4, 8, 34.3, 8], inference_target, e2e_frontend
    )


@pytest.mark.parametrize(
    "inference_target",
    [_ for _ in TRACT_INFERENCES_TO_TESTS_APPROX if cond_ge_tract_0_21_3(_)],
)
def test_quantize_dummy_max_relu(inference_target, e2e_frontend):
    qcheck(
        torch.nn.ReLU(),
        torch.tensor([-1, -0.5, -0.3, -0.2, 0, 1]).reshape(2, 3).float(),
        inference_target=inference_target,
        frontend=e2e_frontend,
    )


@pytest.mark.parametrize(
    "inference_target",
    [_ for _ in TRACT_INFERENCES_TO_TESTS_APPROX if cond_ge_tract_0_21_3(_)],
)
def test_quantize_deq_req_sigmoid(inference_target, e2e_frontend):
    qcheck(
        torch.nn.Sequential(
            torch.quantization.DeQuantStub(),
            torch.nn.Sigmoid(),
            torch.quantization.QuantStub(),
        ),
        torch.tensor([-5.0, -4, -3.0, 0, -3, 5, 1]).float(),
        inference_target=inference_target,
        frontend=e2e_frontend,
    )


# @pytest.mark.parametrize(
#     "inference_target",
#     [_ for _ in TRACT_INFERENCES_TO_TESTS_APPROX if cond_ge_tract_0_21_3(_)],
# )
# def test_quantized_sigmoid(inference_target):
#     qcheck(
#         torch.nn.Sigmoid(),
#         torch.tensor([-5.0, -4, -3.0, 0, -3, 5, 1]).float(),
#         inference_target=inference_target
#     )


# Once tract support on quant scheme improve {

# INPUT_AND_MODELS += [
# (torch.rand(1, 3, 256, 256), mod)
# for mod in [
# # vision_mdl.quantization.alexnet(pretrained=True, quantize=True)
# # vision_mdl.quantization.resnet50(pretrained=True, quantize=True)
# ]
# ]

# With pytorch v1.11.0 MultiheadAttention and LSTM are
# supported via dynamic Quantization only
# }


@pytest.mark.parametrize(
    "id,test_input,model,inference_target",
    test_suite.test_samples,
    ids=test_suite.ids,
)
def test_quantize_export(id, test_input, model, inference_target, e2e_frontend):
    check_model_io_test(
        model=model,
        test_input=test_input,
        inference_target=inference_target,
        frontend=e2e_frontend,
    )


def _check_cases(model, cases, inference_target):
    for case in cases:
        check_model_io_test(
            model=model, test_input=case, inference_target=inference_target
        )


def _exact(inference_target):
    target = TractNNEF(inference_target.version)
    target.check_io_tolerance = TractCheckTolerance.EXACT
    return target


@pytest.mark.parametrize(
    "inference_target",
    [_ for _ in TRACT_INFERENCES_TO_TESTS_APPROX if cond_ge_tract_0_21_3(_)],
)
@pytest.mark.parametrize("zero_point", [0, 1, 126, 127, 128, 255])
@pytest.mark.parametrize("scale", [0.25, 0.1])
def test_quantize_per_tensor_half_steps(inference_target, zero_point, scale):
    """Quantize ties round half to even before adding the zero point."""
    model = nn.Sequential(
        nnq.Quantize(scale, zero_point, torch.quint8),
        nnq.DeQuantize(),
    ).eval()
    steps = torch.tensor(
        [-300, -128.5, -127.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
        + [126.5, 127.5, 254.5, 255.5, 300]
    )
    ties = steps * scale
    cases = [
        (ties.unsqueeze(0),),
        (torch.nextafter(ties, torch.full_like(ties, -1e9)).unsqueeze(0),),
        (torch.nextafter(ties, torch.full_like(ties, 1e9)).unsqueeze(0),),
    ]
    _check_cases(model, cases, _exact(inference_target))


def _native_layer_model(scheme: str, kind: str):
    codes = torch.arange(-6, 6, dtype=torch.int8).reshape(3, 4)
    if kind == "conv":
        codes = codes.reshape(3, 2, 2)
    if scheme.startswith("per_channel"):
        # Non-uniform zero points exercise the per-channel offset path.
        zero_points = (
            torch.tensor([1, -2, 3])
            if scheme == "per_channel_offset"
            else torch.zeros(3, dtype=torch.int64)
        )
        weight = torch._make_per_channel_quantized_tensor(
            codes,
            torch.tensor([0.125, 0.25, 0.5], dtype=torch.float64),
            zero_points.to(torch.int64),
            0,
        )
    else:
        # A nonzero weight zero point must not leak into the int32 bias.
        zero_point = 3 if scheme == "per_tensor_offset" else 0
        weight = torch._make_per_tensor_quantized_tensor(
            codes, 0.125, zero_point
        )
    layer = nnq.Linear(4, 3) if kind == "linear" else nnq.Conv1d(2, 3, 2)
    layer.set_weight_bias(weight, torch.tensor([0.0, 0.25, -0.25]))
    layer.scale, layer.zero_point = 0.015625, 9
    return nn.Sequential(
        nnq.Quantize(0.125, 7, torch.quint8),
        layer,
        nn.ReLU(),
        nnq.DeQuantize(),
    ).eval()


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize("kind", ["linear", "conv"])
@pytest.mark.parametrize(
    "scheme",
    ["per_tensor", "per_tensor_offset", "per_channel", "per_channel_offset"],
)
def test_quantize_native_layer_weights(inference_target, kind, scheme):
    """Per-tensor and per-channel weights, with a nonzero bias."""
    torch.manual_seed(143)
    model = _native_layer_model(scheme, kind)
    if kind == "linear":
        cases = [(torch.randn(n, 4),) for n in (3, 2, 7)]
    else:
        cases = [(torch.randn(2, 2, n),) for n in (7, 4, 11)]
    if (
        scheme.startswith("per_channel")
        and kind == "conv"
        and inference_target.version < "0.23.11"
    ):
        with pytest.raises(
            T2NErrorNotImplemented,
            match="per-channel native convolution requires Tract",
        ):
            _check_cases(model, cases[:1], inference_target)
        return
    _check_cases(model, cases, inference_target)


class UnequalScaleArithmetic(nn.Module):
    def __init__(self, operation: str):
        super().__init__()
        self.left = nnq.Quantize(0.125, 128, torch.quint8)
        self.right = nnq.Quantize(0.25, 127, torch.quint8)
        self.arithmetic = nnq.QFunctional()
        self.arithmetic.scale = 0.125
        self.arithmetic.zero_point = 128
        self.operation = operation
        self.dequant = nnq.DeQuantize()

    def forward(self, left, right):
        left, right = self.left(left), self.right(right)
        value = getattr(self.arithmetic, self.operation)(left, right)
        return self.dequant(value)


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize("operation", ["add", "mul", "add_relu"])
def test_quantize_unequal_scale_arithmetic(inference_target, operation):
    model = UnequalScaleArithmetic(operation).eval()
    # The right input's representable range exceeds the output's range.
    # Requantizing it before addition would destroy cancellation (30 - 16).
    left = torch.tensor([[-16.0, 15.875, 0.125, -0.125]])
    right = torch.tensor([[30.0, -30.0, 0.25, -0.25]])
    cases = [
        (left, right),
        (-left, -right),
        (left.roll(1, -1), right.roll(2, -1)),
        (left / 2, right / 2),
    ]
    _check_cases(model, cases, inference_target)


class UnequalScaleBinary(nn.Module):
    def __init__(self, operation, left, right, out):
        super().__init__()
        self.left = nnq.Quantize(*left, torch.quint8)
        self.right = nnq.Quantize(*right, torch.quint8)
        self.arithmetic = nnq.QFunctional()
        self.arithmetic.scale, self.arithmetic.zero_point = out
        self.operation = operation
        self.dequant = nnq.DeQuantize()

    def forward(self, left, right):
        left, right = self.left(left), self.right(right)
        value = getattr(self.arithmetic, self.operation)(left, right)
        return self.dequant(value)


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize("operation", ["add", "add_relu"])
@pytest.mark.parametrize("out_zero_point", [3, 128])
def test_quantize_unequal_scale_add_ties_any_zero_point(
    inference_target, operation, out_zero_point
):
    """Exact output ties round half to even, odd output zero point too."""
    model = UnequalScaleBinary(
        operation, (0.125, 128), (0.25, 127), (0.25, out_zero_point)
    ).eval()
    # Every other left code lands on a tie of the coarser output grid; the
    # broadcast right operand takes PyTorch's generic kernel.
    left = (torch.arange(-40, 40).float() * 0.125).reshape(1, 80)
    right = torch.tensor([[0.5]])
    _check_cases(model, [(left, right)], _exact(inference_target))


class UnequalScaleMul(nn.Module):
    def __init__(self, left, right, out):
        super().__init__()
        self.left = nnq.Quantize(*left, torch.quint8)
        self.right = nnq.Quantize(*right, torch.quint8)
        self.arithmetic = nnq.QFunctional()
        self.arithmetic.scale, self.arithmetic.zero_point = out
        self.dequant = nnq.DeQuantize()

    def forward(self, left, right):
        value = self.arithmetic.mul(self.left(left), self.right(right))
        return self.dequant(value)


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize(
    "left,right,out",
    [
        ((0.1, 3), (0.07, 250), (0.13, 77)),
        ((0.02, 128), (0.03, 100), (0.05, 128)),
        ((0.11, 7), (0.09, 120), (0.3, 64)),
    ],
)
def test_quantize_unequal_scale_mul_matches_integer_product(
    inference_target, left, right, out
):
    """Mixed-scale `mul` follows PyTorch's integer-product rounding."""
    model = UnequalScaleMul(left, right, out).eval()
    torch.manual_seed(0)
    case = (torch.randn(1, 4096) * 5, torch.randn(1, 4096) * 5)
    _check_cases(model, [case], _exact(inference_target))


class ResidualMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.fc1 = nn.Linear(4, 8)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(8, 4)
        self.add = nnq.FloatFunctional()
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        branch = self.fc2(self.relu(self.fc1(x)))
        return self.dequant(self.add.add(x, branch))


class ResidualCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.conv1 = nn.Conv2d(2, 4, 3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(4, 4, 3, padding=1)
        self.add = nnq.FloatFunctional()
        self.features_dequant = torch.ao.quantization.DeQuantStub()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head_quant = torch.ao.quantization.QuantStub()
        self.fc = nn.Linear(4, 3)
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        x = self.relu(self.conv1(self.quant(x)))
        x = self.features_dequant(self.add.add(x, self.conv2(x)))
        x = self.pool(x).flatten(1)
        return self.dequant(self.fc(self.head_quant(x)))


def _converted_residual_model(kind: str, per_channel: bool):
    quantization = torch.ao.quantization
    with torch.random.fork_rng():
        torch.manual_seed(143)
        model = (ResidualMLP() if kind == "mlp" else ResidualCNN()).eval()
        shape = (4,) if kind == "mlp" else (2, 7, 9)
        pair = ["fc1", "relu"] if kind == "mlp" else ["conv1", "relu"]
        quantization.fuse_modules(model, [pair], inplace=True)
        model.qconfig = quantization.QConfig(
            activation=quantization.default_observer.with_args(
                dtype=torch.quint8, quant_min=0, quant_max=255
            ),
            weight=(
                quantization.default_per_channel_weight_observer
                if per_channel
                else quantization.default_weight_observer
            ),
        )
        prepared = quantization.prepare(model, inplace=False)
        with torch.no_grad():
            for scale in (0.25, 0.75, 1.5, 3.0):
                prepared(torch.randn(5, *shape) * scale)
        converted = quantization.convert(prepared, inplace=False)
        cases = [(torch.randn(batch, *shape) * 0.5,) for batch in (3, 2, 6)]
    return converted, cases


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize("kind", ["mlp", "cnn"])
@pytest.mark.parametrize("per_channel", [False, True])
def test_quantize_converted_residual_model(inference_target, kind, per_channel):
    """Eager prepare/convert models: fused relu layers and residual add."""
    with forced_qnnpack_engine():
        model, cases = _converted_residual_model(kind, per_channel)
        if (
            per_channel
            and kind == "cnn"
            and inference_target.version < "0.23.11"
        ):
            with pytest.raises(
                T2NErrorNotImplemented,
                match="per-channel native convolution requires Tract",
            ):
                _check_cases(model, cases[:1], inference_target)
            return
        _check_cases(model, cases, inference_target)
