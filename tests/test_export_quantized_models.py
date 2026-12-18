"""Prepare/calibrate/convert whole models, then replay both export frontends."""

import tarfile

import nnef
import numpy as np
import pytest
import torch
from torch import nn

from torch_to_nnef import Frontend
from torch_to_nnef.frontend import CAPTURE_FRONTENDS
from torch_to_nnef.op.namespaces import T2N_EXPORT_NAMESPACE
from torch_to_nnef.utils import torch_version

from .test_export_frontend import run_cases
from .test_export_native_quantization import engine as native_quantized_engine

engine = native_quantized_engine

pytestmark = pytest.mark.skipif(
    torch_version() < "2.6.0"
    or "qnnpack" not in torch.backends.quantized.supported_engines,
    reason="paired native quantization requires PyTorch >=2.6 and QNNPACK",
)


class ResidualMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.fc1 = nn.Linear(4, 8)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(8, 4)
        self.add = nn.quantized.FloatFunctional()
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
        self.add = nn.quantized.FloatFunctional()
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


def converted_model(kind, per_channel):
    quantization = torch.ao.quantization
    # Isolate random state so each frontend receives identical calibrated data.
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
        # Different values at the capture batch, plus smaller/larger batches.
        cases = [(torch.randn(batch, *shape) * 0.5,) for batch in (3, 3, 2, 6)]
    return converted, cases


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("kind", ["mlp", "cnn"])
def test_converted_quantized_model(tmp_path, frontend, per_channel, kind):
    model, cases = converted_model(kind, per_channel)
    layers = (
        [model.fc1, model.fc2]
        if kind == "mlp"
        else [model.conv1, model.conv2, model.fc]
    )
    assert isinstance(model.add, nn.quantized.QFunctional)
    fused = (
        nn.intrinsic.quantized.LinearReLU
        if kind == "mlp"
        else (nn.intrinsic.quantized.ConvReLU2d)
    )
    assert isinstance(layers[0], fused)
    weights = [layer.weight() for layer in layers]
    expected_scheme = (
        torch.per_channel_affine if per_channel else (torch.per_tensor_affine)
    )
    assert all(weight.qscheme() == expected_scheme for weight in weights)
    codes = [weight.int_repr().numpy().copy() for weight in weights]
    kwargs = (
        {"shapes": ({0: torch.export.Dim("B", min=2, max=6)},)}
        if frontend == Frontend.TORCH_EXPORT
        else {"axes": {"input_0": {0: "B"}}}
    )
    path = run_cases(tmp_path, model, cases, frontend=frontend, **kwargs)
    for layer, expected in zip(layers, codes, strict=True):
        np.testing.assert_array_equal(
            layer.weight().int_repr().numpy(), expected
        )
    with tarfile.open(path) as archive:
        graph = archive.extractfile("graph.nnef").read().decode()
        assert T2N_EXPORT_NAMESPACE not in graph
        stored = []
        for index, member in enumerate(archive.getmembers()):
            if not member.name.endswith("weight.dat"):
                continue
            payload = tmp_path / f"weight_{index}.dat"
            payload.write_bytes(archive.extractfile(member).read())
            with payload.open("rb") as stream:
                stored.append(nnef.read_tensor(stream))
        assert len(stored) == len(codes)
        for expected in codes:
            assert any(
                actual.dtype == np.int8
                and actual.shape == expected.shape
                and np.array_equal(actual, expected)
                for actual in stored
            )


class UnequalScaleArithmetic(nn.Module):
    def __init__(self, operation):
        super().__init__()
        self.left = nn.quantized.Quantize(0.125, 128, torch.quint8)
        self.right = nn.quantized.Quantize(0.25, 127, torch.quint8)
        self.arithmetic = nn.quantized.QFunctional()
        self.arithmetic.scale = 0.125
        self.arithmetic.zero_point = 128
        self.operation = operation
        self.dequant = nn.quantized.DeQuantize()

    def forward(self, left, right):
        left, right = self.left(left), self.right(right)
        value = getattr(self.arithmetic, self.operation)(left, right)
        return self.dequant(value)


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
@pytest.mark.parametrize("operation", ["add", "mul", "add_relu"])
@pytest.mark.parametrize("version", ["0.22.1", "0.23.11"])
def test_unequal_scale_arithmetic(tmp_path, frontend, operation, version):
    from torch_to_nnef import TractNNEF

    model = UnequalScaleArithmetic(operation).eval()
    # The right input's representable range exceeds the output's range.
    # Requantizing it before addition would destroy cancellation (30 - 16).
    left = torch.tensor([[-16.0, 15.875, 0.125, -0.125]])
    right = torch.tensor([[30.0, -30.0, 0.25, -0.25]])
    # Half-grid replay also checks input rounding before residual arithmetic.
    cases = [
        (left, right),
        (-left, -right),
        (left.roll(1, -1), right.roll(2, -1)),
        (left / 2, right / 2),
    ]
    run_cases(
        tmp_path,
        model,
        cases,
        frontend=frontend,
        target=TractNNEF(version=version),
    )


class ScalarArithmetic(nn.Module):
    def __init__(self, operation):
        super().__init__()
        self.quant = nn.quantized.Quantize(0.125, 128, torch.quint8)
        self.arithmetic = nn.quantized.QFunctional()
        self.operation = operation
        self.dequant = nn.quantized.DeQuantize()

    def forward(self, x):
        x = self.quant(x)
        if self.operation == "cat":
            return self.dequant(self.arithmetic.cat([x, x], dim=1))
        return self.dequant(getattr(self.arithmetic, self.operation)(x, 2.0))


@pytest.mark.parametrize("operation", ["add_scalar", "mul_scalar", "cat"])
def test_unsupported_qfunctional_capture_is_explicit(tmp_path, operation):
    from torch_to_nnef import TractNNEF, export_model_to_nnef
    from torch_to_nnef.exceptions import T2NErrorNotImplemented

    with pytest.raises(
        T2NErrorNotImplemented, match=f"QFunctional.{operation}"
    ):
        export_model_to_nnef(
            ScalarArithmetic(operation).eval(),
            (torch.randn(1, 4),),
            tmp_path / "model.nnef.tgz",
            TractNNEF.latest(),
            frontend=Frontend.TORCH_EXPORT,
        )
