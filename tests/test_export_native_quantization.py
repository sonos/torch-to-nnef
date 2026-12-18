"""Native quantization capture: replay and integer storage contracts."""

import tarfile

import numpy as np
import pytest
import torch

from torch_to_nnef import Frontend, TractNNEF, export_model_to_nnef
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.frontend import CAPTURE_FRONTENDS
from torch_to_nnef.op.namespaces import QUANTIZED_STARTID, T2N_EXPORT_NAMESPACE
from torch_to_nnef.utils import torch_version

from .test_export_frontend import run_cases
from .utils import TRACT_INFERENCES_TO_TESTS_APPROX

pytestmark = pytest.mark.skipif(
    torch_version() < "2.6.0"
    or "qnnpack" not in torch.backends.quantized.supported_engines,
    reason="native export capture requires PyTorch >=2.6 and QNNPACK",
)


@pytest.fixture(autouse=True)
def engine():
    previous = torch.backends.quantized.engine
    torch.backends.quantized.engine = "qnnpack"
    yield
    if previous in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = previous


def model_and_weight(per_channel, kind="linear"):
    nnq = torch.nn.quantized
    codes = torch.arange(-6, 6, dtype=torch.int8).reshape(3, 4)
    if kind == "conv":
        codes = codes.reshape(3, 2, 2)
    if per_channel:
        weight = torch._make_per_channel_quantized_tensor(
            codes,
            torch.tensor([0.125, 0.25, 0.5], dtype=torch.float64),
            torch.zeros(3, dtype=torch.int64),
            0,
        )
    else:
        weight = torch._make_per_tensor_quantized_tensor(codes, 0.125, 0)
    layer = nnq.Linear(4, 3) if kind == "linear" else nnq.Conv1d(2, 3, 2)
    layer.set_weight_bias(weight, torch.tensor([0.0, 0.25, -0.25]))
    layer.scale, layer.zero_point = 0.015625, 9
    model = torch.nn.Sequential(
        nnq.Quantize(0.125, 7, torch.quint8),
        layer,
        torch.nn.ReLU(),
        nnq.DeQuantize(),
    ).eval()
    return model, weight


@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("kind", ["linear", "conv"])
@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
def test_native_quantized_dynamic_replay(
    tmp_path, per_channel, kind, target, frontend
):
    model, weight = model_and_weight(per_channel, kind)
    codes = weight.int_repr().clone()
    state_keys = tuple(model.state_dict())
    if kind == "linear":
        cases = [(torch.randn(n, 4),) for n in (3, 2, 7)]
        shapes = ({0: torch.export.Dim("B", min=2, max=8)},)
    else:
        cases = [(torch.randn(2, 2, n),) for n in (7, 4, 11)]
        shapes = ({2: torch.export.Dim("T", min=3, max=12)},)
    kwargs = (
        {"shapes": shapes}
        if frontend == Frontend.TORCH_EXPORT
        else {"axes": {"input_0": {0 if kind == "linear" else 2: "S"}}}
    )
    if per_channel and kind == "conv" and target.version < "0.23.11":
        with pytest.raises(
            T2NErrorNotImplemented,
            match="per-channel native convolution requires Tract",
        ):
            run_cases(
                tmp_path,
                model,
                cases,
                target=target,
                frontend=frontend,
                **kwargs,
            )
        return
    path = run_cases(
        tmp_path, model, cases, target=target, frontend=frontend, **kwargs
    )
    torch.testing.assert_close(model[1].weight().int_repr(), codes)
    assert tuple(model.state_dict()) == state_keys
    assert isinstance(
        model[1], (torch.nn.quantized.Linear, torch.nn.quantized.Conv1d)
    )
    with tarfile.open(path) as archive:
        graph = archive.extractfile("graph.nnef").read().decode()
        assert T2N_EXPORT_NAMESPACE not in graph
        assert "native_linear(" not in graph
        weights = [
            member
            for member in archive.getmembers()
            if member.name.endswith("weight.dat")
        ]
        assert weights
        import nnef

        stored = []
        for index, member in enumerate(weights):
            weight_path = tmp_path / f"stored_weight_{index}.dat"
            weight_path.write_bytes(archive.extractfile(member).read())
            with weight_path.open("rb") as stream:
                stored.append(nnef.read_tensor(stream))
        assert any(
            value.dtype == np.int8
            and np.array_equal(value.reshape(-1), codes.numpy().reshape(-1))
            for value in stored
        )


@pytest.mark.parametrize("per_channel", [False, True])
def test_capture_view_reference_and_metadata(per_channel):
    from torch_to_nnef.torch_graph.export_quantization import capture_view

    model, _ = model_and_weight(per_channel)
    view = capture_view(model)
    for batch in (2, 5):
        x = torch.randn(batch, 4)
        torch.testing.assert_close(view(x), model(x), rtol=0, atol=0)
    quant = view[0](torch.randn(2, 4))
    assert isinstance(quant, torch.Tensor)
    assert quant.dtype == torch.quint8
    assert quant.is_quantized
    assert quant.q_scale() == 0.125
    assert quant.q_zero_point() == 7
    assert quant.qscheme() == torch.per_tensor_affine
    with pytest.raises(
        T2NErrorNotImplemented, match="native quantized capture"
    ):
        torch.sin(quant)


def test_capture_failure_leaves_original_model_intact(tmp_path):
    model, weight = model_and_weight(False)
    model[2] = (
        torch.nn.Sigmoid()
    )  # no capture rule: never apply float semantics to codes
    original_layer = model[1]
    with pytest.raises(
        T2NErrorNotImplemented, match="native quantized capture"
    ):
        export_model_to_nnef(
            model,
            (torch.randn(2, 4),),
            tmp_path / "bad.nnef.tgz",
            TractNNEF.latest(),
            frontend=Frontend.TORCH_EXPORT,
        )
    assert model[1] is original_layer
    torch.testing.assert_close(model[1].weight().int_repr(), weight.int_repr())


@pytest.mark.parametrize("kind", ["linear", "conv"])
def test_per_channel_capture_preserves_integer_weights(kind):
    from torch_to_nnef.torch_graph.export_frontend import capture_export_ir

    model, weight = model_and_weight(True, kind)
    x = torch.randn(3, 4) if kind == "linear" else torch.randn(2, 2, 7)
    graph = capture_export_ir(model, (x,), ["x"], ["out"], TractNNEF.latest())
    op = next(
        op for op in graph.op_nodes if op.kind.startswith(QUANTIZED_STARTID)
    )
    packed_weight = op.inputs[1].data.weight()
    assert packed_weight.dtype == torch.qint8
    assert packed_weight.qscheme() == torch.per_channel_affine
    torch.testing.assert_close(
        packed_weight.int_repr().reshape(-1), weight.int_repr().reshape(-1)
    )
    torch.testing.assert_close(
        packed_weight.q_per_channel_scales(), weight.q_per_channel_scales()
    )
    torch.testing.assert_close(
        packed_weight.q_per_channel_zero_points(),
        weight.q_per_channel_zero_points(),
    )
    assert packed_weight.q_per_channel_axis() == weight.q_per_channel_axis()


def test_bridge_fake_kernels_match_native_reference():
    from torch_to_nnef.torch_graph.export_quantization import (
        native_binary,
        native_conv,
        native_dequantize,
        native_linear,
        native_quantize,
        native_relu,
    )

    model, _ = model_and_weight(False)
    x = torch.quantize_per_tensor(
        torch.randn(2, 4), 0.125, 7, torch.quint8
    ).int_repr()
    weight = model[1].weight()
    scales = torch.tensor([weight.q_scale()], dtype=torch.float64)
    zeros = torch.tensor([weight.q_zero_point()])
    args = (
        x,
        weight.int_repr(),
        model[1].bias(),
        scales,
        zeros,
        -1,
        0.125,
        7,
        0.015625,
        9,
        False,
    )
    cx = x.reshape(1, 2, 4)
    cases = [
        (native_quantize, (torch.randn(2, 4), 0.125, 7)),
        (native_dequantize, (x, 0.125, 7)),
        (native_linear, args),
        (
            native_conv,
            (
                cx,
                weight.int_repr().reshape(3, 2, 2),
                model[1].bias(),
                scales,
                zeros,
                -1,
                0.125,
                7,
                0.015625,
                9,
                [1],
                [0],
                [1],
                1,
                False,
            ),
        ),
        (native_binary, (x, x, 0.125, 7, 0.125, 7, 0.25, 9, "add")),
        (native_relu, (x, 0.125, 7)),
    ]
    for op, inputs in cases:
        torch.library.opcheck(
            op, inputs, test_utils=("test_schema", "test_faketensor")
        )


def test_plain_model_keeps_capture_identity():
    from torch_to_nnef.torch_graph.export_quantization import capture_view

    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU()).eval()
    assert capture_view(model) is model


def test_shared_quantized_module_preserves_aliases():
    from torch_to_nnef.torch_graph.export_quantization import capture_view

    model, _ = model_and_weight(False)
    shared = torch.nn.ModuleDict({"first": model, "second": model})
    view = capture_view(shared)
    assert view["first"] is view["second"]
    assert view["first"] is not model
    assert shared["first"] is model


def test_native_bridge_rejects_replaced_module_hooks():
    from torch_to_nnef.torch_graph.export_quantization import capture_view

    model, _ = model_and_weight(False)
    hook = model[1].register_forward_hook(lambda module, args, output: output)
    try:
        with pytest.raises(T2NErrorNotImplemented, match="module hooks"):
            capture_view(model)
    finally:
        hook.remove()


def test_conv_capture_uses_packed_kernel_attributes():
    from torch_to_nnef.torch_graph.export_quantization import capture_view

    model, _ = model_and_weight(False, "conv")
    model[1].stride = (3,)  # no repack: native execution still uses stride one
    x = torch.randn(2, 2, 7)
    torch.testing.assert_close(capture_view(model)(x), model(x), rtol=0, atol=0)


def test_nonzero_conv_padding_is_not_silently_reinterpreted():
    from torch_to_nnef.torch_graph.export_quantization import capture_view

    model, _ = model_and_weight(False, "conv")
    model[1].padding_mode = "reflect"
    with pytest.raises(T2NErrorNotImplemented, match="zero padding mode"):
        capture_view(model)


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
@pytest.mark.parametrize("target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize("shape", [(2, 4), (2, 3, 4)])
@pytest.mark.parametrize("bias", [False, True])
def test_per_channel_linear_ranks(tmp_path, frontend, target, shape, bias):
    model, weight = model_and_weight(True)
    model[1].set_weight_bias(
        weight, torch.tensor([0.0, 0.25, -0.25]) if bias else None
    )
    cases = [(torch.randn(shape),) for _ in range(3)]
    run_cases(tmp_path, model, cases, frontend=frontend, target=target)


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("kind", ["linear", "conv"])
def test_native_weight_zero_points(tmp_path, frontend, per_channel, kind):
    model, weight = model_and_weight(per_channel, kind)
    if per_channel:
        weight = torch._make_per_channel_quantized_tensor(
            weight.int_repr(),
            weight.q_per_channel_scales(),
            torch.tensor([-1, 0, 1]),
            0,
        )
    else:
        weight = torch._make_per_tensor_quantized_tensor(
            weight.int_repr(),
            weight.q_scale(),
            2,
        )
    model[1].set_weight_bias(weight, torch.tensor([0.0, 0.25, -0.25]))
    shape = (2, 4) if kind == "linear" else (2, 2, 7)
    cases = [(torch.randn(shape),) for _ in range(3)]
    run_cases(tmp_path, model, cases, frontend=frontend)


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("bias", [False, True])
def test_per_channel_conv2d(tmp_path, frontend, groups, bias):
    nnq = torch.nn.quantized
    codes = torch.arange(4 * (2 // groups) * 6, dtype=torch.int8)
    codes = (codes % 7 - 3).reshape(4, 2 // groups, 2, 3)
    weight = torch._make_per_channel_quantized_tensor(
        codes,
        torch.tensor([0.125, 0.25, 0.5, 0.125], dtype=torch.float64),
        torch.zeros(4, dtype=torch.int64),
        0,
    )
    conv = nnq.Conv2d(2, 4, (2, 3), stride=2, padding=1, groups=groups)
    conv.set_weight_bias(
        weight, torch.tensor([0.0, 0.25, -0.25, 0.5]) if bias else None
    )
    conv.scale, conv.zero_point = 0.03125, 9
    model = torch.nn.Sequential(
        nnq.Quantize(0.125, 7, torch.quint8), conv, nnq.DeQuantize()
    ).eval()
    cases = [(torch.randn(2, 2, 7, 9),) for _ in range(3)]
    run_cases(tmp_path, model, cases, frontend=frontend)


class EagerQuantizedCNN(torch.nn.Module):
    """Eager-mode quantized CNN with shape-only ops between quantized layers."""

    def __init__(self, layout):
        super().__init__()
        self.layout = layout
        self.quant = torch.ao.quantization.QuantStub()
        self.conv = torch.nn.Conv2d(3, 4, 3)
        self.relu = torch.nn.ReLU()
        self.pool = torch.nn.MaxPool2d(2)
        self.fc = torch.nn.Linear(4 * 3 * 3, 5)
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        x = self.pool(self.relu(self.conv(self.quant(x))))
        if self.layout == "flatten":
            x = torch.flatten(x, 1)
        elif self.layout == "reshape":
            x = x.reshape(x.shape[0], -1)
        else:
            x = x.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
            x = x.flatten(1)
        return self.dequant(self.fc(x))


def _converted_cnn(layout):
    torch.manual_seed(0)
    model = EagerQuantizedCNN(layout).eval()
    model.qconfig = torch.ao.quantization.get_default_qconfig("qnnpack")
    model = torch.ao.quantization.fuse_modules(model, [["conv", "relu"]])
    torch.ao.quantization.prepare(model, inplace=True)
    with torch.no_grad():
        for _ in range(4):
            model(torch.randn(2, 3, 8, 8))
    return torch.ao.quantization.convert(model)


@pytest.mark.parametrize("frontend", list(CAPTURE_FRONTENDS))
@pytest.mark.parametrize("layout", ["flatten", "reshape", "permute"])
def test_shape_ops_between_quantized_layers(tmp_path, frontend, layout):
    run_cases(
        tmp_path,
        _converted_cnn(layout),
        [(torch.randn(2, 3, 8, 8),)],
        frontend=frontend,
    )
