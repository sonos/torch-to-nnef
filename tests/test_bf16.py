"""bfloat16 export: tensors stay bf16 in the graph and in .dat files."""

import tarfile
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest
import torch
from torch import nn

from tests.utils import (
    tract_target,
    tract_versions_just_at_or_above,
    tract_versions_just_below,
)
from torch_to_nnef import export_model_to_nnef
from torch_to_nnef.dtypes import (
    TORCH_DTYPE_TO_TRACT_STR,
    str_to_torch_dtype,
    torch_dtype_to_str,
    torch_to_numpy,
)
from torch_to_nnef.exceptions import T2NErrorConsistency, T2NErrorNotImplemented
from torch_to_nnef.export import export_tensors_to_nnef
from torch_to_nnef.inference_target import KhronosNNEF
from torch_to_nnef.inference_target.tract import BF16_MIN_VERSION
from torch_to_nnef.nnef_io.tensor import DatBinHeader
from torch_to_nnef.nnef_io.writer import _inline_literal
from torch_to_nnef.op.aten.matmul import _decomposed_attention_qk_expr
from torch_to_nnef.op.helper import (
    PYTHON_SCALAR_ATTR,
    _mark_python_scalar,
    _prevent_raw_number_with_e_notation,
    _promoted_operand_dtype,
)
from torch_to_nnef.tensor.quant.qtract import (
    fp_to_tract_q4_0_with_min_max_calibration,
)
from torch_to_nnef.utils import torch_version


def _bf16_mlp():
    torch.manual_seed(0)
    return (
        nn.Sequential(nn.Linear(16, 24), nn.GELU(), nn.Linear(24, 8))
        .to(torch.bfloat16)
        .eval()
    )


def _export(tmp_path, model, version):
    target = tract_target(version)
    target.check_io = False
    path = tmp_path / "model.nnef.tgz"
    export_model_to_nnef(
        model=model,
        args=(torch.randn(2, 16).to(torch.bfloat16),),
        file_path_export=path,
        inference_target=target,
        input_names=["x"],
        output_names=["y"],
    )
    with tarfile.open(path) as tar:
        tar.extractall(tmp_path / "nnef", filter="data")
    return tmp_path / "nnef"


def test_bfloat16_dtype_mappings():
    assert str_to_torch_dtype("BFloat16") == torch.bfloat16
    assert torch_dtype_to_str(torch.bfloat16) == "BFloat16"
    tensor = torch.randn(3, 5).to(torch.bfloat16)
    array = torch_to_numpy(tensor)
    assert array.dtype == ml_dtypes.bfloat16
    assert np.array_equal(
        array.view(np.int16), tensor.view(torch.int16).numpy()
    )


def test_bf16_weights_are_written_bit_exact(tmp_path):
    model = _bf16_mlp()
    folder = _export(tmp_path, model, BF16_MIN_VERSION)
    params = dict(model.named_parameters())
    dats = sorted(folder.glob("*.dat"))
    assert len(dats) == len(params)
    for dat in dats:
        with dat.open("rb") as fh:
            header = DatBinHeader.from_dat_file(fh)
            payload = fh.read()
        assert header.torch_dtype_or_custom == torch.bfloat16
        assert header.bits_per_item == 16
        param = params[dat.stem.replace("_", ".")].detach()
        assert tuple(header.dims) == tuple(param.shape)
        assert payload == param.contiguous().view(torch.int16).numpy().tobytes()
    graph = (folder / "graph.nnef").read_text()
    assert "datum_type = 'bf16'" in graph


@pytest.mark.parametrize("version", tract_versions_just_below(BF16_MIN_VERSION))
def test_bf16_rejects_tract_without_bf16(tmp_path, version):
    with pytest.raises(T2NErrorNotImplemented, match="bfloat16"):
        _export(tmp_path, _bf16_mlp(), version)


@pytest.mark.parametrize(
    "version", tract_versions_just_at_or_above(BF16_MIN_VERSION)
)
def test_bf16_accepts_tract_with_bf16(tmp_path, version):
    folder = _export(tmp_path, _bf16_mlp(), version)
    assert list(folder.glob("*.dat"))


def test_f32_export_ignores_bf16_gate(tmp_path):
    model = _bf16_mlp().float()
    target = tract_target("0.22.1")
    target.check_io = False
    export_model_to_nnef(
        model=model,
        args=(torch.randn(2, 16),),
        file_path_export=tmp_path / "model.nnef.tgz",
        inference_target=target,
        input_names=["x"],
        output_names=["y"],
    )


def _export_graph(tmp_path, model, *args):
    target = tract_target(BF16_MIN_VERSION)
    target.check_io = False
    path = tmp_path / "model.nnef.tgz"
    export_model_to_nnef(
        model=model.eval(),
        args=args,
        file_path_export=path,
        inference_target=target,
        input_names=[f"in{i}" for i in range(len(args))],
        output_names=["out"],
    )
    with tarfile.open(path) as tar:
        return tar.extractfile("graph.nnef").read().decode()


class _ScaledBy(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5, dtype=torch.bfloat16))

    def forward(self, x):
        return x * self.scale


class _CumSum(nn.Module):
    def __init__(self, dtype=None):
        super().__init__()
        self.dtype = dtype

    def forward(self, x):
        return torch.cumsum(x, dim=-1, dtype=self.dtype)


class _MixedWhere(nn.Module):
    def forward(self, x):
        return torch.where(x > 0, x.pow(2) / (x.abs() + 1), -x)


def test_bf16_scalar_constant_is_a_typed_variable(tmp_path):
    graph = _export_graph(
        tmp_path, _ScaledBy(), torch.randn(3, 4).to(torch.bfloat16)
    )
    assert "variable<scalar>(label = 'scale'" in graph


def test_bf16_cumsum_accumulates_in_f32(tmp_path):
    graph = _export_graph(
        tmp_path, _CumSum(), torch.randn(2, 9).to(torch.bfloat16)
    )
    assert "to = 'f32'" in graph
    assert "to = 'bf16'" in graph


def test_bf16_mixed_dtype_inputs_cast_to_bf16(tmp_path):
    graph = _export_graph(
        tmp_path, _MixedWhere(), torch.randn(3, 5).to(torch.bfloat16)
    )
    assert "to = 'f32'" not in graph


@pytest.mark.parametrize(
    "dtype,to", [(torch.float32, "f32"), (torch.float64, "f64")]
)
def test_bf16_cumsum_preserves_requested_dtype(tmp_path, dtype, to):
    graph = _export_graph(
        tmp_path, _CumSum(dtype), torch.randn(2, 9).to(torch.bfloat16)
    )
    assert f"to = '{to}'" in graph
    assert "to = 'bf16'" not in graph


def test_export_bf16_tensors_without_model(tmp_path):
    tensor = torch.randn(3, 5).to(torch.bfloat16).T
    export_tensors_to_nnef({"weight": tensor}, tmp_path)
    with (tmp_path / "weight.dat").open("rb") as fh:
        header = DatBinHeader.from_dat_file(fh)
        assert header.torch_dtype_or_custom == torch.bfloat16
        assert tuple(header.dims) == tuple(tensor.shape)
        assert (
            fh.read() == tensor.contiguous().view(torch.int16).numpy().tobytes()
        )


@pytest.mark.parametrize("check_io", [False, True])
def test_khronos_rejects_bf16_before_writing(tmp_path, check_io):
    path = tmp_path / "model.nnef.tgz"
    with pytest.raises(T2NErrorNotImplemented, match="Khronos.*bfloat16"):
        export_model_to_nnef(
            nn.Linear(4, 3).to(torch.bfloat16),
            (torch.randn(2, 4).to(torch.bfloat16),),
            path,
            KhronosNNEF("1.0.5", check_io=check_io),
        )
    assert not path.exists()


class _Binary(torch.nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, x, y):
        return self.op(x, y)


@pytest.mark.parametrize(
    "op",
    [
        torch.eq,
        torch.ne,
        torch.lt,
        torch.le,
        torch.gt,
        torch.ge,
        torch.maximum,
        torch.minimum,
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("scalar", [False, True])
def test_bf16_binary_promotion_matches_torch(tmp_path, op, dtype, scalar):
    x = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    y = torch.tensor(1.001 if scalar else [1.001, 2.001], dtype=dtype)
    expected_dtype = torch.result_type(x, y)
    expected = TORCH_DTYPE_TO_TRACT_STR[expected_dtype]
    graph = _export_graph(tmp_path, _Binary(op), x, y)
    casts = [
        line for line in graph.splitlines() if "= tract_core_cast(" in line
    ]
    assert casts
    assert all(f"to = '{expected}'" in line for line in casts), graph
    torch.testing.assert_close(
        op(x.to(expected_dtype), y.to(expected_dtype)), op(x, y)
    )


class _ComparePythonScalar(nn.Module):
    def forward(self, x):
        return x == 1.001


def test_bf16_comparison_keeps_python_scalar_promotion(tmp_path):
    x = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    graph = _export_graph(tmp_path, _ComparePythonScalar(), x)
    assert "to = 'f32'" not in graph
    assert "to = 'f64'" not in graph
    assert _ComparePythonScalar()(x).tolist() == [True, False]


@pytest.mark.parametrize(
    "act", [nn.PReLU(), nn.LeakyReLU(0.1), nn.Threshold(0.1, 0.0)]
)
def test_bf16_activation_with_constant_exports(tmp_path, act):
    model = nn.Sequential(nn.Linear(4, 4), act).to(torch.bfloat16)
    _export_graph(tmp_path, model, torch.randn(2, 4).to(torch.bfloat16))


class _TwoCumSums(nn.Module):
    def forward(self, x):
        return x.cumsum(0) + x.cumsum(1)


def test_bf16_cumsums_share_one_input_cast(tmp_path):
    graph = _export_graph(
        tmp_path, _TwoCumSums(), torch.randn(3, 4).to(torch.bfloat16)
    )
    defs = [line for line in graph.splitlines() if "in0_as_f32 =" in line]
    assert len(defs) == 1, graph


class _TwoComparisons(nn.Module):
    def forward(self, x, y, z):
        return (x == y) & (x < z)


def test_implicit_casts_share_one_operand_cast(tmp_path):
    graph = _export_graph(
        tmp_path,
        _TwoComparisons(),
        torch.arange(4),
        torch.rand(4),
        torch.rand(4),
    )
    defs = [line for line in graph.splitlines() if "in0_as_f32 =" in line]
    assert len(defs) == 1, graph


class _CumProd(nn.Module):
    def forward(self, x):
        return torch.cumprod(x, dim=-1)


def test_bf16_cumprod_accumulates_in_f32(tmp_path):
    graph = _export_graph(
        tmp_path, _CumProd(), torch.randn(2, 9).to(torch.bfloat16)
    )
    assert "tract_cumprod(in0_as_f32" in graph, graph
    assert "out = tract_core_cast(out_cumprod_acc, to = 'bf16')" in graph


def test_bf16_cumsum_to_f32_has_no_output_cast(tmp_path):
    graph = _export_graph(
        tmp_path,
        _CumSum(torch.float32),
        torch.randn(2, 9).to(torch.bfloat16),
    )
    assert "out = tract_core_cumsum(in0_as_f32" in graph, graph
    assert "cumsum_acc" not in graph


class _PReLUComputedWeight(nn.Module):
    def forward(self, x):
        weight = torch.tensor([0.25, 0.5, 0.1, 0.2], dtype=torch.bfloat16)
        return nn.functional.prelu(x, weight)


def test_bf16_prelu_with_computed_weight_exports(tmp_path):
    _export_graph(
        tmp_path,
        _PReLUComputedWeight(),
        torch.randn(2, 4).to(torch.bfloat16),
    )


def test_bf16_inline_literal_is_written_as_float():
    data = torch.tensor([1.5, -2.0], dtype=torch.bfloat16)
    assert _inline_literal(data) == [1.5, -2.0]


class _LogCumSumExp(nn.Module):
    def forward(self, x):
        return torch.logcumsumexp(x, dim=-1)


def test_bf16_logcumsumexp_accumulates_in_f32(tmp_path):
    graph = _export_graph(
        tmp_path, _LogCumSumExp(), torch.randn(2, 9).to(torch.bfloat16)
    )
    assert "tract_logcumsumexp(in0_as_f32" in graph, graph
    assert "out = tract_core_cast(out__lcsex_acc, to = 'bf16')" in graph


def test_bf16_cumsum_of_f32_rounds_input_to_bf16(tmp_path):
    graph = _export_graph(
        tmp_path,
        _CumSum(torch.bfloat16),
        torch.randn(2, 9),
    )
    assert "in0_as_bf16 = tract_core_cast(in0, to = 'bf16')" in graph, graph
    assert "tract_core_cumsum(in0_as_bf16_as_f32" in graph, graph


def _operand(name, dtype, shape=(2,)):
    return SimpleNamespace(name=name, dtype=dtype, shape=shape)


def test_promotion_accepts_numpy_dtype_instances():
    node = SimpleNamespace(inputs=[])
    inputs = [
        _operand("a", np.dtype("float32")),
        _operand("b", np.dtype("float64")),
    ]
    assert _promoted_operand_dtype(node, inputs) == np.float64


def test_promotion_treats_marked_tensor_as_python_scalar():
    node = SimpleNamespace(inputs=[])
    scalar = _mark_python_scalar(_operand("var_1e-05", np.float64, ()), 1e-5)
    inputs = [_operand("x", np.int64), scalar]
    assert _promoted_operand_dtype(node, inputs) == np.float32


def _export_graph_with(tmp_path, model, args, **target_attrs):
    target = tract_target(BF16_MIN_VERSION)
    target.check_io = False
    for key, value in target_attrs.items():
        setattr(target, key, value)
    path = tmp_path / "model.nnef.tgz"
    export_model_to_nnef(
        model=model.eval(),
        args=args,
        file_path_export=path,
        inference_target=target,
        input_names=[f"in{i}" for i in range(len(args))],
        output_names=["out"],
    )
    with tarfile.open(path) as tar:
        return tar.extractfile("graph.nnef").read().decode()


class _Sdpa(nn.Module):
    def forward(self, q, k, v):
        return nn.functional.scaled_dot_product_attention(q, k, v)


def _qkv():
    return tuple(torch.randn(1, 2, 5, 4).to(torch.bfloat16) for _ in range(3))


_skip_without_sdpa = pytest.mark.skipif(
    torch_version() < "2.0.0",
    reason="F.scaled_dot_product_attention needs torch >= 2.0",
)


@_skip_without_sdpa
def test_bf16_reified_sdpa_keeps_bf16_datum_type(tmp_path):
    graph = _export_graph_with(
        tmp_path, _Sdpa(), _qkv(), reify_sdpa_operator=True
    )
    assert "datum_type = 'bf16'" in graph.split("tract_transformers_sdpa")[1]


@_skip_without_sdpa
def test_bf16_reified_sdpa_upcasts_inputs_to_f32(tmp_path):
    graph = _export_graph_with(
        tmp_path,
        _Sdpa(),
        _qkv(),
        reify_sdpa_operator=True,
        force_attention_inner_in_f32=True,
        upcast_reified_sdpa_inputs_to_f32=True,
    )
    sdpa = graph.split("tract_transformers_sdpa")[1].split(";")[0]
    assert "datum_type = 'f32'" in sdpa, graph
    assert "to = 'bf16'" in graph


@pytest.mark.parametrize(
    "module",
    [nn.LayerNorm(3), nn.GroupNorm(2, 8), nn.BatchNorm1d(8)],
    ids=["layer_norm", "group_norm", "batch_norm"],
)
def test_bf16_norm_in_f32(tmp_path, module):
    graph = _export_graph_with(
        tmp_path,
        module.to(torch.bfloat16),
        (torch.randn(2, 8, 3).to(torch.bfloat16),),
        force_norm_in_f32=True,
    )
    assert "to = 'f32'" in graph, graph
    assert "to = 'bf16'" in graph, graph
    assert "to = 'f16'" not in graph


def test_bf16_conv_accumulates_in_f32(tmp_path):
    graph = _export_graph_with(
        tmp_path,
        nn.Conv1d(4, 6, 3).to(torch.bfloat16),
        (torch.randn(1, 4, 9).to(torch.bfloat16),),
        force_linear_accumulation_in_f32=True,
    )
    assert "to = 'f32'" in graph, graph
    assert "to = 'bf16'" in graph, graph


@pytest.mark.parametrize("version", tract_versions_just_below(BF16_MIN_VERSION))
def test_export_bf16_tensors_rejects_old_tract(tmp_path, version):
    with pytest.raises(T2NErrorNotImplemented, match="bfloat16"):
        export_tensors_to_nnef(
            {"weight": torch.randn(3).to(torch.bfloat16)},
            tmp_path,
            inference_target=tract_target(version),
        )
    assert not list(tmp_path.glob("*.dat"))


def test_export_bf16_tensors_rejects_khronos(tmp_path):
    with pytest.raises(T2NErrorNotImplemented, match="bfloat16"):
        export_tensors_to_nnef(
            {"weight": torch.randn(3).to(torch.bfloat16)},
            tmp_path,
            inference_target=KhronosNNEF("1.0.5"),
        )


def test_export_bf16_tensors_accepts_new_tract(tmp_path):
    export_tensors_to_nnef(
        {"weight": torch.randn(3).to(torch.bfloat16)},
        tmp_path,
        inference_target=tract_target(BF16_MIN_VERSION),
    )
    assert (tmp_path / "weight.dat").exists()


def test_export_bf16_quantized_tensor_accepts_old_tract(tmp_path):
    q_weight = fp_to_tract_q4_0_with_min_max_calibration(
        torch.rand(2, 32).to(torch.bfloat16)
    )
    assert q_weight.dtype == torch.bfloat16
    export_tensors_to_nnef(
        {"weight": q_weight},
        tmp_path,
        inference_target=tract_target("0.23.10"),
    )
    assert (tmp_path / "weight.dat").exists()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_decomposed_attention_qk_handles_half_precision(dtype):
    node = SimpleNamespace(
        outputs=[SimpleNamespace(export_name="l0_selfAttn_matmul0")]
    )
    q = SimpleNamespace(dtype=dtype, rank=4)
    k = SimpleNamespace(dtype=dtype, rank=4)
    assert _decomposed_attention_qk_expr(node, q, k) == "bcij,bcjk->bcik"


def test_promotion_rejects_unset_dtype():
    node = SimpleNamespace(
        inputs=[], outputs=[SimpleNamespace(export_name="out")]
    )
    inputs = [_operand("a", None), _operand("b", np.float32)]
    with pytest.raises(T2NErrorConsistency, match="unset or unknown"):
        _promoted_operand_dtype(node, inputs)


def test_number_read_from_tensor_is_not_a_python_scalar():
    from nnef_tools.model import Graph

    g, name_to_tensor = Graph(), {}
    _prevent_raw_number_with_e_notation(
        g, name_to_tensor, 1e-05, python_number=False
    )
    assert not hasattr(name_to_tensor["var_1e_05_t_f64"], PYTHON_SCALAR_ATTR)
    _prevent_raw_number_with_e_notation(g, name_to_tensor, 2e-05)
    assert getattr(name_to_tensor["var_2e_05"], PYTHON_SCALAR_ATTR) == 2e-05


def test_dtype_cast_never_redefines_a_tensor_name():
    from nnef_tools.model import Graph
    from nnef_tools.model import Tensor as NTensor

    from torch_to_nnef.op.helper import OpHelper
    from torch_to_nnef.torch_graph import TensorVariable

    g, name_to_tensor = Graph(), {}
    x = NTensor(g, "x", dtype=np.int64, shape=(2,))
    name_to_tensor["x"] = x
    # an unrelated tensor already owns the default cast name
    name_to_tensor["x_as_f32"] = NTensor(
        g, "x_as_f32", dtype=np.float32, shape=(2,)
    )
    node = SimpleNamespace(
        outputs=[
            TensorVariable(
                name="out", data=None, shape=[2], dtype=torch.float32
            )
        ]
    )
    helper = OpHelper(g, node, name_to_tensor, None, tract_target("0.23.11"))
    first = helper.emit_dtype_cast(node, x, "f32")
    assert first.name == "x_as_f32_1"
    assert first.dtype == np.float32
    # the same cast is reused rather than emitted again
    assert helper.emit_dtype_cast(node, x, "f32") is first


class _EagerAttention(nn.Module):
    def forward(self, q, k):
        return torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / 2.0, -1)


class _WithSelfAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _EagerAttention()

    def forward(self, q, k):
        return self.self_attn(q, k)


@pytest.mark.parametrize(
    "dtype,to",
    [
        pytest.param(
            torch.float16,
            "f16",
            marks=pytest.mark.skipif(
                torch_version() < "2.2.0",
                reason="no f16 CPU bmm before torch 2.2",
            ),
        ),
        (torch.bfloat16, "bf16"),
    ],
)
def test_eager_attention_qk_keeps_f32_logits(tmp_path, dtype, to):
    target = tract_target(BF16_MIN_VERSION)
    target.check_io = False
    target.force_attention_inner_in_f32 = True
    path = tmp_path / "model.nnef.tgz"
    export_model_to_nnef(
        model=_WithSelfAttn().eval(),
        args=tuple(torch.randn(1, 2, 5, 4).to(dtype) for _ in range(2)),
        file_path_export=path,
        inference_target=target,
        input_names=["q", "k"],
        output_names=["out"],
        nnef_variable_naming_scheme="natural_verbose_camel",
    )
    with tarfile.open(path) as tar:
        graph = tar.extractfile("graph.nnef").read().decode()
    # f32 logits on purpose: half precision ones overflow before softmax
    assert "acc = 'f32', output = 'f32'" in graph, graph
    # left uncast on purpose: tract keeps the scale and softmax in f32
    assert "tract_core_cast(selfAttn_matmul0" not in graph, graph
    assert f"datum_type = '{to}'" in graph


def test_debug_bundle_weight_check_reads_bf16_dat(tmp_path):
    from torch_to_nnef.inference_target.tract import all_close_map_weights

    tensor = torch.randn(3, 5).to(torch.bfloat16)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    export_tensors_to_nnef({"w": tensor}, tmp_path / "a")
    export_tensors_to_nnef({"w": tensor}, tmp_path / "b")
    all_close_map_weights({tmp_path / "a" / "w.dat": tmp_path / "b" / "w.dat"})


def test_promotion_treats_unknown_shape_as_dimensional():
    node = SimpleNamespace(
        inputs=[], outputs=[SimpleNamespace(export_name="out")]
    )
    inputs = [
        _operand("a", np.int64, None),
        _operand("b", np.float32, ()),
    ]
    # a 0-dim float tensor does not promote a dimensional int tensor
    # beyond the default float dtype
    assert _promoted_operand_dtype(node, inputs) == np.float32


def test_tensor_read_number_does_not_share_the_scalar_constant():
    from nnef_tools.model import Graph

    g, name_to_tensor = Graph(), {}
    _prevent_raw_number_with_e_notation(g, name_to_tensor, 1e-05)
    _prevent_raw_number_with_e_notation(
        g, name_to_tensor, 1e-05, python_number=False
    )
    assert hasattr(name_to_tensor["var_1e_05"], PYTHON_SCALAR_ATTR)
    assert not hasattr(name_to_tensor["var_1e_05_t_f64"], PYTHON_SCALAR_ATTR)


@pytest.mark.parametrize(
    "array",
    [np.arange(4, dtype=np.int64), np.array([True, False]), np.ones(3)],
    ids=["int64", "bool", "f64"],
)
def test_debug_bundle_weight_check_reads_standard_dat(tmp_path, array):
    import nnef

    from torch_to_nnef.inference_target.tract import all_close_map_weights

    for name in ("a.dat", "b.dat"):
        with (tmp_path / name).open("wb") as fh:
            nnef.write_tensor(fh, array)
    all_close_map_weights({tmp_path / "a.dat": tmp_path / "b.dat"})


def test_bf16_constant_operand_is_not_an_untyped_literal(tmp_path):
    graph = _export_graph(
        tmp_path, nn.PReLU(4).to(torch.bfloat16), torch.randn(2, 4).bfloat16()
    )
    prelu = [line for line in graph.splitlines() if "prelu(" in line][0]
    assert "[" not in prelu.split("prelu(")[1], graph


def test_bf16_norm_downcast_is_named_after_its_dtype(tmp_path):
    class _Norm(nn.Module):
        def forward(self, x):
            return torch.norm(x, p=2, dim=1)

    graph = _export_graph_with(
        tmp_path,
        _Norm(),
        (torch.randn(2, 4).to(torch.bfloat16),),
        force_norm_in_f32=True,
    )
    assert "_downcast_bf16" in graph, graph
    assert "_downcast_f16" not in graph


def test_export_bf16_tensors_without_target_warns(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        export_tensors_to_nnef(
            {"weight": torch.randn(3).to(torch.bfloat16)}, tmp_path
        )
    assert "tract >=" in caplog.text
    # through the library logger, so `set_lib_log_level` controls it
    assert any(r.name.startswith("torch_to_nnef") for r in caplog.records)
    assert (tmp_path / "weight.dat").exists()


def test_export_offloaded_quantized_bf16_tensor_accepts_old_tract(tmp_path):
    from torch_to_nnef.tensor.offload import OffloadedTensor

    q_weight = fp_to_tract_q4_0_with_min_max_calibration(
        torch.rand(2, 32).to(torch.bfloat16)
    )
    offloaded = OffloadedTensor.from_original_tensor(
        q_weight, "weight", offload_dir=tmp_path
    )
    assert offloaded.dtype == torch.bfloat16
    from torch_to_nnef.nnef_io.tensor_export import (
        _check_bf16_tensors_supported,
    )

    _check_bf16_tensors_supported(
        {"weight": offloaded}, tract_target("0.23.10")
    )


def test_debug_bundle_weight_check_reads_quantized_dat(tmp_path):
    from torch_to_nnef.inference_target.tract import all_close_map_weights

    q_weight = fp_to_tract_q4_0_with_min_max_calibration(torch.rand(2, 32))
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        export_tensors_to_nnef({"w": q_weight}, tmp_path / sub)
    all_close_map_weights({tmp_path / "a" / "w.dat": tmp_path / "b" / "w.dat"})


def test_chained_max_guess_follows_torch_promotion():
    from torch_to_nnef.op.helper import _guess_out_dtype_and_shape_n_elm_math
    from torch_to_nnef.torch_graph import TensorVariable

    dim = TensorVariable(name="d", data=None, shape=[], dtype=torch.int64)
    vec = TensorVariable(name="v", data=None, shape=[3], dtype=torch.float32)
    dtype, shape = _guess_out_dtype_and_shape_n_elm_math([dim, vec], {})
    assert dtype == torch.float32
    assert shape == [3]


def test_tensor_read_number_keeps_its_dtype():
    from nnef_tools.model import Graph

    g, name_to_tensor = Graph(), {}
    _prevent_raw_number_with_e_notation(
        g,
        name_to_tensor,
        1e-05,
        python_number=False,
        torch_dtype=torch.float32,
    )
    assert name_to_tensor["var_1e_05_t_f32"].dtype == np.float32


def test_dtype_cast_passes_unknown_tract_dtype_through():
    from nnef_tools.model import Graph
    from nnef_tools.model import Tensor as NTensor

    from torch_to_nnef.op.helper import OpHelper
    from torch_to_nnef.torch_graph import TensorVariable

    g = Graph()
    x = NTensor(g, "x", dtype=np.int64, shape=(2,))
    node = SimpleNamespace(
        outputs=[
            TensorVariable(name="out", data=None, shape=[2], dtype=torch.int64)
        ]
    )
    helper = OpHelper(g, node, {"x": x}, None, tract_target("0.23.11"))
    out = helper.emit_dtype_cast(node, x, "TDim")
    assert out.producer.attribs["to"] == "TDim"


def test_same_value_tensor_constants_keep_their_dtype():
    from nnef_tools.model import Graph

    g, name_to_tensor = Graph(), {}
    value = 7.62939453125e-06  # 2**-17: exact in f32, f16 and bf16
    for dtype in (torch.float32, torch.bfloat16):
        _prevent_raw_number_with_e_notation(
            g, name_to_tensor, value, python_number=False, torch_dtype=dtype
        )
    assert name_to_tensor["var_7_62939453125e_06_t_f32"].dtype == np.float32
    assert (
        name_to_tensor["var_7_62939453125e_06_t_bf16"].dtype
        == ml_dtypes.bfloat16
    )


def test_auxiliary_max_promotes_its_own_operands():
    from nnef_tools.model import Graph
    from nnef_tools.model import Tensor as NTensor

    from torch_to_nnef.op.helper import OpHelper
    from torch_to_nnef.torch_graph import TensorVariable

    g = Graph()
    a = NTensor(g, "a", dtype=np.int32, shape=(2,))
    b = NTensor(g, "b", dtype=np.int64, shape=(2,))
    # the node output is f32, but this `max` is an auxiliary step
    node = SimpleNamespace(
        inputs=[],
        outputs=[
            TensorVariable(
                name="out", data=None, shape=[2], dtype=torch.float32
            )
        ],
    )
    helper = OpHelper(g, node, {"a": a, "b": b}, None, tract_target("0.23.11"))
    out = helper.add_single_output_op_from_nnef_tensors(
        node, "max", inputs=[a, b], output_tensor_name_suffix="aux"
    )
    assert [_.dtype for _ in out.producer.inputs] == [np.int64, np.int64]


def test_norm_downcast_falls_back_to_input_dtype():
    from torch_to_nnef.op.aten.norm import _downcast_dtype_str

    node = SimpleNamespace(outputs=[SimpleNamespace(dtype=None)])
    assert (
        _downcast_dtype_str(node, SimpleNamespace(dtype=torch.float16)) == "f16"
    )


def test_chained_guess_promotes_more_than_two_operands():
    from torch_to_nnef.op.helper import _promoted_data_nodes_dtype
    from torch_to_nnef.torch_graph import TensorVariable

    nodes = [
        TensorVariable(name=n, data=None, shape=[3], dtype=dt)
        for n, dt in [
            ("a", torch.int32),
            ("b", torch.int64),
            ("c", torch.float16),
        ]
    ]
    assert _promoted_data_nodes_dtype(nodes) == torch.float16


def test_untagged_cast_is_reused():
    from nnef_tools.model import Graph
    from nnef_tools.model import Tensor as NTensor

    from torch_to_nnef.op.helper import OpHelper
    from torch_to_nnef.torch_graph import TensorVariable

    g = Graph()
    x = NTensor(g, "x", dtype=np.int64, shape=(2,))
    node = SimpleNamespace(
        outputs=[
            TensorVariable(name="out", data=None, shape=[2], dtype=torch.int64)
        ]
    )
    helper = OpHelper(g, node, {"x": x}, None, tract_target("0.23.11"))
    first = helper.emit_dtype_cast(node, x, "TDim")
    assert helper.emit_dtype_cast(node, x, "TDim") is first


@pytest.mark.parametrize(
    "operands,expected",
    [
        ([([3], torch.float16), ([], torch.float32)], torch.float16),
        ([([3], torch.int32), ([], torch.int64)], torch.int32),
        ([([3], torch.int64), ([], torch.float16), 2.5], torch.float16),
        ([([], torch.int64), 2.5], torch.float32),
        ([([3], torch.quint8)], torch.quint8),
    ],
)
def test_chained_guess_keeps_tensor_priority(operands, expected):
    from torch_to_nnef.op.helper import _promoted_data_nodes_dtype
    from torch_to_nnef.torch_graph import PythonConstant, TensorVariable

    nodes = [
        PythonConstant(name=f"s{i}", data=op)
        if isinstance(op, float)
        else TensorVariable(name=f"t{i}", data=None, shape=op[0], dtype=op[1])
        for i, op in enumerate(operands)
    ]
    assert _promoted_data_nodes_dtype(nodes) == expected
