"""Tests for MoE FFN export to tract_moe_ffn operator."""

import functools
import re
import tarfile
import tempfile
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from torch_to_nnef import export_model_to_nnef
from torch_to_nnef.compress import DEFAULT_COMPRESSION
from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.inference_target.tract import TractCli
from torch_to_nnef.nnef_io.tensor import DatBinHeader
from torch_to_nnef.op.custom_extractors import MoEFFN
from torch_to_nnef.op.custom_extractors.moe import (
    MOE_FFN_MIN_TRACT_VERSION,
    MOE_FFN_NEMOTRON_H_MIN_TRACT_VERSION,
    MoEFFNExtractor,
    _convert_moe_to_nnef,
    _get_adapter,
    _GraniteMoEAdapter,
    _MixtralAdapter,
    _quantized_expert_spill,
    _QwenMoEAdapter,
)
from torch_to_nnef.tensor.offload import OffloadedTensor
from torch_to_nnef.tensor.opaque import OpaqueTensorRef
from torch_to_nnef.tensor.quant import (
    QTensor,
    fp_to_tract_q4_0_with_min_max_calibration,
)

from .utils import (
    TRACT_INFERENCES_TO_TESTS_APPROX,
    check_model_io_test,
    skipif_limited_offload_support,
    skipif_unsupported_qtensor,
)


class MoEFFNWrapper(nn.Module):
    def __init__(self, num_experts, d_model, d_hidden, k=2, activation="silu"):
        super().__init__()
        self.moe = MoEFFN(
            num_experts=num_experts,
            d_model=d_model,
            d_hidden=d_hidden,
            k=k,
            activation=activation,
        )

    def forward(self, x):
        return self.moe(x)


class MoEFFNWithBiasWrapper(nn.Module):
    def __init__(self, num_experts, d_model, d_hidden, k=2):
        super().__init__()
        self.moe = MoEFFN(
            num_experts=num_experts,
            d_model=d_model,
            d_hidden=d_hidden,
            k=k,
            bias=True,
        )

    def forward(self, x):
        return self.moe(x)


def _skip_if_unsupported(inference_target):
    if not isinstance(inference_target, TractNNEF):
        pytest.skip("MoE export requires a tract inference target")
    if inference_target.version < MOE_FFN_MIN_TRACT_VERSION:
        pytest.skip(
            f"tract_moe_ffn requires tract >= {MOE_FFN_MIN_TRACT_VERSION}"
        )


@pytest.fixture
def export_only_target(monkeypatch):
    """Exercise emission/version checks without downloading future releases."""
    monkeypatch.setattr(
        TractCli,
        "download",
        lambda version: SimpleNamespace(
            version=version, tract_path=Path("unused-export-only-tract")
        ),
    )
    return lambda version=MOE_FFN_MIN_TRACT_VERSION: TractNNEF(
        version, check_io=False
    )


@pytest.mark.parametrize("version", ["0.22.1", "0.23.8", "0.23.9-pre"])
def test_moe_rejects_unsupported_target(version, export_only_target, tmp_path):
    """Even export without IO checking must not emit an unsupported op."""
    artifact = tmp_path / "unsupported.nnef.tgz"
    with pytest.raises(
        T2NErrorNotImplemented, match="requires tract >= 0.23.9"
    ):
        export_model_to_nnef(
            MoEFFNWrapper(4, 16, 32).eval(),
            (torch.randn(3, 16),),
            artifact,
            export_only_target(version),
        )
    assert not artifact.exists()


@pytest.mark.parametrize("version", ["0.23.9", "0.23.10", "0.24.0"])
def test_moe_emits_for_supported_target(version, export_only_target, tmp_path):
    artifact = export_model_to_nnef(
        MoEFFNWrapper(4, 16, 32).eval(),
        (torch.randn(3, 16),),
        tmp_path / "supported.nnef.tgz",
        export_only_target(version),
    )
    assert "= tract_moe_ffn(" in _read_graph_from_archive(artifact)


def _init_moe_weights(module, seed=0):
    """Initialize a freshly built MoE block.

    transformers MoE experts allocate weights with `torch.empty` (uninitialized
    garbage) and rely on the model's `_init_weights`. A standalone block skips
    that, so we seed small finite values to get a meaningful reference.
    """
    torch.manual_seed(seed)
    with torch.no_grad():
        # Small finite values for every parameter, including biases, so the
        # bias paths are exercised numerically rather than left at zero.
        for p in module.parameters():
            nn.init.normal_(p, std=0.02)


def _read_graph_from_archive(path):
    with tarfile.open(path, "r:*") as tf:
        for member in tf.getmembers():
            if member.name.endswith("graph.nnef"):
                return tf.extractfile(member).read().decode("utf-8")
    raise AssertionError("graph.nnef not found in NNEF archive")


def _moe_expert_weight_members(archive):
    """Find original parameter labels and generated split-weight labels."""
    return [
        (match[1], member)
        for member in archive.getmembers()
        if (match := re.search(r"[._](w[123])\.dat$", member.name))
    ]


def _assert_moe_expert_weights_q40(
    inference_target,
    path,
    expected_count,
    expected_shapes=None,
):
    """Check split expert tensors were exported as tract Q40 values."""
    if not isinstance(inference_target, TractNNEF):
        return
    expected_dtype = (
        DatBinHeader.TractCustomTypes.Q40
        if inference_target.version >= "0.21.11"
        else DatBinHeader.TractCustomTypes.Q40_LEGACY
    )
    with tempfile.TemporaryDirectory() as td, tarfile.open(path, "r:*") as tf:
        members = _moe_expert_weight_members(tf)
        assert len(members) == expected_count, [m.name for _, m in members]
        for name, member in members:
            tf.extract(member, td)
            header = DatBinHeader.from_dat(Path(td) / member.name)
            assert header.torch_dtype_or_custom == expected_dtype
            if expected_shapes is not None:
                assert header.dims == expected_shapes[name]


def _assert_moe_expert_weight_shapes(
    inference_target,
    path,
    expected_count,
    expected_shapes,
):
    """Check split expert tensor shapes independently of their storage dtype."""
    if not isinstance(inference_target, TractNNEF):
        return
    with tempfile.TemporaryDirectory() as td, tarfile.open(path, "r:*") as tf:
        members = _moe_expert_weight_members(tf)
        assert len(members) == expected_count, [m.name for _, m in members]
        for name, member in members:
            tf.extract(member, td)
            header = DatBinHeader.from_dat(Path(td) / member.name)
            assert header.dims == expected_shapes[name]


def _assert_graph_contains(inference_target, path, fragment):
    if not isinstance(inference_target, TractNNEF):
        return
    graph = _read_graph_from_archive(path)
    assert fragment in graph


def _assert_graph_not_contains(inference_target, path, fragment):
    if not isinstance(inference_target, TractNNEF):
        return
    graph = _read_graph_from_archive(path)
    assert fragment not in graph


def _opaque_ref(tensor, tmp_path, name):
    offloaded = OffloadedTensor.from_original_tensor(
        tensor,
        name,
        offload_dir=tmp_path,
    )
    return OpaqueTensorRef(
        torch.empty(tuple(tensor.shape), dtype=tensor.dtype, device="meta"),
        offloaded,
    )


def _offload_moe_params(moe, offload_dir):
    for prefix, module in moe.named_modules():
        for name, param in list(module.named_parameters(recurse=False)):
            weight = OffloadedTensor.from_original_tensor(
                param.detach(),
                f"{prefix}.{name}" if prefix else name,
                offload_dir=offload_dir,
            )
            setattr(module, name, nn.Parameter(weight, requires_grad=False))


@skipif_limited_offload_support
@pytest.mark.parametrize(
    "env, offloaded, expected",
    [
        (None, False, (False, False)),
        (None, True, (True, True)),
        ("1", False, (True, False)),
        ("1", True, (True, True)),
        ("0", True, (False, False)),
    ],
)
def test_quantized_expert_spill_policy(
    monkeypatch, tmp_path, env, offloaded, expected
):
    if env is None:
        monkeypatch.delenv("T2N_OFFLOAD_QUANTIZED_EXPERTS", raising=False)
    else:
        monkeypatch.setenv("T2N_OFFLOAD_QUANTIZED_EXPERTS", env)
    moe = MoEFFN(num_experts=4, d_model=32, d_hidden=64)
    if offloaded:
        _offload_moe_params(moe, tmp_path)
    spill, spill_dir = _quantized_expert_spill(moe)
    # Spilled next to the offloaded weights, else in the default directory.
    assert (spill, spill_dir == tmp_path) == expected
    if not expected[1]:
        assert spill_dir is None


@skipif_unsupported_qtensor
@skipif_limited_offload_support
def test_offloaded_moe_spills_quantized_experts(
    monkeypatch, export_only_target, tmp_path
):
    monkeypatch.delenv("T2N_OFFLOAD_QUANTIZED_EXPERTS", raising=False)
    offload_dir = tmp_path / "offload"
    offload_dir.mkdir()
    model = MoEFFNWrapper(num_experts=4, d_model=32, d_hidden=64, k=2).eval()
    _init_moe_weights(model)
    _offload_moe_params(model.moe, offload_dir)
    model.moe._t2n_quantize_moe_experts_q40 = True
    spilled = []
    original = OffloadedTensor.from_original_tensor.__func__

    def spy(cls, tensor, name, offload_dir=None, **kwargs):
        spilled.append((name, offload_dir))
        return original(cls, tensor, name, offload_dir=offload_dir, **kwargs)

    monkeypatch.setattr(
        OffloadedTensor, "from_original_tensor", classmethod(spy)
    )
    target = export_only_target()
    path = tmp_path / "spilled.nnef.tgz"
    with torch.no_grad():
        export_model_to_nnef(model, (torch.randn(8, 32),), path, target)
    assert sorted(name.rsplit("_", 1)[-1] for name, _ in spilled) == [
        "w1",
        "w2",
    ]
    assert all(directory == offload_dir for _, directory in spilled)
    _assert_moe_expert_weights_q40(target, path, expected_count=2)


@skipif_limited_offload_support
def test_granite_adapter_materializes_opaque_expert_views(tmp_path):
    """Granite packed expert views must not remain meta tensors."""
    input_weight = torch.arange(2 * 6 * 4, dtype=torch.float32).reshape(2, 6, 4)
    output_weight = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(
        2, 4, 3
    )
    router_weight = torch.arange(2 * 4, dtype=torch.float32).reshape(2, 4)
    moe = SimpleNamespace(
        input_linear=SimpleNamespace(
            weight=_opaque_ref(input_weight, tmp_path, "input_linear")
        ),
        output_linear=SimpleNamespace(
            weight=_opaque_ref(output_weight, tmp_path, "output_linear")
        ),
        router=SimpleNamespace(
            layer=SimpleNamespace(
                weight=_opaque_ref(router_weight, tmp_path, "router")
            ),
            top_k=2,
        ),
    )

    adapter = _GraniteMoEAdapter()

    w1 = adapter.expert_w1(moe)
    w2 = adapter.expert_w2(moe)
    w3 = adapter.expert_w3(moe)

    assert w1.device.type != "meta"
    assert w2.device.type != "meta"
    assert w3.device.type != "meta"
    assert torch.equal(w1, input_weight[:, :3, :].transpose(-1, -2))
    assert torch.equal(w2, output_weight.transpose(-1, -2))
    assert torch.equal(w3, input_weight[:, 3:, :].transpose(-1, -2))


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_basic(inference_target):
    """Export MoEFFN with 4 experts, top-2."""
    _skip_if_unsupported(inference_target)
    model = MoEFFNWrapper(num_experts=4, d_model=16, d_hidden=32, k=2)
    model.eval()
    check_model_io_test(
        model=model,
        test_input=(torch.randn(8, 16),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=inference_target,
    )


@skipif_unsupported_qtensor
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_split_experts_q40(inference_target):
    """Export MoEFFN with split expert tensors quantized to tract Q40."""
    _skip_if_unsupported(inference_target)
    export_target = deepcopy(inference_target)
    export_target.check_io = False
    model = MoEFFNWrapper(num_experts=4, d_model=32, d_hidden=64, k=2)
    model.moe._t2n_quantize_moe_experts_q40 = True
    model.eval()
    check_model_io_test(
        model=model,
        test_input=(torch.randn(8, 32),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=export_target,
        callback_post_export=partial(
            _assert_moe_expert_weights_q40,
            expected_count=2,
        ),
    )


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_split_experts_linear_layout(inference_target):
    """Export MoE experts in native linear-filter layout."""
    _skip_if_unsupported(inference_target)
    model = MoEFFNWrapper(num_experts=4, d_model=32, d_hidden=64, k=2)
    model.moe._t2n_moe_expert_layout = "linear"
    model.eval()

    def _assert_linear_layout(inference_target, path):
        _assert_graph_contains(
            inference_target,
            path,
            "expert_layout = 'linear'",
        )
        _assert_moe_expert_weight_shapes(
            inference_target,
            path,
            expected_count=2,
            expected_shapes={
                "w1": [4, 64, 32],
                "w2": [4, 32, 64],
            },
        )

    check_model_io_test(
        model=model,
        test_input=(torch.randn(8, 32),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=inference_target,
        callback_post_export=_assert_linear_layout,
    )


@skipif_unsupported_qtensor
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_q40_keeps_unaligned_experts_in_float(inference_target):
    """An expert whose last axis is not a multiple of 32 stays in float.

    Q4_0 blocks run along the last axis and would straddle rows.
    """
    _skip_if_unsupported(inference_target)
    export_target = deepcopy(inference_target)
    export_target.check_io = False
    model = MoEFFNWrapper(num_experts=4, d_model=32, d_hidden=48, k=2)
    model.moe._t2n_quantize_moe_experts_q40 = True
    model.moe._t2n_moe_expert_layout = "linear"
    model.eval()

    def _assert_mixed(inference_target, path):
        dtypes = {}
        with (
            tempfile.TemporaryDirectory() as td,
            tarfile.open(path, "r:*") as tf,
        ):
            for name, member in _moe_expert_weight_members(tf):
                tf.extract(member, td)
                header = DatBinHeader.from_dat(Path(td) / member.name)
                dtypes[name] = header.torch_dtype_or_custom
        assert dtypes["w1"] == DatBinHeader.TractCustomTypes.Q40, dtypes
        assert dtypes["w2"] == torch.float32, dtypes

    check_model_io_test(
        model=model,
        test_input=(torch.randn(8, 32),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=export_target,
        callback_post_export=_assert_mixed,
    )


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_accepts_tract_moe_ffn_layout_alias(inference_target):
    """Reloaded checkpoints may label canonical expert tensors by target op."""
    _skip_if_unsupported(inference_target)
    model = MoEFFNWrapper(num_experts=4, d_model=32, d_hidden=64, k=2)
    model.moe._t2n_moe_expert_layout = "tract_moe_ffn"
    model.eval()

    def _assert_canonical_layout(inference_target, path):
        _assert_graph_not_contains(
            inference_target,
            path,
            "expert_layout = 'linear'",
        )
        _assert_moe_expert_weight_shapes(
            inference_target,
            path,
            expected_count=2,
            expected_shapes={
                "w1": [4, 32, 64],
                "w2": [4, 64, 32],
            },
        )

    check_model_io_test(
        model=model,
        test_input=(torch.randn(8, 32),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=inference_target,
        callback_post_export=_assert_canonical_layout,
    )


@skipif_unsupported_qtensor
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_split_experts_q40_linear_layout(inference_target):
    """Export Q40 experts after independently selecting linear layout."""
    _skip_if_unsupported(inference_target)
    export_target = deepcopy(inference_target)
    export_target.check_io = False
    model = MoEFFNWrapper(num_experts=4, d_model=32, d_hidden=64, k=2)
    model.moe._t2n_quantize_moe_experts_q40 = True
    model.moe._t2n_moe_expert_layout = "linear"
    model.eval()

    def _assert_linear_q40(inference_target, path):
        _assert_graph_contains(
            inference_target,
            path,
            "expert_layout = 'linear'",
        )
        _assert_moe_expert_weights_q40(
            inference_target,
            path,
            expected_count=2,
            expected_shapes={
                "w1": [4, 64, 32],
                "w2": [4, 32, 64],
            },
        )

    check_model_io_test(
        model=model,
        test_input=(torch.randn(8, 32),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=export_target,
        callback_post_export=_assert_linear_q40,
    )


@skipif_unsupported_qtensor
def test_moe_recipe_preserves_router_and_tied_weights():
    model = nn.Module()
    # Register the tied owner first to exercise exclusion before visiting MoE.
    model.tied = nn.Linear(32, 4, bias=False)
    model.moe = MoEFFN(4, 32, 64)
    model.tied.weight = model.moe.gate.weight
    # An unrelated layer called gate must still be quantized.
    model.gate = nn.Linear(32, 32, bias=False)
    model.embedding = nn.Embedding(32, 32)
    router_weight = model.moe.gate.weight.detach().clone()

    DEFAULT_COMPRESSION["min_max_q4_0_with_embeddings_and_experts"](model)

    assert model.tied.weight is model.moe.gate.weight
    assert not isinstance(model.moe.gate.weight, QTensor)
    torch.testing.assert_close(
        model.moe.gate.weight, router_weight, rtol=0, atol=0
    )
    assert isinstance(model.gate.weight, QTensor)
    assert isinstance(model.embedding.weight, QTensor)


@skipif_unsupported_qtensor
def test_moe_recipe_preserves_qwen_routers():
    qwen = pytest.importorskip(
        "transformers.models.qwen2_moe.modeling_qwen2_moe"
    )
    config = qwen.Qwen2MoeConfig(
        hidden_size=32,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=64,
        num_experts=4,
        num_experts_per_tok=2,
    )
    model = qwen.Qwen2MoeSparseMoeBlock(config)
    _init_moe_weights(model)
    routers = (model.gate, model.shared_expert_gate)
    weights = [router.weight.detach().clone() for router in routers]

    DEFAULT_COMPRESSION["min_max_q4_0_with_embeddings_and_experts"](model)

    for router, weight in zip(routers, weights, strict=True):
        assert not isinstance(router.weight, QTensor)
        torch.testing.assert_close(router.weight, weight, rtol=0, atol=0)
    assert isinstance(model.shared_expert.gate_proj.weight, QTensor)


@skipif_unsupported_qtensor
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_q4_0_with_embeddings_and_experts_recipe(inference_target):
    """The registry recipe exports Q40 experts in the linear layout."""
    _skip_if_unsupported(inference_target)
    export_target = deepcopy(inference_target)
    export_target.check_io = False
    model = MoEFFNWrapper(num_experts=4, d_model=32, d_hidden=64, k=2)
    router_weight = model.moe.gate.weight.detach().clone()
    model = DEFAULT_COMPRESSION["min_max_q4_0_with_embeddings_and_experts"](
        model
    )
    assert not isinstance(model.moe.gate.weight, QTensor)
    torch.testing.assert_close(
        model.moe.gate.weight, router_weight, rtol=0, atol=0
    )
    model.eval()

    def _assert_linear_q40(inference_target, path):
        _assert_graph_contains(
            inference_target,
            path,
            "expert_layout = 'linear'",
        )
        _assert_moe_expert_weights_q40(
            inference_target,
            path,
            expected_count=2,
            expected_shapes={
                "w1": [4, 64, 32],
                "w2": [4, 32, 64],
            },
        )

        with (
            tempfile.TemporaryDirectory() as td,
            tarfile.open(path, "r:*") as tf,
        ):
            router_headers = []
            for member in tf.getmembers():
                if not member.name.endswith(".dat"):
                    continue
                tf.extract(member, td)
                header = DatBinHeader.from_dat(Path(td) / member.name)
                if header.dims == [4, 32]:
                    router_headers.append(header)
            assert len(router_headers) == 1
            assert router_headers[0].torch_dtype_or_custom == torch.float32

    check_model_io_test(
        model=model,
        test_input=(torch.randn(8, 32),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=export_target,
        callback_post_export=_assert_linear_q40,
    )


@skipif_unsupported_qtensor
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_q4_0_experts_recipe_quantizes_experts_only(inference_target):
    """Only the experts go Q4_0: router, linear and embedding stay float."""
    _skip_if_unsupported(inference_target)
    export_target = deepcopy(inference_target)
    export_target.check_io = False

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(16, 32)
            self.moe = MoEFFN(4, 32, 64, k=2)
            self.proj = nn.Linear(32, 32)

        def forward(self, ids):
            return self.proj(self.moe(self.embedding(ids)))

    model = Model().eval()
    _init_moe_weights(model)
    float_weights = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not name.startswith(("moe.w", "moe.b"))
    }
    model = DEFAULT_COMPRESSION["min_max_q4_0_experts"](model)
    for name, weight in float_weights.items():
        param = model.get_parameter(name)
        assert not isinstance(param, QTensor), name
        torch.testing.assert_close(param, weight, rtol=0, atol=0)

    def _assert_experts_only_q40(inference_target, path):
        _assert_graph_contains(
            inference_target, path, "expert_layout = 'linear'"
        )
        _assert_moe_expert_weights_q40(inference_target, path, expected_count=2)
        with (
            tempfile.TemporaryDirectory() as td,
            tarfile.open(path, "r:*") as tf,
        ):
            members = [m for m in tf.getmembers() if m.name.endswith(".dat")]
            for member in members:
                tf.extract(member, td)
            q40 = [
                member.name
                for member in members
                if DatBinHeader.from_dat(
                    Path(td) / member.name
                ).torch_dtype_or_custom
                in (
                    DatBinHeader.TractCustomTypes.Q40,
                    DatBinHeader.TractCustomTypes.Q40_LEGACY,
                )
            ]
            assert len(q40) == 2, q40

    check_model_io_test(
        model=model,
        test_input=(torch.randint(0, 16, (8,)),),
        input_names=["ids"],
        output_names=["output"],
        inference_target=export_target,
        callback_post_export=_assert_experts_only_q40,
    )


@skipif_unsupported_qtensor
@pytest.mark.parametrize(
    "entry",
    ["min_max_q4_0_experts", "min_max_q4_0_with_embeddings_and_experts"],
)
@pytest.mark.parametrize("skip", ["block", "parent", "router"])
def test_q4_0_experts_recipes_skip_fused_blocks(entry, skip):
    model = nn.Module()
    model.inner = nn.Module()
    model.inner.moe = MoEFFN(4, 32, 64)
    model.other = MoEFFN(4, 32, 64)
    skipped = {
        "block": model.inner.moe,
        "parent": model.inner,
        "router": model.inner.moe.gate,
    }[skip]
    DEFAULT_COMPRESSION[entry](model, modules_to_skip=(skipped,))
    marked = getattr(model.inner.moe, "_t2n_quantize_moe_experts_q40", False)
    # a router alone does not hold the routed experts
    assert marked is (skip == "router")
    assert model.other._t2n_quantize_moe_experts_q40 is True


@skipif_unsupported_qtensor
@pytest.mark.parametrize(
    "entry",
    ["min_max_q4_0_experts", "min_max_q4_0_with_embeddings_and_experts"],
)
def test_q4_0_experts_recipes_skip_transformers_experts_module(entry):
    qwen3 = pytest.importorskip(
        "transformers.models.qwen3_moe.modeling_qwen3_moe"
    )
    config = qwen3.Qwen3MoeConfig(
        hidden_size=32,
        moe_intermediate_size=64,
        num_experts=4,
        num_experts_per_tok=2,
    )
    skipped, kept = (qwen3.Qwen3MoeSparseMoeBlock(config) for _ in range(2))
    model = nn.ModuleDict({"skipped": skipped, "kept": kept})
    DEFAULT_COMPRESSION[entry](model, modules_to_skip=(skipped.experts,))
    # the routed experts live in the `experts` child, not in the block
    assert not getattr(skipped, "_t2n_quantize_moe_experts_q40", False)
    assert kept._t2n_quantize_moe_experts_q40 is True


def test_q4_0_experts_recipe_warns_when_every_block_is_skipped(caplog):
    model = MoEFFN(4, 32, 64)
    DEFAULT_COMPRESSION["min_max_q4_0_experts"](model, modules_to_skip=(model,))
    assert not getattr(model, "_t2n_quantize_moe_experts_q40", False)
    assert "no MoE experts" in caplog.text


def test_q4_0_experts_recipe_leaves_models_without_experts(caplog):
    model = nn.Linear(32, 32)
    weight = model.weight.detach().clone()
    assert DEFAULT_COMPRESSION["min_max_q4_0_experts"](model) is model
    assert not isinstance(model.weight, QTensor)
    torch.testing.assert_close(model.weight, weight, rtol=0, atol=0)
    assert "no MoE experts" in caplog.text


@skipif_unsupported_qtensor
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_custom_q40_quantizer(inference_target):
    """Allow callers to provide a calibrated Q40 quantizer for MoE experts."""
    _skip_if_unsupported(inference_target)
    export_target = deepcopy(inference_target)
    export_target.check_io = False
    calls = []

    def quantizer(tensor, marker):
        calls.append((tuple(tensor.shape), marker, tensor.is_contiguous()))
        return fp_to_tract_q4_0_with_min_max_calibration(tensor)

    model = MoEFFNWrapper(num_experts=4, d_model=32, d_hidden=64, k=2)
    model.moe._t2n_quantize_moe_experts_q40 = True
    model.moe._t2n_moe_expert_layout = "linear"
    model.moe._t2n_quantize_moe_experts_q40_quantizer = quantizer
    model.moe._t2n_quantize_moe_experts_q40_kwargs = {"marker": "calibrated"}
    model.eval()

    check_model_io_test(
        model=model,
        test_input=(torch.randn(8, 32),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=export_target,
    )

    assert calls == [
        ((4, 64, 32), "calibrated", True),
        ((4, 32, 64), "calibrated", True),
    ]


def _graph_text(archive: Path) -> str:
    with tarfile.open(archive) as tar:
        member = tar.extractfile("graph.nnef")
        assert member is not None
        return member.read().decode()


@pytest.mark.parametrize("bias_name", ["b1", "b2", "both"])
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_with_bias_without_w3(bias_name, inference_target):
    """Expert biases of an ungated MoE are passed to tract by name."""
    _skip_if_unsupported(inference_target)
    model = MoEFFNWithBiasWrapper(num_experts=4, d_model=16, d_hidden=32, k=2)
    model.eval()
    labels = []
    with torch.no_grad():
        for name, label in (("b1", "w1_bias"), ("b2", "w2_bias")):
            if bias_name in (name, "both"):
                getattr(model.moe, name).normal_(std=0.5)
                labels.append(label)
            else:
                setattr(model.moe, name, None)

    def check_named_biases(_inference_target, path):
        graph = _graph_text(path)
        for label in labels:
            assert re.search(rf"tract_moe_ffn\(.*\b{label} = ", graph), graph

    check_model_io_test(
        model=model,
        test_input=(torch.randn(8, 16),),
        inference_target=inference_target,
        callback_post_export=check_named_biases,
    )


@pytest.mark.parametrize("adapter_cls", [_MixtralAdapter, _QwenMoEAdapter])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("activation", [nn.SiLU, nn.GELU, nn.ReLU])
def test_routed_expert_activation(adapter_cls, legacy, activation):
    """Validate every legacy expert as well as the fused activation."""
    expert = nn.Module()
    expert.act_fn = activation()
    experts = expert
    if legacy:
        first = nn.Module()
        first.act_fn = nn.SiLU()
        experts = nn.ModuleList([first, expert])
    module = SimpleNamespace(experts=experts)
    adapter = adapter_cls()
    if activation is nn.SiLU:
        assert adapter.activation(module) == "swiglu"
    else:
        with pytest.raises(
            T2NErrorNotImplemented, match="routed expert activation"
        ):
            adapter.activation(module)


@pytest.mark.parametrize("activation", [nn.SiLU, nn.GELU])
def test_granite_routed_activation(activation):
    module = SimpleNamespace(input_linear=object(), activation=activation())
    if activation is nn.SiLU:
        assert _GraniteMoEAdapter().activation(module) == "swiglu"
    else:
        with pytest.raises(
            T2NErrorNotImplemented, match="routed expert activation"
        ):
            _GraniteMoEAdapter().activation(module)


@pytest.mark.parametrize("hidden_act", ["silu", "gelu"])
def test_mixtral_configured_activation(hidden_act, export_only_target):
    """Reject configured GELU before emitting a SwiGLU operator."""
    mixtral = pytest.importorskip(
        "transformers.models.mixtral.modeling_mixtral"
    )
    config = mixtral.MixtralConfig(
        hidden_size=16,
        intermediate_size=32,
        num_local_experts=2,
        num_experts_per_tok=1,
        hidden_act=hidden_act,
    )
    module = mixtral.MixtralSparseMoeBlock(config)
    if hidden_act == "silu":
        assert _get_adapter(module).activation(module) == "swiglu"
    else:
        with pytest.raises(
            T2NErrorNotImplemented, match="routed expert activation"
        ):
            _convert_moe_to_nnef(
                None,
                SimpleNamespace(op_ref=module),
                {},
                export_only_target(),
            )


@pytest.mark.parametrize("activation", ["silu", "gelu", "relu"])
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_activations(inference_target, activation):
    """Export MoEFFN with different activations."""
    _skip_if_unsupported(inference_target)
    model = MoEFFNWrapper(
        num_experts=4, d_model=16, d_hidden=32, k=1, activation=activation
    )
    model.eval()
    check_model_io_test(
        model=model,
        test_input=(torch.randn(8, 16),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=inference_target,
    )


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_top1(inference_target):
    """Export MoEFFN with top-1 routing."""
    _skip_if_unsupported(inference_target)
    model = MoEFFNWrapper(num_experts=8, d_model=32, d_hidden=64, k=1)
    model.eval()
    check_model_io_test(
        model=model,
        test_input=(torch.randn(16, 32),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=inference_target,
    )


class _GptOssMoEWrapper(nn.Module):
    """Wrap a single GptOssMLP block, returning only routed hidden states.

    gpt-oss exercises the op's extra features: a router bias, fused
    interleaved gate/up projections with biases, and the clamped SwiGLU
    activation (alpha / limit / (up + 1)).
    """

    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp

    def forward(self, x):
        # GptOssMLP returns (hidden_states, router_scores); router_scores is
        # discarded at inference, mirroring transformers' decoder layer.
        return self.mlp(x)[0]


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_gpt_oss(inference_target):
    """Export a tiny gpt-oss MoE block (biases + clamped SwiGLU)."""
    _skip_if_unsupported(inference_target)
    gpt_oss = pytest.importorskip(
        "transformers.models.gpt_oss.modeling_gpt_oss",
        reason="transformers too old for gpt-oss",
    )
    if not hasattr(gpt_oss, "GptOssMLP"):
        pytest.skip("this transformers version has no GptOssMLP")

    cfg = gpt_oss.GptOssConfig(
        hidden_size=16,
        intermediate_size=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=32,
    )
    mlp = gpt_oss.GptOssMLP(cfg)
    _init_moe_weights(mlp)
    model = _GptOssMoEWrapper(mlp.eval()).eval()
    # GptOssMLP expects a 3D [batch, seq, hidden] input.
    check_model_io_test(
        model=model,
        test_input=(torch.randn(1, 6, 16),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=inference_target,
    )


class _BlockWrapper(nn.Module):
    """Wrap a transformers MoE block returning a single hidden-state tensor."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        out = self.block(x)
        # Older blocks return (hidden_states, router_logits); keep hidden only.
        return out[0] if isinstance(out, tuple) else out


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_qwen3(inference_target):
    """Export a tiny Qwen3 MoE block (concatenated gate/up, plain SwiGLU)."""
    _skip_if_unsupported(inference_target)
    qwen3 = pytest.importorskip(
        "transformers.models.qwen3_moe.modeling_qwen3_moe",
        reason="transformers too old for qwen3-moe",
    )
    cfg = qwen3.Qwen3MoeConfig(
        hidden_size=24,
        moe_intermediate_size=8,
        num_experts=4,
        num_experts_per_tok=2,
        hidden_act="silu",
        # real Qwen3-MoE checkpoints renormalize the top-k gates
        norm_topk_prob=True,
    )
    block = qwen3.Qwen3MoeSparseMoeBlock(cfg)
    _init_moe_weights(block)
    model = _BlockWrapper(block.eval()).eval()
    # The block expects a 3D [batch, seq, hidden] input.
    check_model_io_test(
        model=model,
        test_input=(torch.randn(1, 5, 24),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=inference_target,
    )


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_mixtral(inference_target):
    """Export a tiny Mixtral MoE block (the canonical fused MoE)."""
    _skip_if_unsupported(inference_target)
    mixtral = pytest.importorskip(
        "transformers.models.mixtral.modeling_mixtral",
        reason="transformers too old for mixtral",
    )
    cfg = mixtral.MixtralConfig(
        hidden_size=16,
        intermediate_size=32,
        num_local_experts=4,
        num_experts_per_tok=2,
    )
    block = mixtral.MixtralSparseMoeBlock(cfg)
    _init_moe_weights(block)
    model = _BlockWrapper(block.eval()).eval()
    check_model_io_test(
        model=model,
        test_input=(torch.randn(1, 5, 16),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=inference_target,
    )


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_olmoe(inference_target):
    """Export a tiny OLMoE block (Qwen-like fused experts, no shared expert)."""
    _skip_if_unsupported(inference_target)
    olmoe = pytest.importorskip(
        "transformers.models.olmoe.modeling_olmoe",
        reason="transformers too old for olmoe",
    )
    cfg = olmoe.OlmoeConfig(
        hidden_size=16,
        intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        # OLMoE-1B-7B ships with norm_topk_prob=False -> "softmax_all" gating.
        norm_topk_prob=False,
    )
    block = olmoe.OlmoeSparseMoeBlock(cfg)
    _init_moe_weights(block)
    model = _BlockWrapper(block.eval()).eval()
    check_model_io_test(
        model=model,
        test_input=(torch.randn(1, 5, 16),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=inference_target,
    )


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_qwen2_shared_expert(inference_target):
    """Export a tiny Qwen2 MoE block with its always-on shared expert."""
    _skip_if_unsupported(inference_target)
    qwen2 = pytest.importorskip(
        "transformers.models.qwen2_moe.modeling_qwen2_moe",
        reason="transformers too old for qwen2-moe",
    )
    cfg = qwen2.Qwen2MoeConfig(
        hidden_size=16,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=True,
    )
    block = qwen2.Qwen2MoeSparseMoeBlock(cfg)
    _init_moe_weights(block)
    model = _BlockWrapper(block.eval()).eval()
    check_model_io_test(
        model=model,
        test_input=(torch.randn(1, 5, 16),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=inference_target,
    )


def _nemotron_h_block(seed=0):
    nemotron_h = pytest.importorskip(
        "transformers.models.nemotron_h.modeling_nemotron_h",
        reason="transformers too old for nemotron_h",
    )
    cfg = nemotron_h.NemotronHConfig(
        hidden_size=32,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=48,
        n_routed_experts=8,
        num_experts_per_tok=3,
        routed_scaling_factor=2.5,
    )
    block = nemotron_h.NemotronHMoE(cfg)
    _init_moe_weights(block, seed=seed)
    with torch.no_grad():
        # large enough to change which experts are picked
        block.gate.e_score_correction_bias.normal_(std=0.3)
    return block.eval()


def test_nemotron_h_adapter_matches_block():
    """Adapter tensors under tract_moe_ffn semantics reproduce the HF block."""
    block = _nemotron_h_block()
    adapter = _get_adapter(block)
    assert adapter.gate(block) == "sigmoid_norm"
    assert adapter.activation(block) == "relu2"
    assert not adapter.has_w3(block)
    wg, bias = adapter.gate_weight(block), adapter.gate_bias(block)
    w1, w2 = adapter.expert_w1(block), adapter.expert_w2(block)
    shared = adapter.shared_expert(block)
    k = adapter.top_k(block)
    x = torch.randn(7, 32)
    with torch.no_grad():
        expected = block(x)
        sig = (x @ wg.T).sigmoid()
        pick = (sig + bias).topk(k, dim=-1).indices
        weights = sig.gather(1, pick)
        weights = weights / weights.sum(-1, keepdim=True)
        routed = torch.zeros_like(x)
        for t in range(x.shape[0]):
            for j, e in enumerate(pick[t].tolist()):
                h = torch.relu(x[t] @ w1[e]) ** 2
                routed[t] += weights[t, j] * (h @ w2[e])
        up = torch.relu(x @ shared["up_proj"].T) ** 2
        shared_out = up @ shared["down_proj"].T
    torch.testing.assert_close(routed + shared_out, expected)


def test_nemotron_h_moe_emission(export_only_target, tmp_path, monkeypatch):
    from torch_to_nnef.torch_graph import ir_module_tracer

    # check_trace would add eager runs of the block.
    monkeypatch.setattr(ir_module_tracer, "CHECK_TRACE", False)
    block = _nemotron_h_block()
    forward = type(block).forward

    calls = []

    # Keep the declared single-tensor interface the capture relies on.
    def trace_only(self, x) -> torch.Tensor:
        calls.append(torch.jit.is_tracing())
        return forward(self, x)

    monkeypatch.setattr(type(block), "forward", trace_only)
    path = tmp_path / "nemotron_h.nnef.tgz"
    export_model_to_nnef(
        _BlockWrapper(block),
        (torch.randn(1, 5, 32),),
        path,
        export_only_target(MOE_FFN_NEMOTRON_H_MIN_TRACT_VERSION),
    )
    # Only the reference forward runs the real block.
    assert calls == [False]
    graph = _graph_text(path)
    moe = re.search(r"tract_moe_ffn\(.*\);", graph)
    assert moe, graph
    assert "gate = 'sigmoid_norm'" in moe.group(0)
    assert "activation = 'relu2'" in moe.group(0)
    assert "wg_bias = " in moe.group(0)
    assert "sqr(" in graph


def test_nemotron_h_moe_rejects_older_tract(export_only_target, tmp_path):
    with pytest.raises(T2NErrorNotImplemented, match="requires tract >= "):
        export_model_to_nnef(
            _BlockWrapper(_nemotron_h_block()),
            (torch.randn(1, 5, 32),),
            tmp_path / "nemotron_h.nnef.tgz",
            export_only_target("0.23.10"),
        )


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_ffn_nemotron_h(inference_target):
    if inference_target.version < MOE_FFN_NEMOTRON_H_MIN_TRACT_VERSION:
        pytest.skip(
            "sigmoid_norm and relu2 require tract >= "
            f"{MOE_FFN_NEMOTRON_H_MIN_TRACT_VERSION}"
        )
    check_model_io_test(
        model=_BlockWrapper(_nemotron_h_block()),
        test_input=(torch.randn(1, 5, 32),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=inference_target,
    )


def _traced_boundary(fn, *args):
    graph = torch.jit.trace(fn, args, check_trace=False).graph
    return SimpleNamespace(tracer=SimpleNamespace(torch_graph=graph))


def test_moe_outputs_bind_routed_hidden_first():

    x = torch.randn(1, 5, 16)
    # The routed output is found by type, not by boundary position.
    graph = _traced_boundary(lambda h: (h[0, :, :4] * 2, h + 1), x)
    boundary, python = MoEFFNExtractor()._infer_outputs(graph, None, (x,))
    assert [out.shape for out in boundary] == [[5, 4], [1, 5, 16]]
    assert python == [boundary[1], boundary[0]]


# Two outputs share the hidden type, one needs trace values, or the only
# output kept by JIT is not the routed one.
@pytest.mark.parametrize(
    "outputs",
    [
        lambda h: (h * 2, h + 1),
        lambda h: (h + 1, h.argmax(-1)),
        lambda h: h[:, :4] * 2,
    ],
    ids=["ambiguous", "integer", "router_only"],
)
def test_moe_outputs_fall_back_to_eager(monkeypatch, outputs):
    from torch_to_nnef.op.custom_extractors.base import ModuleInfoExtractor

    sentinel = object()
    monkeypatch.setattr(
        ModuleInfoExtractor, "_infer_outputs", lambda *_: sentinel
    )
    x = torch.randn(5, 16)
    graph = _traced_boundary(outputs, x)
    assert MoEFFNExtractor()._infer_outputs(graph, None, (x,)) is sentinel


def test_skipped_shape_replay_still_realises_untyped_outputs():
    from torch_to_nnef.torch_graph import TensorVariable
    from torch_to_nnef.torch_graph.ir_op import TorchOp

    class Routed(nn.Module):
        def forward(self, x):
            return x + 1, x.argmax(-1)

    x = torch.randn(5, 16)
    hidden = TensorVariable(
        name="hidden", shape=[5, 16], dtype=x.dtype, data=None
    )
    index = TensorVariable(
        name="index", shape=[5], dtype=torch.int64, data=None
    )
    op = TorchOp(
        kind="wired_custom::Routed",
        inputs=[TensorVariable(name="x", shape=[5, 16], dtype=x.dtype, data=x)],
        outputs=[hidden, index],
        op_ref=Routed(),
        call_name="Routed",
        skip_shape_replay=True,
        module_path="",
        scope="",
    )
    # Integer indices need trace values, so the replay still runs.
    assert not index.tracable
    assert op.realise_output_type_and_size()
    assert index.tracable


def test_moe_substitution_only_during_nnef_trace(monkeypatch):
    from torch_to_nnef.torch_graph import ir_module_tracer

    model = MoEFFNWrapper(4, 8, 16).eval()
    x = torch.randn(5, 8)
    expected = model(x)
    traced = torch.jit.trace(model, (x,), check_trace=False)
    torch.testing.assert_close(traced(x), expected)
    monkeypatch.setattr(ir_module_tracer, "CHECK_TRACE", True)
    with MoEFFNExtractor.capture_for_nnef(model):
        traced = torch.jit.trace(model, (x,), check_trace=False)
    torch.testing.assert_close(traced(x), expected)
    monkeypatch.setattr(ir_module_tracer, "CHECK_TRACE", False)
    with MoEFFNExtractor.capture_for_nnef(model):
        torch.testing.assert_close(model(x), expected)
        traced = torch.jit.trace(model, (x,), check_trace=False)
    assert "prim::PythonOp" in [n.kind() for n in traced.moe.graph.nodes()]
    assert "forward" not in vars(model.moe)


class _SharedCalls(MoEFFNWrapper):
    def forward(self, x):
        # The second call is inlined by JIT, even on a registered child.
        return self.moe(x) + self.moe.forward(x=x)


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_inline_and_normal_call_match_module(inference_target, monkeypatch):
    from torch_to_nnef.torch_graph import ir_module_tracer

    _skip_if_unsupported(inference_target)
    monkeypatch.setattr(ir_module_tracer, "CHECK_TRACE", False)
    check_model_io_test(
        model=_SharedCalls(4, 8, 16).eval(),
        test_input=(torch.randn(5, 8),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=inference_target,
    )


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_transposed_input_allows_flat_view(inference_target):
    _skip_if_unsupported(inference_target)

    class Model(MoEFFNWrapper):
        def forward(self, x):
            return self.moe(x.t()).view(-1)

    check_model_io_test(
        model=Model(4, 8, 16).eval(),
        test_input=(torch.randn(8, 5),),
        inference_target=inference_target,
    )


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
@pytest.mark.parametrize("inline", [False, True])
def test_moe_instance_override(inference_target, inline):
    _skip_if_unsupported(inference_target)

    class Model(MoEFFNWrapper):
        def forward(self, x):
            return self.moe.forward(x) if inline else self.moe(x)

    def custom_forward(x) -> torch.Tensor:
        return x + 2.0

    model = Model(4, 8, 16).eval()
    model.moe.forward = custom_forward
    check_model_io_test(
        model=model,
        test_input=(torch.randn(5, 8),),
        inference_target=inference_target,
    )
    assert model.moe.forward is custom_forward


class _CountingHook:
    """Accelerate-style hook: pass-through, counting the calls it wraps."""

    def __init__(self):
        self.calls = 0

    def pre_forward(self, module, *args, **kwargs):
        self.calls += 1
        return args, kwargs

    def post_forward(self, module, output):
        return output


def _add_accelerate_style_hook(module, hook):
    """Mirror accelerate's `add_hook_to_module` instance wiring."""
    old_forward = module.forward
    module._old_forward = old_forward
    module._hf_hook = hook

    def new_forward(module, *args, **kwargs):
        args, kwargs = module._hf_hook.pre_forward(module, *args, **kwargs)
        output = module._old_forward(*args, **kwargs)
        return module._hf_hook.post_forward(module, output)

    module.forward = functools.update_wrapper(
        partial(new_forward, module), old_forward
    )


@pytest.mark.parametrize("inline", [False, True])
def test_moe_behind_accelerate_hook_is_extracted(
    export_only_target, tmp_path, inline
):
    class Model(MoEFFNWrapper):
        def forward(self, x):
            return self.moe.forward(x) if inline else self.moe(x)

    model = Model(4, 8, 16).eval()
    hook = _CountingHook()
    _add_accelerate_style_hook(model.moe, hook)
    hooked_forward = model.moe.forward
    old_forward = model.moe._old_forward
    path = tmp_path / "hooked.nnef.tgz"
    export_model_to_nnef(
        model, (torch.randn(5, 8),), path, export_only_target()
    )
    # The hook keeps the class math: extract it, still through the hook.
    assert _graph_text(path).count("tract_moe_ffn(") == 1
    assert hook.calls > 0
    assert model.moe.forward is hooked_forward
    assert model.moe._old_forward is old_forward


def test_moe_after_hook_removal_is_extracted(export_only_target, tmp_path):
    model = MoEFFNWrapper(4, 8, 16).eval()
    _add_accelerate_style_hook(model.moe, _CountingHook())
    # Mirror accelerate's `remove_hook_from_module`: the bound class
    # forward stays on the instance.
    model.moe.forward = model.moe._old_forward
    del model.moe._hf_hook
    del model.moe._old_forward
    path = tmp_path / "unhooked.nnef.tgz"
    export_model_to_nnef(
        model, (torch.randn(5, 8),), path, export_only_target()
    )
    assert _graph_text(path).count("tract_moe_ffn(") == 1
    assert "forward" in vars(model.moe)


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_behind_accelerate_hook_matches_eager(inference_target):
    _skip_if_unsupported(inference_target)
    model = MoEFFNWrapper(4, 8, 16).eval()
    _add_accelerate_style_hook(model.moe, _CountingHook())
    check_model_io_test(
        model=model,
        test_input=(torch.randn(5, 8),),
        inference_target=inference_target,
    )


def test_unrelated_python_op_is_rejected(export_only_target, tmp_path):
    # Matching the JIT name alone would misidentify this unrelated op.
    class _MoETrace(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x + 1

    class Model(nn.Module):
        def forward(self, x):
            return _MoETrace.apply(x)

    with pytest.raises(T2NErrorNotImplemented, match="Unsupported PythonOp"):
        export_model_to_nnef(
            Model().eval(),
            (torch.randn(5, 8),),
            tmp_path / "unknown.nnef.tgz",
            export_only_target(),
        )


class _DeadCall(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.proj = nn.Linear(8, 8)

    def forward(self, x):
        _ = self.inner(x)
        return self.proj(x)


@pytest.mark.parametrize("nested", [False, True])
def test_dead_moe_call_is_dropped(export_only_target, tmp_path, nested):
    inner = MoEFFNWrapper(4, 8, 16)
    model = _DeadCall(_DeadCall(inner) if nested else inner).eval()
    path = tmp_path / "dead.nnef.tgz"
    export_model_to_nnef(
        model, (torch.randn(5, 8),), path, export_only_target()
    )
    assert "tract_moe_ffn(" not in _graph_text(path)


def test_live_call_of_module_under_dead_parent_is_extracted(
    export_only_target, tmp_path
):
    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.dead = MoEFFNWrapper(4, 8, 16)
            self._alias = [self.dead.moe]

        def forward(self, x):
            _ = self.dead(x)
            return self._alias[0](x)

    path = tmp_path / "alias.nnef.tgz"
    export_model_to_nnef(
        Root().eval(), (torch.randn(5, 8),), path, export_only_target()
    )
    assert _graph_text(path).count("tract_moe_ffn(") == 1


def test_moe_capture_restores_forward_on_failure(monkeypatch):
    from torch_to_nnef.torch_graph import ir_module_tracer

    monkeypatch.setattr(ir_module_tracer, "CHECK_TRACE", False)
    model = MoEFFNWrapper(4, 8, 16)
    original = model.moe.forward
    capture = MoEFFNExtractor.capture_for_nnef(model)
    with pytest.raises(RuntimeError, match="trace failed"), capture:
        assert "forward" in vars(model.moe)
        raise RuntimeError("trace failed")
    assert "forward" not in vars(model.moe)
    assert model.moe.forward == original


def test_other_thread_keeps_real_moe_forward(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from torch_to_nnef.torch_graph import ir_module_tracer

    monkeypatch.setattr(ir_module_tracer, "CHECK_TRACE", False)
    model = MoEFFNWrapper(4, 8, 16).eval()
    x = torch.randn(5, 8)
    expected = model(x)
    with ThreadPoolExecutor(1) as pool, MoEFFNExtractor.capture_for_nnef(model):
        traced = pool.submit(
            torch.jit.trace, model, (x,), check_trace=False
        ).result()
    torch.testing.assert_close(traced(x), expected)


def test_concurrent_moe_captures_restore_forward(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from torch_to_nnef.torch_graph import ir_module_tracer

    monkeypatch.setattr(ir_module_tracer, "CHECK_TRACE", False)
    model = MoEFFNWrapper(4, 8, 16).eval()
    first_in, second_in, first_out = (threading.Event() for _ in range(3))

    # Without the lock the second capture patches over the first, the first
    # unwinds first, and the second then restores the first's wrapper. With
    # it, the second capture only starts once the first has unwound, so the
    # bounded waits just time out instead of deadlocking.
    def first():
        with MoEFFNExtractor.capture_for_nnef(model):
            first_in.set()
            second_in.wait(timeout=0.5)
        first_out.set()

    def second():
        first_in.wait(timeout=10)
        with MoEFFNExtractor.capture_for_nnef(model):
            second_in.set()
            first_out.wait(timeout=0.5)

    with ThreadPoolExecutor(2) as pool:
        for future in [pool.submit(first), pool.submit(second)]:
            future.result()
    assert "forward" not in vars(model.moe)
    x = torch.randn(5, 8)
    with MoEFFNExtractor.capture_for_nnef(model):
        traced = torch.jit.trace(model, (x,), check_trace=False)
    assert "prim::PythonOp" in [n.kind() for n in traced.moe.graph.nodes()]


def test_moe_capture_skips_blocks_declaring_non_tensor(monkeypatch):
    import typing as T

    from torch_to_nnef.torch_graph import ir_module_tracer

    monkeypatch.setattr(ir_module_tracer, "CHECK_TRACE", False)
    forward = MoEFFN.forward

    def untyped_forward(self, x):
        return forward(self, x)

    def tuple_forward(self, x) -> T.Tuple[torch.Tensor, torch.Tensor]:
        return forward(self, x)

    model = MoEFFNWrapper(4, 8, 16).eval()
    with MoEFFNExtractor.capture_for_nnef(model):
        assert "forward" in vars(model.moe)
    # An unannotated forward is trusted, as `_HIDDEN_ONLY` is verified.
    monkeypatch.setattr(MoEFFN, "forward", untyped_forward)
    with MoEFFNExtractor.capture_for_nnef(model):
        assert "forward" in vars(model.moe)
    # A release returning (hidden, router_logits) keeps its real trace.
    monkeypatch.setattr(MoEFFN, "forward", tuple_forward)
    with MoEFFNExtractor.capture_for_nnef(model):
        assert "forward" not in vars(model.moe)


class _InlineMoE(nn.Module):
    def __init__(self, moe):
        super().__init__()
        self.moe = moe

    def forward(self, x):
        return self.moe.forward(x) * 2


class _SharedMoE(nn.Module):
    """One MoE under two parents, called inline there and directly here."""

    def __init__(self):
        super().__init__()
        moe = MoEFFN(num_experts=4, d_model=8, d_hidden=16)
        self.a = _InlineMoE(moe)
        self.b = _InlineMoE(moe)
        self.c = moe

    def forward(self, x):
        return self.a(x) + self.b(x + 1) + self.c(x - 1)


@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_moe_shared_by_parents_and_called_inline(inference_target):
    _skip_if_unsupported(inference_target)
    check_model_io_test(
        model=_SharedMoE().eval(),
        test_input=(torch.randn(5, 8),),
        input_names=["tokens"],
        output_names=["output"],
        inference_target=inference_target,
    )
