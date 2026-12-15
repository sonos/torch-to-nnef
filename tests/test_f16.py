import re
import tarfile
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from tests.utils import (
    TRACT_INFERENCES_TO_TESTS_APPROX,
    TestSuiteInferenceExactnessBuilder,
    check_model_io_test,
)
from tests.wrapper import TensorFnPrimitive, TernaryPrimitive
from torch_to_nnef.utils import torch_version

FORCE_F32_INFERENCES = deepcopy(TRACT_INFERENCES_TO_TESTS_APPROX)
for inf in FORCE_F32_INFERENCES:
    inf.force_attention_inner_in_f32 = True
    inf.force_norm_in_f32 = True

attn_test_suite = TestSuiteInferenceExactnessBuilder(
    FORCE_F32_INFERENCES + TRACT_INFERENCES_TO_TESTS_APPROX
)


def set_inference_supper(inference_target):
    new_inference_target = deepcopy(inference_target)
    new_inference_target.check_io = False
    return new_inference_target


if torch_version() >= "2.2.0":  # half support for
    attn_test_suite.add(
        # q, k, v
        (
            torch.arange(12).reshape(1, 3, 4).half(),
            torch.arange(12).reshape(1, 3, 4).half(),
            torch.arange(12).reshape(1, 3, 4).half(),
        ),
        TernaryPrimitive(op=F.scaled_dot_product_attention),
    )

bn_test_suite = TestSuiteInferenceExactnessBuilder(
    FORCE_F32_INFERENCES + TRACT_INFERENCES_TO_TESTS_APPROX
)
bn_test_suite.add(
    (torch.arange(12).reshape(1, 3, 4).half()),
    nn.BatchNorm1d(3),
)
bn_test_suite.add(
    (torch.arange(12).reshape(1, 3, 4).half()),
    TensorFnPrimitive("norm", kwargs=dict(p=2, dim=1, keepdim=True)),
)
gn = nn.GroupNorm(num_groups=3, num_channels=6, eps=0.0)
gn.requires_grad_ = False
gn.eval()
bn_test_suite.add(
    torch.arange(12).reshape(1, 6, 2).half(),
    gn,
)


class LayerNorm1P(nn.Module):
    """NeMo-style LayerNorm whose weight is computed in the graph."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(8) * 0.1)
        self.bias = nn.Parameter(torch.randn(8))

    def forward(self, x):
        return F.layer_norm(x, (8,), self.weight + 1, self.bias, 1e-5)


try:
    from torch.nn.utils import weight_norm as wn

    bn_test_suite.add(
        torch.rand(1, 1, 5, 5).half(),
        wn(
            nn.Conv2d(
                in_channels=1,
                out_channels=1,
                kernel_size=3,
                padding=1,
                bias=False,
            ).half(),
            dim=2,
        ),
        inference_modifier=set_inference_supper,
    )
except ImportError as exp:
    print("not yet weight_norm import:", exp)


def _read_graph_nnef_from_archive(path: Path) -> str:
    with tarfile.open(path, "r:*") as tf:
        member = None
        for m in tf.getmembers():
            if m.name.endswith("graph.nnef"):
                member = m
                break
        if member is None:
            raise AssertionError("graph.nnef not found in exported archive")
        f = tf.extractfile(member)
        assert f is not None
        return f.read().decode("utf-8")


def check_contains_f32_upcast_attn(inference_target, path):
    assert path.exists()
    graph_content = _read_graph_nnef_from_archive(path)
    if inference_target.reify_sdpa_operator:
        assert "tract_transformers_sdpa(" in graph_content
        if inference_target.force_attention_inner_in_f32:
            assert "acc_datum_type = 'f32'" in graph_content
            assert "datum_type = 'f32'" in graph_content
            assert "to = 'f32'" in graph_content
            assert "to = 'f16'" in graph_content
    elif inference_target.force_attention_inner_in_f32:
        assert (
            "fragment scaled_dot_product_attention_3d_f16_df32("
            in graph_content
        )
    else:
        assert "fragment scaled_dot_product_attention_3d_f16(" in graph_content


def check_contains_f32_accum_sdpa_without_input_upcast(inference_target, path):
    assert path.exists()
    graph_content = _read_graph_nnef_from_archive(path)
    assert "tract_transformers_sdpa(" in graph_content
    assert "acc_datum_type = 'f32'" in graph_content
    assert "datum_type = 'f16'" in graph_content
    assert "sdpa_q_f32" not in graph_content
    assert "sdpa_k_f32" not in graph_content
    assert "sdpa_v_f32" not in graph_content


@pytest.mark.skipif(
    condition=torch_version() < "2.2.0",
    reason="torch older than 2.2.0 lack too much half operator support on CPU",
)
def test_reified_sdpa_can_keep_f16_inputs_with_f32_accum():
    targets = [
        deepcopy(inf)
        for inf in TRACT_INFERENCES_TO_TESTS_APPROX
        if inf.version >= "0.22.0"
    ]
    if not targets:
        pytest.skip("No tract target with reified SDPA support")

    inference_target = targets[0]
    inference_target.check_io = False
    inference_target.force_attention_inner_in_f32 = True
    inference_target.reify_sdpa_operator = True
    inference_target.upcast_reified_sdpa_inputs_to_f32 = False

    check_model_io_test(
        model=TernaryPrimitive(op=F.scaled_dot_product_attention),
        test_input=(
            torch.arange(12).reshape(1, 3, 4).half(),
            torch.arange(12).reshape(1, 3, 4).half(),
            torch.arange(12).reshape(1, 3, 4).half(),
        ),
        inference_target=inference_target,
        callback_post_export=check_contains_f32_accum_sdpa_without_input_upcast,
    )


@pytest.mark.parametrize(
    "id,test_input,model,inference_target",
    attn_test_suite.test_samples,
    ids=attn_test_suite.ids,
)
def test_upcast_f32_attn(id, test_input, model, inference_target):
    """Test simple models."""
    check_model_io_test(
        model=model,
        test_input=test_input,
        inference_target=inference_target,
        callback_post_export=check_contains_f32_upcast_attn,
    )


def check_contains_f32_upcast_norm(inference_target, path):
    assert path.exists()
    graph_content = _read_graph_nnef_from_archive(path)
    elms_to_be_found = ["to = 'f32'", "to = 'f16'"]
    if inference_target.force_norm_in_f32:
        assert all(
            elm in graph_content
            for elm in elms_to_be_found + ["tract_core_cast"]
        )
    else:
        assert not any(elm in graph_content for elm in elms_to_be_found)


@pytest.mark.skipif(
    condition=torch_version() < "2.2.0",
    reason="torch older than 2.2.0 lack too much of "
    "half operators support on CPU",
)
@pytest.mark.parametrize(
    "id,test_input,model,inference_target",
    bn_test_suite.test_samples,
    ids=bn_test_suite.ids,
)
def test_upcast_f32_bn(id, test_input, model, inference_target):
    """Test simple models."""
    check_model_io_test(
        model=model,
        test_input=test_input,
        inference_target=inference_target,
        callback_post_export=check_contains_f32_upcast_norm,
    )


def test_layer_norm_f16_unsupported_in_torch():
    """Check no layer norm support for f16."""
    if torch_version() <= "2.2.0":
        with pytest.raises(RuntimeError) as excinfo:
            check_model_io_test(
                nn.LayerNorm(4, 3),
                test_input=(torch.arange(12).reshape(1, 3, 4).half()),
                inference_target=FORCE_F32_INFERENCES[0],
            )
        assert "\"LayerNormKernelImpl\" not implemented for 'Half'" in str(
            excinfo.value
        ) or "mixed dtype" in str(excinfo.value)


@pytest.mark.skipif(
    condition=not TRACT_INFERENCES_TO_TESTS_APPROX or torch_version() < "2.2.0",
    reason="no tract target, or torch too old for CPU fp16 ops",
)
def test_arange_f16_exports():
    """`arange` with an fp16 dtype must export.

    RoPE-style position math on half-precision towers traces an
    ``aten::arange`` whose dtype arg is float16; the arange op maps it to a
    finite integer/f32 range for NNEF, so it must be accepted rather than
    raising "dtype not implemented for arange".
    """

    class ArangeF16(nn.Module):
        def forward(self, x):
            pos = torch.arange(x.shape[-1], dtype=torch.float16)
            return x * pos

    check_model_io_test(
        ArangeF16(),
        test_input=torch.arange(4).reshape(1, 4).half(),
        inference_target=TRACT_INFERENCES_TO_TESTS_APPROX[0],
    )


@pytest.mark.skipif(
    condition=not TRACT_INFERENCES_TO_TESTS_APPROX or torch_version() < "2.2.0",
    reason="no tract target, or torch too old for CPU fp16 ops",
)
def test_f16_promotion_cast_keeps_lower_rank_operand():
    """A mixed-dtype binary op with a lower-rank operand must keep its rank.

    The implicit dtype-promotion cast (f16 -> f32 here) must preserve the
    operand's own shape, not borrow the parent op's output shape: otherwise the
    rank aligner sees a full-rank operand, skips the broadcast unsqueeze, and
    the operand mis-broadcasts under tract's left-aligned expansion (a ``[D]``
    operand blew up against a ``[1, N, D]`` tensor). Exercised in the wild by
    the gemma4 audio conformer's ``q.float() * softplus(per_dim_scale[D])``.
    """

    class LowRankPromote(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.scale = nn.Parameter(torch.rand(dim, dtype=torch.float16))

        def forward(self, x):  # x: [1, N, D] f16
            return x.float() * self.scale  # f32 [1, N, D] * f16 [D]

    check_model_io_test(
        LowRankPromote(4),
        test_input=torch.rand(1, 3, 4).half(),
        inference_target=TRACT_INFERENCES_TO_TESTS_APPROX[0],
    )


def check_computed_weight_cast_to_f32(inference_target, path):
    check_contains_f32_upcast_norm(inference_target, path)
    graph_content = _read_graph_nnef_from_archive(path)
    assert re.search(r"\w*weight_f32\w* = tract_core_cast\(", graph_content)


@pytest.mark.skipif(
    condition=torch_version() < "2.3.0",
    reason="torch older than 2.3.0 lacks CPU half LayerNorm",
)
@pytest.mark.parametrize(
    "inference_target",
    FORCE_F32_INFERENCES,
    ids=lambda target: f"tract_{target.version}",
)
def test_upcast_f32_layer_norm_computed_weight(inference_target):
    """A weight computed in the graph is cast to f32 with the input."""
    check_model_io_test(
        model=LayerNorm1P().half().eval(),
        test_input=torch.randn(3, 8).half(),
        inference_target=inference_target,
        callback_post_export=check_computed_weight_cast_to_f32,
    )
