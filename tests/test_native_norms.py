import pytest
import torch

from tests.utils import check_native_tract_op


@pytest.mark.parametrize("affine", [True, False])
def test_layer_norm(affine):
    model = torch.nn.LayerNorm(8, elementwise_affine=affine)
    if affine:
        model.weight.data.uniform_()
        model.bias.data.uniform_()
    check_native_tract_op(
        model,
        (torch.randn(2, 3, 8),),
        "tract_core_affine_layer_norm" if affine else "tract_core_layer_norm",
    )


@pytest.mark.parametrize("shape", [(3, 8), (2, 8, 4, 5)])
def test_group_norm(shape):
    model = torch.nn.GroupNorm(4, 8)
    model.weight.data.uniform_()
    model.bias.data.uniform_()
    check_native_tract_op(model, (torch.randn(shape),), "tract_core_group_norm")


@pytest.mark.skipif(not hasattr(torch.nn, "RMSNorm"), reason="requires RMSNorm")
def test_scaled_rms_norm():
    model = torch.nn.RMSNorm(8, eps=1e-5)
    model.weight.data.uniform_()
    check_native_tract_op(
        model, (torch.randn(2, 3, 8),), "tract_core_scaled_rms_norm"
    )


@pytest.mark.skipif(not hasattr(torch.nn, "RMSNorm"), reason="requires RMSNorm")
def test_unscaled_rms_norm():
    model = torch.nn.RMSNorm(8, eps=1e-5, elementwise_affine=False)
    check_native_tract_op(model, (torch.randn(2, 3, 8),), "tract_core_rms_norm")


def test_layer_norm_multi_axis_fallback():
    check_native_tract_op(
        torch.nn.LayerNorm((3, 8)),
        (torch.randn(2, 3, 8),),
        "layer_norm",
    )


def test_group_norm_without_affine():
    check_native_tract_op(
        torch.nn.GroupNorm(2, 8, affine=False),
        (torch.randn(2, 8, 3, 4),),
        "tract_core_group_norm",
    )


@pytest.mark.parametrize(
    "version,layer_op,group_op",
    [
        ("0.23.9", "layer_norm", "group_norm"),
        ("0.23.10", "tract_core_layer_norm", "tract_core_group_norm"),
    ],
)
def test_layer_and_group_norm_version_gate(version, layer_op, group_op):
    inputs = (torch.randn(2, 4, 8),)
    check_native_tract_op(
        torch.nn.LayerNorm(8, elementwise_affine=False),
        inputs,
        layer_op,
        version,
    )
    check_native_tract_op(torch.nn.GroupNorm(2, 4), inputs, group_op, version)


@pytest.mark.skipif(not hasattr(torch.nn, "RMSNorm"), reason="requires RMSNorm")
@pytest.mark.parametrize(
    "version,op",
    [
        ("0.23.6", "tract_core_rms_norm"),
        ("0.23.7", "tract_core_scaled_rms_norm"),
    ],
)
def test_scaled_rms_norm_version_gate(version, op):
    model = torch.nn.RMSNorm(8, eps=1e-5)
    model.weight.data.uniform_()
    check_native_tract_op(model, (torch.randn(2, 3, 8),), op, version)
