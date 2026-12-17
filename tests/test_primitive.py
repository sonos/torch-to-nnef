"""Tests simple primitives."""

import os
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from torch_to_nnef.export import export_model_to_nnef
from torch_to_nnef.inference_target import KhronosNNEF, TractNNEF
from torch_to_nnef.log import log
from torch_to_nnef.utils import torch_version

from .utils import (  # noqa: E402
    INFERENCE_TARGETS_TO_TESTS,
    TestSuiteInferenceExactnessBuilder,
    check_model_io_test,
    combine_conditions,
    cond_tract_gt_0_22_0,
    set_seed,
    skip_if_torch_lstm_batch_one_broken,
)
from .wrapper import (
    BinaryPrimitive,
    Einsum,
    ListInputPrim,
    TensorFnPrimitive,
    TernaryPrimitive,
    TorchFnPrimitive,
    UnaryPrimitive,
)

set_seed(int(os.environ.get("SEED", 25)))


test_suite = TestSuiteInferenceExactnessBuilder(INFERENCE_TARGETS_TO_TESTS)


for val in [0.5, 1.5, -2.4]:
    test_suite.add(torch.tensor(val), UnaryPrimitive(torch.round))


# Base unary operations
_condition_1 = torch.eye(5, 4).to(torch.bool)
_input0 = torch.zeros(5, 4)
inp = torch.arange(20).reshape(5, 4).float()
for op in [
    torch.sin,
    torch.cos,
    torch.exp,
    torch.log,
    torch.abs,
    torch.sign,
    torch.neg,
    torch.floor,
    torch.ceil,
    torch.round,
    torch.sqrt,
    torch.rsqrt,
    torch.log2,
    torch.tan,
    torch.asin,
    torch.acos,
    torch.atan,
    torch.sinh,
    torch.cosh,
    torch.tanh,
    torch.asinh,
    torch.acosh,
    torch.atanh,
    torch.positive,
    torch.ravel,
    torch.deg2rad,
    torch.rad2deg,
    torch.zeros_like,
    torch.ones_like,
    partial(torch.full_like, fill_value=2.0),
    torch.reciprocal,
    # unimplemented tract {
    # torch.clone,
    # partial(nn.functional.pad, pad=(0, 1), mode="replicate"),
    # }
    partial(torch.pow, exponent=2.0),
    partial(torch.pow, exponent=-2.0),
    partial(torch.pow, exponent=-0.5),
    # tract need reversed NNEF transpose.axes=[] order than spec
    partial(torch.transpose, dim0=1, dim1=0),
    # tract need reversed NNEF transpose.axes=[] order than spec
    partial(torch.permute, dims=[1, 0]),
    partial(torch.reshape, shape=(2, 5, 2)),
    partial(torch.unsqueeze, dim=1),
    partial(torch.unsqueeze, dim=-1),
    partial(torch.clamp, min=5.0, max=20.0),
    partial(torch.clamp, min=10.0),
    partial(torch.clamp, max=11.0),
    partial(torch.clamp, min=5, max=20),
    partial(torch.clamp, min=10),
    partial(torch.clamp, max=11),
    # lambda x: torch.where(
    # _condition_1,
    # input=_input0,
    # other=x,
    # ),
]:
    test_suite.add(inp, UnaryPrimitive(op))


def skip_khronos_interpreter(i):
    return not isinstance(i, KhronosNNEF)


test_suite.add(
    inp,
    UnaryPrimitive(partial(nn.functional.pad, pad=(1, 0), mode="reflect")),
    inference_conditions=skip_khronos_interpreter,  # unssuported
)

test_suite.add(
    (torch.rand(10) - 0.5) * 3,
    TensorFnPrimitive("trunc"),
    inference_conditions=skip_khronos_interpreter,  # unssuported
)


inp = torch.rand(13, 10, 1)
for op in [
    partial(torch.squeeze, dim=2),
    TensorFnPrimitive("mean", {"dim": 1}),
    TensorFnPrimitive("mean", {"dim": 1, "keepdim": True}),
    TensorFnPrimitive("sum", {"dim": 1}),
    TensorFnPrimitive("max", {"dim": 1}),
    TensorFnPrimitive("min", {"dim": 1}),
    TensorFnPrimitive("argmax", {"dim": 1}),
    TensorFnPrimitive("argmin", {"dim": 1}),
    TensorFnPrimitive("view", args=(13, 5, 2)),
    TensorFnPrimitive("repeat", kwargs={}, args=([1, 2, 1],)),
    TensorFnPrimitive("clamp_min", args=(0.5,)),
    TensorFnPrimitive("clamp_max", args=(0.5,)),
    TensorFnPrimitive("clamp_min", args=(0,)),
    TensorFnPrimitive("clamp_max", args=(1,)),
    TensorFnPrimitive("new_zeros", kwargs=dict(size=(3, 2))),
    TensorFnPrimitive("expand", args=(2, 13, 10, 1)),
]:
    test_suite.add(inp, UnaryPrimitive(op))


test_suite.add(
    torch.rand(13), UnaryPrimitive(TensorFnPrimitive("expand", args=(1, -1)))
)

for op in [
    TensorFnPrimitive("norm", kwargs=dict(p=2, dim=1, keepdim=True)),
    TensorFnPrimitive("norm", kwargs=dict(p=1, dim=1, keepdim=True)),
    TensorFnPrimitive("norm", kwargs=dict(p=3, dim=1, keepdim=True)),
    TensorFnPrimitive("norm", kwargs=dict(p=0.5, dim=1, keepdim=True)),
    TensorFnPrimitive("norm", kwargs=dict(p=-1, dim=1, keepdim=True)),
    TensorFnPrimitive("norm", kwargs=dict(p=-2, dim=1, keepdim=True)),
    TensorFnPrimitive("norm", kwargs=dict(p=torch.inf, dim=1, keepdim=True)),
    TensorFnPrimitive("norm", kwargs=dict(p=-torch.inf, dim=1, keepdim=True)),
    TensorFnPrimitive("norm", kwargs=dict(p="fro", dim=1, keepdim=True)),
    partial(
        nn.functional.pad,
        pad=[0, 0, 0, 0, 0, 1],
        mode="constant",
        value=0.0,
    ),
    partial(
        nn.functional.pad,
        pad=[2, 0, 0, 1],
        mode="constant",
        value=2.0,
    ),
]:
    test_suite.add(
        inp, UnaryPrimitive(op), inference_conditions=skip_khronos_interpreter
    )

for op in [
    TensorFnPrimitive("expand", args=(3, 2, 1, 10)),
    TensorFnPrimitive("expand", args=(-1, 2, -1, -1)),
    TensorFnPrimitive("expand", args=(2, 3, 2, 1, 10)),
]:
    test_suite.add(
        torch.rand(3, 1, 1, 10),
        UnaryPrimitive(op),
        inference_conditions=skip_khronos_interpreter,
    )

# ______________________________________________________________________________
# _binary
for op in [
    torch.min,
    torch.max,
    torch.sub,
    torch.add,
    torch.mul,
    torch.div,
    torch.pow,
    torch.less,
    torch.eq,
    torch.ne,
    torch.greater,
    torch.less_equal,
    torch.greater_equal,
]:
    test_suite.add(
        (torch.rand(13, 10), torch.rand(13, 10)), BinaryPrimitive(op)
    )

# special cases arround division
if torch_version() > "2.3.0":  # pytorch support of uint64
    test_suite.add(
        (torch.tensor(1), torch.tensor(3)),
        BinaryPrimitive(torch.div),
        inference_conditions=skip_khronos_interpreter,
    )
    test_suite.add(
        (torch.tensor(1), torch.tensor(3)),
        BinaryPrimitive(partial(torch.div, rounding_mode="trunc")),
        inference_conditions=skip_khronos_interpreter,
    )
    test_suite.add(
        (torch.tensor(1), torch.tensor(3)),
        BinaryPrimitive(partial(torch.div, rounding_mode="floor")),
        inference_conditions=skip_khronos_interpreter,
    )

for op in [
    torch.matmul,
]:
    test_suite.add(
        (
            torch.arange(10).reshape(5, 2).float(),
            torch.arange(10).reshape(5, 2).T.float(),
        ),
        BinaryPrimitive(op),
    )

test_suite.add(
    torch.tensor([True, False, True]),
    UnaryPrimitive(torch.bitwise_not),
    inference_conditions=skip_khronos_interpreter,
)
# Integer variant exercises the tract_core_bitnot branch (bit-level inversion).
test_suite.add(
    torch.tensor([0, 1, -1, 127], dtype=torch.int8),
    UnaryPrimitive(torch.bitwise_not),
    inference_conditions=skip_khronos_interpreter,
)

for op in [
    (lambda x, y: x & y),  # and
    (lambda x, y: x | y),  # or
]:
    test_suite.add(
        (
            torch.tensor([True, False, True]),
            torch.tensor([True, False, False]),
        ),
        BinaryPrimitive(op),
    )

# tract do handle cast op with specific ops
test_suite.add(
    torch.tensor([1, 0, 1]),
    TensorFnPrimitive("to", {"dtype": torch.bool}),
    inference_conditions=skip_khronos_interpreter,
)


# Base Layers
for layer in [
    nn.Linear(10, 20, bias=False),
    nn.Linear(10, 32),
]:
    test_suite.add(torch.rand(13, 10), layer)

# f16 ==> accuracy diff between tract and PyTorch but export
# for layer in [
#     nn.Linear(10, 20, bias=False, dtype=torch.float16),
#     nn.Linear(10, 32, dtype=torch.float16),
# ]:
#     test_suite.add(
#         torch.rand(13, 10, dtype=torch.float16),
#         layer,
#         inference_conditions=skip_khronos_interpreter,
#     )

for layer in [
    nn.Conv2d(
        3,
        64,
        (3, 7),
    ),
    nn.Conv2d(3, 64, (3, 7), padding="same"),
    nn.Flatten(start_dim=1, end_dim=2),
    nn.MaxPool2d(
        kernel_size=3, stride=2, padding=0, dilation=1, ceil_mode=False
    ),
    nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
    nn.MaxPool2d(kernel_size=3, stride=4, padding=0, dilation=2),
    nn.AvgPool2d(kernel_size=3, stride=4, padding=0),
    nn.AdaptiveAvgPool2d(32),
]:
    test_suite.add(torch.rand(1, 3, 256, 256), layer)

for layer in [
    nn.Conv1d(10, 20, 3),
    nn.Conv1d(10, 20, 3, stride=2),
    nn.Conv1d(10, 20, 3, groups=10),
    nn.Conv1d(10, 20, 3, bias=False),
    nn.Conv1d(10, 20, 3, padding=3),
    nn.Conv1d(10, 20, 3, padding="valid"),
    nn.Conv1d(10, 20, 3, padding="same"),
    nn.MaxPool1d(10, stride=3, padding=2, dilation=1),
    nn.AvgPool1d(10),
]:
    test_suite.add(torch.rand(1, 10, 100), layer)

for layer in [
    nn.BatchNorm1d(10, eps=1e-10, momentum=0.1),
    nn.ConvTranspose1d(10, 20, 3),
    nn.ConvTranspose1d(10, 20, 3, padding=2, dilation=4),
]:
    test_suite.add(
        torch.rand(1, 10, 100),
        layer,
        inference_conditions=skip_khronos_interpreter,
    )  # issue with KhronosNNEF on our side (dim expansion)

# Activations
for activation in [
    nn.Sigmoid(),
    nn.ReLU(),
    nn.Tanh(),
]:
    test_suite.add(torch.rand(1, 10, 100), activation)

for activation in [
    nn.LeakyReLU(),
    nn.ELU(),
    nn.PReLU(),
    nn.Softmax(1),
    nn.Softplus(),
    UnaryPrimitive(torch.erf),
    nn.GELU(),
    nn.SELU(),
    nn.SiLU(),
    nn.Hardtanh(-1.0, 10.0),
    nn.LogSoftmax(1),
    nn.LogSoftmax(dim=-1),
    nn.ReLU6(),
    nn.Hardswish(),
]:
    test_suite.add(
        torch.rand(1, 10, 100),
        activation,
        inference_conditions=skip_khronos_interpreter,
    )

try:
    test_suite.add(
        torch.rand(1, 10, 100),
        nn.GELU(approximate="tanh"),
        inference_conditions=skip_khronos_interpreter,
    )
except TypeError:
    print("test on gelu disabled (probably too old pytorch)")

# Test composition is expanded correctly
test_suite.add(
    torch.rand(1, 10, 100),
    nn.Sequential(
        nn.Sequential(nn.Conv1d(10, 20, 3)),
        nn.Conv1d(20, 30, 5),
        nn.Conv1d(30, 50, 1),
    ),
)

test_suite.add(
    torch.rand(13, 10, 1),
    ListInputPrim(torch.cat, torch.rand(13, 10, 1)),
)


for op in [
    partial(torch.split, split_size_or_sections=[3, 3, 4], dim=1),
    lambda x: torch.max(x, dim=1, keepdim=True)[0],
    lambda x: torch.min(x, dim=1, keepdim=False)[0],
]:
    test_suite.add(torch.rand(13, 10, 1), UnaryPrimitive(op))

for layer in [
    nn.LSTM(20, 5),
    nn.GRU(20, 5),
    nn.RNN(20, 5),
    nn.GRU(20, 9, num_layers=3),
    nn.LSTM(20, 5, num_layers=2),
    nn.RNN(20, 5, num_layers=3),
    nn.GRU(20, 5, bidirectional=True, num_layers=1),
    nn.LSTM(20, 5, bidirectional=True, num_layers=2),
    nn.RNN(20, 5, bidirectional=True, num_layers=3),
    nn.LSTM(20, 5, proj_size=3, num_layers=2),
]:
    # L x N x H
    test_suite.add(
        torch.rand(33, 1, 20),
        layer,
        inference_conditions=skip_khronos_interpreter,
    )

for layer in [
    nn.GRU(10, 5, batch_first=True, num_layers=1),
    nn.GRU(10, 5, batch_first=True, bidirectional=True, num_layers=1),
    nn.LSTM(10, 5, batch_first=True, bidirectional=True, num_layers=2),
    nn.RNN(10, 5, batch_first=True, bidirectional=True, num_layers=1),
]:
    # N x L x  H
    test_suite.add(
        torch.rand(1, 3, 10),
        layer,
        inference_conditions=skip_khronos_interpreter,
    )


_norm_layers = [
    # test slice
    UnaryPrimitive(lambda x: x[:, 2:, :]),
    UnaryPrimitive(lambda x: x[..., 1::2]),
    UnaryPrimitive(lambda x: x[..., :2, 1::2]),
    torch.nn.LayerNorm(10),
    torch.nn.LayerNorm((3, 10), eps=1e-5, elementwise_affine=True),
    torch.nn.LayerNorm(10, elementwise_affine=False),
    torch.nn.GLU(),
]
# torch.nn.RMSNorm landed in PyTorch 2.4.
if hasattr(torch.nn, "RMSNorm"):
    _norm_layers += [
        torch.nn.RMSNorm(10),
        torch.nn.RMSNorm(10, elementwise_affine=False),
        # Multi-axis normalized_shape: forces the fragment fallback even on
        # tract 0.22+ (native tract_transformers_rms_norm only takes a single
        # integer ``axis``).
        torch.nn.RMSNorm((3, 10)),
    ]
for layer in _norm_layers:
    test_suite.add(
        torch.rand(1, 3, 10),
        layer,
        inference_conditions=skip_khronos_interpreter,
    )

test_suite.add(
    torch.arange(6).reshape(1, 2, 3).float(),
    ListInputPrim(torch.stack, y=torch.arange(6).reshape(1, 2, 3).float()),
)
test_suite.add(
    torch.arange(6).reshape(1, 2, 3).float(),
    UnaryPrimitive(partial(torch.unbind, axis=1)),
    inference_conditions=skip_khronos_interpreter,
)


#
mdl = nn.GroupNorm(num_groups=3, num_channels=6, eps=1e-10)
mdl.requires_grad_ = False
mdl.eval()
test_suite.add(
    torch.arange(12).reshape(1, 6, 2).float(),
    mdl,
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    torch.arange(12).reshape(1, 6, 2, 1).float(),
    mdl,
    inference_conditions=skip_khronos_interpreter,
)

# torch.select
for op in [
    UnaryPrimitive(partial(torch.select, dim=1, index=0)),
    UnaryPrimitive(partial(torch.select, dim=1, index=1)),
    UnaryPrimitive(partial(torch.select, dim=2, index=2)),
    TensorFnPrimitive("select", {"dim": 1, "index": 0}),
]:
    test_suite.add(torch.arange(6).reshape(1, 2, 3).float(), op)

# torch.erf
test_suite.add(
    torch.arange(6).reshape(1, 2, 3).float(),
    UnaryPrimitive(torch.erf),
    inference_conditions=skip_khronos_interpreter,  # unssuported by interpreter
)


# torch.arange with dtype=float64: shows up in RoPE-style position embeds.
# NNEF runtimes run it as f32 which is fine for integer-range / position math.
class _ArangeF64Add(nn.Module):
    def forward(self, x):
        return x + torch.arange(x.shape[-1], dtype=torch.float64).to(x.dtype)


test_suite.add(
    torch.rand(1, 4),
    _ArangeF64Add(),
    inference_conditions=skip_khronos_interpreter,
)


# torch.outer: 1-D x 1-D -> 2-D outer product. Lowered as two unsqueezes +
# broadcasting mul. Both operands start at 1 so every entry of the output
# is non-zero and would catch a sign or value error in any row.
test_suite.add(
    (torch.arange(4).float() + 1, torch.arange(3).float() + 1),
    BinaryPrimitive(torch.outer),
    inference_conditions=skip_khronos_interpreter,
)


# split_with_sizes with shape-derived sizes (fused-qkv-style split). The
# ratio list comes from a tensor expression, not a Python literal; this
# exercises the TensorVariable unwrapping in split_with_sizes.
class _FusedQKVSplit(nn.Module):
    def __init__(self, dim: int = 9):
        super().__init__()
        # 9 -> three (3,) chunks for q / k / v
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        h = self.proj(x)
        size = h.shape[-1] // 3
        q, k, v = torch.split(h, [size, size, size], dim=-1)
        return q + k * v


test_suite.add(
    torch.rand(2, 9),
    _FusedQKVSplit(),
    inference_conditions=skip_khronos_interpreter,
)


# mha basic
hidden_dim = 4
n_heads = 2
keys = torch.randint(2, (1, 2, hidden_dim)).float()
values = torch.arange(2 * hidden_dim).reshape(1, 2, hidden_dim).float()
queries = torch.arange(2 * hidden_dim).reshape(1, 2, hidden_dim).float() * 2
test_suite.add(
    (keys, values, queries),
    torch.nn.MultiheadAttention(
        hidden_dim, num_heads=n_heads, dropout=0.0, batch_first=True
    ),
    inference_conditions=skip_khronos_interpreter,
)

test_suite.add(
    (
        torch.arange(15).reshape(1, 5, 3).float(),  # input=(b×n×p)
        torch.arange(10).reshape(1, 5, 2).float(),  # batch1=(b×n×m)
        torch.arange(6).reshape(1, 2, 3).float(),  # batch2=(b×m×p)
    ),
    TernaryPrimitive(torch.baddbmm),
    inference_conditions=skip_khronos_interpreter,
)


test_suite.add(
    (
        torch.arange(6).reshape(1, 2, 3).float(),
        torch.arange(6).reshape(1, 2, 3).float() + 1.0,
    ),
    BinaryPrimitive(torch.remainder),
    inference_conditions=skip_khronos_interpreter,
)

test_suite.add(
    torch.arange(6).reshape(1, 2, 3).float(),
    UnaryPrimitive(partial(torch.roll, shifts=(-1, -2), dims=(1, 2))),
)

test_suite.add(
    torch.arange(100).float() - 50,
    UnaryPrimitive(torch.log10),
)


for qte in [2, 3]:
    # 0.18.5 should have been introducing tract fix that allow slice stride
    # but another bug prevented it's effectiveness
    test_suite.add(
        # N x L x  H
        torch.arange(qte * 10).reshape(1, qte, 10),
        UnaryPrimitive(lambda x: x[..., 0::2]),
        inference_conditions=lambda i: (
            isinstance(i, TractNNEF) and i.version >= "0.19.0"
        ),
    )


test_suite.add(
    torch.LongTensor([[1, 2, 4, 5], [4, 3, 2, 9]]), nn.Embedding(10, 3)
)


test_suite.add(
    torch.arange(12).reshape(1, 3, 4),
    UnaryPrimitive(lambda x: torch.narrow(x, dim=1, start=1, length=2)),
)


def _eintest_gen(expr: str, tensors):
    a = tensors[0]
    others = tensors[1:]
    return (
        a,
        Einsum(expr, others),
    )


def cond_tract_ge_0_20_0(i):
    return isinstance(i, TractNNEF) and i.version >= "0.20.0"


inp = torch.arange(9).reshape(3, 3)
for op in [
    lambda arg: torch.einsum("ii->i", arg),
    lambda arg: torch.einsum("ij", arg),
    lambda arg: torch.einsum("ji", arg),
    lambda arg: torch.einsum("ii", arg),
    lambda arg: torch.einsum("ii->", arg),
    lambda arg: torch.einsum("ij->i", arg),
]:
    test_suite.add(
        torch.arange(9).reshape(3, 3),
        UnaryPrimitive(op),
        inference_conditions=cond_tract_ge_0_20_0,
    )
# NOTE: disable next test as it hangs tract
# _eintest_gen(
#     "i,ij->i",
#     [
#         torch.arange(3).float(),
#         torch.arange(12).reshape(3, 4).float(),
#     ],
# ),
test_suite.add(
    *_eintest_gen(
        "ij,ij->ij",
        [
            torch.arange(12).reshape(3, 4).float(),
            torch.arange(12).reshape(3, 4).float(),
        ],
    ),
    inference_conditions=cond_tract_ge_0_20_0,
)
test_suite.add(
    *_eintest_gen(
        "ij,jk->ijk",
        [
            torch.arange(6).reshape(2, 3).float(),
            torch.arange(12).reshape(3, 4).float(),
        ],
    ),
    inference_conditions=cond_tract_ge_0_20_0,
)
test_suite.add(
    *_eintest_gen(
        "ij,kl->ijkl",
        [
            torch.arange(2).reshape(1, 2).float(),
            torch.arange(12).reshape(3, 4).float(),
        ],
    ),
    inference_conditions=cond_tract_ge_0_20_0,
)


test_suite.add(
    (
        torch.arange(6).reshape(2, 3).float(),
        torch.arange(12).reshape(4, 3).float(),
    ),
    BinaryPrimitive(lambda x, y: torch.vstack([x, y])),
)
test_suite.add(
    (
        torch.arange(24).reshape(2, 3, 4).float(),
        torch.arange(8).reshape(2, 1, 4).float(),
    ),
    BinaryPrimitive(lambda x, y: torch.hstack([x, y])),
)

test_suite.add(
    torch.arange(24).reshape(2, 3, 4),
    UnaryPrimitive(TensorFnPrimitive("flatten")),
)

if torch_version() > "2.0.0":  # named tensor un-jitatble through unflatten
    test_suite.add(
        torch.arange(4).reshape(1, 1, 4),
        UnaryPrimitive(TensorFnPrimitive("unflatten", args=(-1, (2, 2)))),
    )

test_suite.add(
    (torch.tensor(1), torch.tensor(6), torch.tensor(3)),
    TorchFnPrimitive("arange"),
    inference_conditions=cond_tract_ge_0_20_0,
)

test_suite.add(  # inverse
    (torch.tensor(10), torch.tensor(-1), torch.tensor(-1)),
    TorchFnPrimitive("arange"),
    inference_conditions=cond_tract_ge_0_20_0,
)


# test groups in conv
for layer in [
    nn.ConvTranspose2d(128, 64, kernel_size=(4, 1), groups=32),
    nn.ConvTranspose2d(128, 64, kernel_size=(4, 1), groups=64),
    nn.Conv2d(128, 64, kernel_size=(4, 1), groups=32),
]:
    test_suite.add(
        torch.rand(1, 128, 8, 3),
        layer,
        inference_conditions=skip_khronos_interpreter,
    )

try:
    from torch.nn.utils import weight_norm as wn

    test_suite.add(
        torch.rand(1, 1, 5, 5),
        wn(
            nn.Conv2d(
                in_channels=1,
                out_channels=1,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            dim=2,
        ),
        inference_conditions=skip_khronos_interpreter,
    )
except ImportError as exp:
    print("not yet weight_norm import:", exp)


def cond_tract_ge_0_21_4(i):
    return isinstance(i, TractNNEF) and i.version >= "0.21.4"


test_suite.add(
    torch.ones(5, 5),
    TorchFnPrimitive("triu"),
    inference_conditions=cond_tract_ge_0_21_4,
)
test_suite.add(
    torch.ones(5, 5),
    TorchFnPrimitive("tril"),
    inference_conditions=cond_tract_ge_0_21_4,
)

test_suite.add(
    torch.tensor([[1, 2], [3, 4]]),
    TorchFnPrimitive("repeat_interleave", opt_kwargs={"repeats": 4, "dim": 1}),
)
test_suite.add(
    torch.tensor([[[1, 2]], [[3, 4]], [[5, 6]]]),
    TorchFnPrimitive("repeat_interleave", opt_kwargs={"repeats": 4, "dim": 0}),
)
test_suite.add(
    torch.tensor([[[1, 2]], [[3, 4]], [[5, 6]]]),
    TorchFnPrimitive("repeat_interleave", opt_kwargs={"repeats": 3, "dim": 2}),
)
test_suite.add(
    (
        torch.arange(12, dtype=torch.float32).reshape(3, 4),
        torch.zeros(3, 2, dtype=torch.long),
    ),
    BinaryPrimitive(lambda x, idx: x.repeat_interleave(idx.size(-1), dim=0)),
)


# More advanced slicing
test_suite.add(
    (torch.tensor([[1, 2], [3, 4], [5, 6]]).float(), torch.tensor([0, 2])),
    BinaryPrimitive(lambda x, y: x[y]),
)
test_suite.add(
    (torch.tensor([[1, 2], [3, 4], [5, 6]]).float(), torch.tensor([1])),
    BinaryPrimitive(lambda x, y: x[:, y]),
)
test_suite.add(
    (
        torch.tensor([[[1, 2]], [[3, 4]], [[5, 6]]]).float(),
        torch.tensor([1]),
    ),
    BinaryPrimitive(lambda x, y: x[:, :, y]),
)

# issues with export:
# INPUT_AND_MODELS = [
#     (
#         (
#             torch.arange(20).reshape(5, 4).float(),
#             torch.randint(0, 1, (5, 4)).bool(),
#             torch.tensor(1.2)
#         ),
#         TernaryPrimitive(torch.masked_fill)
#     )
# ]


class GatherMod(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x, y):
        return torch.gather(x, 1, y)


test_suite.add(
    (
        torch.arange(15).reshape(1, 5, 3).float(),
        torch.tensor([[[1, 2], [3, 0], [0, 0]]]),
    ),
    GatherMod(),
    inference_conditions=skip_khronos_interpreter,
)


class TakeAlongDimMod(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x, idx):
        return torch.take_along_dim(x, idx, dim=self.dim)


test_suite.add(
    (
        torch.arange(15).reshape(3, 5).float(),
        torch.tensor([[0, 2, 4, 1, 3], [4, 3, 2, 1, 0], [1, 1, 1, 1, 1]]),
    ),
    TakeAlongDimMod(dim=1),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (
        torch.arange(15).reshape(3, 5).float(),
        torch.tensor([[0, 1, 2, 0, 1], [2, 1, 0, 1, 2]]),
    ),
    TakeAlongDimMod(dim=0),
    inference_conditions=skip_khronos_interpreter,
)


class NanSumMod(nn.Module):
    def __init__(self, dim, keepdim=False) -> None:
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x):
        return torch.nansum(x, dim=self.dim, keepdim=self.keepdim)


class NanMeanMod(nn.Module):
    def __init__(self, dim, keepdim=False) -> None:
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x):
        return torch.nanmean(x, dim=self.dim, keepdim=self.keepdim)


_nan_input = torch.tensor([[1.0, float("nan"), 3.0], [4.0, 5.0, float("nan")]])
test_suite.add(
    (_nan_input.clone(),),
    NanSumMod(dim=1),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (_nan_input.clone(),),
    NanSumMod(dim=0),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (_nan_input.clone(),),
    NanMeanMod(dim=1),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (_nan_input.clone(),),
    NanMeanMod(dim=0, keepdim=True),
    inference_conditions=skip_khronos_interpreter,
)


class HuberLossMod(nn.Module):
    def __init__(self, reduction="mean", delta=1.0) -> None:
        super().__init__()
        self.reduction = reduction
        self.delta = delta

    def forward(self, x, y):
        return torch.nn.functional.huber_loss(
            x, y, reduction=self.reduction, delta=self.delta
        )


class SmoothL1LossMod(nn.Module):
    def __init__(self, reduction="mean", beta=1.0) -> None:
        super().__init__()
        self.reduction = reduction
        self.beta = beta

    def forward(self, x, y):
        return torch.nn.functional.smooth_l1_loss(
            x, y, reduction=self.reduction, beta=self.beta
        )


class L1LossMod(nn.Module):
    def __init__(self, reduction="mean") -> None:
        super().__init__()
        self.reduction = reduction

    def forward(self, x, y):
        return torch.nn.functional.l1_loss(x, y, reduction=self.reduction)


# Mix small (|diff| < delta) and large residuals so both branches of
# the piecewise loss run.
_huber_in = torch.tensor([[0.1, 0.5, -2.0], [3.0, -0.2, 1.0]])
_huber_tgt = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
test_suite.add(
    (_huber_in, _huber_tgt),
    HuberLossMod(),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (_huber_in, _huber_tgt),
    HuberLossMod(reduction="sum", delta=0.5),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (_huber_in, _huber_tgt),
    HuberLossMod(reduction="none"),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (_huber_in, _huber_tgt),
    SmoothL1LossMod(),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (_huber_in, _huber_tgt),
    SmoothL1LossMod(reduction="sum", beta=0.5),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (_huber_in, _huber_tgt),
    SmoothL1LossMod(reduction="none"),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (_huber_in, _huber_tgt),
    L1LossMod(),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (_huber_in, _huber_tgt),
    L1LossMod(reduction="sum"),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (_huber_in, _huber_tgt),
    L1LossMod(reduction="none"),
    inference_conditions=skip_khronos_interpreter,
)


class AngleMod(nn.Module):
    """torch.angle(complex_tensor) -> phase (real)."""

    def forward(self, x):
        # x is real (..., 2); fold into complex then take angle.
        return torch.angle(torch.view_as_complex(x))


class PolarMod(nn.Module):
    """torch.polar(abs, angle) -> complex; view_as_real for compare."""

    def forward(self, abs_t, ang_t):
        return torch.view_as_real(torch.polar(abs_t, ang_t))


# Mix of quadrants exercises the full atan2 path. Avoid `(0, 0)` and
# `(_, -0.0)` since atan2 still diverges from torch at the signed-zero
# corners (see `atan2.nnef` doc).
_complex_real_input = torch.tensor(
    [[[1.0, 0.5], [-2.0, -1.5]], [[-3.0, 2.0], [0.5, -0.8]]]
)
test_suite.add(
    (_complex_real_input,),
    AngleMod(),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (
        torch.tensor([[1.0, 2.0], [3.0, 0.5]]),
        torch.tensor([[0.0, 0.5], [-0.3, 1.0]]),
    ),
    PolarMod(),
    inference_conditions=skip_khronos_interpreter,
)


class UInt16Casty(nn.Module):
    def forward(self, x):
        return x.to(torch.uint16)


if torch_version() >= "2.4.0":
    inp = torch.arange(15).reshape(1, 5, 3).float() - 7
    test_suite.add(
        (inp,),
        UInt16Casty(),
        inference_conditions=skip_khronos_interpreter,
    )

test_suite.add(
    (torch.rand(13, 10, 1),),
    TensorFnPrimitive("sum", {}),
    inference_conditions=skip_khronos_interpreter,
)


# MONITORING:
# bug in PyTorch with respect to .view(dtype) not serializing well
# E '0 INTERNAL ASSERT FAILED at "../torch/csrc/jit/ir/alias_analysis.cpp":617,
#   ... please report a bug to PyTorch. We don't have an op
#   ... for aten::view but it isn't a special case. Argument types: Tensor, int,
# E
# E Candidates:
# E         aten::view(Tensor(a) self, SymInt[] size) -> Tensor(a)
# E         aten::view.dtype(Tensor(a) self, ScalarType dtype) -> Tensor(a)'
# test_suite.add(
#     (torch.arange(10),),
#     TensorFnPrimitive("view", args=[torch.int16]),
#     inference_conditions=skip_khronos_interpreter,
# )


def tract_post_0_21_10(i):
    return isinstance(i, TractNNEF) and i.version >= "0.21.10"


shape = (1, 2, 5)
inp = torch.arange(10).reshape(shape)
for axis in [0, 1, -1]:
    test_suite.add(
        (inp,),
        TensorFnPrimitive("argsort", {"dim": axis}),
        inference_conditions=tract_post_0_21_10,
    )
    test_suite.add(
        (inp,),
        TensorFnPrimitive("sort", {"dim": axis}),
        inference_conditions=tract_post_0_21_10,
    )
for dim, s in enumerate(shape):
    test_suite.add(
        (inp,),
        TensorFnPrimitive("topk", {"k": s - 1, "dim": dim}),
        inference_conditions=tract_post_0_21_10,
    )


if torch_version() >= "1.13.0":

    class WrapNumel(nn.Module):
        def forward(self, x):
            return torch.tensor(x.numel())

    inp = torch.arange(10).reshape(1, 2, 5)
    test_suite.add(
        (inp,),
        WrapNumel(),
        inference_conditions=skip_khronos_interpreter,
    )

inp = torch.arange(10).reshape(1, 2, 5)
test_suite.add(
    (inp,),
    UnaryPrimitive(torch.prod),
    inference_conditions=skip_khronos_interpreter,
)

inp = torch.arange(15).reshape(1, 3, 5)
test_suite.add(
    (inp,),
    UnaryPrimitive(
        partial(
            torch.index_select,
            dim=1,
            index=torch.arange(2).sort(descending=True).values,
        )
    ),
    inference_conditions=skip_khronos_interpreter,
)

inp = torch.arange(15).reshape(1, 3, 5)
index = torch.arange(15).reshape(1, 3, 5).sort(descending=True).values % 3
src = torch.arange(15).reshape(1, 3, 5) + 5
test_suite.add(
    (inp,),
    UnaryPrimitive(
        partial(
            torch.scatter,
            dim=1,
            index=index,
            src=src,
        )
    ),
    inference_conditions=skip_khronos_interpreter,
)


class PackPadSeq(torch.nn.Module):
    def __init__(self, lengths, out_idx: int):
        super().__init__()
        self.lengths = lengths
        self.out_idx = out_idx

    def forward(self, inp):
        outs = torch.nn.utils.rnn.pack_padded_sequence(
            inp,
            lengths=self.lengths,
            batch_first=True,
        )
        # print("inputs:", inp)
        # print("outs[0]:", outs[0])
        # print("outs[1]:", outs[1])
        return outs[self.out_idx]


implemented_packed_pad_seq = False
if implemented_packed_pad_seq:
    inp = torch.arange(24).reshape(2, 4, 3)
    lengths = torch.tensor([3, 1])
    test_suite.add(
        (inp,),
        PackPadSeq(lengths, 0),
        inference_conditions=skip_khronos_interpreter,
    )


inp = torch.randint(0, 2, (5, 5)).to(torch.bool)
test_suite.add(
    inp,
    UnaryPrimitive(TensorFnPrimitive("sum", {"dim": 1})),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    torch.rand(1, 3, 256),
    nn.AdaptiveAvgPool1d(32),
    inference_conditions=skip_khronos_interpreter,
)

test_suite.add(
    torch.rand(32, 5, 24, 24),
    nn.LocalResponseNorm(2),
    inference_conditions=skip_khronos_interpreter,
)

test_suite.add(
    torch.rand(2, 1, 6, 24, 24),
    nn.MaxPool3d(2),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    torch.rand(1, 3, 256),
    UnaryPrimitive(partial(torch.amin, dim=1)),
    inference_conditions=skip_khronos_interpreter,  # unssuported
)

test_suite.add(
    (torch.randn(2, 3), torch.randn(2, 3), torch.randn(3, 3)),
    TernaryPrimitive(torch.addmm),
    inference_conditions=skip_khronos_interpreter,
)

test_suite.add(
    torch.randn(1, 6, 6, 8),
    UnaryPrimitive(torch.nn.ReflectionPad3d(2)),
    inference_conditions=skip_khronos_interpreter,  # unssuported
)

test_suite.add(
    torch.randn(1, 6),
    UnaryPrimitive(
        torch.log1p,
    ),
    inference_conditions=skip_khronos_interpreter,  # unssuported
)
test_suite.add(
    (torch.randint(0, 1, (6,)), torch.randint(0, 1, (6,))),
    BinaryPrimitive(torch.logical_or),
    inference_conditions=skip_khronos_interpreter,  # unssuported
)

test_suite.add(
    (torch.rand(6, 2), torch.rand(6, 2)),
    BinaryPrimitive(torch.atan2),
    inference_conditions=skip_khronos_interpreter,  # unssuported
)
test_suite.add(
    (torch.tensor([-2.5, -1.0, 0.0, 1.0, 2.5]),),
    UnaryPrimitive(torch.sgn),
    inference_conditions=skip_khronos_interpreter,
)
# Bessel I0: cover both branches (|x| < 3.75 small-series and
# |x| >= 3.75 asymptotic).
test_suite.add(
    (torch.tensor([0.0, 0.5, 1.5, 3.0, 4.5, 7.0, 10.0]),),
    UnaryPrimitive(torch.special.i0),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (torch.tensor([0.0, 0.5, 1.5, 3.0, 4.5, 7.0, 10.0, 30.0]),),
    UnaryPrimitive(torch.special.i0e),
    inference_conditions=skip_khronos_interpreter,
)
# lgamma: positive small + positive large (skip reflection corner
# `x <= 0.5` for now: that branch needs `sin(pi*x)` and is rarely
# hit in inference).
test_suite.add(
    (torch.tensor([0.6, 1.0, 1.5, 2.0, 3.0, 5.5, 12.0, 25.0]),),
    UnaryPrimitive(torch.lgamma),
    inference_conditions=skip_khronos_interpreter,
)


class MvlgammaMod(nn.Module):
    """`torch.mvlgamma(x, p)`: multivariate log-Gamma.

    Each shifted argument `x + (1 - i)/2` must stay > 0.5 (lgamma's
    domain), so the test feeds large enough x values.
    """

    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        return torch.mvlgamma(x, p=self.p)


test_suite.add(
    (torch.tensor([3.0, 5.5, 10.0, 25.0]),),
    MvlgammaMod(p=1),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (torch.tensor([3.0, 5.5, 10.0, 25.0]),),
    MvlgammaMod(p=2),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (torch.tensor([3.0, 5.5, 10.0, 25.0]),),
    MvlgammaMod(p=4),
    inference_conditions=skip_khronos_interpreter,
)


class VanderMod(nn.Module):
    """`torch.vander(x, N, increasing)`."""

    def __init__(self, N=None, increasing=False):
        super().__init__()
        self.N = N
        self.increasing = increasing

    def forward(self, x):
        return torch.vander(x, N=self.N, increasing=self.increasing)


test_suite.add((torch.tensor([1.0, 2.0, 3.0]),), VanderMod(N=4))
test_suite.add(
    (torch.tensor([1.0, 2.0, 3.0]),), VanderMod(N=4, increasing=True)
)
test_suite.add((torch.tensor([1.5, 2.5, 3.5, 4.5]),), VanderMod())


class LogspaceMod(nn.Module):
    """`torch.logspace(start, end, steps, base)` baked at trace time."""

    def __init__(self, start, end, steps, base=10.0):
        super().__init__()
        self.start = start
        self.end = end
        self.steps = steps
        self.base = base

    def forward(self, x):
        return x + torch.logspace(
            self.start, self.end, self.steps, base=self.base, dtype=x.dtype
        )


test_suite.add((torch.zeros(5),), LogspaceMod(0.0, 2.0, 5))
test_suite.add((torch.zeros(4),), LogspaceMod(-1.0, 1.0, 4, base=2.0))


class ChainMatmulMod(nn.Module):
    """`torch.chain_matmul(*mats)`: sequential matmul fold."""

    def forward(self, a, b, c, d):
        return torch.chain_matmul(a, b, c, d)


test_suite.add(
    (
        torch.randn(2, 3),
        torch.randn(3, 4),
        torch.randn(4, 5),
        torch.randn(5, 6),
    ),
    ChainMatmulMod(),
)


class TrilTriuIndicesMod(nn.Module):
    """`torch.tril_indices` / `torch.triu_indices` as a constant."""

    def __init__(self, kind, row, col, offset=0):
        super().__init__()
        self.kind = kind
        self.row = row
        self.col = col
        self.offset = offset

    def forward(self, x):
        if self.kind == "tril":
            idx = torch.tril_indices(self.row, self.col, offset=self.offset)
        else:
            idx = torch.triu_indices(self.row, self.col, offset=self.offset)
        return x + idx.to(x.dtype).sum()


# Test wrapper casts Long indices to float via `.to(x.dtype)`, which
# the Khronos NNEF reference path doesn't lower; restrict to tract.
test_suite.add(
    (torch.zeros(1),),
    TrilTriuIndicesMod("tril", 3, 3),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (torch.zeros(1),),
    TrilTriuIndicesMod("triu", 4, 3, offset=1),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (torch.zeros(1),),
    TrilTriuIndicesMod("tril", 5, 4, offset=-1),
    inference_conditions=skip_khronos_interpreter,
)


class BartlettWindowMod(nn.Module):
    """`torch.bartlett_window(L)` as a constant inside forward."""

    def __init__(self, length, periodic=True):
        super().__init__()
        self.length = length
        self.periodic = periodic

    def forward(self, x):
        return x * torch.bartlett_window(
            self.length, periodic=self.periodic, dtype=x.dtype
        )


test_suite.add((torch.arange(8.0),), BartlettWindowMod(8))
test_suite.add((torch.arange(8.0),), BartlettWindowMod(8, periodic=False))


class FloatPowerMod(nn.Module):
    """`torch.float_power(x, y)` equivalent to `pow` at f32 export."""

    def forward(self, x, y):
        return torch.float_power(x, y)


test_suite.add(
    (torch.tensor([1.0, 2.0, 3.0]), torch.tensor([2.0, 3.0, 0.5])),
    FloatPowerMod(),
    inference_conditions=skip_khronos_interpreter,
)


class DiffMod(nn.Module):
    """`torch.diff(x, n, dim)`: n-th order finite differences."""

    def __init__(self, n=1, dim=-1):
        super().__init__()
        self.n = n
        self.dim = dim

    def forward(self, x):
        return torch.diff(x, n=self.n, dim=self.dim)


test_suite.add((torch.tensor([1.0, 4.0, 9.0, 16.0, 25.0]),), DiffMod())
test_suite.add((torch.tensor([1.0, 4.0, 9.0, 16.0, 25.0]),), DiffMod(n=2))
test_suite.add(
    (torch.tensor([[1.0, 2.0, 4.0], [3.0, 1.0, -1.0]]),), DiffMod(dim=0)
)
test_suite.add(
    (torch.tensor([[1.0, 2.0, 4.0], [3.0, 1.0, -1.0]]),), DiffMod(dim=1)
)


class TrapezoidMod(nn.Module):
    """`torch.trapezoid(y, dx=, dim=)`: uniform-spacing integration."""

    def __init__(self, dx=1.0, dim=-1, use_trapz=False):
        super().__init__()
        self.dx = dx
        self.dim = dim
        self.use_trapz = use_trapz

    def forward(self, x):
        fn = torch.trapz if self.use_trapz else torch.trapezoid
        return fn(x, dx=self.dx, dim=self.dim)


test_suite.add((torch.tensor([1.0, 2.0, 4.0, 8.0]),), TrapezoidMod())
test_suite.add((torch.tensor([1.0, 2.0, 4.0, 8.0]),), TrapezoidMod(dx=0.5))
test_suite.add(
    (torch.tensor([[1.0, 2.0, 4.0], [3.0, 1.0, -1.0]]),),
    TrapezoidMod(dim=0),
)
test_suite.add(
    (torch.tensor([1.0, 2.0, 4.0, 8.0]),), TrapezoidMod(use_trapz=True)
)


class InnerMod(nn.Module):
    """`torch.inner(a, b)`: inner product along trailing axis."""

    def forward(self, a, b):
        return torch.inner(a, b)


test_suite.add(
    (torch.randn(3, 5), torch.randn(2, 5)),
    InnerMod(),
)
test_suite.add(
    (torch.randn(5, 7), torch.randn(3, 7)),
    InnerMod(),
)


class VdotMod(nn.Module):
    """`torch.vdot(a, b)`: 1-D dot product."""

    def forward(self, a, b):
        return torch.vdot(a, b)


test_suite.add(
    (torch.tensor([1.0, 2.0, 3.0]), torch.tensor([4.0, 5.0, 6.0])),
    VdotMod(),
)


class EntrMod(nn.Module):
    """`torch.special.entr(x)`: entropy term -x*log(x)."""

    def forward(self, x):
        return torch.special.entr(x)


test_suite.add(
    (torch.tensor([0.0, 0.1, 0.5, 1.0, 2.5]),),
    EntrMod(),
    inference_conditions=skip_khronos_interpreter,
)


class Xlog1pyMod(nn.Module):
    """`torch.special.xlog1py(x, y)`: x * log(1 + y), 0 at x=0."""

    def forward(self, x, y):
        return torch.special.xlog1py(x, y)


test_suite.add(
    (
        torch.tensor([0.0, 0.5, 1.0, 2.0, 0.0]),
        torch.tensor([0.5, 1.0, 0.1, -0.5, -0.99]),
    ),
    Xlog1pyMod(),
    inference_conditions=skip_khronos_interpreter,
)


class KronMod(nn.Module):
    """`torch.kron(a, b)`: 2-D Kronecker product."""

    def forward(self, a, b):
        return torch.kron(a, b)


test_suite.add(
    (torch.randn(2, 3), torch.randn(3, 2)),
    KronMod(),
)
test_suite.add(
    (torch.randn(2, 2), torch.randn(2, 2)),
    KronMod(),
)


class BlockDiagMod(nn.Module):
    """`torch.block_diag(*mats)`: rank-2 blocks only."""

    def forward(self, a, b, c):
        return torch.block_diag(a, b, c)


test_suite.add(
    (torch.randn(2, 2), torch.randn(3, 3), torch.randn(1, 2)),
    BlockDiagMod(),
    inference_conditions=skip_khronos_interpreter,
)


class CartesianProdMod(nn.Module):
    """`torch.cartesian_prod(*tensors)`: 1-D inputs only."""

    def __init__(self, k=2):
        super().__init__()
        self.k = k

    def forward(self, *xs):
        return torch.cartesian_prod(*xs)


test_suite.add(
    (torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0, 5.0])),
    CartesianProdMod(k=2),
)
test_suite.add(
    (
        torch.tensor([1.0, 2.0]),
        torch.tensor([3.0, 4.0]),
        torch.tensor([5.0, 6.0]),
    ),
    CartesianProdMod(k=3),
)


class DiagMod(nn.Module):
    """`torch.diag(x)`: offset 0 only."""

    def forward(self, x):
        return torch.diag(x)


test_suite.add(
    (torch.tensor([1.0, 2.0, 3.0, 4.0]),),
    DiagMod(),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (torch.randn(3, 3),),
    DiagMod(),
    inference_conditions=skip_khronos_interpreter,
)


class DiagflatMod(nn.Module):
    """`torch.diagflat(x)`: flatten + diag, offset 0 only."""

    def forward(self, x):
        return torch.diagflat(x)


test_suite.add(
    (torch.randn(2, 3),),
    DiagflatMod(),
    inference_conditions=skip_khronos_interpreter,
)


class DiagEmbedMod(nn.Module):
    """`torch.diag_embed(x)`: embed last axis as diagonal."""

    def forward(self, x):
        return torch.diag_embed(x)


test_suite.add(
    (torch.randn(2, 4),),
    DiagEmbedMod(),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (torch.randn(3, 2, 4),),
    DiagEmbedMod(),
    inference_conditions=skip_khronos_interpreter,
)


class BilinearMod(nn.Module):
    """`F.bilinear(x1, x2, weight, bias)`: rank-2 inputs."""

    def __init__(self, in1, in2, out, bias=True):
        super().__init__()
        self.bilinear = nn.Bilinear(in1, in2, out, bias=bias)

    def forward(self, x1, x2):
        return self.bilinear(x1, x2)


test_suite.add(
    (torch.randn(3, 4), torch.randn(3, 5)),
    BilinearMod(4, 5, 6),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (torch.randn(2, 3), torch.randn(2, 4)),
    BilinearMod(3, 4, 5, bias=False),
    inference_conditions=skip_khronos_interpreter,
)


class HingeEmbeddingLossMod(nn.Module):
    def __init__(self, margin=1.0, reduction="mean"):
        super().__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, input, target):
        return torch.nn.functional.hinge_embedding_loss(
            input, target, margin=self.margin, reduction=self.reduction
        )


test_suite.add(
    (torch.tensor([0.2, -0.5, 1.0, 1.5]), torch.tensor([1.0, -1.0, 1.0, -1.0])),
    HingeEmbeddingLossMod(),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (torch.tensor([0.2, -0.5, 1.0]), torch.tensor([1.0, -1.0, 1.0])),
    HingeEmbeddingLossMod(margin=0.5, reduction="sum"),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (torch.tensor([0.2, -0.5, 1.0]), torch.tensor([1.0, -1.0, 1.0])),
    HingeEmbeddingLossMod(reduction="none"),
    inference_conditions=skip_khronos_interpreter,
)


class TripletMarginLossMod(nn.Module):
    def __init__(self, margin=1.0, p=2.0, reduction="mean"):
        super().__init__()
        self.margin = margin
        self.p = p
        self.reduction = reduction

    def forward(self, a, p_, n):
        return torch.nn.functional.triplet_margin_loss(
            a,
            p_,
            n,
            margin=self.margin,
            p=self.p,
            reduction=self.reduction,
        )


_anc = torch.randn(3, 5)
_pos = _anc + 0.1 * torch.randn(3, 5)
_neg = torch.randn(3, 5) + 2.0
test_suite.add(
    (_anc, _pos, _neg),
    TripletMarginLossMod(),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (_anc, _pos, _neg),
    TripletMarginLossMod(margin=0.5, p=1.0, reduction="sum"),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (_anc, _pos, _neg),
    TripletMarginLossMod(reduction="none"),
    inference_conditions=skip_khronos_interpreter,
)
# frac, signbit, erfc, tanhshrink: simple decompositions.
test_suite.add(
    (torch.tensor([-2.7, -0.5, 0.0, 0.5, 1.7, 3.25]),),
    UnaryPrimitive(torch.frac),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (torch.tensor([-1.5, 0.0, 0.1, -0.1, 2.5]),),
    UnaryPrimitive(torch.signbit),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (torch.tensor([-2.0, -1.0, 0.0, 0.5, 1.0, 2.5]),),
    UnaryPrimitive(torch.erfc),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0]),),
    UnaryPrimitive(nn.functional.tanhshrink),
    inference_conditions=skip_khronos_interpreter,
)
# ldexp: int / float exponent (`other` may be either; PyTorch promotes
# `other` to float in the math).
test_suite.add(
    (
        torch.tensor([1.0, 2.0, 3.0, 4.0]),
        torch.tensor([0.0, 1.0, -1.0, 2.0]),
    ),
    BinaryPrimitive(torch.ldexp),
    inference_conditions=skip_khronos_interpreter,
)
# column_stack: 1-D inputs stack as columns of 2-D; 2-D inputs cat
# on dim 1.
test_suite.add(
    (
        [
            torch.tensor([1.0, 2.0, 3.0]),
            torch.tensor([4.0, 5.0, 6.0]),
            torch.tensor([7.0, 8.0, 9.0]),
        ],
    ),
    UnaryPrimitive(torch.column_stack),
    inference_conditions=skip_khronos_interpreter,
)
# renorm: re-normalise slices along `dim` so each has p-norm <=
# maxnorm. Use rows with mixed norms to exercise both branches
# (some > maxnorm, scaled; others <= maxnorm, untouched).
test_suite.add(
    (
        torch.tensor(
            [[3.0, 4.0], [0.5, 0.5], [-6.0, 8.0]],
        ),
    ),
    UnaryPrimitive(partial(torch.renorm, p=2, dim=0, maxnorm=2.0)),
    inference_conditions=skip_khronos_interpreter,
)
# logcumsumexp: numerically stable `log(cumsum(exp(x)))` over `dim`.
test_suite.add(
    (torch.tensor([[-2.0, 1.0, 0.5, 3.0], [4.0, -1.0, 2.0, 0.0]]),),
    UnaryPrimitive(partial(torch.logcumsumexp, dim=1)),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (torch.tensor([[-2.0, 1.0, 0.5, 3.0], [4.0, -1.0, 2.0, 0.0]]),),
    UnaryPrimitive(partial(torch.logcumsumexp, dim=0)),
    inference_conditions=skip_khronos_interpreter,
)
# pdist: pairwise distances within one tensor (1-D output of length
# N*(N-1)/2). Static-shape only.
test_suite.add(
    (torch.tensor([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0], [-2.0, 2.0]]),),
    UnaryPrimitive(partial(torch.pdist, p=2)),
    inference_conditions=skip_khronos_interpreter,
)


# Fused matmul family: addbmm (sum-bmm + bias), addmv (matrix-vector
# + bias), addr (outer product + bias). All accept `beta` / `alpha`
# scalars; defaults are 1.0.
test_suite.add(
    (
        torch.arange(6.0).reshape(2, 3),
        torch.arange(24.0).reshape(4, 2, 3),
        torch.arange(36.0).reshape(4, 3, 3),
    ),
    TernaryPrimitive(torch.addbmm),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (
        torch.arange(3.0),
        torch.arange(12.0).reshape(3, 4),
        torch.arange(4.0),
    ),
    TernaryPrimitive(torch.addmv),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (
        torch.arange(12.0).reshape(3, 4),
        torch.arange(3.0),
        torch.arange(4.0),
    ),
    TernaryPrimitive(torch.addr),
    inference_conditions=skip_khronos_interpreter,
)
# addcdiv: `self + value * (t1 / t2)` with non-zero divisor.
test_suite.add(
    (
        torch.tensor([1.0, 2.0, 3.0]),
        torch.tensor([1.0, -1.0, 0.5]),
        torch.tensor([2.0, 0.5, 1.0]),
    ),
    TernaryPrimitive(partial(torch.addcdiv, value=0.5)),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (
        torch.tensor([1.0, -2.0, 3.0]),
        torch.tensor([2.0, -3.0, -1.0]),
    ),
    BinaryPrimitive(torch.logaddexp),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (
        torch.tensor([1.0, -2.0, 3.0]),
        torch.tensor([2.0, -3.0, -1.0]),
    ),
    BinaryPrimitive(torch.logaddexp2),
    inference_conditions=skip_khronos_interpreter,
)
# copysign: |a| with sign(b). Mix signs incl. `b == +0` / `b == -0`
# (sign bit recovered through `1 / b`) and a negative NaN. A positive
# NaN `b` is a known divergence: tract can't see a NaN's sign.
# Built from bits per dtype: casting a NaN between float widths does not
# keep its sign on every PyTorch version (1.13 drops it for float16).
_COPYSIGN_NEG_NAN = {
    torch.float32: torch.tensor([-4194304], dtype=torch.int32).view(
        torch.float32
    ),
    torch.float16: torch.tensor([-512], dtype=torch.int16).view(torch.float16),
}
for _dtype in (torch.float32, torch.float16):
    test_suite.add(
        (
            torch.tensor([-1.5, 2.5, -3.0, 4.0, 5.0, -6.0, 7.0], dtype=_dtype),
            torch.cat(
                [
                    torch.tensor(
                        [2.0, -1.0, 0.0, -0.0, float("inf"), -float("inf")],
                        dtype=_dtype,
                    ),
                    _COPYSIGN_NEG_NAN[_dtype],
                ]
            ),
        ),
        BinaryPrimitive(torch.copysign),
        inference_conditions=skip_khronos_interpreter,
    )
# Integer `b` with zeros must not lower through an integer division.
test_suite.add(
    (torch.tensor([3, -4, 5, -6, 0]), torch.tensor([0, 0, -2, 7, -1])),
    BinaryPrimitive(torch.copysign),
    inference_conditions=skip_khronos_interpreter,
)
# Python-scalar `b`: float signed zero and integer constants.
for _other in (-0.0, -1, 0):
    test_suite.add(
        (torch.tensor([1.5, -2.0]),),
        UnaryPrimitive(partial(torch.copysign, other=_other)),
        inference_conditions=skip_khronos_interpreter,
    )
test_suite.add(
    (torch.tensor([-2.0, -0.5, 0.0, 0.5, 1.5, 3.0]),),
    UnaryPrimitive(torch.sinc),
    inference_conditions=skip_khronos_interpreter,
)
# channel_shuffle: (N, C, H, W) with C divisible by groups.
test_suite.add(
    (torch.arange(48.0).reshape(1, 8, 2, 3),),
    UnaryPrimitive(partial(nn.functional.channel_shuffle, groups=4)),
    inference_conditions=skip_khronos_interpreter,
)
# isclose: default atol=1e-8, rtol=1e-5; include exact match + small
# perturbation under tolerance.
test_suite.add(
    (
        torch.tensor([1.0, 2.0, 3.0, 1.00001]),
        torch.tensor([1.0, 2.001, 3.5, 1.0]),
    ),
    BinaryPrimitive(torch.isclose),
    inference_conditions=skip_khronos_interpreter,
)


# Exercise the four quadrants: signs of `y` (numerator) and `x`
# (denominator) sweep `{+, -}` independently, so PyTorch's atan2 hits
# both `(den > 0)` and `(den < 0, num >= 0)` and `(den < 0, num < 0)`
# branches. Pre-quadrant-aware-atan2.nnef this case diverged by pi.
test_suite.add(
    (
        torch.tensor([[0.5, -0.5, -1.5], [1.5, 0.5, -0.5]]),
        torch.tensor([[1.0, -1.0, -1.0], [-1.0, 1.0, -1.0]]),
    ),
    BinaryPrimitive(torch.atan2),
    inference_conditions=skip_khronos_interpreter,
)


# Elementwise math: exp2, hypot, xlogy, heaviside, fmax, fmin.
test_suite.add(
    (torch.tensor([-2.0, -1.0, 0.0, 0.5, 1.0, 2.5]),),
    UnaryPrimitive(torch.exp2),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (
        torch.tensor([[3.0, -4.0, 5.0], [0.0, 1.5, -2.5]]),
        torch.tensor([[4.0, 3.0, 12.0], [0.0, -2.0, 6.0]]),
    ),
    BinaryPrimitive(torch.hypot),
    inference_conditions=skip_khronos_interpreter,
)
# xlogy: include `x==0` so the special-case branch fires (PyTorch
# returns 0 there even when `log(y)` is nan/-inf).
test_suite.add(
    (
        torch.tensor([0.0, 1.0, 2.0, 0.5, 0.0]),
        torch.tensor([0.0, 2.0, 1.0, 4.0, 5.0]),
    ),
    BinaryPrimitive(torch.xlogy),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (
        torch.tensor([-1.0, 0.0, 2.0, -3.0, 0.0]),
        torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5]),
    ),
    BinaryPrimitive(torch.heaviside),
    inference_conditions=skip_khronos_interpreter,
)
# fmax / fmin propagate NaN from the *non*-NaN operand: torch.fmax(NaN, x)
# returns x, unlike torch.max which returns NaN. Test with both finite
# and NaN inputs.
test_suite.add(
    (
        torch.tensor([1.0, float("nan"), 3.0, float("nan")]),
        torch.tensor([2.0, 5.0, float("nan"), float("nan")]),
    ),
    BinaryPrimitive(torch.fmax),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    (
        torch.tensor([1.0, float("nan"), 3.0, float("nan")]),
        torch.tensor([2.0, 5.0, float("nan"), float("nan")]),
    ),
    BinaryPrimitive(torch.fmin),
    inference_conditions=skip_khronos_interpreter,
)

test_suite.add(
    (torch.rand(6, 2)),
    UnaryPrimitive(torch.expm1),
    inference_conditions=skip_khronos_interpreter,  # unssuported
)

test_suite.add(
    (torch.rand(6, 2), torch.rand(6, 2)),
    BinaryPrimitive(torch.fmod),
    inference_conditions=skip_khronos_interpreter,  # unssuported
)

test_suite.add(
    torch.rand(1, 3, 32, 32, 32),
    nn.AdaptiveAvgPool3d(32),
    inference_conditions=skip_khronos_interpreter,
)

test_suite.add(
    torch.rand(1, 3, 32, 32),
    nn.AdaptiveAvgPool2d(32),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    torch.rand(1, 3, 32),
    nn.AdaptiveMaxPool1d(32),
    inference_conditions=skip_khronos_interpreter,
)
if torch_version() >= "1.13.0":
    var_kwargs = {}
    if torch_version() >= "2.0.0":
        var_kwargs["correction"] = 0
    else:
        var_kwargs["unbiased"] = False
    test_suite.add(
        torch.arange(10).float(),
        UnaryPrimitive(partial(torch.var, **var_kwargs)),
        inference_conditions=skip_khronos_interpreter,
    )

if False:  # tract not support variable filter and bias yet
    conv_dim = 1
    test_suite.add(
        (
            # input, weight, bias
            torch.rand(1, 10, 5),
            torch.rand(1, 10, 3),
            torch.rand(1),
        ),
        TernaryPrimitive(
            partial(
                torch.convolution,
                stride=tuple([1] * conv_dim),
                padding=tuple([1] * conv_dim),
                dilation=tuple([1] * conv_dim),
                transposed=False,
                output_padding=tuple([1] * 1),
                groups=1,
            )
        ),
        inference_conditions=skip_khronos_interpreter,
    )

# The following fail to be jitted even if working in Python land:
# test_suite.add(
#     torch.arange(2).float(),
#     TensorFnPrimitive("fill_", {"value": False}),
#     inference_conditions=skip_khronos_interpreter,
# )

test_suite.add(
    torch.arange(2).float(),
    TensorFnPrimitive("fill_", {"value": 5}),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    torch.arange(2),
    TensorFnPrimitive("fill_", {"value": 5}),
    inference_conditions=skip_khronos_interpreter,
)

test_suite.add(
    (torch.arange(2).float(), torch.arange(2).float() + 1.0),
    BinaryPrimitive(torch.maximum),
    inference_conditions=skip_khronos_interpreter,
)

test_suite.add(
    (torch.arange(2).float(), torch.arange(2).float() + 1.0),
    BinaryPrimitive(torch.minimum),
    inference_conditions=skip_khronos_interpreter,
)

test_suite.add(
    (torch.tensor([True, True]), torch.tensor([False, True])),
    BinaryPrimitive(torch.logical_xor),
    inference_conditions=skip_khronos_interpreter,
)
test_suite.add(
    torch.rand(2, 3),
    TensorFnPrimitive("repeat", kwargs={}, args=([1, 2, 1],)),
    inference_conditions=skip_khronos_interpreter,
)

test_suite.add(
    torch.arange(1, 5, dtype=torch.float32).view(1, 1, 2, 2),
    UnaryPrimitive(torch.nn.UpsamplingNearest2d(scale_factor=2)),
    inference_conditions=skip_khronos_interpreter,
)

test_suite.add(
    torch.arange(1, 2 * 3 * 4 * 5 + 1, dtype=torch.float32).view(2, 3, 4, 5),
    UnaryPrimitive(torch.nn.UpsamplingNearest2d(scale_factor=2)),
    inference_conditions=skip_khronos_interpreter,
)

inp = torch.tensor([float("nan"), 1.0, -1.0, float("inf"), -float("inf")])
for fn_name in ["isnan", "isinf", "isposinf", "isneginf"]:
    test_suite.add(
        inp,
        UnaryPrimitive(TensorFnPrimitive(fn_name)),
        inference_conditions=combine_conditions(
            [skip_khronos_interpreter, cond_tract_gt_0_22_0]
        ),
    )

# test mixed type binary ops
inp0 = torch.tensor([55.0, 1.0, -1.0, float("inf")])
inp1 = torch.tensor([False, True, False, True])
for fn_name in [
    "ge",
    "le",
    "gt",
    "lt",
    "logical_and",
    "logical_or",
    "max",
    "min",
]:
    test_suite.add(
        (inp0, inp1),
        BinaryPrimitive(getattr(torch, fn_name)),
        inference_conditions=skip_khronos_interpreter,
    )


inp1 = torch.tensor([False, True, False, True])
test_suite.add(
    inp1,
    UnaryPrimitive(torch.zeros_like),
    inference_conditions=skip_khronos_interpreter,
)  # should output bool tensor of FALSE


for op in [
    TensorFnPrimitive("any", {"dim": 1}),
    TensorFnPrimitive("all", {"dim": 1}),
]:
    test_suite.add(
        torch.tensor(
            [[True, False, True], [True, True, True], [False, False, False]]
        ),
        UnaryPrimitive(op),
        inference_conditions=combine_conditions(
            [skip_khronos_interpreter, cond_tract_gt_0_22_0]
        ),
    )


def test_should_create_an_identity_graph():
    inference_target = TractNNEF.latest()
    with tempfile.TemporaryDirectory() as tmpdir:
        export_path = Path(tmpdir) / "model.nnef"
        test_input = torch.rand(1, 10, 100)
        model = nn.Dropout()
        _ = export_model_to_nnef(
            model=model,
            args=test_input,
            file_path_export=export_path,
            input_names=["input"],
            output_names=["output"],
            log_level=log.WARNING,
            inference_target=inference_target,
        )


def test_should_fail_since_false_output():
    inference_target = TractNNEF.latest()
    with tempfile.TemporaryDirectory() as tmpdir:
        test_input = torch.rand(1, 10, 100)
        model = nn.Sequential(nn.Conv1d(10, 20, 3))
        export_path = Path(tmpdir) / "model.nnef"
        inputs_npz = Path(tmpdir) / "inputs.npz"
        outputs_npz = Path(tmpdir) / "outputs.npz"

        test_output = model(test_input)
        exported_path = export_model_to_nnef(
            model=model,
            args=test_input,
            file_path_export=export_path,
            compression_level=1,
            input_names=["input"],
            output_names=["output"],
            log_level=log.WARNING,
            inference_target=inference_target,
        )

        np.savez(inputs_npz, input=test_input.detach().numpy())
        np.savez(
            outputs_npz,
            output=test_output.detach().numpy() + 1,  # force FAIL
        )
        assert not inference_target.tract_cli.assert_io(
            exported_path,
            inputs_npz,
            outputs_npz,
            raise_exception=False,
        ), f"SHOULD fail tract io check with {model}"


@pytest.mark.parametrize(
    "id,test_input,model,inference_target",
    test_suite.test_samples,
    ids=test_suite.ids,
)
def test_primitive_export(id, test_input, model, inference_target):
    """Test simple aten PyTorch core."""
    if isinstance(model, nn.LSTM):
        single = isinstance(test_input, torch.Tensor)
        x = test_input if single else test_input[0]
        if x.shape[0 if model.batch_first else 1] == 1:
            skip_if_torch_lstm_batch_one_broken()
    check_model_io_test(
        model=model, test_input=test_input, inference_target=inference_target
    )
