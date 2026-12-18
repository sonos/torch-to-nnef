"""Tract ggml block formats (Q8_0, K-quants): packing, tract execution."""

import hashlib
import math
import re
import tarfile
from functools import partial

import pytest
import torch
from torch import nn

from torch_to_nnef.compress import (
    DEFAULT_COMPRESSION_REGISTRY,
    dynamic_load_registry,
    quantize_weights_ggml_IQ2_S,
    quantize_weights_ggml_Q4_K,
    quantize_weights_ggml_Q5_K,
    quantize_weights_ggml_Q6_K,
    quantize_weights_min_max_Q8_0,
)
from torch_to_nnef.exceptions import (
    T2NErrorImpossibleQuantization,
    T2NErrorMisuse,
    T2NErrorNotImplemented,
)
from torch_to_nnef.export import export_model_to_nnef
from torch_to_nnef.inference_target import KhronosNNEF, TractNNEF
from torch_to_nnef.nnef_io.tensor import DatBinHeader
from torch_to_nnef.tensor.offload import OffloadedTensor
from torch_to_nnef.tensor.quant import (
    QScaleQ8_0,
    QTensor,
    QTensorTractIQ2_S,
    QTensorTractQ4_K,
    QTensorTractQ5_K,
    QTensorTractQ6_K,
    QTensorTractQ8_0,
    fp_to_tract_iq2_s,
    fp_to_tract_q4_0_with_min_max_calibration,
    fp_to_tract_q4_k,
    fp_to_tract_q5_k,
    fp_to_tract_q6_k,
    fp_to_tract_q8_0_with_min_max_calibration,
    qtract_ggml,
)
from torch_to_nnef.tensor.quant._iq2_s_grid import KGRID_2BIT_1024
from torch_to_nnef.tensor.quant.qtract_ggml import (
    _iq2_s_search,
    ggml_make_qx_quants,
    ggml_nearest_int,
    ggml_seq_sum,
    ggml_sqrt,
    round_half_away,
)

from .test_qtensor import check_tensor_in_nnef_archive
from .utils import (
    TRACT_INFERENCES_TO_TESTS_APPROX,
    TRACT_INFERENCES_TO_TESTS_EXACT,
    check_model_io_test,
    check_offload_state_write,
    check_rejects_old_tract,
    skipif_limited_offload_support,
    skipif_unsupported_qtensor,
    skipif_unsupported_tensor_updater,
    tract_target,
    tract_versions_just_at_or_above,
    tract_versions_just_below,
)

pytestmark = skipif_unsupported_qtensor


def _ggml_ramp(length: int, zeros: int) -> torch.Tensor:
    """Ramp of tract `ggml_k` tests over [-2, 2] with leading zeros."""
    return torch.tensor(
        [
            0.0 if i < zeros else (((i * 17 + 3) % 41) - 20.0) / 10.0
            for i in range(length)
        ],
        dtype=torch.float32,
    )


def _f32_bits(value: torch.Tensor) -> int:
    return int(value.reshape(1).view(torch.int32)) & 0xFFFFFFFF


def _tract_bytes(qtensor) -> bytes:
    return qtensor._build_binary_dat_content(TractNNEF.latest())


def _check_ggml_reference(fp_to_qtensor, data, expected_hex: str, values):
    """Check packed bytes and dequant f32 bits against llama.cpp ones."""
    qtensor = fp_to_qtensor(data.reshape(1, -1))
    assert _tract_bytes(qtensor).hex() == expected_hex
    deq = qtensor.decompress()
    for ix, bits in values:
        assert _f32_bits(deq[0, ix]) == bits, ix


def _check_ggml_dat_content_layout(tmp_path, qtensor, item_type):
    """Check a ggml block `.dat` is the header + packed ggml blocks."""
    qtensor_cls = type(qtensor)
    qtensor.write_in_file(tmp_path, "weight", TractNNEF.latest())
    with (tmp_path / "weight.dat").open("rb") as fh:
        header = DatBinHeader.from_dat_file(fh)
        content = fh.read()
    n_blocks = qtensor.numel() // qtensor_cls.BLOCK_LEN
    assert header.torch_dtype_or_custom == item_type
    assert header.item_type_vendor == DatBinHeader.TRACT_ITEM_TYPE_VENDOR
    assert header.dims[: header.rank] == list(qtensor.shape)
    assert header.bits_per_item == 2**32 - 1
    assert header.data_size_bytes == len(content)
    assert len(content) == n_blocks * qtensor_cls.BLOCK_BYTES
    assert content == _tract_bytes(qtensor)


def _check_ggml_decompress_matches_reference(fp_to_qtensor, fp_tensor):
    """Codes have the float shape, decompress casts the f32 dequant."""
    qtensor = fp_to_qtensor(fp_tensor)
    assert qtensor.shape == fp_tensor.shape
    assert qtensor.numel() == fp_tensor.numel()
    assert qtensor.decompress_to_u8().shape == fp_tensor.shape
    # calibration codes (kept by `_from_codes`) are the scheme codes
    assert torch.equal(
        qtensor.decompress_to_u8(),
        qtensor.qscheme.quantize_as_u8(fp_tensor.float()),
    )
    # always quantized from f32, then dequantized in f32 and casted
    f32_qtensor = fp_to_qtensor(fp_tensor.float())
    assert torch.equal(
        qtensor.decompress_to_u8(), f32_qtensor.decompress_to_u8()
    )
    deq = qtensor.decompress()
    assert deq.dtype == fp_tensor.dtype
    assert torch.equal(deq, f32_qtensor.decompress().to(fp_tensor.dtype))


def _ggml_lcg_cases(n_values: int, seed: int = 7):
    """Deterministic inputs (no torch RNG) of the llama.cpp fixtures."""
    state = seed
    uni = []
    for _ in range(n_values * 4):
        state = (state * 1103515245 + 12345) % (1 << 31)
        uni.append(state / (1 << 31))
    u = torch.tensor(uni, dtype=torch.float64).reshape(4, n_values)
    normal = (u[0] + u[1] + u[2] - 1.5) * 2.0
    cases = {
        "normal": normal,
        "sparse": torch.where(u[3] < 0.1, normal, torch.zeros_like(normal)),
        "positive": u[2],
        "heavy": normal * normal * normal,
    }
    return {k: v.to(torch.float32) for k, v in cases.items()}


# SHA-256 of llama.cpp `quantize_row_*_ref` bytes (ggml-quants.c built
# with -ffp-contract=off) of `_ggml_lcg_cases(64 * 256)`: unlike the ramp
# vectors, these cover ties of the scale searches
GGML_LLAMA_CPP_SHA256 = {
    "Q4_K": {
        "normal": (
            "298f743eccedd95ff88eb1c633eb2fdd0e11d6797e7cb8a4d893e6eea4739872"
        ),
        "sparse": (
            "2b548c844ca0caf3fbe8de8a255c40779fb961421379e03e3c8bd4ec94fb78a5"
        ),
        "positive": (
            "43c19b60612d4d86d042ef2501aff879cadc900023d37f9166caeafca1ae14e6"
        ),
        "heavy": (
            "5dfcb461fb9367b40858fc2664809605b7a73abedcbe682402ab127ee8424449"
        ),
    },
    "Q8_0": {
        "normal": (
            "af26ee528dba447f22d5c660861b63ad646d4f7e63e3338b3e5a2d9aa27ae288"
        ),
        "sparse": (
            "d5860ea02e7353a483097fa45a70a583fa6fed23cbb291b6a939db529f4c7524"
        ),
        "positive": (
            "3663df90198d7845d36bddf6417f669d9fe8990c02f3cd6e8b31376597e0b6d6"
        ),
        "heavy": (
            "57c055ca1fbe8b4f7c5b0a71286ab0ad93d2df4d24a07d2204805c06f13c8f18"
        ),
    },
    "Q5_K": {
        "normal": (
            "11e64dff548a2650304b6b70509dd1a10f860617d95a8a5bf0b44717408b8181"
        ),
        "sparse": (
            "7c95be149871262df8f1da3f89145acdb8662e347e967a00a47d1b66db09102b"
        ),
        "positive": (
            "a5f617f56d5466a763dc5c67ea911f99362fd4d8a62b372cf189640f6e4e58f0"
        ),
        "heavy": (
            "b6f668e2012ddfe6bf63b24145bd745b6cdf3fc6056baa3aa2ec9129c1e9e432"
        ),
    },
    "Q6_K": {
        "normal": (
            "4c3361e4fea00945dafcb58ffcca683d69e9f0eeaeb86be9524c6d8c1c8f4be1"
        ),
        "sparse": (
            "b15eaf8d6d6977bd7b4caa7bb74bc55c90e0ae443db2b49720084dbac353e8e6"
        ),
        "positive": (
            "95fbb46e4d18f96ff912151ef2b8682d32180fa0512157205b91fbf9accbda61"
        ),
        "heavy": (
            "58814b856c6c84d60c8ee0c07022808af4e3ae4b18f89cc60086663c35e5fc6c"
        ),
    },
    # `quantize_iq2_s` without importance matrix (after `iq2xs_init_impl`)
    "IQ2_S": {
        "normal": (
            "6b19ee1890dca588a8fe59e3dc1f9c667faa536e29aa13868a6ea3f4d003ecc2"
        ),
        "sparse": (
            "811e5eda4bb71145ca44dcf97db969e9c710ef79d45bdd1feb01dfd91654b9d8"
        ),
        "positive": (
            "655a01d54a3dc2881ae9cdf512d26794dc9fc6938c0903efe450ab1f3184dd6b"
        ),
        "heavy": (
            "9ebca7226f7ad8ec90dc5cba3b15d669496b04b4560f8be50d0b5d1caba4bfe6"
        ),
    },
}


def _check_ggml_llama_cpp_hashes(fp_to_qtensor, format_name: str):
    for name, values in _ggml_lcg_cases(64 * 256).items():
        qtensor = fp_to_qtensor(values.reshape(64, 256))
        digest = hashlib.sha256(_tract_bytes(qtensor)).hexdigest()
        assert digest == GGML_LLAMA_CPP_SHA256[format_name][name], name


def _ggml_invalid_weights(block_len: int):
    """Weights any ggml block format must reject (shape, dtype, values)."""
    return [
        pytest.param(torch.ones(block_len), id="rank1"),
        pytest.param(torch.ones(1, 1, 1, 1, block_len), id="rank5"),
        pytest.param(torch.ones(2, block_len // 2), id="incomplete_block"),
        pytest.param(
            torch.ones(2, block_len, dtype=torch.int32), id="non_floating"
        ),
        pytest.param(torch.empty(0, block_len), id="empty"),
        pytest.param(torch.full((2, block_len), float("nan")), id="nan"),
        pytest.param(torch.full((2, block_len), float("inf")), id="inf"),
    ]


# Q8_0 #####################################################################

# ramp vectors of tract v0.23.10 linalg/src/frame/block_quant/q8_0.rs
# tests (llama.cpp quantize_row_q8_0_ref / dequantize_row_q8_0)
Q8_0_GGML_REFS = [
    (
        0,
        "082494006cd440a7137fe753ba268efa66cd39a10d79e04cb42087f35fc7339a0672",
        [(0, 0xBFD9B000), (8, 0xBEC99000), (31, 0x3FE5C800)],
    ),
    (
        8,
        "a9230000000000000000e557b62888f96bcb3c9c0d7fdf50b02181f364c435950778",
        [(0, 0), (8, 0xBECED300), (31, 0x3FE5CE00)],
    ),
    (32, "00" * 34, [(0, 0)]),
]


@pytest.mark.parametrize("zeros,expected_hex,values", Q8_0_GGML_REFS)
def test_q80_matches_ggml_reference(tmp_path, zeros, expected_hex, values):
    ramp = _ggml_ramp(32, zeros)
    _check_ggml_reference(
        fp_to_tract_q8_0_with_min_max_calibration, ramp, expected_hex, values
    )
    # same bytes through the `.dat` writer
    qtensor = fp_to_tract_q8_0_with_min_max_calibration(ramp.reshape(1, 32))
    qtensor.write_in_file(tmp_path, "weight", TractNNEF.latest())
    assert (tmp_path / "weight.dat").read_bytes()[128:].hex() == expected_hex


def test_q80_matches_llama_cpp_on_random_blocks():
    _check_ggml_llama_cpp_hashes(
        fp_to_tract_q8_0_with_min_max_calibration, "Q8_0"
    )


def test_round_half_away_matches_c_roundf():
    below_half = float(torch.tensor(0.5).nextafter(torch.tensor(0.0)))
    values = torch.tensor([0.5, 1.5, 2.5, 126.5, below_half, 1.0, 0.0])
    expected = torch.tensor([1.0, 2.0, 3.0, 127.0, 0.0, 1.0, 0.0])
    assert torch.equal(round_half_away(values), expected)
    assert torch.equal(round_half_away(-values), -expected)


def test_q80_rounds_half_away_from_zero():
    # absmax 127 gives d = 1: codes are the rounded values themselves,
    # exact ties round away from zero (not to even like torch.round)
    below_half = float(torch.tensor(0.5).nextafter(torch.tensor(0.0)))
    halves = torch.arange(14, dtype=torch.float32) * 9 + 0.5
    block = torch.cat(
        [
            torch.tensor([127.0, -127.0, below_half, -below_half]),
            torch.stack([halves, -halves], dim=1).reshape(-1),
        ]
    )
    qtensor = fp_to_tract_q8_0_with_min_max_calibration(block.reshape(1, 32))
    assert torch.equal(qtensor.qscheme.scale, torch.ones(1, 1).half())
    codes = qtensor.decompress_to_u8().reshape(-1).to(torch.int16) - 128
    expected = torch.cat(
        [
            torch.tensor([127, -127, 0, 0]),
            torch.stack([halves + 0.5, -halves - 0.5], dim=1).reshape(-1),
        ]
    ).to(torch.int16)
    assert torch.equal(codes, expected)


def test_q80_scheme_falls_back_to_stored_scale():
    # scales not equal to f16(absmax / 127) of their block (external
    # calibration): codes use the stored f16 scale itself
    gen = torch.Generator().manual_seed(0)
    fp_tensor = torch.randn(4, 64, generator=gen)
    blocks = fp_tensor.reshape(8, 32)
    d_ggml = blocks.abs().amax(dim=1, keepdim=True) / 127
    scale = d_ggml.half().clone()
    scale[1] *= 2  # coarser scale
    scale[2] = -scale[2]  # negative scale
    scale[3] = 0.0  # erased block
    qscheme = QScaleQ8_0(group_size=32, scale=scale, n_bits=8)
    qtensor = QTensorTractQ8_0(
        fp_tensor, qscheme=qscheme, dequant_to_dtype=torch.float32
    )
    codes = qtensor.decompress_to_u8().reshape(8, 32).to(torch.int16) - 128
    exact = [0, 4, 5, 6, 7]  # blocks with the min max scale
    d_f32 = scale.float()
    d_f32[exact] = d_ggml[exact]
    inv_d = torch.where(d_f32 == 0, torch.zeros_like(d_f32), 1.0 / d_f32)
    expected = round_half_away(blocks * inv_d).clamp(-127, 127)
    assert torch.equal(codes, expected.to(torch.int16))
    assert (codes[1].abs() <= 64).all() and (codes[3] == 0).all()
    deq = qtensor.decompress().reshape(8, 32)
    assert torch.equal(deq, codes.float() * scale.float())
    # the negative scale still reconstructs the weights
    assert ((deq[2] - blocks[2]).abs() <= d_ggml[2] * 0.502).all()
    # blocks with the min max scale match the factory ones
    ref = fp_to_tract_q8_0_with_min_max_calibration(fp_tensor)
    assert torch.equal(deq[exact], ref.decompress().reshape(8, 32)[exact])


@pytest.mark.parametrize("percentile", [1.0, 0.9])
def test_q80_chunked_calibration_matches_single_chunk(monkeypatch, percentile):
    gen = torch.Generator().manual_seed(0)
    fp_tensor = torch.randn(10, 96, generator=gen)
    fp_tensor[3] *= 1e-9  # negligible underflow blocks across chunks
    ref = fp_to_tract_q8_0_with_min_max_calibration(fp_tensor, percentile)
    monkeypatch.setattr(qtract_ggml, "GGML_CHUNK_BLOCKS", 7)
    qtensor = fp_to_tract_q8_0_with_min_max_calibration(fp_tensor, percentile)
    assert torch.equal(qtensor.qscheme.scale, ref.qscheme.scale)
    assert torch.equal(qtensor.decompress_to_u8(), ref.decompress_to_u8())
    assert torch.equal(
        qtensor.qscheme.quantize_as_u8(fp_tensor),
        ref.qscheme.quantize_as_u8(fp_tensor),
    )
    assert _tract_bytes(qtensor) == _tract_bytes(ref)


def test_q80_dat_content_layout(tmp_path):
    fp_tensor = torch.randn(3, 64)
    fp_tensor[1, 32:] = 0.0  # all zero block
    qtensor = fp_to_tract_q8_0_with_min_max_calibration(fp_tensor)
    assert qtensor.u8_blob.shape == (3, 64)
    _check_ggml_dat_content_layout(
        tmp_path, qtensor, DatBinHeader.TractCustomTypes.Q80
    )
    # ggml block_q8_0: positive d = absmax / 127, int8 codes in [-127, 127]
    blocks = torch.frombuffer(
        bytearray(_tract_bytes(qtensor)), dtype=torch.uint8
    ).reshape(6, 34)
    d = blocks[:, :2].contiguous().view(torch.float16).reshape(-1)
    expected_d = fp_tensor.reshape(6, 32).abs().amax(dim=1) / 127
    assert torch.equal(d, expected_d.to(torch.float16))
    assert torch.equal(d, qtensor.qscheme.scale.reshape(-1))
    codes = blocks[:, 2:].contiguous().view(torch.int8)
    assert codes.min() >= -127
    assert (codes[3] == 0).all() and d[3] == 0
    # u8 storage holds the codes offset by 128
    assert torch.equal(
        qtensor.decompress_to_u8().reshape(6, 32).to(torch.int16) - 128,
        codes.to(torch.int16),
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_q80_dequant_round_trip_error_bounded(seed):
    gen = torch.Generator().manual_seed(seed)
    # rows of very different magnitudes, with d in f16 normal range
    # (subnormal d loses relative precision, like in ggml and tract)
    fp_tensor = torch.randn(16, 128, generator=gen) * 10 ** torch.linspace(
        -1, 3, 16
    ).reshape((16, 1))
    deq = fp_to_tract_q8_0_with_min_max_calibration(fp_tensor).decompress()
    blocks = fp_tensor.reshape((-1, 32))
    # half a step of the f16 rounded scale, plus its f16 rounding error
    step = blocks.abs().amax(dim=1, keepdim=True) / 127
    err = (deq - fp_tensor).abs().reshape((-1, 32))
    assert (err <= step * 0.502 + blocks.abs() * 2**-10).all()
    zeros = fp_to_tract_q8_0_with_min_max_calibration(torch.zeros(2, 32))
    assert torch.equal(zeros.decompress(), torch.zeros(2, 32))


@pytest.mark.parametrize("percentile", [1.0, 0.9])
def test_q80_percentile_clamps_outliers(percentile):
    fp_tensor = torch.randn(64, 64)
    fp_tensor[:, 0] = -10.0  # outliers clamped if percentile < 1
    fp_tensor[:, 1] = 10.0
    qtensor = fp_to_tract_q8_0_with_min_max_calibration(
        fp_tensor, percentile=percentile
    )
    codes = qtensor.decompress_to_u8().to(torch.int16) - 128
    assert codes.min() >= -127 and codes.max() <= 127
    deq = qtensor.decompress()
    assert torch.equal(deq[:, 0], -deq[:, 1])
    if percentile < 1.0:
        assert (deq[:, 1] < 10.0).all()
    else:
        assert torch.allclose(deq[:, 1], fp_tensor[:, 1], rtol=1e-3)


@pytest.mark.parametrize("shape", [(2, 128), (2, 4, 32), (2, 2, 2, 32)])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.float32, torch.bfloat16]
)
def test_q80_decompress_matches_reference(shape, dtype):
    gen = torch.Generator().manual_seed(0)
    fp_tensor = torch.randn(shape, generator=gen).to(dtype)
    _check_ggml_decompress_matches_reference(
        fp_to_tract_q8_0_with_min_max_calibration, fp_tensor
    )


@pytest.mark.parametrize(
    "weight",
    _ggml_invalid_weights(32)
    + [
        # absmax / 127 > 65504
        pytest.param(torch.full((2, 32), 1e9), id="overflow"),
        # nonzero block whose d rounds to 0 in f16
        pytest.param(torch.full((2, 32), 1e-10), id="underflow"),
        # erased block magnitude above f16 precision of the tensor max
        pytest.param(
            torch.cat([torch.full((1, 32), 2e-6), torch.full((1, 32), 1e-3)]),
            id="relative_underflow",
        ),
    ],
)
def test_q80_rejects_invalid_weights(weight):
    with pytest.raises(T2NErrorImpossibleQuantization):
        fp_to_tract_q8_0_with_min_max_calibration(weight)


def test_q80_keeps_negligible_underflow_blocks_as_zeros(caplog):
    # like llama.cpp and tract, blocks far below f16 scales resolution
    # quantize to zeros
    fp_tensor = torch.randn(8, 64, generator=torch.Generator().manual_seed(0))
    fp_tensor[3] *= 1e-9
    with caplog.at_level("WARNING"):
        qtensor = fp_to_tract_q8_0_with_min_max_calibration(fp_tensor)
    assert "2 nonzero block(s) dequantize to zeros" in caplog.text
    deq = qtensor.decompress()
    assert torch.equal(deq[3], torch.zeros(64))
    assert (deq[:3] != 0).any()


@pytest.mark.parametrize(
    "version",
    ["0.22.1"] + tract_versions_just_below(QTensorTractQ8_0.MIN_TRACT_VERSION),
)
def test_q80_rejects_old_tract(tmp_path, caplog, version):
    qtensor = fp_to_tract_q8_0_with_min_max_calibration(torch.randn(2, 32))
    check_rejects_old_tract(tmp_path, caplog, qtensor, version)
    assert "Older tract reads item type 0x3080 as Q8_1." in caplog.text


@pytest.mark.parametrize(
    "version",
    tract_versions_just_at_or_above(QTensorTractQ8_0.MIN_TRACT_VERSION),
)
def test_q80_offload_state_write(tmp_path, version):
    check_offload_state_write(
        tmp_path,
        fp_to_tract_q8_0_with_min_max_calibration(torch.randn(4, 64)),
        tract_target(version),
    )


@pytest.mark.parametrize(
    "inference_target",
    [
        i
        for i in TRACT_INFERENCES_TO_TESTS_EXACT
        if i.version >= QTensorTractQ8_0.MIN_TRACT_VERSION
    ],
)
# f16 CPU embedding (index_select) works on torch 1.x: like Q4_0/Q8_1 tests
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_quantize_with_tract_q8_0_embedding(inference_target, dtype):
    """Q8_0 is only supported by tract on embedding/gathering."""
    with torch.no_grad():
        test_input = torch.arange(6)
        test_input[:3] = 3
        model = nn.Embedding(6, 64).eval().to(dtype)
        q_tensor = fp_to_tract_q8_0_with_min_max_calibration(
            torch.randn(6, 64).to(dtype)
        )
        assert q_tensor.decompress().dtype == dtype
        model.weight = nn.Parameter(q_tensor, requires_grad=False)
        check_model_io_test(
            model=model,
            test_input=test_input,
            inference_target=inference_target,
            callback_post_export=partial(
                check_tensor_in_nnef_archive,
                labels={"weight": {"dtype": DatBinHeader.TractCustomTypes.Q80}},
            ),
        )


def test_compress_min_max_q8_0_embeddings_only_quantize_embeddings():
    model = nn.Sequential(nn.Embedding(10, 64), nn.Linear(64, 32))
    tied = nn.Sequential(nn.Embedding(10, 64), nn.Linear(64, 10, bias=False))
    tied[1].weight = tied[0].weight
    registry = dynamic_load_registry(DEFAULT_COMPRESSION_REGISTRY)

    registry["min_max_q8_0_embeddings"](model)
    assert isinstance(model[0].weight, QTensorTractQ8_0)
    assert not isinstance(model[1].weight, QTensor)

    # weight shared with a Linear that is not requested stays float
    registry["min_max_q8_0_embeddings"](tied)
    assert not isinstance(tied[0].weight, QTensor)

    with pytest.raises(T2NErrorMisuse):
        quantize_weights_min_max_Q8_0(
            nn.Sequential(nn.Embedding(10, 64), nn.Linear(64, 32)),
            to_quantize_module_classes=(nn.Conv1d,),
        )


# Q4_K #####################################################################

# ramp vectors of tract v0.23.10 linalg/src/frame/block_quant/ggml_k.rs
# tests (llama.cpp quantize_row_q4_K_ref / dequantize_row_q4_K)
Q4_K_GGML_REFS = [
    (
        0,
        "4e1c2028fefefffcfbfefdfeddbdfede51c73e950b72d84fa61c83ea50c72d94fb"
        "62d83fa51c73e950b72d84fa61c83ee950b72d94fa61d83ea50c73e940b62d84fa"
        "61c73ea50b72d94fb61c83fa51c762d94fa61d73ea51b72e95fb62c83fa60c73ea"
        "40b72e84fb51c83f950c73d940fb62c83f950c73d940b71d84ea51c83e950c62d9"
        "4fa61d84ea51b72e95fb62d9",
        [(0, 0xBFD20380), (32, 0xBF31E300), (255, 0x3FB61280)],
    ),
    (
        32,
        "4e1c2028c0fefffcc0fefdfeddbdfede50c030900070d040a01080e050c02090f0"
        "60d030a01070e050b02080f060c030e950b72d94fa61d83ea50c73e940b62d84fa"
        "61c73ea50b72d94fb61c83fa51c762d94fa61d73ea51b72e95fb62c83fa60c73ea"
        "40b72e84fb51c83f950c73d940fb62c83f950c73d940b71d84ea51c83e950c62d9"
        "4fa61d84ea51b72e95fb62d9",
        [(0, 0), (32, 0xBF31E300), (255, 0x3FB61280)],
    ),
    (256, "00" * 144, [(0, 0)]),
]


@pytest.mark.parametrize("zeros,expected_hex,values", Q4_K_GGML_REFS)
def test_q4k_matches_ggml_reference(zeros, expected_hex, values):
    _check_ggml_reference(
        fp_to_tract_q4_k, _ggml_ramp(256, zeros), expected_hex, values
    )


def test_q4k_matches_llama_cpp_on_random_super_blocks():
    _check_ggml_llama_cpp_hashes(fp_to_tract_q4_k, "Q4_K")


def test_q4k_dat_content_layout(tmp_path):
    qtensor = fp_to_tract_q4_k(torch.randn(3, 512))
    assert qtensor.u8_blob.shape == (3, 512)
    _check_ggml_dat_content_layout(
        tmp_path, qtensor, DatBinHeader.TractCustomTypes.Q4K
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_q4k_dequant_round_trip_error_bounded(seed):
    # same bound as tract q4_k_roundtrip
    ramp = _ggml_ramp(512, 0).reshape(2, 256)
    qtensor = fp_to_tract_q4_k(ramp)
    assert (qtensor.decompress() - ramp).abs().max() < 0.35
    zeros = fp_to_tract_q4_k(torch.zeros(2, 256))
    assert torch.equal(zeros.decompress(), torch.zeros(2, 256))
    gen = torch.Generator().manual_seed(seed)
    # rows of very different magnitudes
    fp_tensor = torch.randn(16, 1024, generator=gen) * 10 ** torch.linspace(
        -3, 3, 16
    ).reshape(16, 1)
    deq = fp_to_tract_q4_k(fp_tensor).decompress()
    # Bound per super-block, not per sub-block: the 6bit quantized
    # sub-block scales and mins (relative to the super-block d and dmin)
    # can exceed one sub-block step (measured up to 1.06). Per super-block
    # the error stays below 0.81 step (range / 15) over 300 seeds,
    # 2 steps leaves a robust margin.
    sb_fp = fp_tensor.reshape(-1, 256)
    sb_range = sb_fp.max(dim=1).values - sb_fp.min(dim=1).values
    sb_err = (deq - fp_tensor).abs().reshape(-1, 256).max(dim=1).values
    assert (sb_err <= 2 * sb_range / 15).all(), (sb_err / sb_range).max()
    # relative error of a 4.5bpw format (measured below 0.075)
    assert (deq - fp_tensor).norm() / fp_tensor.norm() < 0.1


@pytest.mark.parametrize("shape", [(2, 256), (2, 2, 256), (2, 2, 2, 256)])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.float32, torch.bfloat16]
)
def test_q4k_decompress_matches_reference(shape, dtype):
    gen = torch.Generator().manual_seed(0)
    fp_tensor = torch.randn(shape, generator=gen).to(dtype)
    _check_ggml_decompress_matches_reference(fp_to_tract_q4_k, fp_tensor)


@pytest.mark.parametrize(
    "weight",
    _ggml_invalid_weights(256)
    + [
        # f16 overflow of d (positive range) and dmin (negative offset)
        pytest.param(torch.full((2, 256), 1e9), id="d_overflow"),
        pytest.param(torch.full((2, 256), -1e9), id="dmin_overflow"),
    ],
)
def test_q4k_rejects_invalid_weights(weight):
    with pytest.raises(T2NErrorImpossibleQuantization):
        fp_to_tract_q4_k(weight)


def test_q4k_keeps_negligible_underflow_blocks_as_zeros(caplog):
    # one row far below f16 scales resolution, others of unit magnitude:
    # like llama.cpp and tract, its blocks quantize to zeros
    fp_tensor = torch.randn(8, 512, generator=torch.Generator().manual_seed(0))
    fp_tensor[3] *= 1e-7
    with caplog.at_level("WARNING"):
        qtensor = fp_to_tract_q4_k(fp_tensor)
    assert "2 nonzero block(s) dequantize to zeros" in caplog.text
    deq = qtensor.decompress()
    assert torch.equal(deq[3], torch.zeros(512))
    assert (deq[:3] != 0).any()


@pytest.mark.parametrize(
    "weight",
    [
        pytest.param(torch.full((2, 256), 1e-10), id="whole_tensor"),
        # erased block magnitude above f16 precision of the tensor max
        pytest.param(
            torch.cat([torch.full((1, 256), 1e-6), torch.full((1, 256), 1e-4)]),
            id="relative",
        ),
    ],
)
def test_q4k_rejects_significant_underflow(weight):
    with pytest.raises(T2NErrorImpossibleQuantization, match="underflow"):
        fp_to_tract_q4_k(weight)


def _accelerator_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return None


@pytest.mark.skipif(
    _accelerator_device() is None, reason="needs a cuda or mps device"
)
def test_q4k_keeps_fp_tensor_device():
    device = _accelerator_device()
    fp_tensor = torch.randn(4, 256)
    qtensor = fp_to_tract_q4_k(fp_tensor.to(device))
    assert qtensor.device.type == device.type
    deq = qtensor.decompress()
    assert deq.device.type == device.type
    # same bytes as a cpu quantization
    assert torch.equal(
        qtensor.u8_blob.cpu(), fp_to_tract_q4_k(fp_tensor).u8_blob
    )
    out = nn.functional.embedding(torch.tensor([0, 3], device=device), qtensor)
    assert torch.equal(out.cpu(), deq.cpu()[[0, 3]])


@pytest.mark.skipif(
    _accelerator_device() is None, reason="needs a cuda or mps device"
)
def test_q80_keeps_fp_tensor_device():
    device = _accelerator_device()
    fp_tensor = torch.randn(4, 64)
    qtensor = fp_to_tract_q8_0_with_min_max_calibration(fp_tensor.to(device))
    assert qtensor.device.type == device.type
    assert qtensor.qscheme.scale.device.type == device.type
    # same codes and bytes as a cpu quantization
    cpu_qtensor = fp_to_tract_q8_0_with_min_max_calibration(fp_tensor)
    assert torch.equal(qtensor.u8_blob.cpu(), cpu_qtensor.u8_blob)
    assert _tract_bytes(qtensor) == _tract_bytes(cpu_qtensor)
    assert torch.equal(qtensor.decompress().cpu(), cpu_qtensor.decompress())


@pytest.mark.parametrize(
    "fp_to_qtensor",
    [
        fp_to_tract_q4_k,
        fp_to_tract_q5_k,
        fp_to_tract_q6_k,
        fp_to_tract_iq2_s,
        fp_to_tract_q4_0_with_min_max_calibration,
        fp_to_tract_q8_0_with_min_max_calibration,
    ],
    ids=["q4_k", "q5_k", "q6_k", "iq2_s", "q4_0", "q8_0"],
)
def test_qtensor_to_keeps_codes_and_source(fp_to_qtensor):
    fp_tensor = torch.randn(4, 256, generator=torch.Generator().manual_seed(0))
    qtensor = fp_to_qtensor(fp_tensor)
    codes = qtensor.decompress_to_u8().clone()
    deq = qtensor.decompress()
    targets = [torch.float16]
    if _accelerator_device() is not None:
        targets.append(_accelerator_device())
    for target in targets:
        moved = qtensor.to(target)
        assert type(moved) is type(qtensor)
        assert torch.equal(moved.decompress_to_u8().cpu(), codes)
        if isinstance(target, torch.dtype):
            assert moved.decompress().dtype == target
        else:
            assert moved.device.type == target.type
            assert torch.equal(moved.decompress().cpu(), deq)
        # the source qtensor is left untouched
        assert qtensor.device.type == "cpu"
        assert torch.equal(qtensor.decompress(), deq)


def test_q4k_zero_sub_scales_keep_ggml_search_levels():
    # a sub-block far below the others gets a 6bit scale of 0: ggml keeps
    # its `make_qkx2_quants` levels, the scheme must reproduce them
    gen = torch.Generator().manual_seed(0)
    fp_tensor = torch.randn(2, 256, generator=gen)
    fp_tensor[:, :32] *= 1e-4
    qtensor = fp_to_tract_q4_k(fp_tensor)
    qscheme = qtensor.qscheme
    zero_sub = qscheme.sub_scales() == 0
    assert zero_sub[:, 0].all() and not zero_sub[:, 1:].any()
    codes = qtensor.decompress_to_u8()
    assert codes[:, :32].any()
    assert torch.equal(codes, qscheme.quantize_as_u8(fp_tensor))


def test_ggml_nearest_int_matches_ggml():
    vals = torch.tensor(
        [0.5, 1.5, 2.5, -0.5, -1.5, 0.49999997, 3.7, -3.7, 4194303.0],
        dtype=torch.float32,
    )
    assert torch.equal(ggml_nearest_int(vals), torch.round(vals).int())
    # beyond ggml range: same bits as ggml on every platform (a float to
    # int32 cast of out of range values is platform dependent)
    big = torch.tensor([2.0**23, 1e7], dtype=torch.float32)
    assert ggml_nearest_int(big).tolist() == [-2097152, -1291456]


def test_ggml_sqrt_is_correctly_rounded():
    # reference: f32 rounding of the f64 root (correctly rounded for sqrt)
    gen = torch.Generator().manual_seed(0)
    bits = torch.randint(0, 0x7F800000, (20000,), generator=gen)
    values = torch.cat(
        [
            bits.to(torch.int32).view(torch.float32),
            torch.tensor([0.0, 1.0, 2.0, 0.25, 1e-45, 3.4e38, float("inf")]),
        ]
    )
    expected = torch.tensor(
        [math.sqrt(v) for v in values.tolist()], dtype=torch.float64
    ).to(torch.float32)
    assert torch.equal(ggml_sqrt(values), expected)
    assert torch.isnan(ggml_sqrt(torch.tensor([-1.0, float("nan")]))).all()


def test_ggml_seq_sum_is_sequential_f32():
    # each 1 + 2**-24 rounds back to 1 in f32 (a wider accumulator or
    # another order gives 1 + 2**-22)
    vals = torch.tensor([[1.0] + [2.0**-24] * 4], dtype=torch.float32)
    assert ggml_seq_sum(vals).item() == 1.0
    assert ggml_seq_sum(vals.flip(1)).item() == 1.0 + 2.0**-22
    assert vals.double().sum().item() == 1.0 + 2.0**-22


@pytest.mark.parametrize(
    "version", tract_versions_just_below(QTensorTractQ4_K.MIN_TRACT_VERSION)
)
def test_q4k_rejects_old_tract(tmp_path, caplog, version):
    check_rejects_old_tract(
        tmp_path, caplog, fp_to_tract_q4_k(torch.randn(2, 256)), version
    )


@pytest.mark.parametrize(
    "version",
    tract_versions_just_at_or_above(QTensorTractQ4_K.MIN_TRACT_VERSION),
)
def test_q4k_offload_state_write(tmp_path, version):
    check_offload_state_write(
        tmp_path, fp_to_tract_q4_k(torch.randn(4, 512)), tract_target(version)
    )


@pytest.mark.parametrize(
    "inference_target",
    [
        i
        for i in TRACT_INFERENCES_TO_TESTS_EXACT
        if i.version >= QTensorTractQ4_K.MIN_TRACT_VERSION
    ],
)
# f16 CPU embedding (index_select) works on torch 1.x: like Q4_0/Q8_1 tests
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_quantize_with_tract_q4_k_embedding(inference_target, dtype):
    """Q4_K is only supported by tract on embedding/gathering."""
    with torch.no_grad():
        test_input = torch.arange(6)
        test_input[:3] = 3
        model = nn.Embedding(6, 512).eval().to(dtype)
        q_tensor = fp_to_tract_q4_k(torch.randn(6, 512).to(dtype))
        assert q_tensor.decompress().dtype == dtype
        model.weight = nn.Parameter(q_tensor, requires_grad=False)
        check_model_io_test(
            model=model,
            test_input=test_input,
            inference_target=inference_target,
            callback_post_export=partial(
                check_tensor_in_nnef_archive,
                labels={"weight": {"dtype": DatBinHeader.TractCustomTypes.Q4K}},
            ),
        )


def test_compress_ggml_q4_k_embeddings_only_quantize_embeddings():
    model = nn.Sequential(nn.Embedding(10, 256), nn.Linear(256, 32))
    tied = nn.Sequential(nn.Embedding(10, 256), nn.Linear(256, 10, bias=False))
    tied[1].weight = tied[0].weight
    registry = dynamic_load_registry(DEFAULT_COMPRESSION_REGISTRY)

    registry["ggml_q4_k_embeddings"](model)
    assert isinstance(model[0].weight, QTensorTractQ4_K)
    assert not isinstance(model[1].weight, QTensor)

    # weight shared with a Linear that is not requested stays float
    registry["ggml_q4_k_embeddings"](tied)
    assert not isinstance(tied[0].weight, QTensor)

    with pytest.raises(T2NErrorMisuse):
        quantize_weights_ggml_Q4_K(
            nn.Sequential(nn.Embedding(10, 256), nn.Linear(256, 32)),
            to_quantize_module_classes=(nn.Conv1d,),
        )
    with pytest.raises(T2NErrorMisuse, match="percentile"):
        quantize_weights_ggml_Q4_K(
            nn.Sequential(nn.Embedding(10, 256)), percentile=0.99
        )


# llama.cpp quantize_row_q5_K_ref / dequantize_row_q5_K vectors
# (from tract v0.23.10 linalg/src/frame/block_quant/ggml_k.rs tests)
Q5_K_GGML_REFS = [
    (
        0,
        "41181d28fcfefffdfbfefefefecdfeedcc32d966994c33cd269964b3cc32d9669b"
        "4c33c9669964b3cc3699669bcc33c9b28f5d3a07d4a28f5c2af6d4a17e5c29f6c3"
        "a17e4b19f6c3906e4b18e6c2906ec3917e4b18f5c3906d4b18e5c2906d3a18e5b2"
        "8f5c3a07d5b28f5c2907d4a18ed5a27f5d2af7d4a27f4c2af7c4917e4c19e6c491"
        "6e3b19e6b3906e3b08e6b380f6c3906e4b18e6c3906d3b18e5b3805d3a07d5b28f"
        "5d2a07d4a28f5c2af7d4a1",
        [(0, 0xBFD2C780), (32, 0xBF1366C0), (255, 0x3FA6A520)],
    ),
    (
        32,
        "41181d28c0fefffdc0fefefefecdfeedcc32d866984c32cc269864b2cc32d8669a"
        "4c32c8669864b2cc3698669acc32c8b080503000d0a0805020f0d0a0705020f0c0"
        "a0704010f0c090604010e0c09060c3917e4b18f5c3906d4b18e5c2906d3a18e5b2"
        "8f5c3a07d5b28f5c2907d4a18ed5a27f5d2af7d4a27f4c2af7c4917e4c19e6c491"
        "6e3b19e6b3906e3b08e6b380f6c3906e4b18e6c3906d3b18e5b3805d3a07d5b28f"
        "5d2a07d4a28f5c2af7d4a1",
        [(0, 0), (32, 0xBF1366C0), (255, 0x3FA6A520)],
    ),
    (256, "00" * 176, [(0, 0)]),
]


@pytest.mark.parametrize("zeros,expected_hex,values", Q5_K_GGML_REFS)
def test_q5k_matches_ggml_reference(zeros, expected_hex, values):
    _check_ggml_reference(
        fp_to_tract_q5_k, _ggml_ramp(256, zeros), expected_hex, values
    )


def test_q5k_matches_llama_cpp_on_random_super_blocks():
    _check_ggml_llama_cpp_hashes(fp_to_tract_q5_k, "Q5_K")


def test_q5k_dat_content_layout(tmp_path):
    qtensor = fp_to_tract_q5_k(torch.randn(3, 512))
    assert qtensor.u8_blob.shape == (3, 512)
    _check_ggml_dat_content_layout(
        tmp_path, qtensor, DatBinHeader.TractCustomTypes.Q5K
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_q5k_dequant_round_trip_error_bounded(seed):
    # same bound as tract q5_k_roundtrip
    ramp = _ggml_ramp(512, 0).reshape(2, 256)
    qtensor = fp_to_tract_q5_k(ramp)
    assert (qtensor.decompress() - ramp).abs().max() < 0.2
    zeros = fp_to_tract_q5_k(torch.zeros(2, 256))
    assert torch.equal(zeros.decompress(), torch.zeros(2, 256))
    gen = torch.Generator().manual_seed(seed)
    # rows of very different magnitudes
    fp_tensor = torch.randn(16, 1024, generator=gen) * 10 ** torch.linspace(
        -3, 3, 16
    ).reshape(16, 1)
    deq = fp_to_tract_q5_k(fp_tensor).decompress()
    # Bound per super-block like Q4_K: the 6bit quantized sub-block scales
    # and mins can exceed one sub-block step. Per super-block the error
    # stays below 1.01 step (range / 31) over 300 seeds, 2 steps leaves
    # a robust margin.
    sb_fp = fp_tensor.reshape(-1, 256)
    sb_range = sb_fp.max(dim=1).values - sb_fp.min(dim=1).values
    sb_err = (deq - fp_tensor).abs().reshape(-1, 256).max(dim=1).values
    assert (sb_err <= 2 * sb_range / 31).all(), (sb_err / sb_range).max()
    # relative error of a 5.5bpw format (measured below 0.039),
    # and below the Q4_K one on the same weights
    assert (deq - fp_tensor).norm() / fp_tensor.norm() < 0.05
    q4k_deq = fp_to_tract_q4_k(fp_tensor).decompress()
    assert (deq - fp_tensor).norm() < (q4k_deq - fp_tensor).norm()


@pytest.mark.parametrize("shape", [(2, 256), (2, 2, 256), (2, 2, 2, 256)])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.float32, torch.bfloat16]
)
def test_q5k_decompress_matches_reference(shape, dtype):
    gen = torch.Generator().manual_seed(0)
    fp_tensor = torch.randn(shape, generator=gen).to(dtype)
    _check_ggml_decompress_matches_reference(fp_to_tract_q5_k, fp_tensor)


@pytest.mark.parametrize(
    "weight",
    _ggml_invalid_weights(256)
    + [
        # f16 overflow of d (positive range) and dmin (negative offset)
        pytest.param(torch.full((2, 256), 1e9), id="d_overflow"),
        pytest.param(torch.full((2, 256), -1e9), id="dmin_overflow"),
        # nonzero super-block whose d and dmin round to 0 in f16
        pytest.param(torch.full((2, 256), 1e-10), id="underflow"),
    ],
)
def test_q5k_rejects_invalid_weights(weight):
    with pytest.raises(T2NErrorImpossibleQuantization):
        fp_to_tract_q5_k(weight)


def test_q5k_accepts_constant_negative_rows():
    # d rounds to 0 while dmin does not: no underflow, like Q4_K
    weight = torch.full((2, 256), -0.5)
    deq = fp_to_tract_q5_k(weight).decompress()
    assert (deq - weight).abs().max() < 1e-3


@pytest.mark.parametrize(
    "version", tract_versions_just_below(QTensorTractQ5_K.MIN_TRACT_VERSION)
)
def test_q5k_rejects_old_tract(tmp_path, caplog, version):
    check_rejects_old_tract(
        tmp_path, caplog, fp_to_tract_q5_k(torch.randn(2, 256)), version
    )


@pytest.mark.parametrize(
    "version",
    tract_versions_just_at_or_above(QTensorTractQ5_K.MIN_TRACT_VERSION),
)
def test_q5k_offload_state_write(tmp_path, version):
    check_offload_state_write(
        tmp_path, fp_to_tract_q5_k(torch.randn(4, 512)), tract_target(version)
    )


@pytest.mark.parametrize(
    "inference_target",
    [
        i
        for i in TRACT_INFERENCES_TO_TESTS_EXACT
        if i.version >= QTensorTractQ5_K.MIN_TRACT_VERSION
    ],
)
# f16 CPU embedding (index_select) works on torch 1.x: like Q4_0/Q8_1 tests
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_quantize_with_tract_q5_k_embedding(inference_target, dtype):
    """Q5_K is only supported by tract on embedding/gathering."""
    with torch.no_grad():
        test_input = torch.arange(6)
        test_input[:3] = 3
        model = nn.Embedding(6, 512).eval().to(dtype)
        q_tensor = fp_to_tract_q5_k(torch.randn(6, 512).to(dtype))
        assert q_tensor.decompress().dtype == dtype
        model.weight = nn.Parameter(q_tensor, requires_grad=False)
        check_model_io_test(
            model=model,
            test_input=test_input,
            inference_target=inference_target,
            callback_post_export=partial(
                check_tensor_in_nnef_archive,
                labels={"weight": {"dtype": DatBinHeader.TractCustomTypes.Q5K}},
            ),
        )


def test_compress_ggml_q5_k_embeddings_only_quantize_embeddings():
    model = nn.Sequential(nn.Embedding(10, 256), nn.Linear(256, 32))
    tied = nn.Sequential(nn.Embedding(10, 256), nn.Linear(256, 10, bias=False))
    tied[1].weight = tied[0].weight
    registry = dynamic_load_registry(DEFAULT_COMPRESSION_REGISTRY)

    registry["ggml_q5_k_embeddings"](model)
    assert isinstance(model[0].weight, QTensorTractQ5_K)
    assert not isinstance(model[1].weight, QTensor)

    # weight shared with a Linear that is not requested stays float
    registry["ggml_q5_k_embeddings"](tied)
    assert not isinstance(tied[0].weight, QTensor)

    with pytest.raises(T2NErrorMisuse):
        quantize_weights_ggml_Q5_K(
            nn.Sequential(nn.Embedding(10, 256), nn.Linear(256, 32)),
            to_quantize_module_classes=(nn.Conv1d,),
        )
    with pytest.raises(T2NErrorMisuse, match="percentile"):
        quantize_weights_ggml_Q5_K(
            nn.Sequential(nn.Embedding(10, 256)), percentile=0.99
        )


# Q6_K #####################################################################


# llama.cpp quantize_row_q6_K_ref / dequantize_row_q6_K vectors
# (from tract v0.23.10 linalg/src/frame/block_quant/ggml_k.rs tests)
Q6_K_GGML_REFS = [
    (
        0,
        "8b10d58b10d66b20d66b22b66d02b67d0159bd0158bc0468bf0367bf236ade2266"
        "d21b96d01b86c04b85f03b75f03aa520d66b22b66d02b66d01b85d01b85d03d76b"
        "20d66b22b66d02b66d01b85d01b8b30d68b11d68c11d76c22d76c22b76d0158ac0"
        "458bf0357bf036abe036abe2566e12b66d11b96d01a85cf4a85ff3a74f278e50fa"
        "51278d24fa50fb8d278e50fab1db71ec06ac1b71db46ac06b1db71ec2b812cf65c"
        "fb812b865cf6512b812cf6af1872d845af05b2d872af05afd872d87c78847b857c"
        "79847b857c78847f79802290",
        [(0, 0xBFD832A0), (16, 0x3F687880), (255, 0x3FA55000)],
    ),
    (
        16,
        "8010d08010d06020d06020b06000b0700159bd0158bc0468bf0367bf236ade2266"
        "d21b96d01b86c04b85f03b75f03aa520d66b22b66d02b66d01b85d01b85d03d76b"
        "20d66b22b66d02b66d01b85d01b8b30d68b11d68c11d76c22d76c22b76d0158ac0"
        "458bf0357bf036abe036abe2566e12b66d11b96d01a85cf4a85ff3a74f248c50f8"
        "50248c24f850f88c248c50f8b1db71ec06ac1b71db46ac06b1db71ec2b812cf65c"
        "fb812b865cf6512b812cf6af1872d845af05b2d872af05afd872d80078847b857c"
        "79847b857c78847f79802290",
        [(0, 0), (16, 0x3F687880), (255, 0x3FA55000)],
    ),
    (256, "00" * 210, []),
]


@pytest.mark.parametrize("zeros,expected_hex,values", Q6_K_GGML_REFS)
def test_q6k_matches_ggml_reference(zeros, expected_hex, values):
    _check_ggml_reference(
        fp_to_tract_q6_k, _ggml_ramp(256, zeros), expected_hex, values
    )


def test_q6k_matches_llama_cpp_on_random_super_blocks():
    _check_ggml_llama_cpp_hashes(fp_to_tract_q6_k, "Q6_K")


def test_q6k_matches_llama_cpp_on_single_nonzero_value():
    # make_qx_quants `suml2` accumulates `(w * l) * l`: `w * (l * l)`
    # rounds differently and picks level 1 instead of 0 here
    data = torch.zeros(256)
    data[5] = -1.5918127
    # llama.cpp quantize_row_q6_K_ref (-ffp-contract=off) bytes:
    # ql, qh (level 0 at index 5, 32 elsewhere in sub-block 0), scales, d
    expected_hex = (
        "00" * 128
        + "02" * 5
        + "00"
        + "02" * 10
        + "00" * 48
        + "80"
        + "00" * 15
        + "5e8e"
    )
    _check_ggml_reference(
        fp_to_tract_q6_k, data, expected_hex, [(0, 0), (5, 0xBFCBC000)]
    )


def test_q6k_dat_content_layout(tmp_path):
    qtensor = fp_to_tract_q6_k(torch.randn(3, 512))
    assert qtensor.u8_blob.shape == (3, 512)
    _check_ggml_dat_content_layout(
        tmp_path, qtensor, DatBinHeader.TractCustomTypes.Q6K
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_q6k_dequant_round_trip_error_bounded(seed):
    # same bound as tract q6_k_roundtrip
    ramp = _ggml_ramp(512, 0).reshape(2, 256)
    qtensor = fp_to_tract_q6_k(ramp)
    assert (qtensor.decompress() - ramp).abs().max() < 0.1
    zeros = fp_to_tract_q6_k(torch.zeros(2, 256))
    assert torch.equal(zeros.decompress(), torch.zeros(2, 256))
    gen = torch.Generator().manual_seed(seed)
    # rows of very different magnitudes
    fp_tensor = torch.randn(16, 1024, generator=gen) * 10 ** torch.linspace(
        -3, 3, 16
    ).reshape(16, 1)
    deq = fp_to_tract_q6_k(fp_tensor).decompress()
    # Bound per super-block in steps of absmax / 32: the reference search
    # clamps levels to [-32, 31] and the i8 sub-block scales are rounded
    # relative to d, so errors exceed half a step (measured up to 1.65
    # step over 300 seeds), 2.5 steps leaves a robust margin.
    sb_fp = fp_tensor.reshape(-1, 256)
    sb_step = sb_fp.abs().max(dim=1).values / 32
    sb_err = (deq - fp_tensor).abs().reshape(-1, 256).max(dim=1).values
    assert (sb_err <= 2.5 * sb_step).all(), (sb_err / sb_step).max()
    # relative error of a 6.5625bpw format (measured below 0.019)
    assert (deq - fp_tensor).norm() / fp_tensor.norm() < 0.03


@pytest.mark.parametrize("shape", [(2, 256), (2, 2, 256), (2, 2, 2, 256)])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.float32, torch.bfloat16]
)
def test_q6k_decompress_matches_reference(shape, dtype):
    gen = torch.Generator().manual_seed(0)
    fp_tensor = torch.randn(shape, generator=gen).to(dtype)
    _check_ggml_decompress_matches_reference(fp_to_tract_q6_k, fp_tensor)


@pytest.mark.parametrize(
    "weight",
    _ggml_invalid_weights(256)
    + [
        # |d| = absmax / 4096 (sub-block scale absmax / 32, then / 128):
        # f16 overflow above 65504 * 4096 ~ 2.7e8, for both signs
        pytest.param(torch.full((2, 256), 1e9), id="d_overflow"),
        pytest.param(torch.full((2, 256), -1e9), id="d_overflow_negative"),
        # nonzero super-block whose d rounds to 0 in f16 (~2.4e-14)
        pytest.param(torch.full((2, 256), 1e-10), id="underflow"),
    ],
)
def test_q6k_rejects_invalid_weights(weight):
    with pytest.raises(T2NErrorImpossibleQuantization):
        fp_to_tract_q6_k(weight)


@pytest.mark.parametrize(
    "version", tract_versions_just_below(QTensorTractQ6_K.MIN_TRACT_VERSION)
)
def test_q6k_rejects_old_tract(tmp_path, caplog, version):
    check_rejects_old_tract(
        tmp_path, caplog, fp_to_tract_q6_k(torch.randn(2, 256)), version
    )


@pytest.mark.parametrize(
    "version",
    tract_versions_just_at_or_above(QTensorTractQ6_K.MIN_TRACT_VERSION),
)
def test_q6k_offload_state_write(tmp_path, version):
    check_offload_state_write(
        tmp_path, fp_to_tract_q6_k(torch.randn(4, 512)), tract_target(version)
    )


@pytest.mark.parametrize(
    "inference_target",
    [
        i
        for i in TRACT_INFERENCES_TO_TESTS_EXACT
        if i.version >= QTensorTractQ6_K.MIN_TRACT_VERSION
    ],
)
# f16 CPU embedding (index_select) works on torch 1.x: like Q4_0/Q8_1 tests
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_quantize_with_tract_q6_k_embedding(inference_target, dtype):
    """Q6_K is only supported by tract on embedding/gathering."""
    with torch.no_grad():
        test_input = torch.arange(6)
        test_input[:3] = 3
        model = nn.Embedding(6, 512).eval().to(dtype)
        q_tensor = fp_to_tract_q6_k(torch.randn(6, 512).to(dtype))
        assert q_tensor.decompress().dtype == dtype
        model.weight = nn.Parameter(q_tensor, requires_grad=False)
        check_model_io_test(
            model=model,
            test_input=test_input,
            inference_target=inference_target,
            callback_post_export=partial(
                check_tensor_in_nnef_archive,
                labels={"weight": {"dtype": DatBinHeader.TractCustomTypes.Q6K}},
            ),
        )


def test_compress_ggml_q6_k_embeddings_only_quantize_embeddings():
    model = nn.Sequential(nn.Embedding(10, 256), nn.Linear(256, 32))
    tied = nn.Sequential(nn.Embedding(10, 256), nn.Linear(256, 10, bias=False))
    tied[1].weight = tied[0].weight
    registry = dynamic_load_registry(DEFAULT_COMPRESSION_REGISTRY)

    registry["ggml_q6_k_embeddings"](model)
    assert isinstance(model[0].weight, QTensorTractQ6_K)
    assert not isinstance(model[1].weight, QTensor)

    # weight shared with a Linear that is not requested stays float
    registry["ggml_q6_k_embeddings"](tied)
    assert not isinstance(tied[0].weight, QTensor)

    with pytest.raises(T2NErrorMisuse):
        quantize_weights_ggml_Q6_K(
            nn.Sequential(nn.Embedding(10, 256), nn.Linear(256, 32)),
            to_quantize_module_classes=(nn.Conv1d,),
        )
    with pytest.raises(T2NErrorMisuse, match="percentile"):
        quantize_weights_ggml_Q6_K(
            nn.Sequential(nn.Embedding(10, 256)), percentile=0.99
        )


def test_q6k_zero_d_super_blocks_keep_ggml_levels(caplog):
    # row 1: d underflows f16, ggml keeps the make_qx_quants levels;
    # row 2: sub-block scales below GROUP_MAX_EPS, ggml writes zeros
    gen = torch.Generator().manual_seed(0)
    fp_tensor = torch.randn(3, 256, generator=gen)
    fp_tensor[1] *= 1e-9
    fp_tensor[2] *= 1e-15
    with caplog.at_level("WARNING"):
        qtensor = fp_to_tract_q6_k(fp_tensor)
    assert "2 nonzero block(s) dequantize to zeros" in caplog.text
    assert torch.equal(qtensor.qscheme.d[1:].float(), torch.zeros(2))
    _, levels = ggml_make_qx_quants(fp_tensor[1].reshape(16, 16), 32)
    codes = qtensor.decompress_to_u8()
    assert torch.equal(codes[1], levels.reshape(256))
    assert torch.equal(codes[2], torch.zeros(256, dtype=torch.uint8))
    assert torch.equal(qtensor.decompress()[1:], torch.zeros(2, 256))


def test_q6k_make_qx_quants_levels_and_scale():
    # all zero (below GROUP_MAX_EPS) sub-blocks: zero scale and levels 0
    scale, levels = ggml_make_qx_quants(torch.zeros(2, 16), 32)
    assert torch.equal(scale, torch.zeros(2))
    assert torch.equal(levels, torch.zeros((2, 16), dtype=torch.uint8))
    # levels in [0, 2 * nmax), signed level times scale approximates x
    x = _ggml_ramp(64, 0).reshape((4, 16))
    scale, levels = ggml_make_qx_quants(x, 32)
    assert levels.dtype == torch.uint8
    assert levels.max() < 64
    deq = scale[:, None] * (levels.to(torch.float32) - 32)
    assert (deq - x).abs().max() <= scale.abs().max()


# IQ2_S ####################################################################

# llama.cpp quantize_row_iq2_s_ref / dequantize_row_iq2_s vectors
# (from tract v0.23.10 linalg/src/frame/block_quant/iq2_s.rs tests)
IQ2_S_GGML_REFS = [
    (
        0,
        "a82379f32f67b63064b6416db7ae6d479f7d47932f799d2f67b6308db630d3b741"
        "6d29b5522bb5526aa5566aa5d44aadd44aa9955aa995522bb5522ba5566aa5564a"
        "d3a6699ad6b56d9bdfdcceadeedccbeb",
        [(0, 0xBFB96CC0), (32, 0xBEBF6800), (255, 0x3FAD7640)],
    ),
    (
        32,
        "f42200000000b630d3b6416db7ae6d479f7d47932f799d2f67b630d3b630d3b741"
        "6d00000000b5526aa5566aa5d44aadd44aa9955aa995522bb5522ba5566aa5564a"
        "00b6699ad6b56d9b00dddfbfffedddfc",
        # a skipped group keeps grid index 0: zeros come back as 0x3c5e8000
        [(0, 0x3C5E8000), (32, 0xBEBBBC00), (255, 0x3FA86560)],
    ),
    (256, "00" * 82, [(0, 0), (255, 0)]),
]


@pytest.mark.parametrize("zeros,expected_hex,values", IQ2_S_GGML_REFS)
def test_iq2s_matches_ggml_reference(zeros, expected_hex, values):
    _check_ggml_reference(
        fp_to_tract_iq2_s, _ggml_ramp(256, zeros), expected_hex, values
    )


def test_iq2s_matches_llama_cpp_on_random_super_blocks():
    _check_ggml_llama_cpp_hashes(fp_to_tract_iq2_s, "IQ2_S")


def test_iq2s_dat_content_layout(tmp_path):
    qtensor = fp_to_tract_iq2_s(torch.randn(3, 512))
    assert qtensor.u8_blob.shape == (3, 512)
    _check_ggml_dat_content_layout(
        tmp_path, qtensor, DatBinHeader.TractCustomTypes.IQ2S
    )


def test_iq2s_ramp_and_zeros_round_trip():
    # same bound as tract iq2_s_roundtrip
    ramp = _ggml_ramp(512, 0).reshape((2, 256))
    qtensor = fp_to_tract_iq2_s(ramp)
    assert (qtensor.decompress() - ramp).abs().max() < 1.25
    zeros = fp_to_tract_iq2_s(torch.zeros(2, 256))
    assert torch.equal(zeros.decompress(), torch.zeros(2, 256))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_iq2s_dequant_round_trip_error_bounded(seed):
    gen = torch.Generator().manual_seed(seed)
    # rows of very different magnitudes
    fp_tensor = torch.randn(16, 1024, generator=gen) * 10 ** torch.linspace(
        -3, 3, 16
    ).reshape((16, 1))
    deq = fp_to_tract_iq2_s(fp_tensor).decompress()
    # signs are stored exactly, grid magnitudes are never 0
    assert torch.equal(deq.sign(), fp_tensor.sign())
    # relative error of a 2.5625bpw format, per row (measured near 0.26)
    row_err = (deq - fp_tensor).norm(dim=1) / fp_tensor.norm(dim=1)
    assert (row_err < 0.35).all(), row_err.max()


@pytest.mark.parametrize("shape", [(2, 256), (2, 2, 256), (2, 2, 2, 256)])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.float32, torch.bfloat16]
)
def test_iq2s_decompress_matches_reference(shape, dtype):
    gen = torch.Generator().manual_seed(0)
    fp_tensor = torch.randn(shape, generator=gen).to(dtype)
    _check_ggml_decompress_matches_reference(fp_to_tract_iq2_s, fp_tensor)


@pytest.mark.parametrize(
    "weight",
    _ggml_invalid_weights(256)
    + [
        # f16 overflow of d
        pytest.param(torch.full((2, 256), 1e9), id="d_overflow"),
        # nonzero super-block whose d rounds to 0 in f16
        pytest.param(torch.full((2, 256), 1e-7), id="underflow"),
        # below the ggml group epsilon: every group is skipped
        pytest.param(torch.full((2, 256), 1e-10), id="below_group_eps"),
    ],
)
def test_iq2s_rejects_invalid_weights(weight):
    with pytest.raises(T2NErrorImpossibleQuantization):
        fp_to_tract_iq2_s(weight)


def test_iq2s_codes_hold_grid_level_and_sign():
    gen = torch.Generator().manual_seed(0)
    fp_tensor = torch.randn(4, 512, generator=gen)
    fp_tensor[0, :256] = 0
    qtensor = fp_to_tract_iq2_s(fp_tensor)
    codes = qtensor.decompress_to_u8()
    assert codes.dtype == torch.uint8
    assert set(codes.unique().tolist()) <= {0, 1, 2, 4, 5, 6}
    # bit 2 is the exact sign, an all zero super-block has zero codes
    assert torch.equal((codes >> 2) == 1, fp_tensor < 0)
    assert not codes[0, :256].any()
    assert qtensor.qscheme.d.shape == (8,)
    assert qtensor.qscheme.scales.shape == (8, 16)
    assert int(qtensor.qscheme.scales.max()) <= 15
    # every octet of grid levels is a grid point
    _, kmap, _, _ = _iq2_s_search(torch.device("cpu"))
    levels = (codes & 3).reshape((-1, 8)).to(torch.int64)
    packed = (levels << (2 * torch.arange(8))).sum(dim=1)
    assert (kmap[packed] >= 0).all()


def test_iq2s_grid_search_tables():
    grid_levels, kmap, neighbours, shell_lens = _iq2_s_search(
        torch.device("cpu")
    )
    assert len(set(KGRID_2BIT_1024)) == 1024
    assert grid_levels.shape == (1024, 8) and int(grid_levels.max()) == 2
    # map is the inverse of the grid
    assert torch.equal(kmap[torch.tensor(KGRID_2BIT_1024)], torch.arange(1024))
    assert int((kmap >= 0).sum()) == 1024
    # off grid codes of levels in [0, 2] have a nonempty nearest shell
    digits = 3 ** torch.arange(8)
    all_levels = (torch.arange(3**8)[:, None] // digits) % 3
    all_codes = (all_levels << (2 * torch.arange(8))).sum(dim=1)
    off = all_codes[kmap[all_codes] < 0]
    assert (neighbours[off, 0] >= 0).all()
    assert (neighbours[kmap >= 0] == -1).all()
    # shells are in grid index order, padded at the end
    shell = neighbours[off]
    valid = shell >= 0
    assert (valid[:, :-1] | ~valid[:, 1:]).all()
    assert ((shell[:, 1:] > shell[:, :-1]) | ~valid[:, 1:]).all()
    # compact tables, shell lengths precomputed per code
    assert kmap.dtype == neighbours.dtype == shell_lens.dtype == torch.int16
    assert torch.equal(shell_lens.to(torch.int64), (neighbours >= 0).sum(dim=1))


@pytest.mark.skipif(
    _accelerator_device() is None, reason="needs a cuda or mps device"
)
def test_iq2s_keeps_fp_tensor_device():
    device = _accelerator_device()
    fp_tensor = torch.randn(4, 256)
    qtensor = fp_to_tract_iq2_s(fp_tensor.to(device))
    assert qtensor.device.type == device.type
    assert qtensor.qscheme.d.device.type == device.type
    deq = qtensor.decompress()
    assert deq.device.type == device.type
    # same bytes as a cpu quantization
    assert _tract_bytes(qtensor) == _tract_bytes(fp_to_tract_iq2_s(fp_tensor))
    out = nn.functional.embedding(torch.tensor([0, 3], device=device), qtensor)
    assert torch.equal(out.cpu(), deq.cpu()[[0, 3]])


def test_iq2s_runs_the_ggml_search_once(monkeypatch):
    calls = []
    quant = qtract_ggml.ggml_quant_iq2_s

    def counting_quant(x):
        calls.append(x.shape[0])
        return quant(x)

    monkeypatch.setattr(qtract_ggml, "ggml_quant_iq2_s", counting_quant)
    fp_tensor = torch.randn(4, 512)
    qtensor = fp_to_tract_iq2_s(fp_tensor)
    # one call per chunk: codes come from the calibration search
    assert calls == [8]
    _tract_bytes(qtensor)
    qtensor.to(torch.float16).decompress()
    assert calls == [8]


@skipif_limited_offload_support
def test_iq2s_offloaded_to_dtype_keeps_codes(tmp_path):
    qtensor = fp_to_tract_iq2_s(torch.randn(4, 256))
    offloaded = OffloadedTensor.from_original_tensor(
        qtensor, "iq2s", offload_dir=tmp_path
    )
    offloaded.to(torch.float16)
    reloaded = offloaded.reload()
    assert type(reloaded) is QTensorTractIQ2_S
    assert torch.equal(reloaded.decompress_to_u8(), qtensor.decompress_to_u8())
    assert torch.equal(
        reloaded.decompress(), qtensor.decompress().to(torch.float16)
    )


def test_iq2s_scheme_rejects_other_tensor():
    qtensor = fp_to_tract_iq2_s(torch.randn(2, 256))
    with pytest.raises(T2NErrorMisuse, match="IQ2_S"):
        qtensor.qscheme.quantize_as_u8(torch.randn(2, 256))


def test_iq2s_accepts_zero_groups_in_nonzero_block():
    # skipped groups decode to small nonzero values: no underflow error
    fp_tensor = torch.randn(2, 256)
    fp_tensor[:, :32] = 0
    deq = fp_to_tract_iq2_s(fp_tensor).decompress()
    assert (deq[:, :32] > 0).all()


@pytest.mark.parametrize(
    "version", tract_versions_just_below(QTensorTractIQ2_S.MIN_TRACT_VERSION)
)
def test_iq2s_rejects_old_tract(tmp_path, caplog, version):
    check_rejects_old_tract(
        tmp_path, caplog, fp_to_tract_iq2_s(torch.randn(2, 256)), version
    )


@pytest.mark.parametrize(
    "version",
    tract_versions_just_at_or_above(QTensorTractIQ2_S.MIN_TRACT_VERSION),
)
def test_iq2s_offload_state_write(tmp_path, version):
    check_offload_state_write(
        tmp_path,
        fp_to_tract_iq2_s(torch.randn(4, 512)),
        tract_target(version),
    )


@pytest.mark.parametrize(
    "inference_target",
    [
        i
        for i in TRACT_INFERENCES_TO_TESTS_EXACT
        if i.version >= QTensorTractIQ2_S.MIN_TRACT_VERSION
    ],
)
# f16 CPU embedding (index_select) works on torch 1.x: like Q4_0/Q8_1 tests
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_quantize_with_tract_iq2_s_embedding(inference_target, dtype):
    """IQ2_S is only supported by tract on embedding/gathering."""
    with torch.no_grad():
        test_input = torch.arange(6)
        test_input[:3] = 3
        model = nn.Embedding(6, 512).eval().to(dtype)
        q_tensor = fp_to_tract_iq2_s(torch.randn(6, 512).to(dtype))
        assert q_tensor.decompress().dtype == dtype
        model.weight = nn.Parameter(q_tensor, requires_grad=False)
        check_model_io_test(
            model=model,
            test_input=test_input,
            inference_target=inference_target,
            callback_post_export=partial(
                check_tensor_in_nnef_archive,
                labels={
                    "weight": {"dtype": DatBinHeader.TractCustomTypes.IQ2S}
                },
            ),
        )


def test_compress_ggml_iq2_s_embeddings_only_quantize_embeddings():
    model = nn.Sequential(nn.Embedding(10, 256), nn.Linear(256, 32))
    tied = nn.Sequential(nn.Embedding(10, 256), nn.Linear(256, 10, bias=False))
    tied[1].weight = tied[0].weight
    registry = dynamic_load_registry(DEFAULT_COMPRESSION_REGISTRY)

    registry["ggml_iq2_s_embeddings"](model)
    assert isinstance(model[0].weight, QTensorTractIQ2_S)
    assert not isinstance(model[1].weight, QTensor)

    # weight shared with a Linear that is not requested stays float
    registry["ggml_iq2_s_embeddings"](tied)
    assert not isinstance(tied[0].weight, QTensor)

    with pytest.raises(T2NErrorMisuse):
        quantize_weights_ggml_IQ2_S(
            nn.Sequential(nn.Embedding(10, 256), nn.Linear(256, 32)),
            to_quantize_module_classes=(nn.Conv1d,),
        )
    with pytest.raises(T2NErrorMisuse, match="percentile"):
        quantize_weights_ggml_IQ2_S(
            nn.Sequential(nn.Embedding(10, 256)), percentile=0.99
        )


# Linear weights ###########################################################

LINEAR_FORMATS = [
    pytest.param(
        "min_max_q8_0",
        fp_to_tract_q8_0_with_min_max_calibration,
        DatBinHeader.TractCustomTypes.Q80,
        id="Q8_0",
    ),
    pytest.param(
        "ggml_q4_k",
        fp_to_tract_q4_k,
        DatBinHeader.TractCustomTypes.Q4K,
        id="Q4_K",
    ),
    pytest.param(
        "ggml_q5_k",
        fp_to_tract_q5_k,
        DatBinHeader.TractCustomTypes.Q5K,
        id="Q5_K",
    ),
    pytest.param(
        "ggml_q6_k",
        fp_to_tract_q6_k,
        DatBinHeader.TractCustomTypes.Q6K,
        id="Q6_K",
    ),
    pytest.param(
        "ggml_iq2_s",
        fp_to_tract_iq2_s,
        DatBinHeader.TractCustomTypes.IQ2S,
        id="IQ2_S",
    ),
]


@skipif_unsupported_tensor_updater  # tied weights
@pytest.mark.parametrize(
    "registry_name,fp_to_qtensor,item_type", LINEAR_FORMATS
)
def test_compress_linear_registry_entries(
    registry_name, fp_to_qtensor, item_type
):
    registry = dynamic_load_registry(DEFAULT_COMPRESSION_REGISTRY)
    qtensor_cls = type(fp_to_qtensor(torch.randn(1, 256)))

    model = nn.Sequential(nn.Embedding(10, 256), nn.Linear(256, 32))
    registry[registry_name](model)
    assert not isinstance(model[0].weight, QTensor)
    assert isinstance(model[1].weight, qtensor_cls)

    tied = nn.Sequential(nn.Embedding(10, 256), nn.Linear(256, 10, bias=False))
    tied[1].weight = tied[0].weight
    registry[f"{registry_name}_with_embeddings"](tied)
    assert isinstance(tied[0].weight, qtensor_cls)
    assert tied[1].weight is tied[0].weight


def _matmul_min_tract_version(fp_to_qtensor) -> str:
    """Matmul gate of the QTensor class `fp_to_qtensor` builds."""
    return type(fp_to_qtensor(torch.zeros(1, 256))).MATMUL_MIN_TRACT_VERSION


# each format checked against its own matmul gate
LINEAR_TRACT_CASES = [
    pytest.param(target, *case.values, id=f"{target}-{case.id}")
    for case in LINEAR_FORMATS
    for target in TRACT_INFERENCES_TO_TESTS_APPROX
    if target.version >= _matmul_min_tract_version(case.values[1])
]
LINEAR_OLD_TRACT_CASES = [
    pytest.param(*case.values, version, id=f"{case.id}-{version}")
    for case in LINEAR_FORMATS
    for version in tract_versions_just_below(
        _matmul_min_tract_version(case.values[1])
    )
]


@pytest.mark.parametrize(
    "inference_target,registry_name,fp_to_qtensor,item_type",
    LINEAR_TRACT_CASES,
)
@pytest.mark.parametrize("tokens", [1, 5])
def test_quantize_with_tract_linear(
    inference_target, registry_name, fp_to_qtensor, item_type, tokens
):
    with torch.no_grad():
        model = nn.Linear(512, 16).eval()
        model.weight = nn.Parameter(
            fp_to_qtensor(torch.randn(16, 512)), requires_grad=False
        )
        check_model_io_test(
            model=model,
            test_input=torch.randn(tokens, 512),
            inference_target=inference_target,
            callback_post_export=partial(
                check_tensor_in_nnef_archive,
                labels={"weight": {"dtype": item_type}},
            ),
        )


@pytest.mark.parametrize(
    "registry_name,fp_to_qtensor,item_type,version", LINEAR_OLD_TRACT_CASES
)
def test_linear_weights_reject_old_tract(
    tmp_path, registry_name, fp_to_qtensor, item_type, version
):
    model = nn.Linear(256, 8).eval()
    model.weight = nn.Parameter(
        fp_to_qtensor(torch.randn(8, 256)), requires_grad=False
    )
    target = tract_target(version)
    target.check_io = False
    with pytest.raises(
        T2NErrorNotImplemented,
        match="matmul weights require tract >= "
        + re.escape(_matmul_min_tract_version(fp_to_qtensor)),
    ):
        export_model_to_nnef(
            model, (torch.randn(2, 256),), tmp_path / "linear.nnef.tgz", target
        )


class _QuantizedRhs(nn.Module):
    """Multiply by a quantized weight without `aten::linear`."""

    def __init__(self, weight, kind):
        super().__init__()
        self.kind = kind
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x):
        if self.kind == "matmul":
            return torch.matmul(x, self.weight)
        return torch.einsum("bi,ij->bj", x, self.weight)


@pytest.mark.parametrize("kind", ["matmul", "einsum"])
@pytest.mark.parametrize(
    "registry_name,fp_to_qtensor,item_type,version", LINEAR_OLD_TRACT_CASES
)
def test_matmul_family_weights_reject_old_tract(
    tmp_path, registry_name, fp_to_qtensor, item_type, version, kind
):
    model = _QuantizedRhs(fp_to_qtensor(torch.randn(8, 256)), kind).eval()
    target = tract_target(version)
    target.check_io = False
    with pytest.raises(
        T2NErrorNotImplemented,
        match="matmul weights require tract >= "
        + re.escape(_matmul_min_tract_version(fp_to_qtensor)),
    ):
        export_model_to_nnef(
            model, (torch.randn(2, 8),), tmp_path / "mm.nnef.tgz", target
        )


class _BlockWeightUse(nn.Module):
    """Use a quantized `weight` through `fn(x, weight)`."""

    def __init__(self, weight, fn):
        super().__init__()
        self.fn = fn
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x):
        return self.fn(x, self.weight)


def _addmm(x, w, alpha=1.0):
    return torch.addmm(torch.ones(w.shape[0]), x, w.t(), alpha=alpha)


# (weight shape, input shape, fn): blocks along the weight's last axis,
# which every case reduces
BLOCK_WEIGHT_MATMUL_USES = [
    pytest.param((32, 256), (2, 256), lambda x, w: x @ w.t(), id="matmul-wT"),
    pytest.param(
        (32, 256), (3, 2, 256), lambda x, w: x @ w.t(), id="matmul-3d-wT"
    ),
    pytest.param(
        (32, 256), (2, 256), lambda x, w: torch.mm(x, w.t()), id="mm-wT"
    ),
    pytest.param((32, 256), (256, 2), lambda x, w: w @ x, id="matmul-w-x"),
    pytest.param((32, 256), (256,), lambda x, w: torch.mv(w, x), id="mv"),
    pytest.param(
        (32, 256), (2, 256), lambda x, w: torch.inner(x, w), id="inner"
    ),
    pytest.param(
        (32, 256), (2, 256), lambda x, w: torch.inner(w, x), id="inner-w-x"
    ),
    pytest.param((32, 256), (2, 256), _addmm, id="addmm-wT"),
    pytest.param(
        (32, 256),
        (2, 256),
        lambda x, w: torch.einsum("bk,nk->bn", x, w),
        id="einsum",
    ),
]

# blocks would have to be read across the reduced axis, or the weight
# goes through an op tract can not run on block formats
BLOCK_WEIGHT_UNSUPPORTED_USES = [
    pytest.param((256, 256), (2, 256), lambda x, w: x @ w, id="matmul-w"),
    pytest.param(
        (256, 256),
        (2, 256),
        lambda x, w: torch.einsum("bk,kn->bn", x, w),
        id="einsum-first-axis",
    ),
    pytest.param(
        (32, 256),
        (2, 256),
        partial(_addmm, alpha=2.0),
        id="addmm-scaled",
    ),
    pytest.param(
        (32, 256),
        (256,),
        lambda x, w: torch.vdot(w[0], x),
        id="vdot-row",
    ),
]


def _graph_ops(archive_path):
    with tarfile.open(archive_path) as archive:
        graph = archive.extractfile("graph.nnef").read().decode()
    return re.findall(r"=\s*([a-z_]+)\s*[\(<]", graph.split("{", 1)[1])


@pytest.mark.parametrize(
    "weight_shape,input_shape,fn", BLOCK_WEIGHT_MATMUL_USES
)
@pytest.mark.parametrize(
    "registry_name,fp_to_qtensor,item_type", LINEAR_FORMATS
)
def test_block_weight_matmul_uses_export_as_einsum(
    tmp_path,
    registry_name,
    fp_to_qtensor,
    item_type,
    weight_shape,
    input_shape,
    fn,
):
    model = _BlockWeightUse(fp_to_qtensor(torch.randn(*weight_shape)), fn)
    target = tract_target(_matmul_min_tract_version(fp_to_qtensor))
    target.check_io = False
    archive_path = tmp_path / "model.nnef.tgz"
    export_model_to_nnef(
        model.eval(), (torch.randn(*input_shape),), archive_path, target
    )
    ops = _graph_ops(archive_path)
    assert "tract_core_einsum" in ops, ops
    assert not {"matmul", "transpose", "addmm"} & set(ops), ops


@pytest.mark.parametrize(
    "weight_shape,input_shape,fn", BLOCK_WEIGHT_UNSUPPORTED_USES
)
@pytest.mark.parametrize(
    "registry_name,fp_to_qtensor,item_type", LINEAR_FORMATS
)
def test_block_weight_unsupported_uses_reject(
    tmp_path,
    registry_name,
    fp_to_qtensor,
    item_type,
    weight_shape,
    input_shape,
    fn,
):
    model = _BlockWeightUse(fp_to_qtensor(torch.randn(*weight_shape)), fn)
    target = tract_target(_matmul_min_tract_version(fp_to_qtensor))
    target.check_io = False
    with pytest.raises(
        T2NErrorNotImplemented, match="tract only multiplies block format"
    ):
        export_model_to_nnef(
            model.eval(),
            (torch.randn(*input_shape),),
            tmp_path / "model.nnef.tgz",
            target,
        )


@pytest.mark.parametrize(
    "weight_shape,input_shape,fn", BLOCK_WEIGHT_MATMUL_USES
)
@pytest.mark.parametrize(
    "inference_target,registry_name,fp_to_qtensor,item_type",
    LINEAR_TRACT_CASES,
)
def test_block_weight_matmul_uses_with_tract(
    inference_target,
    registry_name,
    fp_to_qtensor,
    item_type,
    weight_shape,
    input_shape,
    fn,
):
    with torch.no_grad():
        model = _BlockWeightUse(fp_to_qtensor(torch.randn(*weight_shape)), fn)
        check_model_io_test(
            model=model.eval(),
            test_input=torch.randn(*input_shape),
            inference_target=inference_target,
        )


@pytest.mark.parametrize("bias", [False, True])
def test_batched_q8_linear(bias):
    model = nn.Linear(32, 8, bias=bias).eval()
    model.weight = nn.Parameter(
        fp_to_tract_q8_0_with_min_max_calibration(torch.randn(8, 32)),
        requires_grad=False,
    )
    check_model_io_test(
        model=model,
        test_input=torch.randn(1, 5, 32),
        inference_target=TractNNEF("0.23.12"),
    )


@pytest.mark.parametrize(
    "target,reason",
    [
        (KhronosNNEF("1.0.5", check_io=False), "TractNNEF"),
        (tract_target("0.23.11"), "tract >= 0.23.12"),
    ],
)
def test_batched_q8_linear_rejects_unsupported_target(tmp_path, target, reason):
    model = nn.Linear(32, 8).eval()
    model.weight = nn.Parameter(
        fp_to_tract_q8_0_with_min_max_calibration(torch.randn(8, 32)),
        requires_grad=False,
    )
    with pytest.raises(
        T2NErrorNotImplemented,
        match=re.escape(f"Q8_0 matmul weights require {reason}"),
    ):
        export_model_to_nnef(
            model,
            (torch.randn(1, 5, 32),),
            tmp_path / "linear.nnef.tgz",
            target,
        )
