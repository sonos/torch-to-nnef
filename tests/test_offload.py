import gc
import tempfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.utils import (
    TRACT_INFERENCES_TO_TESTS_APPROX,
    check_model_io_test,
    skipif_limited_offload_support,
    skipif_unsupported_qtensor,
    skipif_unsupported_tensor_updater,
)
from torch_to_nnef.compress import DEFAULT_COMPRESSION
from torch_to_nnef.inference_target.tract import TractCheckTolerance
from torch_to_nnef.nnef_io.writer import Writer, write_nnef_tensor
from torch_to_nnef.tensor.offload import (
    ON_DISK_DEVICE_MAP_KEY,
    WEIGHTS_NAME,
    OffloadedTensor,
    t2n_load_checkpoint_and_dispatch,
)
from torch_to_nnef.tensor.opaque import (
    OFFLOAD_STATE_KEY,
    OpaqueTensor,
    SupportsOffloadState,
    set_opaque_tensor_in_params_as_ref,
)
from torch_to_nnef.tensor.quant import fp_to_tract_q8_0_with_min_max_calibration
from torch_to_nnef.tensor.quant.qtract import (
    QTensorTractScaleOnly,
    fp_to_tract_q4_0_with_min_max_calibration,
    fp_to_tract_q8_1_with_min_max_calibration,
)
from torch_to_nnef.torch_graph.ir_graph import module_tracer_into_ir_graph
from torch_to_nnef.torch_graph.ir_module_tracer import TorchModuleTracer
from torch_to_nnef.utils import init_empty_weights


@skipif_limited_offload_support
def test_same_named_offloads_have_independent_lifetimes(tmp_path):
    first = OffloadedTensor.from_original_tensor(
        torch.ones(2), "shared", offload_dir=tmp_path
    )
    first_path = first.offload_path
    second = OffloadedTensor.from_original_tensor(
        torch.full((2,), 2.0), "shared", offload_dir=tmp_path
    )

    assert first.offload_path != second.offload_path
    assert first_path.exists()
    assert second.offload_path.exists()

    del first
    gc.collect()

    assert not first_path.exists()
    assert second.offload_path.exists()
    torch.testing.assert_close(second.reload(), torch.full((2,), 2.0))


@skipif_limited_offload_support
def test_int_opaque_tensor_is_materialized_for_meta_trace():
    # Integer opaque params (codebooks / index tables) carry values tracing
    # must read, so a "meta" trace request must still materialize real data
    # instead of a valueless meta placeholder. Float weights stay meta (that
    # is the RAM optimization); only whole-number dtypes are materialized.
    int_weight = torch.arange(24).reshape(4, 6)
    assert not int_weight.dtype.is_floating_point
    with tempfile.TemporaryDirectory() as td:
        offloaded = OffloadedTensor.from_original_tensor(
            int_weight, "codebook", offload_dir=Path(td)
        )
        traced = offloaded._to_trace_tensor("meta")
        assert traced.device.type != "meta"
        assert torch.equal(traced, int_weight)


@skipif_limited_offload_support
def test_offloaded_linear_with_bias_traces_on_target_device(tmp_path):
    model = torch.nn.Linear(3, 4).eval()
    model.weight = torch.nn.Parameter(
        OffloadedTensor.from_original_tensor(
            model.weight.detach(), "weight", offload_dir=tmp_path
        ),
        requires_grad=False,
    )
    model.bias = torch.nn.Parameter(
        OffloadedTensor.from_original_tensor(
            model.bias.detach(), "bias", offload_dir=tmp_path
        ),
        requires_grad=False,
    )

    set_opaque_tensor_in_params_as_ref(model)
    module_tracer_into_ir_graph(
        TorchModuleTracer(model, args=(torch.randn(2, 3),))
    )


@skipif_limited_offload_support
@pytest.mark.parametrize("inference_target", TRACT_INFERENCES_TO_TESTS_APPROX)
def test_offload_tensor_export_with_tract_and_conv2d(inference_target):
    with torch.no_grad():
        k = 3
        y = 8
        in_size = 128
        multiplier = 2
        chan_size = k * multiplier
        test_input = torch.arange(in_size * k * chan_size).float()
        test_input[:3] = 3
        test_input = test_input.reshape(1, in_size, k, chan_size)
        ker = (k, k)
        model = torch.nn.Conv2d(in_size, y, kernel_size=ker).eval()

        original_weight = (
            torch.arange(in_size * y * k * k).reshape(y, -1, *ker).float()
        )

        assert original_weight.shape == model.weight.shape
        with tempfile.TemporaryDirectory() as td:
            offloaded_value = OffloadedTensor.from_original_tensor(
                original_weight, "my_offloaded_weight", offload_dir=Path(td)
            )
            # offloaded_value = original_weight
            model.weight = torch.nn.Parameter(
                offloaded_value, requires_grad=False
            )
            check_model_io_test(
                model=model,
                test_input=test_input,
                inference_target=inference_target,
            )


INFERENCE_TARGET = deepcopy(TRACT_INFERENCES_TO_TESTS_APPROX[0])
INFERENCE_TARGET.check_io_tolerance = TractCheckTolerance.VERY


@skipif_unsupported_qtensor
def test_offload_qtensor_export():
    with torch.no_grad():
        k = 3
        y = 8
        in_size = 32
        multiplier = 2
        chan_size = k * multiplier
        test_input = torch.arange(in_size * k * chan_size).float()
        test_input[:3] = 3
        test_input = test_input.reshape(1, in_size, k, chan_size)
        ker = (k, k)
        model = torch.nn.Conv2d(in_size, y, kernel_size=ker).eval()

        n_elms = in_size * y * k * k
        original_weight = (
            torch.arange(n_elms).reshape(y, -1, *ker).float()
            % (n_elms // 8)
            / n_elms
        )

        assert original_weight.shape == model.weight.shape
        with tempfile.TemporaryDirectory() as td:
            q_tensor = fp_to_tract_q4_0_with_min_max_calibration(
                original_weight
            )
            offloaded_value = OffloadedTensor.from_original_tensor(
                q_tensor, "my_offloaded_weight", offload_dir=Path(td)
            )
            # offloaded_value = original_weight
            model.weight = torch.nn.Parameter(
                offloaded_value, requires_grad=False
            )
            check_model_io_test(
                model=model,
                test_input=test_input,
                inference_target=INFERENCE_TARGET,
            )


@skipif_unsupported_qtensor
@pytest.mark.parametrize(
    "fp_to_qtensor_fn",
    [
        fp_to_tract_q4_0_with_min_max_calibration,
        fp_to_tract_q8_0_with_min_max_calibration,
        fp_to_tract_q8_1_with_min_max_calibration,
    ],
)
def test_offload_qtensor_uses_compact_serialized_state(fp_to_qtensor_fn):
    with tempfile.TemporaryDirectory() as td:
        original_weight = torch.randn(8192, 32, dtype=torch.float16)
        q_tensor = fp_to_qtensor_fn(original_weight)
        offloaded_value = OffloadedTensor.from_original_tensor(
            q_tensor, "my_offloaded_qweight", offload_dir=Path(td)
        )

        fp_payload_size = (
            original_weight.numel() * original_weight.element_size()
        )
        assert offloaded_value.offload_path.stat().st_size < fp_payload_size
        reloaded = offloaded_value.reload()
        assert type(reloaded) is type(q_tensor)
        assert torch.allclose(reloaded.decompress(), q_tensor.decompress())


@skipif_unsupported_qtensor
def test_offload_qtensor_write_uses_compact_state_without_reload(monkeypatch):
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        original_weight = torch.randn(4, 32)
        q_tensor = fp_to_tract_q4_0_with_min_max_calibration(original_weight)
        offloaded_value = OffloadedTensor.from_original_tensor(
            q_tensor, "my_offloaded_qweight", offload_dir=td_path
        )

        ref_dir = td_path / "ref"
        out_dir = td_path / "out"
        ref_dir.mkdir()
        out_dir.mkdir()
        q_tensor.write_in_file(ref_dir, "weight", INFERENCE_TARGET)

        def fail_if_reloaded(*args, **kwargs):
            raise AssertionError("offloaded qtensor writer should not reload")

        def fail_if_full_content_is_built(*args, **kwargs):
            raise AssertionError("offloaded qtensor writer should stream")

        monkeypatch.setattr(OffloadedTensor, "reload", fail_if_reloaded)
        monkeypatch.setattr(
            QTensorTractScaleOnly,
            "_build_binary_dat_content",
            fail_if_full_content_is_built,
        )

        assert offloaded_value.write_qtensor_in_file(
            out_dir, "weight", INFERENCE_TARGET
        )
        assert (out_dir / "weight.dat").read_bytes() == (
            ref_dir / "weight.dat"
        ).read_bytes()


@skipif_unsupported_qtensor
def test_writer_uses_compact_offloaded_qtensor_path(monkeypatch):
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        original_weight = torch.randn(4, 32)
        q_tensor = fp_to_tract_q4_0_with_min_max_calibration(original_weight)
        offloaded_value = OffloadedTensor.from_original_tensor(
            q_tensor, "my_offloaded_qweight", offload_dir=td_path
        )

        ref_dir = td_path / "ref"
        out_dir = td_path / "out"
        ref_dir.mkdir()
        out_dir.mkdir()
        q_tensor.write_in_file(ref_dir, "weight", INFERENCE_TARGET)

        def fail_if_reloaded(*args, **kwargs):
            raise AssertionError("writer should use compact offloaded state")

        monkeypatch.setattr(OffloadedTensor, "reload", fail_if_reloaded)

        graph = SimpleNamespace(
            operations=[
                SimpleNamespace(
                    type="variable",
                    attribs={
                        "custom_datatype": "quant_tensor",
                        "label": "weight",
                    },
                    output=SimpleNamespace(qtensor=offloaded_value),
                )
            ]
        )

        Writer(inference_target=INFERENCE_TARGET)._write_tensors_from_operators(
            graph, out_dir
        )

        assert (out_dir / "weight.dat").read_bytes() == (
            ref_dir / "weight.dat"
        ).read_bytes()


@skipif_limited_offload_support
def test_writer_uses_plain_offloaded_tensor_path(monkeypatch, tmp_path):
    original_weight = torch.randn(4, 32, dtype=torch.float16)
    offloaded_value = OffloadedTensor.from_original_tensor(
        original_weight, "my_offloaded_weight", offload_dir=tmp_path
    )

    ref_dir = tmp_path / "ref"
    out_dir = tmp_path / "out"
    ref_dir.mkdir()
    out_dir.mkdir()
    write_nnef_tensor(
        original_weight.detach().numpy(),
        ref_dir / "weight.dat",
        quantized=False,
    )

    def fail_if_reloaded(*args, **kwargs):
        raise AssertionError("writer should stream plain offloaded tensor")

    monkeypatch.setattr(OffloadedTensor, "reload", fail_if_reloaded)

    graph = SimpleNamespace(
        operations=[
            SimpleNamespace(
                type="variable",
                attribs={"label": "weight"},
                output=SimpleNamespace(
                    data=offloaded_value,
                    quant=None,
                ),
            )
        ]
    )

    Writer(inference_target=INFERENCE_TARGET)._write_tensors_from_operators(
        graph, out_dir
    )

    assert (out_dir / "weight.dat").read_bytes() == (
        ref_dir / "weight.dat"
    ).read_bytes()


class _ToyOpaque(OpaqueTensor, SupportsOffloadState):
    # A second SupportsOffloadState implementation, unrelated to QTensor, used
    # to prove the offload layer dispatches on the serialized state alone. It
    # deliberately has NO ``to_device`` method: the reload path must not
    # require one (device placement is owned by ``from_offload_state``).
    OFFLOAD_STATE_TAG = "tests.toy_opaque.v1"
    last_target_device = None

    @staticmethod
    def __new__(cls, payload):
        obj = torch.Tensor._make_subclass(cls, payload.to(torch.float32), False)
        obj.payload = payload
        return obj

    def _to_base_tensor(self):
        return self.payload.clone()

    def to_offload_state(self):
        return {OFFLOAD_STATE_KEY: self.OFFLOAD_STATE_TAG, "p": self.payload}

    @classmethod
    def from_offload_state(cls, state, target_device=None):
        assert cls.is_offload_state(state), state
        cls.last_target_device = target_device
        payload = state["p"]
        if target_device is not None:
            payload = payload.to(target_device)
        return cls(payload)

    @classmethod
    def write_offload_state_in_file(
        cls, state, dirpath, label, inference_target=None
    ):
        (Path(dirpath) / f"{label}.dat").write_bytes(
            state["p"].numpy().tobytes()
        )


class _NonOpaqueState(torch.Tensor, SupportsOffloadState):
    # A SupportsOffloadState that is NOT an OpaqueTensor. reload() only rebuilds
    # compact state through its OpaqueTensor branch, so _save must NOT compact
    # this one (it would be unreloadable). Used to lock the save/reload gate.
    OFFLOAD_STATE_TAG = "tests.non_opaque_state.v1"
    to_offload_state_called = False

    @staticmethod
    def __new__(cls, base):
        return torch.Tensor._make_subclass(cls, base, False)

    def to_offload_state(self):
        type(self).to_offload_state_called = True
        return {OFFLOAD_STATE_KEY: self.OFFLOAD_STATE_TAG}

    @classmethod
    def from_offload_state(cls, state, target_device=None):
        raise AssertionError("non-opaque state must be pickled plainly")

    @classmethod
    def write_offload_state_in_file(
        cls, state, dirpath, label, inference_target=None
    ):
        raise AssertionError("non-opaque state has no compact writer")


def test_save_does_not_compact_non_opaque_offload_state(tmp_path):
    _NonOpaqueState.to_offload_state_called = False
    tensor = _NonOpaqueState(torch.zeros(2, 2))
    OffloadedTensor._save(tensor, tmp_path, "x")

    assert not _NonOpaqueState.to_offload_state_called
    path = OffloadedTensor._offload_path(tmp_path, "x", tensor.dtype)
    raw = torch.load(path, weights_only=False)
    assert not (isinstance(raw, dict) and OFFLOAD_STATE_KEY in raw)


@skipif_limited_offload_support
def test_offload_dispatches_generic_offload_state(tmp_path):
    # The offload layer must dispatch on the serialized state, not on any
    # concrete tensor class. _ToyOpaque round-trips through save/reload/write
    # without OffloadedTensor knowing anything about it.
    assert not hasattr(_ToyOpaque, "to_device")
    _ToyOpaque.last_target_device = None
    payload = torch.arange(6).reshape(2, 3)
    offloaded = OffloadedTensor.from_original_tensor(
        _ToyOpaque(payload), "toy", offload_dir=tmp_path
    )
    # _save dispatched to to_offload_state: the pickle is the compact dict,
    # not the tensor subclass.
    raw = torch.load(offloaded.offload_path, weights_only=False)
    assert isinstance(raw, dict)
    assert raw[OFFLOAD_STATE_KEY] == _ToyOpaque.OFFLOAD_STATE_TAG
    # reload dispatched to from_offload_state via the registry and delegated
    # device placement to it (no to_device call on the reconstructed object).
    reloaded = offloaded.reload()
    assert type(reloaded) is _ToyOpaque
    assert torch.equal(reloaded.payload, payload)
    assert _ToyOpaque.last_target_device == offloaded.target_device
    # write dispatched generically too.
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    assert offloaded.write_qtensor_in_file(out_dir, "toy", None)
    assert (out_dir / "toy.dat").read_bytes() == payload.numpy().tobytes()


def test_offload_state_subclass_without_own_tag_is_not_reregistered():
    # Subclassing a registered SupportsOffloadState without redeclaring the tag
    # must not raise (nor shadow the ancestor in the registry).
    from torch_to_nnef.tensor.opaque import resolve_offload_state

    class _ToySub(_ToyOpaque):
        pass

    assert _ToySub.OFFLOAD_STATE_TAG == _ToyOpaque.OFFLOAD_STATE_TAG
    resolved = resolve_offload_state(
        {OFFLOAD_STATE_KEY: _ToyOpaque.OFFLOAD_STATE_TAG}
    )
    assert resolved is _ToyOpaque


@skipif_limited_offload_support
def test_offload_change_dtype():
    with tempfile.TemporaryDirectory() as td:
        offloaded_value = OffloadedTensor.from_original_tensor(
            torch.rand(10, 10, dtype=torch.float32),
            "my_offloaded_weight",
            offload_dir=Path(td),
        )
        offloaded_value = offloaded_value.to(torch.float16)
        assert offloaded_value.dtype == torch.float16
        assert offloaded_value.reload().dtype == torch.float16


@skipif_limited_offload_support
@pytest.mark.parametrize(
    "to_args",
    [
        pytest.param(((), {"device": "cpu", "dtype": torch.float16}), id="kw"),
        pytest.param((("cpu",), {"dtype": torch.float16}), id="mixed"),
        pytest.param((("cpu", torch.float16), {}), id="positional"),
        pytest.param(
            ((torch.zeros(1, dtype=torch.float16),), {}), id="other-tensor"
        ),
        pytest.param(
            ((torch.float16,), {"non_blocking": True}), id="non-blocking"
        ),
    ],
)
def test_offload_to_accepts_tensor_to_signatures(to_args):
    args, kwargs = to_args
    with tempfile.TemporaryDirectory() as td:
        offloaded_value = OffloadedTensor.from_original_tensor(
            torch.rand(10, 10, dtype=torch.float32),
            "my_offloaded_weight",
            offload_dir=Path(td),
        )
        offloaded_value = offloaded_value.to(*args, **kwargs)
        assert offloaded_value.dtype == torch.float16
        assert offloaded_value.target_device == torch.device("cpu")
        assert offloaded_value.reload().dtype == torch.float16


@skipif_limited_offload_support
def test_offload_to_device_only_keeps_dtype():
    with tempfile.TemporaryDirectory() as td:
        offloaded_value = OffloadedTensor.from_original_tensor(
            torch.rand(10, 10, dtype=torch.float32),
            "my_offloaded_weight",
            offload_dir=Path(td),
        )
        offloaded_value = offloaded_value.to(device="meta")
        assert offloaded_value.dtype == torch.float32
        assert offloaded_value.target_device == torch.device("meta")


@skipif_limited_offload_support
def test_offload_set_updates_payload():
    with tempfile.TemporaryDirectory() as td:
        offloaded_value = OffloadedTensor.from_original_tensor(
            torch.ones(2, 3),
            "my_offloaded_weight",
            offload_dir=Path(td),
        )
        new_value = torch.arange(6).reshape(2, 3).float()
        offloaded_value.set_(new_value)
        assert torch.equal(offloaded_value.reload(), new_value)


@skipif_unsupported_qtensor
def test_offload_set_updates_nested_qtensor_payload():
    with tempfile.TemporaryDirectory() as td:
        original_weight = torch.arange(64).reshape(2, 32).float()
        offloaded_value = OffloadedTensor.from_original_tensor(
            original_weight,
            "my_offloaded_weight",
            offload_dir=Path(td),
        )
        q_tensor = fp_to_tract_q4_0_with_min_max_calibration(original_weight)
        offloaded_q_tensor = OffloadedTensor.from_original_tensor(
            q_tensor,
            "my_offloaded_qweight",
            offload_dir=Path(td),
        )

        offloaded_value.set_(offloaded_q_tensor)

        reloaded = offloaded_value.reload()
        assert type(reloaded) is type(q_tensor)
        assert torch.allclose(reloaded.decompress(), q_tensor.decompress())


@skipif_limited_offload_support
@pytest.mark.parametrize("copy_requested", [False, True])
@pytest.mark.parametrize("signature", ["keyword", "dtype", "device", "tensor"])
def test_offload_to_copy_argument(tmp_path, copy_requested, signature):
    values = torch.arange(100, dtype=torch.float32).reshape(10, 10)
    original = OffloadedTensor.from_original_tensor(
        values, "weight", offload_dir=tmp_path
    )
    if signature == "keyword":
        result = original.to(dtype=torch.float16, copy=copy_requested)
    elif signature == "dtype":
        result = original.to(torch.float16, False, copy_requested)
    elif signature == "device":
        result = original.to("cpu", torch.float16, False, copy_requested)
    else:
        result = original.to(
            torch.empty(0, dtype=torch.float16), False, copy_requested
        )
    assert torch.equal(result.reload(), values.half())
    if copy_requested:
        assert result is not original
        assert result.offload_path != original.offload_path
        assert original.dtype == torch.float32
        assert torch.equal(original.reload(), values)
        del result
        assert original.offload_path.exists()
        assert torch.equal(original.reload(), values)
    else:
        assert result is original


@skipif_limited_offload_support
def test_offload_to_copy_without_conversion(tmp_path):
    values = torch.randn(4, 4)
    original = OffloadedTensor.from_original_tensor(
        values, "weight", offload_dir=tmp_path
    )
    assert original.to(copy=False) is original
    copied = original.to(copy=True)
    assert copied is not original
    assert copied.offload_path != original.offload_path
    assert torch.equal(copied.reload(), values)
    copied.to(torch.float16)
    assert torch.equal(original.reload(), values)


@skipif_limited_offload_support
def test_offload_to_rejects_invalid_copy_before_mutation(tmp_path):
    original = OffloadedTensor.from_original_tensor(
        torch.randn(4, 4), "weight", offload_dir=tmp_path
    )
    with pytest.raises(TypeError):
        original.to(torch.float16, copy="yes")
    with pytest.raises(TypeError):
        original.to(torch.float16, False, True, copy=True)
    assert original.dtype == torch.float32
    assert original.offload_path.exists()


@skipif_limited_offload_support
@pytest.mark.parametrize("device", [None, "cpu", "meta"])
@pytest.mark.parametrize("dtype", [None, torch.float16])
def test_offload_copy_from_meta_target_preserves_payload(
    tmp_path, device, dtype
):
    values = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    original = OffloadedTensor.from_original_tensor(
        values, "weight", offload_dir=tmp_path
    ).to(device="meta")

    copied = original.to(device=device, dtype=dtype, copy=True)

    assert copied.target_device == torch.device(device or "meta")
    assert copied.offload_path != original.offload_path
    assert torch.equal(copied.reload(device="cpu"), values.to(dtype=dtype))
    assert copied.dtype == (dtype or values.dtype)
    assert original.target_device == torch.device("meta")
    assert original.dtype == values.dtype
    assert torch.equal(original.reload(device="cpu"), values)


@skipif_limited_offload_support
@pytest.mark.parametrize("dtype", [None, torch.float16])
def test_offload_copy_ignores_residency_target_override(tmp_path, dtype):
    from torch_to_nnef.tensor.residency import TensorResidencyPool

    values = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    original = OffloadedTensor.from_original_tensor(
        values, "weight", offload_dir=tmp_path
    )
    with TensorResidencyPool() as pool, pool.scope(device="meta"):
        assert original.reload().device.type == "meta"
        copied = original.to(dtype=dtype, copy=True)
    assert copied.target_device == original.target_device == torch.device("cpu")
    assert torch.equal(copied.reload(), values.to(dtype=dtype))
    assert torch.equal(original.reload(), values)


@skipif_limited_offload_support
def test_offload_copy_reads_live_resident_values(tmp_path):
    from torch_to_nnef.tensor.residency import TensorResidencyPool

    values = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    original = OffloadedTensor.from_original_tensor(
        values, "weight", offload_dir=tmp_path
    )
    # The pool distinguishes cpu:0 from cpu, exercising a non-default
    # resident device without requiring a GPU in the test environment.
    with (
        TensorResidencyPool() as pool,
        pool.scope(device="cpu:0"),
        pool.acquire(original, device="cpu:0", mode="read_write") as live,
    ):
        live.add_(10)
        copied = original.to(copy=True)
        assert copied.target_device == original.target_device
        assert torch.equal(copied.reload(device="cpu"), values + 10)
    assert torch.equal(original.reload(), values + 10)


@skipif_limited_offload_support
@pytest.mark.parametrize("scope_device", ["meta", "cpu:0"])
@pytest.mark.parametrize("active_lease", [False, True])
@pytest.mark.parametrize("dtype", [None, torch.float16])
def test_offload_copy_uses_resident_values_across_scope_devices(
    tmp_path, scope_device, active_lease, dtype
):
    from torch_to_nnef.tensor.residency import TensorResidencyPool

    values = torch.tensor([1.0, 2.0])
    source = OffloadedTensor.from_original_tensor(
        values, "weight", offload_dir=tmp_path
    )
    with TensorResidencyPool() as pool:
        with pool.acquire(source, mode="read_write") as live:
            live.add_(10)
            if active_lease:
                with pool.scope(device=scope_device):
                    copied = source.to(dtype=dtype, copy=True)
        if not active_lease:
            with pool.scope(device=scope_device):
                copied = source.to(dtype=dtype, copy=True)
        # Neither an active lease nor an exited dirty lease is flushed yet.
        assert torch.equal(source._reload_unmanaged(device="cpu"), values)
        assert torch.equal(pool.resolve(source), values + 10)
        assert torch.equal(copied.reload(), (values + 10).to(dtype=dtype))
        assert copied.target_device == source.target_device
    assert torch.equal(source.reload(), values + 10)


@skipif_limited_offload_support
def test_offload_dispatch_from_relative_checkpoint_dir(tmp_path, monkeypatch):
    torch.save(torch.nn.Linear(4, 4).state_dict(), tmp_path / WEIGHTS_NAME)
    offload_dir = tmp_path / "offload"
    offload_dir.mkdir()
    monkeypatch.chdir(tmp_path.parent)
    with init_empty_weights():
        model = torch.nn.Linear(4, 4)
    t2n_load_checkpoint_and_dispatch(
        model,
        Path(tmp_path.name),
        device_map=ON_DISK_DEVICE_MAP_KEY,
        offload_dir=offload_dir,
    )
    assert isinstance(model.weight.data, OffloadedTensor)


class _TiedEmbeddingHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(16, 64)
        self.head = torch.nn.Linear(64, 16, bias=False)
        self.head.weight = self.emb.weight


@skipif_limited_offload_support
@skipif_unsupported_qtensor
@skipif_unsupported_tensor_updater
def test_offload_compress_tied_weights(tmp_path):
    torch.save(_TiedEmbeddingHead().state_dict(), tmp_path / WEIGHTS_NAME)
    offload_dir = tmp_path / "offload"
    offload_dir.mkdir()
    with init_empty_weights():
        model = _TiedEmbeddingHead()
    t2n_load_checkpoint_and_dispatch(
        model,
        tmp_path,
        device_map=ON_DISK_DEVICE_MAP_KEY,
        offload_dir=offload_dir,
    )
    model.head.weight = model.emb.weight
    DEFAULT_COMPRESSION["min_max_q4_0_with_embeddings"](model)
    assert model.head.weight is model.emb.weight


def test_new_offload_dir_is_removed_at_exit(tmp_path):
    """Files of tensors still alive at shutdown go with their directory."""
    import subprocess
    import sys

    parent = tmp_path / "disk" / "offload"
    script = (
        "import sys, torch\n"
        "from pathlib import Path\n"
        "from torch_to_nnef.tensor.offload import (\n"
        "    OffloadedTensor, new_offload_dir)\n"
        "d = new_offload_dir(Path(sys.argv[1]))\n"
        "kept = OffloadedTensor.from_original_tensor(\n"
        "    torch.ones(4), 'kept', offload_dir=d)\n"
        "assert any(d.iterdir())\n"
        "print(d)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script, str(parent)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    created = Path(out.strip().splitlines()[-1])
    assert created.parent == parent
    assert not created.exists()
    assert parent.exists()


def test_new_offload_dir_resolves_a_relative_parent(tmp_path, monkeypatch):
    from torch_to_nnef.tensor.offload import new_offload_dir

    monkeypatch.chdir(tmp_path)
    created = new_offload_dir(Path("relative"))
    assert created.is_absolute()
    assert created.parent == (tmp_path / "relative").resolve()
