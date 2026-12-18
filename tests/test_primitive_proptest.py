r"""Hypothesis-driven property tests for torch-to-nnef primitives.

This file is intentionally tiny: the heavy lifting lives in
`tests.proptest` (strategies, joint composites, comparator, op registry).
Each entry in :data:`tests.proptest.op_specs.REGISTRY` becomes one
parametrized pytest case here, and hypothesis sweeps shapes/dtypes/values
within the spec's strategy.

Run with::

    pytest tests/test_primitive_proptest.py -m proptest -v \
        --hypothesis-show-statistics --proptest-frontend=both
"""

import pytest
import torch
from hypothesis import example, given

from torch_to_nnef.exceptions import T2NErrorNotImplemented
from torch_to_nnef.frontend import CAPTURE_FRONTENDS, Frontend
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.utils import torch_version

from .proptest.comparator import (
    ProptestComparatorError,
    assert_outputs_close_nan_aware,
)
from .proptest.frontend_specs import frontend_spec
from .proptest.nnef_gap import assert_nnef_gap
from .proptest.op_specs import REGISTRY, OpSample, OpSpec
from .wrapper import BinaryPrimitive

pytestmark = pytest.mark.proptest


def pytest_generate_tests(metafunc):
    """One registry, selectable capture frontends, frontend-specific IDs."""
    if "frontend" not in metafunc.fixturenames:
        return
    selected = metafunc.config.getoption("proptest_frontend")
    frontends = (
        CAPTURE_FRONTENDS if selected == "both" else (Frontend(selected),)
    )
    params = []
    for spec in REGISTRY:
        for frontend in frontends:
            marks = []
            if frontend == Frontend.TORCH_EXPORT and torch_version() < "2.6.0":
                marks.append(
                    pytest.mark.skip(reason="torch_export needs torch >= 2.6")
                )
            if (
                frontend == Frontend.TORCH_EXPORT
                and torch_version() < "2.7.0"
                and metafunc.function.__name__ == "test_op_property_dynamic"
                and spec.name in ("stft", "fft_rfftn", "fft_irfftn")
            ):
                marks.append(
                    pytest.mark.xfail(
                        strict=True,
                        raises=pytest.RaisesExc(
                            T2NErrorNotImplemented,
                            match=r"torch_export capture failed .*aten\._fft_",
                        ),
                        reason="PyTorch 2.6 symbolic FFT capture gap (#15)",
                    )
                )
            # Native norm tuple outputs are normalized by the export adapter.
            # Their legacy emitter arity failures apply only to JIT.
            jit_only_failure = spec.name in (
                "native_layer_norm-xfail",
                "native_group_norm-xfail",
            )
            if spec.xfail_reason is not None and not (
                frontend == Frontend.TORCH_EXPORT and jit_only_failure
            ):
                marks.append(
                    pytest.mark.xfail(
                        reason=spec.xfail_reason,
                        raises=spec.xfail_raises,
                        strict=True,
                    )
                )
            params.append(
                pytest.param(
                    frontend_spec(spec, frontend),
                    frontend,
                    id=f"{frontend.value}-{spec.name}",
                    marks=marks,
                )
            )
    metafunc.parametrize(("spec", "frontend"), params)


def test_op_property(spec: OpSpec, frontend: Frontend) -> None:
    """Run hypothesis examples against tract for one op spec."""
    target = TractNNEF.latest()

    if spec.nnef_gap is not None:
        # No translation exists, so there is nothing to compare against.
        # Assert the declared failure instead: that keeps the marker
        # honest, and turns "someone implemented this" into a test
        # failure rather than a stale support page.
        @given(sample=spec.sample_st)
        def _inner_gap(sample: OpSample) -> None:
            assert_nnef_gap(
                gap=spec.nnef_gap,
                spec_name=spec.name,
                model=sample.module,
                inputs=sample.inputs,
                inference_target=target,
                frontend=frontend,
            )

        _inner_gap()
        return

    @given(sample=spec.sample_st)
    def _inner(sample: OpSample) -> None:
        assert_outputs_close_nan_aware(
            model=sample.module,
            inputs=sample.inputs,
            inference_target=target,
            tolerance=spec.tolerance,
            nondeterministic=spec.nondeterministic,
            frontend=frontend,
        )

    for sample in spec.regression_samples:
        if callable(sample):
            sample = sample()
        _inner = example(sample=sample)(_inner)
    _inner()


@pytest.mark.xfail(
    strict=True,
    raises=ProptestComparatorError,
    reason="tract EinSum codegen rejects symbolic contraction reshapes",
)
def test_tensordot_symbolic_contraction_codegen():
    """Retain the CI counterexample until tract supports this reshape."""
    inputs = (torch.zeros(2, 2), torch.zeros(2, 2, 2))
    model = BinaryPrimitive(
        lambda x, y: torch.tensordot(x, y, dims=([0, 1], [1, 2]))
    )
    target = TractNNEF.latest().with_dynamic_axes(
        _dynamic_axes_for_inputs(inputs)
    )
    try:
        assert_outputs_close_nan_aware(model, inputs, target)
    except ProptestComparatorError as error:
        assert "fold_k_in_input_1: Reshape" in str(error)
        assert "Incompatible reshape" in str(error)
        raise


def _dynamic_axes_for_inputs(inputs):
    """Mark axis 0 of every rank>=1 input as a runtime dim.

    Inputs that share the same axis-0 size in the drawn sample share
    the same symbolic dim name (`d_axis0_<size>`); this matches the
    tracing constraint that "these two dims are equal" so ops like
    `reshape_as` / `dot` whose semantics require axis-0 equality keep
    that fact visible to tract's shape inference. Inputs of different
    sizes get different names, mirroring the "these dims are unrelated"
    case (e.g. `mv`'s (M, K) and (K,) where M != K).
    """
    config = {}
    for i, t in enumerate(inputs):
        if t.ndim >= 1:
            config[f"input_{i}"] = {0: f"d_axis0_size{int(t.shape[0])}"}
    return config


def test_op_property_dynamic(spec: OpSpec, frontend: Frontend) -> None:
    """Same as `test_op_property` but with axis 0 marked dynamic.

    Specs opt in via `dynamic_axes_compatible=True`. The default is
    False so this driver only exercises ops that have been deliberately
    audited for dynamic-axes correctness.
    """
    if spec.nnef_gap is not None:
        # Nothing to gain: the static variant already asserts the gap,
        # and a missing emitter is missing at any axis configuration.
        pytest.skip(f"t2n gap ({spec.nnef_gap.stage.value})")
    if not spec.dynamic_axes_compatible:
        pytest.skip(
            spec.dynamic_axes_skip_reason
            or "spec opted out of the dynamic-axes proptest variant"
        )
    base_target = TractNNEF.latest()

    @given(sample=spec.sample_st)
    def _inner(sample: OpSample) -> None:
        shapes = None
        if frontend == Frontend.TORCH_EXPORT:
            # Infer a valid contract: arbitrary draws include broadcast size 1
            # and intrinsically fixed axes. Explicit Dim rejection is tested
            # separately; AUTO must not be presented as a fully dynamic axis.
            target = base_target
            shapes = tuple(
                {0: torch.export.Dim.AUTO} if x.ndim else None
                for x in sample.inputs
            )
        else:
            target = base_target.with_dynamic_axes(
                _dynamic_axes_for_inputs(sample.inputs)
            )
        assert_outputs_close_nan_aware(
            model=sample.module,
            inputs=sample.inputs,
            inference_target=target,
            tolerance=spec.tolerance,
            nondeterministic=spec.nondeterministic,
            frontend=frontend,
            export_dynamic_shapes=shapes,
        )

    _inner()
