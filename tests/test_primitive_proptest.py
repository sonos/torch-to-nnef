r"""Hypothesis-driven property tests for torch-to-nnef primitives.

This file is intentionally tiny: the heavy lifting lives in
`tests.proptest` (strategies, joint composites, comparator, op registry).
Each entry in :data:`tests.proptest.op_specs.REGISTRY` becomes one
parametrized pytest case here, and hypothesis sweeps shapes/dtypes/values
within the spec's strategy.

Run with::

    pytest tests/test_primitive_proptest.py -m proptest -v \
        --hypothesis-show-statistics
"""

import pytest
import torch
from hypothesis import example, given

from torch_to_nnef.inference_target import TractNNEF

from .proptest.comparator import (
    ProptestComparatorError,
    assert_outputs_close_nan_aware,
)
from .proptest.nnef_gap import assert_nnef_gap
from .proptest.op_specs import REGISTRY, OpSample, OpSpec
from .wrapper import BinaryPrimitive

pytestmark = pytest.mark.proptest


def _spec_params():
    """Execute known failures and fail CI when their exclusion goes stale."""
    return [
        pytest.param(
            spec,
            id=spec.name,
            marks=(
                pytest.mark.xfail(
                    reason=spec.xfail_reason,
                    raises=spec.xfail_raises,
                    strict=True,
                )
                if spec.xfail_reason is not None
                else ()
            ),
        )
        for spec in REGISTRY
    ]


@pytest.mark.parametrize("spec", _spec_params())
def test_op_property(spec: OpSpec) -> None:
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


@pytest.mark.parametrize("spec", _spec_params())
def test_op_property_dynamic(spec: OpSpec) -> None:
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
        target = base_target.with_dynamic_axes(
            _dynamic_axes_for_inputs(sample.inputs)
        )
        assert_outputs_close_nan_aware(
            model=sample.module,
            inputs=sample.inputs,
            inference_target=target,
            tolerance=spec.tolerance,
        )

    _inner()
