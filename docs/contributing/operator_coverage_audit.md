# Operator coverage audit

## Runtime baseline

The December 2026 audit uses tract 0.23.11, the published runtime selected
by `TractNNEF.latest()`. The default remains on that release until a newer
CLI release is available. BF16 export and newer GGML block-format matmul
paths require an explicit tract >= 0.23.12 target and a compatible binary.
Existing minimum-version checks remain in place for older targets.

## Re-enabled property tests

Nineteen specs no longer carry expected-failure exclusions:

- Boolean reductions: `any(dim)` and `all(dim)`.
- Scatter: `scatter_add` and `scatter_reduce` sum, product, minimum,
  and maximum with the currently supported options.
- Indexed updates: `index_fill`, `index_copy`, `index_add`, and
  `index_put(accumulate=True)`.
- Floating-point classifiers: `isnan`, `isinf`, `isposinf`, and `isneginf`.
- Nearest-exact 2D interpolation.
- Grid sampling: bilinear/zeros, nearest/border, and bicubic/reflection.

The old exclusions cited missing runtime operators or historical numerical
failures. Re-enabling a spec verifies its tested configurations; it does
not establish support for all operator options or dtypes.

## Remaining failures

Sixteen specs retain executable, strict expected-failure marks:

| Family | Current limitation |
| --- | --- |
| Rounded division, `floor_divide`, `remainder`, `fmod` | Division precision can move an exact integer quotient below its boundary. Explicit equal-operand counterexamples retain the failure. |
| `signbit` | Negative zero is treated as nonnegative. |
| `isclose` | Finite versus infinite inputs can compare equal. |
| `atan2` | Zero/zero yields NaN rather than zero; signed-zero handling is also incomplete. |
| Native layer/group normalization | Direct ATen node signatures do not match the emitter's unpacking. |
| RMSNorm | The emitter substitutes `1e-6` for an unspecified epsilon instead of the input dtype's epsilon. An f32 input filled with `0.001` produces `0.707107` instead of PyTorch's `0.945245`. |
| Linear 1D, bilinear 2D with either corner mode, trilinear 3D, bicubic 2D interpolation | Runtime support exists, but explicit f32 examples exceed the existing 1e-6 tolerance. The exclusions no longer claim the operators are missing. |
| Complex `sgn` | Squared magnitudes underflow for tiny complex values. |

Numerical counterexamples are stored in `OpSpec.regression_samples` and
run as Hypothesis explicit examples. A short random sweep alone missed
several of these bugs. The interpolation tolerances have not been relaxed.
Samples that require newer PyTorch APIs use factories evaluated at test
execution, so older supported versions can still import the catalog.

Expected failures execute instead of being skipped. An unexpected pass
fails CI and prompts removal or revision of the exclusion; unexpected
exception types also fail. Native normalization currently expects
`ValueError`, while numerical comparison failures expect `AssertionError`.

Spec names are kept stable because the committed ONNX measurements refer
to them. A historical `-xfail` suffix does not itself mark a failure;
`xfail_reason` is the authoritative field.

## Reading the support page

The TractNNEF table is derived from registered translations. This audit
changes test coverage, not emitter registration, so its operator counts
do not increase. The measured ONNX artifact is unchanged. For exact
limitations, consult the specs and their executable counterexamples.
