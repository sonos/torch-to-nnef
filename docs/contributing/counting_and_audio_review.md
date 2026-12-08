# Counting operators and audio review

Reviewed on 2026-12-08 against Tract 0.23.11. The new operators were exercised
with PyTorch 1.13.1, 2.6.0, and 2.14.1; the existing audio suite used PyTorch 2.6.0.

## Implemented scope

| Operator | Behavior | Cost and limits |
| --- | --- | --- |
| `histc` | Fixed bin count, runtime input length and values, explicit or automatic range, empty input, equal-bound expansion, inclusive last bin | O(N + bins). Float32/64; constant bin count and range arguments. Automatic ranges containing NaN/Inf fail. Exports from PyTorch 1.x reject NaNs even with explicit bounds. |
| `bincount` | Runtime `max(input)+1`, `minlength`, optional weights, empty unweighted input | O(N + output length). Negative indices fail. Weighted input must be nonempty. |
| `unique_consecutive` | Adjacent deduplication, flat or along an axis, inverse indices and counts | O(N) flat or O(ND) for N rows of D elements. No sorting. |
| `_unique`, `_unique2`, `unique_dim` | Sorted unique values/rows, inverse indices and counts; backs `torch.unique` | Flat form uses TopK sorting. Row form uses O(N²D) pairwise comparisons and temporary storage. Sorted row form rejects NaNs. |
| `unique_dim_consecutive` | Direct ATen dimension variant, sharing consecutive-row implementation | Same linear comparison path as `unique_consecutive(dim=...)`. |
| `isin` | Tensor/scalar overloads, dtype promotion, empty sets, inversion, runtime set lengths | O(NM) pairwise comparison storage for N elements and M test values. `assume_unique` is an optional optimization hint and is not required by this implementation. |

Counting and uniqueness require Tract >= 0.23.11. Uniqueness uses
`tract_onnx_non_zero` to express its data-dependent output length, so custom
runtimes must register `tract-onnx-opl`; the CLI needs `--nnef-tract-onnx`.
T2N's runner already enables it. These are whole-tensor dynamic operators;
this does not establish pulse/streaming support for data-dependent lengths.

### Deliberate restrictions and known numerical issue

- Float16 histc is rejected. PyTorch accumulates rounded thread-local counts:
  3,000 identical half-precision inputs yield 2,048 with one CPU thread but
  3,000 with four threads. Integer accumulation followed by a cast cannot
  reproduce that behavior. Cast inputs to float32 before histc to use this
  translation with well-defined counts for that example.
- PyTorch 1.x histogram kernels divide before multiplying by the bin count;
  the export preserves that order. They also convert NaNs into integer indices
  with platform-dependent results, so those exports reject NaN inputs instead
  of silently adopting the newer behavior. PyTorch 2.x exports ignore NaNs
  with explicit bounds. See the [1.13 CPU kernel](https://github.com/pytorch/pytorch/blob/v1.13.1/aten/src/ATen/native/cpu/HistogramKernel.cpp)
  and [2.0 CPU kernel](https://github.com/pytorch/pytorch/blob/v2.0.0/aten/src/ATen/native/cpu/HistogramKernel.cpp).
- PyTorch returns integer output for an empty weighted bincount but floating
  output for nonempty weighted input. A typed graph cannot change its output
  dtype between runs. Empty weighted traces are rejected, and a runtime guard
  rejects an input that becomes empty.
- PyTorch's sorted row comparator does not provide a consistent NaN ordering.
  Sorted dimension-wise uniqueness rejects NaNs rather than silently changing
  the value order and inverse mapping. Consecutive uniqueness retains its
  tested NaN behavior. Flat unique exports from PyTorch >= 2.2 also support
  NaNs; older CPU kernels use a hash table, so those exports reject NaNs and
  require `sorted=True`. Their optional inverse output is retained when only
  counts are requested, matching the legacy ATen kernel.
- Histc follows the exporting PyTorch version's arithmetic order and rounds
  intermediate results to the input dtype. Tract 0.23.11 nevertheless rewrites
  floating division into reciprocal multiplication. This can change float64
  counts for values within an ULP of a bin boundary. The ten-bin regression in
  `tests/test_histogram.py` remains a strict expected failure, not a relaxed
  count comparison. Exact float64 boundary parity needs a Tract fix or a native
  histogram primitive. PyTorch's binning arithmetic is documented in its
  [CPU histogram kernel](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cpu/HistogramKernel.cpp).
- Row-wise sorted uniqueness and membership are portable fallbacks, not good
  choices for large row sets or vocabularies without a memory budget. Benchmark
  representative model sizes before relying on them in production.

The support table records the new registered translations. Existing ONNX
measurements were preserved; the expanded property strategies have not been
remeasured through ONNX.

Validation covers focused operator tests, static/dynamic CI property cases,
the support-gap catalog, and trace attribution. The float64 histogram boundary
case remains a strict expected failure. Float16 rejection tests are skipped
on PyTorch 1.13 because its own CPU kernel rejects Half before export can run.
Scalar membership regressions compare float64 values one ULP apart with
Python scalars in both argument orders, including inversion. A broader
attribution run hit two unrelated removals in PyTorch 2.14 (`torch.cholesky`
and `torch.qr`).

## Audio findings

The existing `tests/test_fft.py` and `tests/test_mod.py` suite passes all 42
cases with PyTorch 2.6.0 / Tract 0.23.11. It includes FFTs, STFT/iSTFT,
spectrograms, mel/MFCC, and the NeMo-style featurizer. This is coverage of
those configurations, not a claim that every audio overload works.

Additional probes on PyTorch 2.14.1 / Tract 0.23.11:

| Probe | Result | Interpretation |
| --- | --- | --- |
| Public STFT with Hann window, centered or uncentered | Pass | The normal explicit-window path works. |
| Same centered STFT at time lengths 32, 48, and 20 using one export | Pass | Dynamic time works for this configuration. It does not prove chunk-state/pulse equivalence. |
| Public STFT with `window=None`; direct ATen STFT without a window | Fail: `PythonConstant` has no `dtype` | A real public API gap: the emitter assumes a tensor window. |
| Global `torch.norm(x)` | Fail: `NoneType` is not iterable | Missing all-axes handling also affects a public API, not just direct ATen calls. |
| Direct scalar `aten::norm` | Fail: expected four inputs, got two | Schema normalization is needed. |
| Public grouped `nn.ConvTranspose1d`, stride 2 and output padding 1 | Pass | Ordinary constant-weight audio decoder layers already have a working path. |
| Direct `aten::conv_transpose1d/2d/3d` with runtime weights | Fail: `NoneType` has no `shape` | The shared emitter repacks `weight_node.data` and assumes weights are constants. This is a runtime-weight limitation, not evidence that all transposed convolutions are missing. |

## Recommended next work

1. **Normalize STFT defaults and overloads.** Materialize the rectangular
   window for `None`, resolve default hop/win lengths, and select schemas by
   their actual arguments rather than PyTorch version alone. Test explicit and
   absent windows, center on/off, shortened windows, normalization, one/two-sided
   spectra, and changing time lengths. This closes an observed public API crash
   with a bounded change to existing audio support.
2. **Normalize global/scalar norm schemas.** Convert omitted axes to all input
   axes, support the two-argument ATen form, and verify keepdim and dtype
   behavior. This benefits audio normalization and other model families.
3. **Support runtime transposed-convolution weights when a model needs them.**
   Move the weight reshape/transpose into the graph. Include grouped channels,
   output padding, bias/no bias, and dynamic time. Keep constant-weight public
   modules as regression cases.
4. **Validate a concrete streaming audio pipeline.** Compare full-signal and
   chunked STFT/featurizer execution with explicit overlap/state, framing, and
   end-of-stream handling. Dynamic time alone does not demonstrate correct
   streaming boundaries. Choose an actual target model before adding more
   speculative audio primitives.
