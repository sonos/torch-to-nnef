# Experimental export frontend: whole-model parity

Local measurements refreshed on 2026-12-11 use Python 3.13, PyTorch 2.6,
torchvision 0.21 and torchaudio 2.6. Existing whole-model configurations run
against Tract 0.23.11 and 0.22.1; the counts include both target versions.

| Existing suite | JIT passed | Export passed | Export failed |
| --- | ---: | ---: | ---: |
| Model zoo | 24 | 24 | 0 |
| Dynamic axes | 32 | 16 | 16 |
| FFT | 82 | 80 | 2 |
| Audio modules | 2 | 0 | 2 |
| Total | 140 | 120 | 20 |

The initial export result was 112/140. Scalar division and scalar extraction
now work, including mini UNet and the shape-derived causal-mask case.
Conformer and unbounded DeepSpeech close four more configurations, bringing
export from 116/140 to 120/140. The remaining 20 failures are 16 broad dynamic
contracts and four PyTorch 2.6 audio capture cases, counted across two targets. The
adapter protects public input names from intermediate renaming so dynamic-axis
lookup does not accidentally fold a renamed input's dimensions. Symbolic Python
numbers have scalar rank, matching the squeezed values emitted by size/select
lowering. A separate regression changes a data-derived `item()` value between
executions, checking that it is not frozen at capture time.

The fresh paired run, including replay tests, reports **336 passed, 28 failed
and one skipped**. The original matrix above remains 140/140 JIT and 120/140
export. Eight additional failures are the six ISTFT and two Filterbank replay
cases on PyTorch 2.6; these pass in the separate PyTorch 2.11 audio job. The
skip is the known JIT Conformer dynamic-mask replay limitation. Optional
models absent from the environment remain unmeasured.

## Multi-length replay

`test_dynamic_replay` exports once per test and executes that artifact at a
second length against eager PyTorch. These checks use Tract 0.23.11. The original
broad-contract tests above remain unchanged and their failures stay visible.

| Case | Replay lengths | JIT | Export with explicit contract |
| --- | --- | --- | --- |
| DeepSpeech | 2, 7, 101 | Pass | Pass with bounded and unbounded axes |
| First/second half slice | 4, 6, 16 | Pass | Pass with `S = 2*half_S`, `2 <= half_S <= 8` |
| Last-three slice | 4, 9, 100 | Pass | Pass with `4 <= S <= 100` |
| Last-three boundary | 3 | Pass | Pass with `3 <= S <= 100` |
| First-thousand slice | 2, 4, 999 | Pass | Pass with `2 <= S <= 999` |
| Repeat by input length | 2, 4, 9 | Pass | Pass with `2 <= S <= 999` |
| Unfold last/middle axis | 4, 7, 32 | Pass | Pass with `4 <= S <= 32` |

That is 28 replay passes per frontend, including three unbounded DeepSpeech
cases.
JIT retains the original size-one capture examples for negative/prefix slicing
and repeat. Export uses size four because PyTorch specializes size-one axes.
The bounded export results do not establish parity outside those bounds.

The shape-derived scalar case also changes sequence/cache lengths from `(10,5)`
to `(3,7)` and `(1,0)`, passing through both frontends under all four naming
schemes. This catches accidental freezing of the second input's dimensions.
The expand-from-`S`-to-`2*S` case is valid only for `S=0` or `S=1`: eager
PyTorch rejects nonempty lengths greater than one. It cannot demonstrate
general dynamic support.

These measurements confirm real JIT flexibility in the tested cases. Stricter
capture is not a substitute for testing the behavior JIT already supports.

## Classification of the remaining dynamic requests

The 16 failures in the original dynamic-axis matrix are eight requests counted
against two Tract versions. The original requests remain unchanged and visible;
the separate `test_export_dynamic_contracts.py` suite qualifies explicit
contracts without silently changing a caller's request.

| Original request | Cases | Eager domain | Classification |
| --- | ---: | --- | --- |
| First/second half slice | 4 | Odd and even lengths are valid | Named-range capture rejects the floor-division relation; explicit `Dim.AUTO` inference supports mixed parity |
| Last-three/prefix slice and repeat, captured at length one | 6 | Other lengths are valid too | Size-one capture specializes the axis; a representative non-unit example is needed |
| Expand `S` to `2*S` | 2 | Only `S=0` or `S=1` | The requested general dynamic behavior is invalid in eager PyTorch |
| Unfold with window three, unbounded axis | 4 | `S >= 3` | The original request admits invalid lengths; the single-window boundary also has version-dependent capture guards |

New positive replay tests cover both frontends on Tract 0.23.11:

| Operation | Explicit export contract | Replay boundaries |
| --- | --- | --- |
| Both half slices, even lengths | `S=2*H`, `2 <= H <= 6` | 4, 6, 8, 12 |
| Both half slices, odd lengths | `S=2*H+1`, `2 <= H <= 6` | 5, 7, 9, 13 |
| Last-three slice | `3 <= S <= 12` | 3, 4, 8, 12 |
| Prefix slice below clamp | `2 <= S <= 999` | 2, 8, 998, 999 |
| Prefix slice above clamp | `1001 <= S <= 1200` | 1001, 1002, 1200 |
| Repeat by length | `1 <= S <= 12` | 1, 2, 8, 12 |
| Unfold last axis | `3 <= S <= 12` | 3, 4, 8, 12 |
| Unfold middle axis | `4 <= S <= 12` | 4, 5, 8, 12 |

Invalid host inputs test both range boundaries and derived-dimension parity.
These named-range contracts are qualified subsets of the eager domain.
Explicit `Dim.AUTO` half-slice replay additionally covers odd and even lengths
2, 3, 7, 8, 9 and 12; the host validator rejects lengths zero and one. AUTO is
an opt-in inferred contract, not a replacement for the original named request. Two additional tests include `S=1000` in prefix-slice contracts:
PyTorch 2.11 passes, while 2.6 excludes that clamp boundary. The middle-axis
unfold contract including `S=3` passes on 2.6 but fails capture on 2.11.
Only these specific capture-guard errors are recorded as expected failures;
other capture, lowering, and numerical failures remain test failures.

The probes exposed two contract bugs in t2n. Named/derived `Dim` ranges are now
checked against captured ranges: a request such as `H >= 1` is rejected if
PyTorch silently records `H >= 2`. The adapter does not widen or narrow the
contract to make export pass; `Dim.AUTO` remains an explicit inference option.
Host lower-bound serialization also retains comparisons such as `S >= 1`
instead of allowing SymPy's positive-symbol assumptions to simplify them to
`true`. A length-zero input is now rejected when the caller requested `S >= 1`.

## Slice, split and unfold investigation

Direct `torch.export` probes reproduce the half-slice restriction without t2n:
named-range capture rejects `S // 2 <= S`, including on PyTorch 2.14.1. The
middle-axis unfold single-window boundary is capture-mode dependent on 2.14.1:
strict capture can succeed, but direct ExportedProgram replay at length three
still rejects a singleton-window guard. PyTorch 2.11 rejects that boundary. Prefix clamping across 1000 remains a named-range capture
restriction. Unit-sized examples still specialize; unbounded unfold still
admits invalid lengths below three. No automatic AUTO fallback or model
rewrite changes those original requests.

The investigation found and fixed shared lowering for `split_with_sizes` whose
lengths come from the input shape. The emitter previously attempted to turn
runtime lengths into Python integers. It now emits cumulative runtime
boundaries. Split-bound arithmetic is evaluated with runtime integer operands,
preserving odd-length remainders in expressions such as `S - S // 2`. The
original symbolic expressions remain available to reshape and expand consumers. The shared primitive registry generates runtime split sizes for
both frontends in static and dynamic property tests.

Replay checks both Tract versions and both frontends on a middle axis, with
half splits, thirds with a remainder, a fixed prefix, and a literal empty
prefix. Positive runtime lengths cover mixed odd/even inputs; literal empty
outputs also pass. A runtime length that becomes zero remains a Tract gap:
its dynamic slice rejects an empty range. A separate message-matched expected
failure preserves that boundary. The split fragment avoids NNEF's special
`end=0` meaning so the gap cannot silently return the full axis instead.

Two export-contract fixes support PyTorch 2.6 inference: floor-division shape
conditions are serialized and evaluated exactly by the host, and integer
bounds outside Tract's signed-int64 literal range stay in the host manifest.
Neither is emitted as an unsafe or unparseable Tract optimizer assertion.
Callers must still use `validate_export_inputs`; these serialized conditions
remain enforced by the host.

The dynamic-contract suite passes 48 cases on PyTorch 2.6 and 49 on 2.11,
with six and five recorded boundary failures respectively. All four shared
runtime-split property configurations pass on both versions.

The whole-model matrix after these changes remains **336 passed, 28 failed,
one skipped**, with the same original 16 dynamic capture failures. The new
runtime-split capability is additional coverage, not a relabeling of those
failures. Mixed-parity slice replay uses the explicitly inferred contract.

## Quantized weights with the export frontend

The capture adapter uses metadata-only fake views for packed weights and
rebinds the original tensors before shared lowering and serialization. The
following paths are tested numerically as well as by archive-format checks:

| Path | Qualified storage | Target |
| --- | --- | --- |
| Linear | Q4_0 | Tract 0.23.11 |
| Embedding/gather | Q8_0 and Q8_1 | Tract 0.23.11 |
| Constant transposed convolution, ranks 1/2 and groups 1/2 | Q4_0 and Q8_1 | Tract 0.23.11, both frontends |
| Quantized linear plus float depthwise convolution, with/without explicit history | Q4_0; changing sequence lengths | Tract 0.23.11 and 0.22.1, both frontends |
| Offloaded linear | Original offloaded payload | Tract 0.23.11; reload forbidden during capture/serialization |

Packed linear/embedding and transposed-convolution tests also verify that the
original packed bytes are unchanged. Mixed-weight replay uses the existing
JIT comparison tolerance and an explicit valid export input contract.

This is support for t2n's packed weight representations, not blanket support
for native PyTorch quantized tensors. A direct PyTorch 2.11
`quantize_per_tensor(...).dequantize()` export probe fails with
`quantized nyi in meta tensors`. Runtime capabilities also remain independent
of the parser: the shared Q8_0 matmul gate requires Tract >= 0.23.12, and the
currently tested Tract 0.23.11 does not provide Q8_1 matmul. Q8 embedding and
transposed-convolution results do not imply packed matmul or packed convolution
compute support.

## Dense RNN capture and state replay

Dynamic `nn.RNN` (ReLU and tanh), `nn.GRU` and `nn.LSTM` calls are preserved
during capture rather than unrolled over the example sequence. A scoped
`TorchFunctionMode` routes the dense call through a private capture operator. Its real kernel delegates to
ATen; its fake kernel validates metadata with a single native fake step and
restores the symbolic sequence dimension. The adapter maps that operator back
to the existing ATen recurrent emitters. There is no new NNEF operator,
runtime dependency, or JIT fallback.

This works on PyTorch 2.6 and 2.11. The core frontend suite compares both JIT
and export with eager PyTorch across ReLU/tanh, batch-first/time-first layouts,
one-layer forward and two-layer bidirectional configurations, bias on/off,
and nonzero input states. Runtime `(time,batch)` pairs change from `(5,2)` to
`(1,3)` and `(9,1)`. Both sequence and final hidden-state outputs are checked.
All 16 vanilla RNN frontend configurations pass against Tract 0.23.11.

Another 64 GRU/LSTM configurations pass on both PyTorch versions against
Tract 0.23.11. These cover both frontends and layouts, default and nonzero
initial states, one/two layers, both directions, and bias on/off. Each artifact
replays the same three time/batch pairs, comparing sequence, hidden-state and
LSTM cell-state outputs with eager execution. Metadata checks cover all four
recurrent kinds and both layouts, including projected LSTM metadata.

Projected LSTM reuses the existing `lstm_with_projection` fragment from the JIT
module path. The ATen adapter recognizes the extra `weight_hr` tensor for each
layer/direction and retains separate projection and cell sizes. Bidirectional
packing uses the projection width rather than the cell width, fixing an existing
shared JIT/export failure. Native fake projected-LSTM state metadata can contain
an extra singleton dimension; the bridge preserves the corresponding input-state
shapes, verified against native execution with opcheck.

An additional 64 projected-LSTM configurations replay changed time/batch sizes
through both frontends and both Tract versions, with both layouts, default and
nonzero initial states, one/two layers, directions and bias settings. Sequence,
projected hidden-state and full-width cell-state outputs all match eager PyTorch.
Static export and fake-kernel metadata are checked too. The focused matrix passes
on PyTorch 2.6, 2.11 and 2.14.1; the broader 2.11 recurrent/frontend run passes
208 tests.

The tests also exposed shared state indexing that ignored the reverse
direction. Initial state slabs now use `layer * directions + direction` for
both runtime and stored states. Eight JIT regression configurations cover
RNN/ReLU, RNN/tanh, GRU and LSTM with distinct bidirectional states against both
Tract versions; those cases also pass on legacy PyTorch 1.13.

DeepSpeech replay passes at lengths 2, 7 and 101 with both explicit bounds
and the original unbounded-axis request. Scoped normalization of full Python
slices avoids an unnecessary int64-sentinel guard without adding an upper
bound. Other slicing, mutation and view aliasing semantics remain in ATen.

The preservation bridge covers dense `nn.RNN`, `nn.GRU` and `nn.LSTM` calls.
Packed sequences and training dropout remain unsupported by this bridge.
Dense projected LSTM is supported without an additional runtime operator.
It does not replace native recurrent lowering or establish pulsing semantics.
PyTorch's [upstream ONNX capture strategy](https://github.com/pytorch/pytorch/blob/main/torch/onnx/_internal/exporter/_capture_strategies.py)
also treats dynamic recurrent decomposition specially, using loop-based
LSTM/GRU decompositions; t2n retains its already-supported recurrent operators.

## Capture retries and Conformer replay

Non-strict capture remains the first attempt. On a shape-constraint violation
or data-dependent integer guard, t2n retries `torch.export` with `strict=True`
and the original shape contract. This fixes the negative-slice contiguity guard
at `S=3` and captures Conformer's original `int(max(lengths).item())` code.
There is no JIT fallback, global PyTorch patch, or automatic narrowing of bounds.
A model whose actual Python branch requires narrower bounds still fails.
ATen's optional slice bounds are normalized to the shared emitter's sentinels,
including the `None` bounds emitted by newer PyTorch versions.
Naming wrappers are temporarily removed from weights for capture and restored;
stored parameter representations are rebound before shared lowering.

On PyTorch 2.6 and 2.11, Conformer replay compares the original torchaudio
model with the NNEF artifact:
fixed batch two, feature width eight, two layers, time lengths 10, 2, 7 and 17,
and changed per-example valid lengths. Export uses `2 <= T <= 32`. Both
frontends also replay changed padding lengths at fixed `T=10`. The dynamic JIT
case is explicitly skipped because its original mask extent is frozen; this
is not counted as JIT dynamic support.

The shared SDPA emitter expands a singleton mask query axis using runtime
query/mask sizes instead of the capture-time query length. A separate attention
replay regression exercises this through both frontends.

Conformer requires `max(lengths) == input.shape[1]`. Strict capture may replace
the scalar's symbolic metadata with that shape symbol, making the equality's
metadata appear true. The adapter retains the original FX value dependencies
and serializes the equality and bounds as host checks. Only after retaining an
explicit equality may lowering reuse the input size in place of that scalar.
This avoids data-dependent range construction while keeping validation sound.

Artifacts with tensor-value checks use contract version 2; shape-only contracts
remain version 1. **Call `validate_export_inputs` before execution, including
for static-shape artifacts with tensor-value constraints.** It checks PyTorch
tensors and NumPy arrays without executing the model; value checks read the
relevant input data. Invalid length values are tested on both input formats.
Unknown data-dependent assertion expressions fail export rather than being
dropped. The supported host expressions are deliberately limited to input
sizes, scalar extraction, global maximum, integer arithmetic and comparisons.
Shape-derived tensor/scalar calculations keep their existing shape-only path;
reading an input size does not count as reading its tensor values.

## Direct PyTorch capture probes

Direct `torch.export.export(model.eval(), args, strict=False,
dynamic_shapes=...)` calls characterize model/audio capture behavior
without invoking the t2n adapter. Comparing installed PyTorch 2.6.0 and 2.14.1
holds the model implementation constant: the torchaudio 2.6 Python sources for
Conformer/DeepSpeech and this repository's ISTFT/Filterbank implementations.
This is not a claim about a newer torchaudio release.

| Model | PyTorch 2.6 | PyTorch 2.14.1 |
| --- | --- | --- |
| Conformer | Data-dependent integer in padding-mask construction | Same failure |
| Dynamic DeepSpeech | Time dimension specializes to 100 | Same failure |
| Dynamic sqrt-Hann ISTFT | Unsupported `aten._fft_r2c.default` | Capture and replay pass at 64, 80, 128 |
| FilterbankFeatures | `view_as_real` rejects non-complex fake value | Capture and replay pass at 320, 16000, 20000 with `257 <= S <= 32000` |

The direct probes compare ExportedProgram with eager PyTorch. The newer-PyTorch
Filterbank probe keeps batch size fixed at one and constrains signal length to
accommodate reflection padding. It does not establish dynamic-batch parity.

## Newer-PyTorch audio through NNEF and Tract

The dedicated `audio_export_py314` CI job uses Python 3.14, PyTorch/torchaudio
2.11 and librosa 0.11. It runs both frontends against Tract 0.23.11 and 0.22.1,
exporting once and comparing runtime outputs with eager PyTorch at new lengths.
All 16 local replay configurations pass under these contracts:

- **ISTFT:** sqrt-Hann window, FFT size 8, hop 4, centered input and no explicit
  output length. Export uses `S = 4*hops`, `2 <= hops <= 128`. Capture length is
  64; replay lengths are 8, 80 and 128. Tests cover unbatched input and fixed
  batch sizes one and two. PyTorch 2.11 rejects the broader bounded contract
  with a symbolic remainder guard; 2.14.1 accepted it in the direct probe.
- **FilterbankFeatures:** fixed batch one, no dither or output padding,
  `257 <= S <= 32000`. Capture length is 16000; replay covers 257, 320 and
  20000 samples, including zero valid samples and a partially padded signal.
  The signal-length input remains a runtime tensor.

Two shared lowering fixes make this work. Centered ISTFT crops relative to the
runtime end instead of the captured length; the original bug also affected
JIT replay. Integer select branches explicitly cast to i64 because Tract can
infer TDim from integer arithmetic even when the IR metadata says i64. Without
that conversion, Filterbank fails to load with an I64/TDim branch mismatch.

These are full NNEF/Tract numerical comparisons, not only capture success.
They do not establish arbitrary windows, arbitrary signal lengths, dynamic
batch sizes, or streaming/pulsing equivalence. PyTorch 2.6's original capture
gaps remain visible in its separate whole-model job; no minimum supported
PyTorch version changes.

## Causal streaming qualification

`tests/test_streaming_frontends.py` compares both frontends with eager execution
and ordinary Tract execution on Conv1d followed by tanh, using Tract 0.22.1 and
0.23.11:

- Explicit history: dilation one and three, with two- and six-sample history.
  Export once, run the whole signal, then feed Tract's actual returned history
  into variable-size chunks. Two streams start from different nonzero states;
  chunks include one sample. Concatenated audio matches eager output, and
  every returned history matches exactly, including the final state.
- Native pulsing: causal cases cover dilation one through three, strides one
  through three and compatible pulse sizes from one to eight. Centered
  convolution adds lookahead cases with nonzero output delays. Tests read
  Tract's declared input/output axes and output delay, assert output pulse
  shapes, and compare the complete delayed output with eager execution.
  Replay lengths are `stride + 1`, 19 and 32, including partial final pulses.

The explicit-history export contract is `1 <= S <= 4096`. PyTorch 2.6 rejects
its unbounded tail slice because capture introduces an int64 upper-bound
condition. Strided export uses `stride + 1 <= S <= 4096`: broader capture
encounters a guard excluding one-frame outputs. These contracts are explicit,
not silently narrowed. Stride-one native pulsing retains the named `S` axis;
explicit shape contracts use the adapter's `export_0` symbol. Export inputs
are checked with `validate_export_inputs` before ordinary/chunk execution.

Tract CLI automatic pulse scheduling can truncate strided output: with stride
three, pulse six and 19 input samples, only six of seven output frames are
saved. A strict expected-failure regression records this on both frontends
and both Tract versions, accepting only the dedicated missing-tail exception.
The successful strided/lookahead checks explicitly supply zero tail padding
for enough turns to flush the declared delay and all `ceil(S / stride)`
outputs. Alignment comes from metadata, never a search against reference
values. Causal stride-one checks still use automatic CLI splitting.

The fixed streaming matrix passes 56 cases with four expected failures on
PyTorch 2.6 and 2.11. Two generated counterexamples are retained as fixed
regressions: causal dilated/strided graphs can have nonzero pulse delays, and
centered strided graphs can have zero delay. Tests use the declared metadata
rather than infer delay from causality. Core CI collects the fixed suite. No
production lowering change was needed. Explicit-state and native-pulse paths remain separate:
native pulsing uses Tract-managed history without a final state tensor.
Arbitrary chunk-phase state for strided models, pulsing the explicit-history
graph, recurrent networks, STFT/ISTFT overlap state and whole-model streaming
remain unqualified.

## Shared streaming property tests

`tests/proptest/streaming.py` supplies the same execution checks to the fixed
suite and `tests/test_streaming_proptest.py`. Both frontends and both supported
Tract versions share the generators and comparisons:

- History: dilation 1-4, two or three independent streams with nonzero initial
  states, and two to six chunks of 1-12 samples per stream. Actual returned
  history is fed back and checked after every chunk.
- Native pulse: dilation 1-4, stride 1-3, pulse sizes of one to eight strides,
  causal or centered padding, and two to four distinct replay lengths up to
  96 samples. Each example exports once and reuses the artifact. Seeds vary
  weights and input values while keeping failures reproducible.

The existing `--proptest-frontend` selection and Hypothesis profiles apply.
Both frontend CI jobs include streaming properties with 25 examples per test;
the nightly profile selects 200. Core and locked-workspace jobs exclude the
property driver to avoid duplicating that work. The original CLI-tail gap
remains a strict fixed expected failure; generated strided/lookahead execution
uses explicit flushing. Generated explicit history currently covers stride
one; arbitrary strided chunk-phase handling remains outside this model.

On PyTorch 2.6 and 2.11, fixed and generated tests together report **64 passed,
four expected failures**, with eight property tests covering 200 generated
examples per environment. Legacy PyTorch 1.13 passes 28 fixed JIT cases, records
two expected failures and skips 34 export cases when the property frontend is
set to export. The shared primitive registry remains unchanged.

The CI audit also found legacy doctest collection importing the export RNN
bridge without `torch.library.custom_op`; registration now checks availability.
The locked environment's equivalent `S <= 999` spelling is recognized by the
existing slice-clamp capture-gap test. Legacy collection, modern RNN replay
and the locked boundary test pass targeted checks. These fixes do not remove
the known export zoo failures from CI.

## Coverage and reproduction

The installed zoo covers AlexNet, ResNet50, MNASNet, EfficientNet, ViT, Swin,
DeepSpeech, Conformer, ConvTasNet, wav2vec2 encoder, a mini VAE decoder and a
mini UNet. Optional Albert, diffusion Flux/Sana and Pocket-TTS cases were not
installed and are unmeasured.

```sh
T2N_PROPTEST_THREADS=1 pytest tests/test_model_zoo.py \
  tests/test_dynamic_axes.py tests/test_fft.py tests/test_mod.py \
  --e2e-frontend=both -m 'not ci_skip' --junitxml=e2e-results.xml
```

The PyTorch 2.6 `zoo_export_py313` job gates on 177 passes and 28 strict
expected capture failures. `tests/export_known_failures.py` matches exact test
IDs, exception class and capture-error text, only on the measured 2.6 series.
Unexpected success or any different failure remains a CI failure. The original
requests are unchanged; newer PyTorch versions receive no blanket exemption.
The replay tests cover the cases listed above, not general multi-size replay,
recurrent-state replay or streaming/pulsing parity for every model. See
[the contributor guide](add_new_aten_op.md#whole-model-frontend-parity) for
frontend selection and CI artifact details.


## CI qualification after split and recurrent fixes

At commit `f49b87b8`, both property jobs, the locked-dependency suite, PyTorch 2.11
audio replay, core suites, legacy PyTorch suites, and JIT zoo jobs passed in CI.
The export zoo job reports 155 passed and the same 28 known failures on PyTorch
2.6. The separate cargo-deny failure concerns yanked `owned_ttf_parser` in the
YOLO example and is independent of frontend behavior.

This is not full frontend parity or a switch of the default. The draft remains
open while the declared support boundary and treatment of the known-failure zoo
job are reviewed. The explicit gating baseline below the original measurements
identifies accepted capture limitations and detects new failures and fixed cases.

The [frontend guide](../tutos/14_export_frontend.md) describes the opt-in API,
host validation requirement, tested behavior and exclusions. Standalone upstream
reproducers distinguish PyTorch capture limits from Tract runtime boundaries;
no upstream fixes are assumed by this branch.


## Native PyTorch quantization qualification

`tests/test_quantized.py` uses `--e2e-frontend=jit|torch_export|both` and runs in
export-zoo CI. Eleven native-QNNPACK cases across two Tract versions give 22
configurations per frontend, separately from the original matrix above.

| PyTorch | JIT | Export |
| --- | ---: | ---: |
| 1.13 | 22 passed | Frontend requires >=2.6 |
| 2.6 | 22 passed | 22 passed |
| 2.11 | 22 passed | 22 passed |
| 2.14.1 | 22 passed | 22 passed |

Cases cover Conv1d/Conv2d, fused Conv/BN/ReLU, Linear with/without bias,
LinearReLU, add, two multiply inputs, ReLU and dequantize/requantize sigmoid.
The capture adapter uses integer payloads and explicit quantization metadata
instead of asking FakeTensor to support native quantized storage. It copies only
module paths containing exact supported native module classes; original modules,
weights and ordinary submodules stay untouched. Shared module aliases are retained.

Private capture operators have real implementations using native quantized
kernels and fake implementations using ordinary tensor metadata. The FX/IR
boundary restores `quantized::*`, quantize/dequantize and ReLU operations before
shared NNEF lowering. Private operators never reach the NNEF artifact. The
shared arithmetic emitter uses explicit IR output qparams, not tracing samples.
Adding native families requires capture metadata/normalization rules, not a
second NNEF implementation; unknown carrier operations fail explicitly.

The bridge's focused tests cover changed values and dynamic batch/time lengths,
int8 payload equality in serialized weights, untouched original modules on
success/failure, shared aliases, native-vs-fake metadata, and exact reference
execution. Nonzero convolution padding modes, replaced-module hooks and
nonidentity QFunctional observers are rejected rather than ignored. Integer
payloads cannot accidentally execute unsupported operations as float tensors.

Per-channel weight payloads, scales, zero points and axes survive capture and
IR conversion, and the capture view matches native eager execution. End-to-end
per-channel linear uses explicit qparams through `tract_core_einsum_q`, with
integer weight storage and int32 accumulator bias. It supports both frontends
on Tract 0.22.1 and 0.23.11, including dynamic batch sizes, rank-two/rank-three
inputs, and absent bias. Per-channel convolution uses `tract_core_qconv` on
Tract >=0.23.11; older targets fail explicitly because the 0.22.1 probe produced
incorrect output. Weight quantization must use output-channel axis zero.
Scalar identity metadata in `graph.quant` describes the stored integer codes;
real per-channel scales and zero points are explicit operator parameters.
Weights are never dequantized as a serialization workaround.

Explicit constant-qparam `quantize_per_tensor(...).dequantize()` now passes the
shared primitive property test through both frontends. Dynamic activation qparams,
per-channel activation quantization and unadapted native operator families remain
outside this bridge. Quantized model IO qualification here uses float inputs and
dequantized float outputs; it is not blanket support for arbitrary native
quantized-tensor IO or all quantization APIs.

The 22 newly measured native failures are closed locally. The pre-existing 28
export-zoo failures belong to the separate dynamic-shape/audio capture limits;
CI on each pushed commit remains the authority for the full pinned job result.


## Calibrated whole-model native quantization

`tests/test_export_quantized_models.py` covers a residual MLP and a small CNN
through eager PyTorch fusion, `prepare`, representative-data calibration and
`convert`. Both per-tensor and per-channel weight observers are exercised. The
CNN includes two quantization regions separated by float pooling; both models
contain fused layers and residual addition with independently calibrated qparams.
Each converted model is exported through JIT and `torch_export`, then replayed
with changed values and batch sizes 3, 2 and 6 on Tract 0.23.11. Every serialized
weight must retain its exact int8 payload, and original model weights are checked
again after export. These tests run in the existing core CI jobs.

This qualification found a shared lowering gap: Tract's NNEF binary loader rejects
inputs with different quantization parameters. The shared arithmetic emitter now
dequantizes those activations to float, computes the operation, and quantizes once
to the requested output. It does not requantize branches before addition, which
could clip values that should cancel. Weight storage remains integer; this path
does not claim entirely integer activation arithmetic. Focused add/multiply
regressions exercise cancellation and saturation through both frontends on both
Tract 0.22.1 and 0.23.11.

The combined whole-model, native bridge and existing quantization suites pass
119 cases on PyTorch 2.6 and 119 on 2.11. This establishes converted-model parity
for these configurations, not accuracy of quantization against the float model.

An isolated quantize/dequantize probe exposed an input-rounding mismatch:
with scale 0.25, zero point 127 and input 0.125, PyTorch returned 0 while a
Tract quantizing cast returned 0.25. PyTorch rounds before adding the zero point;
the generic cast rounded after adding it. Shared input-quantization lowering now
multiplies by the reciprocal scale, rounds to nearest-even, and restores the
scale before encoding through the cast. This avoids changing Tract's generic
cast semantics and preserves integer layer weights.

`tests/test_quantization_rounding.py` checks exact output equality through both
frontends and Tract 0.22.1/0.23.11, with scales 0.25 and 0.1, zero points
0, 1, 126, 127, 128 and 255, positive/negative half-steps, adjacent float32 values
and saturation. The residual tests now include half-grid input replay too.
The combined quantization suites pass 167 cases on both PyTorch 2.6 and 2.11;
no numerical tolerances were widened. This qualification concerns float32 to
quint8 input quantization; it does not assert every native kernel's rounding
behavior or arbitrary quantized dtypes.


## Statistical primitive parity

The paired property audit found that PyTorch 2.11 captures weighted `bincount`
with incorrect integer output metadata even though native execution returns
floating weights. It also still rejects `quantile` capture at data-dependent
`aten.equal`. Both are handled by a scoped capture mode with native reference
kernels and metadata-only fake rules, normalized back to `aten::bincount` and
`aten::quantile` before shared lowering. There are no duplicate NNEF emitters.

This works on PyTorch 2.6 and 2.11; the previous minimum-version gap markers are
removed. Bincount output dtype is established during capture, so downstream
operations also retain fractional weights. Unweighted empty replay is supported.
Weighted empty input remains explicitly outside the shared lowering's support:
PyTorch changes its result dtype there. Quantile supports scalar/vector runtime
q, Python scalar q, all five interpolation modes, keepdim, changed reduction
lengths and a changing vector-q length including zero.

Host value constraints preserve quantile's `0 <= q <= 1` requirement (rejecting
NaN) and bincount's nonnegative-index requirement. Constants and supported value
expressions are serialized into the existing host contract; expressions the
validator cannot represent are refused. Call `validate_export_inputs` before
execution. Requested shape ranges are retained or rejected, never silently
narrowed. No private capture operator remains in the NNEF artifact.

The focused statistics suite contains 48 replay/metadata/invalid-input cases.
Together with both static/dynamic property frontends it passes 56 cases on
PyTorch 2.6. A broader PyTorch 2.11 frontend/contract run passes 284 cases with
five existing expected failures. A new `proptest_frontend_parity` CI lane runs
both frontends on PyTorch 2.11 for statistics, spectral operators and the
previously measured export gains; the full PyTorch 2.6 property jobs remain
separate. Its JUnit result is uploaded for inspection.

Among the five primitive regressions found by the audit, quantile and bincount
are now closed by these focused checks. The three dynamic spectral regressions
remain on PyTorch 2.6; the tested newer-version cases pass. This does not turn
common unsupported specs or dynamic skips into claims of frontend parity.
