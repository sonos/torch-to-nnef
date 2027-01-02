# Experimental export frontend: current qualification

Updated January 2, 2027. JIT remains the capture used by default (the
`auto` frontend picks it while PyTorch can trace). Both capture frontends use
the same TorchOp/Data IR, ATen emitters, fragments and serialization. Export
requires PyTorch >=2.6 and never falls back to JIT. This records the tested
support boundary, not support for every operator composition or model.

See the [frontend guide](../tutos/14_export_frontend.md) for API usage and
[contributor guide](add_new_aten_op.md#whole-model-frontend-parity) for test selection.

## Current support matrix

| Area | Qualified behavior | Remaining limit |
| --- | --- | --- |
| Operators | Both frontends share primitive generators and numerical comparisons; separate CI jobs | Common unsupported specs and dynamic skips are not parity claims |
| Whole models | Installed CNN, transformer and audio zoo; selected multi-size replay | Optional models and arbitrary compositions remain unmeasured |
| Dynamic dimensions | Named, shared and affine-derived dimensions; explicit AUTO inference; saved host contracts; size-one examples where PyTorch has size-oblivious mode (2.11+ in CI) | Requests covering sizes the model cannot take; singleton capture on 2.6 |
| Composition | Split/transform/concat, slice/reshape/reduction and shared split/reshape/expand replay | Division-based lengths use runtime integer arithmetic; not all compositions are covered |
| Dense recurrent models | RNN/ReLU, RNN/tanh, GRU, LSTM and projected LSTM with changing time/batch, states, layouts, directions and layers | Packed sequences, training dropout and native recurrent pulsing are outside qualification |
| Packed/offloaded weights | Tested Q4 linear, Q8 embedding, constant quantized transposed convolution, mixed float/quantized models and offloaded linear | Storage preservation does not imply packed compute or every format |
| Native PyTorch quantization | Existing QNNPACK module suite, per-channel linear/convolution, calibrated residual MLP/CNN and rounding regressions | Dynamic activation qparams and unadapted native families remain unsupported |
| Audio | Bounded ISTFT and Filterbank replay on PyTorch 2.11 against both Tract targets | PyTorch 2.6 retains specific spectral capture failures |
| Streaming | Explicit Conv1d history feedback and native Tract pulsing, fixed and generated replay | Arbitrary strided chunk-phase state, spectral overlap state and complete recognizer streaming remain unqualified |
| NeMo Parakeet | Reduced-model CI plus pretrained TDT v3 batch-one replay with independent valid lengths and padding | One utterance and two crops; not a corpus accuracy or complete streaming qualification |
| Statistics | Quantile and weighted/unweighted bincount use native capture references and shared lowering | Weighted empty bincount changes native dtype and remains unsupported |

## Contract requirements

Use `TractCli.run_checked` for validated CLI execution, or call
`validate_export_inputs` before execution in other integrations, including for
static-shape artifacts with tensor-value constraints. The checked helper accepts
named NumPy arrays and requires a saved contract; raw command builders do not
validate. Tract optimizer assertions alone do not enforce the exported contract.
Non-Python hosts need equivalent checks.

Named and derived ranges are retained or rejected if capture tightens them.
AUTO explicitly requests inferred constraints and may cover a smaller domain.
The host retains lower bounds, exact floor division and bounds outside Tract's
int64 literal range. Unsupported data-assertion expressions fail export.
Supported value checks include scalar extraction, global maximum, integer
arithmetic (including floor division and modulo), comparisons, `sym_min`,
`sym_max` and boolean `and`/`or`/`not`. Modulo, min/max and boolean
disjunction or negation are host-only: Tract receives no assertion for them.
Assertions on the extent of a slice bounded by a data-derived value, such as
`x[:, :min(n, x.shape[1])]`, still fail export. Conformer retains the original dependency requiring
`max(lengths) == input.shape[1]` before substituting the corresponding shape.

Input/buffer mutation requires explicit state inputs and outputs. Capture first
tries non-strict mode and retries strict mode for selected constraint/data-guard
failures with the original contract. On PyTorch releases with a
size-oblivious mode (2.6 has none; CI covers 2.11, 2.14 and 2.16), if both
fail and dynamic dimensions were requested, capture retries in that mode, in
non-strict then strict mode. It captures an example size of one as a dynamic
size and keeps guards comparing a size with one inside the requested range.
That mode assumes a size is neither 0 nor 1 without recording it, so a
retried graph is replayed on the example sizes and dropped if any shape
disagrees, as a `squeeze` of the size-one axis does. It can also keep a size
guard as a runtime assertion instead of rejecting it: an input size assertion
the captured ranges do not imply fails the export as a narrowed contract.
Export sizes are positive symbols, so an assertion that only excludes 0 is
folded away before this check. When every attempt fails, the error is the
one from the first, whose suggested fixes describe bounds to request. Apart
from size 0, no retry silently narrows the request.
Named dimension roots survive into NNEF, including derived dimensions; NeMo
assertions refer to those same names.

## Remaining capture gaps and alternatives

The original PyTorch 2.6 matrix below preserves callers' original requests.
Its 20 export failures are 10 configurations across two Tract targets, not
20 missing operators. Replay tests add eight audio capture failures on 2.6.
Where PyTorch has size-oblivious mode, it closes the half-slice and
length-one slice/repeat rows with their original requests. The unfold,
expand, ISTFT and Filterbank requests remain: they cover sizes the model
cannot take, and PyTorch 2.11 suggests the bounds (unfold S>=3 and S>=4 on
the middle axis, ISTFT STREAM>=5, Filterbank S>=257 with a batch of one,
since it branches on that batch).

| Original request | Classification | Qualified alternative |
| --- | --- | --- |
| Half slices with a broad named range | PyTorch 2.6 rejects floor-division relations | Explicit even/odd derived domains; explicit AUTO replay includes both parities; the original request with size-oblivious mode |
| Slice/repeat captured at length one | PyTorch 2.6 capture specializes the unit axis | A non-unit example and explicit bounds, with runtime singleton replay where supported; the original request with size-oblivious mode |
| Prefix slice crossing its clamp boundary | Version-dependent capture guard; AUTO can narrow the domain | Separate bounded domains; the boundary at 1000 passes on 2.11 but is excluded on 2.6 |
| Unbounded unfold with window three | Request includes invalid eager lengths below three | Exclude invalid lengths; the single-window boundary remains version-dependent |
| Expand S to 2*S | General dynamic request is invalid in eager PyTorch | Only lengths zero and one are valid; not general dynamic support |
| ISTFT/Filterbank on PyTorch 2.6 | Upstream spectral/fake-metadata capture limitations | PyTorch 2.11 bounded audio replay |

Direct PyTorch probes reproduce half-slice restrictions without t2n, including
on 2.14.1. Unfold and clamp boundaries vary by version and capture mode.
Strict expected failures match exception type and message; unrelated failures
remain errors.

Runtime split sizes, including sections becoming empty, now use range/gather
lowering and pass both supported Tract releases. Constant splits keep slice
lowering. Runtime splits allocate int64 indices proportional to the split axis.
Inferred thirds-split capture still excludes input lengths zero and one,
although JIT replays them. Empty reshape works on Tract 0.23.11 but the tested
pattern fails on 0.22.1.

## Model, state and quantization evidence

The installed zoo covers AlexNet, ResNet50, MNASNet, EfficientNet, ViT, Swin,
DeepSpeech, Conformer, ConvTasNet, wav2vec2 encoder, a mini VAE decoder and mini
UNet. Optional ALBERT, mini Flux/Sana and Pocket-TTS coverage is qualified on
the additional Torch 2.11 environment below.

An additional Torch 2.11 sweep with optional dependencies qualifies the mini
Flux/Sana models and four Pocket-TTS models through both frontends. ALBERT also
passes after correcting its fixture's positional argument order: tokenizer
dictionary order had swapped attention-mask and token-type tensors. The original
all-masked case exposed a separate Tract FlashSDPA finite-mask bug; its optimizer
treated very negative finite masks as negative infinity. Optimizer coverage
remains enabled.

Intermediate capture proofs retain static axes separately from example sizes.
Shared dynamic-axis analysis and ATen shape/factory helpers consume them, with
conservative fallback when proofs are absent. A Conv1d/factory/argsort regression
replays time lengths 8, 1 and 17 and checks that only the varying time extent
requires runtime shape extraction. General symbolic intermediate expressions
are not yet retained.

DeepSpeech replays lengths 2, 7 and 101 with bounded and unbounded axes.
Conformer export replays changing time and valid-length tensors under explicit
bounds; the dynamic JIT mask freezes its extent and that replay is skipped.
Shape-derived scalar/cache replay changes both inputs, including singleton and
empty dimensions, across all four naming schemes.

Dense recurrent replay checks sequence and final hidden/cell outputs with
nonzero states. Projected LSTM preserves distinct projection/cell widths and
reuses the existing fragment. Shared reverse-direction state indexing is also
covered on legacy JIT/PyTorch 1.13.

Native quantization retains integer payloads and explicit qparams at the capture
boundary, restored to existing quantized IR operations. Private capture
operators do not enter NNEF. The existing suite passes 22 configurations per
frontend on PyTorch 2.6, 2.11 and 2.14.1. Per-channel linear requires Tract
>=0.22.1; per-channel convolution requires >=0.23.11.
Calibrated residual MLP/CNN replay covers batches 3, 2 and 6 and exact int8
archive payloads. Residual branches with different qparams use float activation
arithmetic before one output quantization; weights stay integer. Float32-to-quint8
rounding checks nearest-even half steps and saturation. Combined quantization
suites passed 167 cases on both PyTorch 2.6 and 2.11.

Packed linear/embedding and transposed-convolution checks preserve original
bytes; offloaded capture/serialization forbids payload reloading.
Q8_0 matmul's runtime gate requires Tract >=0.23.12, and tested 0.23.11 does not
provide Q8_1 matmul. These runtime limits are independent of capture support.

## Pretrained Parakeet qualification

The full `nvidia/parakeet-tdt-0.6b-v3` checkpoint at revision
`6d590f77001d318fb17a0b5bf7ee329a91b52598` passes end-to-end on matching
Torch/torchaudio 2.11, NeMo 2.7.3 and Tract 0.23.0-dev.3. Each frontend exports
the preprocessor, 24-layer encoder, decoder and joint once. Their artifacts
are reused for the public LibriSpeech clip `2086-149220-0033.wav` and two crops.
Every subnet output is compared with native eager execution; final tokens and
TDT token/duration decisions match NeMo exactly. Decoder state is fed back from
Tract independently of eager state, with host validation before export-artifact
execution.

| Samples at 16 kHz | Feature / valid frames | Encoder frames | Tokens | Token/duration decisions |
| ---: | --- | ---: | ---: | ---: |
| 31840 | 200 / 199 | 25 | 15 | 24 |
| 63840 | 400 / 399 | 50 | 27 | 34 |
| 118960 | 744 / 743 | 93 | 44 | 49 |

The initial qualification above used two identical decoder lanes and bound
lengths to physical widths. A separate batch-one configuration now preserves
preprocessor and encoder valid-length inputs and outputs. The same full model
passes these additional cases through both frontends:

| Valid / physical samples | Padded / valid feature frames | Physical / valid encoder frames | Tokens | Token/duration decisions |
| --- | --- | --- | ---: | ---: |
| 32000 / 32000 | 208 / 200 | 26 / 25 | 15 | 24 |
| 64000 / 64000 | 408 / 400 | 51 / 50 | 27 | 35 |
| 64000 / 68000 | 432 / 400 | 54 / 50 | 27 | 35 |
| 118960 / 118960 | 744 / 743 | 93 / 93 | 44 | 49 |

The export encoder contract remains `S=8*frames`, `2<=frames<=128`.
PyTorch 2.11 rejects capture with unrestricted widths in this range. The host
pads features to a multiple of eight, retains their actual valid length, and
decodes only the returned valid encoder frames. Valid encoder frames match
native NeMo before that extra feature padding. Tokens match native NeMo decoding;
token/duration decisions match an independent eager TDT loop exactly. Decoder
state feedback uses the actual exported outputs, with a single lane throughout.
This covers ordinary input lengths and the explicit padding policy above, not
unrestricted encoder shapes, corpus WER or a complete streaming recognizer.

For the batch-one cases, maximum absolute errors against eager execution on
identical subnet inputs are below 0.000165 for preprocessing, 0.000003 for
encoding, 0.000021 for decoder outputs/states and 0.000123 for joint logits.
Both length outputs match exactly. The padded and unpadded four-second waveform
produce identical tokens and decisions.

The reusable configuration is
`packages/nemo-asr/tests/assets/shapes.parakeet.batch_one.yaml`. Reduced-model CI
exercises this configuration through both frontends, including independent
valid-length values and three decoder state-feedback steps. Boundary output
collapse also handles nested state tensors using their flattened names; the
previous implementation silently ignored those configured axes.

All paired replay checks keep Tract optimization enabled. The reduced fixture's
padded global-attention encoder exposes a numerical bug in 0.23.0-dev.3
(maximum observed absolute error 1.019795). Both frontend artifacts pass at
64, 256 and 512 frames on released 0.23.0 and 0.23.3, and on upstream
`bb65cc92c` (0.23.12-pre). Full pretrained batch-one replay also passes all four
cases through both frontends on 0.23.3 with optimization enabled. These are
qualification results, not a proposal to pin CI to an older release.

Tract 0.23.11 still panics while optimizing the JIT artifact. Its fix is merged
in [PR #3615](https://github.com/sonos/tract/pull/3615). We are waiting for the
next Tract release before updating the NeMo CI runtime. The current workflow
default remains 0.23.0-dev.3, so its padded encoder checks are expected to fail
until that update. They are ordinary failing tests, with no optimization bypass
or expected-failure exemption, so runtime regressions remain visible.

This qualification exposed two issues hidden by the reduced fixture:
dynamic-value cleanup now uses an iterative traversal instead of overflowing
Python's recursion limit, and LayerNorm lowering retains learned affine
parameters regardless of ATen's `cudnn_enabled` backend flag. A 1500-operation
graph regression checks deep invalidation while preserving static branches;
paired LayerNorm replay covers both flag values and non-identity weights.
Shared LayerNorm properties now generate non-identity scale and bias too.

## Audio and streaming evidence

PyTorch 2.11 ISTFT replay uses sqrt-Hann, FFT size 8, hop 4, centered input and
no explicit output length. The contract is `S=4*hops`, `2<=hops<=128`; batched
and unbatched replay covers lengths 8, 80 and 128 after capture at 64.
Filterbank replay fixes batch one, disables dither/output padding and uses
`257<=S<=32000`, including zero/partial valid-sample lengths. Sixteen paired
configurations pass across Tract 0.22.1 and 0.23.11.

Streaming generators vary dilation, stride, compatible pulse sizes, padding,
sequence lengths and chunk partitions. History feedback uses independent actual
Tract state; native pulse comparisons use declared delay and explicit tail
flushing. Automatic CLI scheduling can truncate the last strided output and
retains a strict expected failure. Arbitrary strided chunk-phase handling and
pulsing an explicit-history graph remain outside qualification.
Fixed and generated replay passed 64 cases with four expected failures on the
matching PyTorch 2.11 environment after retaining `S` as the pulse symbol.

## Baselines and CI ownership

The December 11 original whole-model measurement used PyTorch/torchaudio 2.6,
torchvision 0.21, and Tract 0.22.1/0.23.11:

| Original suite | JIT passed | Export passed | Export capture failures |
| --- | ---: | ---: | ---: |
| Model zoo | 24 | 24 | 0 |
| Dynamic axes | 32 | 16 | 16 |
| FFT | 82 | 80 | 2 |
| Audio modules | 2 | 0 | 2 |
| Total | 140 | 120 | 20 |

Including replay, that paired measurement was 336 passed, 28 failed and one
skipped. These are historical diagnostic counts, not current full-suite totals.
The 28 known PyTorch 2.6 capture cases are now strict expected failures in
`tests/export_known_failures.py`, scoped to exact IDs and error messages.
Unexpected success detects closed gaps. On later PyTorch, only the 10 tests
of the unfold, expand, ISTFT and Filterbank requests are expected failures,
with no blanket exemption.

| CI job | Responsibility |
| --- | --- |
| proptest / proptest_export | Same primitive registry plus generated streaming/dynamic replay, separate frontends |
| proptest_frontend_parity | Paired newer-PyTorch statistics, spectral and known export-gain cases |
| zoo_export_py313 | Minimum-version export zoo, dynamic/audio tests and existing native quantization suite |
| zoo_export_py314 | The same suite on PyTorch 2.11 |
| audio_export_py314 | Paired newer-PyTorch ISTFT/Filterbank replay |
| nemo_export_frontend | Matching Torch/torchaudio 2.11, NeMo 2.7.3, both reduced Parakeet frontend replays |
| Core / locked jobs | Fixed frontend, contract, recurrent, quantized-model and streaming regressions |

NeMo CI uses Tract 0.23.0-dev.3. The 0.23.11 Parakeet optimization panic is
reproduced by the upstream DynSlice scalar-bound fixture and fixed by
[af926dd5d](https://github.com/sonos/tract/commit/af926dd5d6c1cccf26449c4b3874f6537db4ef88).
The next release containing that fix remains to be qualified with optimization
enabled before updating the NeMo CI runtime.

For a paired local model sweep:

```sh
T2N_PROPTEST_THREADS=1 pytest tests/test_model_zoo.py \
  tests/test_dynamic_axes.py tests/test_fft.py tests/test_mod.py \
  tests/test_quantized.py --e2e-frontend=both -m 'not ci_skip' \
  --junitxml=e2e-results.xml
```

Current CI artifacts are authoritative for each pinned environment. Keep the
frontend opt-in while qualifying representative sizes, boundaries and state
transitions. Deployment-host contract integration, corpus-level recognition and
broader runtime/performance qualification are distinct from operator coverage.
