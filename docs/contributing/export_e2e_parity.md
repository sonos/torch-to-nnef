# Experimental export frontend: whole-model parity

Local measurements on 2026-12-10 use Python 3.13, PyTorch 2.6,
torchvision 0.21 and torchaudio 2.6. Existing whole-model configurations run
against Tract 0.23.11 and 0.22.1; the counts include both target versions.

| Existing suite | JIT passed | Export passed | Export failed |
| --- | ---: | ---: | ---: |
| Model zoo | 24 | 22 | 2 |
| Dynamic axes | 32 | 14 | 18 |
| FFT | 82 | 80 | 2 |
| Audio modules | 2 | 0 | 2 |
| Total | 140 | 116 | 24 |

The initial export result was 112/140. Scalar division and scalar extraction
now work, including mini UNet and the shape-derived causal-mask case. The
adapter protects public input names from intermediate renaming so dynamic-axis
lookup does not accidentally fold a renamed input's dimensions. Symbolic Python
numbers have scalar rank, matching the squeezed values emitted by size/select
lowering. A separate regression changes a data-derived `item()` value between
executions, checking that it is not frozen at capture time.

## Multi-length replay

`test_dynamic_replay` exports once per test and executes that artifact at a
second length against eager PyTorch. These checks use Tract 0.23.11. The original
broad-contract tests above remain unchanged and their failures stay visible.

| Case | Replay lengths | JIT | Export with explicit contract |
| --- | --- | --- | --- |
| DeepSpeech | 2, 7, 101 | Pass | Pass with `2 <= S <= 120` |
| First/second half slice | 4, 6, 16 | Pass | Pass with `S = 2*half_S`, `2 <= half_S <= 8` |
| Last-three slice | 4, 9, 100 | Pass | Pass with `4 <= S <= 100` |
| Last-three boundary | 3 | Pass | Capture rejects a contract including `S=3` |
| First-thousand slice | 2, 4, 999 | Pass | Pass with `2 <= S <= 999` |
| Repeat by input length | 2, 4, 9 | Pass | Pass with `2 <= S <= 999` |
| Unfold last/middle axis | 4, 7, 32 | Pass | Pass with `4 <= S <= 32` |

That is 25 JIT replay passes and 24 export passes with one capture failure.
JIT retains the original size-one capture examples for negative/prefix slicing
and repeat. Export uses size four because PyTorch specializes size-one axes.
The bounded export results do not establish parity outside those bounds.

The shape-derived scalar case also changes sequence/cache lengths from `(10,5)`
to `(3,7)` and `(1,0)`, passing through both frontends under all four naming
schemes. This catches accidental freezing of the second input's dimensions.
The expand-from-`S`-to-`2*S` case is only valid for `S=1`: eager PyTorch rejects
lengths 2 and 4. It cannot demonstrate general dynamic support.

These measurements confirm real JIT flexibility in the tested cases. Stricter
capture is not a substitute for testing the behavior JIT already supports.

## Dense RNN capture and state replay

Dynamic `nn.RNN` (ReLU and tanh), `nn.GRU` and `nn.LSTM` calls are preserved
during capture rather than unrolled over the example sequence. A scoped
`TorchFunctionMode` routes the
dense call through a private capture operator. Its real kernel delegates to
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
recurrent kinds and both layouts; projected LSTM capture is explicitly rejected
because the shared emitter does not support projection parameters.

The tests also exposed shared state indexing that ignored the reverse
direction. Initial state slabs now use `layer * directions + direction` for
both runtime and stored states. Eight JIT regression configurations cover
RNN/ReLU, RNN/tanh, GRU and LSTM with distinct bidirectional states against both
Tract versions; those cases also pass on legacy PyTorch 1.13.

Bounded DeepSpeech replay now passes at lengths 2, 7 and 101. Its original
unbounded-axis test still fails capture: PyTorch 2.6 generates a slicing guard
excluding the int64 maximum. This request is not silently narrowed. Use the
explicit bounded `export_dynamic_shapes` contract for the measured support.
The original 140-case whole-model table therefore remains unchanged.

The preservation bridge covers dense `nn.RNN`, `nn.GRU` and `nn.LSTM` calls.
Packed sequences and training dropout remain unsupported by this bridge;
projected LSTMs need shared emitter support before capture can be enabled.
It does not replace native recurrent lowering or establish pulsing semantics.
PyTorch's [upstream ONNX capture strategy](https://github.com/pytorch/pytorch/blob/main/torch/onnx/_internal/exporter/_capture_strategies.py)
also treats dynamic recurrent decomposition specially, using loop-based
LSTM/GRU decompositions; t2n retains its already-supported recurrent operators.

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

Next: isolate the remaining slicing guards. Conformer needs padding-mask
construction that does not convert an input-derived length to a specialized
Python integer. Do not silently specialize a requested stream axis.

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

Failures remain ordinary failures in the draft PR's `zoo_export_py313` CI job.
The replay tests cover the cases listed above, not general multi-size replay,
recurrent-state replay or streaming/pulsing parity for every model. See
[the contributor guide](add_new_aten_op.md#whole-model-frontend-parity) for
frontend selection and CI artifact details.
