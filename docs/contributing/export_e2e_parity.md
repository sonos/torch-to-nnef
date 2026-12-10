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
| DeepSpeech | 2, 7, 101 | Pass | Capture specializes time to 100 |
| First/second half slice | 4, 6, 16 | Pass | Pass with `S = 2*half_S`, `2 <= half_S <= 8` |
| Last-three slice | 4, 9, 100 | Pass | Pass with `4 <= S <= 100` |
| Last-three boundary | 3 | Pass | Capture rejects a contract including `S=3` |
| First-thousand slice | 2, 4, 999 | Pass | Pass with `2 <= S <= 999` |
| Repeat by input length | 2, 4, 9 | Pass | Pass with `2 <= S <= 999` |
| Unfold last/middle axis | 4, 7, 32 | Pass | Pass with `4 <= S <= 32` |

That is 25 JIT replay passes and 21 export passes with four capture failures.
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

## Direct PyTorch capture probes

Direct `torch.export.export(model.eval(), args, strict=False,
dynamic_shapes=...)` calls reproduce the remaining model/audio capture issues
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

Audio replay here compares the ExportedProgram with eager PyTorch, not NNEF or
Tract. The newer-PyTorch Filterbank probe keeps batch size fixed at one and
constrains the signal length to accommodate reflection padding. It does not
establish dynamic-batch parity. No minimum-version policy changes follow from
this probe alone.

Next: qualify the newer-PyTorch audio graphs through shared NNEF lowering, then
isolate dynamic RNN capture and the negative-slice boundary. Conformer needs a
padding-mask implementation that does not convert an input-derived length to a
specialized Python integer. Do not silently specialize a requested stream axis.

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
