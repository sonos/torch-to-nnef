# Experimental export frontend: whole-model parity

Initial local measurement on 2026-12-10, using Python 3.13, PyTorch 2.6,
torchvision 0.21 and torchaudio 2.6. Each configuration runs against Tract
0.23.11 and 0.22.1. Counts below include both target versions.

| Existing suite | JIT passed | Export passed | Export failed |
| --- | ---: | ---: | ---: |
| Model zoo | 24 | 20 | 4 |
| Dynamic axes | 32 | 12 | 20 |
| FFT | 82 | 80 | 2 |
| Audio modules | 2 | 0 | 2 |
| Total | 140 | 112 | 28 |

The paired run took 194 seconds with one PyTorch thread. All 28 failures occur
with both Tract versions: they represent 14 distinct test configurations.
They remain ordinary failures in the draft PR's `zoo_export_py313` CI job.

## Observed gaps

- **Mini UNet:** shared division lowering accesses `.dtype` on a
  `PythonConstant` divisor. Investigate scalar normalization/lowering first;
  this is a concrete adapter/shared-emitter compatibility gap.
- **Dynamic scalar extraction:** one LambdaOp configuration reaches an
  unsupported `item` emitter. Determine whether the scalar is shape-derived
  or data-dependent before choosing a representation.
- **Dynamic constraints:** nine configurations fail during capture. DeepSpeech
  specializes the requested stream axis to 100; four LambdaOp configurations
  specialize a size-one axis. Two split/slice configurations require stronger
  constraints (capture suggests an even dimension), and two unfold
  configurations require a minimum length. These need explicit contract
  decisions and replay at multiple valid lengths, not silent specialization.
- **Conformer:** capture cannot extract a specialized integer from a
  data-dependent length used by `_lengths_to_padding_mask`.
- **ISTFT:** one configuration fails capture at `aten._fft_r2c.default` on
  PyTorch 2.6. Recheck with a newer PyTorch before changing lowering.
- **FilterbankFeatures:** capture fails with `view_as_real is only supported
  for complex tensors`. Isolate complex/fake-tensor propagation and compare
  PyTorch versions before attributing this to the shared audio emitters.

This suggests fixing the scalar division gap first, then qualifying explicit
stream-dimension contracts, followed by isolated audio capture reproductions.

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

These results compare the capture example end to end using existing numerical
tolerances and callbacks. They do not prove general multi-size replay,
recurrent-state replay, streaming/pulsing parity, or newer-PyTorch parity.
See [the contributor guide](add_new_aten_op.md#whole-model-frontend-parity)
for frontend selection and CI artifact details.
