# Silero-VAD JIT export

End-to-end demo of the JIT-only export path on a real-world artifact. Documented in detail in the [JIT-only models tutorial](https://sonos.github.io/torch-to-nnef/latest/tutos/12_jit_only_models/).

## What this demonstrates

[Silero-VAD](https://github.com/snakers4/silero-vad) ships as a `silero_vad.jit` file produced by `torch.jit.save`. The Python source for the inner classes (`__torch__.vad.model.vad_annotator.SileroVadBlock`, etc.) is *not* on the import path of a normal install, so the standard t2n recursive parser would raise `ModuleNotFoundError` before reaching the op handlers.

`export_model_to_nnef` auto-detects `torch.jit.ScriptModule` inputs and applies `harden_jit_for_export` internally. The example is therefore the trivial four-line export call you'd expect from any `nn.Module`.

This example is *not* the same as [`examples/vad/FSMN-wasm/`](../FSMN-wasm/), which is a wasm runtime demo of the existing dynamic-axes export path. Use this directory if you have a `.jit` artifact whose Python source is unavailable; use `examples/vad/FSMN-wasm/` if you want to see VAD running in the browser.

## Run

```bash
# from the repo root: install locked dependencies, export, validate, benchmark
examples/vad/silero-jit/run.sh
```

Or run the steps separately:

```bash
cd examples/vad/silero-jit
uv sync --locked --python 3.13
uv run python export.py
uv run python streaming.py --benchmark --report streaming_report.json
```

The export performs its usual Tract round-trip check. `streaming.py` then loads
that NNEF into the Tract Python runtime once and fails if streaming parity is
outside the documented tolerances. The JSON report and model archives remain
local, ignored artifacts. `tox -e silero_vad_demo` runs the same integration
check and benchmark in CI; performance numbers are informational, without
machine-dependent timing thresholds. The core CI job uploads the JSON as the
`silero-streaming-report` artifact.

## Streaming contract and coverage

This test targets mono **16 kHz** Silero-VAD 6.2.1. The network consumes fixed
512-sample frames (32 ms), preceded by 64 samples of context, and returns a
probability plus recurrent state shaped `[2, 1, 128]`. `StreamingVAD` accepts
arbitrary transport chunk lengths and buffers incomplete frames. It starts
with zero context/state, feeds state back after every frame, and zero-pads
only the final partial frame. `finish()` is idempotent; `reset()` starts an
independent stream and discards buffered audio.

Five deterministic fixtures cover empty input, a short final frame, exact
silence frames, impulses on frame boundaries, and a thirty-second mixture of
tones/noise/silence with a partial tail. Each runs with fixed 512-sample chunks,
irregular `[1, 127, 1024, 65, 333]` chunks, and `[8192, 17, 511]` chunks.

- Probabilities match the upstream whole-audio `audio_forward` helper with
  `rtol=1e-4, atol=1e-5`. Clips shorter than 512 samples are padded before that
  helper, which otherwise rejects them.
- Every recurrent state matches the upstream frame-by-frame wrapper with
  `rtol=1e-4, atol=1e-4`. Float32 kernel differences accumulate in the cell
  state; the probability check uses the tighter absolute tolerance.
- Changing transport chunk boundaries must produce **bit-identical Tract
  probabilities and per-frame states**. Frame counts and final context are
  checked exactly, including no extra frame at an exact end boundary.
- Lightweight tests in `tests/test_silero_streaming.py` also check context and
  state feedback, reset, interleaved streams, and the finish contract without
  optional model/runtime dependencies.

The whole-audio helper itself runs fixed frames internally. This demonstrates
streaming equivalence for Silero's explicit-state interface, not arbitrary
frame sizes inside the network or automatic Tract pulse conversion. Silero's
packaged feature extractor uses convolutions; this is not coverage of every
public `torch.stft` configuration. Synthetic fixtures establish numerical and
framing correctness, not VAD accuracy on a speech corpus. The 8 kHz model is
outside this test's scope.

## Benchmark interpretation

`--benchmark` starts a fresh worker that imports Tract but not PyTorch. It
loads/prepares the model once, warms up 16 frames, then measures 200 frames
(configurable with `--iterations`). Timing includes Python framing, FFI,
inference, output copies, and explicit state feedback; model loading/export
are excluded. The report gives median/p95/max frame latency and real-time
factor (processing time divided by represented audio duration).

Peak memory is the worker's process high-water RSS, including Python, Tract,
model loading and optimization. It is not model-only or steady-state memory;
the pre-load baseline is reported separately. RSS is available on Linux/macOS
and reported as null on Windows. The report records platform, dependency
versions, model hashes, tolerances, and per-case errors. Keep machine and
runtime settings consistent when comparing runs.

A frame represents 32 ms of audio, so an arbitrary input chunk may wait for
the rest of its frame before producing a probability. The timing benchmark
measures compute cost, not this buffering delay or end-to-end microphone
latency.

## Opt-out / fine-grained control

If you want per-pass fold counts (for debugging an unfamiliar JIT artifact), call the helper yourself and pass `auto_harden_jit=False` to the exporter:

```python
from torch_to_nnef import (
    TractNNEF,
    export_model_to_nnef,
    harden_jit_for_export,
)

diagnostics: dict[str, object] = {}
hardened = harden_jit_for_export(raw_model, args, diagnostics=diagnostics)
print(diagnostics)  # per-pass fold counts + freeze flag

export_model_to_nnef(
    model=hardened, args=args, ..., auto_harden_jit=False
)
```

## torch version

The example pins torch/torchaudio 2.11.0, silero-vad 6.2.1, and Tract 0.23.11. The data-dependent If fold calls `torch._C._jit_interpret_graph`, an undocumented internal API exposed since torch 1.10. Earlier 2.x should work but isn't CI-gated.
