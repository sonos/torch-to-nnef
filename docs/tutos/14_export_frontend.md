# Experimental torch.export frontend

JIT remains the capture used by default. With PyTorch 2.6 or newer, select
`Frontend.TORCH_EXPORT` to capture an eager module through `torch.export`.
Both frontends use the same TorchOp/Data IR and NNEF emitters. Unsupported
capture fails explicitly; there is no automatic fallback to JIT.

The default, `Frontend.AUTO`, picks between them: JIT while the installed
torch can trace with TorchScript, `torch_export` when `export_dynamic_shapes`
is given, and `torch_export`, with a warning, on a torch whose TorchScript
tracer is gone. Pass `Frontend.JIT` to require TorchScript.

## Export and validate a dynamic model

```python
import torch
from torch_to_nnef import (
    Frontend,
    TractNNEF,
    export_model_to_nnef,
    validate_export_inputs,
)

model = torch.nn.Linear(8, 4).eval()
example = torch.randn(4, 8)
artifact = export_model_to_nnef(
    model,
    (example,),
    "linear.nnef.tgz",
    TractNNEF.latest(),
    frontend=Frontend.TORCH_EXPORT,
    input_names=["signal"],
    export_dynamic_shapes=({0: torch.export.Dim("batch", min=2, max=16)},),
)

next_input = torch.randn(7, 8)
validate_export_inputs(artifact, {"signal": next_input})
# Execute the artifact with next_input using your Tract integration.
```

For CLI-based execution, validation and execution can be one call:

```python
outputs = TractNNEF.latest().tract_cli.run_checked(
    artifact, {"signal": next_input.numpy()}
)
```

`run_checked` requires a saved export contract, validates named NumPy inputs
before launching Tract, and returns a dictionary of output arrays. It reloads
the model on each call; it is not a persistent inference session. Missing
contracts and invalid inputs fail before execution. Raw CLI command builders
and external runtime integrations still require their own validation call.

Validate before **every execution**, including static-shape artifacts: some
models constrain tensor values as well as shapes. `run_checked` does this
internally; other integrations must call `validate_export_inputs` themselves.
The validator accepts PyTorch tensors or NumPy arrays. It reads the saved
`export_contract.json`; Tract symbolic assertions alone do not enforce this
contract at runtime. Deploy the contract with the model and enforce equivalent
checks when your runtime host is not Python.

`export_dynamic_shapes` describes flattened tensor inputs. It is an alternative
to the target's `dynamic_axes`; do not supply both. A non-unit capture example
avoids PyTorch's special handling of dimensions of size zero and one.
`torch.export.Dim.AUTO` is an explicit request to infer a contract, which may be
narrower than the eager model's valid domain. Check that the inferred contract
covers your intended input sizes; successful capture at one size is insufficient.

Export also retains proven static axes of intermediate tensors in the shared IR,
separately from their example sizes. Shared ATen serialization uses those facts
to fold size queries and avoid unnecessary runtime shape extraction in tensor
factories and shape helpers. Unknown axes keep the conservative analysis used
by JIT. This does not yet retain general symbolic expressions on intermediates
or remove the need to enforce the input contract.

## Qualified behavior and limits

The shared operator property tests run separately for both frontends. Each job
also generates explicit bounded shape contracts for reshape, negative slicing,
split, broadcasting and sum reductions. Each artifact is exported once and
replayed at changed values and sizes, including range boundaries, singleton and
empty axes where supported. Export contracts are checked for retained dynamic
axes, out-of-range rejection and shared-dimension consistency. Generated replay
uses the latest supported Tract; fixed regressions cover both runtime versions.
Compact composition regressions also cover split/transform/concat,
slice/reshape/reduction and shared split/reshape/expand sizes. They retain strict
expected failures for PyTorch's singleton-boundary capture guards. Split lengths
with division-free shape arithmetic retain their identity through downstream
reshape; split expressions involving division still use runtime integer lengths
to preserve remainders.
These tests do not establish support for arbitrary operator combinations.

Additional replay tests cover dynamic reshape/cache inputs, dense RNN/GRU/LSTM state,
attention masks, chained audio state, and selected streaming models. Q4 linear,
Q8 embedding, constant quantized transposed convolutions and mixed quantized/float
models preserve their stored weights in the tested configurations. This does not
establish support for arbitrary native PyTorch quantized tensors or every model.
The existing native QNNPACK module suite passes all 22 configurations through
each frontend on PyTorch 2.6, 2.11 and 2.14.1. This includes per-tensor quantized
convolutions, linear layers, fused variants and arithmetic with float model IO.
The bridge retains integer weights and explicit quantization metadata. Per-channel
linear weights execute through both frontends on Tract >=0.22.1; per-channel
convolution requires Tract >=0.23.11. These use output-channel quantization,
explicit scales and zero points, and retain int8 weights in the archive. Unsupported native families and dynamic
activation qparams still fail explicitly.
Calibrated residual MLP/CNN tests also cover fusion, conversion, changed inputs
and batch sizes, and exact int8 archive payloads. Residual arithmetic between
branches with different qparams uses float activations before one output
quantization; weights remain integer. Input quantization explicitly rounds to
nearest-even before adding the zero point, matching PyTorch at half-step inputs.
Quantile and weighted bincount also use native capture references with correct
fake metadata on PyTorch 2.6 and newer. Runtime quantiles and weights are not
frozen. Host validation checks quantile ranges and nonnegative bincount indices;
weighted empty bincount remains unsupported because its native output dtype
changes.

The original whole-model matrix on PyTorch 2.6 passes 140/140 JIT configurations
and 120/140 export configurations. The remaining cases include:

- Named half-slice contracts and prefix slices crossing their clamp boundary
  encounter PyTorch capture restrictions. Explicit AUTO half-slice replay works;
  AUTO prefix capture still narrows the allowed range.
- Unfold must exclude lengths shorter than its window. The valid single-window
  boundary has version- and capture-mode-dependent restrictions.
- ISTFT and Filterbank capture fail on PyTorch 2.6; the separate PyTorch 2.11 audio
  job qualifies their bounded replay on both supported Tract versions.
- Tract 0.22.1 rejects the tested reshape with an empty sequence axis; the
  same artifact pattern works on 0.23.11.
- Runtime split sizes support empty sections through range/gather lowering on
  both supported Tract releases. This allocates int64 indices proportional to
  the split-axis length; constant-sized splits retain slice lowering. PyTorch's
  inferred thirds-split contract still excludes input lengths zero and one,
  although the JIT artifact replays those lengths successfully.
- Automatic CLI pulse splitting can omit the final strided output. Explicit
  zero-tail padding is tested, with alignment based on declared pulse delay.

Input/buffer mutation is rejected; model state should be explicit inputs and
outputs. Dense projected LSTM is qualified with dynamic batch/time sizes,
bidirectional and multilayer configurations, and distinct hidden/cell widths.
Packed recurrent sequences and training dropout remain outside the dynamic
recurrent bridge. TorchScript modules use the JIT frontend.

Keep this frontend opt-in while qualifying your model at representative sizes,
boundaries and state transitions. The [whole-model parity record](../contributing/export_e2e_parity.md)
details tested configurations, expected failures and unmeasured optional models.


## NeMo Parakeet qualification

`NemoExportConfig(frontend=Frontend.TORCH_EXPORT)` selects the new capture path;
`t2n_export_nemo --frontend torch_export` exposes the same choice. The default,
`auto`, keeps JIT unless `export_dynamic_shapes` is given or torch has no
TorchScript tracer. Selecting the frontend alone does not make an unbounded shape YAML
capturable. The programmatic API accepts `export_dynamic_shapes`, a mapping from
subnet names to core export shape specifications for the **flattened, remodeled**
inputs. These are explicit caller contracts, never inferred replacements for a
failed capture. Existing Tract assertions are retained with their symbols mapped
to the named dimensions; derived dimension roots retain their names in NNEF.
The CLI does not yet expose these per-subnet capture bounds.

The reduced Parakeet fixture retains the real preprocessing, two 1024-wide
Conformer layers, 640-wide recurrent decoder and joint network with random
weights. Paired replay is qualified on NeMo 2.7.3, PyTorch/torchaudio 2.11 and the NeMo CI
Tract target `0.23.0-dev.3`:

| Subnet | Export contract | Replay |
| --- | --- | --- |
| Preprocessor | Samples 320-64000, batch collapsed | 16000, 32000, 64000 samples |
| Encoder | Feature length `4 * frames`, frames 4-256, batch collapsed | 64, 256, 512 frames |
| Decoder | Shared batch 2-6, one token per step | Batches 2, 3, 6; three steps with independent eager/Tract state feedback |
| Joint | Decoder batch 2-6; encoder batch/time collapsed | Batches 2, 3, 6 |

Each subnet is exported once through the public NeMo API and its artifact reused.
The encoder's contract rejects nonmultiples of four. This qualifies the subnet
pipeline and state IO, not transcript accuracy or a complete streaming recognizer.
An encoder optimization panic was reproduced on Tract 0.23.11 through JIT.
It is the upstream `DynSlice` scalar-bound axis propagation bug, fixed in
[Tract commit af926dd5d](https://github.com/sonos/tract/commit/af926dd5d6c1cccf26449c4b3874f6537db4ef88).
That target is not included in this qualification. The existing older NeMo CI lanes
remain unchanged; a focused newer-PyTorch lane runs the paired replay.

The full pretrained TDT v3 checkpoint also passes paired end-to-end recognition
on one public speech clip and two crops, reusing each exported subnet and feeding
back actual decoder state. Tokens and duration decisions match native NeMo.
Batch-one decoding also passes with ordinary sample lengths and waveform
padding. Use `packages/nemo-asr/tests/assets/shapes.parakeet.batch_one.yaml`
to preserve preprocessor/encoder valid lengths and collapse the decoder batch.
The host pads features to the encoder's eight-frame contract without changing
their valid length, then decodes only the returned valid encoder frames.
The reduced fixture exercises the same configuration in paired CI (with its
four-frame subsampling contract). All replay checks retain optimization. The
padded encoder fails on the workflow's old 0.23.0-dev.3 default; both frontends
pass on 0.23.3 and current upstream. We are waiting for the next Tract release
to update CI, keeping runtime failures visible without a bypass or expected
failure. This is not unrestricted encoder-shape, corpus-WER or complete
streaming qualification.
See the [current qualification matrix](../contributing/export_e2e_parity.md#pretrained-parakeet-qualification)
for the exact checkpoint, dimensions, comparisons and limitations.
