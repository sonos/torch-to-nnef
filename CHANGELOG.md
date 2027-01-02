<!-- markdownlint-disable-file MD001 MD013 MD024 -->
# Changelog

## Unreleased

### Added

- **Export benchmark** (`scripts/bench_export.py`, `Bench` workflow). On every PR that touches the exporter, the PR and its base export fifteen models with random weights, each group of models on its own runner with both sides alternating on it, each export in a fresh process: small synthetic graphs (a CNN, transformer encoders, one 48 layers deep and one with a dynamic sequence axis, an LSTM, a streaming LSTM that takes and returns its state, a Q4_0 MLP and a 64 MiB linear layer), MobileNetV3-Large, YOLOv8n and Gemma 3 270M (the last two in fp32 and with Q4_0 weights), plus scaled-down layouts of Qwen3-MoE with Q4_0 experts and of Nemotron-H (Mamba-2, MoE and attention). Four of them are also exported with the output check. A PR comment, updated on each push, lists regressions first, then improvements, for export time, export peak RSS, archive size and tract's peak RSS during the check. A change is flagged only when it beats a floor and three times the metric's own noise across repeats, and an export that fails on the PR only counts as a regression. The comment is informational and never fails the PR.
- **`torch.export` model zoo on PyTorch 2.11** (CI, #558). A `zoo_export_py314` job runs the export zoo, dynamic-axes, FFT, audio-module and quantized suites with `torch.export` on PyTorch 2.11, next to the PyTorch 2.6 run. Each end-to-end results artifact is now named after its job.

### Fixed

- **`torch.export` keeps a dynamic dimension whose example size is one** (core, #558). Capture used to specialize a requested dynamic dimension to an example size of 1, or reject it over a guard that compares it with one, so `target.dynamic_axes` requests such as `x[:, -3:]`, `x[:, :1000]`, `x.repeat(1, x.shape[-1])` and half slices failed. On PyTorch releases with a size-oblivious mode (CI covers 2.11, 2.14 and 2.16), when ordinary capture fails, t2n now retries in that mode, which keeps the requested range. That mode assumes a size is neither 0 nor 1, so t2n replays the captured graph on the example sizes and drops the retry when any shape disagrees, as a `squeeze` of the size-one axis does. If the retry narrows the range with a runtime size assertion instead, the export fails as narrowed. When the retry cannot be used, the error is the one from ordinary capture, with its suggested fixes. A dynamic split boundary down to length one now replays too. The remaining requests cover sizes the model cannot take (unfold below its window, ISTFT below five samples, a featurizer that branches on a batch of one, expanding S to 2*S): they are strict expected failures on every PyTorch version, and the 2.11 zoo job blocks PRs again. PyTorch 2.6 has no size-oblivious mode and is unchanged.
- **`NamedTensor` no longer copies the weights it reads** (core, #525). Every operation on a `NamedTensor` operand used to clone it first, so the JIT trace and the output check copied each weight they read: peak memory grew by the largest operand set of one op (a 1 GiB weight added 1 GiB) and export time with the total weight size. Reads now run on the shared memory. An operation that writes in place still gets a clone, and a view of a weight (`weight.t()`, `cache[:, :n]`) is returned as a copy of that view, so writes in the trace and the check still never reach the model.
- **No dependency on the TorchScript ONNX exporter** (core). torch-to-nnef imported `torch.onnx.TrainingMode`, `torch.onnx.utils.select_model_mode_for_export` and `torch.onnx.utils._validate_dynamic_axes`, which belong to the TorchScript ONNX exporter: on a PyTorch that drops TorchScript, `import torch_to_nnef` would fail before any frontend could be chosen. Local helpers replace them. Exports no longer set ONNX export globals, and the eval mode used during capture and checks now gives each module its own mode back instead of the root's. A new test exports CNN, transformer, LSTM and dynamic-shape models with the default frontend while every TorchScript entry point raises.

## [0.28.0] - 2026-12-29

### Added

- **`on_check_failure`** (core): `export_model_to_nnef` takes an `OnCheckFailure` string enum (`"keep"` or `"discard"`, exported as `torch_to_nnef.OnCheckFailure`) that decides what happens to an artifact whose output check (`check_io`) fails. The export raises in both cases and never publishes to `file_path_export`. `"keep"`, the default, publishes the artifact beside it with a `.check-failed` marker before `.nnef`, such as `model.check-failed.nnef.tgz`, and names that path in the error; `"discard"` removes it. An error that keeps the check from running, such as a failed Tract download or a graph Tract cannot run (`T2NErrorTractCheckUnsupported`), always removes it. A Khronos interpreter that crashes on the export, or returns outputs that cannot be compared, counts as a failed check.
- **`restore_buffers`** (core): `export_model_to_nnef` restores buffer values its forward passes change in place (step counters, streaming state, caches), as chosen by a `BufferRestore` string enum (exported as `torch_to_nnef.BufferRestore`). `"on_write"`, the default, copies a buffer only when the eager probe, the one pass that runs on the real buffers, is about to write to it, so large read-only buffers such as GPTQ or AWQ quantized weights cost no memory; it watches the probe's operations through the PyTorch dispatcher, at about 2 µs each. `"copy"` copies every buffer up front, for forwards that write through numpy or a C extension. `"off"` copies nothing. On PyTorch before 2.6, which cannot track writes without breaking tensor subclasses, `"on_write"` copies nothing and warns; pass `"copy"` there to restore buffer values. Gradient flags and training modes are restored in every case, and so are the registrations the exporter wraps or swaps. Python side effects of the forward stay as after any call: attributes it sets, child modules it creates and tensors it assigns over a buffer, such as a cache built once. A cache filled in place once next to a flag is a buffer value like any other: pass `"off"` to keep it.
- **Module extractors for `torch.export`** (core). The `torch_export` frontend now reuses the JIT extractors for `nn.LocalResponseNorm`, Mamba-2 recurrence, gated delta net recurrence and causal convolution updates. Calls that the extractor cannot represent for the selected target keep their traced ATen graph. Custom `ModuleInfoExtractor` subclasses can opt in by implementing `bind_export_call`.

### Changed
- **Latest officially supported tract version is now 0.23.12**, up from 0.23.11. Default exports target 0.23.12.

### Fixed
- **transformers 5.25** (core, LLM): loading no longer kernelizes the model with transformers hub kernels unless `use_kernels` or `USE_HUB_KERNELS` asks for it. Hub kernels replace layer forwards the exporter traces, and kernelizing failed on the meta device of offloaded loading (`device_map="t2n_offload_disk"`). Gemma 4 MoE export reads the RMS norm epsilon under its new `variance_epsilon` name too.

## [0.27.0] - 2026-12-17

### Added

- **`auto` frontend, now the default** (core, NeMo): `export_model_to_nnef` (and the NeMo exporter and `--frontend`) default to `frontend="auto"`, which captures with TorchScript (`jit`) as before while the installed torch can trace, and otherwise falls back, with a warning, to the experimental `torch_export` frontend, so a torch without any TorchScript tracer still exports. It keeps `jit` for an input that is already a `torch.jit.ScriptModule`, which exports without a tracer, and picks `torch_export` when `export_dynamic_shapes` is not empty, which used to raise with the default. In NeMo, export dynamic shapes for any subnet put every subnet on `torch_export`. An explicit `frontend="jit"` on a torch without a tracer raises `T2NErrorNotImplemented` for an eager module, and still exports a `torch.jit.ScriptModule`.

### Fixed

- **torch 2.16** (core): torch 2.16 removed `torch.jit.trace`, `torch.jit.script` and `torch.jit.freeze` from the public namespace, so every export failed with `AttributeError: module 'torch.jit' has no attribute 'trace'`. torch-to-nnef now calls them through their private implementations when the public names are gone, and hides the warnings that only say TorchScript is going away ("is deprecated", and on Python 3.14 "is not supported in Python 3.14+ and may break"). `torch_to_nnef.torch_graph.jit_utils.jit_load` and `jit_save` stand in for the removed `torch.jit.load` and `torch.jit.save`, as in the JIT-only models tutorial. Releases up to 0.26.1 need `torch<2.16`.

## [0.26.1] - 2026-12-17

### Added

- **Offload directory** (LLM): `--offload-dir` (`offload_dir=` in `load_model`, `dump_llm` and `dump_multimodal`) chooses where a disk-offloading `--device-map`, such as `t2n_offload_disk` or a map with `"disk"`, stores the weights, for example a disk with room for them. Each load gets a fresh subdirectory there, by default in the system temporary directory as before. Passing it without any `--device-map`, or for a built-in test config or a PEFT adapter directory, raises `T2NErrorMisuse`; a device map that does not offload to disk leaves it unused.
- **`min_max_q4_0_experts` compression** (core): a `DEFAULT_COMPRESSION` entry, so `-c min_max_q4_0_experts` from the LLM CLIs, that quantizes only the experts of MoE blocks to Q4_0, as `min_max_q4_0_with_embeddings_and_experts` does, in the linear layout. Routers, linear and embedding weights keep their dtype. Like every registry entry it applies to any model: one without MoE experts is left unchanged, with a warning.

### Changed

- **Quantized experts of offloaded MoE blocks spill to disk** (core): when a MoE block's weights are offloaded by torch-to-nnef (`OffloadedTensor`, as with `t2n_offload_disk` or `t2n_auto`), the experts the `tract_moe_ffn` extractor quantizes to Q4_0 are written next to those weights as they are quantized, instead of all staying in RAM until the archive is written. accelerate's own disk offload is not detected. `T2N_OFFLOAD_QUANTIZED_EXPERTS=1` still spills them for in-memory models, and `0` now turns spilling off.
- **Offload directory cleanup** (core, LLM): offload directories created by torch-to-nnef, including the one under `--offload-dir`, are removed when the process exits, with the files of tensors still alive at shutdown. They used to stay behind in the temporary directory.

### Fixed

- **`modules_to_skip` for fused MoE blocks** (core): `min_max_q4_0_with_embeddings_and_experts` and `min_max_q4_0_experts` leave the experts of a fused MoE block (handled by `tract_moe_ffn`) in float when `modules_to_skip` names the block, a module containing it, or the module holding its routed experts (such as transformers' `experts`), as they already did for `SelectedGatedExperts`. Naming only a router or a shared expert still quantizes the routed experts. They used to quantize them anyway. `mark_moe_experts_for_q40` takes `modules_to_skip` too.
- **MoE export without eager routing** (core): during NNEF tracing, single-output MoE blocks (`MoEFFN`, Gemma4 routed experts, NemotronH and Mistral4 MoE) are traced through a marker instead of their routing on torch >= 1.12, and the output shapes of every extracted MoE block come from the traced types instead of an eager replay of the block. Other MoE families still trace their real routing. For those single-output blocks, exports with offloaded, opaque or Q4_0-marked expert weights no longer page the experts in or fall back to the concrete FakeTensor/JIT retry; an accelerate offload hook still loads its block's weights in its own `pre_forward`. Outputs are bound by type, so the routed output lands on the right tensor when JIT reorders or prunes router outputs; integer outputs and ambiguous cases keep the eager replay. Inline `moe.forward(x)` calls, chained ones included, now export on torch >= 1.12. Blocks behind an accelerate hook, or left with their own bound forward once it is removed, are still extracted, while a block whose instance `forward` was replaced exports its replacement's graph, and a block whose forward is annotated with a non-tensor result keeps its real trace. The FakeTensor/JIT retry warning now names the operands and the op that failed.
- **NemotronH offloaded experts** (LLM): the reference forward reads each offloaded stacked expert tensor once per MoE block instead of once per selected expert.
- **Shared submodule naming** (core): naming parameters in `ModTensorUpdater` no longer fails with `KeyError` when one module is reachable under several paths, such as a block held by two parents, on torch >= 2.0. Calling such a shared module during export, from one parent or several, is still unsupported in general and raises `T2NErrorNotImplemented`.
- **Gemma4 on transformers >= 5.20** (LLM): read each layer's head size and key/value head count from the resolved `per_layer_config`, since `global_head_dim` and `num_global_key_value_heads` are no longer config attributes there, so the KV caches built for export match the model again. Half-precision exports with audio bake the conformer's blocked attention mask from the eager mask, as the SDPA boolean mask made transformers' mask conversion fail.

## [0.26.0] - 2026-12-15

### Fixed

- **Bidirectional recurrent states and projected LSTM** (core): slice each layer and direction's slab of a provided `h0` / `c0` in PyTorch's layer-then-direction order, so bidirectional LSTM, GRU and RNN exports with a provided `h0` / `c0` (single- or multi-layer) no longer feed a layer or its reverse direction the wrong initial state. Bidirectional `proj_size` LSTMs now pack their outputs at twice the projected width instead of twice the hidden width, so they load in Tract. Functional `aten::lstm` calls with projection weights now use the projected LSTM fragment, and aten recurrent handlers reject parameter lists whose length does not match the layer layout instead of slicing them silently.
- **`istft` dynamic lengths** (core): build the window² overlap-add divisor in graph from the runtime frames instead of a scalar plateau value, and derive the `center=True` crop end from the runtime length. Edge samples are now correct when hops are shorter than `n_fft / 2` or with `center=False`, replay lengths other than the traced one run, and windows whose window² overlap-add is not flat (for example Hann at `n_fft / 2`) no longer raise. In Tract pulse mode the divisor follows the signal's stream delay, so pulsed output matches batched output from the first sample. Static exports are unchanged.
- **Finite-difference boundaries** (core): support constant and runtime `prepend` and `append` tensors in `torch.diff`, concatenating them before higher-order differences. Matching dtypes work on Khronos and Tract; mixed-dtype promotion requires Tract. This allows exporting Transformers' packed-sequence mask construction without an explicit-mask workaround.
- **`group_norm` dynamic shapes** (core): keep batch and spatial sizes symbolic instead of baking the traced shape into its reshapes, so dynamic batch, trailing and interior spatial axes export and run on Tract. Static exports are unchanged.
- **`.nnef.tar` export paths** (core): write the archive at the requested `model.nnef.tar` instead of `model.nnef.tar.tar` (or `model.nnef.tar.tgz` when compressing). Like `.nnef.tgz`, an explicit `.nnef.tar` suffix selects its archive format, and `compression_level=None` writes the `model.nnef` directory. A `.nnef.tar` path with `compression_level` 1 to 9 raises instead of silently writing an uncompressed archive.
- **`copysign` signed zeros** (core): take the sign of a float `b` from both `b > 0` and `1 / b > 0`, so a `-0.0` input or constant `b` now gives `-|a|` like PyTorch for float32 and float16, while negative NaN, infinities and `+0.0` keep matching. A negative result keeps a signed zero (`copysign(0.0, -1.0)` is `-0.0`). Integer `b`, unsigned included, uses a division-free lowering, so integer zeros cannot trigger an integer divide by zero in Tract, and Python integer scalars such as `copysign(x, -1)` now export. Two limits remain: a positive NaN `b` still gives `-|a|`, because Tract cannot observe a NaN's sign bit, and a `-0.0` computed inside the graph (such as `y * 0.0`) can be folded to `+0.0` by Tract.
- **`layer_norm` affine parameters** (core): apply trained weight and bias regardless of the sixth `aten::layer_norm` argument, which is `cudnn_enable` and not an affine switch. Models traced with `torch.backends.cudnn.enabled = False`, or calling `torch.layer_norm(..., cudnn_enable=False)`, previously exported without their affine parameters and silently returned wrong values. A `LayerNorm(bias=False)` with trained weight was also exported without its weight: the missing side is now filled with its identity. Weight or bias fed as graph inputs or computed in the graph (such as NeMo's `weight + 1`) are applied instead of being treated as absent; with half precision and `force_norm_in_f32` they are cast to f32 in the graph like the input.
- **`div` by Python scalars** (core): compare only tensor operands when deciding on mixed-dtype promotion, so dividing by a Python scalar such as `x / x.shape[-1]` exports instead of raising `AttributeError`.
- **Output names** (core): keep every output name, given in `output_names` or default, when a model returns the same tensor more than once (an input, a no-op view, or a tensor nested in tuple, list or dict outputs), adding an identity alias per extra name instead of renaming the shared tensor, which left several outputs with one name. A parameter returned directly as an output, and a buffer that no op consumes, now export instead of raising `KeyError` (a parameter read by `linear` and returned is aliased, not defined twice; other parameters or buffers that ops also read, and tied parameters returned under two names, still raise; a buffer whose name is taken by another tensor gets its own variable), and a one-element constant output (also when another op consumes it) is defined as a `variable` instead of an inline literal Tract cannot find.
- **`BoundaryAdapter` nested output collapse** (core): match `output_collapse_dims` against flattened output names, so tensors nested in output tuples (for example decoder state tuples addressed as `states_0` and `states_1`) are squeezed too instead of being silently skipped. Dicts nested in outputs are squeezed too; a top-level dict output is left unchanged. A rebuilt container keeps its type only when its constructor is known (namedtuples, `torch.return_types.*`, mappings copied with `copy.copy` such as `defaultdict`); namedtuples are rebuilt without running a custom `__new__`, `__init__` or `_make`, and other tuple or list subclasses become a plain tuple or list, so user constructors are never called.
- **Batch-collapsed decoder states** (NeMo ASR): `auto_populate_output_collapse_dims` now collapses an output fed back to a batch-collapsed input (an RNN-T/TDT decoder state shaped `[L, B, H]`: `states_0` to `states_0` in the split `decoder`, `output_states_1` to `input_states_1` in `decoder_joint`) on that input's batch axis instead of axis 0, so batch-collapsed decoder states come back as `[L, H]`, like their inputs, and can be fed back at the next step (they came back as `[L, 1, H]`). The split `decoder` also needs the nested output collapse above, since its states are nested in a tuple.
- **Graph cleanup cost** (core): check each operation's outputs against the live-tensor set instead of scanning the entire set for every operation, reducing export time for large encoder-decoder graphs.
- **Dynamic split sizes** (core): export `split` and `split_with_sizes` whose sizes are derived from a dynamic axis (for example `[n // 3, n // 3, n - 2 * (n // 3)]`) instead of raising a `TypeError`. Section offsets are computed at runtime, so remainders and empty sections are kept at every replayed length. Requires Tract >= 0.21.8; literal sizes are unchanged. A section length built with a division (such as `n // 2`) has no symbolic extent in Tract, so element-wise use works but a later `reshape` by that length still fails.
- **`where` with dynamic size scalars** (core): cast every int64 `select` branch to int64 under dynamic axes, since Tract types sizes (`x.shape[0]`), integer literals and arithmetic over them (`x * 2`, `x.shape[0] + y`) as TDim, so `where(cond, x, x.shape[0])`, `where(cond, x, 3)` and `where(cond, x * 2, x.shape[0])` no longer fail in Tract with an `I64 vs TDim` mismatch. A `select` whose condition compares an `arange` with a literal (`arange(S) > 1`) is left uncast, since Tract 0.23.11 evaluates that comparison wrongly, so it keeps failing loudly; comparing an `arange` with a tensor (`arange(S) < lengths`) is cast and correct. Static exports are unchanged.
- **Attention mask query broadcast** (core): tile an SDPA mask with a singleton query axis by the runtime query length when that axis is dynamic, instead of the traced length, so key-padding masks run at replay lengths other than the traced one. Static exports are unchanged.
- **Constant factories under dynamic axes** (core): `*_like` factories only query the runtime extents that are dynamic, and `ones`/`zeros`/`full`/`new_*` with mixed static and dynamic sizes no longer store the static extents in the constant: statically known extents become literal tile repeats of the one-element constant (for example `torch.ones(4, 512, x.shape[2])` stores 1 element, not 2048). The factory output keeps its static extents for later operators such as `var`, `expand_as` or an SDPA mask.
- **In-place writes through views** (core): functionalize every in-place op written through a slice or select view, not only `copy_`, so `mask[:, :1] = -1e4` (`fill_`), `buf[:, 1:3].zero_()`, `buf[:, 0] += 1` (`add_`), `mul_` and `masked_fill_` reach later reads of the parent tensor. They were silently dropped, in static and dynamic exports alike, so for example an attention mask written this way had no effect. Views of a tensor taken before a write to it, through a view or directly (`a = b[:, :2]; b.mul_(2)`), now read the written data, unless they provably read a disjoint region. Under dynamic axes, the bounds of a written view count from the runtime size of the axis, not its traced size: negative indices (`buf[:, -1] = 0`), bounds past a factory's placeholder extent (`torch.full((B, S), -1e4)[:, :2] = 0`) and bounds computed from a size (`buf[:, :x.shape[1]] += 1`) are correct at every length. `fill_` under dynamic axes keeps its input's static extents and passes the runtime ones to `tile` as identifiers (they were quoted strings Tract rejected), and a whole-axis `slice_scatter` or `select_scatter` names its output with a same-dtype cast on Tract < 0.23.0, which has no NNEF `copy`. The dynamic-axis analysis now follows `slice`, `slice_scatter` and `select_scatter`, so an axis that is static before such an op stays static after it, instead of counting as dynamic. Under dynamic axes, scatter slabs are clipped like the views they rejoin, so Tract can add up their extents along a dynamic axis (rows of a stacked buffer written in turn no longer fail with `Inconsistent concat` on Tract >= 0.23), a direct `slice_scatter` with a default start or end exports, and a select write at a size-derived index raises `T2NErrorNotImplemented`. Strided-slice writes (`out[:, 0::2] = x`) are still left as they were, with a warning when the old value is read afterwards.
- **Deep graph dynamic-axes cleanup** (core): invalidate size-derived values with an iterative walk, so graphs deeper than the Python recursion limit no longer raise `RecursionError` during dynamic-axes export.
- **Native quantized models** (core): `quantize_per_tensor` now rounds ties half to even before adding the zero point, like PyTorch, so values at or within one ulp of halfway between two codes no longer land one code off with a nonzero zero point. Quantized linear and convolution biases no longer include the weight zero point, which shifted outputs whenever weights had a nonzero zero point. Per-channel quantized `Linear` and `Conv` weights (output-channel axis) now export on Tract, keeping their int8 codes: linear requires Tract >= 0.22.1 and convolution Tract >= 0.23.11, older targets raise `T2NErrorNotImplemented`. On Tract, `quantized::add` and `quantized::mul` with different input scales or zero points, as produced by residual connections in eager prepare/convert models, now load instead of failing: `add` computes in float and rounds once onto the output grid (ties half to even, any zero point), and `mul` multiplies the zero-point-centred integer codes like PyTorch, so it matches `quantized::mul` exactly. `quantized::add_relu` is now supported on Tract, clamping at the output zero point; other targets raise `T2NErrorNotImplemented`.

### Added

- **Experimental `torch.export` frontend** (core, opt-in): `export_model_to_nnef(..., frontend=Frontend.TORCH_EXPORT)` captures an eager module through `torch.export` (PyTorch >= 2.6) into the same IR and NNEF lowering as the JIT frontend, which stays the default and is unchanged. Dynamic sizes come from `export_dynamic_shapes` (`torch.export.Dim` specs) or the target's `dynamic_axes`, and need a Tract target. The captured shape and value constraints are saved as `export_contract.json` in the archive: call the new `validate_export_inputs` before each execution, or run through `TractNNEF.tract_cli.run_checked`, since Tract assertions are not runtime guards. Native quantized models, dense RNN/GRU/LSTM, `quantile` and `bincount` are captured too. Unsupported capture raises instead of falling back to JIT. Experimental: the API and the contract format may change between releases. See the `torch.export` frontend tutorial for qualified models and known gaps.
- **Capture frontend option** (NeMo ASR): `NemoExportConfig(frontend=..., export_dynamic_shapes=...)` and the CLI `--frontend` flag select the capture frontend for exports; JIT stays the default.
- **Runtime transposed-convolution weights** (core): export supplied and computed kernels for 1D, 2D and 3D transposed convolutions, including groups and dynamic input spatial dimensions. Kernel shapes remain fixed. Constant packed weights retain their quantized archive representation and are decoded in Tract before layout conversion; execution uses floating weights.

- **`histc` and `bincount`** (core): add fixed-bin float32/float64 histograms and runtime-sized integer counts, optional weights, and dynamic input shapes on Tract >= 0.23.11. Float16 histc is rejected because its thread-dependent accumulation cannot be reproduced by this lowering; PyTorch 1.x exports also reject NaN inputs. Weighted bincount requires nonempty input. Float64 histogram bin-edge rounding retains a strict expected-failure test.
- **STFT defaults** (core): support absent rectangular windows, omitted hop/window lengths, centered and uncentered ATen schemas, and window alignment where exposed by PyTorch. Preserve float64 window/input precision and complex-input defaults.
- **Global and scalar norms** (core): support omitted/all axes, scalar ATen overloads, and explicit computation dtypes. Correct general real p-norm magnitudes, zero-order counts, and infinite-order reductions.

### Changed

- **Quantized add rounding** (docs): document why exported quantized `add` can differ from PyTorch by one output code. QNNPACK's same-shape `quint8` add rounds ties half away from zero in fixed point, while tract and PyTorch's generic kernel round half to even; `mul` matches on every engine. A test pins the QNNPACK case to exactly one code and every other engine, broadcast `add` and `mul` to an exact match.

## [0.25.4] - 2026-12-07

### Added

- **`masked_scatter`** (core): export mask broadcasting and sequential source consumption, including in-place calls, empty tensors, and dynamic shapes, through a reusable NNEF fragment. Complex tensors remain unsupported. ([#471](https://github.com/sonos/torch-to-nnef/pull/471), [#472](https://github.com/sonos/torch-to-nnef/pull/472))
- **`index_reduce`** (core): support `prod`, `mean`, `amax`, and `amin`, with both `include_self` modes, runtime indices, and dynamic shapes, using the shared indexed-reduction fragments. Known Tract NaN edge cases remain tracked by strict expected-failure tests. ([#474](https://github.com/sonos/torch-to-nnef/pull/474))
- **`msort` and `kthvalue`** (core): sort along the first dimension or select the kth value and its original index, including dimension selection and `keepdim` for `kthvalue`. ([#475](https://github.com/sonos/torch-to-nnef/pull/475))
- **`median` and `quantile`** (core): support global and per-axis reductions, `keepdim`, and dynamic shapes. Median selects the lower middle value for even lengths and propagates NaNs. Quantile supports scalar or vector quantiles and all five interpolation modes: `linear`, `lower`, `higher`, `nearest`, and `midpoint`. ([#476](https://github.com/sonos/torch-to-nnef/pull/476))
- **`torch.fft.rfftn` and `torch.fft.irfftn`** (core): support ordered transform axes, constant transform sizes including `-1`, all normalization modes, odd inverse lengths, float32/float64, and dynamic input dimensions. Sizes computed from runtime tensor values remain unsupported. ([#477](https://github.com/sonos/torch-to-nnef/pull/477))
- **`nonzero`, `argwhere`, and `masked_select`** (core): support runtime-dependent output counts, tuple-form nonzero coordinates, broadcast masks, scalar and empty inputs, and dynamic shapes. Requires Tract >= 0.23.11 with the `tract_onnx` registry; each affected export emits one warning explaining this dependency, and T2N's Tract runner enables it automatically. Complex tensors remain unsupported. A Tract panic when summing a selection whose runtime length becomes zero is tracked separately; empty selection outputs themselves are supported. ([#478](https://github.com/sonos/torch-to-nnef/pull/478))

### Changed

- **`scatter_reduce`** (core): add `mean` and `include_self=False`, preserving untouched destinations and sharing NNEF fragments with `index_reduce`. Known Tract numerical edge cases remain covered by strict expected-failure tests. ([#473](https://github.com/sonos/torch-to-nnef/pull/473))
- **Operator property coverage** (tests): re-enable 19 previously excluded specifications on Tract 0.23.11 and replace the remaining 16 unconditional exclusions with executable strict expected failures. ([#470](https://github.com/sonos/torch-to-nnef/pull/470))

## [0.25.3] - 2026-12-05

### Changed
- **Latest officially supported tract version is now 0.23.11**, up from 0.23.10. Default exports target 0.23.11.

### Added

- **ggml block formats on `nn.Linear` weights** (quant): `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` and `IQ2_S` can now quantize `nn.Linear` weights, through `to_quantize_module_classes` or the new `min_max_q8_0`, `ggml_q4_k`, `ggml_q5_k`, `ggml_q6_k`, `ggml_iq2_s` registry entries (Linear only) and their `_with_embeddings` variants (Linear and Embedding, tied weights included). tract runs these formats in matmul from 0.23.12: exporting such a Linear weight for an older target raises with an upgrade hint, embeddings keep working from 0.23.10. Convolution weights are still rejected. ([#459](https://github.com/sonos/torch-to-nnef/pull/459))

- **ggml block format weights in matmul variants** (quant): `x @ W.t()`, `mm`, `addmm`, `W @ x`, `mv`, `inner` and einsums reducing the weight's last axis export as a `tract_core_einsum` on the weight as stored, the layout tract multiplies `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` and `IQ2_S` weights in. Any other use of such a weight (`x @ W`, an einsum reducing another axis, `bilinear`, a slice, ...) is rejected at export instead of failing in tract.

- **bfloat16 export** (core): bf16 models export as bf16 instead of failing to parse their dtype. Inputs, casts and tensors stay `bf16` in the graph, and bf16 weights are written to `.dat` files with tract's bf16 item type (vendor `TR`, item type `0x0100`, 16 bits), bit for bit. numpy has no bfloat16, so bf16 tensors use `ml_dtypes.bfloat16`, now a dependency. Requires tract >= 0.23.12; older targets reject bf16 graphs with an error naming that version. Inference is not tested yet: no tract release runs bf16 models, and the `.dat` payloads are checked against the torch tensors instead.

- **Inkling 2 Mini text export** (llm): export `inkling2_loop` and `inkling2_loop_text` models through the standard LLM CLI, with independent KV and convolution state for each loop visit. Supports unpadded batch-one prefill and decoding, including Q4_0 expert tables through `min_max_q4_0_with_embeddings_and_experts`, while keeping routers in floating point. Requires Transformers with Inkling support; float32 and Q4_0 streaming execution are tested on small random models with tract 0.23.10. Full-checkpoint export, image inputs, and speculative draft export are not validated. ([#452](https://github.com/sonos/torch-to-nnef/pull/452))

- **Selected gated experts** (core): add a reusable `SelectedGatedExperts` adapter for dynamic expert selection while preserving model-specific gate/up activations. The `min_max_q4_0_with_embeddings_and_experts` registry quantizes its flattened expert tables, respects `modules_to_skip`, and keeps associated routers in floating point. Selected weights are gathered and dequantized before floating-point matmuls; this is not a fused quantized MoE kernel. ([#452](https://github.com/sonos/torch-to-nnef/pull/452))

### Fixed

- **`addmm` with `alpha` or `beta`** (core): shape inference passes them as keywords, as the aten schema requires, instead of failing to call `aten::addmm`.
- **bf16 inputs for bf16 LLM exports** (llm): bf16 models, loaded as bf16 or set with `--force-module-dtype bf16`, now get bf16 inputs; float16 inputs were fed to the bf16 weights.
- **`cummax` / `cummin`** (core): indices break ties on the last occurrence like torch, an inf first value no longer turns the scan into NaN, and integer inputs raise a clear `T2NErrorNotImplemented` instead of crashing.
- **Cumulative ops dtype** (core): `cumsum`, `cumprod` and `logcumsumexp` scan in their output dtype (bool or integer `cumsum` promoted to int64, or a requested `dtype=`), and accumulate float16 and bfloat16 in float32 like torch, rounding only the outputs.
- **Leading dimensions in `expand`** (core): retain each new leading axis instead of flattening their sizes into one repeat, supporting multiple symbolic leading dimensions and scalar inputs. Align ranks with distinct `unsqueeze` axes for static and dynamic export. ([#452](https://github.com/sonos/torch-to-nnef/pull/452))
- **Negative `gather` axes** (core): normalize negative axes before emitting the NNEF gather operation. ([#452](https://github.com/sonos/torch-to-nnef/pull/452))
- **Symbolic tail slices** (core): use a dedicated lowering when the begin bound is provably negative and the stride is one, preserving symbolic lengths while clipping bounds before the start of the input. Bounds whose sign is unknown and strided slices retain the general path. ([#452](https://github.com/sonos/torch-to-nnef/pull/452))
- **Unsorted `topk` export** (core): accept `sorted=False`; tract may return sorted results because the requested order is unspecified, while preserving value/index correspondence. ([#452](https://github.com/sonos/torch-to-nnef/pull/452))
- **Development version parsing** (core): accept Python `.devN` version suffixes, such as `5.24.0.dev0`, while preserving prerelease ordering and local build metadata. ([#452](https://github.com/sonos/torch-to-nnef/pull/452))
- **Already-dequantized checkpoint detection** (llm): let architecture handlers verify weights converted to dense tensors upstream even when native quantization metadata remains. Preserve legacy bitsandbytes detection from `load_in_4bit` / `load_in_8bit` dictionaries. ([#452](https://github.com/sonos/torch-to-nnef/pull/452))
- **Mixed quantized/offloaded and floating-point JIT export** (core): detect unsafe fake-activation interactions with named weights or buffers before PyTorch asserts, then automatically retry with concrete weight expansion while preserving packed export storage. The retry restores input and buffer values, storage, shape, strides, offsets, and RNG state; supported fake traces remain non-materializing. Eager calls after export use concrete values. This boundary no longer requires `T2N_LEGACY_OPAQUE_TRACING=1`, though retrying can increase temporary tracing memory and computation. ([#453](https://github.com/sonos/torch-to-nnef/pull/453))

## [0.25.2] - 2026-11-20

### Added
- **NemotronH MoE blocks export to `tract_moe_ffn`** (core): `NemotronHMoE` (transformers `nemotron_h`, e.g. Nemotron 3 Nano) maps to the `sigmoid_norm` gate, which picks the top k of the router sigmoids plus `e_score_correction_bias` and weights them by the renormalized sigmoids, and to `relu2` experts, with `routed_scaling_factor` folded into the down projections and the ungated relu2 shared expert added outside the operator. The router stays in f32. Group-limited routing (`topk_group < n_group`), routing without `norm_topk_prob` and latent projections are rejected. Requires tract >= 0.23.11.
- **Mamba-2 recurrence export** (core): calling `Mamba2RecurrentReified` exports one `tract_transformers_mamba2_recurrent` op (x already scaled by dt, grouped B and C, `dt * A` log decay, f32 state), which runs any sequence length, instead of a Python loop unrolled at the traced length. Requires tract >= 0.23.11.
- **Causal conv update with a bias** (core): `CausalConvUpdateReified` takes an optional bias, added before the SiLU and passed to `tract_transformers_causal_conv1d_update` by name, as Mamba-2 convolutions need. Requires tract >= 0.23.11.
- **NemotronH decoder export** (llm): `nemotron_h` models (e.g. Nemotron 3 Nano) export with every layer state explicit, so prefill and decode run any number of tokens: Mamba-2 layers carry a conv state and an f32 SSM state through the reified causal conv and Mamba-2 recurrence, attention layers (no positional encoding) a KV cache along `P`, and MoE blocks map to `tract_moe_ffn`. The time step is not clamped to `time_step_min`, like NVIDIA's model and HF's per-token path (HF only clamps in its chunked prefill). Handlers whose state cannot be rebuilt by slicing a longer KV cache now say so with `carries_recurrent_state`, instead of the export special-casing `lfm3` for its IO probes. Requires tract >= 0.23.11.
- **NemotronH Omni export** (llm): `nemotron_h_omni` (Nemotron 3 Nano Omni) exports a vision graph, an audio graph and the NemotronH decoder, which splices their embeddings at the image and audio placeholder tokens. The RADIO vision graph takes one image of any even patch grid, its patches grouped by 2x2 merge cell (`[MH, MW, 2, 2, patch_dim]`): its attention has no relative positions, so it runs on tokens in that order and the pixel shuffle is a reshape; the CPE position embedding is resized in the graph. The Parakeet audio graph takes the processor's mel frames of one clip, any length, and masks the last one as the processor's feature mask does, so it gives the native embeddings and as many of them as the prompt's audio placeholders. Encoder handlers can declare tract assertions on their input symbols (`TRACT_ASSERTS`).

### Fixed
- **Q4_0 experts whose last axis is not a multiple of 32** (core): blocks run along the last axis, so they straddled rows and tract rejected the weights. Such experts now stay in float, with a warning.
- **`arange` ignored its dtype under tract** (core): `torch.arange(n, dtype=torch.float32)` (or `float16`) exported a bare `tract_core_range`, which yields integers, so the first float op consuming it failed to load in tract (`No super type for F32 and I64`) unless the model happened to cast it. The range is now cast to any requested dtype other than int64, and the strict NNEF constant path builds it with that dtype.
- **Nemotron-H decoders failed to export from disk offload** (core): when shape inference had to rerun the causal conv of a Mamba-2 layer, it called `CausalConvUpdateReified` with its inputs in the extractor's order, parameters first, and the conv failed. Its forward now accepts them in either order.

### Changed
- **`tract_moe_ffn` biases are passed by name** (core): they used to be positional after `w3`, so an MoE without gated experts could not carry any, and a partial set was rejected. Any subset of `wg_bias`, `w1_bias`, `w3_bias` and `w2_bias` now exports, with or without `w3`, including the `w1_bias` / `w2_bias` of the reference `MoEFFN`.
- **Min max per group calibration keeps the sign of the extreme** (core): full range formats (`Q4_0`) scaled each group by its absolute maximum over the lowest code, so a group whose largest magnitude is negative mapped it past the highest code and clipped it (a `-1.0` extreme came back as `-0.875`). The scale now comes from the signed extreme, as in GGML, which maps it exactly onto the lowest code; on real weights this lowers the `Q4_0` error by about 8%. Restricted range formats (`Q8_1`) and percentile calibration are unchanged.

## [0.25.1] - 2026-11-17

### Added
- **`min_max_q4_0_with_embeddings_and_experts` compression** (core): the `min_max_q4_0*` methods only quantize `nn.Linear` / `nn.Embedding`, so fused MoE expert tensors exported in float. This recipe quantizes Linear and Embedding weights like `min_max_q4_0_with_embeddings` and marks every MoE block handled by the `tract_moe_ffn` extractor, whose experts are then quantized to Q4_0 during extraction, in the linear layout so Q4_0 blocks run along the reduction axis. MoE routers, including shared-expert gates, stay in float even when implemented as `nn.Linear`.
- **`--no-check-inference-modes` on the LLM export CLI** (llm): skips the reference modes samples, which some handlers (e.g. Qwen3.5 hybrid caches) cannot build; `--sample-generation-total-size` is then not required to be >= 2.

### Fixed
- **Reified SDPA froze the query length of GQA models to 1** (llm): transformers >= 5.23 packs a single token GQA query `[B, H, 1, D]` into `[B, Hkv, H / Hkv, D]`, and the single token export trace baked that reshape into the graph, so tract refused any other sequence length (`1024*S should be equal to 1024`). With `reify_sdpa_operator`, the export now makes transformers call SDPA with `enable_gqa=True` (torch >= 2.5), which `tract_transformers_sdpa` handles natively.
- **Disk offload ignored the model's checkpoint conversions** (core, llm): `--device-map t2n_offload_disk` only applied transformers weight converters for native-quant up-casts, so checkpoints whose tensors differ from the model parameters loaded nothing for them and left them on the meta device, giving NaN outputs. This hit MoE models whose experts are stored per expert (OLMoE, Qwen3.5-MoE) or under other names (Granite MoE). The offload loader now applies the model's own transformers conversion mapping (renamings, then converters, merged with any up-cast conversions), and raises when a parameter is still unloaded after dispatch.
- **Loading a quantized checkpoint without accelerate** (llm): some transformers quantizers (e.g. fp8, bitsandbytes) refuse to load without `accelerate`, which the `llm-tract` extra does not install, so `--upcast-quant` failed with a bare transformers `ImportError`. That error now names the `llm-tract-accelerate` extra; quantizers that do not need accelerate (e.g. mxfp4 when dequantizing) load without it.
- **Gated delta net reification on transformers >= 5.16** (llm): Qwen3.5, Qwen3.5-MoE and Qwen3-Next now call the gated delta rules and the causal conv update as module-level functions of their modeling file, so `reify_gated_delta_net` found nothing to swap. The stock path ran instead: it unrolled the recurrence at the traced length, its in-place conv cache update wrote through to the export inputs (failing the wrapper consistency check) and tripped the tracer. Those module-level functions are now routed to the shims of the GDN module whose forward is running; the attribute-bound layout of older transformers is unchanged.
- **Disk offload from a relative checkpoint dir** (core): `t2n_load_checkpoint_and_dispatch` joined the checkpoint dir onto paths `iterdir()` had already prefixed with it, so a relative dir (e.g. `-d src/model` with `--device-map t2n_offload_disk`) looked for `src/model/src/model/model.safetensors`.
- **Compressing tied weights under disk offload** (core): the min-max compressions logged the first owner of a shared weight through its `nnef_name`, which an `OffloadedTensor` does not have, so any tied-embedding model with `--device-map t2n_offload_disk` and a q4_0 recipe raised `AttributeError`. The name is now tracked alongside the weight id.
- **`--no-verify` did not skip the wrapper consistency check** (llm): `LLMExporter.dump` handed `no_verify` to the tract inference target only, so the export still ran the wrapper vs vanilla check and the test token generation. `no_verify` now reaches both.
- **`OffloadedTensor.to(device=..., dtype=...)` raised `IndexError`**: with keyword arguments only there was no positional argument to inspect, and `.to(other_tensor)` was read as a dtype. Device and dtype overloads now use the torch parser. Keyword and positional `copy` flags are accepted, and `copy=True` creates an independent disk payload.
- **`copy.deepcopy` keeps a `QTensor` quantized** (core): the default `Tensor.__deepcopy__` went through `__torch_function__`, which decompresses its argument, so a deep copy came back as the dequantized `torch.Tensor`, and its memo was keyed on a temporary whose id could be reused by a later tensor. `QTensor.__deepcopy__` now rebuilds the copy from its pickle reduction, which keeps the packed codes, deep-copying that state with the memo, so a deep-copied module keeps quantized weights and tensors shared within it stay shared.
- **`QTensor.cpu()`, `QTensor.cuda()` and `QTensor.xpu()` keep the tensor quantized** (core): these calls used to fall through to `__torch_function__`, which returned the dequantized `torch.Tensor`, while `QTensor.to(device)` moved the packed codes. They now delegate to `to`. Returning from MPS to CPU uses the QTensor decompressor directly instead of an unsupported native dequantization operation. The `.data` setter adopts equivalent moved quantized state so module device transfers preserve parameter identity and tied weights.

## [0.25.0] - 2026-11-06

### Changed
- **Latest officially supported tract version is now 0.23.10**, up from 0.23.8. Default exports target 0.23.10. With this target, replication padding (`replication_pad1d/2d/3d`, `pad(mode="replicate")`) now runs in tract, and `Q8_1` weights are written with the `.dat` item type `0x3081` that tract 0.23.10 expects (older targets keep `0x3080`).

### Added

- **tract `Q8_1` (GGML style) weight export for embeddings**: new `QTensorTractQ8_1` and `fp_to_tract_q8_1_with_min_max_calibration` (8bit per group of 32, 9bpw, GGML `absmax / 127` scale), plus the `min_max_q8_1_embeddings` compression registry entry. Requires tract >= 0.23.0, which only supports `Q8_1` weights on embedding/gathering operations (no matmul or convolution kernel yet).
- **tract `Q8_0` (ggml style) weight export for embeddings**: new `QTensorTractQ8_0` and `fp_to_tract_q8_0_with_min_max_calibration` (llama.cpp `block_q8_0`, 8bit per group of 32, 8.5bpw, ggml `absmax / 127` scale, plus the `min_max_q8_0_embeddings` compression registry entry). Like Q8_1, its u8 storage holds one code per value and its qscheme, the exported `QScaleQ8_0` (a `QScalePerGroupF16` subclass also usable by external calibrations like GPTQ), the f16 block scales, packed into ggml bytes only when written; its torch calibration (in `qtract_ggml`, processed per chunk of blocks to bound peak memory) matches llama.cpp `quantize_row_q8_0_ref` bytes and its dequantization tract bit exactly. It rejects non floating, empty, non finite or badly shaped weights and f16 overflow of block scales, and keeps blocks erased by f16 scale underflow as zeros (with a warning) only when negligible against the tensor largest weight. Written with the `.dat` item type `0x3080`, so it requires tract >= 0.23.10 (older tract reads `0x3080` as `Q8_1`), which only supports `Q8_0` weights on embedding/gathering operations (no matmul or convolution kernel yet). `DatBinHeader.TractCustomTypes.Q80` is the canonical name of the `"8030"` header value, `Q81_LEGACY` stays an alias of it.
- **tract `Q4_K` (ggml K-quant) weight export for embeddings**: new `QTensorTractQ4_K` and `fp_to_tract_q4_k` (llama.cpp `block_q4_K` super-blocks of 256 values, 4.5bpw, ggml reference quantizer port and tract bit exact dequantization), plus the `ggml_q4_k_embeddings` compression registry entry. Like every tract block format, its u8 storage holds one code per value and its `QScaleGGMLKMin` qscheme the super-block parameters (f16 `d`/`dmin`, 6bit sub-block scales and mins) as torch tensors, packed into ggml bytes only when written; quantization is a torch port of the ggml reference quantizer, bit exact on CPU with llama.cpp reference quantizers built without floating point contraction. It rejects non floating, empty, non finite or badly shaped weights and f16 overflow of block scales, and keeps blocks erased by f16 scale underflow as zeros (with a warning) only when negligible against the tensor largest weight. Requires tract >= 0.23.10, which only supports `Q4_K` weights on embedding/gathering operations (no matmul or convolution kernel yet).
- **tract `Q5_K` (ggml K-quant) weight export for embeddings**: new `QTensorTractQ5_K` and `fp_to_tract_q5_k` (llama.cpp `block_q5_K` super-blocks of 256 values, 5.5bpw, ggml reference quantizer port and tract bit exact dequantization), plus the `ggml_q5_k_embeddings` compression registry entry. Like Q4_K, its u8 storage holds one 5bit code per value and its `QScaleGGMLKMin` qscheme the super-block parameters, packed into ggml bytes only when written, bit exact on CPU with llama.cpp reference quantizers built without floating point contraction, and it shares the Q4_K weight validation (including f16 overflow of `d` and `dmin`, and the underflow rule). Requires tract >= 0.23.10, which only supports `Q5_K` weights on embedding/gathering operations (no matmul or convolution kernel yet).
- **tract `Q6_K` (ggml K-quant) weight export for embeddings**: new `QTensorTractQ6_K` and `fp_to_tract_q6_k` (llama.cpp `block_q6_K` symmetric super-blocks of 256 values, 6.5625bpw, ggml reference quantizer port with `make_qx_quants` and tract bit exact dequantization), plus the `ggml_q6_k_embeddings` compression registry entry. Like Q4_K, its u8 storage holds one code per value and its `QScaleGGMLK6` qscheme the super-block parameters (f16 `d`, i8 sub-block scales) as torch tensors, packed into ggml bytes only when written; quantization is a torch port of the ggml reference quantizer, bit exact on CPU with llama.cpp reference quantizers built without floating point contraction. It shares the Q4_K weight validation (including f16 overflow of `d`) and underflow handling. Requires tract >= 0.23.10, which only supports `Q6_K` weights on embedding/gathering operations (no matmul or convolution kernel yet).
- **tract `IQ2_S` (ggml i-quant) weight export for embeddings**: new `QTensorTractIQ2_S` and `fp_to_tract_iq2_s` (llama.cpp `block_iq2_s` super-blocks of 256 values, 2.5625bpw, 8 weight octets snapped to the ggml 1024 point grid with exact signs), plus the `ggml_iq2_s_embeddings` compression registry entry. Its u8 storage holds one code per value (grid level and sign) and its `QScaleGGMLIQ2S` qscheme the super-block parameters (f16 `d`, 4bit group scales) as torch tensors; octet grid indices are only looked up when packed into ggml bytes at write time. Quantization is a torch port of the ggml reference quantizer, bit exact on CPU with the tract `IQ2_S` quantizer and llama.cpp reference quantizers built without floating point contraction, and dequantization matches tract bit exactly. It shares the Q4_K validation (f16 overflow of `d`, negligible underflow kept as zeros). Requires tract >= 0.23.10, which only supports `IQ2_S` weights on embedding/gathering operations (no matmul or convolution kernel yet).
- **Shared tract block quantization plumbing**: every tract block format (Q4_0, Q8_1, Q8_0, Q2_0_T, Q4_K, Q5_K, Q6_K, IQ2_S) now shares one version gate that rejects older (or prerelease) tract targets with an upgrade hint, logged and in the error, without writing any tensor data, and `.dat` sizing computed by each format (`DatBinHeader.build_tract_qtensor` now takes the `data_size_bytes`). The new `QTensorTractDat` base keeps no layout assumption; `QTensorTractBlockQuant` generalizes to any qscheme of block parameters (`BLOCK_LEN`/`BLOCK_BYTES`, `_block_params` and `_pack_blocks`), with `QTensorTractScalePerGroupF16` for the f16 scale per 32 values formats (`GROUP_SIZE` kept as an alias of `BLOCK_LEN`) and the `QScaleGGMLK` generic ggml super-block scheme. Q2_0_T, Q8_0, Q4_K, Q5_K, Q6_K and IQ2_S share the `check_block_quant_input` and `check_f16_scales` validators; Q4_0 and Q8_1 input checks are unchanged.

### Fixed

- **ggml block quantizers gave CPU model dependent bytes on x86**: `torch.sqrt`, computed with MKL vector math on x86 builds, is only accurate to about 1 ulp. The Q4_K (and K-quant with mins) sub-block weights and the IQ2_S search weights now use `ggml_sqrt`, a correctly rounded f32 square root like C `sqrtf`, so bytes match llama.cpp on every machine.
- **`QTensor.to(dtype or device)` left the source qtensor broken**: its qscheme was shared with the new qtensor and moved to the new device in place. The new qtensor now gets its own qscheme copy, and tract block formats keep their u8 codes instead of quantizing the dequantized values again.

## [0.24.12] - 2026-10-13

### Added

- **MoE export through `tract_moe_ffn`** (core / LLM): adapters for Mixtral, GPT-OSS, Qwen2/3/3.5/3-Next, OLMoE, Granite, Mistral4, and Gemma4 routed experts, including supported shared-expert branches, routing modes, biases, and gated activations. Unsupported configurations and tract targets older than 0.23.9 are rejected explicitly, including when IO verification is disabled. ([#55](https://github.com/sonos/torch-to-nnef/pull/55))
- **Mistral Small 4 text export and Gemma4 MoE multimodal export** (LLM): tiny FP32 models validate Mistral text output and Gemma text, image/video, and optional audio paths. Gemma export preserves vision-span attention, per-branch normalization, routing scales, logit softcapping, and heterogeneous KV caches; exported encoder-to-decoder chains are checked against Transformers, including cached decoding.
- **GPT-OSS and Qwen3-Next export handlers**, plus reified gated-delta recurrence for Qwen3.5-MoE / Qwen3-Next hybrid attention, with explicit cache inputs and outputs.
- **Optional q4_0 expert quantization and expert weight layouts**, with offload-aware helpers for dense projections and the language-model head. Min-max quantization is intended for inference testing and performance experiments: it can severely degrade generation quality.

### Fixed

- **Intermittent NuExtract export failures**: preserve boolean mask values during shape inference so derived image-token indices cannot read uninitialized placeholders and exceed the embedding bounds.
- **NeMo 2.5.3 CI dependency compatibility**: constrain PyArrow to versions below 26, which support the environment's NumPy 1.x requirement.

## [0.24.10] - 2026-09-28

### Changed
- **Latest officially supported tract version is now 0.23.8**, up from 0.23.3. `TractNNEF.latest()` and default exports target 0.23.8; tract 0.22.1 remains supported. Eligible single-step gated-delta exports now use tract's fused recurrent operator by default.

### Added
- **Daily tract release update PRs**: CI checks for newer stable tract releases, updates the latest officially supported version and its changelog entry, and maintains one automation PR as releases arrive. Obsolete proposals close when the update reaches the default branch. Core, LLM, and NeMo compatibility checks run for each proposed version; merging remains manual.
- **NeMo 3.x support and Nemotron 3.5-style export coverage** (NeMo ASR): the supported `nemo_toolkit[asr]` range is now `>=2.0.0,<4.0.0`, retaining NeMo 2.x support. CI checks a reduced-depth, random-weight `EncDecRNNTBPEModelWithPrompt` against tract using the shared `shapes.parakeet.yaml`, including dynamic axes, split decoder/joint exports, and the language-prompt subnet. These checks require no pretrained weights and validate subnet export correctness, not recognition quality or cache-aware streaming sessions. ([#357](https://github.com/sonos/torch-to-nnef/pull/357))
- **Scoped residency and asynchronous prefetch for `OffloadedTensor`** (core): `TensorResidencyPool` keeps disk-backed tensors materialized across repeated operations, supports read and read-write leases, background lookahead loading, and a `max_cached_bytes` cache budget. `ResidencyStrategy.LRU` provides least-recently-used retention with optional manual `pin` and `unpin` overrides. `ResidencyStrategy.FIXED` avoids cyclic-scan churn by preserving the first completed values that fit while later values stream without displacing them; manual pin operations are intentionally LRU-only. A context-local residency scope transparently serves ordinary `OffloadedTensor.reload` calls, so existing model and quantizer code can benefit without replacing parameters or acquiring each tensor explicitly. Callers retain explicit `prefetch`, `acquire`, `flush`, and `evict` controls where traversal policy knows the next or final consumer. `OffloadedTensor.reload(device=...)` can select a device for one materialization without mutating the tensor's configured target device.

### Fixed
- **High-severity dependency fixes in locked environments**: update affected examples to Transformers 5.14.1 and NeMo 3, and use Hydra 1.3.4 plus pytorch-lightning 2.6.6 in the workspace and NeMo locks. Hydra requires a uv override because NeMo's dependency bounds exclude the patched release. The separate `lightning` package remains blocked by NeMo's logger incompatibility with Lightning 2.6.6.
- **Multi-head attention with a dynamic sequence length exports correctly again.** Since 0.24.4, a static size reused in shape arithmetic could become an undefined tensor reference in a later reshape, causing tract to reject its `shape` argument. Constant shape elements now remain integer literals while dynamic dimensions stay symbolic.
- **Independent offloaded tensors with the same logical name no longer overwrite or delete each other's payloads.** Each tensor receives a distinct storage identity, so a stale object's destructor cannot unlink a newer model or calibration run's file when both reuse the same offload directory, name, and dtype.

## [0.24.8] - 2026-09-01

### Added
- **Review follow-ups on the Qwen3.5 export and its examples** (core / LLM / examples): the fused gated-delta operator is no longer emitted into a graph that declares `dynamic_axes`, since a handler cannot tell a symbolic time axis from a static one and the operator decodes a single step; the `holo` demo generated `max_new_tokens + 1` ids so its advertised token-parity check compared unequal lengths (both sides now use one count); a list-valued `eos_token_id`, which HF configs commonly carry, no longer breaks the demo's manifest parse; the `qwen3_5` handler now rejects a `sample_text` shorter than the image-token span and a `linear_conv_kernel_dim` below 2 instead of indexing past the end or emitting a mismatched conv state; the gated-delta fake kernel reports the promoted dtype the eager op actually returns; and a missing optional `onnxscript` in the ONNX debug dumper no longer replaces the `check_io` mismatch report it was called for.
- **One shared gated-delta surface** (core): the tract `tract_transformers_gdn_recurrent` contract (operand layout, version gate, head-dim and dtype constraints), the torch reference recurrence and the q/k `l2norm` now live once in `torch_to_nnef/op/gated_delta.py` instead of once per export path. Behaviour is unchanged; the point is that a second emitter (a reified GDN module captured by a `ModuleInfoExtractor`, which has no portable scan fallback) can reuse the same gate rather than emit an operator the pinned tract cannot load.
- **Qwen3.5 dense VLM export (`qwen3_5`, e.g. Hcompany/Holo-3.1)** (LLM): joint export of the vision tower and the **hybrid gated-delta-net decoder**. The decoder interleaves gated-delta-net (GDN) linear-attention layers (a streaming depthwise conv state plus a matrix recurrent state) with standard attention layers (a KV cache), per `config.layer_types`; the handler owns the whole forward and threads each layer's state as explicit graph inputs/outputs, so a single dynamic-sequence graph serves both prefill (fresh zero states) and decode (carried states). The GDN recurrence lowers via the new `t2n_extra::gated_delta_scan` op (a `tract_core_scan`, so prefill is one tract call instead of one per token). The vision tower exports **once** and runs at any resolution (grid axes stay symbolic). Chain parity vs the native HF multimodal forward is checked without any download. Arch-keyed for the whole Qwen3.5-VL family; distinct from the `qwen3_5_moe` text handler. New `examples/holo/`: a **single-binary Rust + tract demo** (vision encoder + streaming hybrid decoder) that greedy-generates end to end, threading the conv + recurrent + KV state across steps, token-exact with the torch reference. It is config-generic (any Holo / Qwen3.5-VL size is just the `--repo` parameter) and takes `--dtype f16` to load and export a big checkpoint in half the memory (the Rust runtime casts each input to the graph dtype; the gated-delta recurrent state stays f32 as in the reference kernels).
- **`t2n_extra::gated_delta_scan`** (core): a `tract_core_scan`-backed op for the gated-delta-net (delta-rule, gated matrix-state) linear-attention recurrence, sibling of the Mamba `ssm_scan` op. From **tract 0.23.5** (the first release carrying `tract_transformers_gdn_recurrent`, which landed after the v0.23.4 tag) a single-step graph instead emits that fused operator, which has CPU, CUDA and Metal kernels: operands are handed over in tract's layout (sequence axis at 1) and the fused op folds the q/k l2-norm plus the `1 / sqrt(head_dim)` output scale that this op takes pre-applied. It is a decode step only, so the emission is gated on the operator's constraints (time axis of 1, head dim 128, f16 q/k/v/beta with f32 log-decay and state) and anything else, including every prefill graph and the whole f32 path, keeps the portable scan lowering. `TractNNEF(native_gated_delta_op=...)` forces either path.
- **`examples/nuextract3`** (LLM): NuExtract3 image-to-Markdown export example
  stacked on the Qwen3.5 dense VLM support, with a minimal Rust + tract runner
  that runs the vision encoder, streams the hybrid decoder, decodes generated
  token ids with `tokenizer.json`, and prints Markdown.

### Fixed
- **An `eval_symbols`-pinned axis (e.g. `TARGETS__TIME` for single-step RNN-T decoding) no longer ships a permanently vestigial `tract_assert`.** `prepare_subnet_export` computed and filtered the auto-generated `tract_assert <SYMBOL> >= 1` extensions *before* pinning eval-symbol axes out of `dyn`, so the "is this symbol still dynamic" filter always saw the axis as still present and kept the assertion, even though the axis becomes a static dim in every tensor shape once pinned. Every NeMo ASR decoder export using `eval_symbols` (the documented idiom for single-step decoding, e.g. the shipped `shapes.parakeet.yaml`) carried one of these. Harmless on its own, but `tract >= 0.23.4` added a diagnostic for exactly this shape (see below) that t2n's own error handling then treated as fatal. A user/slug/derived-declared `extensions:` entry naming a symbol `eval_symbols` just pinned static is now dropped too (new `drop_assertions_referencing_symbols` in `torch_to_nnef/remodeler/dyn_axes.py`), logged when it fires. This is scoped to that one case specifically, since requiring every identifier in a free-form assertion to be a known axis would wrongly drop a legitimately labeled one (e.g. the LLM exporter's `tract_assert tg: S==1`).
- **`tract >= 0.23.4`'s new "mislabeled symbol name" assertion warning no longer fails an otherwise-successful `check_io` run.** That tract release started warning when an NNEF `tract_assert` constrains a symbol absent from every tensor shape (harmless, tract itself says "it has no effect"), but t2n's `tract_err_filter` treated any leftover stderr as fatal and raised `T2NErrorTract` on it. The pattern is now filtered like the other benign deprecation warnings, as defense in depth for any other case that still emits it (e.g. an actually mislabeled symbol in a hand-written shape-config). `tract_err_filter` also no longer drops a filtered stderr line silently: every pattern it recognizes (this one and the pre-existing deprecation warnings) is re-emitted through t2n's own logger at `WARNING` level, so filtering only means "don't fail the export on this," not "hide it."

## [0.24.7] - 2026-08-01

### Added
- All the missing proptests we might want to support so far (based on torch aten register)
- Updated the support page accordingly (especialy the ONNX tab that is now fully 'uncovered')

## [0.24.6] - 2026-07-29

### Added
- **The `ONNX` column now measures the operators we *cannot* translate, not just the ones we can.** Specs only ever existed where `torch_to_nnef` succeeds, so the measured population was a strict subset of our own supported set: of the 171 operators the page marks unsupported, **zero** had ever been measured, and an operator ONNX handles and we do not could only be inherited as an unverified `✅*` claim from the retired TorchScript listing, never graded. The comparison was structurally blind exactly where we are weakest, and `Gap vs ONNX` was capped at the 20 rows that listing happened to name. **140 specs for operators that have no emitter at all** close it, each in the themed module it belongs to (`linalg.py` is one missing factorization repeated 33 times, `special.py` is 29 series evaluations, `random_sampling.py` is a format question rather than a kernel one, and the rest join `shape.py`, `reductions.py`, `elementwise.py`, `factory.py`, `conv_pool.py`, `loss.py` and `specialty.py`). The remaining 31 unsupported rows are listed in `op_specs/untranslated.py` with a reason each, and `test_every_unsupported_row_is_specced_or_excluded` fails if a row appears in neither, so the page and the catalog cannot drift apart. Measured result: **ONNX exports 43 of the 140**, 91 are gaps for both exporters, 5 are blocked before ONNX sees them, and 1 is partial. `Untested, no data` drops from 193 rows to 72, `Gap vs ONNX` grows from 20 to 44 and is now evidence rather than hearsay, and the `ONNX` bars move to `134/139` core and `394/581` overall. Two claims the old listing made are retracted by measurement (`masked_select`, `rrelu`: ONNX cannot export them either).
- **`OpSpec.nnef_gap` marks a translation we do not ship, and is asserted rather than trusted.** A marker that only *skipped* would keep reporting an operator as unsupported long after someone implemented it, so the tract driver attempts the real export and checks it fails at the declared `stage`; both "it works now" and "it fails somewhere else" fail the test, with the fix named in the message. It is cheap, since a missing emitter raises during translation before tract is invoked. `tests/test_proptest_nnef_gap.py` adds the same guarantee to the **default** suite by cross-checking every gap against the live emitter registry, whatever its stage, so a spec cannot keep passing on a second untranslated operator in its own module (the `linalg` solvers factorize first) after its own is implemented. `stage` distinguishes `no-emitter` (123 operators) from `export-error` (15, mostly RNG factories, which die in constant folding before the lookup), `raw-error` (`index_reduce` and `chalf` crash with a bare `TypeError` / `KeyError` instead of a `T2NError` naming the operator, which is a bug on our side either way) and `tract-error` (NNEF written, tract refuses it). The last one needs an emitter to exist, so a gap declares `emitter_registered=True` and the registry check inverts for it.
- **Untranslated specs live in the themed module they belong to**, not in a package of their own, so implementing an operator means deleting one field rather than moving a spec between files. `linalg`, `special` and `random_sampling` become themed modules in their own right (every operator in them is untranslated today, which is a property of the specs rather than of the module), and the rest join `shape`, `reductions`, `elementwise`, `factory`, `conv_pool`, `loss` and `specialty` next to the operators they are related to. Spec ids carry no marker of the gap either, so closing one does not churn pytest ids, hypothesis's example database or the artifact. Rows that get no spec at all are recorded in `op_specs/untranslated.py`.
- **`OpSpec.nondeterministic`** skips only the numerics axis for RNG operators. Export and runtime stay measured; comparing two independent draws would report the definition of the operator rather than anything about the exporter.

### Changed
- **The support page can no longer go stale unnoticed.** `test_page_credits_every_registered_emitter` compares the committed page against the live emitter registry, so adding an emitter without regenerating the page fails in the fast suite with the exact command to run. It needs no network, since it reads the registry rather than regenerating. Together with the two `EXCLUDED` checks, the page is now self-policing in both directions.
- **`T2NErrorMissingOpEmitter`** now marks the one case that means "no translation exists at all", raised from `OpRegistry.get`. Its parent `T2NErrorNotImplemented` is also raised by emitters that exist but refuse a dtype, rank or attribute combination, so the two were indistinguishable to any caller trying to tell a missing operator from a partly-supported one. Subclasses the old exception, so existing handlers are unaffected. `add_new_aten_op.md` step 2 quotes the narrow class, and points contributors at the `Gap vs ONNX` filter for picking what to implement.

## [0.24.5] - 2026-07-28

### Changed
- **The support page's two tabs are now comparable.** The `ONNX` bars were computed over a measured-only denominator (`108/108` core, `278/296` overall, i.e. "of what we tested, how much passed"), so they rendered near-full next to `TractNNEF`'s `130/139` and read as the opposite of what the numbers said. Both tabs now use the same denominators, in the same order (core opset size, then the full `aten::` listing), through one shared helper. The `ONNX` numerator credits measured `full` **plus** `✅*` (claimed by the retired TorchScript listing and never contradicted by a measurement of ours), since an operator no proptest spec covers is a gap in our own coverage rather than an ONNX gap: rows with neither a measurement nor a claim stay out, and a measured `partial` / `none` / `blocked` overrides any claim. The tabs now read `133/139` core and `370/581` overall for `ONNX` against `130/139` and `410/581` for `TractNNEF`, with the strict measured-only ratios (`108/108` core, `278/296` overall) kept in the caption underneath.
- **New `Gap vs ONNX` filter on the `TractNNEF` tab**: the 20 operators the `ONNX` tab credits and `torch_to_nnef` does not, which is the implementation shortlist and the one question neither table can answer alone. Six of them are core opset (`as_strided`, `empty`, `masked_scatter`, `nonzero`, `rand`, `randn`).
- **Support-page filters now say what they select, carry their row count, and disappear when empty.** `None` next to `All` read as "select nothing" and `Blocked` never said blocked by what, so they became `Never exports` and `Blocked before ONNX` (with `Full` / `Partial` following as `Exports fully` / `Exports partially`); every label carries the number of rows it selects, and a mode matching zero rows is not rendered at all. The `export` column legend moves out of a prose paragraph into its own admonition next to the table it describes, and the `TractNNEF` first column header becomes `export&run`.

## [0.24.4] - 2026-07-28

### Added
- **The support page's `ONNX` column is now measured instead of scraped.** It used to come from PyTorch's `onnx_torchscript_supported_aten_ops.html`, which describes the TorchScript exporter that was **removed in torch 2.9** (the page 404s from there on, so the generator silently fell back to the torch 2.8 copy). The proptest catalog now doubles as the measurement: `tox -e proptest_onnx` exports one real module per operator with `torch.onnx.export(dynamo=True)` and records a graded verdict per `aten::` name into `docs/contributing/onnx_support_measured.json`, which `generate_support_page.py --onnx-report` renders. Grades are `full` / `partial` / `none` / `blocked` (`torch.export` could not capture the module, so ONNX never ran) / `untested` (no spec covers it), with "does onnxruntime run it" and "do the values match torch" as separate columns, since a numeric divergence is usually a kernel property rather than a missing operator. Untested rows that the retired listing claimed were supported render as `✅*` and filter separately, so an unverified historical claim stays visibly distinct from both a measurement and a total unknown; it is excluded from every count. `partial` is the grade a doc table could not express: several operators export at f32 and raise at f16 or rank 0. Sweeps are made cheap to repeat by carrying `full` grades over when the recorded environment fingerprint (torch / onnx / onnxruntime / onnxscript / opset / exporter path) matches exactly and the prior run drew at least as many examples, with a rotating tenth force-re-measured each regeneration so nothing is cached forever. `OpSpec` gains `aten_ops` (all 371 specs annotated) so a spec result can be attributed to an operator, checked against the real trace by `tests/test_proptest_aten_attribution.py`. Advisory only: an ONNX gap is not a torch-to-nnef regression, so the sweep is not in the CI matrix and never fails a PR on an ONNX-side result.
- **Multimodal joint export (vision/audio-language)** (LLM): a modality-neutral abstraction that exports a model's **encoder** tower(s) and its **LLM decoder** as two coordinated NNEF graphs tied by a `multimodal.json` manifest, using the embedding-injection pattern (the encoder emits embeddings, the decoder splices them at a placeholder token). New CLI `t2n_export_multimodal_to_tract` (worker `dump_multimodal`), sharing every flag with the LLM CLI, plus tutorial `docs/tutos/13_multimodal.md`. Families: SmolVLM / Idefics3, Gemma 3, Gemma 4 (image + video + the USM audio conformer), Qwen2.5-VL, Qwen3-VL (with DeepStack), and Voxtral audio. The two entry points refuse the wrong model with an actionable error (the LLM export rejects a multimodal checkpoint and vice-versa, rather than silently under-exporting).
- **Dynamic-resolution vision encoders**: the Gemma 4 vision/video, Qwen3-VL, and Qwen2.5-VL vision towers export **once** and run at any resolution on tract (the grid axes stay symbolic), instead of one graph per fixed size. Qwen2.5-VL records its window-alignment host contract (`requires_window_multiple` / `window_size`) in the manifest so a runtime cannot silently mis-feed a non-aligned grid.
- **Sound per-axis dynamic-shape tracking** (core): under `dynamic_axes`, a shape query on a provably-static axis now constant-folds even when another axis of the same tensor is dynamic (previously every shape-derived value was forced dynamic, so e.g. a `split` sized from a static axis failed to lower). Over-approximating and structural, so a truly symbolic dimension is never baked. Adds an `aten::stack` dynamic-axis rule and registers `aten::clip` (a `clamp` alias).

### Fixed
- **f16 export: the implicit dtype-promotion cast keeps its operand's own shape.** A lower-rank operand promoted for a binary op used to borrow the parent op's output shape, which fooled the rank aligner into skipping the broadcast unsqueeze; the operand then mis-broadcast under tract's left-aligned expansion (e.g. a `[D]` per-channel scale blew up against a `[1, N, D]` tensor). General fix for any fp16 model.

## [0.24.3] - 2026-07-09

### Added
- Intuitive install extras `torch_to_nnef[llm]` and `torch_to_nnef[nemo-asr]`, aliasing the existing `llm-tract` / `nemo-tract` redirect extras so the extra name matches the split package (`torch_to_nnef_llm`, `torch_to_nnef_nemo_asr`) and directory. The old names still work.

### Fixed
- **Convolution with string padding (`padding="valid"` / `padding="same"`) exports again.** The IR shape-inference helper introduced in 0.24.x assumed numeric padding and raised `TypeError: unsupported operand type(s) for +: 'int' and 'str'` when such a conv sat in a nested submodule (a regression against 0.20.x, which inferred conv shapes by tracing). String modes are now resolved before shape inference: `"valid"` maps to zero padding and `"same"` preserves the spatial size.

## [0.24.2] - 2026-07-08

### Added
- **Qwen3-VL decoder export support** (LLM): export the text decoder of Qwen3-VL vision-language models to NNEF via a dedicated `qwen3_vl` handler; the RoPE position delta is carried through the decode state context.
- **LLM `--attn-implementation` (`auto` | `eager` | `sdpa`)**, mirroring Transformers' `attn_implementation` at model load. `--reify-sdpa-operator` now implies `sdpa`, so the trace contains `scaled_dot_product_attention` that reifies to `tract_transformers_sdpa`.
- **NeMo ASR: export top-level "glue" modules that `list_export_subnets()` omits**, via a generic, architecture-agnostic mechanism (`torch_to_nnef_nemo.glue_subnets`): subclass `GlueSubnet` and register a builder with `register_glue_subnet(*model_class_names)` (keyed by class *name*, so architectures whose class is not importable in the running NeMo still match). Registered builders are emitted automatically in both export and inspection, and honor `only_subnets`.
- **Multilingual Nemotron ASR (`EncDecRNNTBPEModelWithPrompt`) now exports its `prompt_kernel` language head** as a standalone `prompt` subnet (`encoder → prompt → decoder_joint`). The MLP that conditions the encoder output on the language was previously dropped (it lives in the top-level `model.forward`, so no subnet's `check_io` exercised it, yet decoding got raw encoder features). The `prompt` subnet exposes the language as a runtime `lang_id` integer input (the 128-wide one-hot is built in-graph), so one export serves any language; the encoded time axis stays dynamic and unifies with the decoder for pulse. Defaults the example/`lang_id` to the config's `auto` slot (101).
- **`--fuse-prompt-into-encoder`** (loader `fuse_prompt_into_encoder=` / export `fuse_glue=`): fold the prompt head into the `encoder` subnet instead of exporting a separate `prompt` artifact. The encoder then takes an extra `lang_id` input and applies the conditioning on its output, so downstream consumers need no additional subnet, only the extra input. Generic: any registered glue can be fused into its `after_subnet`.
- **`examples/nemo_asr` (Rust) runs the multilingual Nemotron model** end-to-end: the encoder feeds a `lang_id` input when present (config `default_lang_id`, default 101 = auto, else ignored), the greedy decoder handles plain RNNT (no `durations`) as well as TDT, and the logits/predictor-state outputs are located by float-dtype/name (so an interleaved `prednet_lengths` output no longer breaks state updates). The per-frame symbol cap now comes from the model's `decoding.greedy.max_symbols` (falling back to a finite default) and is always enforced, so decoding cannot loop forever on a frame; argmax is NaN-safe. Errors out (rather than transcribing silently-wrong) when a standalone `prompt.nnef.tgz` is present but the encoder has no `lang_id` (this app can't run the prompt subnet; re-export with `--fuse-prompt-into-encoder`). Verified with `cargo test` on the fused multilingual export.

### Fixed
- **Offloaded loading handles Hugging Face weight converters**: checkpoints that require an HF weight conversion now dispatch correctly through the offload path (gated by checkpoint structure), instead of loading unconverted weights.
- **Reduced Q40 tensor writer memory**: Q40 serialization streams compact writes instead of buffering the whole tensor, lowering peak memory when exporting Q40-quantized models.
- `examples/nemo_asr`: pin `ndarray-npy` to `0.9` (matches tract's ndarray `0.16`; `0.10` pulled ndarray `0.17` and broke the `WriteNpyExt` bound).

### Changed
- **Opaque (quantized / offloaded) params are traced as `meta` tensors** instead of being materialized as constants during tracing, cutting export-time memory. View/shape ops keep the meta placeholder; constant-index ops (embedding, reshape sizes, gather indices) and integer opaque params still materialize.
- **Offload-state dispatch is now generic** (registry-based), decoupling `OffloadedTensor` from the concrete `QTensor` so any opaque/quantized tensor type can round-trip through offload.
- The prompt head applies the one-hot as an algebraic split of the first linear (a per-language bias) instead of a materialized concat, avoiding an `expand` over the dynamic batch/time axes that tract could not resolve at plan time; numerically identical, and it lets the fused encoder run with a symbolic batch and stay pulse-safe.
- Officially supported tract versions bumped to 0.23.3 and 0.22.1 (0.23.0 dropped). The default `TractNNEF.latest()` target is now 0.23.3, so the `tract_core_resize` / `tract_core_grid_sample` lowering path (gated on tract >= 0.23.2) auto-activates by default.

## [0.24.1] - 2026-07-02

### Added
- LLM export: opt-in **`--upcast-quant`** (loader `upcast_quant=`) to dequantize a natively-quantized model (mxfp4, fp8, bitsandbytes, ...) to dense float before export, since tract cannot ingest those formats. Selectable per quant method (names from transformers' `QuantizationMethod`, e.g. `mxfp4`, `mxfp4,fp8`) or `any`, validated up-front (requires transformers >= 4.38). Routes by mechanism: load-time `dequantize=True` for mxfp4/fp8/metal, post-load `model.dequantize()` for bnb/higgs, then verifies the result is fully dense (a format transformers cannot dequantize fails with a clear error). Compose with `-dt` (float target) and `-c` (re-quantize to a tract scheme).
- **LLM: dynamic `logits_to_keep`** as a runtime input (`--num-logits-to-keep dynamic`). The model emits all positions and the wrapper gathers the last `k` rows at runtime, so a single export serves both cheap prefill and speculative decode without re-exporting. The integer form is unchanged.
- **`resize` / `grid_sample` family lowering** to `tract_core_resize` / `tract_core_grid_sample` on tract releases that expose them (`upsample_nearest{,_exact}`, `upsample_{linear1d,bilinear2d,trilinear3d}`, `upsample_bicubic2d`, `grid_sampler{,_2d,_3d}`), replacing the deconv/reshape-tile decompositions; `scale_factor`/`output_size` become constant vectors (dynamic-input safe).

### Fixed
- **Advanced indexing (`aten::index`) with multiple index tensors now broadcasts them to their common shape** before building the `tract_core_gather_nd` coordinates. The un-broadcast concat previously produced a shape-inconsistent NNEF that tract refused to build (`Inconsistent concat`); this affected any broadcasted multi-index gather even under static shapes, and was newly triggered by transformers 5.x mask indexing.
- **LLM causal mask + `position_ids` for transformers > 4.52.4**: a degenerate `[1, 1]` batch-dim mask made generation non-causal; the mask and positions are now built correctly.
- **Parameter views are no longer materialized as constants**: IR shape inference keeps view-like `select`/`slice` outputs as graph values instead of recording each as a fresh constant, so packed MoE expert weights (e.g. Granite MoE) serialize once. One MoE block dropped from ~6.3 GB to ~96 MB of logical constants.
- **NeMo shape-config `renamed_symbols` now rewrites custom/derived `tract_assert` extensions too**: renaming a symbol (e.g. `AUDIO_SIGNAL__TIME` -> `S`) previously left extension asserts referencing the old, now-undeclared symbol.
- Exporter/IR robustness: tolerate HF configs with `head_dim = None`, accept zero-length `split_with_sizes` sections (negative still rejected), safe `TensorVariable` equality for tensor subclasses / meta / numpy tensors, and shape-inference rules for `aten::_grouped_mm` and `aten::gather`.
- Correct payload update when setting an offloaded tensor's data.

### Security
- Bumped **transformers to 5.3.0** (clears HIGH `GHSA-29pf-2h5f-8g72`, no 4.x fix exists) and **pygments to 2.20.0** (`CVE-2026-4539`).

## [0.24.0] - 2026-06-11

### Added
- **ATen operator coverage expanded from 636 to 762 supported operators (+126)** across ~40 batched PRs. Highlights by family:
  - Elementwise math: `frac`, `signbit`, `erfc`, `tanhshrink`, `ldexp`, `addcdiv`, `sgn`, `logaddexp`/`logaddexp2`, `copysign`, `sinc`, `isclose`, `deg2rad`/`rad2deg`, `float_power`, `positive`, plus a `logsumexp` fragment.
  - FFT: `fft_rfft`, `fft_fftn`, `fft_ifftn`, `fft_irfft` (Hermitian reconstruction), `fftfreq`, and Hamming/Blackman/Kaiser/Hann/Bartlett windows.
  - Fused matmul: `addbmm`, `addmv`, `addr` (with `bias_addmm` alias), `chain_matmul`, `bilinear`.
  - Scans: `cummax`, `cummin`, `cumprod`, `logcumsumexp`.
  - Scatter family: `scatter_add`, `scatter_reduce`, `select_scatter`, `slice_scatter`.
  - Patch ops: `im2col` (`F.unfold`), `col2im` (`F.fold`), and `Tensor.unfold`.
  - Special functions: `i0`, `special_i0e`, `i1`, `lgamma`, `mvlgamma`, `digamma`, `special_entr`, `special_xlog1py`.
  - Distances and dot products: `cdist`, `pdist`, `pairwise_distance`, `cross`, `tensordot`, `inner`, `vdot`, plus an l1/huber/smooth_l1/hinge/triplet-margin loss family and `numpy_T`.
  - Complex: `complex` constructor, `polar`, `angle`, `conj`/`conj_physical`, `real`, `imag`.
  - Shape utilities: `meshgrid`, `tensor_split`, `broadcast_tensors`, `column_stack`, `dstack`, `v|h|dsplit`, `movedim`, `channel_shuffle`, `pixel_*`, `count_nonzero`, `diag`, `diag_embed`, `diagflat`, `linalg_diagonal`, `block_diag`, `kron`, `cartesian_prod`, `ravel`, matrix-transpose and `flip` aliases.
  - Misc: `bitwise_left_shift`/`bitwise_right_shift`, `instance_norm`, `max_pool1d_with_indices`, `max_pool2d_with_indices`, `renorm`, `take`/`take_along_dim`, `index_*`, `aminmax`, `var`/`std`/`var_mean`/`std_mean`, `diagonal` (offset support), `vander`, `logspace`, `linspace`, `trilu_indices`, `gru_cell`/`rnn_tanh_cell`/`rnn_relu_cell`, `diff`, `trapezoid`/`trapz`.
- **Python 3.14 support** added; **Python 3.9 dropped** (EOL).
- New end-to-end export examples with zoo tests: Sana mini DiT, Flux-Schnell transformer (MM-DiT), Pocket-TTS (Mimi decoder + flow_net), Mamba selective-scan (external-state and pulse-mode), and a FunASR FSMN-VAD demo (pulsed==batch parity).
- **`force_norm_in_f32`** for `layer_norm` (fp16 export stability, used by Pocket-TTS).
- LLM loader robustness: local-first model loading (use the HF cache without a hub call) and configurable retries on transient HF download failures (`hf_download_n_retries`).
- `map_location` for `iter_torch_tensors_from_disk` (skips non-tensors).
- Hypothesis-driven proptest coverage for primitive ops.
- External custom op support via `t2n_extra` handlers (extensible):
  - `torch_to_nnef.op.extras.register("<name>")` handler API.
  - Auto-loading of handler modules in `export_model_to_nnef` via:
    - `load_extra_op_modules=[...]` parameter,
    - `TORCH_TO_NNEF_EXTRA_MODULES` environment variable,
    - Python entry points under the `torch_to_nnef.extras` group.
  - Meta-forward fallback in export: if eager forward fails, exporter retries
    with meta tensors to infer output structures (requires op meta kernels).
  - New example `examples/t2n_extra_custom_op/` demonstrating end-to-end usage.
  - Docs: expanded tutorial (8. Custom operators) and a new reference page
    (Contributing → Extras API) covering handler signature and helpers.
- **JIT-only model export support** (`torch.jit.ScriptModule` with non-importable inner classes, e.g. Silero-VAD's `silero_vad.jit`).
  - `torch_to_nnef.harden_jit_for_export(model, args, *, freeze=True, diagnostics=None)`: high-level helper that bundles freeze + selective inline + size folds + scalar arithmetic + constant Ifs + tuple round-trip folds + `prim::data` strip + assertion-If strip + data-dependent If fold.
  - `export_model_to_nnef` auto-applies the helper when `model` is a `torch.jit.ScriptModule`. Opt out via `auto_harden_jit=False`.
  - Individual passes exposed at `torch_to_nnef.torch_graph` for fine-grained control: `inline_unresolvable_submodules`, `replace_size_calls_with_constants`, `fold_constant_scalar_arithmetic`, `fold_constant_ifs`, `fold_tuple_index_through_tuple_construct`, `fold_tuple_unpack_through_tuple_construct`, `strip_prim_data`, `strip_assertion_ifs`, `fold_data_dependent_ifs`.
- **Aten RNN op handlers**: `aten::lstm`, `aten::lstm_cell`, `aten::gru`, `aten::rnn_tanh`, `aten::rnn_relu` now have direct handlers, sharing the same fragment-emission code as the module-level extractors.
- **`lstm_cell` NNEF fragment** (single-call, grouped-matmul) replaces the per-gate sigmoid/tanh/mul decomposition.
- **`examples/vad/silero-jit/`**: end-to-end demo of the JIT-only export path on a real artifact, gated in CI via the `silero_vad_demo` tox env.
- **Tutorial**: `docs/tutos/12_jit_only_models.md` covers both the auto-detection path and the manual chain.
- **`aten::istft` handler** for the common case (`onesided=True`, `normalized=False`, `return_complex=False`, `length=None`). Supports rank-3 `(freq, T_frames, 2)` and rank-4 `(B, freq, T_frames, 2)` inputs; raises on rank > 4. Decomposes into Hermitian-symmetric spectrum build, `tract_core_fft` inverse, window multiply, OLA via `deconv` with an identity kernel, divide by the window² OLA, and optional `center=True` crop. Under dynamic axes the window² divisor falls back to a scalar central-region COLA constant; the export verifies that constant actually holds across the central region and raises with a clear message for non-COLA `(window, hop)` pairs.
- **`t2n_extra::exp_unit_norm` / `t2n_extra::exp_mean_norm` handlers** lowering to the matching `tract_extra_exp_*_norm` ops (tract's `OpPulsifier` is already wired, so a streaming-axis trace pulses end-to-end). Powers DPDFNet's `ErbNorm` / `SpecNorm` per-frame EMA replacements in `examples/speech_enhancement/dpdfnet/export_pulse.py`; round-tripped under both static and dynamic axes in `tests/test_t2n_extra_exp_norm.py`.
- **Streaming-friendly `aten::unfold` handler.** Static unfold axis keeps the existing slice-stack lowering (cheap, no extra compute). When the unfold axis is flagged as a streaming dim (via `change_dynamic_axes`), the handler emits a new `unfold` NNEF fragment that lowers to a 1D convolution with an identity kernel of shape `(size, 1, size)`. Tract's existing `Conv` pulsifier handles the streaming case natively, so unfold over a `STREAM` axis works without any tract-side changes. Round-tripped in `tests/test_dynamic_axes.py` for rank-2 (last axis) and rank-3 (middle axis) inputs.
- **`examples/speech_enhancement/dpdfnet/export_pulse.py`** and companion `wav-cleaner-pulse/` Rust wrapper: streaming-friendly DPDFNet export that folds the rolling STFT, NN, iSTFT, OLA, and GRU state into a single streaming-axis NNEF artifact, with tract pulse mode handling buffering and state downstream.

### Changed
- **Breaking: artifact output is suffix-steered.** `export_model_to_nnef` now selects the output form from the path suffix (`None` -> directory, `0` -> `.tar`, `1..9` -> `.tgz` at the matching compression level; default `0`) and returns the path to the produced artifact. Callers relying on the previous fixed output shape must update accordingly.
- **`trust_remote_code` is now opt-out** (LLM): the exporters default to trusting remote code (matching prior behaviour) but emit a warning, and a new `--no-trust-remote-code` CLI flag disables it for untrusted Hugging Face repositories.
- **Python 3.14 supported, Python 3.9 dropped** (EOL).
- **View-tagged complex IR is now an enforced invariant.** `TorchToNGraphExtractor.build_nnef_graph` promotes every complex IR tensor to rank N+1 with a trailing axis of size 2 carrying `(real, imag)`, unconditionally and once up-front. Producer handlers (`_fft`, `stft`, `fft_rfft`, `complex`, `polar`, …) no longer re-promote `node.outputs[0].shape`; consumer handlers (`fft_irfft`, `transpose`, `pick_axis`, …) rely on the uniform invariant `complex_dtype => IR rank == storage rank == logical_rank + 1`. The previous `shape[-1] == 2` heuristic misfired on logical complex tensors whose last axis happened to be 2 (e.g. `fft.fft` of `float32[2,2]`, `fft.rfft(x, dim=0)` on a length-2 signal). Side effect: `torch.complex(r, i)` and `torch.polar(a, p)` outputs now correctly survive chaining into `torch.fft.fft`/`fft.ifft`.
- Officially supported tract versions bumped to 0.23.0 and 0.22.1 (0.21.15 dropped).

### Fixed
- Reified `scaled_dot_product_attention` (`tract_transformers_sdpa`) now tiles a size-1 query axis on the attention mask up to the query length. tract 0.23.0's `FlashSDPA` does not broadcast that axis at eval time, so key-padding masks (e.g. torchaudio Conformer) raised an incompatible-shape error.
- Nearest 2-D upsample with static shapes now lowers via the rank-generic reshape/tile path instead of `deconv`. The deconv lowering emits a broadcast `Mul` that tract 0.23.0's `OptMatMul` fuse pass mis-substitutes when an adjacent conv consumes the upsample output (e.g. VAE-style decoder). The deconv path is kept for the dynamic-axes case.
- Parser bugs surfaced by JIT-only export (each was latent in main):
  - `slice_` recognizes `prim::Constant[NoneType]` for begin/end (Python's `t[:]`).
  - `div` wraps scalar division result in a 0-d tensor before `.to(dtype)`.
  - `_convolution_mode` accepts list-padding from `aten::conv1d/2d/3d`.
  - `prim::TupleUnpack` output names are normalised through `cleanup_data_name`, fixing dotted SSA-name lookups (e.g. `h0.1`).
- `constant_pad_nd` with a negative entry on a dynamic axis: the decomposed `slice` now uses `dyn_slice_begin` (open-ended) instead of a concrete-`end` `slice`, so the streaming-axis symbolic dim survives the crop. Without this, the cropped axis collapsed to a fixed size and any downstream broadcast against a streaming sibling failed under pulse mode (surfaced by DPDFNet's causal `pad_feat`).
- `flatten` of a view-tagged complex tensor emitted the reshape with the complex `dtype`, which has no NNEF datum type and raised `KeyError` at serialization; it now emits the real component dtype (the storage is real `(..., 2)`). `permute` of a view-tagged complex tensor now builds the full storage-rank axes list with the trailing `(re, imag)` axis kept fixed, matching the `transpose` handler instead of relying on NNEF's append-remaining-axes behaviour.

### Security
- **Checkpoints load `weights_only`-first** (core): `torch_safe_load` attempts a `weights_only=True` load before any fallback, avoiding arbitrary code execution from pickled checkpoints.
- **Archive extraction is path-traversal safe**: extraction now refuses members that would write outside the target directory.
- **Coordinated disclosure policy**: added `SECURITY.md` (private vulnerability reporting via GitHub).
- **CI security gates**: CodeQL SAST (security-extended), TruffleHog secret scanning (PRs + weekly history sweep), Trivy, `cargo-deny`, dependency review, and CODEOWNERS on security-critical config.
- **Dependency CVE patches**: bumped `onnx` (1.21.0), `sentencepiece` (0.2.1), `urllib3` (2.7.0), `pillow` (12.2.0), `nemo-toolkit` (2.7.3), `GitPython` (3.1.50), and `cryptography`/`pyarrow`/`protobuf` to address high-severity CVEs (RCE, OOB read/write, TOCTOU, path traversal, decompression bomb). Example lockfiles bumped `tar`/`time`/`mako`/`nltk`/`pyarrow` for the same reasons.

## [0.23.2] - 2026-04-21

### Added
- **Auto slug resolution** (NeMo ASR): resolve pretrained slug from encoder architecture fingerprint, so local `.nemo` finetunes (which don't store the slug) inherit the pretrained's tract extensions.
  - `slug_fingerprints.json` registry mapping known slugs to `EncoderFingerprint`.
  - `python -m torch_to_nnef_nemo.tools.refresh_slug_fingerprints` tool to regenerate the JSON from `ASRModel.from_pretrained`.
- **Derived tract extensions** (NeMo ASR): compute `tract_assert` bounds from encoder architecture (`pos_emb_max_len`, subsampling factor, attention variant) instead of hand-maintaining per-slug strings. Manual `SLUG_EXTENSIONS` registry remains as an overrides path; both are merged at export time with deduplication.

### Fixed
- NeMo fingerprint/deriver now guard against models without an `encoder` submodule.
- `uv.lock` restored in `.bumpversion.cfg` (dropped during the 0.23.0 monorepo split).

## [0.23.1] - 2026-04-13

### Added
- **transformers 5.x support** (LLM): relax dependency from `<5` to `<6`, tested with 5.0.0 and 5.5.0.
- **NeMo 2.7.2 / Python 3.13 support**: new tox env, fix optional input handling.
- Parakeet V3 and MarbleNet VAD export tests for NeMo.
- Runtime warning when STFT is used with tract 0.21.14/0.21.15 (known slice-fusion bug).

### Changed
- Officially supported tract versions bumped to 0.22.1 and 0.21.15.
- LLM CI matrix now tests transformers 5.0.0 and 5.5.0 on Python 3.13 (replaces 4.55.0).
- SDPA test updated for tract 0.22.1 `reify_sdpa_operator` (`tract_transformers_sdpa` op).
- `isnan`/`isinf` tests gated to tract > 0.22.1 (ops landed in tract 0.23).

### Fixed
- `DynamicCache.from_legacy_cache()` / `to_legacy_cache()` removed in transformers 5.x -- version-aware helpers added.
- `Parameter.__new__()` rejecting HF `_is_hf_initialized` kwarg in transformers 5.x.
- `strict=True` added to `zip` in `expand_input_names` (ruff B905).
- Handle v-prefixed tract release tags.

### Known tract issues (upstream)
- tract 0.21.14/0.21.15: slice-fusion optimization corrupts STFT results (`8b8f4537c`).
- tract 0.22.1 on linux x86_64: `OptMatMulPack` tries to pack F32 tensors as PackedF16 when `force_f32_attention=True`.

## [0.23.0] - 2026-04-10

### Changed
- Split into 3 independent packages in a uv workspace monorepo:
  - `torch_to_nnef` (core) -- base export library, Python >=3.9
  - `torch_to_nnef_llm` (LLM + PEFT) -- transformers-based export, Python >=3.10
  - `torch_to_nnef_nemo_asr` (NeMo ASR) -- NeMo ASR export, Python >=3.10
- `requires-python = ">=3.9"` now enabled on core (was disabled due to nemo constraints).
- `pyyaml` added to core dependencies (was transitive via nemo).
- Decouple `remodeler` from nemo: use `T.Any` for registry types instead of importing `AxisSymbolRegistry`.
- Each sub-package manages its own `_optional_types.py` for dependency-injection type stubs.
- Test dependencies moved from extras to dependency-groups (PEP 735) -- `pip install torch_to_nnef[test]` no longer works; use `uv sync --group test` instead.
- Core test suite split into lightweight core envs and heavy zoo envs (torchvision/torchaudio/librosa) with matched version pins per torch version.
- Release workflow builds and publishes all 3 packages (core first, then LLM and NeMo).

### Migration
- CLI commands unchanged: `t2n_export_llm_to_tract`, `t2n_export_peft_to_nnef`, `t2n_export_nemo` work as before.
- Install: `pip install torch_to_nnef[llm-tract]` still works (backward-compat redirect extras).
- Python imports changed:
  - `from torch_to_nnef.llm_tract.X` becomes `from torch_to_nnef_llm.X`
  - `from torch_to_nnef.nemo_tract.X` becomes `from torch_to_nnef_nemo.X`
  - `from torch_to_nnef.peft.X` becomes `from torch_to_nnef_llm.peft.X`

## [0.22.0] - 2026-04-01

### Added
- remodeler (`torch_to_nnef.remodeler`): generic shape-remodeling pipeline extracted from NeMo-specific logic, reusable for any export workflow.
  - structured `shapes.yaml` per subnet (`original_shape`, `collapse_dims`, `bind_scalar_to_dim_size`, `renamed_symbols`, `eval_symbols`) to control boundary-only transforms.
  - per-output `collapse_dims` support in shape config.
  - export-time `BoundaryAdapter` applying tuple flattening, alias-aware collapse (batch and other dynamic dims), dynamic scalar binding from `shape(source)[axis]`, and dynamic-axes recomputation; only triggered for structural transforms, symbol-only renames applied via lightweight `_apply_symbol_renames_to_dyn`.
  - generic `BoundaryAdapter`, `RenameOutputs` in `torch_to_nnef.remodeler.adapter`; generic `prepare_subnet_export` helper.
  - dedicated `dyn_axes` module (`torch_to_nnef.remodeler.dyn_axes`) for dynamic-axes evaluation logic.
  - IO collision checker for `model_wrapper`; assert extensions for NeMo models.
  - binding keeps dynamism by tracing `aten::size` + cast (no baked constants), and reinserts target-collapsed axes for correct internal ranks.
- inspector: `--inspect-signatures`, `--inspect-stage`, `--inspect-format`, `--inspect-output`, `--inspect-diff`; human/human-rich/JSON output; model header; tuple input expansion; config overlay; per-stage diffs; stricter config validation (qualified/bare name resolution, rank mismatches); symbol overlay/substitution.
- template dump: nested YAML with header and inline lists; auto-suggest `renamed_symbols` for decoder/decoder_joint when multiple batch-like symbols are seen across inputs.
- symbol generation: batch dims are now namespaced as `<INPUT>__BATCH` (e.g., `ENCODER_OUTPUTS__BATCH`) for clarity and consistency across inputs.
- NeMo export: Tract-facing dynamic axes honor subnet `renamed_symbols`; assertions consolidated to alias targets; dtype preparation (`.half()`, `WrapPreprocessorCast`) handled internally based on `cfg.data_type`; subnets with unused traced inputs handled gracefully (`check_io_names_qte_match=False`).

### Removed
- legacy `--collapse-batch-dim` flag and its wrapper; use `shapes.yaml` (`collapse_dims`) instead.

### Fixed
- torchvision compatibility check: correctly map torch 2.x to torchvision 0.(15+minor).x (e.g., torch 2.9.x ↔ torchvision 0.24.x).
- circular import: moved `InspectFormat` enum to `config.py` to break `config→inspect→export→config` cycle; `NamingPrecisionConfig.naming_scheme` and `InspectionConfig.inspect_format` now typed as enums.
- VAD model loading: fallback to `EncDecClassificationModel.from_pretrained` when `ASRModel.from_pretrained` fails.

### Tests
- extended nemo export test suite: config variants (skip-preprocessor, float16, only-subnets, quantization, naming), shape config from YAML (parakeet full, VAD collapsed), programmatic batch-collapse with bind+strip, dry-run dump round-trip.
- per-model tract IO tolerance (QuartzNet uses `VERY`).
- NeMo log silencing fixture in conftest.
- `eval_symbols` test cases.

### Docs
- NeMo ASR guide updated with a Shapes config section: dump → edit → inspect → export, with examples for `collapse_dims`, `bind_scalar_to_dim_size`, and `renamed_symbols`.



## [0.21.0] - 2026-02-15

### Added

- NeMo ASR export via new `torch_to_nnef.nemo_tract` package: CLI, wrappers, dynamic-axes utilities, and model loader helpers.
- Example scripts for docs/examples: `bootstrap-uv.sh`, `bootstrap-wasm-pack.sh`, `bootstrap-rust.sh`, and `clean.sh` to streamline local setup and cleanup.
- Tests: artifact packaging behavior (`tests/test_artifacts.py`) to validate `.nnef`/`.tar`/`.tgz` outputs.
- Tests: expanded coverage around new features and edge cases, including cumsum (`tests/test_cumsum.py`), MaxPool2d with indices (`tests/test_pool_with_indices.py`), output renaming safeguards (`tests/test_rename_outputs.py`), and NeMo subnet iteration/splitting (`tests/test_nemo_iter_subnets.py`).
- API: `export_model_to_nnef` now returns the exported artifact path for easier downstream use.
- Ops: added support for `cumsum` (exported as `tract_cumsum`) and MaxPool2d with indices.
- Export helpers: `iter_torch_tensors_from_disk(map_location=...)` to control device mapping; skips non-tensor entries in state dicts.
- Writer: pass-through identity (input→output) renders as an assignment when targeting Tract; prevents silent aliasing.
- Tract option: `--tract-reify-sdpa` to reify SDP attention for improved tract optimizations.
- Versioning: new SemVer 2.0 utilities (`SemanticVersion`) and helpers integrated; enables correct prerelease/build handling and consistent version comparisons across the codebase.

### Changed

- NNEF export artifacts: honoring `.nnef.tgz` as an intent for the final archive while always writing to the base `.nnef` path internally; consistent selection of directory (`compression=None`), `.tar` (`0`), or `.tgz` (`1..9`).
- Writer: explicit `archive_format` for predictable `.tar` vs `.tgz` emission; avoids unnecessary fragment extensions for Tract targets.
- Export robustness: normalized mapping-like/single outputs via `ensure_tuple_io`; stricter IO name collision checks with opt-in `allow_same_io_names` (kept False by default).
- NeMo export pipeline: improved subnet iteration (optional split of decoder/joint), batch-dimension collapse option, safer preprocessor export, and automatic output renaming to avoid input/output name collisions.
- RNN utils monkeypatching is now narrowly scoped and only applied for Tract targets; clearer error messages when unsupported.
- Dynamic-axes inference refined for unflatten/argsort/sort using `get_tract_dyn_axis_size_soc`.
- Cumsum: initial simple implementation introduced and later renamed from `t2n_cumsum` to `tract_cumsum`; improved tract ONNX↔NNEF compare utility.
- Versioning: `torch_version()` now yields a semantic `SemanticVersion`; feature toggles (e.g., default SDPA reification) are gated semantically and auto-enable reify for Tract > 0.22.0.
- Docs/examples: added `docs/examples/nemo_asr/requirements.txt`, hardened NeMo ASR `run.sh`, and removed a stale YOLO TorchScript asset.
- Tooling/build: clarified pip 23.2 dependency constraints; pinned/adjusted setuptools for older torch toolchains (e.g., 1.10); minor doc clarifications.

### Fixed

- `.nnef.tgz` target path now produces a `.nnef` directory when `compression_level=None` (base-path semantics), matching tests and documentation.
- Dynamic-axes propagation and rank filtering across NeMo subnets to better reflect actual exposed IO.
- Minor linting and config tweaks (prospector rule, gitignore patterns).

## [0.20.4] -  2026-02-06

### Added

- Completed NeMo ASR export and evaluation system CLI tooling (t2n_export_nemo) with novel options
- Shape inference for conv and test suite validating IR operation shape/dtype correctness with approximate and exact tracing modes
- Comprehensive NeMo model subnet with improved batch alignment checks for encoder/decoder/joint export
- Analysis tooling for debugging batch-mode encoder issues and SDPA operator behavior
- Support for runtime config in nemo tract rust example to better control the runner.

### Changed

- Export performance significantly improved via shape inference speculation system - avoiding redundant model executions during export by guessing shapes for common operations
- NeMo evaluation framework restructured with modular dataset handling, manifest comparison tools, and batch alignment verification utilities
- Model wrapper now handles complex input/output structures (nested tuples, dicts, custom objects) more robustly with better constantization support

### Fixed

- Nemo export - removed useless parameters from model exports via wrappers
- Named tensor operations now avoid unnecessary clones and properly handle dtype/shape access during graph parsing (improved speedups)
- Reducer operations (sum, mean, etc.) now better handle boolean dtype inputs (improved support in tract)
- Model zoo tests refactored for better isolation and legacy quantization compatibility

## [0.20.3] - 2026-01-26

### Added

- Initial support for nemo-toolkit ASR export (including example & evaluation system).

### Fixes

- to matmul/linear operation tracing with more than 2d inputs
- masked_fill operation was casted to bool incorrectly in some edge cases
- renaming_scheme was failing with `natural_verbose` on some models edge cases
- edge case with lstm states being reused in subsequent layers
- numerous deadlinks in documentation fixed


## [0.20.2] - 2026-01-15

### Fixes

- Fix issue with empty tensor concatenation in tract
- logo in mkdocs is now displayed only once on mobile
- some broken links in doc fixed
- fix related unitest using librosa


## [0.20.1] - 2025-09-13

### Added

- Open-Sourced the project under MIT|Apache2 license
- Official support for tract `v0.22.0`
- test coverage of LLM export with various `transformers` lib version (trying to support last 10ish minor versions with CI/CD)
- Add context manager to force loading with offloaded tensor
- Added opt-in support for reification of `spda` operator when targeting tract export (thanks to @emricksinisonos contribution) this should help further optimization in tract of attention blocks
- Added support for `upsample` operator via `deconv` or `debox` depending on tract version
- Added Licenses file
- `ModTensorUpdater` is now useful with legacy torch version (bellow 2.0)
- Add `aten::new`
- New logo (thanks to @lizavetaobadava-commits)

#### Formatting & style

- All exception now inherit from `T2NError` (allow easier catch)
- Stricter line length (even in doc)
- Stricter doc formatting with `ruff`
- Improved `prospector` strictness
- `isort` retired in favor of `ruff`

#### Documentation

- Documentation versioning with `mike` (allowing to get older version doc)
- Documentation: fixed typos, rewording (thanks to @thomasnigoghossiansonos for the review)
- WASM LLM poetry generator example expose the prompt for clarity
- Nicer WASM example with more loading state infos
- Fix WASM VAD example handling more audio context (more robust)
- Added WASM Yolo example with pose-estimation

### Fixed

- transformers regression since 4.56 around cache handling
- better support for OffloadedTensor with assignations and some in-place operations
- pylint tweaks

### Change

- Following open-sourcing of the project, packaging is now targeting PyPI.

## [0.19.1] - 2025-08-06

### Added

- CI/CD for torch version bellow 2.7: 2.2, 1.13 and 1.10
- specific checks around dtype for qtensors tests generated assets

### Fixes

- make this package work again for torch version between 1.10 and 2.3.

## [0.20.0] - 2025-09-13

Failed release in CI/CD

## [0.19.0] - 2025-07-25

### Added

- mkdoc documentation revamp
- no more approximation of `logsofmax` for TractNNEF
- added support for operators: `fmod`, `expm1`, `atan2`, `addmm`, `maximum`, `minimum`, `logical_or`, `logical_and`, `logical_not`, `fill_`, `var`, `avg_adaptive_pool_nd`, `max_adaptive_pool_nd`, `amin`, `amax`, `nn.LocalResponseNorm`

## [0.18.6] - 2025-07-03

### Added

- base param updater

## [0.18.5] - 2025-06-13

### Added

- `update_values` in OffloadedTensor

### Fix

- `Parameter` addition in OffloadedTensor
- `to_json_file` use in config dump in LLM

## [0.18.4] - 2025-06-11

### Change

- bunch of cache, ordered conditioning, torch.compile to make export faster

## [0.18.3] - 2025-06-05

### Fix

- `dtype` change (via .to) of OffloadedTensor handled
- `numel` call avoid OffloadedTensor reload
- `dtype` getter aligned
- dissociated getter aligned

### Added

- support for python 3.13 landed (some issue still with Quant+Offloaded tensor mem alloc)
- `aten::bitwise_or` operator

## [0.18.2] - 2025-06-04

### Fix

- `safetensors` import, only called when needed

## [0.18.1] - 2025-06-03

### Added

- Official tract support version: `0.21.13`

## [0.18.0] - 2025-06-03

### Added

- addition of an `OffloadTensor` that allow to write on disk the tensor and reload it each time from there (trading memory space for disk usage/reloading speed -> this is not intended to be used beyond compression and export of neural net stage).
- Plug of a load step by step into `OffloadTensor` method for `tract_llm` (as an opt-in via `--device-map`=`t2n_offload_disk` option). This option is also compatible with accelerate if installed to spread model partitions load across available hardware devices in an instance.

### Change

- refactor of all custom PyTorch tensors used on torch to NNEF into a unified module
- [OPTIM] removal of part of redundant inference tracing computation for shape and type

### Fix

- avoid duplicate weights in **Numpy** data within `nnef.Graph until` serialization (write) step

## [0.17.4] - 2025-05-15

### Fix

- Add eq in TensorVariable to build proper dict keys and in queries from it (without traced data accounted)
- all tract_core_gather add attrs datum_type
- Q4 compression_method tag compat with internal llm lib
- Skip check_io between wrapper_model vs hf_model if wrapped_model

## [0.17.3] - 2025-05-09

### Added

- aten::`full_like`, `_softmax`, `mm`, `logical_not`, `scalar_tensor`, `to_copy`
- forward signature of wrapped llm models is updated live based on model KV cache quantity to help `torch.export` understand all parameters (*args, **kwargs does not work)

### Change

- `HFConfigHelper` now only need HF conf (no more slug name)

## [0.17.2] - 2025-04-10

### Added

- bump tract `0.21.12`
- avoid compress weight if shared with 1 module that is not requested to compress (by example: request `nn.Linear` only while shared with `nn.Embedding`)

### Fix

- some `ignore-already-exist-dir` missing case in `llm_tract`

## [0.17.1] - 2025-04-02

### Fix

- Avoid duplicating weights in case they are shared with assignation post `nn.Module` load

## [0.17.0] - 2025-03-31

### Change

- All parameters variable in graph are be named the same their label if `NamedTensor`

### Fix

- RNN expansion with multiple call within same graph now refer to same set of weight instead of duplicating them

## [0.16.11] - 2025-03-27

### Fix

- `set_priority` in `with sdpa_kernel` only appear in torch 2.6

## [0.16.10] - 2025-03-24

### Fix

- `aten::flatten` with partial dimensions
- `aten::remainder` force f32 (if other implicit dtype support like ints)
- `aten::pad...` now support dynamic dimensions
- `aten::zeros`, ... now default to f32 in cases where unspecified in jit graph
- Merge of subgraph in ir_graph is now done with preserving `subgraph` output names (needed since some output may be repeated while main graph unaware of it)

### Added

- Conv are now supported for Q40 exports (tract `v0.21.12`)
- compress registry `min_max_q4_0_all` export all supported tensors in Q40 (including Conv1d, Conv2d)

## [0.16.9] - 2025-03-20

### Fix

- regression on `uint32`, `uint64` support (pre torch 2.4)

## [0.16.8] - 2025-03-20

### Fix

- regression on `uint16` support (pre torch 2.4)

## [0.16.7] - 2025-03-20

### Fix

- complex slice index gather nd fix

## [0.16.6] - 2025-03-20

### Added

- official tract support is now `0.21.11` (new default target)
- support `to` device like `cuda`,`mps` for our internal QTensor  ...
- support for new operators: `aten::empty_like`, `aten::prod`, `aten::index_select`, `aten::scatter`, `aten::numel`

### Change

- additional tracing cues for whole number values that may be used in tensors shaping/construction.
- disabled support for Python >=3.13 as of now as it leads to unexpected hash/set issues to be investigated

### Fix

- `aten::baddbmm` extra args handled during tracing
- better alignment of arity for rnn inputs
- equality operators (`ne`, `ge`, `le`, `gt`, `eq`) now implicit cast to common dtype if heterogeneous
- `to` operators with from float to unsigned with negative values was found to have an arch dependant behavior (code now align to the arch used at export with warning for non arm)
- tolerate export pad operators with dynamic values

## [0.16.5] - 2025-03-11

### Change

- test by default on 2.6

### Fix

- SPDA regression if pytorch > 2.3 and usage of specific scale

## [0.16.4] - 2025-03-11

### Added

- support new `Q40` tract format starting with target tract>=0.21.11

### Fix

- remove useless hard dependencies (regression since 0.15.10 about) and relaxing numpy version

## [0.16.3] - 2025-03-07

### Fix

- edge-case in `tract_llm` export forward_kwargs

## [0.16.2] - 2025-03-07

### Added

- better debug dump with shell script to reproduce failing case

### Fix

- export RNN with 2nd or 3rd outputs used only
- export support `tract_llm` architecture without `num-logits-to-keep`
- explicit peft dependency referenced in pyproject

## [0.16.1] - 2025-03-06

### Added

- export with `tract_llm` merge PEFT option is set
- CI now fail-fast
- VERSION is set at project root to help compare with str
- better test_suite naming for dump and debug

### Change

- export with `tract_llm` will use `num-logits-to-keep` avoiding useless compute at inference

## [0.16.0] - 2025-03-03

### Change

- Breaking change `-f16`,`--as-float16` removed and replaced by `--force-module-dtype`, `--force-inputs-dtype` that re-express this

## [0.15.18] - 2025-02-28

### Fix

- PEFT loading from tract llm cli regression
- using embedding gather with 1d tensor indices input

## [0.15.17] - 2025-02-24

### Fix

- correct branching in tract selection cmd llm export

## [0.15.16] - 2025-02-24

### Fix

- Avoid auto log settings except in cli's

### Added

- f32 norm options in llm cli

## [0.15.15] - 2025-02-19

### Fix

- Format safety in tract_properties (avoid caret return escape and other closing quote)

## [0.15.14] - 2025-02-19

### Fix

- another compress import issue

## [0.15.13] - 2025-02-19

### Fix

- wrong default for compress registry llm_tract cli

## [0.15.12] - 2025-02-19

### Change

- move `torch_to_nnef.llm_tract.compress` to `torch_to_nnef.compress` as it is generic

### Fix

- test suite pass again on Darwin OS
- some remaining trace of `flake8`,`black` to `ruff`

## [0.15.11] - 2025-02-17

### Added

- support p norm with p != 1 or 2 (including inf and -inf norms)
- upcast to f32 norm operations if f16 inputs such as `BatchNorm`, `norm_p2`, `group_norm`, `weight_norm`
- more tract default properties among which export command, python version, (and opt-out) username, hostname, OS info (uname -a)

## [0.15.10] - 2025-02-14

### Change

- packaging/building project with `uv` (`poetry` deprecated since latest uv version are better)

## [0.15.9] - 2025-02-10

### Added

- ready to support tract 0.21.9 (once regression tract side solved)

## [0.15.8] - 2025-02-07

### Added

- TractNNEF now dump: `tract_properties` in graph.nnef with metadata infos and possible additional custom infos can be passed with `specific_properties`
- TractNNEF: control over check io precision with `check_io_tolerance` parameters (exposed in llm cli)
- TractNNEF: has now `force_attention_inner_in_f32` that force f32 compute for SDPA in tract
- TractNNEF: has now `force_linear_accumulation_in_f32` that should be active after tract release `0.21.10` and allow accumulation in f32 for linears (opt-in)
- cli llm: export of specific model like qwen force f32 parameters defined upper by default (for others architectures those are exposed in cli directly)

## [0.15.7] - 2025-01-29

### Fix

- LLM cli export: `PEFT` better support
- LLM cli export: multiple `.safetensors` support
- `LLMExporter` decoupled and better supported

## [0.15.6] - 2025-01-10

### Fix

- `unsqueeze` on dim -1
- `sum` without arguments

### Added

- `uint16` support (since PyTorch 2.4)
- `gather`, `sort`, `argsort`, `topk` PyTorch operators support

## [0.15.5] - 2024-12-13

### Change

- `erf`, `hardswish` use tract NNEF core component if inference targeted.

## [0.15.4] - 2024-11-04

### Fix

- test suite working again for KhronosNNEF (full test suite green)
- hide some warning

### Change

- `export_tensors_to_nnef`, `export_tensors_from_disk_to_nnef` as root module access
- allow compression method to use gradients if needed
- expose ability to manage device in QTensor mechanism with `.to_device` in `QScheme` & `U8Compressor`
- better collision handling of tensor with different dtype in `QTensorTractScaleOnly`

### Added

- dump debug bundle with `KhronosNNEF` inference_target
- new option in cli `--no-verify` skip all correctness checks of exported LLM model
- new option in cli `--sample-generation-total-size` Number of tokens to generate in total for reference 'modes' samples npz dumped
- new option in compress quantization `min_max_q4_0_with_embeddings`

## [0.15.3] - 2024-10-16

### Fix

- implicit casting of dtype in mixed tensor math ops (better strategy)

### Change

- API of `llm_tract` compress registry functions

## [0.15.2] - 2024-10-14

### Fix

- bugs with weight_and_biases operators (linear, conv, ...) with new introduced NamedTensor

### Added

- API to export only specific tensors
- PEFT export cli support
- maintain order in NNEF `custom_extensions` (as some tract extensions are order sensitive)

## [0.15.1] - 2024-10-10

### Fix

- edge case of interaction between QTensor and NamedTensor
- f16 mix and allclose check

## [0.15.0] - 2024-10-09

### Change

- NNEF `variable` *label* values are now same as PyTorch module attributes naming, if Tensor are holded in any (sub-)modules

## [0.14.0] - 2024-10-08

### Added

- refactor of `llm_tract` into sub-modules
- added support for `modes` IO dump and checks

### Fix

- `intel` based `mac` tract export download correct CLI
- expand more robust
- align correctly all dimensional 'int' value as Int64
- force implicit mixed inputs dtype in PyTorch math operator to add explicit casting in exported graph
- `Phi3` export correctly

## [0.13.16] - 2024-10-01

### Fix

- `dynamic_axes` working for `Llama` model family

## [0.13.15] - 2024-09-24

### Fix

- slice with dyn axis edge case

## [0.13.14] - 2024-09-23

### Added

- Official support tract `0.21.7`

## [0.13.13] - 2024-09-20

### Fix

- Support QTensor for legacy (bellow 2.0), up to 1.12.0 <= torch

## [0.13.12] - 2024-09-18

### Fix

- flexible checks

## [0.13.11] - 2024-09-18

### Fix

- Split further functionalities & add some arguments as opt-in in LLM cli to add more reusable code

## [0.13.10] - 2024-09-18

### Fix

- (missfire) mkdir parents dir if needed while cache tract binary

## [0.13.9] - 2024-09-17

### Fix

- mkdir parents dir if needed while cache tract binary

## [0.13.8] - 2024-09-17

### Fix

- filter more possible *stdout* tract (avoid to land in *stderr*)
- tract inference target more robust with no subprocess shell=True and no *wget* needed
- in case of potential collision while merging graph and sub-graph during torch graph parsing, auto incrementation of variable name is performed

### Added

- `aten::linalg_norm` basic support for p=1 and p=2 added

## [0.13.7] - 2024-09-16

### Fix

- `export_llm_to_tract` API underlying no more need hugging face slug if only local dir.
- `export_llm_to_tract` log error if IO check wrong.

## [0.13.6] - 2024-09-11

### Fix

- `export_llm_to_tract` export cli more modular and reusable fn's

## [0.13.5] - 2024-09-11

### Fix

- `f16` export of LLM more stable (LayerNorm handling)
- more robust `export_llm_to_tract` export cli (+ full tokenizer, config export)

## [0.13.4] - 2024-09-09

### Fix

- `f16` export of LLM export correctly
- `Q4_0` accurately serialize to tract

## [0.13.3] - 2024-09-05

### Change

- QTensor inherit now from torch.Tensor and support any weight sharing

## [0.13.2] - 2024-08-27

### Fix

- add missing `arm64` in arch64 for tract downloader

## [0.13.1] - 2024-08-26

### Added

- `tract_llm` with various tract target support

### Change

- refactor `renaming_scheme` -> `nnef_variable_naming_scheme`

### Fix

- few remaining `nnef_spec_strict` replaced
- logger.warning for unofficially supported inference target fixed

## [0.13.0] - 2024-08-22

### Added

- Support for explicit `InferenceTarget` in core function `export_model_to_nnef` (so far 2 variants: `KhronosNNEF` and `TractNNEF`)
- Added `KhronosNNEF` test suite based on nnef-tool interpreter
- In case of `TractNNEF` binary management is handled internally (no more system wide `tract` reference)

### Change

- refactor tract within inference_target
- refactor module "primitives" as "aten"
- refactor class "NamedItemOrderedSet" as "ReactiveNamedItemDict"
- updated README in accordance with new exposed API

## [0.12.3] - 2024-08-21

### Added

- support for all variants of `torch.nn.functional.scaled_dot_product_attention`
- add GELU with `tanh` approximation option
- slice with out of bound reformulation, to allow tract to work (ie. [-100:] on a 50 size dim)
- new LLM pass: `Mistral` is passing, `Gemma2` pass but some IO diff

## [0.12.2] - 2024-08-19

### Added

- refactor NNEF variable naming in a ir_naming in module aside
- new NNEF variable naming scheme `natural_verbose_camel`
- added export IO support for dict/list/tuple of torch.Tensor via flattening
- added export IO support for other object via constantization (not part of graph `external`)

## [0.12.1] - 2024-08-09

### Added

- tract `Q4_0` support
- new `llm_tract` extension installable with `pip install torch_to_nnef[llm_tract]`
  - hold cli `export_llm_to_tract` for direct LLM export from any huggingface model with optional quant
  - replace `scripts` dir at root of the project
- added support for Python 3.12

### Removed

- dropped support for Python 3.8
- dropped support for unused QTensor formats

## [0.11.3] - 2024-07-26

### Added

- Tested export for `Llama`,`openELM`, `Phi`  LLM family works
- Added support aten::ops : `tril`, `repeat_interleave`, `type_as`
- Variable naming scheme: old `natural_verbose` option renamed `raw`,  new option `natural_verbose` means 'as close as possible' to torch Python code
- Protection against variable naming collision with `input_names`, `output_names`
- Updated NNEF `extensions` to comply to tract expectations

### Fix

- Improved support aten::ops : `index_` multi index gathering, `masked_fill`, `ones_like`
- added naming for models unit-tests, 'useful' in case of failures
- Compliance with tract>0.21.3 (introduced more restrictive definition within NNEF with different notation of scalar between float and TDim/long/int )
- Substantial performance improvement for internals graph IR (via by example new data-structures:  `NamedItemOrderedSet`)

## [0.10.2] - 2024-06-21

### Fix

- squeeze after getting shape slice to get scalar (specific to tract to get rank 0)

## [0.10.1] - 2024-04-19

### Fix

- better dynamic shape handling: remove realized shape from IR and adapt translation of slice accordingly

## [0.10.0] - 2024-04-17

### Removed

- drop python 3.7.0 support

### Added

- added `triu` export support
- script to export Llama2

### Fix

- Support aten::ops : `ones_like`, `zeros_like`, `arange` with dynamic shape
- Support aten::ops: `expand`, `masked_fill` with dynamic shape (but no tract support)
- more unit test of primitive
- fix poetry source pypi

## [0.9.1] - 2024-04-04

### Removed

- drop python 3.7.0 support
- updated tract version tested against: 0.19.16, 0.20.22, 0.21.3

### Added

- (*alpha*) `scripts/generate_qtensor_gguf_matmul.py` to generate unit tests with [GGUF](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md) format for tract
- (*alpha*) `[gguf]` feature gate to support export to **GGUF** format and quantization
- (*alpha*) Support 2 new quantization tensor type (implemented as module for now):
  - `QTensorGGUF` support almost all **GGUF** data types -> with export prototype working
  - `QTensorSepParamsWithPack` more flexible than **GGUF** format, with support of classical per group with different sizes, per channel, per weight quantisation scheme at different bit-width 1, 2, 3, 4, 8 (useful for experimentation/accuracy simulation)
- move `[dev]` dependencies as a poetry **group**, to avoid exposition as packaged optional feature
- new `torch_version()` and `tract_version()` utility functions now allows for direct comparison to string version "`X.Y.Z`"
- Updated all tests packages torch/torch_audio/..., to torch `2.2` compatible 🎉
- added `weight_norm` export support

### Fix

- support for latest scaled_dot_product_attention aten version (last PyTorch version)
- quantization of bias as i32 at export for better support in tract (checked accuracy no-regression on bigger model)
- additional test for quantization with PyTorch different inputs q params activated (since last tract version merged related PR)
- custom_extractors have been refactored into sub-modules

## [0.8.11] - 2024-03-04

### Fix

- `linear`, `conv`, quantized operators accurately export bias to tract
- `activations`, quantized operators export output tensor scale / offset

## [0.8.10] - 2024-02-23

### Added

- `add`, `mul`, `div` element wise operators for quantized elements

### Fix

- `deconv` with group now export correctly to tract

## [0.8.9] - 2024-01-16

### Added

- `tract_core_external` in case of graph input being not i64, nor f32

## [0.8.8] - 2023-11-29

### Fix

- `rnn` states can now be manipulated in graph even in `multi-layers`

## [0.8.7] - 2023-11-29

### Fix

- `rnn` states can now be manipulated in graph
- `dynamic_axes` with tensor construction such as `zeros`, `ones` (and all related variants) now produce correct dynamic matrix

## [0.8.6] - 2023-10-27

### Fix

- `tract_core` NNEF extension added when using slice with dynamic_axes (to use `tract_core_shape_of`)
- `python 3.7` is now authorized again for the package even if no more supported

### Added

- `tract_extra` is added parameters to tract when running `check_same_io_as_tract` starting at tract 0.20.20

## [0.8.5] - 2023-09-12

### Added

- `PyTorch` v2 support
- Python `3.7` no more tested/supported as it is deprecated
- Support Python `3.8` to `3.11` tested/supported

## [0.8.4] - 2023-08-28

### Fix

- In case of `RNN`,`GRU`,`LSTM` we expand explicitly state initializers to batch dimensions (helping tract in case of some `dynamic_axes` graph formulation)
- Refactor of `torch_graph` module in sub-modules

### Added

- `hstack` and `vstack` support
- `unflatten` support
- `einsum` support

## [0.8.2] - 2023-08-02

### Fix

- slice with end being dynamic (akka max dimension size) given tract export target and dynamic_axes enabled

## [0.8.1] - 2023-08-01

### Fix

- fail if `tract` binary not found but `check_same_io_as_tract=True`
- better tract handling when `check_same_io_as_tract`
- disable fft's tests for now

### Added

- `Llama` partial export
- `_convolution_mode` aten operator (padding same and valid)

## [0.8.0] - 2023-05-01

### Added

- Refactored internals in primitive/quantized with submodule and registries
- `relu6`, `hardswish` activations

### Fix

- Support tract 0.19.15
- Support tract 0.20.4

### Removed

- deprecated support tract 0.17 (we support only last 3 majors)
- deprecated support of fft's ops prior to tract 0.20.0

## [0.7.7] - 2023-02-20

### Added

- add `narrow` support
- fix `copy` should not be used for tract
- `tile` akka expand allow dynamic dimension as repeat

## [0.7.6] - 2023-01-25

### Added

- complex support for `abs`
- `log10` ops supported
- `torchaudio.transform.MelSpectrogram` supported out of the box

## [0.7.5] - 2023-01-23

### Added

- `stft`, `fft`, `ifft` and basic complex number manipulations, torch now export to nnef with tract core experimental
  implementation in 0.19.0

## [0.7.4] - 2023-01-18

### Fix

- Avoid global log config setting in export module (restrict it to test)

## [0.7.3] - 2023-01-12

### Fix

- `aten:Int` catched even if not part of a list
- In case a float or an int is too big it use exponential notation and may trunk
  part of the number at serialization by example: `torch.finfo(self.dtype).min`
  (from huggingface transformers lib).

### Added

- `embedding` operator
- `Albert` model is passing

## [0.7.2] - 2023-01-11

### Fix

- dynamic_axes generated stream variables should be better casted to NNEF tensor ref

## [0.7.1] - 2023-01-10

### Added

- `roll`, `new_zeros`, `zeros` operators
- `pow` operator now support negative and scalars as exponent

### Fix

- `rsub` & `remainder` operator with constant should be precomputed output constants
- `avg_pool1d`, `avg_pool2d` operators now work as expected

## [0.6.10] - 2022-11-07

### Fix

- `aten:floor_divide` new op from torch 1.13 (torch 1.13 is passing)

## [0.6.9] - 2022-11-04

### Fix

- `aten:size` fix lost context for dyn shapes

## [0.6.8] - 2022-10-31

### Fix

- `aten:size` expand is now consistant in nameing pattern and should be more
  robust

## [0.6.7] - 2022-10-31

### Fix

- `aten:size` case with negative index is now translated correctly
- `...-pre` tract version are now handled correctly

## [0.6.6] - 2022-10-21

### Fix

- Handle case with no tract binary found ( thanks to Theo :tada: )

## [0.6.5] - 2022-10-20

### Fix

- Missing use of SONOS infra

## [0.6.4] - 2022-10-20

### Fix

- Push to SONOS repo as well

## [0.6.3] - 2022-10-19

### Fix

- `round` operator is now following tract core IEE implementation and warn if vanilla NNEF version is used
- `ipdb` is no more a dependency of this package
- bump to black formatter v22 (to avoid click raising errors)
- support tract > v0.18.0 (changed Conv1d bias expected shapes)

## [0.6.1] - 2022-09-27

- `baddbmm` operator is supported

### Fix

- all small fixes to have torch_to_nnef works with torch 1.12.0 and beyond (keeping backward compatibility)

## [0.6.0] - 2022-09-27

### Added

- `nnef_spec_strict` option in `export` allows to export strict the NNEF spec compliant model.
- `select`, `group_norm`, `erf` operators are supported.
- `gelu` was rewritten with `erf` fragment for precision.
- `ConvTasNet` is supported.
- `Wav2Vec2` encoder is supported.
- `VisionTransformer` (ViT) is supported.

### Fix

- negative index in `slice` are now handled for fixed dimensions

### Change

- `Exceptions` are now unified under T2NError

## [0.5.3] - 2022-09-08

### Change

- naming exported file with `.nnef` is no more required

## [0.5.2] - 2022-09-06

### Change

- update `nnef` deps with real original dir since poetry now support subdirectory
- tract v0.17.7 should make the CI tests pass again

## [0.5.1] - 2022-08-17

### Change

- update `nnef` deps

## [0.5.0] - 2022-08-16

### Change

- `aten:size` is now transformed in `tract_core_shape_of` which is against NNEF
  protocol specification but allow 'more' dynamic network to be expressed
- `aten:reshape` allow symbolic dims as parameters

## [0.4.0] - 2022-07-20

### Added

- `tensor.norm` with p 1 or 2
- `tensor.clamp_min(float)` and `tensor.clamp_max(float)`

### Fix

- fix nn.MultiHeadAttention case (not self attention) allow to export [Transpose](https://github.com/yangsenius/TransPose)

### Change

- torch quantize op lead to explicit `tract_core_cast` now

## [0.3.4] - 2022-05-06

### Fix

- expand can be expressed with negative values and repeat within rank dim
- Conformer Architecture now export correctly regardless the number of Attention Head

## [0.3.3] - 2022-05-02

### Fix

- Quantization info are passed correctly in case of type neutral information
  like ((un)squeeze, transpose, split).
- Dequantize is applied as a forced cast

## [0.3.2] - 2022-04-29

### Fix

- Arity was not properly tracked in some Subgraph expansion when parameter where
  flipped during torch optimization process (that modified ordering), this lead
  to wrong matching between io of graph and subgraph during recursive process.

- Div with an int type was not possible to cast implicitly to float by tract, to
  avoid rounding behavior missmatch we did had casting wrapper to handle such
  usecase properly.

### Added

- Better collected environment with OS, GCC, python and more package info
- Export Q8 Conv{1,2}d and Linear
- In Quantized network use scale/zero point of weight & **input** for bias export

## [0.3.1] - 2022-04-22

### Fix

- LogSofmax with negative value [#9](https://github.com/sonos/torch-to-nnef/issues/)
- switch-on cast test

### Added

- `dynamic_axes` in export API allowing to handle streaming dimensions
- Added aten::ops : `stack`, `unbind`,
- Filter `slice` if applied without effect (slice on full range)

## [0.3.0] - 2022-04-13

### Fix

- Rank expansion done right (`TRUnet` normalisations options works)
- TorchTrace optimization may from time to time change signature of `nn.Module` so we needed to take it into account in `torch_to_nnef.torch_graph` module.
- NNEF fragments file now express with their own extensions, this allows for finer
  grain export notation
- macos-latest OS removed from matrix test in CI since we have limited use (
 we will re-add it once tract latest version will be out
)

### Added

- Added aten::ops : `zeros_like`, `ones`, `expand`, `GLU`, `split`, `arange`, `chunk`, `layer_norm`, `trunc`, `masked_fill`, `clamp`, `to`
- Ability to export and unit-tested: `Deepspeech`, `Conformer`
- Ability to export `Wavenet`, `TDNN-ECAPA`
- Added LSTM with `projection`

## [0.2.2] - 2022-04-04

### Fix

- Fix base TRUNet
- Expose renaming scheme
- Add id to unittest for easier debug

## [0.2.1] - 2022-03-31

### Fix

- try correct parse with release workflow

## [0.2.0] - 2022-03-30

### Added

- Hook system on modules (allowing to avoid jit.trace expansion replaced by custom code )
- py.test Tract IO complaints added to errors
- better test representation
- LSTM/GRU/RNN handled (excepted LSTM with projection)
- Hard tanh
- ISO with tract check
- Logging with log level exposed
- TRUNet export
- debug bundling opt-in
- Numerous operators
- Q8 errors explorations

## [0.1.4] - 2022-03-17

### Fixed

- CI calibration finished

## [0.1.1] - 2022-03-17

### Added

- Support basic models conversion (if there is not quantized layers nor LSTM in it)
- CI is working with appropriate test suite (PyTorch->Tract ISO IO checked for ~80 cases)
- variable renaming scheme to keep NNEF generated files short

## [0.1.0] - 2022-02-28

- First release on Sonos Org.
