# AuK local inference feasibility

Measured on 2026-12-01 on the target laptop. Local AuK-Flash inference is plausible within this machine's memory, but functional inference and NPU acceleration remain unproven. The current NPU compiler has an API mismatch with the installed driver. OpenVINO cannot enumerate the integrated GPU. The inspected audio.cpp AuK session explicitly rejects CPU execution.

Use upstream PyTorch on CPU as the initial correctness reference in an isolated Python 3.12 environment. Keep audio.cpp with Vulkan as a separate candidate because Mesa already enumerates the physical Intel GPU. Resolve the NPU compiler mismatch in an isolated environment before evaluating component support. No system drivers or packages were changed during this investigation.

## Hardware and software evidence

| Item | Detected |
|---|---|
| Laptop | ASUS Zenbook S 13 UX5304MA_UX5304MA |
| CPU | Intel Core Ultra 7 155U, 12 cores, 14 logical CPUs, AVX2 and AVX VNNI |
| GPU | Meteor Lake Intel Graphics, PCI 8086:7d45, active kernel driver i915 |
| GPU userspace | Mesa Vulkan 26.2.7; physical Intel device visible in vulkaninfo |
| NPU | Intel AI Boost, OpenVINO architecture 3720, PCI 8086:7d1d |
| NPU kernel driver | intel_vpu, module version 1.0.0 for the running kernel |
| NPU userspace | intel-npu-driver 1.32.0-1.fc44; oneapi-level-zero 1.33.1-3.fc44 |
| NPU firmware package | intel-npu-firmware 20261019-1.fc44 |
| NPU compiler | intel-npu-compiler 2025.1.0-14.fc44; compiler reports API 7.2 |
| RAM | Approximately 30 GiB total, 23 GiB available at the initial check; shared by CPU, GPU and NPU |
| Swap | 8 GiB, approximately 170 MiB used at initial check |
| Disk | Approximately 643 GiB available in the workspace filesystem |
| OS | Fedora 44 KDE; kernel 7.3.4-200.fc44.x86_64 |
| OpenVINO | Fedora 2025.1.0-14.fc44, Python reports 2025.1.0-000-- |
| OpenVINO devices | CPU, NPU; no GPU |
| Default Python | 3.14; Python 3.11 and 3.12 also installed |
| PyTorch | 2.9.1, CPU import and small matmul pass; CUDA unavailable |

The GPU OpenVINO plugin library exists, but there is no `/etc/OpenCL/vendors` directory and `clinfo -l` lists no platform. This points to a missing usable OpenCL compute runtime; it does not imply broken graphics or Vulkan. No oneAPI SYCL compiler was found. The NPU-reported total memory is shared system memory, not dedicated accelerator RAM. Package presence does not prove the exact firmware binary currently executing; that was not independently read from the device.

Full machine evidence is in [runtime-probe.json](../artifacts/runtime-probe.json), including the Vulkan device list. Mesa also lists llvmpipe, a software CPU renderer; future Vulkan runs must explicitly verify selection of PCI 8086:7d45.

## Source snapshots

Both repositories were cloned into `upstream/` without altering their source:

| Source | Inspected revision |
|---|---|
| Tencent-Hunyuan/AuK | `1f3eb5320b82682468eb7c4b3fd6e625075bc1c6` |
| 0xShug0/audio.cpp | `80b1a58248144d4ecb675452690be6e0d46df1a5` |
| audio-cpp/AuK-Base-and-Flash-GGUF | `2814a16a49b822a5709e11a78cfd7c1662f19b61` |
| tencent/AuK-Flash | `575b92f0895f75180bf2cbd35f2e176c5732b8ed` |
| Qwen/Qwen2.5-Omni-3B | `f75b40e3da2003cdd6e1829b1f420ca70797c34e` |

Hugging Face manifests, configs and original Safetensors headers are saved under [model-metadata](../artifacts/model-metadata). Only metadata and checkpoint headers were fetched, not full checkpoint payloads. Stored element counts below include buffers and weight normalization tensors; they are not exact counts of independent trainable parameters.

## Active inference architecture

An input recording has two independent conditioning paths. One is resampled to 16 kHz for Qwen audio features and instruction conditioning. The other is resampled to 24 kHz for AuK's reference VAE latents. The fused Qwen features and reference latents condition the generator, whose output is decoded by the AuK VAE to mono 24 kHz audio.

```text
instruction -> tokenizer ---------------------------------+
                                                         |
audio -> 16 kHz -> log mel -> Qwen audio tower -> Thinker language backbone
                                                         |
                                             learned 36-layer fusion
                                                         |
audio -> 24 kHz -> VAE encoder -> reference latents -> Flux2Edit (4 steps)
                                                         |
                                    VAE denormalization and decoder
                                                         |
                                                mono 24 kHz WAV
```

The actual release config has generator width 1536, 24 attention heads of width 64, feed-forward multiplier 2, 10 double-stream blocks and 20 single-stream blocks. Defaults in the Python dataclass are different and must not be used to reconstruct the released checkpoint.

| Neural component | Stored elements | Original stored weights | Main computation |
|---|---:|---:|---|
| Qwen audio tower | 637,676,544 | 1.188 GiB BF16 | Two convolutions; 32 transformer encoder layers, width 1280, 20 heads, FFN 5120; projection to 2048 |
| Qwen language backbone | 3,085,938,688 | 5.748 GiB BF16 | Embeddings; 36 causal transformer layers, width 2048, 16 query heads, 2 KV heads, FFN 11008 |
| Learned layer fusion | 37 | 148 bytes F32 | Per-layer LayerNorm, learned softmax weights and scale |
| Flux2Edit generator | 1,530,538,592 | 5.702 GiB F32 | Joint reference, target and instruction attention; timestep conditioning; rotary embeddings |
| Entire AuK VAE checkpoint | 159,299,797 | 0.593 GiB F32 | Audio encoder, decoder, normalization buffers, unused inference flow weights |

VAE details from headers: audio encoder 32,312,908 stored elements; flow 12,418,176. The remaining weights predominantly belong to the decoder. `encoding_and_normalization()` uses the encoder's posterior mean and log standard deviation with sampled noise, then global normalization. `inference_from_latents()` uses the convolutional BigVGAN decoder directly. The VAE flow network exists in the checkpoint but is not called in these inference paths. No additional neural vocoder is needed.

Qwen's vision tower, Talker and token2wav models are not required. Its LM output head is also unnecessary for the hidden-state conditioning output; the upstream conditional-generation wrapper still retains it and may compute logits. The head alone stores 311,164,928 BF16 elements (0.580 GiB). A custom export should expose the hidden-state path and preserve the learned layer fusion, rather than substitute an ordinary text-generation export. audio.cpp exports only `thinker.model.*` and `thinker.audio_tower.*` from Qwen. No separate speaker embedding network is used.

## Tensor contracts

Batch size is initially one. Let R be reference frames, G output frames, and S the tokenized instruction sequence including audio placeholders. Audio duration and instruction length both affect shapes.

| Boundary | Shape and meaning |
|---|---|
| Reference waveform to VAE | `[1, 1, samples_24k]` float; 5 seconds = 120,000 samples |
| Encoder posterior | `[1, 128, R]`, split into mean and log standard deviation of width 64 |
| Reference normalized latents | `[1, R, 64]`; R = 250 for exactly 5 seconds, with hop 480 |
| Qwen waveform | Mono 16 kHz; 5 seconds = 80,000 samples |
| Qwen mel features | Logical `[1, 128, F]`; around 500 valid 10 ms frames for 5 seconds; exact padding and packing must match the processor |
| Qwen audio chunks | Up to 200 mel frames each; stride-two convolution, transformer, then pooling; approximately 125 audio embeddings for 5 seconds |
| Qwen audio features | `[audio_tokens, 2048]` logically, scattered into instruction token embeddings |
| Qwen inputs | IDs and mask `[1, S]`, positional information including multimodal RoPE; exact exported position layout needs validation |
| Qwen hidden states | 36 layer outputs `[1, S, 2048]`, fused to `[1, S, 2048]` |
| Generator inputs | Target state `[1, G, 64]`, reference `[1, R, 64]`, fused instruction `[1, S, 2048]`, timestep `[1]`, validity masks |
| Generator internal state | Audio length R+G, width 1536; joint attention sees S+R+G positions |
| Generator output | Velocity `[1, G, 64]`; external Euler update repeated four times |
| Decoder input | Denormalized `[1, 64, G]` |
| Decoder output | `[1, 1, G*480]` logically; G=250 produces five seconds at 24 kHz |

Five-second reference plus five-second output means 500 audio positions inside generator attention, not 250. Do not confuse the VAE's 50 Hz latents with Qwen's approximately 25 Hz audio tokens. Exact Qwen feature lengths and processor packing must be captured in the real fixture before export.

## Memory and lower computation alternatives

Flash keeps the full generator architecture. It fixes the Euler grid to `[0, 0.07612049579620361, 0.2928932309150696, 0.6173166036605835, 1]` and CFG to zero. Base defaults to 32 sampling steps with guidance. Four steps save repeated generator work but do not shrink Qwen or VAE workloads or guarantee an eightfold end-to-end speedup. These settings are locked in upstream `AukInfer.generate()`.

Published GGUF sizes, in GiB:

| Component | F32 or BF16 reference | F16 | Q8_0 |
|---|---:|---:|---:|
| Flash generator | 5.702 F32 | 2.851 | 1.527 |
| Qwen backbone plus audio tower | 6.936 BF16 | Not published | 3.962 |
| AuK VAE | 0.594 F32 | Not published | Not published |
| Combined | 13.231 | 7.406 using Qwen Q8_0 | 6.082 using both Q8_0 components |

Sidecars add about 11 MB. These are file sizes, not peak RAM. Activations, temporary weight copies, compiler buffers and cached executables add memory. The original Qwen snapshot is approximately 11.15 GiB because it includes unused modules; avoid loading all its components at once. Keeping generator F16, Qwen Q8_0 and VAE F32 is a candidate compromise, subject to output comparison. The published package has no INT4 GGUF variant.

The GGUF card reports Base F32/Qwen BF16/VAE F32 parity across 16 tasks; quantized combinations lack the same coverage. Do not assume identical accuracy for Flash, Q8_0, F16, or a new backend. See the [published validation scope](https://huggingface.co/audio-cpp/AuK-Base-and-Flash-GGUF).

For a custom OpenVINO export, F16 storage for the active weights is roughly 10.08 GiB before other allocations. NNCF INT8/INT4 weight compression is distinct from INT8 activation quantization and distinct from GGUF block quantization. INT4 storage does not prove native INT4 compute or an NPU speedup. The installed NPU advertises FP16 and INT8, not INT4. Test compiler acceptance, actual execution and accuracy separately. Keep convolutional VAE weights in FP32 initially; test FP16 before attempting more aggressive quantization.

Memory must be measured under load. Upstream's GPU benchmark lists 24.97 GiB peak for Flash with five-second reference audio; this is a warning about intermediate allocations, not a prediction for this CPU system. The reference loader keeps VAE and generator in FP32, Qwen in BF16, and materializes all hidden states for fusion. Retaining 36 BF16 hidden states costs about 72 MiB at S=512, before normalization/stacking temporaries. Stream the mathematically identical fusion sum in a custom graph when possible. Disable unused KV cache and logits in the exported conditioning path after parity verification.

## Runtime tests and compatibility failures

The [probe script](../scripts/probe_runtime.py) uses explicit `CPU`, `GPU` and `NPU`, checks `EXECUTION_DEVICES` for successful compiles, and never uses AUTO or HETERO. Each compile/infer subprocess has a 60-second timeout. Tests use synthetic weights and are runtime checks only.

| Test | CPU | GPU | NPU |
|---|---|---|---|
| Static MatMul and ReLU | Pass; actual CPU; median warm 0.106 ms | No supported device found | Compile fails before executable creation |
| Small Conv1D, sine squared and transposed Conv1D graph | Pass; actual CPU; median warm 0.413 ms | No supported device found | Same compiler failure |
| Actual AuK component | Not tested | Not tested | Not tested |

The warm medians are ten iterations on tiny synthetic graphs, with no controlled power or thermal conditions. They are not AuK performance estimates. CPU MatMul maximum absolute error versus NumPy was 2.38e-7. The audio primitive reference was another CPU compile of the same graph and only checks repeatability, not correctness of a trained audio model.

Direct NPU compilation fails with `ZE_RESULT_ERROR_UNKNOWN`, code `0x7ffffffe`. The [diagnostic log](../artifacts/npu-diagnostic.log) identifies the reason:

```text
Failed to load vclAllocatedExecutableCreate2 symbol
/lib64/libnpu_driver_compiler.so: undefined symbol: vclAllocatedExecutableCreate2
Missing symbol function
Failed to create compiler executable! Result:0x7ffffffe
```

[Exported compiler symbols](../artifacts/npu-compiler-symbols.txt) independently show only `vclAllocatedExecutableCreate`, without the `2` variant. The old Fedora compiler library and newer 1.32 driver therefore have an observed API incompatibility. Additional missing compiler option-query symbols and plugin/driver version warnings appear in the log. Device enumeration and previously successful NPU tests may use different environments or already compiled blobs; neither establishes this process's compilation health.

The next runtime experiment should use a project-local matching compiler/runtime stack and process-scoped library selection, leaving the system installation intact. Verify symbols, library dependencies, the loaded library path and both synthetic tests before exporting AuK. Matching the API may expose further firmware or operation compatibility problems. Do not treat the mismatch as proof the NPU hardware cannot run AuK.

audio.cpp CMake configuration with CPU enabled and CUDA/HIP/Vulkan/SYCL disabled succeeded; see [configure log](../artifacts/audio-cpu-configure.log). No binary was built. Crucially, `src/community_models/auk/session.cpp:157` rejects `BackendType::Cpu` with `AuK native session does not support the CPU backend`. Removing that guard without testing kernels would not establish support. Its GPU graph code includes Vulkan-related layout handling, but a full AuK Vulkan run is unverified. The inspected build configuration provides no Intel OpenVINO NPU backend. GGUF is not a drop-in OpenVINO IR format.

The Python dependency set is also not ready: torchaudio, transformers, safetensors, x-transformers, omegaconf, torchdiffeq, ONNX and NNCF are absent from the default interpreter. Upstream pins torch/torchaudio 2.7.x, torchvision 0.22.x and transformers 4.52 through 4.x (validated on 4.57). Python 3.14 plus installed torch 2.9.1 is outside that tested combination. Use a project virtual environment with Python 3.12 and CPU PyTorch wheels; do not downgrade system Python or PyTorch. The upstream CLI forces torch attention, so flash-attn and CUDA are not prerequisites. Its `cpu_offload` option requires CUDA and cannot solve CPU RAM pressure here.

## Component conversion and device assessment

No trained AuK component has been converted or compiled in this stage. The compiler mismatch prevents an honest list of NPU-supported or rejected model operations. The following are export candidates and risks identified in source, not measured NPU compatibility claims. Framework conversion support and device compilation support are different checks; see [OpenVINO supported operations](https://docs.openvino.ai/2025/documentation/compatibility-and-support/supported-operations.html).

| Component | Export strategy and operation risks | Initial device and NPU prospect |
|---|---|---|
| Audio IO, mixing, resampling, log mel, tokenization | Keep FFT, tokenizer strings and file IO outside neural IR | CPU by design |
| VAE encoder | Static Conv1D stack; causal pad/trim, weight normalization; expose posterior parameters | CPU reference, then an early NPU candidate |
| VAE posterior sampling and normalization | Explicit externally seeded noise; exp, sqrt and broadcast arithmetic | CPU first; can be fused later |
| Qwen audio tower | Static chunk graphs; Conv1D, GELU/Erf, attention, pooling, masks, projection; preserve valid chunk boundaries | CPU reference; NPU per chunk or per transformer block candidate |
| Qwen language backbone and layer fusion | Custom hidden-state export; embeddings/Gather, grouped causal attention, multimodal rotary position arithmetic, LayerNorm/RMSNorm, weighted layer accumulation | CPU reference; largest memory and compile risk; test blockwise NPU before whole model |
| Flux2Edit forward pass | Export only fixed batch forward; RoPE sin/cos, SDPA or decomposed attention, RMSNorm, adaptive normalization, concatenation, convolutional position embedding, masks | CPU reference; NPU block or whole-step candidate; greatest repeated-work opportunity |
| Four-step sampler | Keep Euler loop, fixed schedule, RNG and length management in host code | CPU; dispatch explicit generator device |
| VAE decoder | Transposed Conv1D, causal padding, dilated convolutions, SnakeBeta sin/pow, alias-free filters, grouped resampling, clipping | CPU reference; NPU candidate with substantial operation/layout risk |

Potential export blockers include Python branches and `.item()`-derived lengths, optional multimodal dictionaries, forward caches, dynamic chunk packing and RNG. Move orchestration outside the graph and supply tensors with explicit lengths, masks and noise. Preserve weight-normalization semantics when folding constant weights; compare outputs before using the folded model. The unused VAE flow and Qwen synthesis modules need no inference export.

Use original Safetensors as the export source. Compress a derived IR rather than trying to reinterpret Q8_0 data as NPU INT8. [NNCF compression](https://docs.openvino.ai/2025/openvino-workflow/model-optimization-guide/weight-compression.html) provides INT8/INT4 weight storage options, but model coverage and device behavior require independent tests. Generic Qwen text-generation NPU support does not establish support for this multimodal encoder with all-layer fusion.

At present CPU is the only tested execution target in this process. No neural component is known to require CPU permanently, and no component can yet be promised NPU execution. The GPU is a conditional candidate through Mesa Vulkan now or through OpenVINO after a usable compute runtime becomes available.

## Fixed shapes and quality requirements

Start with a five-second reference and equal-length edit: R=G=250. Export exact shapes for the first fixture, then evaluate fixed buckets independently for R, G and S. Padding requires validity masks in every affected attention path. Preserve Qwen's convolutional masking at audio-chunk boundaries; indiscriminate zero padding is not automatically equivalent. Keep reference and generated regions distinct, and trim only after decoding. Changes to RoPE positions or pooling across padded frames must not affect valid outputs.

Static export is the conservative starting point for the installed NPU stack. Newer OpenVINO documentation describes experimental dynamic support; it is not evidence for this installed version. See [NPU device limitations](https://docs.openvino.ai/2025/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html). Benchmark padding overhead against exact-length compilation before choosing buckets.

Speaker identity and words are quality acceptance criteria, not guaranteed properties of a generative model. The first edit should be conservative, such as removing background noise, with unchanged duration and a manually verified transcript. Avoid timbre, content or pitch edits when checking preservation. Compare input, original-backend output and each converted output by listening, transcript preservation and speaker similarity. Audio distance alone is insufficient because stochastic generation can diverge despite small tensor errors. Fix VAE posterior noise and generator noise when comparing components; a seed alone may not produce identical RNG streams across backends.

Long-audio chunking belongs after successful short inference. VAE causal context, global instruction attention, speaker continuity and edits that change duration make naive overlap-add unsafe. Test overlapping windows with valid context and boundary listening before adopting crossfades. No chunk length, overlap or real-time claim is established yet.

## Stage 2 execution order and acceptance gates

1. Create the isolated Python 3.12 CPU reference environment. Load only Flash and the active Qwen/VAE components; measure peak RSS and swap while loading and running. Use checkpoint revisions above and retain originals.
2. Obtain a five-second voice WAV and verified transcript. Run the upstream CLI without Prompt Enhancer or cloud ASR; direct instructions are supported. Save input, instruction, seed, exact noise where practical, output and complete runtime versions. Functional inference must precede any GUI.
3. Investigate a matching local NPU compiler/runtime and rerun the direct static tests. Separately assess a minimal audio.cpp Vulkan build and physical device selection. Do not modify system drivers to conduct either experiment.
4. Capture tensors at each component boundary from the working reference. Export and test VAE encoder, Qwen audio tower, individual generator blocks/full step, VAE decoder and Qwen hidden-state/fusion graphs individually. Use FP32 comparison first, then FP16; do not start by integrating an entire converted pipeline.
5. For each IR run CPU inference, inspect `query_model`, then explicitly compile and infer on NPU. Record conversion result, unsupported operation names, compilation exceptions, output shape, finite-value checks, numerical errors, actual `EXECUTION_DEVICES`, compilation latency, cold/warm inference time and peak RSS. GPU is a separate result, not a replacement for a failed NPU test.
6. Evaluate NNCF INT8 and INT4 weight compression only on passing components. Treat activation INT8 as a separate calibrated experiment. Compare quality and memory after each change and keep VAE F32 as a reference.
7. Assign devices only after end-to-end measurements include transfer and synchronization overhead. Use explicit per-component assignments and fail on unavailable requested devices. Cache by original checkpoint hash, conversion settings, shape, device, runtime and compiler versions; bound caches and resident model memory. Release idle stages when beneficial.

The working editing interface, real five-second output, trained-component IR files, CPU/GPU/NPU AuK benchmarks and hybrid scheduler are Stage 2/3 deliverables and have not been demonstrated. The Stage 1 evidence identifies the prerequisites and avoids treating conversion or device enumeration as successful acceleration.

## Reproduction

```bash
python3 scripts/probe_runtime.py
ZE_INTEL_NPU_LOGLEVEL=INFO python3 scripts/probe_runtime.py --device NPU
nm -D /usr/lib64/libnpu_driver_compiler.so | rg vclAllocatedExecutableCreate
```

The first command rewrites the runtime snapshot with current observations. The second intentionally fails under the presently installed stack. It changes logging for that process only. No weights, trained parameters, system packages or drivers are modified by these commands.
