# Local implementation development log

<!-- current-status-begin -->
Current verified state (2026-12-01). Local trained AuK editing runs on the Intel NPU and integrated GPU. The compact hybrid has completed and been evaluated through 15 minutes, and cancellation and resume pass. Thirty-minute validation is running. Subjective seam and audio acceptance, broad instruction reliability, and reliable word preservation on all fixtures remain open.
<!-- current-status-end -->
2026-12-01. Work is in progress; final acceptance has not been reached.

## Hardware repair

Stage 1 failure reproduced in `artifacts/npu-before-repair.log`. Intel driver 1.32.0's official release pairs the compiler from npu_ud_2026_12_rc1 and OpenVINO 2026.0, and validates Meteor Lake on Ubuntu. Fedora's compiler 2025.1 is older. Downloaded the matching official archive, verified GitHub's SHA-256, extracted only its compiler into `.local/npu`. No firmware, kernel, permissions or system library changes. Export `vclAllocatedExecutableCreate2` exists; all ldd dependencies resolve. Runtime mappings confirm the local compiler loads. Fedora system driver and Level Zero loader remain in use.

Sources: https://github.com/intel/linux-npu-driver/releases/tag/v1.32.0 and https://github.com/openvinotoolkit/npu_compiler/releases . These are compatibility evidence, not a claim of Fedora vendor validation. Compiler-in-plugin property investigated: `NPU_COMPILER_TYPE=MLIR` is rejected by the Python 2026.0 wheel. Driver compiler path works, so a compiler source build is not necessary for this repair.

NPU direct MatMul now executes and matches NumPy within tolerance (`artifacts/npu-matmul-repaired.json`). CPU fallback is prohibited by explicit compilation and execution-device checks. Driver diagnostic logs show hardware command submission.

GPU root cause: missing Intel OpenCL compute ICD, while Mesa Vulkan provides a separate API. Extracted official compute-runtime 25.35.35096.9, gmmlib 22.8.1 and IGC 2.18.5 into `.local/gpu`; use process-scoped ICD directory and library paths. OpenCL enumerates Intel Graphics; explicit OpenVINO GPU MatMul executes on GPU.0 and passes (`artifacts/gpu-matmul.json`). Local Level Zero GPU runtime also included. No permission changes needed: renderD128 and accel0 already accessible. Sources: https://github.com/intel/compute-runtime/releases/tag/25.35.35096.9 and https://github.com/intel/intel-graphics-compiler/releases/tag/v2.18.5 .

Reproduction:

```bash
python3 scripts/setup_hardware.py npu
python3 scripts/setup_hardware.py gpu
scripts/with-hardware.sh .venv/bin/python scripts/probe_runtime.py --device NPU
scripts/with-hardware.sh .venv/bin/python scripts/probe_runtime.py --device GPU
scripts/with-hardware.sh .venv/bin/python scripts/capability_suite.py
```

Package lock records exact URLs and official SHA-256 values. Hash verification establishes integrity against release metadata; detached GPG verification has not been performed.

## Capability suite and graph repair

Stage 1's transposed convolution probe used positional arguments incorrectly, supplying an output shape instead of padding. Fixed it; previous audio-primitives measurements must not be used as accurate representative audio computation. Also fixed string-valued NPU EXECUTION_DEVICES handling. OpenVINO CPU compilation can mutate a graph, so reference compilation uses a clone.

NPU compiler rejects native 1D transposed convolution. Mathematically equivalent lifting to [N,C,1,T], with [Cin,Cout,1,K] filters, passes direct NPU inference (`artifacts/npu-deconv-lifted.json`). This is synthetic operator evidence only. Capability suite records static/dynamic, FP32/FP16, weight storage INT8/INT4, compilation, execution devices, numerical error, cold/warm timing, RSS and system memory. INT4 storage does not establish INT4 compute. Results are checkpointed after each isolated test; errors and timeouts remain visible.

## Trained model implementation

Python 3.12 environment uses OpenVINO 2026.0 and CPU-only PyTorch 2.7.1, torchaudio 2.7.1, torchvision 0.22.1; Transformers 4.57.6. Original pinned upstream source retained. Pinned model downloader verifies SHA-256 for all LFS payloads. Trained component conversion and complete editing remain under development. No generated audio or quality claims yet.

## Trained inference milestones

Full trained VAE encoder [1,1,120000] -> [1,128,250] exported without removing any layers. Strict checkpoint loading, weight normalization folded by the PyTorch utility. CPU IR relative L2 9.06e-6; GPU FP32 9.02e-6. GPU default FP16 error 0.0751; NPU FP16 error 0.0638; both failed the 0.02 gate. GPU FP32 warm 0.210 s versus CPU IR 0.361 s and torch about 0.83 s in these uncontrolled runs. These are individual component timings.

Activation ranges ruled out FP16 overflow. Stage-by-stage experiments localize error amplification to early encoder stages. GPU FP32 stages 0–15 and NPU FP16 stages 17,18,20 produce cumulative relative L2 0.000290; stages 17–20 contain the final downsampling convolution, large 768-channel residual stack and posterior projection. Full GPU-to-NPU partition runtime including host transfers measured 0.382 s when compiled separately. Therefore this partition is an accuracy-verified hybrid candidate, not the fastest encoder placement. Raw placements and errors in `artifacts/trained-encoder/placement-tests.json`. No activation quantization or INT4 quality claim is made. Original weights remain intact.

Five-second CPU AuK-Flash editing completed, seed 42, requested denoising instruction. Original trained Qwen, generator, VAE all execute locally. Output has 120000 finite mono samples at 24 kHz, no clipped samples. Load 11.22 s, inference 60.91 s, total process 82.15 s, peak RSS 14.86 GiB. Raw artifacts: `artifacts/reference/`. First attempt failed because upstream qwen-omni-utils imports audioread without declaring it; pinned audioread 3.1.0 fixes this. A GPU/NPU encoder hybrid end-to-end run completed in 60.26 s of inference. This does not establish a significant complete-pipeline speedup.

Upstream seed only controls generator noise, not preceding VAE posterior sampling. Local Engine now seeds before the entire generation path. Earlier outputs retained as execution evidence, but their seed alone does not establish waveform reproducibility. Memory telemetry includes global available RAM and swap. Background processes were swapped during model loading; optimize loader to assign mmap-backed Safetensors rather than duplicate checkpoint weights. No system swapping settings changed.

Basic signal checks are not speech intelligibility, word preservation, speaker identity or denoising metrics; these remain unverified. Before/after files require listening and transcript evaluation. Native support for filler removal or pause shortening has not been demonstrated.

The local engine exposes explicit CPU, GPU-encoder and hybrid-encoder profiles. Qwen, generator and decoder remain explicitly CPU pending further conversion. No silent fallback. CLI includes fixed 5-second windows, half-second overlap-add, sequential reuse, checkpointed chunk recovery, exact sample count and original-rate restoration. Identity reconstruction tests through 30 minutes pass, but this does not establish quality at boundaries of generated long speech. No claim of completed long-recording AuK validation.

Current acceptance: NPU and GPU neural inference operational; real AuK edit and trained encoder hybrid operational. Generator acceleration, practical end-to-end speed benefit, speech quality evaluation, long generated recordings and full production acceptance are still pending. Complete generator-step GPU conversion is in progress from a real captured tensor fixture.

## Complete generator acceleration and current validation

Captured real tensors from a trained Flash forward, strict generator checkpoint loading. PyTorch replay relative L2 3.60e-7; complete OpenVINO CPU step 7.94e-7. Initial GPU step error 0.531 was rejected. Attention decomposition, group splitting, boolean-mask substitution, OpenVINO 2026.4.1 and Intel compute-runtime 26.44 did not repair that error. Intermediate-output graphs localized the first divergence around the positional grouped convolution. Exact lifting of Conv1D [N,C,T] to Conv2D [N,C,1,T], preserving groups, weights, padding and dilation, fixes GPU execution: relative L2 8.55e-7, max error 8.34e-6. All trained layers preserved. Native 1D and 2D lifting equivalence has an automated test.

Variable text length export also passes: original 168 tokens relative L2 8.69e-7; independent 100-token fixture relative L2 9.86e-7. Audio shapes remain fixed at five seconds, with padding outside neural graphs. Generator uses explicit GPU FP32 and accuracy execution mode; no quantized generator is accepted. FP16 experiments yielded nonfinite output. Repeated identical-input microbenchmarks also encountered CL_OUT_OF_RESOURCES on a second inference, including fresh requests; this remains a runtime reliability issue under investigation. The real four-step sampler completed on GPU. Failed experiments are retained as evidence, not included as selectable precision modes.

CLI complete hybrid edit: Qwen CPU, early encoder GPU FP32, final encoder trained stages NPU FP16, complete Flash generator GPU FP32, decoder CPU. Five-second output relative waveform L2 0.000457 versus a seeded CPU-reference edit (RMSE 1.61e-5). This supports numerical parity on this fixture; it does not independently establish speech quality. Cold hybrid CLI inference 76.96 s including compilation; complete process 95.35 s. A concurrent CPU reference measured 76.74 s; these contended cold runs cannot establish acceleration benefit. Isolated one-step GPU time about 4.97 s versus PyTorch 8.56 s, but optimized CPU IR also took 4.79 s. Warm end-to-end placement comparison remains required.

Parallel experimental GPU jobs caused excessive system swapping; they were stopped, and memory recovered without system changes. The project hardware launcher now serializes accelerator jobs with an inherited flock to prevent overlapping full-weight jobs. Supervised runs retain system memory guards. Peak process RSS alone understates integrated GPU allocation; retain whole-system and swap telemetry. Installation/export peaks and steady-state inference must be reported separately.

Completed-output resume ran in 0.008 s without loading models. Real cancellation/resume at 15 seconds is running. Thirty-minute identity reconstruction verifies overlap-add mathematics only, not generated speech continuity. Other requested instruction categories, longer generated recordings, calibrated INT8/INT4 AuK quantization, independent speaker metrics and production reliability remain unvalidated; they are not claimed as supported.

## Generator partition repair and 15-second result

Whole-generator repeated execution was unreliable and the first longer run stalled; it was stopped, retaining completed chunks. The production accelerated path now exports all 10 double-stream and 20 single-stream trained blocks separately and runs each explicitly on GPU FP32. Audio/text projections, rotary-frequency construction and orchestration remain CPU. No trained layers are removed or approximated. All tensor leaves of rotary tuples are explicit graph inputs; instruction sequence lengths are dynamic at export and specialized for compilation. This avoids exporting the positional grouped convolution on GPU and reduces graph compilation scope.

Partitioned generator passed eight consecutive identical-reference replays, relative L2 7.32e-7 each. Cold step including compilation 24.76 s; warm steps 5.93–6.50 s. Runtime memory and all results in `artifacts/generator-blocks/`. Unlike the previous whole graph, these repeated runs complete without the second-inference failure. The whole-graph experiments remain diagnostic artifacts, not selectable production backends.

Actual 15-second edit completed after cancellation and resuming. First two saved chunks came from the numerically validated whole-graph path; remaining chunks used the partition repair. Output has exactly 360000 finite mono samples at the original 24 kHz sample rate, no clipped samples. Recovery reused completed chunks without inference. Latest warm five-second padded chunk: encoder 0.401 s, Qwen conditioning 27.905 s, four GPU steps 6.587/6.001/5.948/6.086 s, decoder 6.412 s, total 59.511 s. Resume process completed the remaining work in 147.69 s including loading and cold compilation. This proves duration handling and recovery at 15 seconds, not subjective seam quality or podcast-length reliability. Longer tests remain outstanding.

Trained stage 18 weight-only per-channel compression (original convolution weights 84,934,656 bytes): INT8 IR bin 21,307,396 bytes, CPU relative L2 0.006129 and NPU 0.006151; INT4 bin 10,690,564 bytes, CPU 0.147561 and NPU 0.147572. Both formats compile and execute as derived trained graphs on NPU. This does not establish native integer arithmetic: dequantization may execute as FP16. INT4 is rejected by the 0.02 local gate. INT8 passes that local gate but is not enabled without downstream audio validation. No original checkpoint was changed.

Hardware evidence from the actual trained hybrid encoder records `/dev/accel/accel0` and `/dev/dri/renderD128` open in the inference process, local compiler/GPU runtime mappings and NPU command submission IOCTLs. See `artifacts/trained-encoder/hardware-evidence.json` and `.log`.

## Continued quality diagnosis after the managed-sandbox transition

The isolated trained-decoder comparison now uses actual captured Vulkan flow latents and the original PyTorch VAE with identical normalized inputs. Vulkan versus PyTorch decoder relative waveform L2 is 0.001212 (maximum absolute error 0.000630). This largely rules out the decoder as the source of the larger speaker-similarity regression; no decoder substitution was enabled.

Matched PyTorch CPU target-noise handoff has been implemented and executed. It does not recover the fast Vulkan profile's speaker score: ECAPA cosine on the 15-second fixture is 0.7485 versus 0.7382 with the previous CUDA-style noise stream. F16 generator with Q8 Qwen scores 0.7515. All preserve the normalized recognized words on that fixture. The OpenVINO reference profile scores 0.9699. These are automated similarity proxies, not human identity judgments, but the regression is sufficient to keep Vulkan experimental and retain the reference default.

Sampled conditioning outputs differ by 5.34% relative L2 between Q8 Vulkan and the original BF16 PyTorch path (40 captured coordinates; not a complete-tensor accuracy result). The next isolation test uses unquantized Qwen BF16 weights with the same reference-latent and target-noise tensors. The checkpoint download is pinned and hash-verified; no system driver changes are needed.

The managed sandbox hides `/dev/dri` and `/dev/accel`. The decoder-capture inference was run through approved execution with host device access; it verified Intel Meteor Lake Vulkan and produced a real WAV. Missing sandbox devices must not be interpreted as regression of the repaired host runtimes.

Current acceptance remains incomplete: short trained hybrid inference, reproducible CPU reference, explicit device verification, functional CLI, and 15-second cancellation/recovery are demonstrated. Subjective speech preservation, quality-qualified fast default, complete instruction coverage and generated recordings beyond 15 seconds are not yet accepted. The transcribed single-speaker evaluation corpus and longer controlled-noise fixtures are prepared; their generation results must not be claimed before execution.

## Full-tensor isolation of the Vulkan speaker regression

The original pinned Qwen BF16 storage was converted locally to GGUF without quantization (923 audio/text tensors, SHA-256 recorded in `artifacts/qwen-original-conversion.json`), avoiding the slow remote checkpoint transfer. The original-storage Qwen plus F16 generator still scores 0.7524 speaker cosine on the 15-second English fixture, with zero normalized WER against input ASR. Thus Q8 storage alone does not explain the regression. Full fused native conditioning differs from original CPU BF16 Qwen by relative L2 0.0340; token counts agree (168). Explicit original CPU conditioning handoff also leaves the speaker score at 0.7517, localizing the main problem downstream.

Added a native trained flow probe, full PyTorch stage captures, explicit conditioning handoff, and independent four-step Euler replay. With identical conditioning, posterior latents, and target noise, the F16 Vulkan first velocity differs by relative L2 0.00148. Recomputing conditioning for each step yields final latent relative L2 0.00177. The cached four-step sampler instead differs by 0.370. Original FP32 checkpoint execution likewise has accurate uncached output (0.000395) but nonfinite cached output. This identifies a real cached graph execution defect; no trained layers or compatibility checks are removed. A graph lifetime repair and repeat audio validation are in progress.

Upstream reference recipe was rechecked against the official [AuK source](https://github.com/Tencent-Hunyuan/AuK/blob/main/src/auk/infer/infer_auk.py): four fixed distilled times and CFG disabled. Their recipe is preserved. All new model execution remains local; no prompt-enhancer cloud service is used.

The graph lifetime hypothesis was tested and rejected: retaining all prefix allocations did not improve the result, and that unnecessary retention was removed. A minimal changing-index gather test passes. Captured sampler indices are correct (0,1,2,3), but every row of its time-embedding table represented time zero. Both GGML Vulkan fusion-disable and graph-optimization-disable environment switches failed to repair it. The cause is audio.cpp's separate framework rewrite `fold_two_sided_broadcast_repeats`: it replaces an explicit left-side frequency repeat with a source shape the Vulkan binary kernel does not broadcast correctly.

The targeted repair disables that rewrite for AuK's Vulkan flow graph, preserving explicit repeats (as the upstream graph already does for Metal). The minimal Vulkan regression reproduces the original failure (maximum error 76.8) and repaired exact output (maximum error 0). The complete trained cached F16 four-step sampler now matches independent uncached Euler replay exactly and original FP32 PyTorch to relative latent L2 0.001767. This fixes scheduling computation without changing the time grid, layers, trained parameters, or processor placement. Regression scripts: `build_flow_probe.py --probe broadcast`, `test_vulkan_broadcast.py`, and `test_flow_cache.py`. Audio validation after this repair is running; previous low speaker scores remain failure evidence.

Post-repair 15-second English edit, F16 generator + Q8 Qwen, trained GPU/NPU encoder: 360000 finite output samples at 24 kHz, 82.53 s application time (86.94 s supervised process time), speaker ECAPA cosine 0.97036 versus 0.96990 for the prior OpenVINO reference profile; normalized ASR WER versus input is 0. The original unquantized generator also passes the repaired sampler regression: cached equals uncached, relative L2 0.0003946 against PyTorch. This is measured proxy parity, not subjective listening acceptance.

Whole-system memory during the 15-second run peaked at 17.19 GiB, while process-tree RSS peaked at only 2.35 GiB; RSS substantially understates UMA GPU memory. Swap occupancy increased by 778 MiB in this cold run. Lower-memory quantized generator validation remains necessary; no swapping-free claim is made. Kernel telemetry has now been implemented using NPU `npu_busy_time_us` and per-client DRM engine nanoseconds, following the [kernel NPU ABI](https://kernel.org/doc/html/v7.2/admin-guide/abi-testing.html) and [DRM usage statistics ABI](https://docs.kernel.org/6.14/gpu/drm-usage-stats.html). Missing counters stay null; shared DRM descriptors are deduplicated, and NPU utilization is explicitly device-wide. Twelve unit tests pass.

A real corpus evaluation sequence for 5/15/30/60 seconds is running with original 16 kHz rate restoration, human transcripts, controlled added noise, exact duration checks, offline ASR, speaker embeddings, whole-system memory guards, and actual hardware counters. Results beyond those completed must not be inferred from the prepared fixtures.

## Current application and longer validation

The default is now the compact Vulkan/NPU hybrid: Q8 generator and Q8 Qwen, GPU/NPU encoder, GPU decoder. A held-out 15-second controlled-noise comparison preserves the normalized human transcript in both F16 and Q8 runs. F16 speaker cosine 0.91496 versus Q8 0.91423; measured application times 75.28 versus 59.74 seconds; memory pressure peaks 17.14 versus 15.15 GiB. These were observational runs on a working laptop. The original CPU and OpenVINO FP32 paths remain selectable. CPU profile selection automatically chooses reference quality; explicitly incompatible selections fail before loading models.

The CLI now delegates to a reusable `edit_file` API with progress callbacks, cancellation events, atomic publication, and CRC-protected recovery. CPU cancellation checks run between major components; native polling checks every 200 ms. Trained weights are released explicitly between API calls. Pending stale native WAVs are removed before launch so they cannot be mistaken for new results. Completed-recording resume avoids initializing trained models. Tests include cancellation/recovery, completed native-cache reuse, rate/duration preservation, caller-directory and symlink launch, help during an active edit, payload corruption, and stale native output handling.

`verify-models` verifies all selected LFS SHA-256 payloads and small-file Git blob hashes against committed official metadata. All 24 selected original/F16-GGUF assets pass full verification. Source, patch, contract, and binary hashes are recorded for native builds; changed binaries or patches require rebuilding. Model/IR file signatures invalidate recovery after asset changes. Synthetic `benchmark` and trained `benchmark-audio` are separate commands. Per-component native timings and observed-chunk ETA are exposed as machine-readable fields.

The matched five-second trained benchmark measured CPU 80.00 s, GPU 34.68 s, and NPU/GPU hybrid 32.65 s of supervised process time (2.45x versus CPU in this sequence). CPU quality evaluation was concurrently active; these are observational performance measurements, not isolated laboratory comparisons. This does not establish a statistically significant difference between GPU and hybrid. CPU had the lowest memory-pressure reading (8.31 GiB); GPU/hybrid were about 14.5–14.6 GiB. Full telemetry retains physical nonfree RAM, reclaimable cache, MemAvailable-derived pressure, RSS, swap, and hardware counters separately. Cold process starts include persistent filesystem/compiler/shader caches; multi-chunk recordings provide subsequent inference measurements.

| Controlled-noise recording | Generator | Edit seconds | Input / output transcript WER | Input / output speaker cosine | Known-silence reduction |
|---|---|---:|---:|---:|---:|
| 5 s | Q8 | 22.41 | 10% / 30% | 0.849 / 0.813 | 32.4 dB |
| 15 s | Q8 | 59.74 | 0% / 0% | 0.891 / 0.914 | 23.1 dB |
| 30 s | F16 | 140.97 | 1.35% / 0% | 0.906 / 0.927 | 19.7 dB |
| 60 s | F16 | 231.60 | 6% / 4% | 0.924 / 0.939 | 12.8 dB |
| 300 s | F16 | 1085.60 | 18.41% / 11.16% | 0.927 / 0.934 | 19.4 dB |

The difficult five-second CPU reference also has 30% transcript WER and speaker cosine 0.812, supporting an intrinsic model weakness on that fixture. ASR is an imperfect proxy, including proper-name errors on the longer LibriSpeech material; all source, human transcripts, recognizer output, and generated audio are retained. Exact sample counts and original 16 kHz rate pass through five minutes. The five-minute run completed 67 real neural windows with persistent model reuse. It uses 42 complete unique utterances of one real speaker plus documented synthetic noise; longer prepared fixtures repeat source utterances and are explicitly labelled.

Paired STOI/ESTOI were added using pinned pystoi 0.4.1 with a SHA-256-verified wheel. On 30 seconds, STOI 0.9440 -> 0.9554 and ESTOI 0.8382 -> 0.9036; on five minutes, STOI 0.9339 -> 0.9496 and ESTOI 0.8273 -> 0.8985. These assume aligned clean references. Boundary derivative screening is a click-risk proxy, not a listening judgment. Speaker evaluation uses bounded consecutive windows up to 30 seconds and retains local similarity scores. ASR and editing time are reported separately. Fifteen-minute actual editing is in progress, not yet accepted.

## Instruction and complementary-processing results

Eight instruction smoke tests execute the trained NPU encoder and Vulkan Qwen/generator/decoder with identical seed 42 on controlled single-speaker cues: broadband noise, simulated HVAC hum, simulated passing low-frequency noise, synthetic reflections, voice isolation, clarity, studio enhancement, and short impacts. The synthetic labels must not be presented as validation on real HVAC, traffic, or room recordings. Results in `artifacts/instructions/`: most specific instructions do not consistently improve noise or voice preservation on this difficult short fixture. Filler-word removal and pause shortening remain unsupported, with no demonstrated native or complementary content-editing implementation. Generic enhancement cannot be advertised as universally reliable.

Optional original-phase masking is explicitly complementary to AuK. On the difficult five-second clip, strength 0.8 improves speaker cosine to 0.865 and reduces known-silence noise by 13.1 dB, but WER remains 30%. It is not enabled by default.

Official RNNoise was obtained at revision `70f1d256acd4b34a572f999a05c87bf00b67730d`, with the trained model hash pinned by upstream (`0a8755...e8b37`). The complete source/model hashes are in `scripts/rnnoise.lock.json`. Autotools are absent; a small CMake build mirrors the upstream library source set and SSE4.1/AVX2 runtime-dispatch flags, avoiding system package installation. The original architecture and distributed trained weights are unchanged. The library and BSD license install into `.local/rnnoise`, with binary provenance checks.

`auk-local denoise` is a separate CPU RNNoise operation, with `native_auk=false` and `instruction_guided=false`; it is never selected as an AuK fallback. The pinned algorithm has 20 ms delay, compensated with flushing and cropping; real speech cross-correlation has zero residual sample lag. Full-strength RNNoise worsens the difficult fixture's speaker and ASR scores despite improving STOI. A conservative original/denoised mix is being validated: 70% denoised on five seconds keeps input WER at 10%, improves speaker cosine from 0.849 to 0.862, and reduces known-silence noise by 10.5 dB. Its 15-second evaluation is pending. This remains an optional alternative, not a native AuK quality claim.

## More trained NPU computation

The original first generator audio-stream SwiGLU FFN (14,155,776 trained weight elements; real input [1,500,1536]) converts and executes completely on NPU. Relative L2 0.000341 versus original PyTorch, five repeated finite executions, about 14.2–15.2 ms warm, compilation 0.80 s. A separate NPU-linear/CPU-FP32-SwiGLU partition also passes (0.000312) but takes about 27–34 ms. These timings were measured alongside other system work. The complete FFN is the better candidate; no CPU fallback or removed layers were used. This does not establish complete generator or audio equivalence.

An experimental factory maps all 40 original SwiGLU FFNs to NPU while preserving original CPU projections, attention, normalization, and sampling. Pointwise FFNs permit exact row padding to static buckets, trimming before attention; a unit test verifies the padding equivalence. Original CPU FFN weights are released after compiling FP16-derived graphs; compiled input buffers and a bounded model cache are reused. This factory is not exposed as a supported CLI component until full-generator and audio gates pass. Its hardware validation is queued after the long recording tests.

## Trained architecture and placement inventory

Stored element counts include checkpoint buffers and weight-normalization representations; they are not independent-parameter counts. Source inventory is `artifacts/model-metadata/parameter-summary.json`.

| Component | Actual five-second tensors | Source storage | Selected execution / constraints |
|---|---|---|---|
| Resampling, log-mel, tokenization | 16/24 kHz waveform; 128 mel bins, 500 active 10 ms frames | No trained weights | CPU preprocessing; original math and fixed sample accounting |
| Qwen audio tower | active features -> 125 audio tokens of width 2048 | 637.7M BF16 elements, 1.275 GB | Vulkan Q8; original CPU BF16 reference; 32 layers, width 1280, 20 heads |
| Qwen language backbone | multimodal tokens -> 37 hidden states, width 2048 | 3.086B BF16 elements, 6.172 GB | Vulkan Q8; CPU BF16 reference; 36 layers, 16 heads, FF width 11008 |
| Learned layer fusion | 36 per-layer-normalized hidden states -> [1,S,2048], S=168 on the long-instruction fixture | 36 weights and one scale inside Flash checkpoint | Same trained fusion in CPU reference and Vulkan; complete-tensor BF16/F32 discrepancy measured |
| VAE encoder | [1,1,120000] -> [1,128,250] posterior statistics -> normalized [1,250,64] | 32.31M stored F32 elements, 129.25 MB | Early GPU FP32, final NPU stages FP16; full NPU FP16 accuracy rejected |
| Flow generator | target/ref each [1,250,64]; audio stream [1,500,1536], text [1,S,1536], joint [1,S+500,1536] | Flash checkpoint 1.531B stored F32 elements, 6.122 GB | Ten double-stream plus twenty single-stream blocks; four fixed Euler steps, no CFG; default Vulkan Q8, F16 optional, GPU FP32 reference partitions |
| VAE decoder / vocal reconstruction | normalized [1,250,64] -> [1,64,250] -> [1,1,120000] | Remaining VAE trained decoder and filter buffers; complete VAE 159.3M F32 elements, 637.2 MB | Vulkan, same-latent error 0.001212 vs original CPU; no separate Qwen Talker/vocoder participates |
| Long-file orchestration | five-second padded windows, 0.5-second overlap, original rate and sample count restored | No trained weights | Sequential persistent sessions, checksum recovery, normalized overlap-add |

Qwen visual, Talker, and token-to-wave networks in the original package are unused by AuK's actual inference route. They are excluded from the converted active Qwen bundle, preserving every active trained layer. The published Q8 combination is 6.0822 GiB of weights; F16 generator raises that to 7.4063 GiB before runtime allocations. NPU unbounded dynamic graphs fail in the capability suite, so trained NPU paths use static padded tensors. Full-generator FP16 OpenVINO execution and trained INT4 encoder compression failed accuracy/finite-output gates and remain disabled. The most precise verified accelerated generator remains the OpenVINO FP32 partition; the compact Vulkan path is the best measured short-fixture speed/memory tradeoff.

## Fifteen-minute qualification and trained NPU generator partition

The compact hybrid completed all 200 chunks of a 900-second recording in 2431 seconds (2.70 times the recording duration). Output length, original sample rate and finiteness passed. Peak system memory pressure was 16.53 GiB, and swap occupancy grew by 0.87 GiB. Full-recording ASR WER improved from 19.68% to 11.49%, speaker cosine from 0.9248 to 0.9354, and STOI from 0.9385 to 0.9524. This fixture repeats some original utterances. A 30-minute execution test has started, with timestamped ASR samples planned for its beginning, middle and end.

The current-default 15-second cancellation test returned exit 130 and resumed successfully. The first completed chunk retained its original checksum and timestamp. Completed output reuse took 5.73 seconds including process overhead.

All 40 trained generator FFNs executed on Intel NPU inside the original PyTorch generator forward. Four repeated outputs passed, with relative L2 0.000296 against the original fixture and the last two forwards taking 4.06 and 4.31 seconds. The experimental assignment is `--gpu-backend openvino --quality reference --component generator=NPU`. It assigns trained FFNs to NPU and explicitly keeps the rest of the generator on CPU. End-to-end validation of this assignment is running. The Vulkan hybrid remains the default.

The optional RNNoise command defaults to a 40% denoised mix. At that setting the five- and fifteen-second fixtures retained their input ASR word error rates and showed about 4.4 dB noise reduction in known silent regions. Stronger suppression reduced speaker similarity on the fifteen-second fixture.

The explicit NPU FFN CLI edit completed on the matched five-second fixture. It preserved all 80,000 samples at 16 kHz. Its waveform relative L2 was 0.00389 against the seeded CPU output, passing the 0.02 gate. Application time was 59.82 seconds versus 96.79 seconds in the earlier CPU run. This comparison was measured on a working laptop. See `artifacts/npu-ffn-edit-parity.json`.
