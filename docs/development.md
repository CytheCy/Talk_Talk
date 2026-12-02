# Local implementation development log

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
