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
