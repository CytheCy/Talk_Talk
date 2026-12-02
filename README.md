# Local AuK on Intel hardware

AuK-Flash edits audio locally on this Intel Meteor Lake laptop, with a trained VAE encoder split across the integrated GPU and NPU and Qwen, the four-step generator, and decoder on Vulkan. The default uses validated Q8 GGUF weights. The original PyTorch CPU reference and OpenVINO FP32 generator remain available. System libraries are unchanged.

```bash
scripts/setup_all.sh
./auk-local diagnose
./auk-local verify-models
./auk-local edit --input recording.wav --instruction "Remove background noise" --output cleaned.wav --device hybrid
```

Setup downloads pinned original and GGUF checkpoints, verifies release hashes, installs project-local Intel runtimes, builds the patched Vulkan engine, and exports trained OpenVINO graphs. It requires Python 3.12, the existing host drivers, and access to the render and accelerator devices. See [development evidence](docs/development.md) and [Stage 1](docs/stage-1-feasibility.md). This remains a development application; subjective audio acceptance is outstanding.

A repaired Vulkan graph rewrite restores the correct four-step timestep schedule. On the English 15-second demonstration, speaker cosine is 0.970 and normalized recognized words are unchanged. Held-out controlled-noise recordings complete through one minute: the 30-second output has zero ASR errors against its human transcript, improved STOI/ESTOI, and about 20 dB lower known-silence noise. A difficult five-second fixture has the same speech errors in the CPU reference and accelerated implementation. These results establish measured behavior on fixtures; they do not guarantee word or identity preservation on every recording. The compact hybrid also completed and was evaluated on a 15-minute fixture. See the development report for timing, memory and quality results.

```bash
./auk-local edit --input recording.wav --instruction "Remove background noise" --output reference.wav --device cpu
./auk-local edit --input recording.wav --instruction "Remove background noise" --output fp32.wav --gpu-backend openvino --quality reference
./auk-local edit --input recording.wav --instruction "Remove background noise" --output f16.wav --quality balanced
./auk-local edit --input recording.wav --instruction "Remove background noise" --output cleaned.wav --resume
./auk-local benchmark-audio --input recording.wav --devices cpu gpu hybrid --output-dir artifacts/my-benchmark
```

`gpu` uses GPU encoding. `hybrid` and `balanced` split the encoder across GPU and NPU. `npu-prioritized` moves one additional validated encoder stage to NPU. `lowest-memory` uses the mapped CPU reference. Profiles set component defaults; `--component vae_encoder=GPU` overrides one placement. Unverified assignments fail. For CPU generator or decoder assignments, select `--gpu-backend openvino`. Actual component devices, timings, progress, estimated remaining time, and cancellation errors are reported explicitly. Ctrl-C retains checksum-protected chunks; `--resume` reuses valid completed work. Output keeps the original sample rate and exact sample count. Configuration persists in `config/default.json`; select another file with `--config PATH` before the command.

`compact` uses Q8 generator/Qwen weights; Vulkan `balanced` uses an F16 generator with Q8 Qwen. On a matched 15-second fixture, compact took 60 seconds versus 75 for F16 and reduced measured system memory pressure by about 2 GiB. Linux file cache, shared GPU allocations, process RSS, and swap are distinct; retain whole-system telemetry when benchmarking. Accelerator jobs are serialized to control shared-memory pressure. `benchmark` measures synthetic operator capabilities, while `benchmark-audio` executes trained AuK. Quality evaluation is separate from timing.

Optional `--postprocess original-phase --suppression-strength 0.8` applies a classical spectral suppression mask derived from AuK output to the original audio phase. It is complementary processing, with separate metadata. On one difficult fixture it improved speaker similarity while reducing noise, but did not fix the recognized-word errors. It is opt-in. Filler-word removal, pause shortening, generic studio quality, and artifact-free podcast editing are not accepted capabilities.

The reusable Python API exposes progress dictionaries and cooperative cancellation:

```python
from threading import Event
from auk_local.editor import EditOptions, edit_file

cancel = Event()
report = edit_file("recording.wav", "Remove background noise", "cleaned.wav",
                   EditOptions(device="hybrid"), progress=print, cancel=cancel)
```

Run API consumers under `scripts/with-hardware.sh .venv/bin/python your_script.py` to select the local Intel libraries. Neural inference never silently falls back to another processor. Native build hashes prevent using an outdated binary after changing the source patch.

```bash
.venv/bin/python -m unittest discover -s tests
scripts/with-hardware.sh .venv/bin/python scripts/capability_suite.py
.venv/bin/python scripts/build_flow_probe.py --probe broadcast
scripts/with-hardware.sh .venv/bin/python scripts/test_vulkan_broadcast.py
```

For optional CPU noise suppression with RNNoise, install its pinned local library and use the separate `denoise` command.

```bash
.venv/bin/python scripts/setup_rnnoise.py
./auk-local denoise --input recording.wav --output suppressed.wav --strength 0.4
```

### Fedora KDE desktop app

Run `./auk-gui` to open the Qt editor. It uses Fedora's system Python with PySide6 and runs inference in the existing project environment. The window provides file pickers, WAV and FLAC output, editable instruction presets, device and precision selection, progress, cancellation, and chunk recovery. Run `scripts/install_desktop.sh` to add **AuK Audio Editor** to your desktop and personal application menu.
