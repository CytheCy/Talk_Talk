# Local AuK on Intel hardware

Local Intel NPU and integrated GPU inference are repaired without changing system libraries. A real five-second AuK-Flash edit runs with the 30 trained generator transformer blocks on GPU and the VAE encoder split across GPU and NPU. Its output matches a seeded CPU reference to relative waveform L2 0.00046. This is a development implementation; audio quality and long-recording editing are not yet validated. See [development evidence](docs/development.md) and [Stage 1](docs/stage-1-feasibility.md).

```bash
scripts/setup_all.sh
./auk-local diagnose
./auk-local edit --input recording.wav --instruction "Remove background noise" --output cleaned.wav --device hybrid
```

`cpu` keeps the original CPU reference. Configuration persists in `config/default.json`; select another file with `--config PATH` before the subcommand. `--component vae_encoder=GPU --component generator=CPU` overrides verified placements. Unverified assignments fail explicitly. `gpu` accelerates all generator transformer blocks and the VAE encoder with GPU FP32. `hybrid` assigns early encoder stages to GPU FP32 and final encoder stages to NPU FP16. Qwen and the decoder execute on CPU. All generator transformer blocks execute on GPU in accelerated profiles; generator embedding and orchestration use CPU. Requested accelerator failures are errors. `setup_all.sh` creates the trained encoder and generator exports. Resume interrupted processing with `--resume`. Progress and device assignments are JSON on stderr; the final result is JSON on stdout. Ctrl-C preserves completed chunks.

```bash
scripts/with-hardware.sh .venv/bin/python scripts/convert_vae_encoder.py --device GPU
scripts/with-hardware.sh .venv/bin/python scripts/partition_encoder.py
scripts/with-hardware.sh .venv/bin/python scripts/test_encoder_placement.py
scripts/with-hardware.sh .venv/bin/python scripts/capability_suite.py
.venv/bin/python -m unittest discover -s tests
```

Original checkpoints and source revisions are pinned. Downloads and runtimes stay inside this project. Models need about 18.3 GiB disk. Original and transformed full-generator IRs each need about 5.8 GiB; experiments currently retain several variants. NPU, GPU and CPU share system RAM. The launcher serializes hardware jobs to avoid overlapping full-model allocations. Retain memory monitoring for large exports. Cold-start compilation currently masks speed improvements; complete warm placement comparisons remain in progress.

The `npu-prioritized` profile moves one additional validated encoder residual stage onto NPU. `balanced` aliases the current hybrid placement. `gpu-prioritized` aliases GPU placement. `lowest-memory` currently uses the CPU path with mapped weights; a cross-profile total-memory optimum is not established. Only FP32 generator execution is accepted; FP16 experiments produced nonfinite output. `benchmark` runs synthetic operator checks and is explicitly separate from AuK quality evaluation.

A 15-second edit completed with exact duration and cancellation/recovery. Eight repeated trained generator executions passed. Subjective speech preservation and boundaries, recordings beyond 15 seconds, the full instruction suite, and production reliability remain unvalidated. See the development report for failed whole-graph and FP16 experiments; the default uses partitioned FP32 transformer blocks.

The faster Vulkan/NPU backend is experimental. It reduced a five-second run to about 17 seconds in one test, but showed a speaker-similarity regression despite preserving recognized words. It is not the default. To reproduce it explicitly:

```bash
.venv/bin/python scripts/download_gguf.py --quality balanced
.venv/bin/python scripts/setup_vulkan.py
./auk-local edit --input recording.wav --instruction "Remove background noise" --output experimental.wav --device hybrid --gpu-backend vulkan --quality balanced
```

`compact` uses Q8 generator/Qwen weights; Vulkan `balanced` uses an F16 generator with Q8 Qwen. The CPU reference and default OpenVINO FP32 profile remain available. Additional tensor handoffs in the project patch preserve explicit normalized latents and noise for backend comparisons. See the development report for measured quality limits.
