# Local AuK on Intel hardware

Local Intel NPU and integrated GPU inference are repaired without changing system libraries. A real five-second AuK-Flash edit runs with the complete trained generator on GPU and the VAE encoder split across GPU and NPU. Its output matches a seeded CPU reference to relative waveform L2 0.00046. This is a development implementation; audio quality and long-recording editing are not yet validated. See [development evidence](docs/development.md) and [Stage 1](docs/stage-1-feasibility.md).

```bash
scripts/setup_all.sh
./auk-local diagnose
./auk-local edit --input recording.wav --instruction "Remove background noise" --output cleaned.wav --device hybrid
```

`cpu` keeps the original CPU reference. Configuration persists in `config/default.json`; select another file with `--config PATH` before the subcommand. `--component vae_encoder=GPU --component generator=CPU` overrides verified placements. Unverified assignments fail explicitly. `gpu` accelerates the generator and VAE encoder with GPU FP32. `hybrid` assigns early encoder stages to GPU FP32 and final encoder stages to NPU FP16. Qwen and the decoder execute on CPU. The complete generator executes on GPU in accelerated profiles. Requested accelerator failures are errors. `setup_all.sh` creates the trained encoder and generator exports. Resume interrupted processing with `--resume`. Progress and device assignments are JSON on stderr; the final result is JSON on stdout. Ctrl-C preserves completed chunks.

```bash
scripts/with-hardware.sh .venv/bin/python scripts/convert_vae_encoder.py --device GPU
scripts/with-hardware.sh .venv/bin/python scripts/partition_encoder.py
scripts/with-hardware.sh .venv/bin/python scripts/test_encoder_placement.py
scripts/with-hardware.sh .venv/bin/python scripts/capability_suite.py
.venv/bin/python -m unittest discover -s tests
```

Original checkpoints and source revisions are pinned. Downloads and runtimes stay inside this project. Models need about 18.3 GiB disk. Original and transformed full-generator IRs each need about 5.8 GiB; experiments currently retain several variants. NPU, GPU and CPU share system RAM. The launcher serializes hardware jobs to avoid overlapping full-model allocations. Retain memory monitoring for large exports. Cold-start compilation currently masks speed improvements; complete warm placement comparisons remain in progress.

The `npu-prioritized` profile moves one additional validated encoder residual stage onto NPU. `balanced` aliases the current hybrid placement. `gpu-prioritized` aliases GPU placement. `lowest-memory` currently uses the CPU path with mapped weights; a cross-profile total-memory optimum is not established. Only FP32 generator execution is accepted; FP16 experiments produced nonfinite output. `benchmark` runs synthetic operator checks and is explicitly separate from AuK quality evaluation.
