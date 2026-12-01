# Local AuK on Intel hardware

Local Intel NPU and integrated GPU inference are repaired without changing system libraries. A real five-second AuK-Flash edit and a trained VAE encoder split across GPU and NPU have executed. This is a development implementation; audio quality and long-recording editing are not yet validated. See [development evidence](docs/development.md) and [Stage 1](docs/stage-1-feasibility.md).

```bash
scripts/setup_sources.sh
scripts/setup_python.sh
python3 scripts/setup_hardware.py npu
python3 scripts/setup_hardware.py gpu
.venv/bin/python scripts/download_models.py
./auk-local diagnose
./auk-local edit --input recording.wav --instruction "Remove background noise" --output cleaned.wav --device hybrid
```

`cpu` keeps the original CPU reference. `gpu` accelerates the VAE encoder with GPU FP32. `hybrid` assigns early encoder stages to GPU FP32 and final encoder stages to NPU FP16. Qwen, generator and decoder currently execute on CPU in every profile. Requested accelerator failures are errors. Five-second encoder exports are required first; see the conversion and partition scripts. Resume interrupted processing with `--resume`. Progress and device assignments are JSON on stderr; the final result is JSON on stdout. Ctrl-C preserves completed chunks.

```bash
scripts/with-hardware.sh .venv/bin/python scripts/convert_vae_encoder.py --device GPU
scripts/with-hardware.sh .venv/bin/python scripts/partition_encoder.py
scripts/with-hardware.sh .venv/bin/python scripts/test_encoder_placement.py
scripts/with-hardware.sh .venv/bin/python scripts/capability_suite.py
.venv/bin/python -m unittest discover -s tests
```

Original checkpoints and source revisions are pinned. Downloads and runtimes stay inside this project. Models need about 18.3 GiB disk; compilation artifacts and environments need additional space. NPU, GPU and CPU share system RAM; retain memory monitoring for large exports.
