#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
scripts/setup_sources.sh
scripts/setup_python.sh
if ! compgen -G '/dev/accel/accel*' >/dev/null; then
    echo 'No Intel NPU device found; preparing CPU reference Noise Removal.'
    .venv/bin/python scripts/download_models.py
    .venv/bin/python -m auk_local verify-models --format original
    echo 'CPU reference setup complete. Select CPU reference in Noise Removal.'
    exit 0
fi
python3 scripts/setup_hardware.py npu
python3 scripts/setup_hardware.py gpu
.venv/bin/python scripts/download_models.py
.venv/bin/python scripts/download_gguf.py --quality balanced
.venv/bin/python -m auk_local verify-models --format all --quality balanced
.venv/bin/python scripts/setup_vulkan.py
for auk_device in CPU GPU NPU; do
    scripts/with-hardware.sh .venv/bin/python scripts/probe_runtime.py --device "$auk_device"
done
scripts/with-hardware.sh .venv/bin/python scripts/bootstrap_reference.py
scripts/with-hardware.sh .venv/bin/python scripts/convert_vae_encoder.py --device GPU
scripts/with-hardware.sh .venv/bin/python scripts/partition_encoder.py
scripts/with-hardware.sh .venv/bin/python scripts/test_encoder_placement.py
scripts/with-hardware.sh .venv/bin/python scripts/export_generator_blocks.py
scripts/with-hardware.sh .venv/bin/python scripts/validate_generator_blocks.py
.venv/bin/python -m unittest discover -s tests
