#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
scripts/setup_sources.sh
scripts/setup_python.sh
python3 scripts/setup_hardware.py npu
python3 scripts/setup_hardware.py gpu
.venv/bin/python scripts/download_models.py
for auk_device in CPU GPU NPU; do
    scripts/with-hardware.sh .venv/bin/python scripts/probe_runtime.py --device "$auk_device"
done
scripts/with-hardware.sh .venv/bin/python scripts/bootstrap_reference.py
scripts/with-hardware.sh .venv/bin/python scripts/convert_vae_encoder.py --device GPU
scripts/with-hardware.sh .venv/bin/python scripts/partition_encoder.py
scripts/with-hardware.sh .venv/bin/python scripts/test_encoder_placement.py
scripts/with-hardware.sh .venv/bin/python scripts/convert_generator_dynamic.py
scripts/with-hardware.sh .venv/bin/python scripts/lift_generator_convolution.py --source dynamic-step.xml --output dynamic-conv2d.xml
scripts/with-hardware.sh .venv/bin/python scripts/check_generator.py --device GPU --model dynamic-conv2d.xml
.venv/bin/python -m unittest discover -s tests
