#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python3.12 -m venv .venv-detection
.venv-detection/bin/python -m pip install -r requirements.detection.lock.txt
.venv-detection/bin/python -m auk_local.detection_worker install
