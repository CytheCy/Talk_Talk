#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ ! -x .venv-detection/bin/python ]] || ! .venv-detection/bin/python -m pip --version >/dev/null; then
    python3.12 -m venv .venv-detection
fi
.venv-detection/bin/python -m pip install --disable-pip-version-check -r requirements.detection.lock.txt
.venv-detection/bin/python -m auk_local.detection_worker install
