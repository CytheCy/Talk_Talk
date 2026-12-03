#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python3.12 -m venv .venv-transcription
.venv-transcription/bin/python -m pip install 'torch==2.9.1+cpu' --index-url https://download.pytorch.org/whl/cpu
.venv-transcription/bin/python -m pip install -r requirements.transcription.lock.txt
OMP_NUM_THREADS=4 .venv-transcription/bin/python -m auk_local.transcription_worker install "${1:-small}" "${2:-attention}"
