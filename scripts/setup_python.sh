#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python3.12 -m venv .venv
.venv/bin/python -m pip install 'torch==2.7.1+cpu' 'torchaudio==2.7.1+cpu' 'torchvision==0.22.1+cpu' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.lock.txt
if ! command -v cmake >/dev/null; then
    .venv/bin/python -m pip install 'cmake==3.31.10'
fi
.venv/bin/python -m pip install --no-deps -e upstream/AuK

ln -sfn "$PWD/auk-local" .venv/bin/auk-local
