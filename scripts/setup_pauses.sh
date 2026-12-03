#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python3.12 -m venv .venv-pauses
.venv-pauses/bin/python -m pip install -r requirements.pauses.lock.txt
.venv-pauses/bin/python -m auk_local.pause_worker install
