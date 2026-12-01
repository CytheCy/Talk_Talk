#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p upstream
if [[ ! -d upstream/AuK/.git ]]; then
    git clone --no-checkout https://github.com/Tencent-Hunyuan/AuK.git upstream/AuK
    git -C upstream/AuK checkout 1f3eb5320b82682468eb7c4b3fd6e625075bc1c6
fi
if [[ ! -d upstream/audio.cpp/.git ]]; then
    git clone --no-checkout https://github.com/0xShug0/audio.cpp.git upstream/audio.cpp
    git -C upstream/audio.cpp checkout 80b1a58248144d4ecb675452690be6e0d46df1a5
    git -C upstream/audio.cpp submodule update --init --recursive
fi
[[ $(git -C upstream/AuK rev-parse HEAD) == 1f3eb5320b82682468eb7c4b3fd6e625075bc1c6 ]] || { echo 'AuK revision mismatch; use the pinned checkout' >&2; exit 1; }
[[ $(git -C upstream/audio.cpp rev-parse HEAD) == 80b1a58248144d4ecb675452690be6e0d46df1a5 ]] || { echo 'audio.cpp revision mismatch; use the pinned checkout' >&2; exit 1; }
