#!/usr/bin/env bash
set -euo pipefail
auk_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export LD_LIBRARY_PATH="$auk_root/.local/npu/usr/lib/x86_64-linux-gnu:$auk_root/.local/gpu/usr/lib/x86_64-linux-gnu:$auk_root/.local/gpu/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OCL_ICD_VENDORS="$auk_root/.local/gpu/vendors"
exec "$@"
