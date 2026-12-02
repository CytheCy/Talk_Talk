#!/usr/bin/env bash
set -euo pipefail
auk_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export LD_LIBRARY_PATH="$auk_root/.local/npu/usr/lib/x86_64-linux-gnu:$auk_root/.local/gpu/usr/lib/x86_64-linux-gnu:$auk_root/.local/gpu/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OCL_ICD_VENDORS="$auk_root/.local/gpu/vendors"
# Shared RAM cannot safely host concurrent full-generator exports/inference jobs.
# Keep the lock in the supervising process; nested project commands inherit the marker.
mkdir -p "$auk_root/cache"
if [[ -z ${AUK_HARDWARE_LOCK_HELD:-} ]]; then
    exec 9>"${AUK_HARDWARE_LOCK_FILE:-$auk_root/cache/hardware.lock}"
    if ! flock -n 9; then
        echo 'Waiting for the active AuK hardware job' >&2
        trap 'exit 130' INT
        until flock -w 0.25 9; do :; done
        trap - INT
    fi
    export AUK_HARDWARE_LOCK_HELD=1
fi
exec "$@"
