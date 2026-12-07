#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
maca=${MACA_PATH:-/opt/maca}
cucc=${CUCC:-$maca/tools/cu-bridge/bin/cucc}
"$cucc" --maca-path="$maca" -O3 -std=c++17 -shared -fPIC kernels.cu -lmcruntime -o "${1:?pass a library output path}"
