#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p build

maca_path=${MACA_PATH:-/opt/maca}
mxcc=${MXCC:-$(command -v mxcc || true)}
mxcc=${mxcc:-$maca_path/mxgpu_llvm/bin/mxcc}
"$mxcc" -x maca -std=c++17 -O2 -Wno-macro-redefined -I"$maca_path/include" \
  src/dense_gemm.cu -o build/dense_gemm \
  --maca-path="$maca_path" -lmcruntime
