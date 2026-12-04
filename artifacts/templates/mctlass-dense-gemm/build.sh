#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p build

mxcc -x maca -std=c++17 -O2 -Wno-macro-redefined -I/opt/maca/include \
  src/dense_gemm.cu -o build/dense_gemm \
  --maca-path=/opt/maca -lmcruntime
