#!/usr/bin/env bash
# Build the standalone mcoplib MoE-gate template.
#
# This uses the MACA cucc frontend and the same include roots as the library
# translation unit. It does not build the mcoplib package.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/src"
BUILD="$HERE/build"
NAME="mcoplib_moe_gate_template"
MACA_PATH="${MACA_PATH:-/opt/maca}"
CUCC="${CUCC:-$MACA_PATH/tools/cu-bridge/bin/cucc}"
TORCH_DIR="$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')"
TORCH_INC="$TORCH_DIR/include"
TORCH_API_INC="$TORCH_INC/torch/csrc/api/include"
PY_INC="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
ABI="$(python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"

mkdir -p "$BUILD"

COMMON_DEFS=(
  -DUSE_MACA
  -DTORCH_EXTENSION_NAME="$NAME"
  -DTORCH_API_INCLUDE_EXTENSION_H
)
INCLUDES=(
  -I"$SRC"
  -I"$MACA_PATH/include"
  -I"$TORCH_INC"
  -I"$TORCH_API_INC"
  -I"$PY_INC"
)

"$CUCC" -x maca -std=c++17 -O2 -fPIC \
  "${COMMON_DEFS[@]}" "${INCLUDES[@]}" \
  -c "$SRC/fused_moe_gate.cu" -o "$BUILD/fused_moe_gate.o"

c++ -std=c++17 -O2 -fPIC -D_GLIBCXX_USE_CXX11_ABI="$ABI" \
  "${COMMON_DEFS[@]}" "${INCLUDES[@]}" \
  -c "$SRC/pybind.cpp" -o "$BUILD/pybind.o"

c++ -shared -fPIC \
  "$BUILD/fused_moe_gate.o" "$BUILD/pybind.o" \
  -L"$TORCH_DIR/lib" -lc10 -lc10_cuda -ltorch_cpu -ltorch_cuda -ltorch -ltorch_python \
  -L"$MACA_PATH/lib" -lmcruntime \
  -Wl,-rpath,"$TORCH_DIR/lib" \
  -Wl,-rpath,"$MACA_PATH/lib" \
  -o "$BUILD/$NAME.so"

echo "built $BUILD/$NAME.so"
