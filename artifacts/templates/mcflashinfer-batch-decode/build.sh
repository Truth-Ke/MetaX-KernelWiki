#!/usr/bin/env bash
# Build the standalone McFlashInfer paged batch-decode template.
#
# Compile flags are copied from the JIT cache build.ninja for the fixed config
#   batch_decode_with_kv_cache_dtype_q_bf16_dtype_kv_bf16_dtype_o_bf16_dtype_
#   idx_i32_head_dim_qk_128_head_dim_vo_128_posenc_0_use_swa_False_use_logits_cap_False
# with the include roots repointed from the installed flashinfer/data tree to
# the pinned McFlashInfer source checkout. Device code is compiled by cucc;
# the final shared object is linked by c++ with torch + MACA runtime libs.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/src"
BUILD="$HERE/build"
NAME="${NAME:-mcflashinfer_batch_decode_template}"

MACA_PATH="${MACA_PATH:-/opt/maca}"
CUCC="${CUCC:-$MACA_PATH/tools/cu-bridge/bin/cucc}"
MCFLASHINFER_SRC="${MCFLASHINFER_SRC:-/mnt2/kezengxiang/inference/kerenl/McFlashInfer}"
PYTHON="${PYTHON:-/opt/conda/bin/python}"
TORCH_DIR="$("$PYTHON" -c 'import os, torch; print(os.path.dirname(torch.__file__))')"
TORCH_INC="$TORCH_DIR/include"
TORCH_API_INC="$TORCH_INC/torch/csrc/api/include"
PY_INC="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
ABI="$("$PYTHON" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"

for header in \
    "$MCFLASHINFER_SRC/include/flashinfer/attention/decode.cuh" \
    "$MCFLASHINFER_SRC/csrc/pytorch_extension_utils.h" \
    "$MCFLASHINFER_SRC/csrc/pytorch_conversion_utils.h"; do
  if [[ ! -f "$header" ]]; then
    echo "missing pinned source header: $header" >&2
    exit 2
  fi
done

mkdir -p "$BUILD"

COMMON_DEFS=(
  -DTORCH_EXTENSION_NAME="$NAME"
  -DTORCH_API_INCLUDE_EXTENSION_H
  -DPy_LIMITED_API=0x03090000
  -D_GLIBCXX_USE_CXX11_ABI="$ABI"
)
INCLUDES=(
  -isystem "$PY_INC"
  -isystem "$TORCH_INC"
  -isystem "$TORCH_API_INC"
  -isystem "$MACA_PATH/include"
  -isystem "$MCFLASHINFER_SRC/include"
  -isystem "$MCFLASHINFER_SRC/csrc"
)
CXX_FLAGS=(
  -fPIC -O3 -std=c++17 -Wno-switch-bool -fno-strict-aliasing
)
CUDA_FLAGS=(
  --compiler-options=-fPIC
  --expt-relaxed-constexpr
  -gencode=arch=compute_80,code=compute_80
  -gencode=arch=compute_80,code=sm_80
  -O3
  -std=c++17
  --threads=4
  -use_fast_math
  -DUSE_MACA
  -DFLASHINFER_ENABLE_F16
  -DFLASHINFER_ENABLE_BF16
  -D__FAST_HALF_CVT__
  -Xclang
  -menable-no-nans
  -mllvm
  -metaxgpu-disable-bsm-offset=0
  -fno-strict-aliasing
  -DNDEBUG
)

compile_cuda() {
  local src="$1" obj="$2"
  echo "cucc $src"
  "$CUCC" --generate-dependencies-with-compile --dependency-output "$obj.d" \
    "${COMMON_DEFS[@]}" "${INCLUDES[@]}" "${CUDA_FLAGS[@]}" \
    -c "$src" -o "$obj"
}

compile_cuda "$SRC/batch_decode_kernel.cu" "$BUILD/batch_decode_kernel.o"
compile_cuda "$SRC/batch_decode.cu" "$BUILD/batch_decode.o"
compile_cuda "$SRC/batch_decode_jit_pybind.cu" "$BUILD/batch_decode_jit_pybind.o"

echo "c++ link $BUILD/$NAME.so"
c++ -shared \
  "$BUILD/batch_decode_kernel.o" \
  "$BUILD/batch_decode.o" \
  "$BUILD/batch_decode_jit_pybind.o" \
  -L"$TORCH_DIR/lib" -lc10 -lc10_cuda -ltorch_cpu -ltorch_cuda -ltorch \
  -L"$MACA_PATH/lib" -lmccompiler -lmcruntime \
  -Wl,-rpath,"$TORCH_DIR/lib" \
  -Wl,-rpath,"$MACA_PATH/lib" \
  -o "$BUILD/$NAME.so"

echo "built $BUILD/$NAME.so"
