#!/usr/bin/env bash
# Reproduce the device-selection probe on a C500 host.
set -euo pipefail

MACA="${MACA_PATH:-/opt/maca}"
CUCC="${CUCC_PATH:-$MACA/tools/cu-bridge}/bin/cucc"

"$CUCC" -x maca -std=c++17 -O2 -I"$MACA/include" probe_device.cu \
  -o probe_device --maca-path="$MACA" -lmcruntime

echo "# explicit mcSetDevice"
for d in 0 1 2 3; do ./probe_device "$d"; done

echo "# no mcSetDevice, CUDA-style visibility variables"
MACA_VISIBLE_DEVICES=1 ./probe_device
CUDA_VISIBLE_DEVICES=2 ./probe_device
MACA_VISIBLE_DEVICES=1 CUDA_VISIBLE_DEVICES=2 ./probe_device

echo "# explicit set overrides the visibility variables"
MACA_VISIBLE_DEVICES=1 CUDA_VISIBLE_DEVICES=2 ./probe_device 1
