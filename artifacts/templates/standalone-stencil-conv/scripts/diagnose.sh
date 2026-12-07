#!/usr/bin/env bash
# Diagnostic output: device and environment JSON. Not part of timing.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MACA_VISIBLE_DEVICES="${MACA_VISIBLE_DEVICES:-0}"
KDA="${KDA_PATH:?Set KDA_PATH to the KDA checkout}"

echo "{"
echo "  \"device_visibility\": {"
echo "    \"CUDA_VISIBLE_DEVICES\": \"${CUDA_VISIBLE_DEVICES}\","
echo "    \"MACA_VISIBLE_DEVICES\": \"${MACA_VISIBLE_DEVICES}\""
echo "  },"
echo "  \"environment\": {"
echo "    \"MACA_PATH\": \"${MACA_PATH:-}\","
echo "    \"CUCC_PATH\": \"${CUCC_PATH:-}\","
echo "    \"CUDA_PATH\": \"${CUDA_PATH:-}\""
echo "  },"
echo "  \"probe\": $(python3 -c 'import json,os; p="runs/run_000/environment.json"; print(json.dumps(json.load(open(p)).get("selected_device",{})) if os.path.isfile(p) else "null")'),"
echo "  \"mx_smi_devices\": $(mx-smi -L 2>/dev/null | python3 -c 'import json,sys; print(json.dumps([l.strip() for l in sys.stdin if l.strip()]))'),"
echo "  \"clock\": $(python3 "$KDA/scripts/kda.py" clock 2>/dev/null || echo null)"
echo "}"
