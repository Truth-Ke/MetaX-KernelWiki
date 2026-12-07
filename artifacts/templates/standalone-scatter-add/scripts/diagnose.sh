#!/usr/bin/env bash
# diagnose.sh: print device/environment JSON (probe snapshot + clock).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
KDA="${KDA_PATH:?Set KDA_PATH to the KDA checkout}"
: "${CUDA_VISIBLE_DEVICES:=6}"; export CUDA_VISIBLE_DEVICES
: "${MACA_VISIBLE_DEVICES:=6}"; export MACA_VISIBLE_DEVICES

echo "--- device/environment snapshot ---"
if [ -f runs/run_000/environment.json ]; then
  cat runs/run_000/environment.json
else
  python3 "$KDA/scripts/kda.py" probe --platform metax \
    --output /tmp/kda_probe_$$.json && cat /tmp/kda_probe_$$.json
fi
echo "--- current clock ---"
python3 "$KDA/scripts/kda.py" clock || true
if [ -x runs/run_001/build/runner ]; then
  echo "--- runner device info ---"
  runs/run_001/build/runner info || true
fi
