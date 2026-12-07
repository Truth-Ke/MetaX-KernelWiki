#!/usr/bin/env bash
# Diagnose: print device and environment JSON. Read-only.
set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export MACA_VISIBLE_DEVICES=${MACA_VISIBLE_DEVICES:-0}
KDA=${KDA_PATH:?Set KDA_PATH to the KDA checkout}

echo "== visibility =="
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES MACA_VISIBLE_DEVICES=$MACA_VISIBLE_DEVICES"

echo "== probe selected_device =="
if [ -f runs/run_000/environment.json ]; then
  python3 - <<'PY'
import json
d = json.load(open("runs/run_000/environment.json"))
print(json.dumps({"chip": d.get("chip"), "sdk_version": d.get("sdk_version"),
                  "compiler_version": d.get("compiler_version"),
                  "selected_device": d.get("selected_device")}, indent=2))
PY
fi

echo "== xcore clock =="
python3 "$KDA/scripts/kda.py" clock --platform metax 2>&1 | head -60

echo "== runner device properties =="
RUNNER=""
for f in runs/run_001/build/runner runs/run_002/build/runner build/runner; do
  [ -x "$f" ] && RUNNER="$f" && break
done
if [ -n "$RUNNER" ]; then
  echo "runner=$RUNNER"
  "$RUNNER" props
else
  echo "no runner binary yet (build a run first)"
fi
