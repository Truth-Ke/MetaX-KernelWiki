#!/usr/bin/env bash
# diagnose.sh: print device and environment JSON (probe, clock, runner info).
set -euo pipefail
cd "$(dirname "$0")/.."

export MACA_PATH="${MACA_PATH:-/opt/maca}"
export CUCC_PATH="${CUCC_PATH:-/opt/maca/tools/cu-bridge}"
export CUDA_PATH="${CUDA_PATH:-/opt/maca/tools/cu-bridge}"

KDA=${KDA_PATH:?Set KDA_PATH to the KDA checkout}
CLOCK_JSON=$(mktemp)
python3 "$KDA/scripts/kda.py" clock --platform metax --output "$CLOCK_JSON" \
  >/dev/null 2>&1 || true

RUNNER=""
for candidate in $(ls -1d runs/*/build/runner 2>/dev/null | LC_ALL=C sort -r); do
  RUNNER=$candidate
  break
done

python3 - "$CLOCK_JSON" "$RUNNER" <<'PY'
import json
import os
import subprocess
import sys

clock_path, runner = sys.argv[1], sys.argv[2]
payload = {
    "cwd": os.getcwd(),
    "environment": {key: os.environ.get(key) for key in (
        "MACA_PATH", "CUCC_PATH", "CUDA_PATH", "CUDA_VISIBLE_DEVICES",
        "MACA_VISIBLE_DEVICES")},
}
probe_path = "runs/run_000/environment.json"
if os.path.exists(probe_path):
    with open(probe_path) as handle:
        payload["probe"] = json.load(handle)
if os.path.exists(clock_path):
    with open(clock_path) as handle:
        payload["clock"] = json.load(handle)
if runner and os.path.exists(runner):
    payload["runner"] = runner
    out = subprocess.run([runner, "info"], capture_output=True, text=True)
    if out.returncode == 0:
        payload["runner_info"] = json.loads(out.stdout)
    else:
        payload["runner_info"] = {"error": out.stderr.strip()}
print(json.dumps(payload, indent=2))
PY

rm -f "$CLOCK_JSON"
