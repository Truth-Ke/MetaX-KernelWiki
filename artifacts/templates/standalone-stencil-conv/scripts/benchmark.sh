#!/usr/bin/env bash
# Benchmark stage: one shared burst per workload, ABBA windows, XCORE clock
# before/after each workload, A/A noise; writes benchmark.json and
# benchmark.csv (formal runs only).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/.." && pwd)"
cd "$root"

source "$here/kda_guard.sh"
run_id="${1:?usage: benchmark.sh <run_id>}"
require_kda_stage benchmark "$run_id" benchmark_log

case "$run_id" in
  run_dev*)
    mkdir -p "runs/$run_id/benchmark_log"
    ;;
  *)
    if [ ! -f "runs/$run_id/validate/artifacts.json" ] || \
       [ ! -f "runs/$run_id/validate/command.json" ]; then
      echo "missing validate stage evidence under runs/$run_id/validate" >&2
      exit 6
    fi
    python3 - "$run_id" <<'PY'
import json, sys
run_id = sys.argv[1]
with open(f"runs/{run_id}/validate/command.json") as h:
    cmd = json.load(h)
if cmd.get("exit_code") != 0:
    raise SystemExit(f"validate stage exit_code={cmd.get('exit_code')}")
PY
    ;;
esac

runner="runs/$run_id/build/runner"
corr="runs/$run_id/correctness.json"
if [ ! -x "$runner" ]; then
  echo "missing measured runner: $runner" >&2
  exit 6
fi
if [ ! -s "$corr" ]; then
  echo "missing $corr" >&2
  exit 6
fi
python3 - "$run_id" <<'PY'
import json, sys
run_id = sys.argv[1]
with open(f"runs/{run_id}/correctness.json") as h:
    doc = json.load(h)
if not doc.get("pass"):
    raise SystemExit("correctness.json pass is not true")
with open(f"runs/{run_id}/build/binary.sha256") as h:
    build_binary = h.read().strip()
corr_binary = str(doc.get("binary_sha256", "")).removeprefix("sha256:")
if corr_binary != build_binary.removeprefix("sha256:"):
    raise SystemExit(f"stale binary: correctness names {corr_binary}, "
                     f"build has {build_binary}")
PY

# Device visibility is part of the task contract (physical GPU 5; the probe
# records the resolved pci_bus_id).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MACA_VISIBLE_DEVICES="${MACA_VISIBLE_DEVICES:-0}"
export KDA="${KDA_PATH:?Set KDA_PATH to the KDA checkout}"
if [ ! -f "$KDA/scripts/kda.py" ]; then
  echo "KDA not found at $KDA" >&2
  exit 3
fi

candidate_id="$(awk '{print $1}' "runs/$run_id/candidate.txt")"
log_dir="runs/$run_id/benchmark_log"

# name N C H W K
SPECS=(
  "main 8 64 128 128 64"
  "guard_n1c3 1 3 224 224 16"
  "guard_hw37 2 32 37 37 32"
  "guard_hw7 4 16 7 7 16"
  "guard_k128 2 128 56 56 128"
)

for spec in "${SPECS[@]}"; do
  read -r name n c h w k <<< "$spec"
  # Optional pre-warm idle sample (evidence only; not the timed-region value).
  python3 "$KDA/scripts/kda.py" clock --output "$log_dir/clock_${name}_prewarm.json" \
    > /dev/null 2>&1 || true
  echo "== bench $name ($n,$c,$h,$w,$k)"
  "$runner" bench "$name" "$n" "$c" "$h" "$w" "$k" \
    2500 4.0 6 "$KDA" "$log_dir" "$log_dir/bench_${name}.json"
done

python3 "$here/benchmark_impl.py" "$run_id" "$candidate_id" "simt-reference"
