#!/usr/bin/env bash
# benchmark.sh <run_id>: in-process ABBA benchmark of candidate vs baseline
# with one shared burst per workload, XCORE clock samples in the timed region,
# A/A noise, and the frozen gates. Requires the validate stage's evidence and a
# passing correctness.json that names the current binary.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
# shellcheck source=kda_guard.sh
source scripts/kda_guard.sh

RUN_ID="${1:?usage: benchmark.sh <run_id>}"
require_kda_stage benchmark "$RUN_ID" benchmark_log

: "${CUDA_VISIBLE_DEVICES:=6}"; export CUDA_VISIBLE_DEVICES
: "${MACA_VISIBLE_DEVICES:=6}"; export MACA_VISIBLE_DEVICES

KDA="${KDA_PATH:?Set KDA_PATH to the KDA checkout}"
RUN_DIR="runs/$RUN_ID"
LOG_DIR="$RUN_DIR/benchmark_log"
mkdir -p "$LOG_DIR"

DEV=0
case "$RUN_ID" in run_dev*) DEV=1 ;; esac
if [ "$DEV" = 0 ]; then
  [ -f "$RUN_DIR/validate/artifacts.json" ] || {
    echo "missing $RUN_DIR/validate/artifacts.json (validate stage evidence)" >&2
    exit 6; }
  [ -f "$RUN_DIR/validate/command.json" ] || {
    echo "missing $RUN_DIR/validate/command.json" >&2; exit 6; }
  python3 - "$RUN_DIR/validate/command.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
sys.exit(0 if d.get("exit_code") == 0 else 1)
PY
fi

[ -f "$RUN_DIR/correctness.json" ] || {
  echo "missing $RUN_DIR/correctness.json; run validate first" >&2; exit 2; }
[ -f "$RUN_DIR/build/binary.sha256" ] || {
  echo "missing build binary hash" >&2; exit 2; }
RUNNER="$RUN_DIR/build/runner"
[ -x "$RUNNER" ] || { echo "missing runner $RUNNER" >&2; exit 2; }
[ -f "$RUN_DIR/candidate.txt" ] || { echo "missing candidate.txt" >&2; exit 2; }
read -r CANDIDATE_ID VARIANT _ < "$RUN_DIR/candidate.txt"

python3 - "$RUN_DIR/correctness.json" "$RUN_DIR/build/binary.sha256" <<'PY'
import json, sys
corr = json.load(open(sys.argv[1]))
binary = open(sys.argv[2]).read().strip().removeprefix("sha256:")
if not corr.get("pass"):
    print("correctness.json does not pass; refusing to time", file=sys.stderr)
    sys.exit(1)
cbin = str(corr.get("binary_sha256", "")).removeprefix("sha256:")
if cbin != binary:
    print(f"correctness binary {cbin} != current build binary {binary}; "
          "rebuild requires a new validate run", file=sys.stderr)
    sys.exit(1)
PY

# Workload table for the bench runner (frozen shapes from task.yaml).
WL_FILE="$LOG_DIR/workloads.tsv"
cat > "$WL_FILE" <<'EOF'
main 65536 128 8192
guard_t1 1 128 8192
guard_dup 65536 64 1
guard_sparse 100000 32 100000
guard_d7 4096 7 37
EOF

PCI=$(python3 - <<'PY'
import json
env = json.load(open("runs/run_000/environment.json"))
print((env.get("selected_device") or {}).get("pci_bus_id", ""))
PY
)
[ -n "$PCI" ] || { echo "could not read physical pci_bus_id from probe" >&2; exit 2; }
echo "physical pci_bus_id=$PCI visible=$CUDA_VISIBLE_DEVICES"

CLOCK_PRE="$LOG_DIR/clock_pre.json"
CLOCK_POST="$LOG_DIR/clock_post.json"
python3 "$KDA/scripts/kda.py" clock --output "$CLOCK_PRE" >/dev/null 2>&1 || \
  echo "pre-benchmark kda.py clock unavailable (auxiliary)" >&2

RAW="$LOG_DIR/bench_raw.txt"
set +e
"$RUNNER" bench "$WL_FILE" "$RAW" "$PCI" 3.0 2.0 8 "$VARIANT"
BENCH_RC=$?
set -e
echo "runner bench exit=$BENCH_RC"

python3 "$KDA/scripts/kda.py" clock --output "$CLOCK_POST" >/dev/null 2>&1 || \
  echo "post-benchmark kda.py clock unavailable (auxiliary)" >&2

python3 scripts/make_benchmark_json.py \
  --run-id "$RUN_ID" \
  --raw "$RAW" \
  --out "$RUN_DIR/benchmark.json" \
  --environment runs/run_000/environment.json \
  --build-dir "$RUN_DIR/build" \
  --correctness "$RUN_DIR/correctness.json" \
  --candidate-file "$RUN_DIR/candidate.txt" \
  --csv benchmark.csv \
  --aa-threshold 3.0 \
  --window-floor 2.0 \
  --clock-pre "$CLOCK_PRE" \
  --clock-post "$CLOCK_POST"
JSON_RC=$?
if [ "$BENCH_RC" != 0 ]; then
  echo "benchmark runner failed (exit $BENCH_RC); evidence is not valid" >&2
  exit "$BENCH_RC"
fi
if [ "$JSON_RC" != 0 ]; then
  echo "benchmark evidence assembly failed" >&2
  exit "$JSON_RC"
fi

# Task-side self-check with the same contract checker the stage uses.
python3 "$KDA/scripts/kda.py" check-benchmark \
  --benchmark "$RUN_DIR/benchmark.json"
echo "benchmark complete: $RUN_DIR/benchmark.json"
