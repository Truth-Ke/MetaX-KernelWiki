#!/usr/bin/env bash
# benchmark.sh <run_id>: ABBA benchmark of the candidate arm against the
# in-process scalar simt-reference baseline, one shared burst per workload,
# XCORE clock sampled after warm-up/before the first window and again while
# warm after the last. Writes runs/<run_id>/benchmark.json and appends the
# formal rows to benchmark.csv.
set -euo pipefail

RUN_ID=${1:?usage: bash scripts/benchmark.sh <run_id>}
cd "$(dirname "$0")/.."

source scripts/kda_guard.sh
require_kda_stage benchmark "$RUN_ID" benchmark_log
kda_development_env

RUN_DIR="runs/$RUN_ID"
BUILD_DIR="$RUN_DIR/build"
VAL_DIR="$RUN_DIR/validate"

for f in "$VAL_DIR/artifacts.json" "$VAL_DIR/command.json" \
         "$RUN_DIR/correctness.json" "$BUILD_DIR/source.sha256" \
         "$BUILD_DIR/binary.sha256" "$BUILD_DIR/runner"; do
  if [ ! -f "$f" ]; then
    echo "benchmark: missing $f (run the validate stage first)" >&2
    exit 2
  fi
done

python3 - "$VAL_DIR/command.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as handle:
    command = json.load(handle)
if command.get("exit_code") != 0:
    raise SystemExit("benchmark: validate stage did not exit 0")
PY

read -r CANDIDATE_ID VARIANT < "$RUN_DIR/candidate.txt"
SOURCE_SHA=$(tr -d '[:space:]' < "$BUILD_DIR/source.sha256")
BINARY_SHA=$(tr -d '[:space:]' < "$BUILD_DIR/binary.sha256")

python3 - "$RUN_DIR/correctness.json" "$BINARY_SHA" <<'PY'
import json
import sys
with open(sys.argv[1]) as handle:
    doc = json.load(handle)
if doc.get("pass") is not True:
    raise SystemExit("benchmark: correctness.json did not pass")
declared = str(doc.get("binary_sha256", "")).removeprefix("sha256:")
if declared != sys.argv[2]:
    raise SystemExit(
        "benchmark: correctness.json names a different binary (stale build)")
PY

KDA=${KDA_PATH:?Set KDA_PATH to the KDA checkout}
RUNNER="$BUILD_DIR/runner"
BENCH_DIR="$RUN_DIR/benchmark_log"
mkdir -p "$BENCH_DIR"

run_one_workload() {
  local name=$1 numel=$2 aa=$3 floor=$4 warmup=$5
  local sync="$BENCH_DIR/sync_$name"
  local raw="$BENCH_DIR/raw_$name.json"
  local before="$BENCH_DIR/clock_before_$name.json"
  local after="$BENCH_DIR/clock_after_$name.json"
  local clock_check="$BENCH_DIR/clock_check_$name.json"

  rm -rf "$sync"
  mkdir -p "$sync"
  rm -f "$raw" "$before" "$after" "$clock_check"

  echo "benchmark: $name numel=$numel variant=$VARIANT warmup=${warmup}ms"
  "$RUNNER" bench --case "$name" --n "$numel" --variant "$VARIANT" \
    --out "$raw" --sync-dir "$sync" --aa-threshold "$aa" \
    --floor-ms "$floor" --warmup-ms "$warmup" --groups 6 &
  local rpid=$!

  local deadline=$((SECONDS + 300))
  while [ ! -f "$sync/ready" ]; do
    if ! kill -0 "$rpid" 2>/dev/null; then break; fi
    if [ "$SECONDS" -gt "$deadline" ]; then
      echo "benchmark: $name timed out waiting for warm-up" >&2
      break
    fi
    sleep 0.1
  done
  if [ ! -f "$sync/ready" ]; then
    set +e; wait "$rpid"; set -e
    return 1
  fi

  # Clock after warm-up, before the first timed window. The runner keeps the
  # device busy while the sample is taken.
  python3 "$KDA/scripts/kda.py" clock --platform metax --output "$before" \
    >/dev/null
  touch "$sync/go"

  deadline=$((SECONDS + 600))
  while [ ! -f "$sync/timing_done" ]; do
    if ! kill -0 "$rpid" 2>/dev/null; then break; fi
    if [ "$SECONDS" -gt "$deadline" ]; then
      echo "benchmark: $name timed out in the timed region" >&2
      break
    fi
    sleep 0.1
  done
  if [ ! -f "$sync/timing_done" ]; then
    touch "$sync/exit"
    set +e; wait "$rpid"; set -e
    return 1
  fi

  # Clock after the last window while the runner keeps the workload warm.
  python3 "$KDA/scripts/kda.py" clock --platform metax --output "$after" \
    >/dev/null
  touch "$sync/exit"

  local rc=0
  set +e
  wait "$rpid"
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    echo "benchmark: $name runner exited $rc" >&2
    return 1
  fi

  if ! python3 scripts/clock_mhz.py --before "$before" --after "$after" \
      --probe runs/run_000/environment.json --out "$clock_check" >/dev/null; then
    echo "benchmark: $name clock policy failed" >&2
    return 1
  fi
  return 0
}

FAIL=0
while IFS=$'\t' read -r NAME NUMEL AA FLOOR; do
  [ -z "${NAME:-}" ] && continue
  OK=0
  for ATTEMPT in 1 2; do
    WARMUP=1500
    if [ "$ATTEMPT" -eq 2 ]; then WARMUP=3000; fi
    if run_one_workload "$NAME" "$NUMEL" "$AA" "$FLOOR" "$WARMUP"; then
      OK=1
      break
    fi
    echo "benchmark: $NAME attempt $ATTEMPT failed; retrying with more warm-up" >&2
  done
  if [ "$OK" -ne 1 ]; then
    FAIL=1
  fi
done < scripts/bench_workloads.tsv

if [ "$FAIL" -ne 0 ]; then
  echo "benchmark: at least one workload has no valid evidence" >&2
  exit 5
fi

CSV_ARG=()
case "$RUN_ID" in
  run_dev*) ;;
  *) CSV_ARG=(--csv benchmark.csv) ;;
esac

python3 scripts/make_benchmark_json.py \
  --run-id "$RUN_ID" \
  --candidate-id "$CANDIDATE_ID" \
  --source-sha256 "$SOURCE_SHA" \
  --binary-sha256 "$BINARY_SHA" \
  --correctness-run "$RUN_ID" \
  --raw-dir "$BENCH_DIR" \
  --workloads-tsv scripts/bench_workloads.tsv \
  --probe runs/run_000/environment.json \
  --out "$RUN_DIR/benchmark.json" \
  "${CSV_ARG[@]}"

echo "benchmark: wrote $RUN_DIR/benchmark.json"
