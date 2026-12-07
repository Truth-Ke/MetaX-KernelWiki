#!/usr/bin/env bash
# validate.sh <run_id>: full correctness matrix against the independent float64
# reference, including negatives and invariants. Requires the build stage's
# evidence and a zero build exit.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
# shellcheck source=kda_guard.sh
source scripts/kda_guard.sh

RUN_ID="${1:?usage: validate.sh <run_id>}"
require_kda_stage validate "$RUN_ID"

: "${CUDA_VISIBLE_DEVICES:=6}"; export CUDA_VISIBLE_DEVICES
: "${MACA_VISIBLE_DEVICES:=6}"; export MACA_VISIBLE_DEVICES

RUN_DIR="runs/$RUN_ID"
DEV=0
case "$RUN_ID" in run_dev*) DEV=1 ;; esac
if [ "$DEV" = 0 ]; then
  [ -f "$RUN_DIR/build/artifacts.json" ] || {
    echo "missing $RUN_DIR/build/artifacts.json (build stage evidence)" >&2; exit 6; }
  [ -f "$RUN_DIR/build/command.json" ] || {
    echo "missing $RUN_DIR/build/command.json" >&2; exit 6; }
  python3 - "$RUN_DIR/build/command.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
sys.exit(0 if d.get("exit_code") == 0 else 1)
PY
fi
[ -f "$RUN_DIR/build/source.sha256" ] && [ -f "$RUN_DIR/build/binary.sha256" ] || {
  echo "missing build hashes in $RUN_DIR/build" >&2; exit 2; }
RUNNER="$RUN_DIR/build/runner"
[ -x "$RUNNER" ] || { echo "missing built runner $RUNNER" >&2; exit 2; }
[ -f "$RUN_DIR/candidate.txt" ] || { echo "missing candidate.txt" >&2; exit 2; }
read -r CANDIDATE_ID VARIANT _ < "$RUN_DIR/candidate.txt"

DATA="$RUN_DIR/data"
if [ ! -f "$DATA/workloads.tsv" ] || [ ! -f "$DATA/meta.json" ]; then
  python3 scripts/gen_inputs.py --outdir "$DATA" --seed 20261205
fi

LOG_DIR="runs/$RUN_ID/validate"
mkdir -p "$LOG_DIR"
DISPATCH_FILE="$LOG_DIR/dispatch.txt"
: > "$DISPATCH_FILE"
RUNTIME_PCI="$RUN_DIR/runtime_pci.txt"
: > "$RUNTIME_PCI"

# Hash of every generated input (src + idx), to prove inputs are unchanged.
inputs_hash() {
  ( cd "$DATA" && find . -name 'src.f32' -o -name 'idx.i32' | sort | xargs sha256sum )
}
BEFORE_HASH="$LOG_DIR/inputs_before.sha256"
AFTER_HASH="$LOG_DIR/inputs_after.sha256"
inputs_hash > "$BEFORE_HASH"

while read -r NAME T D C; do
  echo "== workload $NAME T=$T D=$D C=$C =="
  OUT_CAND="$RUN_DIR/out_cand_${NAME}.f32"
  OUT_BASE="$RUN_DIR/out_base_${NAME}.f32"
  "$RUNNER" run "$T" "$D" "$C" "$DATA/$NAME/src.f32" "$DATA/$NAME/idx.i32" \
    "$OUT_CAND" candidate "$VARIANT" > "$LOG_DIR/runner_${NAME}_candidate.log"
  cat "$LOG_DIR/runner_${NAME}_candidate.log"
  awk -v n="$NAME" '$1=="DISPATCH"{print $0}' \
    "$LOG_DIR/runner_${NAME}_candidate.log" | sed "s/^DISPATCH/DISPATCH $NAME/" \
    >> "$DISPATCH_FILE"
  awk '$1=="RUNTIME_PCI"{print $2}' "$LOG_DIR/runner_${NAME}_candidate.log" \
    >> "$RUNTIME_PCI"
  "$RUNNER" run "$T" "$D" "$C" "$DATA/$NAME/src.f32" "$DATA/$NAME/idx.i32" \
    "$OUT_BASE" baseline > "$LOG_DIR/runner_${NAME}_baseline.log"
  if [ "$NAME" = "main" ]; then
    "$RUNNER" run "$T" "$D" "$C" "$DATA/$NAME/src.f32" "$DATA/$NAME/idx.i32" \
      "$RUN_DIR/out_cand_main_repeat.f32" candidate "$VARIANT" \
      > "$LOG_DIR/runner_main_repeat.log"
    "$RUNNER" run "$T" "$D" "$C" "$DATA/$NAME/src.f32" "$DATA/$NAME/idx.i32" \
      "$RUN_DIR/neg_last_wins.f32" candidate last_wins \
      > "$LOG_DIR/runner_neg_last_wins.log"
    "$RUNNER" run "$T" "$D" "$C" "$DATA/$NAME/src.f32" "$DATA/$NAME/idx.i32" \
      "$RUN_DIR/neg_idx_plus1.f32" candidate idx_plus1 \
      > "$LOG_DIR/runner_neg_idx_plus1.log"
    "$RUNNER" run "$T" "$D" "$C" "$DATA/$NAME/src.f32" "$DATA/$NAME/idx.i32" \
      "$RUN_DIR/neg_no_zero.f32" candidate no_zero \
      > "$LOG_DIR/runner_neg_no_zero.log"
  fi
done < "$DATA/workloads.tsv"

inputs_hash > "$AFTER_HASH"
INPUTS_UNCHANGED=0
if cmp -s "$BEFORE_HASH" "$AFTER_HASH"; then INPUTS_UNCHANGED=1; fi
echo "inputs_unchanged=$INPUTS_UNCHANGED"

python3 scripts/check_correctness.py \
  --run-id "$RUN_ID" \
  --data "$DATA" \
  --run-dir "$RUN_DIR" \
  --build-dir "$RUN_DIR/build" \
  --candidate-file "$RUN_DIR/candidate.txt" \
  --environment runs/run_000/environment.json \
  --dispatch "$DISPATCH_FILE" \
  --inputs-unchanged "$INPUTS_UNCHANGED" \
  --out "$RUN_DIR/correctness.json"

echo "validate complete: $RUN_DIR/correctness.json"
