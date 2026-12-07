#!/usr/bin/env bash
# validate.sh <run_id>: run the full correctness matrix against the
# independent numpy float64 reference and write runs/<run_id>/correctness.json.
set -euo pipefail

RUN_ID=${1:?usage: bash scripts/validate.sh <run_id>}
cd "$(dirname "$0")/.."

source scripts/kda_guard.sh
require_kda_stage validate "$RUN_ID"
kda_development_env

RUN_DIR="runs/$RUN_ID"
BUILD_DIR="$RUN_DIR/build"

for f in "$BUILD_DIR/artifacts.json" "$BUILD_DIR/command.json" \
         "$BUILD_DIR/source.sha256" "$BUILD_DIR/binary.sha256" \
         "$BUILD_DIR/runner" "$RUN_DIR/candidate.txt"; do
  if [ ! -f "$f" ]; then
    echo "validate: missing $f (run the build stage first)" >&2
    exit 2
  fi
done
python3 - "$BUILD_DIR/command.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as handle:
    command = json.load(handle)
if command.get("exit_code") != 0:
    raise SystemExit("validate: build stage did not exit 0")
PY

read -r CANDIDATE_ID VARIANT < "$RUN_DIR/candidate.txt"
SOURCE_SHA=$(tr -d '[:space:]' < "$BUILD_DIR/source.sha256")
BINARY_SHA=$(tr -d '[:space:]' < "$BUILD_DIR/binary.sha256")
if [ "${#SOURCE_SHA}" -ne 64 ] || [ "${#BINARY_SHA}" -ne 64 ]; then
  echo "validate: build hash files are not 64 hex characters" >&2
  exit 2
fi

DATA_DIR="$RUN_DIR/validate/data"
OUT_DIR="$RUN_DIR/validate/out"
mkdir -p "$DATA_DIR" "$OUT_DIR"
rm -f "$OUT_DIR"/*.bin "$OUT_DIR"/*_report.json

python3 scripts/gen_inputs.py --out-dir "$DATA_DIR" >/dev/null

RUNNER="$BUILD_DIR/runner"
FAIL=0
while IFS=$'\t' read -r NAME T H NUMEL GATE UP; do
  if [ "$NAME" = "main" ]; then
    if [ "$VARIANT" = "baseline" ]; then
      VARIANTS="baseline,neg_sigmoid,neg_mul,neg_swap"
    else
      VARIANTS="$VARIANT,baseline,neg_sigmoid,neg_mul,neg_swap"
    fi
  else
    if [ "$VARIANT" = "baseline" ]; then
      VARIANTS="baseline"
    else
      VARIANTS="$VARIANT,baseline"
    fi
  fi
  echo "validate: $NAME numel=$NUMEL variants=$VARIANTS"
  if ! "$RUNNER" validate --case "$NAME" --n "$NUMEL" \
      --gate "$GATE" --up "$UP" --outdir "$OUT_DIR" --variants "$VARIANTS"; then
    FAIL=1
  fi
done < "$DATA_DIR/cases.tsv"

if [ "$FAIL" -ne 0 ]; then
  echo "validate: runner reported a failure" >&2
  exit 1
fi

TOLERANCE_BASIS='bf16 SwiGLU with fp32 intermediates: atol=1e-2, rtol=1e-2. Freeze before candidate timing.'
set +e
python3 scripts/ref_check.py \
  --run-id "$RUN_ID" \
  --candidate-id "$CANDIDATE_ID" \
  --candidate-variant "$VARIANT" \
  --data-dir "$DATA_DIR" \
  --pred-dir "$OUT_DIR" \
  --out "$RUN_DIR/correctness.json" \
  --source-sha256 "$SOURCE_SHA" \
  --binary-sha256 "$BINARY_SHA" \
  --probe runs/run_000/environment.json \
  --atol 0.01 --rtol 0.01 \
  --tolerance-basis "$TOLERANCE_BASIS"
REF_RC=$?
set -e

if [ "$REF_RC" -ne 0 ]; then
  echo "validate: correctness matrix failed (see $RUN_DIR/correctness.json)" >&2
  exit 1
fi
python3 - "$RUN_DIR/correctness.json" "$BINARY_SHA" <<'PY'
import json
import sys
with open(sys.argv[1]) as handle:
    doc = json.load(handle)
if doc.get("pass") is not True:
    raise SystemExit("validate: correctness.json pass is not true")
if doc.get("binary_sha256") != sys.argv[2]:
    raise SystemExit("validate: correctness binary hash does not match build")
PY
echo "validate: PASS ($RUN_DIR/correctness.json)"
