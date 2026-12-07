#!/usr/bin/env bash
# Validate stage: full correctness matrix against an independent numpy float64
# reference, negatives, invariants; writes runs/<run_id>/correctness.json with
# the build source/binary hashes and a top-level pass.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/kda_guard.sh

RUN_ID=${1:?usage: validate.sh <run_id>}
require_kda_stage validate "$RUN_ID" validate
require_prev_stage "$RUN_ID" build

for f in "runs/$RUN_ID/build/source.sha256" "runs/$RUN_ID/build/binary.sha256" \
         "runs/$RUN_ID/build/runner" "runs/$RUN_ID/candidate.txt"; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 7; }
done

exec python3 scripts/correctness.py --run-id "$RUN_ID"
