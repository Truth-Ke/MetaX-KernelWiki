#!/usr/bin/env bash
# Benchmark stage: requires the passing validate evidence, the same binary as
# correctness.json, runs the ABBA benchmark with one shared burst per workload
# and writes runs/<run_id>/benchmark.json.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/kda_guard.sh

RUN_ID=${1:?usage: benchmark.sh <run_id>}
require_kda_stage benchmark "$RUN_ID" benchmark_log
require_prev_stage "$RUN_ID" validate

[ -f "runs/$RUN_ID/correctness.json" ] || {
  echo "missing runs/$RUN_ID/correctness.json" >&2; exit 7; }
[ -f "runs/$RUN_ID/build/binary.sha256" ] || {
  echo "missing build/binary.sha256" >&2; exit 7; }
[ -f "runs/$RUN_ID/build/source.sha256" ] || {
  echo "missing build/source.sha256" >&2; exit 7; }
[ -f "runs/$RUN_ID/build/runner" ] || {
  echo "missing build/runner" >&2; exit 7; }

exec python3 scripts/bench.py --run-id "$RUN_ID"
