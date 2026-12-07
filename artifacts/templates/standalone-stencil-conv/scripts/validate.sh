#!/usr/bin/env bash
# Validate stage: full correctness matrix against an independent numpy
# float64 reference, negatives and invariants. Writes correctness.json.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/.." && pwd)"
cd "$root"

source "$here/kda_guard.sh"
run_id="${1:?usage: validate.sh <run_id>}"
require_kda_stage validate "$run_id"

case "$run_id" in
  run_dev*)
    mkdir -p "runs/$run_id/validate"
    ;;
  *)
    if [ ! -f "runs/$run_id/build/artifacts.json" ] || \
       [ ! -f "runs/$run_id/build/command.json" ]; then
      echo "missing build stage evidence under runs/$run_id/build" >&2
      exit 6
    fi
    python3 - "$run_id" <<'PY'
import json, sys
run_id = sys.argv[1]
with open(f"runs/{run_id}/build/command.json") as h:
    cmd = json.load(h)
if cmd.get("exit_code") != 0:
    raise SystemExit(f"build stage exit_code={cmd.get('exit_code')}")
PY
    ;;
esac

if [ ! -x "runs/$run_id/build/runner" ]; then
  echo "missing measured runner runs/$run_id/build/runner" >&2
  exit 6
fi
for h in source.sha256 binary.sha256; do
  if [ ! -s "runs/$run_id/build/$h" ]; then
    echo "missing runs/$run_id/build/$h" >&2
    exit 6
  fi
done

python3 "$here/validate_impl.py" "$run_id"

python3 - "$run_id" <<'PY'
import json, sys
run_id = sys.argv[1]
with open(f"runs/{run_id}/correctness.json") as h:
    doc = json.load(h)
problems = []
if not doc.get("pass"):
    problems.append("correctness.json pass is not true")
for key in ("source_sha256", "binary_sha256", "tolerance_basis",
            "candidate_id", "workloads", "negatives", "invariants", "device"):
    if key not in doc:
        problems.append(f"missing key: {key}")
for w in doc.get("workloads", []):
    if not w.get("pass"):
        problems.append(f"workload failed: {w.get('name')}")
for n in doc.get("negatives", []):
    if not n.get("rejected"):
        problems.append(f"negative not rejected: {n.get('name')}")
for inv in doc.get("invariants", []):
    if not inv.get("pass"):
        problems.append(f"invariant failed: {inv.get('name')}")
if problems:
    print("validate self-check failed:", *problems, sep="\n  ", file=sys.stderr)
    raise SystemExit(5)
print(f"correctness pass: {len(doc['workloads'])} workloads, "
      f"{len(doc['negatives'])} negatives, {len(doc['invariants'])} invariants")
PY
