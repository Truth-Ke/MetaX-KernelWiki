#!/usr/bin/env bash
# Build stage: compile src/kernel.cu into runs/<run_id>/build/runner and
# write source.sha256, binary.sha256 and manifest.json.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/.." && pwd)"
cd "$root"

source "$here/kda_guard.sh"
run_id="${1:?usage: build.sh <run_id>}"
require_kda_stage build "$run_id"

case "$run_id" in run_dev*) mkdir -p "runs/$run_id/build" ;; esac

cand_file="runs/$run_id/candidate.txt"
if [ ! -f "$cand_file" ]; then
  echo "missing candidate file: $cand_file" >&2
  exit 6
fi
read -r candidate_id candidate_variant < "$cand_file"

out_dir="runs/$run_id/build"
mkdir -p "$out_dir"

# Source set: all files under src/ (sorted) hashed as one stream.
source_sha256="$(find src -type f -print0 | sort -z | xargs -0 cat | sha256sum | cut -d' ' -f1)"

CUCC="${CUCC_PATH:-/opt/maca/tools/cu-bridge}/bin/cucc"
MACA="${MACA_PATH:-/opt/maca}"
if [ ! -x "$CUCC" ]; then
  echo "cucc not found: $CUCC" >&2
  exit 3
fi

build_cmd="$CUCC src/kernel.cu -o $out_dir/runner --maca-path=$MACA -lmcruntime"
# shellcheck disable=SC2086
"$CUCC" src/kernel.cu -o "$out_dir/runner" --maca-path="$MACA" -lmcruntime

binary_sha256="$(sha256sum "$out_dir/runner" | cut -d' ' -f1)"
printf '%s\n' "$source_sha256" > "$out_dir/source.sha256"
printf '%s\n' "$binary_sha256" > "$out_dir/binary.sha256"

python3 - "$run_id" "$candidate_id" "$candidate_variant" "$source_sha256" \
  "$binary_sha256" "$build_cmd" <<'PY'
import json
import os
import sys

run_id, candidate_id, candidate_variant, source_sha, binary_sha, build_cmd = sys.argv[1:7]

env = {}
env_path = os.path.join("runs", "run_000", "environment.json")
if os.path.isfile(env_path):
    with open(env_path) as handle:
        env = json.load(handle)
selected = env.get("selected_device") or {}
visibility = selected.get("visibility") or ""
if not visibility:
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        visibility = "CUDA_VISIBLE_DEVICES=" + os.environ["CUDA_VISIBLE_DEVICES"]
    else:
        visibility = "MACA_VISIBLE_DEVICES=" + os.environ.get("MACA_VISIBLE_DEVICES", "0")
pci = selected.get("pci_bus_id") or "unknown"
sdk = env.get("sdk_version") or "unknown"
compiler = env.get("compiler_version") or "unknown"

manifest = {
    "run_id": run_id,
    "candidate_id": candidate_id,
    "candidate_variant": candidate_variant,
    "source_sha256": source_sha,
    "binary_sha256": binary_sha,
    "build_command": build_cmd,
    "compiler": compiler,
    "sdk_version": sdk,
    "device": {"visibility": visibility, "pci_bus_id": pci},
}
out = os.path.join("runs", run_id, "build", "manifest.json")
with open(out, "w") as handle:
    json.dump(manifest, handle, indent=2)
    handle.write("\n")
print(out)
PY

echo "build ok: source=$source_sha256 binary=$binary_sha256"
