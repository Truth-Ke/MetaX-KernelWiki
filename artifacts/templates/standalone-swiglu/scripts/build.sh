#!/usr/bin/env bash
# build.sh <run_id>: compile the runner into runs/<run_id>/build/runner and
# write source.sha256, binary.sha256 and manifest.json for the KDA build stage.
set -euo pipefail

RUN_ID=${1:?usage: bash scripts/build.sh <run_id>}
cd "$(dirname "$0")/.."

source scripts/kda_guard.sh
require_kda_stage build "$RUN_ID"
kda_development_env

RUN_DIR="runs/$RUN_ID"
BUILD_DIR="$RUN_DIR/build"

if [ ! -f "$RUN_DIR/candidate.txt" ]; then
  echo "missing $RUN_DIR/candidate.txt (candidate_id variant)" >&2
  exit 2
fi
read -r CANDIDATE_ID VARIANT < "$RUN_DIR/candidate.txt"
if [ -z "${CANDIDATE_ID:-}" ] || [ -z "${VARIANT:-}" ]; then
  echo "candidate.txt must contain: <candidate_id> <kernel-variant>" >&2
  exit 2
fi

mkdir -p "$BUILD_DIR"
if [ ! -f runs/run_000/environment.json ]; then
  echo "missing runs/run_000/environment.json; run the probe first" >&2
  exit 2
fi

CUCC="$CUCC_PATH/bin/cucc"
MACA="$MACA_PATH"
SRC="src/kernel.cu"
BIN="$BUILD_DIR/runner"
BUILD_CMD="$CUCC $SRC -O3 -o $BIN --maca-path=$MACA -lmcruntime"

set +e
"$CUCC" "$SRC" -O3 -o "$BIN" --maca-path="$MACA" -lmcruntime \
  > "$BUILD_DIR/compile.log" 2>&1
COMPILE_RC=$?
set -e
if [ "$COMPILE_RC" -ne 0 ] || [ ! -x "$BIN" ]; then
  echo "compile failed (rc=$COMPILE_RC); see $BUILD_DIR/compile.log" >&2
  exit 1
fi

# Source identity covers every source file in src/ (sorted names + contents).
find src -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.hpp' \) \
  | LC_ALL=C sort | while read -r f; do sha256sum "$f"; done \
  > "$BUILD_DIR/source.list"
SOURCE_SHA=$(sha256sum "$BUILD_DIR/source.list" | cut -d' ' -f1)
BINARY_SHA=$(sha256sum "$BIN" | cut -d' ' -f1)
printf '%s\n' "$SOURCE_SHA" > "$BUILD_DIR/source.sha256"
printf '%s\n' "$BINARY_SHA" > "$BUILD_DIR/binary.sha256"

python3 - "$RUN_DIR" "$CANDIDATE_ID" "$VARIANT" "$SOURCE_SHA" "$BINARY_SHA" \
  "$BUILD_CMD" <<'PY'
import json
import os
import sys

run_dir, candidate_id, variant, source_sha, binary_sha, build_cmd = sys.argv[1:7]
with open("runs/run_000/environment.json") as handle:
    probe = json.load(handle)
selected = probe.get("selected_device") or {}
manifest = {
    "run_id": os.path.basename(run_dir.rstrip("/")),
    "candidate_id": candidate_id,
    "variant": variant,
    "source_sha256": source_sha,
    "binary_sha256": binary_sha,
    "build_command": build_cmd,
    "compiler": probe.get("compiler_version", "unknown"),
    "sdk_version": probe.get("sdk_version", "unknown"),
    "chip": probe.get("chip", "C500"),
    "device": {
        "visibility": selected.get("visibility", "CUDA_VISIBLE_DEVICES=" + os.environ.get("CUDA_VISIBLE_DEVICES", "0")),
        "pci_bus_id": selected.get("pci_bus_id", "unknown"),
        "logical_index": 0,
    },
}
path = os.path.join(run_dir, "build", "manifest.json")
with open(path, "w") as handle:
    json.dump(manifest, handle, indent=2)
    handle.write("\n")
print(path)
PY

echo "built $BIN"
echo "source_sha256=$SOURCE_SHA"
echo "binary_sha256=$BINARY_SHA"
