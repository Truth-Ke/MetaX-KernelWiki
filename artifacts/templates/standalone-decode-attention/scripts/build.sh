#!/usr/bin/env bash
# Build the runner for one run id. Writes the measured binary, the source and
# binary hashes and the manifest the build stage declares.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/kda_guard.sh

RUN_ID=${1:?usage: build.sh <run_id>}
require_kda_stage build "$RUN_ID" build

CUCC_PATH=${CUCC_PATH:-/opt/maca/tools/cu-bridge}
MACA_PATH=${MACA_PATH:-/opt/maca}
CUCC="$CUCC_PATH/bin/cucc"

mkdir -p "runs/$RUN_ID/build"

if [ ! -f "runs/$RUN_ID/candidate.txt" ]; then
  echo "missing runs/$RUN_ID/candidate.txt (write it before the build stage)" >&2
  exit 8
fi
CAND_LINE=$(head -n 1 "runs/$RUN_ID/candidate.txt")
CAND_ID=$(printf '%s' "$CAND_LINE" | awk '{print $1}')
CAND_VARIANT=$(printf '%s' "$CAND_LINE" | awk '{print $2}')
if [ -z "$CAND_ID" ] || [ -z "$CAND_VARIANT" ]; then
  echo "candidate.txt must contain '<candidate_id> <variant>'" >&2
  exit 8
fi

SRC=src/kernel.cu
SRC_SHA=$(sha256sum "$SRC" | awk '{print $1}')
printf '%s\n' "$SRC_SHA" > "runs/$RUN_ID/build/source.sha256"

BUILD_CMD="$CUCC $SRC -o runs/$RUN_ID/build/runner --maca-path=$MACA_PATH -lmcruntime -O3 -std=c++17"
rm -f "runs/$RUN_ID/build/runner"
"$CUCC" "$SRC" -o "runs/$RUN_ID/build/runner" --maca-path="$MACA_PATH" \
  -lmcruntime -O3 -std=c++17

BIN_SHA=$(sha256sum "runs/$RUN_ID/build/runner" | awk '{print $1}')
printf '%s\n' "$BIN_SHA" > "runs/$RUN_ID/build/binary.sha256"

python3 - "$RUN_ID" "$CAND_ID" "$CAND_VARIANT" "$SRC_SHA" "$BIN_SHA" "$BUILD_CMD" <<'PY'
import json
import sys
from pathlib import Path

run_id, cand_id, cand_variant, src_sha, bin_sha, build_cmd = sys.argv[1:7]
env = json.load(open("runs/run_000/environment.json"))
sel = env.get("selected_device") or {}
manifest = {
    "run_id": run_id,
    "candidate_id": cand_id,
    "candidate_variant": cand_variant,
    "source_sha256": src_sha,
    "binary_sha256": bin_sha,
    "build_command": build_cmd,
    "compiler": env.get("compiler_version"),
    "sdk_version": env.get("sdk_version"),
    "chip": env.get("chip"),
    "device": {
        "visibility": sel.get("visibility", "unset"),
        "pci_bus_id": sel.get("pci_bus_id", ""),
        "uuid": sel.get("uuid"),
    },
}
path = Path(f"runs/{run_id}/build/manifest.json")
path.write_text(json.dumps(manifest, indent=2) + "\n")

# Self-check the minimum schema before the stage declares it.
doc = json.loads(path.read_text())
for key in ("run_id", "candidate_id", "source_sha256", "binary_sha256",
            "build_command", "compiler", "sdk_version", "device"):
    assert doc.get(key) not in (None, ""), f"manifest missing {key}"
for key in ("source_sha256", "binary_sha256"):
    v = doc[key]
    assert len(v) == 64 and all(c in "0123456789abcdef" for c in v), key
assert doc["device"].get("visibility")
assert doc["device"].get("pci_bus_id")
PY

echo "build: run=$RUN_ID candidate=$CAND_ID variant=$CAND_VARIANT"
echo "build: source_sha256=$SRC_SHA"
echo "build: binary_sha256=$BIN_SHA"
