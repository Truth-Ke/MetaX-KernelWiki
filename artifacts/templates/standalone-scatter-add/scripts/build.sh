#!/usr/bin/env bash
# build.sh <run_id>: builds runs/<run_id>/build/runner and writes
# source.sha256, binary.sha256 and manifest.json for that run.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
# shellcheck source=kda_guard.sh
source scripts/kda_guard.sh

RUN_ID="${1:?usage: build.sh <run_id>}"
require_kda_stage build "$RUN_ID"

: "${CUDA_VISIBLE_DEVICES:=6}"; export CUDA_VISIBLE_DEVICES
: "${MACA_VISIBLE_DEVICES:=6}"; export MACA_VISIBLE_DEVICES
: "${MACA_PATH:=/opt/maca}"; export MACA_PATH
: "${CUCC_PATH:=$MACA_PATH/tools/cu-bridge}"; export CUCC_PATH

[ -f "runs/$RUN_ID/candidate.txt" ] || {
  echo "missing runs/$RUN_ID/candidate.txt before build" >&2
  exit 2
}
read -r CANDIDATE_ID VARIANT _ < "runs/$RUN_ID/candidate.txt"
BIN_DIR="runs/$RUN_ID/build"
mkdir -p "$BIN_DIR"

BUILD_CMD="$CUCC_PATH/bin/cucc src/kernel.cu -o $BIN_DIR/runner --maca-path=$MACA_PATH -lmcruntime -O3"
echo "+ $BUILD_CMD"
# shellcheck disable=SC2086
"$CUCC_PATH/bin/cucc" src/kernel.cu -o "$BIN_DIR/runner" --maca-path="$MACA_PATH" -lmcruntime -O3

python3 - "$RUN_ID" "$CANDIDATE_ID" "$VARIANT" "$BUILD_CMD" <<'PY'
import hashlib, json, os, sys
from pathlib import Path

run_id, candidate_id, variant, build_command = sys.argv[1:5]
root = Path(".")
src_files = sorted(p for p in Path("src").rglob("*") if p.is_file())

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def sha256_source(files):
    h = hashlib.sha256()
    for p in files:
        h.update(p.as_posix().encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()

build_dir = Path("runs") / run_id / "build"
runner = build_dir / "runner"
source_sha = sha256_source(src_files)
binary_sha = sha256_file(runner)
(build_dir / "source.sha256").write_text(source_sha + "\n")
(build_dir / "binary.sha256").write_text(binary_sha + "\n")

env_path = Path("runs/run_000/environment.json")
device = {"visibility": "CUDA_VISIBLE_DEVICES=" + os.environ.get("CUDA_VISIBLE_DEVICES", "0"), "pci_bus_id": "unknown"}
sdk_version = "detect"
compiler = "detect"
if env_path.is_file():
    env = json.loads(env_path.read_text())
    sel = env.get("selected_device") or {}
    if sel.get("visibility"):
        device["visibility"] = sel["visibility"]
    if sel.get("pci_bus_id"):
        device["pci_bus_id"] = sel["pci_bus_id"]
    sdk_version = env.get("sdk_version") or sdk_version
    compiler = env.get("compiler_version") or compiler

manifest = {
    "run_id": run_id,
    "candidate_id": candidate_id,
    "variant": variant,
    "source_sha256": source_sha,
    "binary_sha256": binary_sha,
    "build_command": build_command,
    "compiler": f"cucc {compiler}",
    "sdk_version": sdk_version,
    "device": device,
    "source_files": [p.as_posix() for p in src_files],
    "binary_size": runner.stat().st_size,
}
(build_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({k: manifest[k] for k in
                  ("run_id", "candidate_id", "source_sha256", "binary_sha256")},
                 indent=2))
PY

echo "build complete: $BIN_DIR/runner"
