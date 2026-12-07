#!/usr/bin/env bash
# Formal-run provenance guard, sourced by build.sh, validate.sh and
# benchmark.sh. A formal run (anything not run_dev*) must have been started by
# the matching kda.py stage and its log directory must be the stage's own.
require_kda_stage() {
  stage=$1 run_id=$2 log_name=${3:-$1}
  case "$run_id" in run_dev*) return 0 ;; esac
  if [ "${KDA_STAGE:-}" != "$stage" ]; then
    echo "formal run $run_id requires: kda.py run --stage $stage" >&2
    exit 6
  fi
  case "${KDA_LOG_DIR:-}" in
    */runs/"$run_id"/"$log_name") ;;
    *) echo "KDA_LOG_DIR does not end with runs/$run_id/$log_name" >&2; exit 6 ;;
  esac
}

# Predecessor-stage evidence check, exempt for development runs.
require_prev_stage() {
  run_id=$1 stage=$2
  case "$run_id" in run_dev*) return 0 ;; esac
  log="runs/$run_id/$stage"
  [ -f "$log/artifacts.json" ] || { echo "missing $log/artifacts.json" >&2; exit 7; }
  [ -f "$log/command.json" ] || { echo "missing $log/command.json" >&2; exit 7; }
  python3 - "$log/command.json" "$stage" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
if doc.get("exit_code") != 0:
    sys.stderr.write(f"{sys.argv[2]} stage exited {doc.get('exit_code')}\n")
    raise SystemExit(7)
PY
}
