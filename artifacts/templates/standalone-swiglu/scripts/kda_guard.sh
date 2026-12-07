# scripts/kda_guard.sh — source from build.sh, validate.sh and benchmark.sh.
# A formal run (run_001 and later) must be started by the matching KDA stage;
# run_dev* is exempt development evidence.
require_kda_stage() {
  local stage=$1 run_id=$2 log_name=${3:-$1}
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

# A stage script run directly (development) must still be able to find the
# merged MetaX toolchain environment.
kda_development_env() {
  export MACA_PATH="${MACA_PATH:-/opt/maca}"
  export CUCC_PATH="${CUCC_PATH:-/opt/maca/tools/cu-bridge}"
  export CUDA_PATH="${CUDA_PATH:-/opt/maca/tools/cu-bridge}"
  export PATH="$CUCC_PATH/bin:$PATH"
  export LD_LIBRARY_PATH="$MACA_PATH/lib:${LD_LIBRARY_PATH:-}"
}
