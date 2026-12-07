# BF16 grouped split-KV decode with a contiguous KV cache

This CUDA-C++ template uses a single cucc translation unit. Run the stages
below from a writable copy of this directory. Requirements are MACA, Python
with NumPy, mx-smi, and KDA for the formal benchmark and clock checks.

```bash
export KDA_PATH=/path/to/kda
export MACA_PATH=/opt/maca
export CUCC_PATH="$MACA_PATH/tools/cu-bridge"
export CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0
export RUN_ID=run_001
mkdir -p "runs/$RUN_ID" runs/run_000
cp evidence/candidate.txt "runs/$RUN_ID/candidate.txt"
python3 "$KDA_PATH/scripts/kda.py" probe --platform metax --output runs/run_000/environment.json
python3 "$KDA_PATH/scripts/kda.py" run --stage build --log-dir "runs/$RUN_ID/build" --expect-json "runs/$RUN_ID/build/manifest.json" --artifact "runs/$RUN_ID/build/runner" --artifact "runs/$RUN_ID/build/source.sha256" --artifact "runs/$RUN_ID/build/binary.sha256" -- bash scripts/build.sh "$RUN_ID"
python3 "$KDA_PATH/scripts/kda.py" run --stage validate --log-dir "runs/$RUN_ID/validate" --expect-json "runs/$RUN_ID/correctness.json" -- bash scripts/validate.sh "$RUN_ID"
python3 "$KDA_PATH/scripts/kda.py" run --stage benchmark --log-dir "runs/$RUN_ID/benchmark_log" --expect-json "runs/$RUN_ID/benchmark.json" --check-benchmark -- bash scripts/benchmark.sh "$RUN_ID"
```

Select an idle physical device before starting. The check stage calls an
independent NumPy reference and includes negative controls. The benchmark
stage compares the candidate with the local scalar baseline, using the KDA
timing and clock protocol. Keep each replay in a fresh directory.

`evidence/` is the historical C500 result from metax-eval commit `31fda2e9093e0d05fce715f8bae6e9324b151a15`,
task `attention-decode-bf16`, `run_002`, candidate `candidate_001 grouped_splitkv`. The kernel source is
verbatim. The imported scripts use configurable device and KDA paths. The
archived result applies to the archived build and benchmark protocol.
