#!/usr/bin/env python3
"""Repro (CPU/Python-only): installed SGLang SamplingParams greedy and invalid top_p/limits.

Run inside the tested container from stdin:

  CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0 python3 - < repro_sampling_params_cpu.py

CPU vs device boundary:
- SamplingParams is a pure-Python/msgspec struct; this script creates no torch tensors
  and runs no device kernels.
- A single idle GPU is kept visible only because importing the installed `sglang`
  package evaluates torch.cuda.get_device_name(0) at module import (with no visible
  GPU, `import sglang` raises RuntimeError: No CUDA GPUs are available).

Checks the actual installed class behavior only (greedy normalization, verify()
validation messages for top_p/temperature/top_k/min_p/penalties/min_new_tokens/
max_new_tokens/logit_bias/grammar conflicts/beam_width, and normalize(None) stop
string/regex count and byte-length limits). No source-code claim or extrapolation.
"""

import json
import os
import sys


def main():
    import torch
    import sglang
    from sglang.srt.sampling.sampling_params import (
        MAX_STOP_COUNT,
        MAX_STOP_REGEX_COUNT,
        MAX_STOP_REGEX_LEN,
        TOP_K_ALL,
        SamplingParams,
    )

    env = {
        "test_scope": "CPU/Python-only SamplingParams; no torch tensor or device kernel",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "sglang": getattr(sglang, "__version__", None),
        "sampling_params_file": sys.modules[SamplingParams.__module__].__file__,
        "device_count_visible_for_import": torch.cuda.device_count(),
        "device_name_visible_for_import": torch.cuda.get_device_name(0),
        "cuda_is_initialized_after_import": torch.cuda.is_initialized(),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "MACA_VISIBLE_DEVICES": os.environ.get("MACA_VISIBLE_DEVICES"),
        "constants": {
            "TOP_K_ALL": TOP_K_ALL,
            "MAX_STOP_COUNT": MAX_STOP_COUNT,
            "MAX_STOP_REGEX_LEN": MAX_STOP_REGEX_LEN,
            "MAX_STOP_REGEX_COUNT": MAX_STOP_REGEX_COUNT,
        },
    }
    print("ENV " + json.dumps(env, sort_keys=True))

    results = []

    def run_verify(case, sp, expect_ok, expect_substr=None, vocab=32000, fields=None):
        rec = {"case": case, "call": "verify(32000)", "expected": "ok" if expect_ok else "ValueError"}
        if fields:
            rec.update(fields(sp))
        try:
            sp.verify(vocab)
            rec["result"] = "ok"
            rec["raised"] = None
            rec["message"] = None
            ok = expect_ok and expect_substr is None
        except Exception as exc:  # noqa: BLE001
            rec["result"] = "error"
            rec["raised"] = type(exc).__name__
            rec["message"] = str(exc)
            ok = (not expect_ok) and isinstance(exc, ValueError) and (
                expect_substr is None or expect_substr in str(exc)
            )
        rec["passed"] = ok
        results.append(ok)
        print("PARAM_CASE " + json.dumps(rec, sort_keys=True))

    def run_normalize(case, sp, expect_ok, expect_substr=None, tokenizer=None):
        rec = {"case": case, "call": "normalize(tokenizer=None)", "expected": "ok" if expect_ok else "ValueError"}
        try:
            sp.normalize(tokenizer)
            rec["result"] = "ok"
            rec["raised"] = None
            rec["message"] = None
            rec["is_normalized"] = bool(sp.is_normalized)
            ok = expect_ok and expect_substr is None
        except Exception as exc:  # noqa: BLE001
            rec["result"] = "error"
            rec["raised"] = type(exc).__name__
            rec["message"] = str(exc)
            rec["is_normalized"] = bool(sp.is_normalized)
            ok = (not expect_ok) and isinstance(exc, ValueError) and (
                expect_substr is None or expect_substr in str(exc)
            )
        rec["passed"] = ok
        results.append(ok)
        print("PARAM_CASE " + json.dumps(rec, sort_keys=True))

    def greedy_fields(sp):
        return {
            "temperature": sp.temperature,
            "top_k": sp.top_k,
            "top_p": sp.top_p,
            "min_p": sp.min_p,
            "greedy_by_top_k_le_1": bool(sp.top_k <= 1),
        }

    # --- greedy representation ---
    run_verify(
        "greedy_temperature_0",
        SamplingParams(temperature=0.0),
        True,
        fields=greedy_fields,
    )
    run_verify(
        "greedy_temperature_0_overrides_top_k_5",
        SamplingParams(temperature=0.0, top_k=5),
        True,
        fields=greedy_fields,
    )
    run_verify(
        "greedy_epsilon_below_5e-7",
        SamplingParams(temperature=5e-7),
        True,
        fields=greedy_fields,
    )
    run_verify(
        "temperature_exact_epsilon_1e-6",
        SamplingParams(temperature=1e-6),
        True,
        fields=greedy_fields,
    )
    run_verify("default_params", SamplingParams(), True, fields=greedy_fields)
    run_verify(
        "top_k_minus_one_normalized_to_all",
        SamplingParams(top_k=-1),
        True,
        fields=lambda sp: {"top_k": sp.top_k},
    )

    # --- valid top_p / limits ---
    run_verify("top_p_0_5", SamplingParams(top_p=0.5), True)
    run_verify("top_p_1_0", SamplingParams(top_p=1.0), True)
    run_verify("max_new_tokens_0_min_0", SamplingParams(max_new_tokens=0, min_new_tokens=0), True)
    run_verify("max_new_tokens_None_min_5", SamplingParams(max_new_tokens=None, min_new_tokens=5), True)

    # --- invalid top_p ---
    for case, val, sub in (
        ("top_p_0_0", 0.0, "top_p must be in (0, 1], got 0.0."),
        ("top_p_negative", -0.1, "top_p must be in (0, 1], got -0.1."),
        ("top_p_gt_1", 1.0001, "top_p must be in (0, 1], got 1.0001."),
    ):
        run_verify(case, SamplingParams(top_p=val), False, sub)

    # --- invalid temperature / top_k / min_p / penalties ---
    run_verify(
        "temperature_negative",
        SamplingParams(temperature=-0.1),
        False,
        "temperature must be a non-negative finite number, got -0.1.",
    )
    for case, val, sub in (
        ("temperature_nan", float("nan"), "temperature must be a non-negative finite number, got nan."),
        ("temperature_inf", float("inf"), "temperature must be a non-negative finite number, got inf."),
        ("top_p_nan", float("nan"), "top_p must be in (0, 1], got nan."),
        ("min_p_negative", -0.1, "min_p must be in [0, 1], got -0.1."),
        ("min_p_gt_1", 1.1, "min_p must be in [0, 1], got 1.1."),
        ("top_k_0", 0, "top_k must be -1 (disable) or at least 1, got 0."),
    ):
        kw = "top_p" if case == "top_p_nan" else ("min_p" if case.startswith("min_p") else ("top_k" if case.startswith("top_k") else "temperature"))
        run_verify(case, SamplingParams(**{kw: val}), False, sub)
    run_verify("frequency_penalty_gt_2", SamplingParams(frequency_penalty=2.5), False, "frequency_penalty must be in [-2, 2], got 2.5.")
    run_verify("presence_penalty_lt_minus_2", SamplingParams(presence_penalty=-2.5), False, "presence_penalty must be in [-2, 2], got -2.5.")
    run_verify("repetition_penalty_0", SamplingParams(repetition_penalty=0.0), False, "repetition_penalty must be in (0, 2] (1.0 = no penalty), got 0.0.")

    # --- invalid token limits / other limits ---
    run_verify("min_new_tokens_negative", SamplingParams(min_new_tokens=-1), False, "min_new_tokens must be in [0, max_new_tokens], got -1.")
    run_verify("max_new_tokens_negative", SamplingParams(max_new_tokens=-1), False, "max_new_tokens must be at least 0, got -1.")
    run_verify(
        "min_new_tokens_gt_max_new_tokens",
        SamplingParams(min_new_tokens=10, max_new_tokens=5),
        False,
        "min_new_tokens must be in [0, max_new_tokens(5)], got 10.",
    )
    run_verify("beam_width_0", SamplingParams(beam_width=0), False, "beam_width must be at least 1, got 0.")
    run_verify("logit_bias_key_negative", SamplingParams(logit_bias={-1: 0.1}), False, "logit_bias must has keys in [0, 31999], got -1.")
    run_verify("logit_bias_key_oob", SamplingParams(logit_bias={32000: 0.1}), False, "logit_bias must has keys in [0, 31999], got 32000.")
    run_verify(
        "grammar_conflict_json_schema_regex",
        SamplingParams(json_schema="{}", regex="a"),
        False,
        "Only one of json_schema, regex, ebnf, or structural_tag can be set.",
    )

    # --- stop / stop_regex limits via normalize(tokenizer=None) ---
    run_normalize(
        "stop_count_33",
        SamplingParams(stop=["a"] * 33),
        False,
        "at most 32 stop strings are allowed, got 33",
    )
    run_normalize(
        "stop_count_32_without_tokenizer",
        SamplingParams(stop=["a"] * 32),
        False,
        "unavailable when skip_tokenizer_init=True",
    )
    run_normalize(
        "stop_regex_count_33",
        SamplingParams(stop_regex=["a"] * 33),
        False,
        "at most 32 stop_regex patterns are allowed, got 33",
    )
    run_normalize(
        "stop_regex_len_257",
        SamplingParams(stop_regex="a" * 257),
        False,
        "stop_regex is 257 bytes, over the 256-byte limit",
    )
    run_normalize(
        "stop_regex_len_256_without_tokenizer",
        SamplingParams(stop_regex="a" * 256),
        False,
        "unavailable when skip_tokenizer_init=True",
    )
    run_normalize(
        "min_new_tokens_1_without_tokenizer",
        SamplingParams(min_new_tokens=1),
        False,
        "min_new_tokens=1 is unavailable when skip_tokenizer_init=True",
    )
    run_normalize(
        "min_new_tokens_0_without_tokenizer",
        SamplingParams(min_new_tokens=0),
        True,
    )

    all_passed = all(results)
    print("SUMMARY " + json.dumps({"cases": len(results), "passed": sum(1 for r in results if r), "all_passed": all_passed}, sort_keys=True))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
