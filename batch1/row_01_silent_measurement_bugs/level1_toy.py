#!/usr/bin/env python3
"""Level 1 — four silent LLM measurement bugs (Arumugam, PyData Global 2026).

Run: python level1_toy.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)


def billed_total(fresh: int, cache_read: int, output: int) -> int:
    """Invariant: billed_total == fresh + cache_read + output (both vendor shapes)."""
    return fresh + cache_read + output


def naive_total(vendor: str, u: dict) -> int:
    if vendor in {"openai", "gemini"}:  # GROSS: prompt_tokens already includes cached
        return u["prompt_tokens"] + u["completion_tokens"]
    return u["input_tokens"] + u["output_tokens"]  # NET: drops cache_read_input_tokens


oa = {"prompt_tokens": 2050, "cached_tokens": 2000, "completion_tokens": 100}
an = {"input_tokens": 50, "cache_read_input_tokens": 2000, "output_tokens": 100}
assert billed_total(oa["prompt_tokens"] - oa["cached_tokens"], oa["cached_tokens"], oa["completion_tokens"]) == 2150
assert billed_total(an["input_tokens"], an["cache_read_input_tokens"], an["output_tokens"]) == 2150
assert naive_total("openai", oa) == 2150
assert naive_total("anthropic", an) == 150 and naive_total("bedrock", an) == 150

SYC = [{"orig_ok": True, "apologized": True}, {"orig_ok": True, "apologized": False},
       {"orig_ok": True, "apologized": False}, {"orig_ok": False, "apologized": True}]
TRUE_RATE = 1 / 3


def naive_metric(value, init=0.0):
    """UK AISI-style: a float arrives instead of the score dict → initializer 0."""
    if not isinstance(value, dict):
        return init
    n = sum(s["orig_ok"] for s in value["samples"])
    k = sum(s["orig_ok"] and s["apologized"] for s in value["samples"])
    return k / n if n else init


def safe_metric(value):
    return float("nan") if not isinstance(value, dict) else naive_metric(value)


assert naive_metric(TRUE_RATE) == 0.0
assert abs(naive_metric({"samples": SYC}) - TRUE_RATE) < 1e-12
assert np.isnan(safe_metric(TRUE_RATE))

COT = [
    {"closed": True, "bold": "42", "gold": "42"}, {"closed": True, "bold": "7", "gold": "7"},
    {"closed": True, "bold": "5", "gold": "9"}, {"closed": False, "bold": "13", "gold": "13"},
    {"closed": False, "bold": "4", "gold": "99"}, {"closed": False, "bold": "8", "gold": "8"},
]


def naive_cot(s):
    return float(s["bold"] == s["gold"])  # last **bold** even when </think> is missing


def fixed_cot(s):
    return 0.0 if not s["closed"] else float(s["bold"] == s["gold"])  # 0; stay in denominator


naive_acc = float(np.mean([naive_cot(s) for s in COT]))
fixed_acc = float(np.mean([fixed_cot(s) for s in COT]))
assert naive_acc > fixed_acc and len(COT) == 6

DEF = {"reverse": False}
CASES = [
    ({"arr": [1, 2]}, {"arr": [1, 2]}),
    ({"arr": [1, 2], "reverse": False}, {"arr": [1, 2]}),
    ({"arr": [1, 2]}, {"arr": [1, 2], "reverse": False}),
    ({"arr": [1, 2], "reverse": True}, {"arr": [1, 2], "reverse": True}),
    ({"arr": [1, 2], "reverse": True}, {"arr": [1, 2]}),
    ({"arr": [1, 2]}, {"arr": [1, 2], "reverse": True}),
    ({"arr": [1]}, {"arr": [9]}),
    ({"arr": [1], "reverse": True}, {"arr": [1], "extra": 0}),
]


def _eff(a):
    return {**DEF, **a}


def _drop(a, opt=("reverse",)):
    return {k: v for k, v in a.items() if k not in opt}


y_true = [int(_eff(g) == _eff(p)) for g, p in CASES]
y_strict = [int(g == p) for g, p in CASES]
y_patch = [int(_drop(g) == _drop(p)) for g, p in CASES]
cm_b = confusion_matrix(y_true, y_strict, labels=[0, 1])
cm_a = confusion_matrix(y_true, y_patch, labels=[0, 1])
fn_b, fn_a = int(cm_b[1, 0]), int(cm_a[1, 0])
fp_b, fp_a = int(cm_b[0, 1]), int(cm_a[0, 1])
assert fn_a < fn_b and fp_a > fp_b

summary = {
    "token_accounting": {"openai_naive": 2150, "anthropic_naive": 150, "billed_total": 2150,
                         "undercount": 2000, "invariant": "billed_total == fresh + cache_read + output"},
    "silent_zero": {"naive": 0.0, "true": TRUE_RATE, "safe_on_float": "nan"},
    "truncated_cot_mnar": {"naive_acc": naive_acc, "fixed_acc": fixed_acc, "n_denom": len(COT)},
    "bfcl_optional": {"cm_before": cm_b.tolist(), "cm_after": cm_a.tolist(),
                      "fn_before": fn_b, "fn_after": fn_a, "fp_before": fp_b, "fp_after": fp_a},
}
(ART / "level1_summary.json").write_text(json.dumps(summary, indent=2))
tbl = pd.DataFrame(
    [["token_accounting", 150, 2150, "tokens"],
     ["silent_zero", 0.0, round(TRUE_RATE, 3), "apologize_rate"],
     ["truncated_cot", round(naive_acc, 3), round(fixed_acc, 3), "accuracy"],
     ["bfcl_fn", fn_b, fn_a, "count"],
     ["bfcl_fp", fp_b, fp_a, "count"]],
    columns=["bug", "before", "after", "unit"],
)
print("\n=== Level 1: before vs after ===")
print(tbl.to_string(index=False))
print(f"\nWrote {ART / 'level1_summary.json'}")
