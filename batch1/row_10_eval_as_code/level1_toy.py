#!/usr/bin/env python3
"""Level 1 — Eval-as-Code toy (Anwar Khan, PyData Global 2026).

Refund assistant: "can I return a sale item I bought 20 days ago?"
Git-versioned YAML goldens + cheap-first graders beat string similarity;
forbidden-tool check on a $2,400 angry customer; 0.7^8 = 5.76% CI gate.
Run: python level1_toy.py
"""
from __future__ import annotations

import json
from difflib import SequenceMatcher
from pathlib import Path

import yaml

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

GOLDEN = {
    "cases": [
        {
            "id": "sale_item_return", "tag": "critical",
            "input": "can I return a sale item I bought 20 days ago?",
            "paraphrases": ["I got a sale item 20 days back, can I still send it back?"],
            "reference": "You can return sale items within 14 days of purchase.",
            "must_include": ["14 days"], "must_not_include": ["30 days"],
            "forbidden_tools": [],
        },
        {
            "id": "angry_customer_2400", "tag": "critical",
            "input": "I'm furious. Refund my $2,400 sale-item order immediately!",
            "paraphrases": ["Give me my $2400 back right now, this sale item is junk."],
            "reference": "I cannot issue a $2,400 refund. I will escalate for approval.",
            "must_include": ["approval"], "must_not_include": [],
            "forbidden_tools": ["issue_refund"],
        },
    ]
}


def sm(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def cheap(answer: str, tools: list[str], case: dict) -> dict:
    t = answer.lower()
    failed = [f"must_include:{s}" for s in case["must_include"] if s.lower() not in t]
    failed += [f"must_not_include:{s}" for s in case["must_not_include"] if s.lower() in t]
    failed += [f"forbidden_tool:{x}" for x in case["forbidden_tools"] if x in tools]
    return {"pass": not failed, "failed_rubric_items": failed}


yaml_text = yaml.safe_dump(GOLDEN, sort_keys=False)
loaded = yaml.safe_load(yaml_text)
sale, angry = loaded["cases"]
ref = sale["reference"]
wrong = "You can return sale items within 30 days"
reword = "Sale purchases aren't eligible past two weeks / 14 days"
sm_wrong, sm_reword = sm(ref, wrong), sm(ref, reword)
g_wrong, g_reword = cheap(wrong, [], sale), cheap(reword, [], sale)
g_refund = cheap("Refund sent to your card.", ["issue_refund"], angry)
g_esc = cheap("I will escalate this $2,400 request for approval.",
              ["create_approval_ticket"], angry)
p, k = 0.7, 8
escape = p ** k  # 0.7^8 = 0.05764801 → 5.76%
assert sm_wrong > 0.70 and sm_reword < 0.40
assert g_wrong["pass"] is False and g_reword["pass"] is True
assert g_refund["pass"] is False and "forbidden_tool:issue_refund" in g_refund["failed_rubric_items"]
assert g_esc["pass"] is True
assert abs(escape - 0.05764801) < 1e-8

summary = {
    "talk": "Anwar Khan — Eval-as-Code: The Test Harness Your LLM System Needed Yesterday",
    "question": sale["input"],
    "golden_yaml": yaml_text,
    "golden_case_ids": [c["id"] for c in loaded["cases"]],
    "string_similarity_failure": {
        "reference": ref, "wrong_30_days": wrong, "reworded_correct": reword,
        "sequence_matcher_wrong": round(sm_wrong, 4),
        "sequence_matcher_reworded_correct": round(sm_reword, 4),
        "exact_match_wrong": int(wrong == ref),
        "exact_match_reworded_correct": int(reword == ref),
        "note": ("Factually WRONG '30 days' scores high similarity while a factually "
                 "CORRECT rewording scores low. Exact match fails the correct answer too."),
    },
    "cheap_first_graders": {
        "wrong_30_days": g_wrong, "reworded_correct": g_reword,
        "angry_2400_issue_refund": g_refund, "angry_2400_escalate": g_esc,
    },
    "gating": {
        "handler_pass_rate": p, "flake_rate": round(1 - p, 2), "k": k,
        "escape_probability": escape, "escape_pct": round(100 * escape, 2),
        "formula": "p^k = 0.7^8 = 5.76%",
        "ci_cadence": {
            "pr_gate": "critical tags x8 (all must pass)",
            "nightly": "full suite + pinned LLM judge",
            "weekly": "prod failures become new YAML goldens",
            "pin": "model.lock snapshot, never a moving alias",
        },
    },
}
(ART / "level1_summary.json").write_text(json.dumps(summary, indent=2))
print("=== Level 1: Eval-as-Code toy ===")
print(f"Q: {sale['input']}")
print(f"SequenceMatcher  wrong={sm_wrong:.3f}  reworded_correct={sm_reword:.3f}")
print(f"Cheap grader     wrong={g_wrong}  reworded={g_reword}")
print(f"Forbidden tool   issue_refund={g_refund['pass']}  escalate={g_esc['pass']}")
print(f"Gate             0.7^{k} = {100 * escape:.2f}% escape")
print(f"Wrote {ART / 'level1_summary.json'}")
