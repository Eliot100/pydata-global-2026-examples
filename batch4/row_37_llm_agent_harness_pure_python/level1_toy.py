#!/usr/bin/env python3
"""Level 1 toy — naive while-True LLM+tools loop vs a pure-Python harness.

Talk: Bruno Goncalves, "From Loop to Harness — Reliable LLM Agents in Pure
Python" (PyData Global 2026).

A 3-city GeoNames report (Tokyo, Lisbon, Nairobi) is enough to show four
classic failure modes that crash or spin a naive `while True` loop, and how
the harness catches each one *before* a tool runs:

  1. JSON wrapped in markdown fences + a wrong field name
  2. Hallucinated tool name (get_weather / web_search)
  3. Cyclic DAG (A -> B -> A)
  4. Runaway retry loop with no budget cap

LLM messages are deterministic offline stand-ins. GeoNames lookups,
Pydantic v2 validation, DAG checks, and the budget controller are real.

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

from harness import (
    Budget,
    GeoNamesIndex,
    LM,
    LookupCityArgs,
    MemoryStore,
    PlanNode,
    ScriptedTimeout,
    Tracer,
    build_tools,
    count_tokens,
    detect_cycle,
    extract_json,
    naive_loop,
    validate_plan,
    validate_tool_call,
)

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

CITIES = ["Tokyo", "Lisbon", "Nairobi"]


def _scripted_fix(system: str, user: str, role: str, tag: str) -> str:
    """Retry adapter: given a pydantic error, emit a valid LookupCity call."""
    if "TIMEOUT" in tag:
        raise ScriptedTimeout("simulated rate limit")
    if tag == "fix.garbage":
        return "I cannot produce JSON. sorry!!!"
    # Default: a clean typed call the harness can validate.
    return json.dumps({"tool": "LookupCity", "args": {"name": "Tokyo"}})


def main() -> None:
    t0 = time.perf_counter()
    index = GeoNamesIndex()
    mem = MemoryStore()
    tools = build_tools(index, semantic=mem)

    grounded = {}
    for name in CITIES:
        row = index.lookup(name)
        assert row is not None, f"GeoNames missing {name}"
        grounded[name] = {
            "name": row.name,
            "country_code": row.country_code,
            "population": int(row.population),
            "timezone": row.timezone,
            "lat": row.lat,
            "lon": row.lon,
            "geonameid": row.geonameid,
        }

    schemas = {n: tools[n].schema() for n in tools}
    assert "properties" in schemas["LookupCity"]["parameters"]
    assert "name" in schemas["LookupCity"]["parameters"]["properties"]

    # ------------------------------------------------------------------
    # Failure 1 — markdown fences + wrong field name
    # ------------------------------------------------------------------
    messy_f1 = (
        "Sure, I'll look that up!\n"
        "```json\n"
        '{"tool": "LookupCity", "args": {"city_name": "Tokyo"}}\n'
        "```\n"
    )
    naive_f1 = naive_loop([messy_f1], tools)
    parsed_f1, perr_f1 = extract_json(messy_f1)
    assert perr_f1 is None, "fence strip should recover the JSON object"
    assert parsed_f1["args"] == {"city_name": "Tokyo"}
    harness_f1 = validate_tool_call(tools, messy_f1)
    assert harness_f1["ok"] is False
    assert harness_f1["stage"] == "validate"
    err_locs = [tuple(e["loc"]) for e in harness_f1["error"]["errors"]]
    assert ("name",) in err_locs  # Field required
    # Error-as-data goes back to the model; retry emits valid JSON.
    tracer = Tracer()
    budget = Budget()
    lm = LM(_scripted_fix, tracer, budget)
    retry_text = lm.complete(
        system="Fix this tool call. Errors follow.",
        user=json.dumps(harness_f1["error"]),
        role="worker",
        tag="fix.f1",
    )
    harness_f1_retry = validate_tool_call(tools, retry_text)
    assert harness_f1_retry["ok"] is True
    assert harness_f1_retry["args"]["name"] == "Tokyo"
    tokyo = tools["LookupCity"].fn(**harness_f1_retry["args"])
    assert tokyo["found"] and tokyo["population"] == grounded["Tokyo"]["population"]

    # Talk: asking the model to fix broken JSON works ~95% of the time.
    # Twenty scripted malformed payloads; 19 recover (parser or one retry).
    malformed = []
    # 8 fenced + wrong field (validate fail → retry)
    for city in ["Tokyo", "Lisbon", "Nairobi", "Paris", "Cairo", "Mumbai", "Sydney", "Seoul"]:
        malformed.append(
            ("fence_wrong_field", f'```json\n{{"tool":"LookupCity","args":{{"city":"{city}"}}}}\n```')
        )
    # 6 fenced but correct fields (parser recovers, no retry)
    for city in ["Tokyo", "Lisbon", "Nairobi", "Berlin", "Lagos", "Madrid"]:
        malformed.append(
            ("fence_ok_fields", f'```json\n{{"tool":"LookupCity","args":{{"name":"{city}"}}}}\n```')
        )
    # 3 trailing commas / single quotes (parser repair)
    malformed.append(("trailing_comma", '{"tool":"LookupCity","args":{"name":"Tokyo",}}'))
    malformed.append(("single_quotes", "{'tool': 'LookupCity', 'args': {'name': 'Lisbon'}}"))
    malformed.append(
        ("fence_trailing", '```json\n{"tool":"LookupCity","args":{"name":"Nairobi",}}\n```')
    )
    # 2 wrong types
    malformed.append(("wrong_type", '{"tool":"LookupCity","args":{"name":12345}}'))
    malformed.append(
        ("wrong_type_fence", '```\n{"tool":"LookupCity","args":{"name":false}}\n```')
    )
    # 1 unrecoverable garbage even after retry
    malformed.append(("garbage", "HERE IS YOUR ANSWER: Tokyo is big."))

    json_cases = []
    n_recovered = 0
    for kind, payload in malformed:
        first = validate_tool_call(tools, payload)
        recovered = bool(first["ok"])
        used_retry = False
        if not recovered:
            if kind == "garbage":
                retry = lm.complete("fix", payload, role="worker", tag="fix.garbage")
            else:
                retry = lm.complete(
                    "fix",
                    json.dumps(first.get("error", {})),
                    role="worker",
                    tag="fix.json",
                )
            used_retry = True
            second = validate_tool_call(tools, retry)
            recovered = bool(second["ok"])
        json_cases.append(
            {"kind": kind, "recovered": recovered, "used_retry": used_retry, "first_ok": first["ok"]}
        )
        n_recovered += int(recovered)
    json_recovery_rate = n_recovered / len(malformed)
    assert len(malformed) == 20
    assert n_recovered == 19
    assert abs(json_recovery_rate - 0.95) < 1e-9

    # ------------------------------------------------------------------
    # Failure 2 — hallucinated tool
    # ------------------------------------------------------------------
    messy_f2 = json.dumps(
        {"tool": "get_weather", "args": {"city": "Tokyo", "units": "celsius"}}
    )
    naive_f2 = naive_loop([messy_f2], tools)
    assert naive_f2["outcome"] == "crash"
    assert "hallucinated_tool:get_weather" in naive_f2["reason"]
    harness_f2 = validate_tool_call(tools, messy_f2)
    assert harness_f2["ok"] is False and harness_f2["stage"] == "unknown_tool"
    plan_f2 = [
        PlanNode("w", "get_weather", {"city": "Tokyo"}),
        PlanNode("c", "LookupCity", {"name": "Tokyo"}),
    ]
    v_f2 = validate_plan(plan_f2, tools)
    assert v_f2["ok"] is False
    assert any(e["error"] == "unknown_tool" for e in v_f2["errors"])
    # Harness never invokes the missing tool.
    harness_f2_escaped = False

    # ------------------------------------------------------------------
    # Failure 3 — cyclic DAG A -> B -> A
    # ------------------------------------------------------------------
    cycle_nodes = [
        PlanNode("A", "LookupCity", {"name": "Tokyo"}, depends_on=["B"]),
        PlanNode("B", "LookupCity", {"name": "Lisbon"}, depends_on=["A"]),
    ]
    cyc = detect_cycle(cycle_nodes)
    assert cyc is not None
    v_f3 = validate_plan(cycle_nodes, tools)
    assert v_f3["ok"] is False
    assert any(e["error"] == "cycle" for e in v_f3["errors"])
    naive_f3 = naive_loop(["__CYCLE__"] * 20, tools, max_steps=12)
    assert naive_f3["outcome"] == "runaway"
    # Replan without the cycle — two independent lookups (wave 0).
    acyclic = [
        PlanNode("A", "LookupCity", {"name": "Tokyo"}),
        PlanNode("B", "LookupCity", {"name": "Lisbon"}),
        PlanNode("C", "LookupCity", {"name": "Nairobi"}),
    ]
    v_ok = validate_plan(acyclic, tools)
    assert v_ok["ok"] is True

    # ------------------------------------------------------------------
    # Failure 4 — runaway retries, no budget cap vs pressure halt at 1.0
    # ------------------------------------------------------------------
    naive_f4 = naive_loop(["__TIMEOUT__"] * 50, tools, max_steps=12)
    assert naive_f4["outcome"] == "runaway"
    assert naive_f4["n_timeouts"] >= 12

    tight = Budget(time_s=1.0, tokens=400, steps=5)
    tight.used_tokens = 400  # pressure == 1.0 on the token axis
    assert tight.pressure() >= 1.0
    assert tight.action() == "halt"
    # Comfortable / skip-optional / skip-LLM thresholds from the talk.
    b_full = Budget(time_s=10, tokens=10_000, steps=50)
    assert b_full.action() == "full"
    b_opt = Budget(time_s=10, tokens=10_000, steps=50)
    b_opt.used_tokens = 5_000
    assert abs(b_opt.pressure() - 0.5) < 1e-9
    assert b_opt.action() == "skip_optional"
    b_llm = Budget(time_s=10, tokens=10_000, steps=50)
    b_llm.used_tokens = 8_000
    assert abs(b_llm.pressure() - 0.8) < 1e-9
    assert b_llm.action() == "skip_llm"

    # Timeout then retry via LM.complete (single wrapper records the span).
    n_timeouts_harness = 0
    recovered_timeout = False
    for attempt in range(3):
        try:
            if attempt == 0:
                lm.complete("sys", "user", role="planner", tag="TIMEOUT.plan")
            else:
                lm.complete("sys", "user", role="planner", tag="plan.retry")
                recovered_timeout = True
                break
        except ScriptedTimeout:
            n_timeouts_harness += 1
    assert n_timeouts_harness == 1 and recovered_timeout

    # ------------------------------------------------------------------
    # Happy path: typed lookups for the three talk cities
    # ------------------------------------------------------------------
    report_facts = []
    for name in CITIES:
        out = tools["LookupCity"].fn(name=name)
        assert out["found"]
        tz = tools["GetTimezoneOffset"].fn(timezone=out["timezone"])
        report_facts.append(
            f"{out['name']} ({out['country_code']}) pop={out['population']:,} "
            f"tz={out['timezone']} UTC{tz['utc_offset_hours']:+.1f}"
        )
    report = tools["FormatReport"].fn(title="Tokyo / Lisbon / Nairobi", facts=report_facts)
    assert report["n_facts"] == 3
    assert "Tokyo" in report["report"] and "Lisbon" in report["report"]

    # Cheap assertions the talk puts *before* any critic LLM call.
    for name, g in grounded.items():
        assert g["population"] >= 15_000
        assert -90 <= g["lat"] <= 90

    elapsed = time.perf_counter() - t0
    summary = {
        "talk": "Bruno Goncalves — From Loop to Harness — Reliable LLM Agents in Pure Python — PyData Global 2026",
        "llm_calls": "deterministic offline stand-ins (no live API)",
        "real": "GeoNames cities15000, Pydantic v2 model_validate, DAG validator, budget controller",
        "n_geonames_cities": index.n_cities(),
        "n_geonames_countries": index.n_countries(),
        "cities": grounded,
        "tool_schema_lookupcity_keys": sorted(
            schemas["LookupCity"]["parameters"]["properties"].keys()
        ),
        "failures": {
            "markdown_wrong_field": {
                "naive_outcome": naive_f1["outcome"],
                "naive_reason": naive_f1.get("reason"),
                "harness_first_ok": harness_f1["ok"],
                "harness_first_stage": harness_f1["stage"],
                "harness_retry_ok": harness_f1_retry["ok"],
                "pydantic_missing_field": "name",
                "llm_sent_field": "city_name",
                "fenced": True,
                "tokyo_population_after_fix": tokyo["population"],
            },
            "hallucinated_tool": {
                "naive_outcome": naive_f2["outcome"],
                "naive_reason": naive_f2.get("reason"),
                "harness_stage": harness_f2["stage"],
                "harness_unknown_tool": harness_f2["error"]["tool"],
                "plan_rejected": (not v_f2["ok"]),
                "tool_escaped_to_execution": harness_f2_escaped,
            },
            "cyclic_dag": {
                "naive_outcome": naive_f3["outcome"],
                "naive_steps": naive_f3["steps"],
                "cycle_path": cyc,
                "plan_rejected": (not v_f3["ok"]),
                "acyclic_plan_ok": v_ok["ok"],
            },
            "runaway_retry": {
                "naive_outcome": naive_f4["outcome"],
                "naive_steps": naive_f4["steps"],
                "naive_timeouts": naive_f4["n_timeouts"],
                "harness_timeouts_retried": n_timeouts_harness,
                "harness_timeout_recovered": recovered_timeout,
                "budget_pressure_at_halt": tight.pressure(),
                "budget_action_at_halt": tight.action(),
            },
        },
        "json_repair": {
            "n_malformed": len(malformed),
            "n_recovered": n_recovered,
            "recovery_rate": json_recovery_rate,
            "talk_claimed_recovery_rate": 0.95,
            "n_unrecoverable": 1,
            "cases": json_cases,
            "note": (
                "Parser + one scripted retry after pydantic error-as-data. "
                "19/20 recovered; the talk quotes ~95% for this path."
            ),
        },
        "budget_thresholds": {
            "skip_optional": 0.5,
            "skip_llm": 0.8,
            "halt": 1.0,
            "action_at_0": "full",
            "action_at_0.5": b_opt.action(),
            "action_at_0.8": b_llm.action(),
            "action_at_1.0": tight.action(),
        },
        "happy_path_report_excerpt": report["report"][:400],
        "runtime_s": round(elapsed, 3),
    }

    # Final assertions matching the talk's four fixes.
    assert naive_f1["outcome"] == "crash"
    assert harness_f1_retry["ok"]
    assert naive_f2["outcome"] == "crash"
    assert harness_f2_escaped is False
    assert naive_f3["outcome"] == "runaway"
    assert v_f3["ok"] is False
    assert naive_f4["outcome"] == "runaway"
    assert tight.action() == "halt"
    assert index.n_cities() == 34_298

    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== level1_toy ===")
    print(f"GeoNames cities: {index.n_cities()}  countries: {index.n_countries()}")
    print(
        "Tokyo {:,}  Lisbon {:,}  Nairobi {:,}".format(
            grounded["Tokyo"]["population"],
            grounded["Lisbon"]["population"],
            grounded["Nairobi"]["population"],
        )
    )
    print(
        "F1 fences+wrong field  naive={}  harness retry ok={}".format(
            naive_f1["outcome"], harness_f1_retry["ok"]
        )
    )
    print(
        "F2 hallucinated tool   naive={}  harness rejected {}".format(
            naive_f2["outcome"], harness_f2["error"]["tool"]
        )
    )
    print(
        "F3 cyclic DAG          naive={}  harness rejected cycle {}".format(
            naive_f3["outcome"], cyc
        )
    )
    print(
        "F4 runaway retries     naive={} steps={}  harness halt at pressure {:.1f}".format(
            naive_f4["outcome"], naive_f4["steps"], tight.pressure()
        )
    )
    print(
        f"JSON recovery: {n_recovered}/{len(malformed)} = {json_recovery_rate:.0%} "
        f"(talk ~95%)"
    )
    print(f"Wrote {out}")
    print(f"elapsed_s={elapsed:.3f}")


if __name__ == "__main__":
    main()
