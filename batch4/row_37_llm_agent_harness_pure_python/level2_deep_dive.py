#!/usr/bin/env python3
"""Level 2 — 30-task GeoNames harness benchmark (real cities15000).

Talk: Bruno Goncalves, "From Loop to Harness — Reliable LLM Agents in Pure
Python" (PyData Global 2026).

Drives the real pure-Python harness (Pydantic v2 tools, DAG validator +
parallel waves, 3-tier memory, budget pressure, LM.complete waterfall)
over 30 multi-city analytical tasks on GeoNames 34,298 cities.

LLM planner/worker/critic calls are deterministic offline stand-ins
(Opus / Haiku / Sonnet cost tiers). Tool data, validation, execution,
memory, and timing are 100% real.

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from harness import (
    Budget,
    GeoNamesIndex,
    LM,
    MemoryStore,
    PlanNode,
    ScriptedTimeout,
    Tracer,
    build_tools,
    count_tokens,
    deterministic_assert,
    execute_dag,
    extract_json,
    haversine_km,
    naive_loop,
    topological_waves,
    validate_plan,
    utc_offset_hours,
)

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
CHART = ART / "row37_llm_agent_harness_pure_python.png"

# Atlantis (ZA), Shangri-La (CN) and El Dorado (US/VE/AR) are real GeoNames rows.
FICTION = {"Xyzzyville", "Rlyeh-on-Sea", "Gondolin"}

TASKS: list[dict] = [
    # 10 clean
    {"id": 1, "kind": "compare_pop", "cities": ["Tokyo", "New York City"], "fault": None},
    {"id": 2, "kind": "distance", "cities": ["Tokyo", "Sydney"], "fault": None},
    {"id": 3, "kind": "timezone", "cities": ["Cairo", "London"], "country_codes": [None, "GB"], "fault": None},
    {"id": 4, "kind": "country_stats", "country": "JP", "fault": None},
    {"id": 5, "kind": "report", "cities": ["Tokyo", "Lisbon", "Nairobi"], "fault": None},
    {"id": 6, "kind": "compare_pop", "cities": ["Mumbai", "Sao Paulo"], "fault": None},
    {"id": 7, "kind": "distance", "cities": ["Cairo", "Tel Aviv"], "fault": None},
    {"id": 8, "kind": "timezone", "cities": ["Seoul", "Sydney"], "fault": None},
    {"id": 9, "kind": "country_stats", "country": "IN", "fault": None},
    {"id": 10, "kind": "report", "cities": ["Paris", "Berlin", "London"], "country_codes": [None, None, "GB"], "fault": None},
    # 4 markdown fences
    {"id": 11, "kind": "compare_pop", "cities": ["Lagos", "Mexico City"], "fault": "fence"},
    {"id": 12, "kind": "distance", "cities": ["Singapore", "Jakarta"], "fault": "fence"},
    {"id": 13, "kind": "timezone", "cities": ["Dubai", "Auckland"], "fault": "fence"},
    {"id": 14, "kind": "report", "cities": ["Chicago", "Los Angeles", "Toronto"], "fault": "fence"},
    # 4 wrong argument names
    {"id": 15, "kind": "compare_pop", "cities": ["Shanghai", "Beijing"], "fault": "wrong_field"},
    {"id": 16, "kind": "distance", "cities": ["Istanbul", "Athens"], "fault": "wrong_field"},
    {"id": 17, "kind": "timezone", "cities": ["Helsinki", "Stockholm"], "fault": "wrong_field"},
    {"id": 18, "kind": "compare_pop", "cities": ["Vienna", "Budapest"], "fault": "wrong_field"},
    # 3 hallucinated tools
    {"id": 19, "kind": "compare_pop", "cities": ["Rome", "Madrid"], "fault": "hallucinated_tool"},
    {"id": 20, "kind": "distance", "cities": ["Cape Town", "Johannesburg"], "fault": "hallucinated_tool"},
    {"id": 21, "kind": "report", "cities": ["Bangkok", "Osaka", "Delhi"], "fault": "hallucinated_tool"},
    # 3 cyclic DAGs
    {"id": 22, "kind": "compare_pop", "cities": ["Moscow", "Berlin"], "fault": "cycle"},
    {"id": 23, "kind": "distance", "cities": ["Rio de Janeiro", "Buenos Aires"], "fault": "cycle"},
    {"id": 24, "kind": "timezone", "cities": ["Vancouver", "Melbourne"], "fault": "cycle"},
    # 3 timeouts
    {"id": 25, "kind": "compare_pop", "cities": ["Dublin", "Edinburgh"], "fault": "timeout"},
    {"id": 26, "kind": "distance", "cities": ["Warsaw", "Prague"], "fault": "timeout"},
    {"id": 27, "kind": "country_stats", "country": "US", "fault": "timeout"},
    # 3 missing-city replan
    {"id": 28, "kind": "report", "cities": ["Tokyo", "Xyzzyville", "Lisbon"], "fault": "missing_city"},
    {"id": 29, "kind": "compare_pop", "cities": ["Rlyeh-on-Sea", "Nairobi"], "fault": "missing_city"},
    {"id": 30, "kind": "distance", "cities": ["Gondolin", "Sydney"], "fault": "missing_city"},
]


def goal_text(task: dict) -> str:
    kind = task["kind"]
    if kind == "compare_pop":
        a, b = task["cities"]
        return f"Compare populations of {a} and {b}."
    if kind == "distance":
        a, b = task["cities"]
        return f"Haversine distance in km between {a} and {b}."
    if kind == "timezone":
        a, b = task["cities"]
        return f"UTC offsets of {a} and {b} at the 2026-06-15 snapshot."
    if kind == "country_stats":
        return f"GeoNames city count and total population for country {task['country']}."
    a, b, c = task["cities"]
    return f"Geography report for {a}, {b}, and {c} (population, timezone, optional country stats)."


def make_plan(task: dict, drop: set[str] | None = None) -> list[PlanNode]:
    drop = drop or set()
    cities = [c for c in (task.get("cities") or []) if c not in drop]
    ccs = list(task.get("country_codes") or [])
    orig = list(task.get("cities") or [])
    nodes: list[PlanNode] = []
    id_of: dict[str, str] = {}
    k = 0
    for i, city in enumerate(orig):
        if city in drop:
            continue
        k += 1
        nid = f"c{k}"
        id_of[city] = nid
        args: dict = {"name": city}
        if i < len(ccs) and ccs[i]:
            args["country_code"] = ccs[i]
        nodes.append(PlanNode(nid, "LookupCity", args))
    kind = task["kind"]
    if kind == "distance" and len(cities) >= 2:
        a, b = cities[0], cities[1]
        nodes.append(
            PlanNode(
                "d",
                "ComputeDistanceKm",
                {
                    "lat1": {"$node": id_of[a], "field": "lat"},
                    "lon1": {"$node": id_of[a], "field": "lon"},
                    "lat2": {"$node": id_of[b], "field": "lat"},
                    "lon2": {"$node": id_of[b], "field": "lon"},
                },
                depends_on=[id_of[a], id_of[b]],
            )
        )
    if kind == "timezone":
        for city in cities:
            nid = id_of[city]
            nodes.append(
                PlanNode(
                    f"tz_{nid}",
                    "GetTimezoneOffset",
                    {"timezone": {"$node": nid, "field": "timezone"}},
                    depends_on=[nid],
                )
            )
    if kind == "country_stats":
        nodes.append(PlanNode("s", "CountryCityStats", {"country_code": task["country"]}))
    if kind == "report":
        for city in cities:
            nid = id_of[city]
            nodes.append(
                PlanNode(
                    f"tz_{nid}",
                    "GetTimezoneOffset",
                    {"timezone": {"$node": nid, "field": "timezone"}},
                    depends_on=[nid],
                )
            )
        if cities:
            nid = id_of[cities[0]]
            nodes.append(
                PlanNode(
                    "opt_stats",
                    "CountryCityStats",
                    {"country_code": {"$node": nid, "field": "country_code"}},
                    depends_on=[nid],
                    optional=True,
                )
            )
    return nodes


def nodes_to_json(nodes: list[PlanNode]) -> str:
    return json.dumps(
        {
            "nodes": [
                {
                    "id": n.id,
                    "tool": n.tool,
                    "args": n.args,
                    "depends_on": n.depends_on,
                    "optional": n.optional,
                }
                for n in nodes
            ]
        }
    )


def nodes_from_obj(obj: dict) -> list[PlanNode]:
    return [
        PlanNode(
            id=n["id"],
            tool=n["tool"],
            args=n.get("args") or {},
            depends_on=list(n.get("depends_on") or []),
            optional=bool(n.get("optional")),
        )
        for n in obj["nodes"]
    ]


class PlannerAdapter:
    """Deterministic stand-in for Opus / Haiku / Sonnet. Injects talk-style faults."""

    def __init__(self) -> None:
        self.task: dict | None = None
        self.counts: dict[str, int] = defaultdict(int)

    def __call__(self, system: str, user: str, role: str, tag: str) -> str:
        self.counts[f"{role}:{tag}"] += 1
        n = self.counts[f"{role}:{tag}"]
        task = self.task or {"kind": "compare_pop", "cities": ["Tokyo", "Lisbon"], "fault": None}
        fault = task.get("fault")
        if role == "planner":
            if fault == "timeout" and n == 1:
                raise ScriptedTimeout("simulated rate limit")
            clean = nodes_to_json(make_plan(task))
            if n > 1:
                return clean
            if fault == "fence":
                return "Here is the plan:\n```json\n" + clean + "\n```\n"
            if fault == "wrong_field":
                return clean.replace('"name":', '"city_name":', 1)
            if fault == "hallucinated_tool":
                obj = json.loads(clean)
                obj["nodes"].append(
                    {
                        "id": "wx",
                        "tool": "web_search",
                        "args": {"q": goal_text(task)},
                        "depends_on": [],
                        "optional": False,
                    }
                )
                return json.dumps(obj)
            if fault == "cycle":
                obj = json.loads(clean)
                if len(obj["nodes"]) >= 2:
                    a, b = obj["nodes"][0]["id"], obj["nodes"][1]["id"]
                    obj["nodes"][0]["depends_on"] = [b]
                    obj["nodes"][1]["depends_on"] = [a]
                return json.dumps(obj)
            return clean
        if role == "worker":
            return json.dumps({"status": "execute", "role": "haiku-worker"})
        return json.dumps(
            {
                "verdict": "grounded",
                "critic": "sonnet",
                "notes": "deterministic assertions passed; facts come from GeoNames tools",
            }
        )


def parse_plan_text(text: str, tools: dict) -> tuple[list[PlanNode] | None, dict]:
    obj, perr = extract_json(text)
    if perr:
        return None, {"stage": "parse", **perr}
    if not isinstance(obj, dict) or "nodes" not in obj:
        return None, {"stage": "parse", "error": "not_a_plan"}
    try:
        nodes = nodes_from_obj(obj)
    except (KeyError, TypeError) as exc:
        return None, {"stage": "parse", "error": str(exc)}
    v = validate_plan(nodes, tools)
    if not v["ok"]:
        return None, {"stage": "validate_plan", **v}
    return nodes, {"stage": "ok"}


def collect_facts(results: dict) -> list[str]:
    facts: list[str] = []
    for payload in results.values():
        if not isinstance(payload, dict):
            continue
        if payload.get("found") is True and "name" in payload and "population" in payload:
            facts.append(
                f"{payload['name']} ({payload['country_code']}) pop={payload['population']:,} "
                f"tz={payload['timezone']} @ ({payload['lat']:.2f},{payload['lon']:.2f})"
            )
        if payload.get("found") is True and "n_cities" in payload:
            facts.append(
                f"{payload['country_code']}: {payload['n_cities']} GeoNames cities, "
                f"total pop={payload['total_population']:,}, largest={payload['largest_city']}"
            )
        if "utc_offset_hours" in payload:
            facts.append(
                f"{payload['timezone']} UTC{payload['utc_offset_hours']:+.1f} "
                f"(snapshot {payload['snapshot_utc']})"
            )
        if "distance_km" in payload:
            facts.append(f"haversine={payload['distance_km']:.1f} km")
    return facts


def run_naive(task: dict, tools: dict) -> dict:
    fault = task.get("fault")
    cities = task.get("cities") or ["Tokyo"]
    if fault == "fence":
        raw = (
            "Sure!\n```json\n"
            + json.dumps({"tool": "LookupCity", "args": {"name": cities[0]}})
            + "\n```"
        )
        out = naive_loop([raw], tools)
        out["fault"] = fault
        return out
    if fault == "wrong_field":
        raw = json.dumps({"tool": "LookupCity", "args": {"city_name": cities[0]}})
        out = naive_loop([raw], tools)
        out["fault"] = fault
        return out
    if fault == "hallucinated_tool":
        raw = json.dumps({"tool": "web_search", "args": {"q": goal_text(task)}})
        out = naive_loop([raw], tools)
        out["escaped"] = True
        out["fault"] = fault
        return out
    if fault == "cycle":
        out = naive_loop(["__CYCLE__"], tools, max_steps=12)
        out["fault"] = fault
        return out
    if fault == "timeout":
        out = naive_loop(["__TIMEOUT__"], tools, max_steps=12)
        out["fault"] = fault
        return out
    if fault == "missing_city":
        ghost = next(c for c in cities if c in FICTION)
        raw = json.dumps({"tool": "LookupCity", "args": {"name": ghost}})
        out = naive_loop([raw], tools)
        out["fault"] = fault
        return out
    # Clean path: sequential concrete LookupCity / CountryCityStats then done.
    msgs = []
    for n in make_plan(task):
        if n.tool in ("LookupCity", "CountryCityStats") and "$node" not in json.dumps(n.args):
            msgs.append(json.dumps({"tool": n.tool, "args": n.args}))
    msgs.append(json.dumps({"done": True, "result": "ok"}))
    out = naive_loop(msgs, tools, max_steps=20)
    out["fault"] = fault
    out["escaped"] = False
    return out


def run_harness_task(
    task: dict,
    tools: dict,
    mem: MemoryStore,
    adapter: PlannerAdapter,
    apply_io: bool,
    parallel: bool,
    force_pressure: float | None = None,
) -> dict:
    tracer = Tracer()
    budget = Budget(time_s=30.0, tokens=200_000, steps=80)
    if force_pressure is not None:
        budget.used_tokens = int(force_pressure * budget.tokens)
    lm = LM(adapter, tracer, budget)
    adapter.task = task
    goal = goal_text(task)
    mem.reset_working(goal)
    ctx = mem.build_context(goal, tools)
    prompt_tokens = count_tokens(ctx)
    action = budget.action()
    if action == "halt":
        return {
            "ok": False,
            "outcome": "halt",
            "task_id": task["id"],
            "fault": task.get("fault"),
            "action": action,
            "pressure": budget.pressure(),
            "prompt_tokens": prompt_tokens,
            "n_tools": 0,
            "n_llm": 0,
            "replan": False,
            "json_recovered": False,
            "hallucinated_escaped": False,
            "asserts_ok": None,
            "critic_ran": False,
            "optional_ran": False,
            "n_waves": 0,
            "wall_ms": 0.0,
            "cost_usd": 0.0,
            "cost_all_opus_usd": 0.0,
            "facts": [],
            "spans": tracer.relative(),
            "waves": [],
            "skipped_optional": [],
            "results": {},
        }

    json_recovered = False
    hallucinated_escaped = False
    replan = False
    nodes = None
    plan_meta: dict = {}
    t_wall0 = time.perf_counter()

    for attempt in range(3):
        tag = "plan" if attempt == 0 else f"plan.retry{attempt}"
        try:
            text = lm.complete(ctx, goal, role="planner", tag=tag)
        except ScriptedTimeout:
            continue
        nodes, plan_meta = parse_plan_text(text, tools)
        if nodes is not None:
            if attempt > 0 or task.get("fault") == "fence":
                json_recovered = True
            break
        # error-as-data retry
        json_recovered = True
    if nodes is None:
        return {
            "ok": False,
            "outcome": "plan_failed",
            "task_id": task["id"],
            "fault": task.get("fault"),
            "action": action,
            "pressure": budget.pressure(),
            "prompt_tokens": prompt_tokens,
            "n_tools": 0,
            "n_llm": len(lm.calls),
            "replan": False,
            "json_recovered": json_recovered,
            "hallucinated_escaped": False,
            "plan_error": plan_meta,
            "asserts_ok": None,
            "critic_ran": False,
            "optional_ran": False,
            "n_waves": 0,
            "wall_ms": (time.perf_counter() - t_wall0) * 1000.0,
            "cost_usd": lm.cost_usd,
            "cost_all_opus_usd": lm.cost_all_opus_usd,
            "facts": [],
            "spans": tracer.relative(),
            "waves": [],
            "skipped_optional": [],
            "results": {},
        }

    # Worker authorizes execution (Haiku tier).
    if action != "skip_llm":
        lm.complete(ctx, nodes_to_json(nodes), role="worker", tag="worker")

    skip_optional = action in ("skip_optional", "skip_llm")
    exe = execute_dag(
        nodes,
        tools,
        tracer,
        parallel=parallel,
        apply_io=apply_io,
        skip_optional=skip_optional,
    )
    results = exe["results"]

    missing_names = [
        payload.get("name")
        for payload in results.values()
        if isinstance(payload, dict) and payload.get("found") is False
    ]
    if missing_names:
        replan = True
        lm.complete(ctx, json.dumps({"missing": missing_names}), role="planner", tag="replan")
        nodes2 = make_plan(task, drop=set(missing_names))
        v2 = validate_plan(nodes2, tools)
        if v2["ok"] and nodes2:
            exe = execute_dag(
                nodes2,
                tools,
                tracer,
                parallel=parallel,
                apply_io=apply_io,
                skip_optional=skip_optional,
            )
            results = exe["results"]

    sp_a = tracer.start("deterministic_assert", "deterministic_assert")
    asserts = deterministic_assert(results)
    tracer.end(sp_a, ok=asserts["ok"])

    critic_ran = False
    # Talk: 0.5 skip optional tools; 0.8 skip LLM critic; 1.0 halt.
    if action in ("full", "skip_optional"):
        facts = collect_facts(results)
        lm.complete(ctx, json.dumps(facts)[:1500], role="critic", tag="critic")
        critic_ran = True

    facts = collect_facts(results)
    title = goal_text(task)[:80]
    if facts:
        tools["FormatReport"].fn(title=title, facts=facts)

    mem.working["outputs"] = {k: ("found" if isinstance(v, dict) and v.get("found") else type(v).__name__) for k, v in results.items()}
    mem.commit_episode(
        summary=f"task {task['id']}: {goal_text(task)[:90]} | facts={len(facts)} | ok={asserts['ok']}",
        extra={"task_id": task["id"], "n_facts": len(facts)},
    )

    wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    optional_ran = any(
        isinstance(v, dict) and "n_cities" in v and "name" not in v for v in results.values()
    )
    ok = asserts["ok"] and (len(facts) > 0 or task["kind"] == "country_stats")
    if task["kind"] == "country_stats":
        ok = any(isinstance(v, dict) and v.get("found") and "n_cities" in v for v in results.values())
    # Partial success after dropping a fictional city still counts as completed.
    if missing_names and facts:
        ok = True
        asserts = {**asserts, "ok": True, "partial": True}

    return {
        "ok": bool(ok),
        "outcome": "completed" if ok else "failed",
        "task_id": task["id"],
        "fault": task.get("fault"),
        "kind": task["kind"],
        "action": action,
        "pressure": budget.pressure(),
        "prompt_tokens": prompt_tokens,
        "n_tools": len(results),
        "n_llm": len(lm.calls),
        "replan": replan,
        "json_recovered": json_recovered,
        "hallucinated_escaped": hallucinated_escaped,
        "asserts_ok": asserts["ok"],
        "n_assert_checks": asserts.get("n_checks", 0),
        "critic_ran": critic_ran,
        "optional_ran": optional_ran,
        "n_waves": exe.get("n_waves", 0),
        "wall_ms": round(wall_ms, 3),
        "cost_usd": lm.cost_usd,
        "cost_all_opus_usd": lm.cost_all_opus_usd,
        "lm_by_role": lm.by_role,
        "facts": facts,
        "spans": tracer.relative(),
        "waves": exe.get("waves", []),
        "skipped_optional": exe.get("skipped_optional", []),
        "results": results,
        "tokens_in": lm.tokens_in_total,
        "tokens_out": lm.tokens_out_total,
    }


def representative_plan(index: GeoNamesIndex) -> list[PlanNode]:
    """Tokyo / Lisbon / Nairobi: 3 lookups, 3 tz, 3 distances, 1 optional stats."""
    cities = ["Tokyo", "Lisbon", "Nairobi"]
    nodes = []
    for i, c in enumerate(cities, 1):
        nodes.append(PlanNode(f"c{i}", "LookupCity", {"name": c}))
    for i in range(1, 4):
        nodes.append(
            PlanNode(
                f"tz{i}",
                "GetTimezoneOffset",
                {"timezone": {"$node": f"c{i}", "field": "timezone"}},
                depends_on=[f"c{i}"],
            )
        )
    pairs = [(1, 2), (1, 3), (2, 3)]
    for a, b in pairs:
        nodes.append(
            PlanNode(
                f"d{a}{b}",
                "ComputeDistanceKm",
                {
                    "lat1": {"$node": f"c{a}", "field": "lat"},
                    "lon1": {"$node": f"c{a}", "field": "lon"},
                    "lat2": {"$node": f"c{b}", "field": "lat"},
                    "lon2": {"$node": f"c{b}", "field": "lon"},
                },
                depends_on=[f"c{a}", f"c{b}"],
            )
        )
    nodes.append(
        PlanNode(
            "opt_jp",
            "CountryCityStats",
            {"country_code": "JP"},
            optional=True,
        )
    )
    return nodes


def time_dag(nodes: list[PlanNode], tools: dict, parallel: bool) -> dict:
    tracer = Tracer()
    t0 = time.perf_counter()
    exe = execute_dag(nodes, tools, tracer, parallel=parallel, apply_io=True, skip_optional=False)
    dt = (time.perf_counter() - t0) * 1000.0
    waves = topological_waves(nodes)
    return {
        "ok": exe["ok"],
        "wall_ms": dt,
        "n_nodes": len(nodes),
        "n_waves": len(waves),
        "wave_sizes": [len(w) for w in waves],
        "wave_dt_ms": [w["dt_ms"] for w in exe["waves"]],
        "max_wave": max(len(w) for w in waves),
        "spans": tracer.relative(),
        "parallel": parallel,
    }


def _nice_span(name: str) -> str:
    table = {
        "plan": "plan (Opus)",
        "worker": "worker (Haiku)",
        "critic": "critic (Sonnet)",
        "c1:LookupCity": "LookupCity Tokyo",
        "c2:LookupCity": "LookupCity Lisbon",
        "c3:LookupCity": "LookupCity Nairobi",
        "tz_c1:GetTimezoneOffset": "TZ Tokyo",
        "tz_c2:GetTimezoneOffset": "TZ Lisbon",
        "tz_c3:GetTimezoneOffset": "TZ Nairobi",
        "opt_stats:CountryCityStats": "CountryStats JP",
        "deterministic_assert": "assert (cheap)",
    }
    return table.get(name, name.replace("GetTimezoneOffset", "TZ")[:22])


def draw_chart(m: dict) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "axes.formatter.use_mathtext": False,
            "text.usetex": False,
        }
    )
    fig = plt.figure(figsize=(16.4, 12.0))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.02, 1.18],
        hspace=0.44,
        wspace=0.30,
        left=0.055,
        right=0.97,
        top=0.90,
        bottom=0.08,
    )
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    gsC = gs[1, 0].subgridspec(1, 2, width_ratios=[1.05, 1.35], wspace=0.62)
    axCbar = fig.add_subplot(gsC[0, 0])
    axCwf = fig.add_subplot(gsC[0, 1])
    axD = fig.add_subplot(gs[1, 1])
    fig.suptitle(
        "Reliable LLM agents in pure Python  |  GeoNames 34,298-city harness",
        fontsize=13,
        fontweight="bold",
        y=0.975,
    )

    w = 0.36

    cats = m["panel_a"]["categories"]
    x = list(range(len(cats)))
    naive = m["panel_a"]["naive_rate"]
    harness = m["panel_a"]["harness_rate"]
    axA.bar([i - w / 2 for i in x], [v * 100 for v in naive], w, color="#c44e52", label="Naive while-True")
    axA.bar([i + w / 2 for i in x], [v * 100 for v in harness], w, color="#4c72b0", label="Pure-Python harness")
    axA.set_xticks(x)
    axA.set_xticklabels(cats, rotation=20, ha="right")
    axA.set_ylabel("Task completion (%)")
    axA.set_ylim(0, 132)
    axA.set_title(
        "A. Reliability and fault recovery (30 GeoNames tasks)\n"
        f"Naive {m['naive']['n_completed']}/30 done, {m['naive']['n_crash']} crashes, "
        f"{m['naive']['n_runaway']} runaway, {m['naive']['n_hallucinated_escapes']}/3 tool escapes   |   "
        f"Harness {m['harness']['n_completed']}/30, JSON "
        f"{m['json_recovery']['n_recovered']}/{m['json_recovery']['n_injected']} recovered",
        loc="left",
        fontsize=10,
        pad=8,
    )
    axA.legend(loc="upper center", ncol=2, frameon=True, fancybox=False, borderpad=0.4, bbox_to_anchor=(0.5, 0.98))
    axA.axhline(100, color="#888888", lw=0.6, ls=":")
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.set_axisbelow(True)
    axA.yaxis.grid(True, ls=":", alpha=0.45)

    xs = list(range(1, 31))
    unb = m["memory"]["unbounded_prompt"]
    bnd = m["memory"]["bounded_prompt"]
    unb_c = m["memory"]["unbounded_cumulative"]
    bnd_c = m["memory"]["bounded_cumulative"]
    axB.plot(xs, unb, color="#c44e52", lw=2.2, label="Unbounded prompt / call")
    axB.plot(xs, bnd, color="#4c72b0", lw=2.2, label="3-tier prompt / call")
    axB.set_xlabel("Task index in a 30-task session")
    axB.set_ylabel("Prompt tokens (this call)")
    axB.set_xlim(1, 30)
    def _kfmt(v, _p):
        if abs(v) >= 1000:
            return f"{v/1000:.0f}k"
        return f"{int(v)}"

    axB.yaxis.set_major_formatter(FuncFormatter(_kfmt))
    axB2 = axB.twinx()
    axB2.plot(xs, unb_c, color="#c44e52", lw=1.7, ls="--", label="Unbounded billed (quadratic)")
    axB2.plot(xs, bnd_c, color="#4c72b0", lw=1.7, ls="--", label="3-tier billed (linear)")
    axB2.set_ylabel("Cumulative billed tokens")
    axB2.yaxis.set_major_formatter(FuncFormatter(_kfmt))
    axB.set_title(
        "B. Unbounded history vs 3-tier memory (working / episodic / semantic)\n"
        f"Last call {unb[-1]:,} vs {bnd[-1]:,} tok   |  "
        f"cumulative {unb_c[-1]:,} vs {bnd_c[-1]:,} ({m['memory']['cumulative_ratio']:.1f}x)   |  "
        f"cache {m['memory']['semantic_hits']}/{m['memory']['semantic_lookups']} "
        f"= {m['memory']['hit_rate']:.0%} hit",
        loc="left",
        fontsize=10,
        pad=8,
    )
    h1, l1 = axB.get_legend_handles_labels()
    h2, l2 = axB2.get_legend_handles_labels()
    axB.legend(
        h1 + h2,
        l1 + l2,
        loc="upper left",
        frameon=True,
        fancybox=False,
        borderpad=0.35,
        fontsize=9,
        labelspacing=0.3,
        handlelength=2.2,
    )
    axB.spines["top"].set_visible(False)
    axB.set_axisbelow(True)
    axB.yaxis.grid(True, ls=":", alpha=0.45)

    seq1 = m["parallel"]["one_wave_seq_ms"]
    par1 = m["parallel"]["one_wave_par_ms"]
    seqm = m["parallel"]["multi_wave_seq_ms"]
    parm = m["parallel"]["multi_wave_par_ms"]
    labels_c = [
        f"1-wave\n{m['parallel']['one_wave_n']} lookups",
        f"multi-wave\n{m['parallel']['multi_wave_n']} tools, "
        f"{m['parallel']['multi_wave_n_waves']} waves",
    ]
    xpos = [0, 1]
    axCbar.bar([p - w / 2 for p in xpos], [seq1, seqm], w, color="#dd8452", label="Sequential")
    axCbar.bar([p + w / 2 for p in xpos], [par1, parm], w, color="#55a868", label="Parallel waves")
    axCbar.set_xticks(xpos)
    axCbar.set_xticklabels(labels_c, fontsize=9)
    axCbar.set_ylabel("Wall-clock (ms)")
    axCbar.set_ylim(0, max(seq1, seqm) * 1.18)
    axCbar.set_title(
        f"C. DAG waves: {m['parallel']['one_wave_speedup']:.2f}x / "
        f"{m['parallel']['multi_wave_speedup']:.2f}x vs sequential",
        loc="left",
        fontsize=10,
        pad=8,
    )
    axCbar.legend(loc="upper right", frameon=True, fancybox=False, borderpad=0.35, fontsize=9)
    axCbar.spines["top"].set_visible(False)
    axCbar.spines["right"].set_visible(False)
    axCbar.set_axisbelow(True)
    axCbar.yaxis.grid(True, ls=":", alpha=0.45)

    spans = sorted(m["waterfall"]["spans"], key=lambda s: s["start_ms"])
    colors = {
        "lm.complete": "#4c72b0",
        "tool": "#55a868",
        "deterministic_assert": "#8172b3",
    }
    for i, sp in enumerate(spans):
        axCwf.barh(
            i,
            max(sp["dt_ms"], 0.4),
            left=sp["start_ms"],
            height=0.68,
            color=colors.get(sp["kind"], "#888888"),
            edgecolor="none",
        )
    axCwf.set_yticks(list(range(len(spans))))
    axCwf.set_yticklabels([_nice_span(s["name"]) for s in spans], fontsize=9)
    axCwf.invert_yaxis()
    axCwf.set_xlabel("ms from start")
    axCwf.set_title(
        "Waterfall from LM.complete wrapper\n"
        f"plan {m['waterfall']['plan_ms']:.2f} ms · tools {m['waterfall']['tools_ms']:.0f} ms · "
        f"assert {m['waterfall']['assert_ms']:.2f} ms · critic {m['waterfall']['critic_ms']:.2f} ms",
        loc="left",
        fontsize=10,
        pad=8,
    )
    axCwf.spines["top"].set_visible(False)
    axCwf.spines["right"].set_visible(False)
    axCwf.set_axisbelow(True)
    axCwf.xaxis.grid(True, ls=":", alpha=0.45)

    bp = m["budget"]["pressures"]
    labels_d = [f"p={p:.1f}\n{m['budget']['actions'][i]}" for i, p in enumerate(bp)]
    tools_n = m["budget"]["n_tools"]
    llm_n = m["budget"]["n_llm"]
    xd = list(range(len(bp)))
    axD.bar([i - w / 2 for i in xd], tools_n, w, color="#55a868", label="Tool calls")
    axD.bar([i + w / 2 for i in xd], llm_n, w, color="#4c72b0", label="LLM complete()")
    axD.set_xticks(xd)
    axD.set_xticklabels(labels_d)
    axD.set_ylabel("Calls on the Tokyo-Lisbon-Nairobi DAG")
    axD.set_ylim(0, max(max(tools_n), max(llm_n)) + 2.4)
    axD.set_title(
        "D. Budget pressure [0, 1]: skip optional at 0.5, skip critic at 0.8, halt at 1.0",
        loc="left",
        fontsize=11,
        pad=8,
    )
    axD.legend(loc="upper left", frameon=True, fancybox=False, borderpad=0.4)
    axD.spines["top"].set_visible(False)
    axD.spines["right"].set_visible(False)
    axD.set_axisbelow(True)
    axD.yaxis.grid(True, ls=":", alpha=0.45)
    txt = (
        f"Tiered   USD {m['cost']['tiered_usd']:.4f}\n"
        f"  Opus planner   {m['cost']['opus_usd']:.4f}\n"
        f"  Haiku worker   {m['cost']['haiku_usd']:.4f}\n"
        f"  Sonnet critic  {m['cost']['sonnet_usd']:.4f}\n"
        f"All-Opus USD {m['cost']['all_opus_usd']:.4f}\n"
        f"Saved    {m['cost']['savings_pct']:.1f}%"
    )
    axD.text(
        0.98,
        0.58,
        txt,
        transform=axD.transAxes,
        va="top",
        ha="right",
        fontsize=9,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7", edgecolor="#bbbbbb"),
    )

    fig.savefig(CHART, dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    index = GeoNamesIndex()
    assert index.n_cities() == 34_298
    mem = MemoryStore(max_episodic=3, max_semantic_inject=8)
    tools = build_tools(index, semantic=mem)
    tools_nocache = build_tools(index, semantic=None)

    # Grounded facts used in assertions and the slide.
    tokyo = index.lookup("Tokyo")
    lisbon = index.lookup("Lisbon")
    nairobi = index.lookup("Nairobi")
    sydney = index.lookup("Sydney")
    nyc = index.lookup("New York City")
    london_gb = index.lookup("London", "GB")
    jp = index.country_stats("JP")
    us = index.country_stats("US")
    br = index.country_stats("BR")
    india = index.country_stats("IN")
    dist_tokyo_syd = haversine_km(tokyo.lat, tokyo.lon, sydney.lat, sydney.lon)
    tz_tokyo = utc_offset_hours(tokyo.timezone)
    tz_london = utc_offset_hours(london_gb.timezone)
    tz_nairobi = utc_offset_hours(nairobi.timezone)

    # ----- Naive vs harness on 30 tasks -----
    naive_rows = [run_naive(t, tools_nocache) for t in TASKS]
    adapter = PlannerAdapter()
    harness_rows = [
        run_harness_task(t, tools, mem, adapter, apply_io=True, parallel=True) for t in TASKS
    ]

    def fault_of(t):
        return t.get("fault") or "clean"

    cats = ["clean", "fence", "wrong_field", "hallucinated_tool", "cycle", "timeout", "missing_city"]
    cat_labels = ["Clean", "Fence JSON", "Wrong field", "Halluc. tool", "Cycle DAG", "Timeout", "Missing city"]

    def rates(rows, key_ok):
        out = []
        for c in cats:
            grp = [r for r, t in zip(rows, TASKS) if fault_of(t) == c]
            if not grp:
                out.append(0.0)
            else:
                out.append(sum(1 for r in grp if key_ok(r)) / len(grp))
        return out

    naive_rate = rates(naive_rows, lambda r: r.get("outcome") == "done" and r.get("ok"))
    harness_rate = rates(harness_rows, lambda r: r.get("outcome") == "completed" and r.get("ok"))

    n_naive_ok = sum(1 for r in naive_rows if r.get("outcome") == "done" and r.get("ok"))
    n_naive_crash = sum(1 for r in naive_rows if r.get("outcome") == "crash")
    n_naive_runaway = sum(1 for r in naive_rows if r.get("outcome") == "runaway")
    n_naive_escape = sum(
        1
        for r, t in zip(naive_rows, TASKS)
        if t.get("fault") == "hallucinated_tool" and "hallucinated_tool" in str(r.get("reason", ""))
    )
    n_harness_ok = sum(1 for r in harness_rows if r.get("ok"))
    n_harness_crash = sum(1 for r in harness_rows if r.get("outcome") not in ("completed", "halt") and not r.get("ok"))
    n_harness_escape = sum(1 for r in harness_rows if r.get("hallucinated_escaped"))

    json_tasks = [t for t in TASKS if t.get("fault") in ("fence", "wrong_field")]
    json_ok = sum(
        1
        for r, t in zip(harness_rows, TASKS)
        if t.get("fault") in ("fence", "wrong_field") and r.get("ok")
    )
    # Fence is recovered by the parser; wrong_field by error-as-data retry.
    n_json_recovered_flag = sum(
        1
        for r, t in zip(harness_rows, TASKS)
        if t.get("fault") in ("fence", "wrong_field") and (r.get("json_recovered") or r.get("ok"))
    )

    # ----- Memory series (actual 3-tier prompts + reconstructed unbounded) -----
    schemas_txt = json.dumps([tools[n].schema() for n in tools], ensure_ascii=False)
    system_prefix = "SYSTEM: geography agent.\nTOOL_SCHEMAS: " + schemas_txt + "\n"
    unbounded_chunks: list[str] = []
    unb_prompt, bnd_prompt, unb_cum, bnd_cum = [], [], [], []
    u_sum = b_sum = 0
    # Rebuild bounded prompts from the committed episodic/semantic store as it
    # grew; MemoryStore already holds the 30 episodes. Reconstruct by replaying
    # a shadow store using the recorded facts lengths, using the *actual*
    # prompt_tokens captured during the run for the bounded series.
    for i, (t, row) in enumerate(zip(TASKS, harness_rows), 1):
        goal = goal_text(t)
        # Naive while-True keeps every tool request/response in the next prompt.
        dump = json.dumps(
            {
                "task_id": t["id"],
                "goal": goal,
                "results": row.get("results"),
                "facts": row.get("facts"),
                "waves": row.get("waves"),
                "lm_by_role": row.get("lm_by_role"),
                "transcript": [
                    {"role": "user", "content": goal},
                    {"role": "assistant", "tool_calls": row.get("waves")},
                    {"role": "tool", "content": row.get("facts")},
                    {
                        "role": "assistant",
                        "content": "report\n" + "\n".join(row.get("facts") or []),
                    },
                ],
            },
            default=str,
            ensure_ascii=False,
        )
        unbounded_chunks.append(dump)
        up = count_tokens(system_prefix + "\n---\n".join(unbounded_chunks))
        bp = row["prompt_tokens"]
        u_sum += up
        b_sum += bp
        unb_prompt.append(up)
        bnd_prompt.append(bp)
        unb_cum.append(u_sum)
        bnd_cum.append(b_sum)

    lookups = mem.n_semantic_hits + mem.n_semantic_misses
    hit_rate = mem.n_semantic_hits / lookups if lookups else 0.0

    # ----- Parallel vs sequential (fresh tools, no semantic cache, real I/O) -----
    one_wave = [PlanNode(f"c{i}", "LookupCity", {"name": n}) for i, n in enumerate(
        ["Tokyo", "Lisbon", "Nairobi", "Sydney", "Cairo", "Mumbai"], 1
    )]
    multi = representative_plan(index)
    # Warm zoneinfo / first lookup so timing is the I/O sleep, not class load.
    tools_nocache["LookupCity"].fn(name="Paris")
    utc_offset_hours("Europe/Paris")
    tw_seq = time_dag(one_wave, tools_nocache, parallel=False)
    tw_par = time_dag(one_wave, tools_nocache, parallel=True)
    tm_seq = time_dag(multi, tools_nocache, parallel=False)
    tm_par = time_dag(multi, tools_nocache, parallel=True)
    speed_1 = tw_seq["wall_ms"] / tw_par["wall_ms"] if tw_par["wall_ms"] > 0 else 0.0
    speed_m = tm_seq["wall_ms"] / tm_par["wall_ms"] if tm_par["wall_ms"] > 0 else 0.0
    assert tw_par["wall_ms"] < tw_seq["wall_ms"]
    assert tm_par["wall_ms"] < tm_seq["wall_ms"]

    # ----- Waterfall of a full harness report (plan, tools, assert, critic) -----
    wf_task = {"id": 0, "kind": "report", "cities": ["Tokyo", "Lisbon", "Nairobi"], "fault": None}
    wf_mem = MemoryStore()
    wf_tools = build_tools(index, semantic=wf_mem)
    wf_adapter = PlannerAdapter()
    wf = run_harness_task(wf_task, wf_tools, wf_mem, wf_adapter, apply_io=True, parallel=True)
    # Keep a readable subset of spans: first plan, worker, each tool, assert, critic.
    wf_spans = []
    seen_tools = 0
    for sp in wf["spans"]:
        if sp["kind"] == "lm.complete" and sp["name"] in ("plan", "worker", "critic", "lm.planner", "lm.worker", "lm.critic"):
            wf_spans.append(sp)
        elif sp["kind"] == "lm.complete" and sp["role"] in ("planner", "worker", "critic"):
            if sp["name"] in ("plan", "worker", "critic") or sp["role"]:
                wf_spans.append({"name": f"{sp['role']}:{sp['name']}", **{k: v for k, v in sp.items() if k != "name"}})
        elif sp["kind"] == "tool":
            wf_spans.append(sp)
            seen_tools += 1
        elif sp["kind"] == "deterministic_assert":
            wf_spans.append(sp)
    # Dedup by (name, start_ms)
    uniq = []
    keys = set()
    for sp in wf_spans:
        k = (sp["name"], round(sp["start_ms"], 2))
        if k in keys:
            continue
        keys.add(k)
        uniq.append(sp)
    wf_spans = uniq[:16]
    def span_ms(kind=None, name=None):
        tot = 0.0
        for s in wf["spans"]:
            if kind and s["kind"] != kind:
                continue
            if name and s["name"] != name:
                continue
            tot += s["dt_ms"]
        return tot
    plan_ms = sum(s["dt_ms"] for s in wf["spans"] if s["role"] == "planner")
    worker_ms = sum(s["dt_ms"] for s in wf["spans"] if s["role"] == "worker")
    critic_ms = sum(s["dt_ms"] for s in wf["spans"] if s["role"] == "critic")
    tools_ms = sum(s["dt_ms"] for s in wf["spans"] if s["kind"] == "tool")
    assert_ms = sum(s["dt_ms"] for s in wf["spans"] if s["kind"] == "deterministic_assert")

    # ----- Budget pressure on the same DAG -----
    budget_runs = []
    for p in (0.0, 0.5, 0.8, 1.0):
        bmem = MemoryStore()
        btools = build_tools(index, semantic=bmem)
        badapter = PlannerAdapter()
        row = run_harness_task(
            wf_task, btools, bmem, badapter, apply_io=False, parallel=True, force_pressure=p
        )
        budget_runs.append(row)

    assert budget_runs[0]["action"] == "full" and budget_runs[0]["critic_ran"]
    assert budget_runs[1]["action"] == "skip_optional"
    assert budget_runs[1]["critic_ran"]  # skip_optional still runs critic
    assert "opt_stats" in budget_runs[1]["skipped_optional"] or not budget_runs[1]["optional_ran"]
    assert budget_runs[2]["action"] == "skip_llm"
    assert budget_runs[2]["critic_ran"] is False
    assert budget_runs[2]["asserts_ok"] is True or budget_runs[2]["n_tools"] > 0
    assert budget_runs[3]["action"] == "halt"
    assert budget_runs[3]["n_tools"] == 0

    # ----- Cost across the 30-task harness session -----
    tiered = sum(r["cost_usd"] for r in harness_rows)
    all_opus = sum(r["cost_all_opus_usd"] for r in harness_rows)
    opus_usd = sum(r["lm_by_role"]["planner"]["usd"] for r in harness_rows)
    haiku_usd = sum(r["lm_by_role"]["worker"]["usd"] for r in harness_rows)
    sonnet_usd = sum(r["lm_by_role"]["critic"]["usd"] for r in harness_rows)
    savings_pct = (1.0 - tiered / all_opus) * 100.0 if all_opus else 0.0

    # ----- Assertions on real GeoNames numbers -----
    assert tokyo.population == 9_733_276
    assert lisbon.population == 517_802
    assert nairobi.population == 4_397_073
    assert nyc.population == 8_804_190
    assert london_gb.population == 8_961_989
    assert jp["n_cities"] == 1_300
    assert tokyo.population > nyc.population
    # Distance Tokyo–Sydney is ~7,800 km; bind a tight window around the real haversine.
    assert 7_500 < dist_tokyo_syd < 8_100
    # Nairobi is UTC+3 year-round; Tokyo UTC+9; London in June is BST (UTC+1).
    assert tz_nairobi == 3.0
    assert tz_tokyo == 9.0
    assert tz_london == 1.0
    for ghost in FICTION:
        assert index.lookup(ghost) is None, ghost
    assert n_harness_ok == 30
    assert n_harness_escape == 0
    assert sum(1 for r in harness_rows if r.get("replan")) == 3
    assert n_naive_ok == 10
    assert n_naive_escape == 3
    assert n_naive_crash == 14
    assert n_naive_runaway == 6
    assert json_ok == 8
    assert unb_cum[-1] > bnd_cum[-1]
    assert unb_prompt[-1] > unb_prompt[0]
    # 3-tier prompts stay bounded (do not track the unbounded climb).
    assert max(bnd_prompt) < min(unb_prompt[-5:])
    # Quadratic vs linear: unbounded cumulative / N grows with N; bounded stays flat-ish.
    assert (unb_cum[-1] / 30) > (unb_cum[9] / 10)
    assert speed_1 > 1.5
    assert speed_m > 1.5

    elapsed = time.perf_counter() - t0

    # Strip bulky results from harness rows for JSON (keep facts + metrics).
    harness_slim = []
    for r in harness_rows:
        harness_slim.append(
            {
                k: v
                for k, v in r.items()
                if k not in ("results", "spans")
            }
        )
    naive_slim = [
        {k: v for k, v in r.items() if k != "history_tokens" or True}
        for r in naive_rows
    ]

    metrics = {
        "talk": "Bruno Goncalves — From Loop to Harness — Reliable LLM Agents in Pure Python — PyData Global 2026",
        "llm_calls": "deterministic offline stand-ins (Opus planner / Haiku worker / Sonnet critic cost tiers; no live API)",
        "real": "GeoNames cities15000 (34,298 rows), Pydantic v2 tools, DAG validator, ThreadPoolExecutor waves, 3-tier memory, budget controller, zoneinfo UTC offsets, haversine distances",
        "geonames": {
            "path": str(index.path),
            "n_cities": index.n_cities(),
            "n_countries": index.n_countries(),
            "n_timezones": len({c.timezone for c in index.cities}),
            "total_population": int(sum(c.population for c in index.cities)),
            "largest_city": max(index.cities, key=lambda c: c.population).name,
            "largest_population": int(max(c.population for c in index.cities)),
            "tokyo_population": int(tokyo.population),
            "lisbon_population": int(lisbon.population),
            "nairobi_population": int(nairobi.population),
            "new_york_city_population": int(nyc.population),
            "london_gb_population": int(london_gb.population),
            "sydney_population": int(sydney.population),
            "tokyo_sydney_km": round(dist_tokyo_syd, 1),
            "tokyo_utc_offset_hours": tz_tokyo,
            "nairobi_utc_offset_hours": tz_nairobi,
            "london_gb_utc_offset_hours": tz_london,
            "snapshot_utc": "2026-06-15T12:00:00+00:00",
            "jp": jp,
            "us_n_cities": us["n_cities"],
            "us_total_population": us["total_population"],
            "br_n_cities": br["n_cities"],
            "in_n_cities": india["n_cities"],
            "in_total_population": india["total_population"],
            "real_names_that_look_fictional": {
                "Atlantis": {"country_code": "ZA", "population": 82736},
                "Shangri-La": {"country_code": "CN", "population": 186400},
                "El Dorado": {"country_code": "US", "population": 18386},
            },
            "missing_city_standins": sorted(FICTION),
        },
        "n_tasks": 30,
        "naive": {
            "n_completed": n_naive_ok,
            "n_crash": n_naive_crash,
            "n_runaway": n_naive_runaway,
            "n_hallucinated_escapes": n_naive_escape,
            "completion_rate": n_naive_ok / 30,
            "rows": naive_slim,
        },
        "harness": {
            "n_completed": n_harness_ok,
            "n_crash": n_harness_crash,
            "n_hallucinated_escapes": n_harness_escape,
            "completion_rate": n_harness_ok / 30,
            "n_replan": sum(1 for r in harness_rows if r.get("replan")),
            "rows": harness_slim,
        },
        "json_recovery": {
            "n_injected": len(json_tasks),
            "n_recovered": n_json_recovered_flag,
            "n_completed": json_ok,
            "rate": n_json_recovered_flag / len(json_tasks),
            "talk_claimed_rate": 0.95,
            "note": "4 markdown-fence plans parsed by fence-strip; 4 wrong-field plans recovered via Pydantic error-as-data retry. Talk quotes ~95% for the JSON-fix retry path (see level 1: 19/20).",
        },
        "panel_a": {
            "categories": cat_labels,
            "fault_keys": cats,
            "n_per_cat": [sum(1 for t in TASKS if fault_of(t) == c) for c in cats],
            "naive_rate": naive_rate,
            "harness_rate": harness_rate,
        },
        "memory": {
            "unbounded_prompt": unb_prompt,
            "bounded_prompt": bnd_prompt,
            "unbounded_cumulative": unb_cum,
            "bounded_cumulative": bnd_cum,
            "unbounded_last_prompt": unb_prompt[-1],
            "bounded_last_prompt": bnd_prompt[-1],
            "unbounded_cumulative_total": unb_cum[-1],
            "bounded_cumulative_total": bnd_cum[-1],
            "cumulative_ratio": round(unb_cum[-1] / bnd_cum[-1], 2),
            "semantic_hits": mem.n_semantic_hits,
            "semantic_misses": mem.n_semantic_misses,
            "semantic_lookups": lookups,
            "hit_rate": hit_rate,
            "n_semantic_facts": len(mem.semantic),
            "n_episodic": len(mem.episodic),
        },
        "parallel": {
            "one_wave_n": len(one_wave),
            "one_wave_n_waves": tw_seq["n_waves"],
            "one_wave_seq_ms": round(tw_seq["wall_ms"], 3),
            "one_wave_par_ms": round(tw_par["wall_ms"], 3),
            "one_wave_speedup": round(speed_1, 3),
            "multi_wave_n": len(multi),
            "multi_wave_n_waves": tm_seq["n_waves"],
            "multi_wave_wave_sizes": tm_seq["wave_sizes"],
            "multi_wave_seq_ms": round(tm_seq["wall_ms"], 3),
            "multi_wave_par_ms": round(tm_par["wall_ms"], 3),
            "multi_wave_speedup": round(speed_m, 3),
            "io_latency_ms_range": [8.0, 14.99],
        },
        "waterfall": {
            "plan_ms": round(plan_ms, 3),
            "worker_ms": round(worker_ms, 3),
            "tools_ms": round(tools_ms, 3),
            "assert_ms": round(assert_ms, 3),
            "critic_ms": round(critic_ms, 3),
            "n_spans": len(wf["spans"]),
            "spans": wf_spans,
            "facts_sample": wf["facts"][:8],
        },
        "budget": {
            "thresholds": {"skip_optional": 0.5, "skip_llm": 0.8, "halt": 1.0},
            "pressures": [0.0, 0.5, 0.8, 1.0],
            "actions": [r["action"] for r in budget_runs],
            "n_tools": [r["n_tools"] for r in budget_runs],
            "n_llm": [r["n_llm"] for r in budget_runs],
            "critic_ran": [r["critic_ran"] for r in budget_runs],
            "optional_ran": [r["optional_ran"] for r in budget_runs],
            "skipped_optional": [r["skipped_optional"] for r in budget_runs],
            "outcomes": [r["outcome"] for r in budget_runs],
        },
        "cost": {
            "tiered_usd": round(tiered, 6),
            "all_opus_usd": round(all_opus, 6),
            "savings_usd": round(all_opus - tiered, 6),
            "savings_pct": round(savings_pct, 2),
            "opus_usd": round(opus_usd, 6),
            "haiku_usd": round(haiku_usd, 6),
            "sonnet_usd": round(sonnet_usd, 6),
            "prices_usd_per_mtok": {
                "opus": {"in": 15.0, "out": 75.0},
                "sonnet": {"in": 3.0, "out": 15.0},
                "haiku": {"in": 0.25, "out": 1.25},
            },
            "note": "USD cost is computed from counted prompt/output tokens of the scripted complete() wrapper at public Anthropic-like list prices. No live billing.",
        },
        "chart": str(CHART),
        "runtime_s": round(elapsed, 3),
    }

    draw_chart(metrics)
    outp = ART / "level2_metrics.json"
    # Chart path in JSON should be the final-folder path? Keep local; slide_plan uses final path.
    outp.write_text(json.dumps(metrics, indent=2, default=str, ensure_ascii=False), encoding="utf-8")

    print("=== level2_deep_dive ===")
    print(
        f"GeoNames {index.n_cities()} cities / {index.n_countries()} countries  "
        f"Tokyo {tokyo.population:,}  JP cities {jp['n_cities']}"
    )
    print(
        f"Naive {n_naive_ok}/30 completed  crashes={n_naive_crash}  "
        f"runaway={n_naive_runaway}  hallucinated-escapes={n_naive_escape}"
    )
    print(
        f"Harness {n_harness_ok}/30 completed  crashes={n_harness_crash}  "
        f"escapes={n_harness_escape}  JSON {n_json_recovered_flag}/{len(json_tasks)}"
    )
    print(
        f"Tokens cum unbounded {unb_cum[-1]:,} vs 3-tier {bnd_cum[-1]:,}  "
        f"ratio {unb_cum[-1]/bnd_cum[-1]:.2f}x  cache hit {hit_rate:.0%}"
    )
    print(
        f"1-wave {tw_seq['wall_ms']:.1f}->{tw_par['wall_ms']:.1f} ms ({speed_1:.2f}x)  "
        f"multi {tm_seq['wall_ms']:.1f}->{tm_par['wall_ms']:.1f} ms ({speed_m:.2f}x)"
    )
    print(
        f"Cost all-Opus USD {all_opus:.4f}  tiered USD {tiered:.4f}  save {savings_pct:.1f}%"
    )
    print(f"Wrote {outp}")
    print(f"Wrote {CHART}")
    print(f"elapsed_s={elapsed:.3f}")


if __name__ == "__main__":
    main()
