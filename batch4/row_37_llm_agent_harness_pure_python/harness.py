#!/usr/bin/env python3
"""Pure-Python LLM agent harness (Bruno Goncalves, PyData Global 2026).

Real: Pydantic v2 typed tools + JSON schema, model_validate guardrails,
DAG validator (unknown tools / bad args / missing deps / cycles),
topological parallel-wave executor (ThreadPoolExecutor), 3-tier memory,
budget pressure [0, 1], observability waterfall from a single LM.complete
wrapper, GeoNames-backed tools.

LLM calls: deterministic offline stand-ins. No network, no live API.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, ValidationError

GEONAMES = Path("/workspace/pydata-hackathon/data/row37_geonames/cities15000.txt")
GEONAMES_COLS = [
    "geonameid",
    "name",
    "asciiname",
    "alternatenames",
    "lat",
    "lon",
    "feature_class",
    "feature_code",
    "country_code",
    "cc2",
    "admin1",
    "admin2",
    "admin3",
    "admin4",
    "population",
    "elevation",
    "dem",
    "timezone",
    "modification_date",
]
# Fixed clock so UTC offsets are reproducible (DST-stable mid-year snapshot).
SNAPSHOT_UTC = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
EARTH_R_KM = 6371.0
FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)

# Simulated Anthropic-like USD / million tokens (talk: Opus / Haiku / Sonnet).
MODEL_PRICES = {
    "opus": {"in": 15.0, "out": 75.0},
    "sonnet": {"in": 3.0, "out": 15.0},
    "haiku": {"in": 0.25, "out": 1.25},
}
ROLE_MODEL = {"planner": "opus", "worker": "haiku", "critic": "sonnet"}


# ---------------------------------------------------------------------------
# Token estimate (chars/4). Enough to show O(N^2) vs O(N) billing.
# ---------------------------------------------------------------------------
def count_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


def io_latency_s(key: str) -> float:
    """Deterministic 8.00–14.99 ms simulated I/O (releases the GIL)."""
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)
    return 0.008 + (h % 700) / 100_000.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = radians(lat1), radians(lat2)
    dphi = radians(lat2 - lat1)
    dlmb = radians(lon2 - lon1)
    a = sin(dphi / 2) ** 2 + cos(p1) * cos(p2) * sin(dlmb / 2) ** 2
    return 2 * EARTH_R_KM * asin(sqrt(min(1.0, a)))


def utc_offset_hours(tz_name: str, at: datetime = SNAPSHOT_UTC) -> float:
    local = at.astimezone(ZoneInfo(tz_name))
    off = local.utcoffset()
    if off is None:
        raise ValueError(f"no UTC offset for {tz_name}")
    return off.total_seconds() / 3600.0


# ---------------------------------------------------------------------------
# GeoNames index
# ---------------------------------------------------------------------------
@dataclass
class CityRow:
    geonameid: int
    name: str
    asciiname: str
    lat: float
    lon: float
    country_code: str
    population: int
    timezone: str


class GeoNamesIndex:
    def __init__(self, path: Path = GEONAMES) -> None:
        self.path = path
        self.cities: list[CityRow] = []
        self.by_name: dict[str, list[int]] = {}
        self.by_country: dict[str, list[int]] = {}
        self._load()

    def _load(self) -> None:
        by_name: dict[str, list[int]] = {}
        by_cc: dict[str, list[int]] = {}
        cities: list[CityRow] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 19:
                    continue
                try:
                    pop = int(parts[14] or 0)
                    lat = float(parts[4])
                    lon = float(parts[5])
                    gid = int(parts[0])
                except ValueError:
                    continue
                row = CityRow(
                    geonameid=gid,
                    name=parts[1],
                    asciiname=parts[2],
                    lat=lat,
                    lon=lon,
                    country_code=parts[8],
                    population=pop,
                    timezone=parts[17],
                )
                idx = len(cities)
                cities.append(row)
                by_name.setdefault(row.name.lower(), []).append(idx)
                if row.asciiname.lower() != row.name.lower():
                    by_name.setdefault(row.asciiname.lower(), []).append(idx)
                by_cc.setdefault(row.country_code, []).append(idx)
        self.cities = cities
        self.by_name = by_name
        self.by_country = by_cc

    def n_cities(self) -> int:
        return len(self.cities)

    def n_countries(self) -> int:
        return len(self.by_country)

    def lookup(self, name: str, country_code: str | None = None) -> CityRow | None:
        hits = list(self.by_name.get(name.strip().lower(), []))
        if not hits:
            return None
        rows = [self.cities[i] for i in hits]
        if country_code:
            cc = country_code.strip().upper()
            rows = [r for r in rows if r.country_code == cc]
            if not rows:
                return None
        return max(rows, key=lambda r: r.population)

    def country_stats(self, country_code: str) -> dict[str, Any]:
        cc = country_code.strip().upper()
        idxs = self.by_country.get(cc, [])
        if not idxs:
            return {
                "found": False,
                "country_code": cc,
                "n_cities": 0,
                "total_population": 0,
            }
        rows = [self.cities[i] for i in idxs]
        largest = max(rows, key=lambda r: r.population)
        return {
            "found": True,
            "country_code": cc,
            "n_cities": len(rows),
            "total_population": int(sum(r.population for r in rows)),
            "largest_city": largest.name,
            "largest_population": int(largest.population),
            "largest_timezone": largest.timezone,
        }


# ---------------------------------------------------------------------------
# Pydantic tool argument models (JSON schema is exported to the "LLM")
# ---------------------------------------------------------------------------
class LookupCityArgs(BaseModel):
    name: str = Field(..., description="City name (GeoNames name or asciiname)")
    country_code: str | None = Field(
        None, description="Optional ISO 3166-1 alpha-2 filter, e.g. GB"
    )


class GetTimezoneOffsetArgs(BaseModel):
    timezone: str = Field(..., description="IANA timezone, e.g. Asia/Tokyo")


class ComputeDistanceKmArgs(BaseModel):
    lat1: float
    lon1: float
    lat2: float
    lon2: float


class CountryCityStatsArgs(BaseModel):
    country_code: str = Field(..., description="ISO 3166-1 alpha-2")


class FormatReportArgs(BaseModel):
    title: str
    facts: list[str]


@dataclass
class TypedTool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[..., Any]

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.args_model.model_json_schema(),
        }

    def validate_args(self, raw: Any) -> tuple[BaseModel | None, dict | None]:
        try:
            model = self.args_model.model_validate(raw)
            return model, None
        except ValidationError as exc:
            return None, {
                "error": "validation_error",
                "tool": self.name,
                "errors": exc.errors(),
            }


def city_to_dict(row: CityRow) -> dict[str, Any]:
    return {
        "found": True,
        "geonameid": row.geonameid,
        "name": row.name,
        "asciiname": row.asciiname,
        "lat": row.lat,
        "lon": row.lon,
        "country_code": row.country_code,
        "population": row.population,
        "timezone": row.timezone,
    }


def build_tools(index: GeoNamesIndex, semantic: "MemoryStore | None" = None) -> dict[str, TypedTool]:
    """GeoNames-backed tools. Simulated I/O sleep is applied by the executor."""

    def lookup_city(name: str, country_code: str | None = None) -> dict[str, Any]:
        cache_key = f"LookupCity:{name.lower()}:{(country_code or '').upper()}"
        if semantic is not None:
            hit = semantic.get_fact(cache_key)
            if hit is not None:
                return {**hit, "cache_hit": True}
        row = index.lookup(name, country_code)
        if row is None:
            out = {"found": False, "name": name, "country_code": country_code, "cache_hit": False}
        else:
            out = {**city_to_dict(row), "cache_hit": False}
        if semantic is not None and out.get("found"):
            semantic.put_fact(cache_key, {k: v for k, v in out.items() if k != "cache_hit"})
        return out

    def tz_offset(timezone: str) -> dict[str, Any]:
        cache_key = f"GetTimezoneOffset:{timezone}"
        if semantic is not None:
            hit = semantic.get_fact(cache_key)
            if hit is not None:
                return {**hit, "cache_hit": True}
        hours = utc_offset_hours(timezone)
        out = {
            "timezone": timezone,
            "utc_offset_hours": hours,
            "snapshot_utc": SNAPSHOT_UTC.isoformat(),
            "cache_hit": False,
        }
        if semantic is not None:
            semantic.put_fact(cache_key, {k: v for k, v in out.items() if k != "cache_hit"})
        return out

    def distance(lat1: float, lon1: float, lat2: float, lon2: float) -> dict[str, Any]:
        km = haversine_km(lat1, lon1, lat2, lon2)
        return {
            "distance_km": round(km, 1),
            "lat1": lat1,
            "lon1": lon1,
            "lat2": lat2,
            "lon2": lon2,
        }

    def country_stats(country_code: str) -> dict[str, Any]:
        cache_key = f"CountryCityStats:{country_code.upper()}"
        if semantic is not None:
            hit = semantic.get_fact(cache_key)
            if hit is not None:
                return {**hit, "cache_hit": True}
        out = {**index.country_stats(country_code), "cache_hit": False}
        if semantic is not None and out.get("found"):
            semantic.put_fact(cache_key, {k: v for k, v in out.items() if k != "cache_hit"})
        return out

    def format_report(title: str, facts: list[str]) -> dict[str, Any]:
        body = "\n".join(f"- {f}" for f in facts)
        return {"title": title, "n_facts": len(facts), "report": f"# {title}\n{body}\n"}

    return {
        "LookupCity": TypedTool(
            "LookupCity",
            "Look up a city in GeoNames cities15000 (pop >= 15,000).",
            LookupCityArgs,
            lookup_city,
        ),
        "GetTimezoneOffset": TypedTool(
            "GetTimezoneOffset",
            "UTC offset in hours for an IANA timezone at the 2026-06-15 snapshot.",
            GetTimezoneOffsetArgs,
            tz_offset,
        ),
        "ComputeDistanceKm": TypedTool(
            "ComputeDistanceKm",
            "Great-circle (haversine) distance in kilometres.",
            ComputeDistanceKmArgs,
            distance,
        ),
        "CountryCityStats": TypedTool(
            "CountryCityStats",
            "Count of GeoNames cities and total population for a country.",
            CountryCityStatsArgs,
            country_stats,
        ),
        "FormatReport": TypedTool(
            "FormatReport",
            "Aggregate grounded facts into a markdown report.",
            FormatReportArgs,
            format_report,
        ),
    }


# ---------------------------------------------------------------------------
# JSON parse: markdown fences, trailing commas, single quotes → error-as-data
# ---------------------------------------------------------------------------
def extract_json(text: str) -> tuple[Any | None, dict | None]:
    raw = text.strip()
    fenced = False
    m = FENCE_RE.search(raw)
    if m:
        raw = m.group(1).strip()
        fenced = True
    starts = [raw.find(c) for c in "{[" if raw.find(c) >= 0]
    if starts:
        raw = raw[min(starts) :]
    try:
        return json.loads(raw), None
    except json.JSONDecodeError as exc:
        repaired = re.sub(r",\s*([}\]])", r"\1", raw.replace("'", '"'))
        try:
            return json.loads(repaired), None
        except json.JSONDecodeError:
            return None, {
                "error": "broken_json",
                "message": exc.msg,
                "pos": exc.pos,
                "fenced": fenced,
                "excerpt": text[:180],
            }


def pydantic_error_as_data(tool: str, exc: ValidationError) -> dict[str, Any]:
    return {"error": "validation_error", "tool": tool, "errors": exc.errors()}


# ---------------------------------------------------------------------------
# DAG plan
# ---------------------------------------------------------------------------
@dataclass
class PlanNode:
    id: str
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    optional: bool = False


def _resolve_refs(obj: Any, results: dict[str, Any]) -> Any:
    if isinstance(obj, dict):
        if "$node" in obj:
            node_id = obj["$node"]
            field_name = obj.get("field")
            payload = results[node_id]
            if field_name is None:
                return payload
            return payload[field_name]
        return {k: _resolve_refs(v, results) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_refs(v, results) for v in obj]
    return obj


def detect_cycle(nodes: list[PlanNode]) -> list[str] | None:
    ids = {n.id for n in nodes}
    graph = {n.id: [d for d in n.depends_on if d in ids] for n in nodes}
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {i: WHITE for i in ids}
    stack: list[str] = []

    def dfs(u: str) -> list[str] | None:
        color[u] = GRAY
        stack.append(u)
        for v in graph[u]:
            if color[v] == GRAY:
                cyc = stack[stack.index(v) :] + [v]
                return cyc
            if color[v] == WHITE:
                found = dfs(v)
                if found:
                    return found
        stack.pop()
        color[u] = BLACK
        return None

    for i in ids:
        if color[i] == WHITE:
            found = dfs(i)
            if found:
                return found
    return None


def topological_waves(nodes: list[PlanNode]) -> list[list[PlanNode]]:
    by_id = {n.id: n for n in nodes}
    indeg = {n.id: 0 for n in nodes}
    children: dict[str, list[str]] = {n.id: [] for n in nodes}
    for n in nodes:
        for d in n.depends_on:
            if d in by_id:
                indeg[n.id] += 1
                children[d].append(n.id)
    waves: list[list[PlanNode]] = []
    ready = [n.id for n in nodes if indeg[n.id] == 0]
    seen = 0
    while ready:
        wave_ids = list(ready)
        ready = []
        waves.append([by_id[i] for i in wave_ids])
        seen += len(wave_ids)
        for i in wave_ids:
            for c in children[i]:
                indeg[c] -= 1
                if indeg[c] == 0:
                    ready.append(c)
    if seen != len(nodes):
        raise ValueError("cycle remains after validation")
    return waves


def validate_plan(
    nodes: list[PlanNode], tools: dict[str, TypedTool]
) -> dict[str, Any]:
    """Reject unknown tools, bad args, missing dependencies, cycles — before any call."""
    errors: list[dict[str, Any]] = []
    ids = [n.id for n in nodes]
    if len(ids) != len(set(ids)):
        errors.append({"error": "duplicate_node_id", "ids": ids})
    idset = set(ids)
    for n in nodes:
        if n.tool not in tools:
            errors.append(
                {
                    "error": "unknown_tool",
                    "node": n.id,
                    "tool": n.tool,
                    "known": sorted(tools),
                }
            )
            continue
        # Only validate concrete args (skip $node refs until runtime).
        concrete = _is_concrete(n.args)
        if concrete:
            _, err = tools[n.tool].validate_args(n.args)
            if err:
                errors.append({**err, "node": n.id})
        for d in n.depends_on:
            if d not in idset:
                errors.append(
                    {"error": "missing_dependency", "node": n.id, "missing": d}
                )
    cyc = detect_cycle(nodes)
    if cyc:
        errors.append({"error": "cycle", "path": cyc})
    return {"ok": len(errors) == 0, "errors": errors, "n_nodes": len(nodes)}


def _is_concrete(obj: Any) -> bool:
    if isinstance(obj, dict):
        if "$node" in obj:
            return False
        return all(_is_concrete(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_is_concrete(v) for v in obj)
    return True


# ---------------------------------------------------------------------------
# Memory: working (this task) / episodic (across tasks) / semantic (tool facts)
# ---------------------------------------------------------------------------
class MemoryStore:
    def __init__(self, max_episodic: int = 3, max_semantic_inject: int = 8) -> None:
        self.working: dict[str, Any] = {}
        self.episodic: list[dict[str, Any]] = []
        self.semantic: dict[str, Any] = {}
        self.max_episodic = max_episodic
        self.max_semantic_inject = max_semantic_inject
        self.n_semantic_hits = 0
        self.n_semantic_misses = 0
        self._lock = threading.Lock()

    def reset_working(self, goal: str) -> None:
        self.working = {"goal": goal, "plan": None, "outputs": {}, "notes": []}

    def put_fact(self, key: str, value: Any) -> None:
        with self._lock:
            self.semantic[key] = value

    def get_fact(self, key: str) -> Any | None:
        with self._lock:
            if key in self.semantic:
                self.n_semantic_hits += 1
                return self.semantic[key]
            self.n_semantic_misses += 1
            return None

    def commit_episode(self, summary: str, extra: dict[str, Any] | None = None) -> None:
        rec = {"summary": summary, **(extra or {})}
        self.episodic.append(rec)
        if len(self.episodic) > 40:
            self.episodic = self.episodic[-40:]

    def build_context(self, goal: str, tools: dict[str, TypedTool]) -> str:
        """Retrieve bounded working + last k episodic + semantic facts (RAG-style)."""
        schemas = json.dumps([t.schema() for t in tools.values()], ensure_ascii=False)
        epi = self.episodic[-self.max_episodic :]
        epi_txt = "\n".join(f"- {e['summary']}" for e in epi) or "(none)"
        facts = list(self.semantic.items())[-self.max_semantic_inject :]
        sem_txt = (
            "\n".join(f"- {k}: {json.dumps(v, ensure_ascii=False)[:180]}" for k, v in facts)
            or "(none)"
        )
        working_txt = json.dumps(
            {k: v for k, v in self.working.items() if k != "outputs"},
            ensure_ascii=False,
            default=str,
        )[:800]
        return (
            "SYSTEM: You are a geography-report agent. Use only the typed tools.\n"
            f"TOOL_SCHEMAS: {schemas}\n"
            f"WORKING: {working_txt}\n"
            f"EPISODIC (last {self.max_episodic}):\n{epi_txt}\n"
            f"SEMANTIC FACTS:\n{sem_txt}\n"
            f"GOAL: {goal}\n"
        )


# ---------------------------------------------------------------------------
# Budget pressure in [0, 1] — talk thresholds 0.5 / 0.8 / 1.0
# ---------------------------------------------------------------------------
@dataclass
class Budget:
    time_s: float = 8.0
    tokens: int = 80_000
    steps: int = 40
    used_time: float = 0.0
    used_tokens: int = 0
    used_steps: int = 0
    t0: float = field(default_factory=time.perf_counter)

    def pressure(self) -> float:
        elapsed = time.perf_counter() - self.t0 + self.used_time
        pt = elapsed / self.time_s if self.time_s > 0 else 0.0
        pk = self.used_tokens / self.tokens if self.tokens > 0 else 0.0
        ps = self.used_steps / self.steps if self.steps > 0 else 0.0
        return float(min(1.5, max(pt, pk, ps)))

    def record(self, tokens: int = 0, steps: int = 1) -> None:
        self.used_tokens += tokens
        self.used_steps += steps

    def action(self, p: float | None = None) -> str:
        p = self.pressure() if p is None else p
        if p >= 1.0:
            return "halt"
        if p >= 0.8:
            return "skip_llm"
        if p >= 0.5:
            return "skip_optional"
        return "full"


# ---------------------------------------------------------------------------
# Observability: one LM.complete wrapper + tool spans
# ---------------------------------------------------------------------------
@dataclass
class Span:
    name: str
    kind: str
    t0: float
    t1: float = 0.0
    model: str = ""
    role: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    ok: bool = True
    detail: str = ""

    @property
    def dt_ms(self) -> float:
        return (self.t1 - self.t0) * 1000.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "t0": self.t0,
            "t1": self.t1,
            "dt_ms": round(self.dt_ms, 3),
            "model": self.model,
            "role": self.role,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "ok": self.ok,
            "detail": self.detail,
        }


class Tracer:
    def __init__(self) -> None:
        self.spans: list[Span] = []
        self.origin = time.perf_counter()
        self._lock = threading.Lock()

    def start(self, name: str, kind: str, **kw: Any) -> Span:
        sp = Span(name=name, kind=kind, t0=time.perf_counter(), **kw)
        return sp

    def end(self, sp: Span, ok: bool = True, detail: str = "") -> Span:
        sp.t1 = time.perf_counter()
        sp.ok = ok
        if detail:
            sp.detail = detail
        with self._lock:
            self.spans.append(sp)
        return sp

    def relative(self) -> list[dict[str, Any]]:
        o = self.origin
        out = []
        for s in self.spans:
            d = s.as_dict()
            d["start_ms"] = round((s.t0 - o) * 1000.0, 3)
            d["end_ms"] = round((s.t1 - o) * 1000.0, 3)
            out.append(d)
        return out


class ScriptedTimeout(Exception):
    pass


class LM:
    """Single complete() entry point — logging, caching, tracing, cost.

    Responses come from a deterministic adapter (not a live model).
    """

    def __init__(self, adapter: Callable[..., str], tracer: Tracer, budget: Budget) -> None:
        self.adapter = adapter
        self.tracer = tracer
        self.budget = budget
        self.calls: list[dict[str, Any]] = []
        self.cost_usd = 0.0
        self.cost_all_opus_usd = 0.0
        self.tokens_in_total = 0
        self.tokens_out_total = 0
        self.by_role: dict[str, dict[str, float]] = {
            r: {"calls": 0, "in": 0, "out": 0, "usd": 0.0} for r in ROLE_MODEL
        }

    def complete(
        self,
        system: str,
        user: str,
        role: str = "worker",
        tag: str = "",
    ) -> str:
        model = ROLE_MODEL[role]
        prompt = system + "\n" + user
        tin = count_tokens(prompt)
        sp = self.tracer.start(
            name=tag or f"lm.{role}",
            kind="lm.complete",
            model=model,
            role=role,
            tokens_in=tin,
        )
        try:
            text = self.adapter(system=system, user=user, role=role, tag=tag)
        except ScriptedTimeout:
            self.tracer.end(sp, ok=False, detail="timeout")
            raise
        tout = count_tokens(text)
        sp.tokens_out = tout
        self.tracer.end(sp, ok=True)
        prices = MODEL_PRICES[model]
        usd = (tin * prices["in"] + tout * prices["out"]) / 1_000_000.0
        opus = MODEL_PRICES["opus"]
        usd_opus = (tin * opus["in"] + tout * opus["out"]) / 1_000_000.0
        self.cost_usd += usd
        self.cost_all_opus_usd += usd_opus
        self.tokens_in_total += tin
        self.tokens_out_total += tout
        rec = self.by_role[role]
        rec["calls"] += 1
        rec["in"] += tin
        rec["out"] += tout
        rec["usd"] += usd
        self.budget.record(tokens=tin + tout, steps=1)
        self.calls.append(
            {
                "role": role,
                "model": model,
                "tag": tag,
                "tokens_in": tin,
                "tokens_out": tout,
                "usd": usd,
            }
        )
        return text


# ---------------------------------------------------------------------------
# Executor — parallel waves
# ---------------------------------------------------------------------------
def _run_node(
    node: PlanNode,
    tools: dict[str, TypedTool],
    results: dict[str, Any],
    tracer: Tracer,
    apply_io: bool,
) -> tuple[str, dict[str, Any], dict | None]:
    try:
        resolved = _resolve_refs(node.args, results)
    except (KeyError, TypeError) as exc:
        return node.id, {}, {
            "error": "missing_dependency_value",
            "message": str(exc),
            "node": node.id,
        }
    tool = tools[node.tool]
    model, err = tool.validate_args(resolved)
    if err:
        return node.id, {}, err
    key = f"{node.tool}:{json.dumps(model.model_dump(), sort_keys=True, default=str)}"
    sp = tracer.start(name=f"{node.id}:{node.tool}", kind="tool")
    cached = False
    try:
        payload = tool.fn(**model.model_dump())
        cached = bool(payload.get("cache_hit")) if isinstance(payload, dict) else False
        if apply_io and not cached:
            time.sleep(io_latency_s(key))
    except Exception as exc:  # noqa: BLE001 — surface as data
        tracer.end(sp, ok=False, detail=str(exc))
        return node.id, {}, {"error": "tool_exception", "message": str(exc), "node": node.id}
    tracer.end(sp, ok=True, detail="cache" if cached else "io")
    return node.id, payload, None


def execute_dag(
    nodes: list[PlanNode],
    tools: dict[str, TypedTool],
    tracer: Tracer,
    parallel: bool = True,
    apply_io: bool = True,
    skip_optional: bool = False,
) -> dict[str, Any]:
    to_run = [n for n in nodes if not (skip_optional and n.optional)]
    skipped = [n.id for n in nodes if skip_optional and n.optional]
    waves = topological_waves(to_run)
    results: dict[str, Any] = {}
    errors: list[dict[str, Any]] = []
    wave_meta: list[dict[str, Any]] = []
    for wi, wave in enumerate(waves):
        t0 = time.perf_counter()
        if parallel and len(wave) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(wave))) as pool:
                futs = [
                    pool.submit(_run_node, n, tools, results, tracer, apply_io)
                    for n in wave
                ]
                for fut in as_completed(futs):
                    nid, payload, err = fut.result()
                    if err:
                        errors.append(err)
                    else:
                        results[nid] = payload
        else:
            for n in wave:
                nid, payload, err = _run_node(n, tools, results, tracer, apply_io)
                if err:
                    errors.append(err)
                else:
                    results[nid] = payload
        wave_meta.append(
            {
                "wave": wi,
                "n": len(wave),
                "ids": [n.id for n in wave],
                "dt_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "parallel": parallel and len(wave) > 1,
            }
        )
    return {
        "ok": len(errors) == 0,
        "results": results,
        "errors": errors,
        "waves": wave_meta,
        "skipped_optional": skipped,
        "n_waves": len(waves),
    }


# ---------------------------------------------------------------------------
# Cheap deterministic assertions (run before any critic LLM call)
# ---------------------------------------------------------------------------
def deterministic_assert(results: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    ok = True
    for nid, payload in results.items():
        if not isinstance(payload, dict):
            continue
        if payload.get("found") is False:
            checks.append({"node": nid, "ok": False, "rule": "city_found"})
            ok = False
            continue
        if "population" in payload:
            good = isinstance(payload["population"], int) and payload["population"] >= 15_000
            checks.append({"node": nid, "ok": good, "rule": "population_ge_15000"})
            ok = ok and good
        if "lat" in payload:
            good = -90 <= float(payload["lat"]) <= 90
            checks.append({"node": nid, "ok": good, "rule": "lat_range"})
            ok = ok and good
        if "utc_offset_hours" in payload:
            h = float(payload["utc_offset_hours"])
            good = -12 <= h <= 14
            checks.append({"node": nid, "ok": good, "rule": "tz_offset_range"})
            ok = ok and good
        if "distance_km" in payload:
            good = float(payload["distance_km"]) >= 0
            checks.append({"node": nid, "ok": good, "rule": "distance_nonneg"})
            ok = ok and good
    return {"ok": ok, "n_checks": len(checks), "checks": checks}


# ---------------------------------------------------------------------------
# Naive while-True loop (the thing the talk starts with)
# ---------------------------------------------------------------------------
class NaiveCrash(Exception):
    pass


def naive_loop(
    raw_messages: list[str],
    tools: dict[str, TypedTool],
    max_steps: int = 12,
) -> dict[str, Any]:
    """Blind JSON + tool loop: no fence strip, no pydantic, no DAG, no budget."""
    history: list[str] = []
    steps = 0
    n_timeouts = 0
    try:
        while True:
            steps += 1
            if steps > max_steps:
                return {
                    "ok": False,
                    "outcome": "runaway",
                    "steps": steps - 1,
                    "history_tokens": count_tokens("\n".join(history)),
                    "n_timeouts": n_timeouts,
                }
            msg = raw_messages[min(steps - 1, len(raw_messages) - 1)]
            if msg == "__TIMEOUT__":
                n_timeouts += 1
                history.append("timeout")
                continue
            if msg == "__CYCLE__":
                history.append("cycle-step")
                continue
            try:
                call = json.loads(msg)
            except json.JSONDecodeError as exc:
                raise NaiveCrash(f"json: {exc.msg}") from exc
            if call.get("done"):
                return {
                    "ok": True,
                    "outcome": "done",
                    "steps": steps,
                    "result": call.get("result"),
                    "history_tokens": count_tokens("\n".join(history)),
                }
            name = call["tool"]
            if name not in tools:
                # Hallucinated tool — naive tries to invoke it.
                raise NaiveCrash(f"hallucinated_tool:{name}")
            args = call.get("args") or {}
            # No model_validate — wrong field names blow up inside the function.
            try:
                payload = tools[name].fn(**args)
            except TypeError as exc:
                raise NaiveCrash(f"bad_args:{exc}") from exc
            if isinstance(payload, dict) and payload.get("found") is False:
                raise NaiveCrash(f"missing_info:{payload.get('name')}")
            history.append(json.dumps(payload, default=str)[:400])
    except NaiveCrash as exc:
        return {
            "ok": False,
            "outcome": "crash",
            "reason": str(exc),
            "steps": steps,
            "history_tokens": count_tokens("\n".join(history)),
            "n_timeouts": n_timeouts,
        }


# ---------------------------------------------------------------------------
# JSON-fix retry helper used by both toys and the benchmark
# ---------------------------------------------------------------------------
def validate_tool_call(
    tools: dict[str, TypedTool], raw_text: str
) -> dict[str, Any]:
    parsed, perr = extract_json(raw_text)
    if perr:
        return {"ok": False, "stage": "parse", "error": perr, "parsed": None}
    if not isinstance(parsed, dict):
        return {
            "ok": False,
            "stage": "parse",
            "error": {"error": "not_object"},
            "parsed": parsed,
        }
    tool_name = parsed.get("tool") or parsed.get("name")
    args = parsed.get("args") or parsed.get("arguments") or {}
    if tool_name not in tools:
        return {
            "ok": False,
            "stage": "unknown_tool",
            "error": {
                "error": "unknown_tool",
                "tool": tool_name,
                "known": sorted(tools),
            },
            "parsed": parsed,
        }
    model, verr = tools[tool_name].validate_args(args)
    if verr:
        return {"ok": False, "stage": "validate", "error": verr, "parsed": parsed}
    return {
        "ok": True,
        "stage": "ok",
        "tool": tool_name,
        "args": model.model_dump(),
        "parsed": parsed,
    }
