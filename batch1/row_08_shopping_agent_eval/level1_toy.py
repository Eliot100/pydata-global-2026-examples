#!/usr/bin/env python3
"""Level 1 — stateless vs stateful turns, MCP tool schemas, order-insensitive eval.

Talk: Nidhin Pattaniyil, “Build, Trace, and Evaluate a Personalized Shopping Agent”
(PyData Global 2026). Run: python level1_toy.py
"""
from __future__ import annotations

import inspect, json, time
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
SYS = "You are a helpful e-commerce shopping assistant."
T1, T2 = "what does 4K mean?", "how does that compare with 1080p?"
A1 = ("4K (2160p) is Ultra HD at about 3840×2160 pixels — four times the pixels of 1080p, "
      "so text and fine detail look sharper on a TV.")


def ntok(s: str) -> int:
    return max(1, int(round(len(str(s).split()) * 1.3)))


def reply(msgs: list[dict]) -> str:
    blob, last = " ".join(m["content"] for m in msgs).lower(), msgs[-1]["content"].lower()
    if "1080p" in last and "4k" not in blob:
        return "What do you mean 1080p? I don't have the previous context."  # lost antecedent
    if "1080p" in last:
        return ("1080p is Full HD (1920×1080). 4K has four times the pixels, so on a 55-inch TV "
                "4K looks sharper; 1080p is fine for a smaller screen or a tighter budget.")
    return A1 if "4k" in last else "Happy to help with shopping questions."


def span(turn: int, msgs: list[dict], out: str, t0: float) -> dict:
    blob = " ".join(m["content"] for m in msgs)
    return {"turn": turn, "input_tokens": ntok(blob), "output_tokens": ntok(out),
            "latency_ms": round((time.perf_counter() - t0) * 1e3, 3), "n_messages": len(msgs),
            "lost_antecedent": "4k" not in blob.lower() and "1080p" in msgs[-1]["content"].lower()}


t0 = time.perf_counter(); o1 = reply([{"role": "system", "content": SYS}, {"role": "user", "content": T1}])
s1 = span(1, [{"role": "system", "content": SYS}, {"role": "user", "content": T1}], o1, t0)
t0 = time.perf_counter(); o2s = reply([{"role": "system", "content": SYS}, {"role": "user", "content": T2}])
s2s = span(2, [{"role": "system", "content": SYS}, {"role": "user", "content": T2}], o2s, t0)
hist = [{"role": "system", "content": SYS}, {"role": "user", "content": T1},
        {"role": "assistant", "content": o1}, {"role": "user", "content": T2}]
t0 = time.perf_counter(); o2f = reply(hist); s2f = span(2, hist, o2f, t0)


def json_type(ann):
    args = [a for a in get_args(ann) if a is not type(None)]
    if args:
        ann = args[0]
    origin = get_origin(ann)
    return {int: "integer", float: "number", str: "string", bool: "boolean",
            list: "array", dict: "object"}.get(ann if origin is None else origin, "string")


def schema_of(fn) -> dict:
    """JSON Schema from the function docstring + PEP 484 type annotations (inspect)."""
    hints, sig, props, req = get_type_hints(fn), inspect.signature(fn), {}, []
    for name, p in sig.parameters.items():
        props[name] = {"type": json_type(hints.get(name, str))}
        if p.default is inspect.Parameter.empty:
            req.append(name)
    return {"name": fn.__name__, "description": inspect.getdoc(fn) or "",
            "inputSchema": {"type": "object", "properties": props, "required": req}}


CATALOG = {1: {"id": 1, "title": "55-inch 4K TV", "price": 379.0, "category": "tvs"},
           2: {"id": 2, "title": "50-inch 1080p TV", "price": 219.0, "category": "tvs"}}


def search_products(query: str, max_price: float | None = None, category: str | None = None) -> list:
    """Search the catalog by free-text query with optional max_price and category filters."""
    q = query.lower()
    hits = [p for p in CATALOG.values() if q in p["title"].lower() or q in p["category"]]
    if max_price is not None:
        hits = [p for p in hits if p["price"] <= max_price]
    if category:
        hits = [p for p in hits if p["category"] == category]
    return hits


def get_product_details(product_id: int) -> dict:
    """Return the full product record for a catalog product_id."""
    return CATALOG[int(product_id)]


class MCP:
    """FastMCP-style registry: list_tools() / call_tool(name, args)."""

    def __init__(self, tools):
        self._t = {f.__name__: f for f in tools}

    def list_tools(self) -> list[dict]:
        return [schema_of(f) for f in self._t.values()]

    def call_tool(self, name: str, args: dict) -> Any:
        return self._t[name](**args)


def bag(calls: list[dict]) -> list:
    return sorted((c["name"], tuple(sorted((c.get("args") or {}).items()))) for c in calls)


mcp = MCP([search_products, get_product_details])
gold = [{"name": "get_product_details", "args": {"product_id": 1}},
        {"name": "get_product_details", "args": {"product_id": 2}}]
fwd, rev = gold, list(reversed(gold))
assert s2s["lost_antecedent"] and not s2f["lost_antecedent"]
assert bag(fwd) == bag(gold) == bag(rev) and fwd == gold and rev != gold
summary = {
    "talk": "Nidhin Pattaniyil — Build, Trace, and Evaluate a Personalized Shopping Agent",
    "stateless_vs_stateful": {
        "turn1": {"user": T1, "assistant": o1, "span": s1},
        "stateless_turn2": {"user": T2, "assistant": o2s, "span": s2s, "failed": True},
        "stateful_turn2": {"user": T2, "assistant": o2f, "span": s2f, "failed": False},
        "lesson": "LLM APIs are stateless; a follow-up must resend full history or the antecedent is lost.",
    },
    "mcp_tools": mcp.list_tools(),
    "tool_call_example": mcp.call_tool("search_products", {"query": "4K", "max_price": 400, "category": "tvs"}),
    "trajectory": {
        "gold": gold, "forward": {"exact": fwd == gold, "order_insensitive": bag(fwd) == bag(gold)},
        "reversed": {"exact": rev == gold, "order_insensitive": bag(rev) == bag(gold)},
        "lesson": "Exact-order matching falsely fails valid non-deterministic trajectories (A then B vs B then A).",
    },
}
(ART / "level1_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({"stateless_failed": True, "stateful_ok": True, "n_tools": len(mcp.list_tools()),
                  "reversed_exact": False, "reversed_bag": True,
                  "artifact": str(ART / "level1_summary.json")}, indent=2))
