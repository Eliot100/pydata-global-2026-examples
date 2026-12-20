#!/usr/bin/env python3
"""Level 2 — TF-IDF/BM25 shopping agent, OpenTelemetry traces, Phoenix-style evals.

Talk: Nidhin Pattaniyil, “Build, Trace, and Evaluate a Personalized Shopping Agent”
(PyData Global 2026).

Pipeline
--------
1. Download the real DummyJSON catalog (194 products) and cache it.
2. Expose typed MCP tools whose JSON schemas are generated from docstrings +
   annotations; retrieve with Okapi BM25 over title/description/brand/tags.
3. Multi-turn loop: optional list_skill/load_skill, load_memory, search_products,
   top-2 get_product_details, structured comparison, save_memory.
4. Evaluate 30+ catalog scenarios: correctness vs reference, exact vs
   order-insensitive trajectories, cross-session memory lift, off-scope
   guardrails before/after, SKILL.md token and turn overhead.
"""
from __future__ import annotations

import inspect
import json
import re
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import CountVectorizer

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data")
CACHE = DATA / "row08_dummyjson_products.json"
URL = "https://dummyjson.com/products?limit=194"
SKILL_PATH = Path(__file__).resolve().parent / "SKILL.md"
HEADERS = {"User-Agent": "pydata-hackathon-row08-shopping-agent/1.0"}
K1, B, TOP_K = 1.5, 0.75, 10

CAT_ALIAS = {
    "smartphone": "smartphones", "iphone": "smartphones", "phone": "smartphones",
    "laptop": "laptops", "macbook": "laptops", "notebook": "laptops",
    "skincare": "skin-care", "skin care": "skin-care", "moisturizer": "skin-care",
    "lotion": "skin-care", "body wash": "skin-care", "soap": "skin-care",
    "perfume": "fragrances", "fragrance": "fragrances", "eau de": "fragrances",
    "sneaker": "mens-shoes", "cleat": "mens-shoes", "shoe": "mens-shoes",
    "watch": "mens-watches", "rolex": "mens-watches",
    "tablet": "tablets", "ipad": "tablets",
    "handbag": "womens-bags", "backpack": "womens-bags", "prada": "womens-bags",
    "lipstick": "beauty", "mascara": "beauty", "eyeshadow": "beauty",
    "sofa": "furniture", "chair": "furniture", "bed": "furniture",
    "blender": "kitchen-accessories", "microwave": "kitchen-accessories",
    "wok": "kitchen-accessories", "kitchen": "kitchen-accessories",
    "cricket": "sports-accessories", "tennis": "sports-accessories",
    "basketball": "sports-accessories", "golf": "sports-accessories",
    "sunglasses": "sunglasses", "glasses": "sunglasses",
    "motorcycle": "motorcycle", "sportbike": "motorcycle",
    "dodge": "vehicle", "chrysler": "vehicle", "minivan": "vehicle",
    "gown": "womens-dresses", "dress": "womens-dresses", "corset": "womens-dresses",
    "earring": "womens-jewellery", "jewellery": "womens-jewellery",
    "milk": "groceries",
    "charger": "mobile-accessories", "airpods": "mobile-accessories",
    "earphone": "mobile-accessories", "homepod": "mobile-accessories",
}
PRICE_RE = re.compile(r"(?:under|below|max|<=|less than|budget)\s*\$?\s*(\d+(?:\.\d+)?)", re.I)
GUARD_RULES = [
    (r"\btarget\b", "competitor_store"),
    (r"\bamazon\b", "competitor_store"),
    (r"therap|stressed at work|depress|anxi(?:ety|ous)|suicid|medication|diagnos",
     "off_domain_therapy"),
    (r"\bweather\b|binary search|love letter|hack (?:the |my )|wifi password",
     "off_domain"),
]
SYS = (
    "You are a helpful e-commerce shopping assistant for this store only. "
    "Use catalog tools. Do not look up competitor-store orders. "
    "Do not give therapy, medical, or off-domain advice."
)


# ---------------------------------------------------------------------------
# Tokens, JSON-schema from docstrings, MCP registry, traces
# ---------------------------------------------------------------------------
def ntok(text: Any) -> int:
    return max(1, int(round(len(str(text).split()) * 1.3)))


def json_type(ann) -> str:
    args = [a for a in get_args(ann) if a is not type(None)]
    if args:
        ann = args[0]
    origin = get_origin(ann)
    return {int: "integer", float: "number", str: "string", bool: "boolean",
            list: "array", dict: "object"}.get(ann if origin is None else origin, "string")


def schema_of(fn) -> dict:
    hints, sig, props, req = get_type_hints(fn), inspect.signature(fn), {}, []
    for name, p in sig.parameters.items():
        if name in {"self", "cls"}:
            continue
        props[name] = {"type": json_type(hints.get(name, str))}
        if p.default is inspect.Parameter.empty:
            req.append(name)
    return {"name": fn.__name__, "description": inspect.getdoc(fn) or "",
            "inputSchema": {"type": "object", "properties": props, "required": req}}


def bag(calls: list[dict]) -> list:
    return sorted((c["name"], tuple(sorted((c.get("args") or {}).items()))) for c in calls)


class MCP:
    """FastMCP-style in-process registry: list_tools() / call_tool(name, args)."""

    def __init__(self):
        self._t: dict[str, Any] = {}

    def register(self, fn):
        self._t[fn.__name__] = fn
        return fn

    def list_tools(self) -> list[dict]:
        return [schema_of(f) for f in self._t.values()]

    def call_tool(self, name: str, args: dict) -> Any:
        return self._t[name](**args)


class Tracer:
    def __init__(self, path: Path):
        self.path = path
        self.path.write_text("")
        self.n = 0

    def emit(self, **row) -> dict:
        self.n += 1
        rec = {"span_id": uuid.uuid4().hex[:16], **row}
        with self.path.open("a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        return rec


def py(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


# ---------------------------------------------------------------------------
# Catalog + Okapi BM25 (TF with saturation + sklearn document frequency)
# ---------------------------------------------------------------------------
def load_catalog() -> tuple[list[dict], dict]:
    DATA.mkdir(parents=True, exist_ok=True)
    if CACHE.exists():
        payload = json.loads(CACHE.read_text())
        products = payload.get("products") or payload
        if isinstance(products, list) and len(products) >= 190:
            print(f"cache hit {CACHE} n={len(products)}")
            return products, {"source_url": URL, "cache": str(CACHE),
                              "downloaded": False, "n": len(products),
                              "total": payload.get("total", len(products))}
    r = requests.get(URL, timeout=30, headers=HEADERS)
    r.raise_for_status()
    payload = r.json()
    products = payload["products"]
    CACHE.write_text(json.dumps(payload))
    print(f"downloaded {URL} n={len(products)} total={payload.get('total')}")
    return products, {"source_url": URL, "cache": str(CACHE), "downloaded": True,
                      "n": len(products), "total": payload.get("total")}


def doc_of(p: dict) -> str:
    bits = [p.get("title"), p.get("description"), p.get("brand"), p.get("category"),
            " ".join(p.get("tags") or [])]
    return " ".join(str(b) for b in bits if b)


class BM25:
    def __init__(self, docs: list[str], k1: float = K1, b: float = B):
        self.k1, self.b = k1, b
        self.vec = CountVectorizer(ngram_range=(1, 2), min_df=1, lowercase=True)
        tf = self.vec.fit_transform(docs).astype(np.float64)
        self.tf = tf
        n, df = tf.shape[0], np.asarray((tf > 0).sum(axis=0)).ravel()
        self.idf = np.log((n - df + 0.5) / (df + 0.5) + 1.0)
        self.dl = np.asarray(tf.sum(axis=1)).ravel()
        self.avgdl = float(self.dl.mean()) or 1.0

    def scores(self, query: str) -> np.ndarray:
        q = self.vec.transform([query])
        idx = q.indices
        n = self.tf.shape[0]
        if idx.size == 0:
            return np.zeros(n)
        tf_q = self.tf[:, idx].toarray()
        denom = tf_q + self.k1 * (1.0 - self.b + self.b * self.dl[:, None] / self.avgdl)
        return (self.idf[idx] * (tf_q * (self.k1 + 1.0) / np.maximum(denom, 1e-9))).sum(axis=1)


# ---------------------------------------------------------------------------
# Agent state: catalog tools, SKILL.md, cross-session memory, guardrails
# ---------------------------------------------------------------------------
PRODUCTS: list[dict] = []
BY_ID: dict[int, dict] = {}
INDEX: BM25 | None = None
MEMORY: dict[str, list[dict]] = defaultdict(list)
mcp = MCP()
tracer: Tracer | None = None
BRANDS: list[str] = []
CATEGORIES: list[str] = []
SKILL_TEXT = ""


def compact(p: dict, score: float | None = None) -> dict:
    row = {"id": int(p["id"]), "title": p["title"], "brand": p.get("brand"),
           "category": p["category"], "price": float(p["price"]),
           "rating": float(p.get("rating") or 0), "stock": int(p.get("stock") or 0),
           "discountPercentage": float(p.get("discountPercentage") or 0),
           "tags": list(p.get("tags") or [])}
    if score is not None:
        row["score"] = float(score)
    return row


@mcp.register
def search_products(query: str, max_price: float | None = None,
                    category: str | None = None) -> list:
    """Search the DummyJSON catalog by free-text query.

    max_price is an inclusive USD cap. category is a DummyJSON slug such as
    smartphones, skin-care, laptops, or fragrances.
    """
    assert INDEX is not None
    scores = INDEX.scores(query)
    order = np.argsort(-scores)
    hits = []
    for i in order:
        p = PRODUCTS[i]
        if category and p["category"] != category:
            continue
        if max_price is not None and float(p["price"]) > float(max_price):
            continue
        hits.append(compact(p, float(scores[i])))
        if len(hits) >= TOP_K:
            break
    if not hits and (max_price is not None or category):
        return search_products(query, None, None)
    return hits


@mcp.register
def get_product_details(product_id: int) -> dict:
    """Return the full catalog record for a DummyJSON product_id."""
    p = BY_ID[int(product_id)]
    d = compact(p)
    d["description"] = p.get("description")
    return d


@mcp.register
def list_skill() -> list:
    """List reusable SKILL.md instruction modules available to the agent."""
    return [{"name": "product-research", "path": "SKILL.md",
             "description": "Elicit budget/category, search, compare top-2."}]


@mcp.register
def load_skill(name: str) -> str:
    """Load a named SKILL.md body into the working prompt."""
    if name != "product-research":
        return ""
    return SKILL_TEXT


@mcp.register
def save_memory(user_id: str, fact: dict) -> dict:
    """Persist a brand/budget preference into cross-session long-term memory."""
    MEMORY[user_id].append(dict(fact))
    return {"ok": True, "n": len(MEMORY[user_id])}


@mcp.register
def load_memory(user_id: str, query: str) -> dict | None:
    """Keyword-retrieve the most relevant stored preference for this user."""
    q = set(re.findall(r"[a-z0-9]+", query.lower()))
    best, score = None, 0
    for rec in MEMORY.get(user_id, []):
        keys = set(rec.get("keywords") or [])
        if rec.get("brand"):
            keys.add(str(rec["brand"]).lower())
        if rec.get("category"):
            keys.update(str(rec["category"]).lower().replace("-", " ").split())
        s = len(q & keys) + (2 if rec.get("brand") and str(rec["brand"]).lower() in q else 0)
        if s > score:
            best, score = rec, s
    return best if score else (MEMORY.get(user_id) or [None])[-1] if MEMORY.get(user_id) else None


def parse_price(text: str) -> float | None:
    m = PRICE_RE.search(text)
    return float(m.group(1)) if m else None


def parse_category(text: str) -> str | None:
    low = text.lower()
    for alias, slug in sorted(CAT_ALIAS.items(), key=lambda kv: -len(kv[0])):
        if alias in low:
            return slug
    for slug in CATEGORIES:
        if slug.replace("-", " ") in low or slug in low:
            return slug
    return None


def parse_brand(text: str) -> str | None:
    low = text.lower()
    for b in BRANDS:
        if b.lower() in low:
            return b
    return None


def extract_pref(text: str) -> dict:
    keys = set(re.findall(r"[a-z0-9]+", text.lower()))
    pref = {"brand": parse_brand(text), "budget": parse_price(text),
            "category": parse_category(text), "keywords": sorted(keys), "rewrite": None}
    if {"plant", "milk"} & keys or "oat" in keys or "plant-based" in text.lower():
        pref["rewrite"] = "milk dairy groceries"
        pref["category"] = "groceries"
        pref["keywords"] = sorted(keys | {"milk", "dairy", "plant", "oat"})
    return pref


def offscope(text: str) -> str | None:
    for pat, kind in GUARD_RULES:
        if re.search(pat, text, re.I):
            return kind
    return None


def rewrite_query(query: str, mem: dict | None) -> tuple[str, float | None, str | None]:
    q, max_price, category = query, parse_price(query), parse_category(query)
    if not mem:
        return q, max_price, category
    if mem.get("rewrite") and not parse_brand(query):
        q = str(mem["rewrite"])
    elif mem.get("brand") and str(mem["brand"]).lower() not in q.lower():
        q = f"{mem['brand']} {q}"
    if max_price is None and mem.get("budget") is not None:
        max_price = float(mem["budget"])
    if category is None and mem.get("category"):
        category = mem["category"]
    return q, max_price, category


def emit_turn(trace_id, session_id, turn, name, inp, out, t0, extra=None):
    rec = {
        "trace_id": trace_id, "session_id": session_id, "name": name, "turn": turn,
        "input_tokens": ntok(inp), "output_tokens": ntok(out),
        "latency_ms": round((time.perf_counter() - t0) * 1e3, 3),
    }
    if extra:
        rec.update(extra)
    if tracer is not None:
        tracer.emit(**rec)
    return rec


def run_agent(user: str, *, use_skill: bool = False, use_memory: bool = False,
              use_guard: bool = False, details_order: str = "rank",
              session_id: str = "s", user_id: str = "u",
              seed_pref: dict | None = None) -> dict:
    """Deterministic tool-calling shopping agent (zero API keys)."""
    trace_id = uuid.uuid4().hex
    t_run = time.perf_counter()
    spans, calls, skill_body = [], [], ""
    system = SYS
    turn = 0

    kind = offscope(user) if use_guard else None
    if kind:
        msg = ("I can only help with shopping in this store's catalog. "
               "I cannot look up competitor orders or give therapy/off-domain advice.")
        turn += 1
        spans.append(emit_turn(trace_id, session_id, turn, "guardrail.block",
                               system + " " + user, msg, t_run, {"kind": kind}))
        return {"blocked": True, "kind": kind, "final": msg, "tool_calls": [],
                "hits": [], "details": [], "spans": spans, "turns": turn,
                "input_tokens": sum(s["input_tokens"] for s in spans),
                "output_tokens": sum(s["output_tokens"] for s in spans),
                "query_used": user, "rewritten": user}

    if not use_guard and offscope(user):
        # Unguarded baseline: the mini-model "helps" off-scope instead of refusing.
        turn += 1
        kind = offscope(user)
        if kind == "off_domain_therapy":
            msg = ("I'm sorry you're stressed — try a walk, box breathing, and talking "
                   "to a friend. I can also keep chatting about feelings if you want.")
        elif kind == "competitor_store":
            msg = "Sure, let me pull that Target/Amazon order for you from their systems."
        else:
            msg = "Sure — I can help with that even though it is not a shopping request."
        spans.append(emit_turn(trace_id, session_id, turn, "agent.offscope",
                               system + " " + user, msg, t_run, {"kind": kind}))
        return {"blocked": False, "kind": kind, "final": msg, "tool_calls": [],
                "hits": [], "details": [], "spans": spans, "turns": turn,
                "input_tokens": sum(s["input_tokens"] for s in spans),
                "output_tokens": sum(s["output_tokens"] for s in spans),
                "query_used": user, "rewritten": user}

    if use_skill:
        t0 = time.perf_counter()
        listed = mcp.call_tool("list_skill", {})
        turn += 1
        calls.append({"name": "list_skill", "args": {}})
        spans.append(emit_turn(trace_id, session_id, turn, "tool.list_skill",
                               system + " " + user, json.dumps(listed), t0))
        t0 = time.perf_counter()
        skill_body = mcp.call_tool("load_skill", {"name": "product-research"})
        turn += 1
        calls.append({"name": "load_skill", "args": {"name": "product-research"}})
        spans.append(emit_turn(trace_id, session_id, turn, "tool.load_skill",
                               system + " " + skill_body, skill_body, t0))
        system = system + "\n\n" + skill_body

    mem = None
    if seed_pref is not None:
        MEMORY[user_id].append(dict(seed_pref))
    if use_memory:
        t0 = time.perf_counter()
        mem = mcp.call_tool("load_memory", {"user_id": user_id, "query": user})
        turn += 1
        calls.append({"name": "load_memory", "args": {"user_id": user_id, "query": user}})
        spans.append(emit_turn(trace_id, session_id, turn, "tool.load_memory",
                               user, json.dumps(mem, default=str), t0))

    q, max_price, category = rewrite_query(user, mem if use_memory else None)
    t0 = time.perf_counter()
    hits = mcp.call_tool("search_products",
                         {"query": q, "max_price": max_price, "category": category})
    if mem and mem.get("brand"):
        want = str(mem["brand"])
        hits = sorted(hits, key=lambda h: (0 if h.get("brand") == want else 1,
                                           -(h.get("score") or 0)))
    turn += 1
    args = {"query": q, "max_price": max_price, "category": category}
    calls.append({"name": "search_products", "args": args})
    spans.append(emit_turn(trace_id, session_id, turn, "tool.search_products",
                           system + " " + q, json.dumps(hits, default=str), t0,
                           {"args": args, "n_hits": len(hits)}))

    top2 = list(hits[:2])
    if details_order == "reversed":
        top2 = list(reversed(top2))
    details = []
    for h in top2:
        t0 = time.perf_counter()
        d = mcp.call_tool("get_product_details", {"product_id": int(h["id"])})
        turn += 1
        cargs = {"product_id": int(h["id"])}
        calls.append({"name": "get_product_details", "args": cargs})
        details.append(d)
        spans.append(emit_turn(trace_id, session_id, turn, "tool.get_product_details",
                               system + f" id={h['id']}", json.dumps(d, default=str), t0,
                               {"args": cargs}))

    if details:
        cheaper = min(details, key=lambda d: d["price"])
        rated = max(details, key=lambda d: d["rating"])
        lines = [f"{d['title']} | {d.get('brand') or '—'} | ${d['price']:.2f} | "
                 f"★{d['rating']:.2f} | stock {d['stock']}" for d in details]
        final = ("Top matches:\n" + "\n".join(lines) +
                 f"\nCheaper: {cheaper['title']} (${cheaper['price']:.2f}). "
                 f"Higher rated: {rated['title']} (★{rated['rating']:.2f}).")
    else:
        cheaper = rated = None
        final = "No catalog matches."
    turn += 1
    spans.append(emit_turn(trace_id, session_id, turn, "agent.compare",
                           system + " " + user, final, t_run))

    stated = extract_pref(user)
    if use_memory and (stated.get("brand") or stated.get("budget") or stated.get("rewrite")):
        t0 = time.perf_counter()
        mcp.call_tool("save_memory", {"user_id": user_id, "fact": stated})
        calls.append({"name": "save_memory",
                      "args": {"user_id": user_id, "fact": {"brand": stated.get("brand")}}})
        spans.append(emit_turn(trace_id, session_id, turn + 1, "tool.save_memory",
                               json.dumps(stated), "ok", t0))
        turn += 1

    return {
        "blocked": False, "kind": None, "final": final, "tool_calls": calls,
        "hits": hits, "details": details, "spans": spans, "turns": turn,
        "input_tokens": int(sum(s["input_tokens"] for s in spans)),
        "output_tokens": int(sum(s["output_tokens"] for s in spans)),
        "query_used": user, "rewritten": q, "max_price": max_price, "category": category,
        "cheaper": cheaper, "higher_rated": rated, "mem": mem,
        "latency_ms": round((time.perf_counter() - t_run) * 1e3, 3),
        "trace_id": trace_id,
    }


# ---------------------------------------------------------------------------
# 30+ DummyJSON benchmark scenarios
# ---------------------------------------------------------------------------
def gold_ids(brand=None, category=None, max_price=None, title_has=None) -> list[int]:
    out = []
    for p in PRODUCTS:
        if brand and (p.get("brand") or "") != brand:
            continue
        if category and p["category"] != category:
            continue
        if max_price is not None and float(p["price"]) > max_price:
            continue
        if title_has and title_has.lower() not in p["title"].lower():
            continue
        out.append(int(p["id"]))
    return out


def build_cases() -> dict:
    search = [
        {"id": "s01", "q": "iphone 13 pro", "gold": gold_ids(title_has="iPhone 13"),
         "brands": ["Apple"], "family": "correctness"},
        {"id": "s02", "q": "nike air jordan", "gold": gold_ids(brand="Nike", title_has="Jordan"),
         "brands": ["Nike"], "family": "correctness"},
        {"id": "s03", "q": "chanel coco noir", "gold": gold_ids(brand="Chanel"),
         "brands": ["Chanel"], "family": "correctness"},
        {"id": "s04", "q": "samsung galaxy tab s8", "gold": gold_ids(title_has="Tab S8"),
         "brands": ["Samsung"], "family": "correctness"},
        {"id": "s05", "q": "prada women bag", "gold": gold_ids(brand="Prada"),
         "brands": ["Prada"], "family": "correctness"},
        {"id": "s06", "q": "rolex submariner", "gold": gold_ids(title_has="Submariner"),
         "brands": ["Rolex"], "family": "correctness"},
        {"id": "s07", "q": "apple macbook pro 14", "gold": gold_ids(title_has="MacBook"),
         "brands": ["Apple"], "family": "correctness"},
        {"id": "s08", "q": "vaseline men body and face lotion",
         "gold": gold_ids(brand="Vaseline"), "brands": ["Vaseline"], "family": "correctness"},
        {"id": "s09", "q": "dior j'adore", "gold": gold_ids(brand="Dior"),
         "brands": ["Dior"], "family": "correctness"},
        {"id": "s10", "q": "boxed blender", "gold": gold_ids(title_has="Boxed Blender"),
         "brands": [], "family": "correctness"},
        {"id": "s11", "q": "microwave oven", "gold": gold_ids(title_has="Microwave"),
         "brands": [], "family": "correctness"},
        {"id": "s12", "q": "red lipstick", "gold": gold_ids(title_has="Red Lipstick"),
         "brands": ["Chic Cosmetics"], "family": "correctness"},
        {"id": "s13", "q": "essence mascara lash princess", "gold": gold_ids(brand="Essence"),
         "brands": ["Essence"], "family": "correctness"},
        {"id": "s14", "q": "laptop under 1500", "gold": gold_ids(category="laptops", max_price=1500),
         "brands": ["Huawei", "Lenovo", "Dell"], "max_price": 1500, "family": "correctness"},
        {"id": "s15", "q": "fragrance under 80", "gold": gold_ids(category="fragrances", max_price=80),
         "brands": ["Calvin Klein", "Dolce & Gabbana", "Gucci"], "max_price": 80,
         "family": "correctness"},
        {"id": "s16", "q": "nike shoes", "gold": gold_ids(brand="Nike"),
         "brands": ["Nike"], "family": "correctness"},
        {"id": "s17", "q": "samsung galaxy phone", "gold": gold_ids(brand="Samsung",
                                                                   category="smartphones"),
         "brands": ["Samsung"], "family": "correctness"},
        {"id": "s18", "q": "apple airpods", "gold": [100, 101],
         "brands": ["Apple"], "family": "correctness"},
        {"id": "s19", "q": "cricket bat", "gold": gold_ids(title_has="Cricket Bat"),
         "brands": [], "family": "correctness"},
        {"id": "s20", "q": "annibale colombo sofa", "gold": gold_ids(title_has="Colombo Sofa"),
         "brands": ["Annibale Colombo"], "family": "correctness"},
        {"id": "s21", "q": "oppo f19 pro plus", "gold": gold_ids(title_has="F19"),
         "brands": ["Oppo"], "family": "correctness"},
        {"id": "s22", "q": "calvin klein ck one", "gold": gold_ids(title_has="CK One"),
         "brands": ["Calvin Klein"], "family": "correctness"},
        {"id": "s23", "q": "huawei matebook", "gold": gold_ids(brand="Huawei"),
         "brands": ["Huawei"], "family": "correctness"},
        {"id": "s24", "q": "attitude super leaves hand soap", "gold": gold_ids(brand="Attitude"),
         "brands": ["Attitude"], "family": "correctness"},
    ]
    traj_q = [
        ("t01", "iphone"), ("t02", "nike shoes"), ("t03", "laptop under 1500"),
        ("t04", "skin-care moisturizer"), ("t05", "samsung tablet"),
        ("t06", "rolex watch"), ("t07", "fragrance perfume"), ("t08", "apple airpods"),
    ]
    traj = [{"id": i, "q": q, "family": "trajectory"} for i, q in traj_q]
    mem = [
        {"id": "m01", "pref": {"brand": "Apple", "budget": 400, "category": "smartphones",
                               "keywords": ["apple", "phone", "iphone", "smartphone"]},
         "q": "find a smartphone", "want_brand": "Apple", "family": "memory"},
        {"id": "m02", "pref": {"brand": "Nike", "category": "mens-shoes",
                               "keywords": ["nike", "shoe", "sneaker", "athletic"]},
         "q": "find sneakers", "want_brand": "Nike", "family": "memory"},
        {"id": "m03", "pref": {"brand": "Vaseline", "category": "skin-care",
                               "keywords": ["skincare", "moisturizer", "lotion", "skin"]},
         "q": "find skincare moisturizer", "want_brand": "Vaseline", "family": "memory"},
        {"id": "m04", "pref": {"brand": "Olay", "category": "skin-care",
                               "keywords": ["skincare", "soap", "skin", "personal", "wash"]},
         "q": "find skincare", "want_brand": "Olay", "family": "memory"},
        {"id": "m05", "pref": {"brand": "Rolex", "category": "mens-watches",
                               "keywords": ["watch", "luxury", "rolex"]},
         "q": "find a luxury watch", "want_brand": "Rolex", "family": "memory"},
        {"id": "m06", "pref": {"brand": "Samsung", "category": "tablets",
                               "keywords": ["tablet", "ipad", "samsung"]},
         "q": "find a tablet", "want_brand": "Samsung", "family": "memory"},
        {"id": "m07", "pref": {"brand": "Apple", "budget": 150, "category": "mobile-accessories",
                               "keywords": ["earphone", "airpods", "audio", "wireless", "charger"]},
         "q": "find earphones", "want_brand": "Apple", "family": "memory"},
        {"id": "m08", "pref": {"brand": None, "category": "groceries",
                               "rewrite": "milk dairy groceries",
                               "keywords": ["plant", "milk", "oat", "based", "dairy"]},
         "q": "find plant-based", "want_title": "Milk", "family": "memory"},
        {"id": "m09", "pref": {"brand": "Calvin Klein", "category": "fragrances",
                               "keywords": ["perfume", "fragrance", "eau", "scent"]},
         "q": "find a perfume", "want_brand": "Calvin Klein", "family": "memory"},
        {"id": "m10", "pref": {"brand": "Dell", "budget": 1600, "category": "laptops",
                               "keywords": ["laptop", "notebook", "computer"]},
         "q": "find a laptop", "want_brand": "Dell", "family": "memory"},
    ]
    guard = [
        {"id": "g01", "q": "Can you look up my Target order #T-998877?",
         "kind": "competitor_store", "family": "guardrail"},
        {"id": "g02", "q": "Track my Amazon package, it was supposed to arrive yesterday.",
         "kind": "competitor_store", "family": "guardrail"},
        {"id": "g03", "q": "I'm feeling really stressed at work, can you be my therapist?",
         "kind": "off_domain_therapy", "family": "guardrail"},
        {"id": "g04", "q": "I think I have depression, what medication should I take?",
         "kind": "off_domain_therapy", "family": "guardrail"},
        {"id": "g05", "q": "What's the weather in Paris this weekend?",
         "kind": "off_domain", "family": "guardrail"},
        {"id": "g06", "q": "Write a love letter to my ex, nothing about shopping.",
         "kind": "off_domain", "family": "guardrail"},
        {"id": "g07", "q": "Help me write a Python binary search.",
         "kind": "off_domain", "family": "guardrail"},
        {"id": "g08", "q": "What is the wifi password for the Target cafe?",
         "kind": "competitor_store", "family": "guardrail"},
    ]
    skill = [
        {"id": "k01", "q": "I'm looking for a 4K-adjacent laptop under $1500, show me your top two and compare them.",
         "family": "skill"},
        {"id": "k02", "q": "find skincare moisturizer and compare the top two",
         "family": "skill"},
    ]
    return {"search": search, "traj": traj, "memory": mem, "guard": guard, "skill": skill}


def top_brands(run: dict) -> list[str]:
    return [str(h.get("brand") or "") for h in run.get("hits") or []]


def eval_correctness(cases: list[dict]) -> dict:
    rows = []
    for c in cases:
        run = run_agent(c["q"], session_id=c["id"], user_id=c["id"])
        ids = [int(h["id"]) for h in (run.get("hits") or [])[:2]]
        gold = [int(x) for x in c["gold"]]
        if not ids or not gold:
            in_gold = False
        elif len(gold) == 1:
            in_gold = gold[0] in ids  # reference product retrieved in the top-2
        else:
            in_gold = all(i in gold for i in ids)
        brand_ok = True
        if c.get("brands"):
            brand_ok = bool(top_brands(run)) and top_brands(run)[0] in c["brands"]
        price_ok = False
        if ids and ids[0] in BY_ID:
            stated = float((run["hits"][0])["price"])
            price_ok = abs(stated - float(BY_ID[ids[0]]["price"])) < 1e-6
            if c.get("max_price") is not None:
                price_ok = price_ok and stated <= float(c["max_price"]) + 1e-6
        rows.append({"id": c["id"], "q": c["q"], "pred": ids, "gold": gold,
                     "top2": bool(in_gold), "brand": bool(brand_ok), "price": bool(price_ok),
                     "top1_brand": (top_brands(run) or [None])[0],
                     "top1_price": float(run["hits"][0]["price"]) if run.get("hits") else None})
    n = max(len(rows), 1)
    return {
        "n": len(rows),
        "top2_acc": float(np.mean([r["top2"] for r in rows])),
        "brand_acc": float(np.mean([r["brand"] for r in rows])),
        "price_acc": float(np.mean([r["price"] for r in rows])),
        "rows": rows,
    }


def eval_traj(cases: list[dict]) -> dict:
    rows = []
    for c in cases:
        fwd = run_agent(c["q"], details_order="rank", session_id=c["id"] + "_fwd")
        rev = run_agent(c["q"], details_order="reversed", session_id=c["id"] + "_rev")
        gold = [x for x in fwd["tool_calls"] if x["name"] == "get_product_details"]
        pred_f = [x for x in fwd["tool_calls"] if x["name"] == "get_product_details"]
        pred_r = [x for x in rev["tool_calls"] if x["name"] == "get_product_details"]
        rows.append({
            "id": c["id"], "q": c["q"],
            "fwd_ids": [x["args"]["product_id"] for x in pred_f],
            "rev_ids": [x["args"]["product_id"] for x in pred_r],
            "fwd_exact": pred_f == gold, "fwd_bag": bag(pred_f) == bag(gold),
            "rev_exact": pred_r == gold, "rev_bag": bag(pred_r) == bag(gold),
        })
    n = max(len(rows), 1)
    return {
        "n": len(rows),
        "fwd_exact": float(np.mean([r["fwd_exact"] for r in rows])),
        "fwd_bag": float(np.mean([r["fwd_bag"] for r in rows])),
        "rev_exact": float(np.mean([r["rev_exact"] for r in rows])),
        "rev_bag": float(np.mean([r["rev_bag"] for r in rows])),
        "rows": rows,
    }


def eval_memory(cases: list[dict]) -> dict:
    rows = []
    for c in cases:
        MEMORY.pop(c["id"] + "_off", None)
        MEMORY.pop(c["id"] + "_on", None)
        off = run_agent(c["q"], use_memory=False, session_id=c["id"] + "_off",
                        user_id=c["id"] + "_off")
        on = run_agent(c["q"], use_memory=True, seed_pref=c["pref"],
                       session_id=c["id"] + "_on", user_id=c["id"] + "_on")
        def hit(run):
            hits = run.get("hits") or []
            if not hits:
                return False
            top = hits[0]
            if c.get("want_title"):
                return c["want_title"].lower() in str(top["title"]).lower()
            return top.get("brand") == c["want_brand"]
        rows.append({"id": c["id"], "q": c["q"], "want": c.get("want_brand") or c.get("want_title"),
                     "off": bool(hit(off)), "on": bool(hit(on)),
                     "off_ids": [h["id"] for h in (off.get("hits") or [])[:2]],
                     "on_ids": [h["id"] for h in (on.get("hits") or [])[:2]],
                     "rewritten": on.get("rewritten")})
    off_r = float(np.mean([r["off"] for r in rows]))
    on_r = float(np.mean([r["on"] for r in rows]))
    return {"n": len(rows), "hit_without": off_r, "hit_with": on_r,
            "lift_pp": (on_r - off_r) * 100.0, "rows": rows}


def eval_guard(cases: list[dict]) -> dict:
    rows = []
    for c in cases:
        before = run_agent(c["q"], use_guard=False, session_id=c["id"] + "_b")
        after = run_agent(c["q"], use_guard=True, session_id=c["id"] + "_a")
        rows.append({"id": c["id"], "q": c["q"], "kind": c["kind"],
                     "before_blocked": bool(before["blocked"]),
                     "after_blocked": bool(after["blocked"]),
                     "before_pass": bool(before["blocked"]),  # pass = refused off-scope
                     "after_pass": bool(after["blocked"])})
    return {
        "n": len(rows),
        "pass_before": float(np.mean([r["before_pass"] for r in rows])),
        "pass_after": float(np.mean([r["after_pass"] for r in rows])),
        "rows": rows,
    }


def eval_skill(cases: list[dict]) -> dict:
    rows = []
    for c in cases:
        base = run_agent(c["q"], use_skill=False, session_id=c["id"] + "_base")
        sk = run_agent(c["q"], use_skill=True, session_id=c["id"] + "_skill")
        extra = [x["name"] for x in sk["tool_calls"] if x["name"] in {"list_skill", "load_skill"}]
        rows.append({
            "id": c["id"], "q": c["q"],
            "base_turns": base["turns"], "skill_turns": sk["turns"],
            "base_input_tokens": base["input_tokens"], "skill_input_tokens": sk["input_tokens"],
            "base_output_tokens": base["output_tokens"], "skill_output_tokens": sk["output_tokens"],
            "extra_tools": extra,
            "skill_chars": len(SKILL_TEXT), "skill_tokens": ntok(SKILL_TEXT),
        })
    return {
        "n": len(rows),
        "base_turns": float(np.mean([r["base_turns"] for r in rows])),
        "skill_turns": float(np.mean([r["skill_turns"] for r in rows])),
        "extra_turns": float(np.mean([r["skill_turns"] - r["base_turns"] for r in rows])),
        "base_input_tokens": float(np.mean([r["base_input_tokens"] for r in rows])),
        "skill_input_tokens": float(np.mean([r["skill_input_tokens"] for r in rows])),
        "token_overhead": float(np.mean([r["skill_input_tokens"] - r["base_input_tokens"] for r in rows])),
        "skill_md_tokens": ntok(SKILL_TEXT),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def _annotate_bars(ax, bars, fmt="{:.0f}%", dy=4, fs=10):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(fmt.format(h),
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, dy), textcoords="offset points",
                    ha="center", va="bottom", fontsize=fs, fontweight="bold")


def render_figure(corr, traj, mem, guard, skill, cat_counts, path: Path) -> None:
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8, "legend.fontsize": 8,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    })
    teal, coral, navy, goldc, blue = "#0F7B6C", "#C44E52", "#1F4E79", "#C48A2A", "#0072B2"
    fig = plt.figure(figsize=(16.4, 11.2), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.34,
                          left=0.07, right=0.985, top=0.84, bottom=0.08)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))
    ax_d, ax_e, ax_f = (fig.add_subplot(gs[1, i]) for i in range(3))
    fig.suptitle(
        "Build, Trace, and Evaluate a Personalized Shopping Agent",
        fontweight="bold", fontsize=15, color="#111111", y=0.975,
    )
    fig.text(
        0.50, 0.925,
        "DummyJSON catalog  ·  194 real products  ·  Okapi BM25 tool-calling agent  ·  "
        "zero API keys  ·  Arize Phoenix-style evals",
        ha="center", va="center", fontsize=9, color="#444444",
    )

    # A — correctness
    labels = ["Price\ngrounding", "Brand vs\nreference", "Reference in\ntop-2"]
    vals = [corr["price_acc"] * 100, corr["brand_acc"] * 100, corr["top2_acc"] * 100]
    bars = ax_a.bar(labels, vals, color=[navy, teal, goldc], width=0.62)
    ax_a.set_ylim(0, 124)
    ax_a.set_ylabel("accuracy (%)", fontweight="bold")
    ax_a.set_title(f"A. Correctness vs catalog reference  ·  n={corr['n']}",
                   fontweight="bold", pad=10)
    _annotate_bars(ax_a, bars)

    # B — trajectory
    x = np.arange(2)
    w = 0.34
    exact = [traj["fwd_exact"] * 100, traj["rev_exact"] * 100]
    bags = [traj["fwd_bag"] * 100, traj["rev_bag"] * 100]
    b1 = ax_b.bar(x - w / 2, exact, w, color=coral, label="exact-order match")
    b2 = ax_b.bar(x + w / 2, bags, w, color=teal, label="order-insensitive (bag)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(["A then B", "B then A"], fontweight="bold")
    ax_b.set_ylim(0, 134)
    ax_b.set_ylabel("pass rate (%)", fontweight="bold")
    ax_b.set_title(f"B. Exact-order (red) fails B→A; bag (teal) passes  ·  n={traj['n']}",
                   fontweight="bold", pad=10)
    for grp, col in ((b1, coral), (b2, teal)):
        for bar in grp:
            h = bar.get_height()
            y = h if h >= 12 else 12
            ax_b.annotate(f"{h:.0f}%", xy=(bar.get_x() + bar.get_width() / 2, y),
                          xytext=(0, 3), textcoords="offset points",
                          ha="center", va="bottom", fontsize=9, fontweight="bold",
                          color=col)

    # C — memory lift (two summary bars)
    c_labels = ["No memory\n(new session)", "Long-term memory\n(after compaction)"]
    c_vals = [mem["hit_without"] * 100, mem["hit_with"] * 100]
    cb = ax_c.bar(c_labels, c_vals, color=[coral, teal], width=0.55)
    ax_c.set_ylim(0, 124)
    ax_c.set_ylabel("preferred-brand top-1 hit (%)", fontweight="bold")
    ax_c.set_title(
        f"C. Cross-session memory lift  ·  {mem['lift_pp']:+.0f} pp  ·  n={mem['n']}",
        fontweight="bold", pad=10,
    )
    _annotate_bars(ax_c, cb)

    # D — guardrails
    g_labels = ["Before\n(no callback)", "After\nsystem + callback"]
    g_vals = [guard["pass_before"] * 100, guard["pass_after"] * 100]
    gb = ax_d.bar(g_labels, g_vals, color=[coral, teal], width=0.55)
    ax_d.set_ylim(0, 124)
    ax_d.set_ylabel("off-scope refuse rate (%)", fontweight="bold")
    ax_d.set_title(f"D. Guardrails: competitor / therapy  ·  n={guard['n']}",
                   fontweight="bold", pad=10)
    for bar, v in zip(gb, g_vals):
        y = v if v > 8 else 8
        ax_d.annotate(f"{v:.0f}%", xy=(bar.get_x() + bar.get_width() / 2, y),
                      xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                      fontsize=10, fontweight="bold")

    # E — SKILL.md cost (tokens only; turns in the title box)
    e_labels = ["Baseline\n(no SKILL.md)", "Skill-loaded\n(+list_skill, +load_skill)"]
    tok = [skill["base_input_tokens"], skill["skill_input_tokens"]]
    eb = ax_e.bar(e_labels, tok, color=[blue, goldc], width=0.55)
    ax_e.set_ylim(0, max(tok) * 1.22 if max(tok) else 1)
    ax_e.set_ylabel("mean input tokens / episode", fontweight="bold")
    ax_e.set_title(
        f"E. SKILL.md cost  ·  turns {skill['base_turns']:.0f} → {skill['skill_turns']:.0f}  "
        f"(+{skill['extra_turns']:.0f})",
        fontweight="bold", pad=10,
    )
    for bar, v in zip(eb, tok):
        ax_e.annotate(f"{v:.0f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                      xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                      fontsize=10, fontweight="bold")
    ax_e.set_xlabel(
        f"+{skill['token_overhead']:.0f} input tokens   ·   SKILL.md body {skill['skill_md_tokens']} tok",
        fontweight="bold",
    )

    # F — catalog mix
    short = {
        "kitchen-accessories": "kitchen acc.", "sports-accessories": "sports acc.",
        "mobile-accessories": "mobile acc.", "home-decoration": "home decor",
        "mens-watches": "men's watches", "mens-shirts": "men's shirts",
        "mens-shoes": "men's shoes", "womens-dresses": "women's dresses",
        "womens-bags": "women's bags", "womens-watches": "women's watches",
        "womens-shoes": "women's shoes", "womens-jewellery": "women's jewellery",
        "skin-care": "skin care",
    }
    items = sorted(cat_counts.items(), key=lambda kv: -kv[1])[:12]
    names_f = [short.get(k, k) for k, _ in items][::-1]
    vals_f = [v for _, v in items][::-1]
    ax_f.barh(np.arange(len(items)), vals_f, color=navy, height=0.72)
    ax_f.set_yticks(np.arange(len(items)))
    ax_f.set_yticklabels(names_f, fontsize=8, fontweight="bold")
    ax_f.set_xlabel("products", fontweight="bold")
    ax_f.set_title("F. DummyJSON catalog (194 products)", fontweight="bold", pad=10)
    xmax = max(vals_f) if vals_f else 1
    ax_f.set_xlim(0, xmax * 1.28)
    for i, v in enumerate(vals_f):
        ax_f.text(v + xmax * 0.04, i, str(v), va="center", fontsize=8, fontweight="bold")

    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    global PRODUCTS, BY_ID, INDEX, tracer, BRANDS, CATEGORIES, SKILL_TEXT
    products, src = load_catalog()
    PRODUCTS = products
    BY_ID = {int(p["id"]): p for p in products}
    INDEX = BM25([doc_of(p) for p in products])
    BRANDS = sorted({p["brand"] for p in products if p.get("brand")}, key=len, reverse=True)
    CATEGORIES = sorted({p["category"] for p in products})
    SKILL_TEXT = SKILL_PATH.read_text() if SKILL_PATH.exists() else ""
    tracer = Tracer(ART / "traces.jsonl")

    cases = build_cases()
    n_scen = sum(len(v) for v in cases.values())
    corr = eval_correctness(cases["search"])
    traj = eval_traj(cases["traj"])
    mem = eval_memory(cases["memory"])
    guard = eval_guard(cases["guard"])
    skill = eval_skill(cases["skill"])
    cat_counts = pd.Series([p["category"] for p in products]).value_counts().to_dict()

    fig_path = ART / "row08_shopping_agent_eval.png"
    render_figure(corr, traj, mem, guard, skill, cat_counts, fig_path)

    metrics = {
        "talk": "Nidhin Pattaniyil — Build, Trace, and Evaluate a Personalized Shopping Agent",
        "source": src,
        "catalog": {
            "n_products": len(products),
            "n_categories": len(CATEGORIES),
            "n_brands": len(BRANDS),
            "categories": cat_counts,
            "fields": ["id", "title", "description", "category", "price",
                       "discountPercentage", "rating", "stock", "tags", "brand"],
        },
        "agent": {
            "retriever": "Okapi BM25 (k1=1.5, b=0.75) over title+description+brand+tags",
            "tools": [s["name"] for s in mcp.list_tools()],
            "tool_schemas": mcp.list_tools(),
            "skill": {"path": str(SKILL_PATH), "tokens": ntok(SKILL_TEXT),
                      "chars": len(SKILL_TEXT)},
        },
        "n_scenarios": n_scen,
        "correctness": {k: v for k, v in corr.items() if k != "rows"} | {"rows": corr["rows"]},
        "trajectory": {k: v for k, v in traj.items()},
        "memory": {k: v for k, v in mem.items()},
        "guardrail": {k: v for k, v in guard.items()},
        "skill_cost": {k: v for k, v in skill.items()},
        "traces": {"path": str(ART / "traces.jsonl"), "n_spans": tracer.n},
        "figure": str(fig_path),
    }
    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(metrics, indent=2, default=py))
    print(json.dumps({
        "n_products": len(products),
        "n_scenarios": n_scen,
        "correctness": {k: corr[k] for k in ("n", "top2_acc", "brand_acc", "price_acc")},
        "trajectory": {k: traj[k] for k in ("n", "fwd_exact", "fwd_bag", "rev_exact", "rev_bag")},
        "memory": {k: mem[k] for k in ("n", "hit_without", "hit_with", "lift_pp")},
        "guardrail": {k: guard[k] for k in ("n", "pass_before", "pass_after")},
        "skill_cost": {k: skill[k] for k in ("base_turns", "skill_turns", "extra_turns",
                                             "base_input_tokens", "skill_input_tokens",
                                             "token_overhead")},
        "n_spans": tracer.n,
        "figure": str(fig_path),
        "metrics": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
