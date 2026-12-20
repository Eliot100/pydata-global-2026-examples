#!/usr/bin/env python3
"""Level-2 deep dive: privacy-preserving LLM telemetry on real OpenAssistant/oasst1.

Talk: Vijay Erramilli — "Counting What You Can't Keep: LLM Telemetry"

Pipeline
--------
1. Download 2,000 real OASST1 messages (20 x 100) via the HuggingFace Datasets
   Server API and cache them. Record the exact URL and row count.
2. HMAC-SHA256 keyed-hash user_id / session_id / run_id BEFORE any counting.
   Raw IDs never enter the analysis frame or artifacts.
3. Tokenize with a whitespace/BPE approximation; missing/null text → NaN, never 0.
4. HyperLogLog++ (p=14, ~16 KB) per-day distinct users/sessions/runs, then merge
   day sketches. Returning users are not double-counted.
5. Weighted Misra-Gries frequent-items sketch: when full, decrement every
   counter by the incoming weight. Report [lower, upper], never a point estimate.
6. Benchmark memory (linear exact sets vs constant sketches), HLL++ accuracy,
   interval coverage at k ∈ {32, 64, 128, 256}, and the missing-usage guard.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import pickle
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from datasketch import HyperLogLogPlusPlus

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
CACHE = Path("/workspace/pydata-hackathon/data/row07_oasst1_traces.json")
CACHE.parent.mkdir(parents=True, exist_ok=True)

DATASET = "OpenAssistant/oasst1"
HF_BASE = "https://datasets-server.huggingface.co/rows"
FIRST_PAGE_URL = (
    f"{HF_BASE}?dataset={DATASET}&config=default&split=train&offset=0&length=100"
)
URL_TEMPLATE = (
    f"{HF_BASE}?dataset={DATASET}&config=default&split=train&offset={{offset}}&length=100"
)
N_PAGES, PAGE_LEN, N_TARGET = 20, 100, 2000
P, TOPN = 14, 10
K_GRID = (32, 64, 128, 256)
SECRET = os.environ.get(
    "LLM_TELEMETRY_HMAC_KEY", "pydata-global-2026-llm-telemetry-demo-key"
).encode()
HEADERS = {"User-Agent": "pydata-hackathon-llm-telemetry/2.0"}


# ---------------------------------------------------------------------------
# Privacy-first keyed hashing + token estimate + sketches
# ---------------------------------------------------------------------------
def keyed_hash(value) -> str:
    """HMAC-SHA256; hex digest is the only identifier that may be stored."""
    return hmac.new(SECRET, str(value).encode("utf-8"), hashlib.sha256).hexdigest()


def tokens_from_text(text) -> float:
    """Whitespace / BPE-approx. Missing or empty text is NaN, never 0."""
    if text is None:
        return np.nan
    if isinstance(text, float) and not np.isfinite(text):
        return np.nan
    parts = str(text).split()
    if not parts:
        return np.nan
    return float(max(1, len(parts) * 4 // 3))


def day_bucket(value) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "unknown"
    s = str(value).strip()
    if not s or s.lower() in {"none", "null", "nan"}:
        return "unknown"
    return s[:10] if len(s) >= 10 else s


def new_hll() -> HyperLogLogPlusPlus:
    return HyperLogLogPlusPlus(p=P)


class WeightedMG:
    """Frequency-weighted Misra-Gries / decrement-all frequent-items sketch.

    When the table is full a new key is not inserted; every tracked counter is
    decremented by the incoming weight and non-positive counters are dropped.
    True heavy hitters survive. The guarantee with k counters on total weight W
    is  ê ≤ f ≤ ê + W/k, so we always report that closed interval.
    """

    def __init__(self, k: int):
        self.k = int(k)
        self.c: dict[str, float] = {}
        self.W = 0.0
        self.offset = 0.0

    def add(self, item: str, w: float) -> None:
        if w <= 0 or item is None:
            return
        w = float(w)
        self.W += w
        if item in self.c:
            self.c[item] += w
        elif len(self.c) < self.k:
            self.c[item] = w
        else:
            m = min(w, min(self.c.values()))
            self.offset += m
            self.c = {k: v - m for k, v in self.c.items() if v > m}
            if w > m and len(self.c) < self.k:
                self.c[item] = w - m

    def bounds(self, item: str) -> tuple[float, float]:
        est = float(self.c.get(item, 0.0))
        return est, est + self.offset


def relerr(est, exact) -> float:
    exact = float(exact)
    return float(abs(float(est) - exact) / exact) if exact else 0.0


def obj_bytes(obj) -> int:
    return int(len(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)))


def snap(hll: HyperLogLogPlusPlus, exact_set: set) -> dict:
    e = int(len(exact_set))
    c = float(hll.count())
    return {"exact": e, "hll": c, "rel_error": relerr(c, e)}


# ---------------------------------------------------------------------------
# Download 2,000 real OASST1 rows (paginate 20 x 100) and cache
# ---------------------------------------------------------------------------
def _inner_row(item) -> dict:
    if isinstance(item, dict) and "row" in item and isinstance(item["row"], dict):
        return item["row"]
    return item if isinstance(item, dict) else {}


def fetch_page(offset: int, tries: int = 6) -> list[dict]:
    url = URL_TEMPLATE.format(offset=offset)
    last_err: Exception | None = None
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=90)
            r.raise_for_status()
            payload = r.json()
            return [_inner_row(x) for x in payload.get("rows", [])]
        except Exception as exc:  # noqa: BLE001 — educational script, retry then raise
            last_err = exc
            time.sleep(1.25 * (attempt + 1))
    raise RuntimeError(f"HF Datasets Server failed at offset={offset}: {last_err}")


def load_or_download() -> tuple[list[dict], dict]:
    meta = {
        "dataset": DATASET,
        "config": "default",
        "split": "train",
        "first_page_url": FIRST_PAGE_URL,
        "url_template": URL_TEMPLATE,
        "pages": N_PAGES,
        "page_length": PAGE_LEN,
        "cache": str(CACHE),
    }
    if CACHE.exists():
        blob = json.loads(CACHE.read_text())
        rows = blob["rows"] if isinstance(blob, dict) and "rows" in blob else blob
        if isinstance(rows, list) and len(rows) >= N_TARGET:
            meta["n_rows"] = N_TARGET
            meta["downloaded"] = False
            return rows[:N_TARGET], meta
    rows: list[dict] = []
    for page in range(N_PAGES):
        chunk = fetch_page(page * PAGE_LEN)
        if not chunk:
            break
        rows.extend(chunk)
        time.sleep(0.12)
    rows = rows[:N_TARGET]
    if len(rows) < N_TARGET:
        raise RuntimeError(f"expected {N_TARGET} OASST1 rows, got {len(rows)}")
    meta["n_rows"] = len(rows)
    meta["downloaded"] = True
    CACHE.write_text(json.dumps({"source": meta, "n_rows": len(rows), "rows": rows}))
    return rows, meta


def extract_hashed(rows: list[dict]) -> pd.DataFrame:
    """Project raw OASST1 rows into a hashed analysis frame (no raw IDs)."""
    recs = []
    for row in rows:
        uid, tree, mid = row.get("user_id"), row.get("message_tree_id"), row.get("message_id")
        recs.append({
            "day": day_bucket(row.get("created_date")),
            "user": keyed_hash(f"user:{uid}") if uid is not None else None,
            "session": keyed_hash(f"sess:{tree}") if tree is not None else None,
            "run": keyed_hash(f"run:{mid}") if mid is not None else keyed_hash(f"run-fallback:{len(recs)}"),
            "lang": row.get("lang"),
            "tokens": tokens_from_text(row.get("text")),
        })
    return pd.DataFrame.from_records(recs)


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
def simulate_gateway_dropouts(df: pd.DataFrame, frac: float = 0.08, seed: int = 7) -> pd.DataFrame:
    """If OASST1 texts are nearly complete, simulate LLM-gateway usage dropouts.

    The pedagogical failure mode is coercing a missing `usage` field to 0.
    """
    out = df.copy()
    tok = out["tokens"].to_numpy(dtype=float, copy=True)
    n_miss = int(np.isnan(tok).sum())
    need = max(20, int(frac * len(tok)))
    if n_miss < need:
        rng = np.random.default_rng(seed)
        finite = np.flatnonzero(np.isfinite(tok))
        take = min(need - n_miss, len(finite))
        if take > 0:
            idx = rng.choice(finite, size=take, replace=False)
            tok[idx] = np.nan
            out["tokens"] = tok
    return out


def memory_curve(df: pd.DataFrame) -> list[dict]:
    """Exact hash-sets grow with cardinality; HLL++ / FI stay fixed-size."""
    rng = np.random.default_rng(2026)
    base = df.to_dict("records")
    users_pool = [r["user"] for r in base if r["user"]]
    sess_pool = [r["session"] for r in base if r["session"]]
    tok_pool = [float(r["tokens"]) for r in base if r["tokens"] is not None
                and np.isfinite(r["tokens"])]
    checkpoints = [250, 500, 1000, 2000, 5000, 10000, 25000, 50000, 100000]
    curve = []
    for n in checkpoints:
        stream = list(base[: min(n, len(base))])
        extra = n - len(stream)
        for i in range(max(0, extra)):
            # Sub-agent spawn: every extra event is a fresh run_id (high cardinality).
            stream.append({
                "user": users_pool[int(rng.integers(0, len(users_pool)))],
                "session": (sess_pool[int(rng.integers(0, len(sess_pool)))]
                            if rng.random() < 0.65 else keyed_hash(f"spawn-sess-{i}")),
                "run": keyed_hash(f"spawn-run-{i}"),
                "tokens": tok_pool[int(rng.integers(0, len(tok_pool)))] if tok_pool else 16.0,
                "day": "synth",
            })
        eu, es, er = set(), set(), set()
        hu, hs, hr = new_hll(), new_hll(), new_hll()
        fi = WeightedMG(64)
        for rec in stream:
            u, s, r = rec["user"], rec["session"], rec["run"]
            if u:
                eu.add(u); hu.update(u.encode("utf-8"))
            if s:
                es.add(s); hs.update(s.encode("utf-8"))
            if r:
                er.add(r); hr.update(r.encode("utf-8"))
            t = rec.get("tokens")
            if u and t is not None and np.isfinite(t):
                fi.add(u, float(t))
        curve.append({
            "n_traces": int(n),
            "exact_users": len(eu),
            "exact_sessions": len(es),
            "exact_runs": len(er),
            "exact_users_bytes": obj_bytes(eu),
            "exact_sessions_bytes": obj_bytes(es),
            "exact_runs_bytes": obj_bytes(er),
            "exact_sets_bytes": obj_bytes(eu) + obj_bytes(es) + obj_bytes(er),
            "hll_users_bytes": obj_bytes(hu),
            "hll_all_bytes": obj_bytes(hu) + obj_bytes(hs) + obj_bytes(hr),
            "hll_theoretical_bytes": 3 * (2 ** P),
            "fi_k64_bytes": obj_bytes(fi.c),
            "raw_json_bytes": len(json.dumps(stream).encode("utf-8")),
        })
    return curve


def daily_and_merged_hll(df: pd.DataFrame) -> tuple[dict, dict]:
    days = sorted(df["day"].dropna().unique().tolist())
    daily = {}
    hll_u, hll_s, hll_r = {}, {}, {}
    ex_u, ex_s, ex_r = {}, {}, {}
    for d in days:
        g = df[df["day"] == d]
        hu, hs, hr = new_hll(), new_hll(), new_hll()
        eu, es, er = set(), set(), set()
        for u, s, r in zip(g["user"], g["session"], g["run"]):
            if u:
                eu.add(u); hu.update(str(u).encode("utf-8"))
            if s:
                es.add(s); hs.update(str(s).encode("utf-8"))
            if r:
                er.add(r); hr.update(str(r).encode("utf-8"))
        hll_u[d], hll_s[d], hll_r[d] = hu, hs, hr
        ex_u[d], ex_s[d], ex_r[d] = eu, es, er
        daily[d] = {"users": snap(hu, eu), "sessions": snap(hs, es), "runs": snap(hr, er),
                    "n_rows": int(len(g))}
    mu, ms, mr = new_hll(), new_hll(), new_hll()
    for d in days:
        mu.merge(hll_u[d]); ms.merge(hll_s[d]); mr.merge(hll_r[d])
    all_u = set().union(*ex_u.values()) if ex_u else set()
    all_s = set().union(*ex_s.values()) if ex_s else set()
    all_r = set().union(*ex_r.values()) if ex_r else set()
    returning = {}
    if len(days) >= 2:
        returning["first_two_days_overlap_users"] = len(ex_u[days[0]] & ex_u[days[1]])
    merged = {
        "n_days": len(days),
        "users": snap(mu, all_u),
        "sessions": snap(ms, all_s),
        "runs": snap(mr, all_r),
        "returning": returning,
        "note": "Merged HLL++ = union of per-day sketches; returning users counted once.",
    }
    return daily, merged


def frequent_items_grid(df: pd.DataFrame) -> dict:
    spend: dict[str, float] = defaultdict(float)
    events: list[tuple[str, float]] = []
    for u, t in zip(df["user"], df["tokens"]):
        if not u or t is None or not np.isfinite(t):
            continue
        spend[str(u)] += float(t)
        events.append((str(u), float(t)))
    truth = sorted(spend.items(), key=lambda kv: -kv[1])[:TOPN]
    by_k = {}
    for k in K_GRID:
        mg = WeightedMG(k)
        for u, w in events:
            mg.add(u, w)
        rows = []
        for rank, (u, exact) in enumerate(truth, 1):
            lo, hi = mg.bounds(u)
            rows.append({
                "rank": rank,
                "user_hash": u[:16],
                "exact_tokens": float(exact),
                "lower_bound": float(lo),
                "upper_bound": float(hi),
                "interval_covers_truth": bool(lo <= exact <= hi),
            })
        by_k[str(k)] = {
            "k": k,
            "coverage": all(r["interval_covers_truth"] for r in rows),
            "n_covered": int(sum(r["interval_covers_truth"] for r in rows)),
            "n_checked": len(rows),
            "heavy_hitters": rows,
        }
    return {"k_grid": list(K_GRID), "by_k": by_k,
            "all_k_full_coverage": all(by_k[str(k)]["coverage"] for k in K_GRID)}


def missing_usage_guard(df: pd.DataFrame) -> dict:
    tok = df["tokens"].to_numpy(dtype=float, copy=True)
    n = int(tok.size)
    n_miss = int(np.isnan(tok).sum())
    n_obs = n - n_miss
    mean_skip = float(np.nanmean(tok)) if n_obs else float("nan")
    mean_zero = float(np.mean(np.nan_to_num(tok, nan=0.0))) if n else float("nan")
    total_obs = float(np.nansum(tok))
    under = (mean_skip - mean_zero) / mean_skip if mean_skip else 0.0
    return {
        "n_runs": n,
        "n_observed": n_obs,
        "n_missing": n_miss,
        "missing_rate": n_miss / n if n else 0.0,
        "mean_tokens_skipna": mean_skip,
        "mean_tokens_zerofill": mean_zero,
        "observed_token_total": total_obs,
        "zerofill_underestimate_frac": float(under),
        "note": ("Silent zero-fill treats unknown usage as 0, which pulls the "
                 "mean down and reports a false 'those runs cost nothing' total."),
    }


# ---------------------------------------------------------------------------
# Publication-quality figure
# ---------------------------------------------------------------------------
def render_figure(curve: list[dict], daily: dict, merged: dict, fi: dict,
                  missing: dict, path: Path) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    })
    fig = plt.figure(figsize=(14.4, 10.6), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.30,
                          left=0.07, right=0.98, top=0.88, bottom=0.08)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    fig.suptitle(
        "Counting What You Can't Keep  —  LLM Telemetry Sketches on OpenAssistant/oasst1",
        fontweight="bold", fontsize=14, color="#111111", y=0.97,
    )
    fig.text(
        0.50, 0.925,
        "HMAC-SHA256 keyed hashing before every count   ·   HLL++ p=14 (~16 KB)   ·   "
        "weighted Misra-Gries [lower, upper]   ·   missing usage = NaN, never 0",
        ha="center", va="center", fontsize=8.5, color="#444444",
    )

    # A — memory scaling
    ns = [c["n_traces"] for c in curve]
    ax_a.plot(ns, [c["exact_runs_bytes"] for c in curve], color="#D55E00",
              marker="o", lw=2.0, label="exact run_id set")
    ax_a.plot(ns, [c["exact_sessions_bytes"] for c in curve], color="#E69F00",
              marker="s", lw=1.8, label="exact session_id set")
    ax_a.plot(ns, [c["exact_users_bytes"] for c in curve], color="#CC79A7",
              marker="^", lw=1.8, label="exact user_id set")
    ax_a.plot(ns, [c["hll_all_bytes"] for c in curve], color="#0072B2",
              marker="D", lw=2.2, label="HLL++ ×3 (users+sess+runs)")
    ax_a.plot(ns, [c["fi_k64_bytes"] for c in curve], color="#009E73",
              marker="x", lw=1.8, label="Frequent-Items k=64")
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlabel("stream size (LLM messages / runs)", fontweight="bold")
    ax_a.set_ylabel("serialized memory (bytes)", fontweight="bold")
    ax_a.set_title("A. Memory: exact sets grow, sketches stay flat", fontweight="bold")
    ax_a.legend(loc="upper left", frameon=False, borderaxespad=0.2)

    # B — daily + merged HLL++ users
    days_sorted = sorted(daily.items(), key=lambda kv: -kv[1]["users"]["exact"])
    show = days_sorted[:6]
    labels = [d if d != "unknown" else "unknown" for d, _ in show] + ["MERGED"]
    exact_u = [v["users"]["exact"] for _, v in show] + [merged["users"]["exact"]]
    hll_u = [v["users"]["hll"] for _, v in show] + [merged["users"]["hll"]]
    x = np.arange(len(labels))
    w = 0.38
    b1 = ax_b.bar(x - w / 2, exact_u, w, color="#4C4C4C", label="exact distinct users")
    b2 = ax_b.bar(x + w / 2, hll_u, w, color="#0072B2", label="HLL++ distinct users")
    ymax = max(exact_u + hll_u) if (exact_u or hll_u) else 1.0
    ax_b.set_ylim(0, ymax * 1.38)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels, rotation=25, ha="right")
    ax_b.set_ylabel("distinct users", fontweight="bold")
    ax_b.set_xlabel("day bucket  (busiest days + full merge)", fontweight="bold")
    ax_b.set_title("B. Daily HLL++ vs exact, then merge across days", fontweight="bold")
    ax_b.legend(loc="upper left", frameon=False)
    if len(labels) <= 8:
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax_b.annotate(f"{h:.0f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                              xytext=(0, 3), textcoords="offset points",
                              ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    mu, ms, mr = merged["users"], merged["sessions"], merged["runs"]
    box = (f"merged rel. error\n"
           f"users    {mu['rel_error']*100:.2f}%\n"
           f"sessions {ms['rel_error']*100:.2f}%\n"
           f"runs     {mr['rel_error']*100:.2f}%")
    ax_b.text(0.56, 0.97, box, transform=ax_b.transAxes, ha="right", va="top",
              fontsize=8, fontweight="bold", family="monospace",
              bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F7FB",
                        edgecolor="#C5D0DE", linewidth=0.8))

    # C — heavy hitters with intervals at k=64
    k64 = fi["by_k"]["64"]["heavy_hitters"]
    ys = np.arange(len(k64), 0, -1)
    lowers = [h["lower_bound"] for h in k64]
    uppers = [h["upper_bound"] for h in k64]
    exacts = [h["exact_tokens"] for h in k64]
    ax_c.hlines(ys, lowers, uppers, color="#0072B2", linewidth=5.5, label="[lower, upper]")
    ax_c.scatter(lowers, ys, color="#0072B2", s=18, zorder=3)
    ax_c.scatter(uppers, ys, color="#0072B2", s=18, zorder=3)
    ax_c.scatter(exacts, ys, color="#D55E00", s=42, marker="D", zorder=4, label="exact truth")
    ax_c.set_yticks(ys)
    ax_c.set_yticklabels([f"#{h['rank']}  {h['user_hash'][:8]}" for h in k64], fontsize=8)
    ax_c.set_ylim(0.0, len(k64) + 0.8)
    ax_c.set_xlabel("token spend (HMAC-hashed user)", fontweight="bold")
    cov_bits = "   ".join(
        f"k={k}: {fi['by_k'][str(k)]['n_covered']}/{fi['by_k'][str(k)]['n_checked']}"
        for k in K_GRID
    )
    ax_c.set_title("C. Top-10 token burners  ·  intervals, never point estimates",
                   fontweight="bold")
    ax_c.legend(loc="lower right", frameon=False)
    ax_c.text(0.01, 0.02, f"coverage  {cov_bits}", transform=ax_c.transAxes,
              ha="left", va="bottom", fontsize=7.5, fontweight="bold", color="#00664A")

    # D — missing usage guard
    names = ["skip NaN\n(correct)", "zero-fill missing\n(corrupts mean)"]
    vals = [missing["mean_tokens_skipna"], missing["mean_tokens_zerofill"]]
    colors = ["#009E73", "#D55E00"]
    bars = ax_d.bar(names, vals, color=colors, width=0.55)
    ax_d.set_ylabel("mean tokens / run", fontweight="bold")
    ax_d.set_title("D. Missing usage: NaN vs silent 0", fontweight="bold")
    ytop = max(vals) * 1.45 if max(vals) > 0 else 1.0
    ax_d.set_ylim(0, ytop)
    for bar, val in zip(bars, vals):
        ax_d.annotate(f"{val:.2f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                      xytext=(0, 5), textcoords="offset points",
                      ha="center", va="bottom", fontsize=10, fontweight="bold")
    miss_pct = missing["missing_rate"] * 100
    under_pct = missing["zerofill_underestimate_frac"] * 100
    ax_d.text(
        0.50, 0.96,
        f"{missing['n_missing']} / {missing['n_runs']} runs missing usage  ({miss_pct:.1f}%)\n"
        f"zero-fill underestimates the observed mean by {under_pct:.1f}%",
        transform=ax_d.transAxes, ha="center", va="top", fontsize=8.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF6F0",
                  edgecolor="#E6C8B4", linewidth=0.8),
    )

    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rows, src_meta = load_or_download()
    df = extract_hashed(rows)
    df = simulate_gateway_dropouts(df)
    curve = memory_curve(df)
    daily, merged = daily_and_merged_hll(df)
    fi = frequent_items_grid(df)
    missing = missing_usage_guard(df)
    fig_path = ART / "row07_llm_telemetry_sketches.png"
    render_figure(curve, daily, merged, fi, missing, fig_path)

    lang_counts = (
        df["lang"].fillna("unknown").astype(str).value_counts().head(12).astype(int).to_dict()
    )
    metrics = {
        "talk": "Vijay Erramilli — Counting What You Can't Keep: LLM Telemetry",
        "source": {**src_meta, "n_rows": int(len(rows))},
        "privacy": {
            "method": "HMAC-SHA256",
            "raw_ids_retained_in_artifacts": False,
            "analysis_columns": ["day", "user", "session", "run", "lang", "tokens"],
        },
        "token_estimate": {
            "formula": "max(1, len(text.split()) * 4 // 3)",
            "missing_text": "NaN (never 0)",
        },
        "memory": {
            "hll_p": P,
            "hll_theoretical_bytes_per_sketch": 2 ** P,
            "curve": curve,
        },
        "hllpp": {"p": P, "daily": daily, "merged": merged},
        "frequent_items": {
            "algorithm": "weighted Misra-Gries (decrement-all when full)",
            "report": "[lower_bound, upper_bound] = [ê, ê + W/k]",
            **fi,
        },
        "missing_usage": missing,
        "lang_top": lang_counts,
        "figure": str(fig_path),
    }
    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({
        "n_rows": src_meta.get("n_rows", len(rows)),
        "url": FIRST_PAGE_URL,
        "cache": str(CACHE),
        "merged_hll": merged,
        "fi_all_k_full_coverage": fi["all_k_full_coverage"],
        "missing_usage_underestimate_frac": missing["zerofill_underestimate_frac"],
        "figure": str(fig_path),
        "metrics": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
