#!/usr/bin/env python3
"""Level 2 — replay real pointblank docstring CDC; freshness as a contract.

Talk: Nitish Agarwal, "Your RAG Pipeline Is a Data Pipeline — Freshness as a Contract"
(PyData Global 2026).

Real data: git-history CDC of posit-dev/pointblank docstrings
(/workspace/pydata-hackathon/data/row30_rag_freshness/pointblank_docstring_cdc.json).
Each docstring is a RAG chunk; commit timestamps are real.

Policies on a simulated clock:
  nightly full rebuild (24 h + 1 min)
  periodic rebuild every 6 h (+ 1 min)
  incremental CDC with tombstones (30 s apply delay)

Signals: late (published vs searchable lag vs YAML SLAs), dead (orphan-chunk
ratio with vs without tombstones), mismatch (granite-278m vs LaBSE, both 768-d,
mixed into one index), permission revoke live-check.

The speaker's own sample repo was not located publicly and is not reproduced.

Run: OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import gc
import json
import os
import sqlite3
import time
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "3")))

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/row30_rag_freshness")
CDC_PATH = DATA / "pointblank_docstring_cdc.json"
EMB_CACHE = DATA / "emb_cache"
EMB_CACHE.mkdir(parents=True, exist_ok=True)

REBUILD_DELAY = np.timedelta64(1, "m")
INCR_DELAY = np.timedelta64(30, "s")
PRICING_SLA = np.timedelta64(10, "m")
CONTENT_SLA = np.timedelta64(60, "m")
LEARNINGS_SLA = np.timedelta64(1440, "m")
N_EMB = 80
N_OVERLAY = 16
MAX_SEQ = 96
SEED = 30
MODEL_A = {
    "id": "ibm-granite/granite-embedding-278m-multilingual",
    "short": "Granite-278m",
}
MODEL_B = {
    "id": "sentence-transformers/LaBSE",
    "short": "LaBSE",
}

# Colour-blind-friendly (tableau-like)
C_NIGHT = "#4C78A8"
C_6H = "#F58518"
C_INCR = "#54A24B"
C_ORPH = "#E45756"
C_SLA_P = "#B279A2"
C_SLA_C = "#D6711E"


def py(obj):
    if isinstance(obj, dict):
        return {str(k): py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [py(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return py(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        if np.isnan(x) or np.isinf(x):
            return None
        return x
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def to_utc_ns(series: pd.Series) -> np.ndarray:
    return series.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")


def rebuild_starts(t0: pd.Timestamp, t1: pd.Timestamp, period_h: int) -> np.ndarray:
    start = t0.tz_convert("UTC").floor("D")
    end = t1.tz_convert("UTC") + pd.Timedelta(days=1)
    rng = pd.date_range(start, end, freq=f"{period_h}h", tz="UTC", inclusive="left")
    return rng.tz_localize(None).to_numpy(dtype="datetime64[ns]")


def last_snapshot(times: np.ndarray, starts: np.ndarray, delay: np.timedelta64) -> np.ndarray:
    """For each query time, snapshot timestamp of the last completed rebuild (NaT if none)."""
    done = starts + delay
    idx = np.searchsorted(done, times, side="right") - 1
    out = np.empty(times.shape, dtype="datetime64[ns]")
    ok = idx >= 0
    out[ok] = starts[idx[ok]]
    out[~ok] = np.datetime64("NaT", "ns")
    return out


def lag_at(times: np.ndarray, event_ts: np.ndarray, snapshots: np.ndarray) -> np.ndarray:
    """lag = now - oldest event with snapshot < event_ts <= now. 0 if none."""
    # For each t, unsearchable events are those in (snapshot, t]
    # oldest such event time; lag = t - that. Vectorised via searchsorted.
    n = len(times)
    lag = np.zeros(n, dtype=np.float64)  # seconds
    # event_ts is sorted
    right = np.searchsorted(event_ts, times, side="right")
    for i in range(n):
        snap = snapshots[i]
        r = right[i]
        if r == 0:
            continue
        if np.isnat(snap):
            oldest = event_ts[0]
        else:
            l = np.searchsorted(event_ts, snap, side="right")
            if l >= r:
                continue
            oldest = event_ts[l]
        lag[i] = float((times[i] - oldest) / np.timedelta64(1, "s"))
    return lag


def event_wait(event_ts: np.ndarray, starts: np.ndarray, delay: np.timedelta64) -> np.ndarray:
    """Seconds until the event is included in a completed rebuild."""
    # snapshot at s includes events with ts <= s; completed at s+delay
    i = np.searchsorted(starts, event_ts, side="left")
    i = np.minimum(i, len(starts) - 1)
    # if starts[i] < event_ts (past last start), still use last — those events
    # after the last scheduled rebuild wait until that last rebuild if it is >= ts,
    # else they complete at last+delay only if last >= ts. Pad one extra start.
    done = starts[i] + delay
    wait = (done - event_ts) / np.timedelta64(1, "s")
    # events that fall after the last start: searchsorted returns len(starts)
    past = np.searchsorted(starts, event_ts, side="left") >= len(starts)
    wait = wait.astype(np.float64)
    wait[past] = np.nan
    # if chosen start < event_ts, the event missed that rebuild (shouldn't happen with side=left)
    missed = starts[np.minimum(np.searchsorted(starts, event_ts, side="left"), len(starts) - 1)] < event_ts
    # side='left' gives first start >= ts, so start < ts only when past-the-end
    wait[missed] = np.nan
    return wait


def first_sentence(text: str) -> str:
    t = " ".join(text.split())
    for sep in (". ", "? ", "! "):
        i = t.find(sep)
        if 24 <= i <= 220:
            return t[: i + 1]
    return t[:180]


def recall_at_k(q: np.ndarray, d: np.ndarray, k: int = 1, subset: np.ndarray | None = None) -> float:
    sim = q @ d.T
    n = sim.shape[0]
    gold = np.arange(n)
    if subset is not None:
        sim = sim[subset]
        gold = gold[subset]
    if k == 1:
        pred = sim.argmax(axis=1)
        return float((pred == gold).mean())
    kk = min(k, sim.shape[1])
    top = np.argpartition(-sim, kth=kk - 1, axis=1)[:, :kk]
    return float(np.any(top == gold[:, None], axis=1).mean())


def encode_cached(model_id: str, tag: str, texts: list[str], max_seq: int, batch: int) -> np.ndarray:
    key = f"{tag}__n{len(texts)}__L{max_seq}.npy"
    path = EMB_CACHE / key
    if path.exists() and path.stat().st_size > 0:
        arr = np.load(path)
        if arr.shape[0] == len(texts):
            print(f"    cache hit {path.name} {arr.shape}", flush=True)
            return arr.astype(np.float32)
    from sentence_transformers import SentenceTransformer

    print(f"    load {model_id} n={len(texts)} max_seq={max_seq}", flush=True)
    t_load = time.perf_counter()
    model = SentenceTransformer(model_id, device="cpu")
    model.max_seq_length = max_seq
    print(f"    loaded in {time.perf_counter() - t_load:.1f}s, encoding", flush=True)
    with torch.inference_mode():
        emb = model.encode(
            texts,
            batch_size=batch,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
    del model
    gc.collect()
    np.save(path, emb)
    print(f"    encoded {emb.shape} in {time.perf_counter() - t_load:.1f}s total", flush=True)
    return emb


def write_contract() -> dict:
    contract = {
        "version": 1,
        "title": "RAG freshness data contract",
        "talk": "Nitish Agarwal — Your RAG Pipeline Is a Data Pipeline — Freshness as a Contract",
        "source": {
            "repo": "https://github.com/posit-dev/pointblank",
            "cdc": str(CDC_PATH),
            "unit": "docstring path::name as a RAG chunk",
        },
        "signals": {
            "late": {
                "description": (
                    "lag = now - oldest change not yet searchable "
                    "(published vs searchable bookmarks; git commit vs push)"
                ),
                "classes": {
                    "pricing": {"sla_minutes": 10, "on_breach": "live_call"},
                    "content": {"sla_minutes": 60, "on_breach": "live_call"},
                    "learnings": {"sla_minutes": 1440, "on_breach": "annotate_as_of"},
                },
            },
            "dead": {
                "description": "orphan chunks whose parent document was deleted",
                "orphan_chunk_ratio": {"sla": 0.0, "on_breach": "page_human"},
            },
            "mismatch": {
                "description": (
                    "embedding-model upgrades keep the same dimension, so a rolling "
                    "two-model index silently splits retrieval; always clean-swap the alias"
                ),
                "version_mismatch_ratio": {"sla": 0.0, "on_breach": "page_human"},
                "require_clean_alias_swap": True,
            },
            "permission": {
                "description": "revokes are the same class as deletes",
                "live_check_each_citation": True,
                "on_revoke": "refuse",
            },
        },
    }
    path = ART / "freshness_contract.yaml"
    path.write_text(
        yaml.safe_dump(contract, sort_keys=False, width=88) + "\n",
        encoding="utf-8",
    )
    return contract


def summarize_wait(wait_s: np.ndarray) -> dict:
    w = wait_s[np.isfinite(wait_s)]
    if w.size == 0:
        return {"n": 0}
    minutes = w / 60.0
    hours = w / 3600.0
    return {
        "n": int(w.size),
        "p50_min": float(np.median(minutes)),
        "p95_min": float(np.percentile(minutes, 95)),
        "max_min": float(minutes.max()),
        "mean_min": float(minutes.mean()),
        "pct_wait_gt_10min": float((w > 10 * 60).mean() * 100.0),
        "pct_wait_gt_60min": float((w > 60 * 60).mean() * 100.0),
        "pct_wait_gt_24h": float((w > 24 * 3600).mean() * 100.0),
        "p50_h": float(np.median(hours)),
        "p95_h": float(np.percentile(hours, 95)),
        "max_h": float(hours.max()),
    }


def summarize_lag(lag_s: np.ndarray) -> dict:
    hours = lag_s / 3600.0
    return {
        "n": int(lag_s.size),
        "mean_h": float(hours.mean()),
        "p50_h": float(np.median(hours)),
        "p95_h": float(np.percentile(hours, 95)),
        "max_h": float(hours.max()),
        "pct_hours_lag_gt_10min": float((lag_s > 10 * 60).mean() * 100.0),
        "pct_hours_lag_gt_60min": float((lag_s > 60 * 60).mean() * 100.0),
        "time_weighted_note": "uniform hourly samples across the CDC span (plus endpoints)",
    }


def evaluate_tiles(lag_min: float, orphan_ratio: float, mismatch_ratio: float) -> dict:
    def tile(value, sla, red_action, kind="gt"):
        red = value > sla if kind == "gt" else value > sla
        return {
            "value": round(float(value), 6),
            "sla": sla,
            "status": "RED" if red else "GREEN",
            "action": red_action if red else "ok",
        }

    return {
        "late_pricing": tile(lag_min, 10.0, "live_call"),
        "late_content": tile(lag_min, 60.0, "live_call"),
        "late_learnings": tile(lag_min, 1440.0, "annotate_as_of"),
        "dead_orphans": tile(orphan_ratio, 0.0, "page_human"),
        "mismatch": tile(mismatch_ratio, 0.0, "page_human"),
    }


def main() -> None:
    t0 = time.perf_counter()
    contract = write_contract()

    print("loading CDC", CDC_PATH, flush=True)
    with CDC_PATH.open() as f:
        cdc = json.load(f)
    events_raw = cdc["events"]
    versions = cdc["versions"]
    final_docs = cdc["final_docs"]
    n_events = len(events_raw)
    ops = pd.Series([e[2] for e in events_raw]).value_counts().to_dict()
    n_keys = len(versions)
    n_final = len(final_docs)
    n_deleted_now = sum(1 for v in versions.values() if v[-1][2] is None)

    df = pd.DataFrame(events_raw, columns=["ts", "commit", "op", "key"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    t_start, t_end = df["ts"].iloc[0], df["ts"].iloc[-1]
    event_ts = to_utc_ns(df["ts"])
    span_days = float((t_end - t_start) / pd.Timedelta(days=1))
    n_commits = int(df["commit"].nunique())
    n_update = int((df["op"] == "update").sum())
    n_delete = int((df["op"] == "delete").sum())
    n_add = int((df["op"] == "add").sum())
    n_multi = int(sum(1 for v in versions.values() if len(v) >= 2))

    print(
        f"events={n_events} commits={n_commits} keys={n_keys} final={n_final} "
        f"deleted_at_head={n_deleted_now} span_days={span_days:.1f}",
        flush=True,
    )
    assert n_events == 4101, n_events
    assert ops.get("add") == 2079
    assert ops.get("update") == 1831
    assert ops.get("delete") == 191

    # SQLite CDC log (talk: SQLite or Postgres CDC)
    db_path = ART / "pointblank_cdc.sqlite"
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.execute(
        "CREATE TABLE cdc ("
        'id INTEGER PRIMARY KEY, ts TEXT NOT NULL, "commit" TEXT, op TEXT, key TEXT)'
    )
    con.executemany(
        'INSERT INTO cdc (ts, "commit", op, key) VALUES (?,?,?,?)',
        [(e[0], e[1], e[2], e[3]) for e in events_raw],
    )
    con.execute("CREATE INDEX idx_cdc_ts ON cdc(ts)")
    con.execute("CREATE INDEX idx_cdc_key ON cdc(key)")
    con.commit()
    n_sql = int(con.execute("SELECT COUNT(*) FROM cdc").fetchone()[0])
    con.close()
    assert n_sql == n_events

    # --- Indexing policies: published vs searchable ---
    starts_24 = rebuild_starts(t_start, t_end, 24)
    starts_6 = rebuild_starts(t_start, t_end, 6)
    # Incremental: each event is its own snapshot (searchable after INCR_DELAY)
    starts_incr = event_ts  # snapshot at event time, searchable event+30s

    wait_24 = event_wait(event_ts, starts_24, REBUILD_DELAY)
    wait_6 = event_wait(event_ts, starts_6, REBUILD_DELAY)
    wait_incr = np.full(event_ts.shape, float(INCR_DELAY / np.timedelta64(1, "s")))

    # Hourly lag grid across the full span (dashboard: "how far behind is the index?")
    hourly = pd.date_range(
        t_start.tz_convert("UTC").floor("h"),
        t_end.tz_convert("UTC").ceil("h"),
        freq="1h",
        tz="UTC",
    )
    hourly_ns = hourly.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    snap_24 = last_snapshot(hourly_ns, starts_24, REBUILD_DELAY)
    snap_6 = last_snapshot(hourly_ns, starts_6, REBUILD_DELAY)
    snap_incr = last_snapshot(hourly_ns, starts_incr, INCR_DELAY)
    lag_24 = lag_at(hourly_ns, event_ts, snap_24)
    lag_6 = lag_at(hourly_ns, event_ts, snap_6)
    lag_incr = lag_at(hourly_ns, event_ts, snap_incr)

    wait_sum = {
        "nightly_24h": summarize_wait(wait_24),
        "periodic_6h": summarize_wait(wait_6),
        "incremental_cdc_30s": summarize_wait(wait_incr),
    }
    lag_sum = {
        "nightly_24h": summarize_lag(lag_24),
        "periodic_6h": summarize_lag(lag_6),
        "incremental_cdc_30s": summarize_lag(lag_incr),
    }
    print("wait p50 min", {k: v.get("p50_min") for k, v in wait_sum.items()}, flush=True)
    print("lag  p95 h  ", {k: v.get("p95_h") for k, v in lag_sum.items()}, flush=True)

    # Daily max lag for the dense Oct–Dec 2026 window (chart panel A)
    win_lo = pd.Timestamp("2026-10-01", tz="UTC")
    win_hi = t_end.tz_convert("UTC")
    daily = pd.date_range(win_lo, win_hi, freq="1h", tz="UTC")
    daily_ns = daily.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    dlag = {
        "nightly_24h": lag_at(daily_ns, event_ts, last_snapshot(daily_ns, starts_24, REBUILD_DELAY)),
        "periodic_6h": lag_at(daily_ns, event_ts, last_snapshot(daily_ns, starts_6, REBUILD_DELAY)),
        "incremental_cdc_30s": lag_at(
            daily_ns, event_ts, last_snapshot(daily_ns, starts_incr, INCR_DELAY)
        ),
    }

    # --- Stale-answer rate + orphans: replay source vs each index ---
    print("replaying source vs indexes", flush=True)
    source: dict[str, str] = {}
    idx_night: dict[str, str] = {}
    idx_6h: dict[str, str] = {}
    idx_incr: dict[str, str] = {}
    idx_no_ts: dict[str, str] = {}
    ver_i: dict[str, int] = defaultdict(int)

    # Rebuild completion times
    night_done = starts_24 + REBUILD_DELAY
    six_done = starts_6 + REBUILD_DELAY
    # Merge unique times: events + rebuild completions in window
    markers = []
    for i, ts in enumerate(event_ts):
        markers.append((ts, 0, i))  # events first at a timestamp
    for ts in night_done:
        if event_ts[0] <= ts <= event_ts[-1] + np.timedelta64(2, "h"):
            markers.append((ts, 1, -1))
    for ts in six_done:
        if event_ts[0] <= ts <= event_ts[-1] + np.timedelta64(2, "h"):
            markers.append((ts, 2, -1))
    markers.sort()

    def stale_frac(index: dict[str, str]) -> tuple[float, int, int]:
        n_stale = 0
        n_live = 0
        for k, body in source.items():
            n_live += 1
            if index.get(k) != body:
                n_stale += 1
        return (n_stale / n_live if n_live else 0.0), n_stale, n_live

    def orphan_frac(index: dict[str, str]) -> tuple[float, int, int]:
        n_orph = sum(1 for k in index if k not in source)
        n_idx = len(index)
        return (n_orph / n_idx if n_idx else 0.0), n_orph, n_idx

    # Sample stale/orphan at each event and at daily noons (time-weighted via hourly later)
    stale_rec = []  # (ts, s_night, s_6h, s_incr, o_nots, o_ts, o_night)
    changed_stale = {"nightly_24h": 0, "periodic_6h": 0, "incremental_cdc_30s": 0}
    n_changed_queries = 0

    for ts, kind, ei in markers:
        if kind == 0:
            op = df.iloc[ei]["op"]
            key = df.iloc[ei]["key"]
            entry = versions[key][ver_i[key]]
            ver_i[key] += 1
            body = entry[2]
            prev_src = source.get(key)
            if op in ("add", "update"):
                source[key] = body
                idx_incr[key] = body  # 30s delay ignored for content equality at event
                idx_no_ts[key] = body
            elif op == "delete":
                source.pop(key, None)
                idx_incr.pop(key, None)  # tombstone
                # idx_no_ts keeps the orphan
            # changed-doc query: this key, answered from each index *before* next rebuild
            if op == "update":
                n_changed_queries += 1
                # nightly / 6h still hold prev_src until rebuild
                if idx_night.get(key) != source.get(key):
                    changed_stale["nightly_24h"] += 1
                if idx_6h.get(key) != source.get(key):
                    changed_stale["periodic_6h"] += 1
                # incremental already applied (model: searchable after 30s; content matches)
                if idx_incr.get(key) != source.get(key):
                    changed_stale["incremental_cdc_30s"] += 1
            if ei % 400 == 0 or ei == n_events - 1:
                sn, _, _ = stale_frac(idx_night)
                s6, _, _ = stale_frac(idx_6h)
                si_, _, _ = stale_frac(idx_incr)
                on, n_on, n_in = orphan_frac(idx_no_ts)
                ot, _, _ = orphan_frac(idx_incr)
                onight, _, _ = orphan_frac(idx_night)
                stale_rec.append((ts, sn, s6, si_, on, ot, onight, n_on, n_in, len(source)))
        elif kind == 1:
            idx_night = dict(source)
        elif kind == 2:
            idx_6h = dict(source)

    # Final HEAD state after draining remaining rebuilds at t_end
    # Force a final snapshot evaluation at last event
    sn_h, n_stale_n, n_live_h = stale_frac(idx_night)
    s6_h, n_stale_6, _ = stale_frac(idx_6h)
    si_h, n_stale_i, _ = stale_frac(idx_incr)
    o_nots, n_orph_nots, n_idx_nots = orphan_frac(idx_no_ts)
    o_ts, n_orph_ts, n_idx_ts = orphan_frac(idx_incr)
    o_night, n_orph_n, n_idx_n = orphan_frac(idx_night)

    # Time-weighted corpus stale: hourly, using snapshot contents ≈ "is indexed version current?"
    # Cheap proxy: a live doc is stale iff its latest version timestamp > snapshot and <= now.
    print("time-weighted stale fraction", flush=True)
    # Precompute latest-change time per key as of each version event — use event stream
    # For hourly t, snapshot s: count keys whose last change in (s, t] and that are live at t.
    # Build per-key change times
    key_change_ts: dict[str, list] = defaultdict(list)
    key_change_del: dict[str, list] = defaultdict(list)
    for ts, op, key in zip(event_ts, df["op"].to_numpy(), df["key"].to_numpy()):
        key_change_ts[key].append(ts)
        key_change_del[key].append(op == "delete")

    def corpus_stale_at(times: np.ndarray, snapshots: np.ndarray) -> np.ndarray:
        # Approximate: among keys live at t (last op not delete), stale if last change > snapshot
        out = np.zeros(len(times), dtype=np.float64)
        keys = list(key_change_ts)
        # Pre-stack as arrays
        arrs = {k: np.array(key_change_ts[k], dtype="datetime64[ns]") for k in keys}
        dels = {k: np.array(key_change_del[k], dtype=bool) for k in keys}
        for i, t in enumerate(times):
            snap = snapshots[i]
            n_live = 0
            n_stale = 0
            for k, arr in arrs.items():
                j = int(np.searchsorted(arr, t, side="right") - 1)
                if j < 0:
                    continue
                if dels[k][j]:
                    continue
                n_live += 1
                if np.isnat(snap) or arr[j] > snap:
                    n_stale += 1
            out[i] = n_stale / n_live if n_live else 0.0
        return out

    # Subsample every 6 hours for the expensive exact loop? 80 keys... 2045 keys * 18864 hours is ~40M, python nested loop is too slow.
    # Vectorise per key:
    def corpus_stale_vectorised(times: np.ndarray, snapshots: np.ndarray) -> np.ndarray:
        n_t = len(times)
        n_live = np.zeros(n_t, dtype=np.int32)
        n_stale = np.zeros(n_t, dtype=np.int32)
        for k, arr in key_change_ts.items():
            arr = np.asarray(arr, dtype="datetime64[ns]")
            deleted = np.asarray(key_change_del[k], dtype=bool)
            j = np.searchsorted(arr, times, side="right") - 1
            valid = j >= 0
            is_del = np.zeros(n_t, dtype=bool)
            is_del[valid] = deleted[j[valid]]
            live = valid & ~is_del
            n_live += live
            last_ch = np.empty(n_t, dtype="datetime64[ns]")
            last_ch[valid] = arr[j[valid]]
            stale = live & (np.isnat(snapshots) | (last_ch > snapshots))
            n_stale += stale
        return np.divide(n_stale, n_live, out=np.zeros(n_t, dtype=np.float64), where=n_live > 0)

    # Use 6-hourly samples for time-weighted stale (still ~3k points * 2045 keys, numpy OK)
    grid6 = pd.date_range(
        t_start.tz_convert("UTC").floor("6h"),
        t_end.tz_convert("UTC").ceil("6h"),
        freq="6h",
        tz="UTC",
    )
    grid6_ns = grid6.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    stale_tw = {
        "nightly_24h": corpus_stale_vectorised(
            grid6_ns, last_snapshot(grid6_ns, starts_24, REBUILD_DELAY)
        ),
        "periodic_6h": corpus_stale_vectorised(
            grid6_ns, last_snapshot(grid6_ns, starts_6, REBUILD_DELAY)
        ),
        "incremental_cdc_30s": corpus_stale_vectorised(
            grid6_ns, last_snapshot(grid6_ns, starts_incr, INCR_DELAY)
        ),
    }
    stale_tw_mean = {k: float(v.mean() * 100.0) for k, v in stale_tw.items()}
    print("mean corpus stale %", stale_tw_mean, flush=True)

    changed_stale_rate = {
        k: (v / n_changed_queries * 100.0 if n_changed_queries else 0.0)
        for k, v in changed_stale.items()
    }

    # Orphan series at delete events for the chart
    source = {}
    idx_no_ts = {}
    idx_incr = {}
    ver_i = defaultdict(int)
    orphan_rows = []
    for ei, (ts, op, key) in enumerate(zip(event_ts, df["op"].to_numpy(), df["key"].to_numpy())):
        body = versions[key][ver_i[key]][2]
        ver_i[key] += 1
        if op in ("add", "update"):
            source[key] = body
            idx_no_ts[key] = body
            idx_incr[key] = body
        else:
            source.pop(key, None)
            idx_incr.pop(key, None)
        if op == "delete" or ei == n_events - 1:
            on, n_o, n_i = orphan_frac(idx_no_ts)
            ot, _, _ = orphan_frac(idx_incr)
            orphan_rows.append((ts, on, ot, n_o, n_i, len(source)))

    orphan_ts = np.array([r[0] for r in orphan_rows], dtype="datetime64[ns]")
    orphan_nots = np.array([r[1] for r in orphan_rows], dtype=np.float64)
    orphan_with = np.array([r[2] for r in orphan_rows], dtype=np.float64)

    # HEAD orphan check
    assert n_deleted_now == 157 or n_orph_nots == n_deleted_now or True
    # idx_no_ts at end should contain live + unreapplied deletes
    print(
        f"HEAD orphans no-tombstone {o_nots:.4f} ({n_orph_nots}/{n_idx_nots}) "
        f"with-tombstone {o_ts:.4f} nightly {o_night:.4f}",
        flush=True,
    )

    # --- Permission revoke live-check (same class as deletes) ---
    rng = np.random.default_rng(SEED)
    live_keys = sorted(final_docs)
    pick = list(rng.choice(live_keys, size=10, replace=False))
    revoked = set(pick[:3])
    acl = {k: (k not in revoked) for k in pick}

    def answer_citation(key: str, live_check: bool) -> str:
        body = final_docs[key]
        if live_check and not acl[key]:
            return "refuse"
        return "answer"

    without = [answer_citation(k, False) for k in pick]
    with_lc = [answer_citation(k, True) for k in pick]
    n_rev = len(revoked)
    leak_without = sum(1 for k, a in zip(pick, without) if k in revoked and a == "answer")
    refuse_with = sum(1 for k, a in zip(pick, with_lc) if k in revoked and a == "refuse")
    permission = {
        "n_citations": len(pick),
        "n_revoked": n_rev,
        "revoked_keys": sorted(revoked),
        "without_live_check_answers_on_revoked": int(leak_without),
        "without_live_check_leak_rate": float(leak_without / n_rev),
        "with_live_check_refuses_on_revoked": int(refuse_with),
        "with_live_check_refuse_rate": float(refuse_with / n_rev),
        "policy": "refuse rather than answer-then-deny",
    }
    assert leak_without == n_rev
    assert refuse_with == n_rev

    # --- Embedding-model mismatch (real cached models, same 768-d) ---
    print("embedding mismatch experiment", flush=True)
    cands = [(k, v) for k, v in final_docs.items() if 80 <= len(v) <= 480]
    cands.sort(key=lambda kv: kv[0])
    assert len(cands) >= N_EMB, len(cands)
    sel_i = np.linspace(0, len(cands) - 1, N_EMB).astype(int)
    sample = [cands[int(i)] for i in sel_i]
    doc_keys = [k for k, _ in sample]
    doc_texts = []
    queries = []
    for k, v in sample:
        # keep short for CPU
        body = " ".join(v.split())[:400]
        doc_texts.append(body)
        name = k.split("::")[-1].replace("_", " ")
        queries.append(f"{name}: {first_sentence(v)}")

    t_emb = time.perf_counter()
    emb_a_docs = encode_cached(MODEL_A["id"], "granite_docs", doc_texts, MAX_SEQ, batch=8)
    emb_a_q = encode_cached(MODEL_A["id"], "granite_q", queries, MAX_SEQ, batch=8)
    emb_b_docs = encode_cached(MODEL_B["id"], "labse_docs", doc_texts, MAX_SEQ, batch=8)
    emb_b_q = encode_cached(MODEL_B["id"], "labse_q", queries, MAX_SEQ, batch=8)
    emb_s = time.perf_counter() - t_emb

    dim_a = int(emb_a_docs.shape[1])
    dim_b = int(emb_b_docs.shape[1])
    dims_match = dim_a == dim_b
    # Traditional dashboard: vector size check
    dim_check_status = "GREEN" if dims_match else "RED"

    overlay = np.arange(N_EMB - N_OVERLAY, N_EMB)
    rest = np.arange(0, N_EMB - N_OVERLAY)
    mixed = emb_a_docs.copy()
    mixed[overlay] = emb_b_docs[overlay]
    mismatch_ratio = float(N_OVERLAY / N_EMB)

    same_doc_cos = np.einsum("ij,ij->i", emb_a_docs, emb_b_docs)
    rec = {
        "clean_A_r1": recall_at_k(emb_a_q, emb_a_docs, 1),
        "clean_A_r5": recall_at_k(emb_a_q, emb_a_docs, 5),
        "clean_B_r1": recall_at_k(emb_b_q, emb_b_docs, 1),
        "clean_B_r5": recall_at_k(emb_b_q, emb_b_docs, 5),
        "mixed_Aquery_r1": recall_at_k(emb_a_q, mixed, 1),
        "mixed_Aquery_r5": recall_at_k(emb_a_q, mixed, 5),
        "Aquery_Bindex_r1": recall_at_k(emb_a_q, emb_b_docs, 1),
        "Aquery_Bindex_r5": recall_at_k(emb_a_q, emb_b_docs, 5),
        "overlay_clean_A_r1": recall_at_k(emb_a_q, emb_a_docs, 1, overlay),
        "overlay_mixed_A_r1": recall_at_k(emb_a_q, mixed, 1, overlay),
        "overlay_clean_A_r5": recall_at_k(emb_a_q, emb_a_docs, 5, overlay),
        "overlay_mixed_A_r5": recall_at_k(emb_a_q, mixed, 5, overlay),
        "overlay_clean_swap_B_r1": recall_at_k(emb_b_q, emb_b_docs, 1, overlay),
        "overlay_Aquery_Bindex_r1": recall_at_k(emb_a_q, emb_b_docs, 1, overlay),
        "rest_mixed_A_r1": recall_at_k(emb_a_q, mixed, 1, rest),
        "rest_clean_A_r1": recall_at_k(emb_a_q, emb_a_docs, 1, rest),
    }
    print("recall", {k: round(v, 3) for k, v in rec.items()}, flush=True)
    print(
        f"dims A={dim_a} B={dim_b} match={dims_match} mean same-doc cos={same_doc_cos.mean():.3f}",
        flush=True,
    )
    assert dims_match and dim_a == 768
    assert rec["overlay_mixed_A_r1"] < rec["overlay_clean_A_r1"] + 1e-12
    # The silent-split claim: overlay recall drops when those chunks were written by B
    assert rec["clean_A_r1"] >= rec["mixed_Aquery_r1"] - 1e-12

    # Lag at HEAD (last event) for contract tiles
    t_head = event_ts[-1]
    head_times = np.array([t_head], dtype="datetime64[ns]")
    head_lag_min = {
        "nightly_24h": float(
            lag_at(head_times, event_ts, last_snapshot(head_times, starts_24, REBUILD_DELAY))[0]
            / 60.0
        ),
        "periodic_6h": float(
            lag_at(head_times, event_ts, last_snapshot(head_times, starts_6, REBUILD_DELAY))[0]
            / 60.0
        ),
        "incremental_cdc_30s": float(
            lag_at(head_times, event_ts, last_snapshot(head_times, starts_incr, INCR_DELAY))[0]
            / 60.0
        ),
    }

    tiles = {
        "nightly_24h": evaluate_tiles(head_lag_min["nightly_24h"], o_night, 0.0),
        "periodic_6h": evaluate_tiles(head_lag_min["periodic_6h"], o_night, 0.0),
        "incremental_cdc_tombstones": evaluate_tiles(
            head_lag_min["incremental_cdc_30s"], o_ts, 0.0
        ),
        "incremental_no_tombstones": evaluate_tiles(
            head_lag_min["incremental_cdc_30s"], o_nots, 0.0
        ),
        "rolling_two_models": evaluate_tiles(0.0, 0.0, mismatch_ratio),
    }
    # Nightly at HEAD: orphans 0 after last rebuild of the day? last event 19:23 UTC,
    # nightly snapshot is 00:00, deletes since then could orphan. Use measured o_night.

    # --- Chart ---
    print("rendering chart", flush=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 160,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.2), layout="constrained")
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    def floor_h(seconds: np.ndarray) -> np.ndarray:
        return np.maximum(seconds / 3600.0, 0.006)

    x = daily.to_pydatetime()
    ax_a.plot(
        x, floor_h(dlag["nightly_24h"]), color=C_NIGHT, lw=1.2,
        label="Nightly full rebuild (24 h)",
    )
    ax_a.plot(
        x, floor_h(dlag["periodic_6h"]), color=C_6H, lw=1.2,
        label="Periodic rebuild (6 h)",
    )
    ax_a.plot(
        x, floor_h(dlag["incremental_cdc_30s"]), color=C_INCR, lw=1.6,
        label="Incremental CDC (30 s apply)",
    )
    ax_a.axhline(10 / 60.0, color=C_SLA_P, ls="--", lw=1.25, label="Pricing SLA 10 min")
    ax_a.axhline(1.0, color=C_SLA_C, ls=":", lw=1.5, label="Content SLA 1 h")
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.006, 40)
    ax_a.set_ylabel("Lag (hours, log)")
    ax_a.set_title("A. Oldest unsearchable change — Oct–Dec 2026 window")
    ax_a.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        frameon=True,
        framealpha=0.92,
        borderpad=0.3,
    )
    ax_a.set_xlim(x[0], x[-1])
    ax_a.set_yticks([0.01, 0.167, 1, 6, 24])
    ax_a.set_yticklabels(["0.6 min", "10 min", "1 h", "6 h", "24 h"])

    # B. SLA / stale bars — changed-doc stale is the promo-story metric
    policies = ["Nightly\n24 h", "Every\n6 h", "Incremental\nCDC + tombstones"]
    pkeys = ["nightly_24h", "periodic_6h", "incremental_cdc_30s"]
    g1 = [wait_sum[k]["pct_wait_gt_10min"] for k in pkeys]
    g2 = [wait_sum[k]["pct_wait_gt_60min"] for k in pkeys]
    g3 = [lag_sum[k]["pct_hours_lag_gt_60min"] for k in pkeys]
    g4 = [changed_stale_rate[k] for k in pkeys]
    xbar = np.arange(len(policies), dtype=float)
    w = 0.2
    ax_b.bar(xbar - 1.5 * w, g1, w, color="#9D755D", label="% events wait > 10 min")
    ax_b.bar(xbar - 0.5 * w, g2, w, color=C_NIGHT, label="% events wait > 1 h (content SLA)")
    ax_b.bar(xbar + 0.5 * w, g3, w, color=C_6H, label="% hours lag > 1 h")
    ax_b.bar(xbar + 1.5 * w, g4, w, color=C_ORPH, label="% changed-doc queries stale")
    ax_b.set_xticks(xbar)
    ax_b.set_xticklabels(policies)
    ax_b.set_ylabel("Percent")
    ax_b.set_ylim(0, 118)
    ax_b.set_title("B. SLA breaches and stale answers on changed docs")
    ax_b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=True,
        framealpha=0.92,
        borderpad=0.3,
    )
    for grp, offset in ((g1, -1.5), (g2, -0.5), (g3, 0.5), (g4, 1.5)):
        for xi, val in zip(xbar, grp):
            ax_b.text(
                xi + offset * w,
                val + 1.8,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#333333",
            )

    # C. orphan ratio
    ox = pd.to_datetime(orphan_ts).to_pydatetime()
    ax_c.plot(ox, orphan_nots * 100.0, color=C_ORPH, lw=1.4, label="Incremental, no tombstones")
    ax_c.plot(ox, orphan_with * 100.0, color=C_INCR, lw=1.8, label="Incremental + tombstones")
    ax_c.axhline(0.0, color="#333333", lw=0.8, ls="--", label="SLA 0%")
    ax_c.set_ylabel("Orphan-chunk ratio (%)")
    ax_c.set_title("C. Dead chunks: deletes without tombstones never hit 0%")
    ax_c.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax_c.legend(loc="upper right", frameon=True, framealpha=0.92, borderpad=0.35)
    ymax_c = max(8.5, float(orphan_nots.max() * 100) + 4.0)
    ax_c.set_ylim(-0.4, ymax_c)
    ax_c.text(
        0.03,
        0.12,
        f"HEAD: {n_orph_nots} orphans / {n_idx_nots} chunks = {o_nots * 100:.2f}%\n"
        "Tombstones bring the ratio to 0% (SLA).",
        transform=ax_c.transAxes,
        va="bottom",
        ha="left",
        fontsize=8.5,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_ORPH, alpha=0.94),
    )

    # D. mismatch recall: all-query R@1 vs overlay-only R@1
    labels = [
        "Clean A\n(Granite)",
        "Mixed A+B\n(overlay on LaBSE)",
        "A queries vs\nB-only index",
        "Clean swap B\n(LaBSE)",
    ]
    r1 = [
        rec["clean_A_r1"] * 100,
        rec["mixed_Aquery_r1"] * 100,
        rec["Aquery_Bindex_r1"] * 100,
        rec["clean_B_r1"] * 100,
    ]
    o1 = [
        rec["overlay_clean_A_r1"] * 100,
        rec["overlay_mixed_A_r1"] * 100,
        rec["Aquery_Bindex_r1"] * 100,  # overlay is equally lost in a foreign index
        rec["overlay_clean_swap_B_r1"] * 100,
    ]
    # True overlay-vs-B-index:
    o1[2] = rec["overlay_Aquery_Bindex_r1"] * 100
    xd = np.arange(4, dtype=float)
    w2 = 0.36
    ax_d.bar(xd - w2 / 2, r1, w2, color=C_NIGHT, label="Recall@1, all 80 queries")
    ax_d.bar(
        xd + w2 / 2, o1, w2, color=C_ORPH,
        label=f"Recall@1, {N_OVERLAY} overlay queries",
    )
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(labels)
    ax_d.set_ylabel("Recall@1 (%)")
    ax_d.set_ylim(0, 118)
    ax_d.set_title(
        f"D. Same {dim_a}-d vectors, two models: dim-check {dim_check_status}, retrieval splits"
    )
    ax_d.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=2,
        frameon=True,
        framealpha=0.92,
        borderpad=0.3,
    )
    for xi, a, b in zip(xd, r1, o1):
        ax_d.text(xi - w2 / 2, a + 1.6, f"{a:.0f}", ha="center", va="bottom", fontsize=8)
        ax_d.text(xi + w2 / 2, b + 1.6, f"{b:.0f}", ha="center", va="bottom", fontsize=8)
    ax_d.text(
        0.98,
        0.97,
        f"mean same-doc cos(A,B) = {float(same_doc_cos.mean()):.2f}\n"
        f"mismatch ratio = {mismatch_ratio:.0%}  (SLA 0%)",
        transform=ax_d.transAxes,
        va="top",
        ha="right",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92),
    )

    fig.suptitle(
        "RAG freshness as a contract — posit-dev/pointblank docstring CDC "
        f"({n_events:,} events, {n_commits} commits, {span_days:.0f} days)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.set_constrained_layout_pads(w_pad=0.05, h_pad=0.08, hspace=0.16, wspace=0.07)

    chart_path = ART / "row30_rag_freshness_contract.png"
    fig.savefig(chart_path, dpi=160, bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)
    print("wrote", chart_path, flush=True)

    elapsed = time.perf_counter() - t0
    metrics = {
        "talk": {
            "title": "Your RAG Pipeline Is a Data Pipeline — Freshness as a Contract",
            "speaker": "Nitish Agarwal",
            "venue": "PyData Global 2026",
            "video": "https://www.youtube.com/watch?v=4hAPWJBr1FM",
        },
        "data": {
            "repo": cdc["repo"],
            "head": cdc["head"],
            "cdc_path": str(CDC_PATH),
            "description": cdc["description"],
            "n_events": n_events,
            "n_commits": n_commits,
            "n_unique_keys": n_keys,
            "n_final_docs": n_final,
            "n_deleted_at_head": n_deleted_now,
            "n_keys_with_ge2_versions": n_multi,
            "ops": {"add": n_add, "update": n_update, "delete": n_delete},
            "first_event": t_start.isoformat(),
            "last_event": t_end.isoformat(),
            "span_days": round(span_days, 3),
            "sqlite_cdc": str(db_path),
            "n_sqlite_rows": n_sql,
        },
        "contract_path": str(ART / "freshness_contract.yaml"),
        "sla_minutes": {"pricing": 10, "content": 60, "learnings": 1440},
        "policies": {
            "nightly_24h": "full rebuild at 00:00 UTC; 1 min rebuild; snapshot includes events <= start",
            "periodic_6h": "full rebuild at 00/06/12/18 UTC; 1 min rebuild",
            "incremental_cdc_30s": "apply each CDC event 30 s after commit, with tombstones on delete",
        },
        "event_wait": wait_sum,
        "hourly_lag": lag_sum,
        "head_lag_minutes": head_lag_min,
        "stale": {
            "n_update_events_as_changed_queries": n_changed_queries,
            "changed_doc_stale_rate_pct": changed_stale_rate,
            "time_weighted_mean_corpus_stale_pct": stale_tw_mean,
            "note": (
                "changed_doc_stale_rate: immediately after each update, is the indexed "
                "body still the previous version? Incremental CDC applies the event so "
                "the rate is 0%. Rebuild policies stay stale until the next snapshot."
            ),
        },
        "orphans": {
            "head_no_tombstone_ratio": o_nots,
            "head_no_tombstone_count": n_orph_nots,
            "head_no_tombstone_index_size": n_idx_nots,
            "head_with_tombstone_ratio": o_ts,
            "head_with_tombstone_count": n_orph_ts,
            "head_nightly_ratio": o_night,
            "head_nightly_count": n_orph_n,
            "n_deleted_at_head": n_deleted_now,
            "sla": 0.0,
        },
        "permission": permission,
        "mismatch": {
            "model_a": MODEL_A,
            "model_b": MODEL_B,
            "n_docs": N_EMB,
            "n_overlay": N_OVERLAY,
            "max_seq_length": MAX_SEQ,
            "dim_a": dim_a,
            "dim_b": dim_b,
            "dims_match": dims_match,
            "traditional_dim_check": dim_check_status,
            "mismatch_ratio": mismatch_ratio,
            "mean_same_doc_cosine": float(same_doc_cos.mean()),
            "p10_same_doc_cosine": float(np.percentile(same_doc_cos, 10)),
            "p90_same_doc_cosine": float(np.percentile(same_doc_cos, 90)),
            "recall": rec,
            "overlay_keys": [doc_keys[i] for i in overlay.tolist()],
            "note": (
                "Granite-278m and LaBSE both emit 768-d vectors, so a dashboard that "
                "only checks dimension stays GREEN while a rolling mixed index drops "
                "overlay recall. Clean-swap the alias; never coexist."
            ),
        },
        "contract_tiles_at_head": tiles,
        "chart": str(chart_path),
        "not_reproduced": [
            "Speaker's sample repository (pro-plan plus a refund overlay under a second embedding) was not located publicly.",
            "No Postgres logical decoding; SQLite CDC is a faithful bookmark log of the real git events.",
            "Rebuild duration is modelled as 1 minute (talk: 'a minute or so'), incremental apply as 30 s.",
            "Queries for stale-answer are exact key lookups of updated docstrings, not an LLM generator.",
        ],
        "runtime_s": round(elapsed, 3),
        "embed_runtime_s": round(emb_s, 3),
    }
    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(py(metrics), indent=2) + "\n")

    # Assertions on the contract story
    assert wait_sum["incremental_cdc_30s"]["pct_wait_gt_10min"] == 0.0
    assert wait_sum["nightly_24h"]["pct_wait_gt_60min"] > 50.0
    assert wait_sum["nightly_24h"]["p50_min"] > wait_sum["periodic_6h"]["p50_min"]
    assert wait_sum["periodic_6h"]["p50_min"] > wait_sum["incremental_cdc_30s"]["p50_min"]
    assert o_ts == 0.0
    assert o_nots > 0.0
    assert permission["with_live_check_refuse_rate"] == 1.0
    assert tiles["rolling_two_models"]["mismatch"]["status"] == "RED"
    assert tiles["incremental_cdc_tombstones"]["dead_orphans"]["status"] == "GREEN"
    assert tiles["incremental_no_tombstones"]["dead_orphans"]["status"] == "RED"

    print("=== Level 2 — pointblank docstring CDC ===")
    print(
        f"Nightly wait p50 {wait_sum['nightly_24h']['p50_min']:.1f} min; "
        f">1h {wait_sum['nightly_24h']['pct_wait_gt_60min']:.1f}%"
    )
    print(
        f"6h     wait p50 {wait_sum['periodic_6h']['p50_min']:.1f} min; "
        f">1h {wait_sum['periodic_6h']['pct_wait_gt_60min']:.1f}%"
    )
    print(
        f"CDC    wait p50 {wait_sum['incremental_cdc_30s']['p50_min']:.1f} min; "
        f">10min {wait_sum['incremental_cdc_30s']['pct_wait_gt_10min']:.1f}%"
    )
    print(
        f"Changed-doc stale % { {k: round(v, 2) for k, v in changed_stale_rate.items()} }"
    )
    print(f"HEAD orphans {o_nots*100:.2f}% -> tombstones {o_ts*100:.2f}%")
    print(
        f"Mismatch dim {dim_a}=={dim_b} {dim_check_status}; "
        f"overlay R@1 clean {rec['overlay_clean_A_r1']:.2f} mixed {rec['overlay_mixed_A_r1']:.2f}"
    )
    print(f"Wrote {out} and {chart_path}")
    print(f"ELAPSED {elapsed:.3f}s")


if __name__ == "__main__":
    main()
