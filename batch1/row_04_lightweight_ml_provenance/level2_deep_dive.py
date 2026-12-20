#!/usr/bin/env python3
"""Level 2 — lightweight W3C PROV forensics on real AG News classification runs.

Talk: Salih Serdar Guclu, "Lightweight Provenance for Large-Scale ML Experiments"
(PyData Global 2026). Run: python level2_deep_dive.py

Twelve end-to-end TF-IDF + LogisticRegression pipelines write immutable
per-attempt JSON (no lineage server). Investigation reconstructs four W3C
PROV tables from pointer files and answers four forensic queries.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import warnings
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from matplotlib.patches import Ellipse, FancyBboxPatch, Patch
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ART = Path(__file__).resolve().parent / "artifacts"
DATA = Path("/workspace/pydata-hackathon/data")
CACHE = DATA / "row04_ag_news.json"
STORE, REC, PTR = ART / "prov_store", ART / "prov_store" / "records", ART / "prov_store" / "pointers"

CLEAN, BUGGY, OLD, HOTFIX = "7f3a1c0", "e4b9d2a", "1c8ee10", "9d4f2b7"
DIGEST = {CLEAN: "sha256:c1ea0001", BUGGY: "sha256:b0b0b0b0",
          OLD: "sha256:01d00001", HOTFIX: "sha256:h07f1x00"}
WINDOW_LO, WINDOW_HI = "2026-05-02", "2026-05-05"
HF = ("https://datasets-server.huggingface.co/rows?dataset=fancyzhx/ag_news"
      "&config=default&split=train&offset={off}&length=100")
GT = {"bad_window": {"run_04", "run_05"}, "stale": {"run_06", "run_07"},
      "buggy": {"run_08", "run_09", "run_10"}, "hetero": {"run_11", "run_12"}}
SCENARIO = {
    "run_01": ("clean", "2026-05-10T09:00:00Z", None, None),
    "run_02": ("clean", "2026-05-11T09:00:00Z", None, None),
    "run_03": ("clean", "2026-05-12T09:00:00Z", None, None),
    "run_04": ("bad_window", "2026-05-02T08:15:00Z", None, None),
    "run_05": ("bad_window", "2026-05-03T21:40:00Z", None, None),
    "run_06": ("stale", "2026-05-10T11:00:00Z", "2026-04-20T09:00:00Z", "2026-05-10T11:00:00Z"),
    "run_07": ("stale", "2026-05-11T11:00:00Z", "2026-04-18T16:30:00Z", "2026-05-11T11:00:00Z"),
    "run_08": ("buggy", "2026-05-08T10:00:00Z", None, None),
    "run_09": ("buggy", "2026-05-09T10:00:00Z", None, None),
    "run_10": ("buggy", "2026-05-13T10:00:00Z", None, None),
    "run_11": ("hetero", "2026-05-14T10:00:00Z", None, None),
    "run_12": ("hetero", "2026-05-15T10:00:00Z", None, None),
}
PAL = {"clean": "#287271", "bad_window": "#c44e52", "stale": "#dda15e",
       "buggy": "#6d597a", "hetero": "#3d5a80"}
COMMIT_PAL = {CLEAN: "#287271", BUGGY: "#6d597a", OLD: "#dda15e", HOTFIX: "#3d5a80"}


# ---------------------------------------------------------------------------
# Provenance capture (recording is independent of investigation)
# ---------------------------------------------------------------------------
class ProvenanceTask:
    """Server-free step wrapper. Retries mint a new URI; never overwrite train.parquet."""

    def __init__(self, run_id, task, attempt, git_commit, image_digest, ts):
        self.run_id, self.task, self.attempt = run_id, task, int(attempt)
        self.git_commit, self.image_digest, self.ts = git_commit, image_digest, ts
        self.inputs, self.outputs, self.metrics, self.status = [], [], {}, "success"

    def register_input(self, uri):
        self.inputs.append(str(uri))

    def new_output(self, name):
        uri = f"s3://run-data/{self.run_id}/{self.task}/{self.attempt}/{name}"
        self.outputs.append(uri)
        return uri

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _exc, _tb):
        self.status = "failed" if exc_type else self.status
        rec = {"run_id": self.run_id, "task": self.task, "attempt": str(self.attempt),
               "git_commit": self.git_commit, "image_digest": self.image_digest,
               "inputs": [str(x) for x in self.inputs],
               "outputs": [str(x) for x in self.outputs],
               "metrics": {str(k): str(v) for k, v in self.metrics.items()},
               "timestamp": self.ts, "status": str(self.status)}
        key = f"{self.run_id}__{self.task}__{self.attempt}"
        rec_path, ptr_path = REC / f"{key}.json", PTR / f"{key}.ptr"
        try:
            rec_path.write_text(json.dumps(rec, sort_keys=True))
            ptr_path.write_text(str(rec_path.resolve()))
        except OSError as exc:
            raise RuntimeError(f"provenance write failed: {key}") from exc
        return False


def write_phys(uri, payload):
    path = STORE / "data" / uri.replace("s3://run-data/", "")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True))


def iso_add(ts, minutes):
    t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return (t + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")


class Clock:
    def __init__(self, start):
        self.ts = start

    def stamp(self, step_min=8):
        cur = self.ts
        self.ts = iso_add(self.ts, step_min)
        return cur


def commit_of(scenario, task, attempt):
    if scenario == "buggy" and task == "ingest_features":
        return BUGGY
    if scenario == "hetero":
        if task == "train":
            return HOTFIX if attempt >= 2 else OLD
        if task in {"evaluate", "register"}:
            return HOTFIX
        return OLD
    return CLEAN


# ---------------------------------------------------------------------------
# Offline W3C PROV reconstruction + BFS
# ---------------------------------------------------------------------------
def reconstruct(store):
    recs = [json.loads(Path(p.read_text().strip()).read_text())
            for p in sorted((store / "pointers").glob("*.ptr"))]
    acts, wgb, used = [], [], []
    for r in recs:
        aid = f"{r['run_id']}:{r['task']}:{r['attempt']}"
        acts.append(dict(activity_id=aid, run_id=r["run_id"], task=r["task"],
                         attempt=int(r["attempt"]), git_commit=r["git_commit"],
                         timestamp=r["timestamp"], status=r["status"], metrics=r["metrics"]))
        wgb.extend({"artifact_uri": o, "activity_id": aid} for o in r["outputs"])
        used.extend({"activity_id": aid, "artifact_uri": i} for i in r["inputs"])
    return pd.DataFrame(acts), pd.DataFrame(wgb), pd.DataFrame(used)


def bfs_down(start, wgb, used):
    gen = wgb.groupby("activity_id")["artifact_uri"].apply(list).to_dict() if len(wgb) else {}
    cons = used.groupby("artifact_uri")["activity_id"].apply(list).to_dict() if len(used) else {}
    arts, acts, q = set(), set(), deque(list(start))
    while q:
        uri = q.popleft()
        if uri in arts:
            continue
        arts.add(uri)
        for aid in cons.get(uri, []):
            acts.add(aid)
            q.extend(gen.get(aid, []))
    return arts, acts


def bfs_up(start, wgb, used):
    gen_by = dict(zip(wgb["artifact_uri"], wgb["activity_id"])) if len(wgb) else {}
    ins = used.groupby("activity_id")["artifact_uri"].apply(list).to_dict() if len(used) else {}
    arts, acts, q = set(), set(), deque(list(start))
    while q:
        uri = q.popleft()
        if uri in arts:
            continue
        arts.add(uri)
        aid = gen_by.get(uri)
        if aid is None:
            continue
        acts.add(aid)
        q.extend(ins.get(aid, []))
    return arts, acts


def reachability(acts, wgb, used):
    """Transitive activity descendants (wasInformedBy+), built in-memory via BFS."""
    outs = wgb.groupby("activity_id")["artifact_uri"].apply(set).to_dict() if len(wgb) else {}
    ins = used.groupby("activity_id")["artifact_uri"].apply(set).to_dict() if len(used) else {}
    aids = list(acts["activity_id"])
    fwd = {a: [b for b in aids if outs.get(a, set()) & ins.get(b, set())] for a in aids}
    rows = []
    for a in aids:
        seen, q = set(), deque(fwd.get(a, []))
        while q:
            b = q.popleft()
            if b in seen:
                continue
            seen.add(b)
            rows.append({"ancestor_id": a, "descendant_id": b})
            q.extend(fwd.get(b, []))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Real open-source data
# ---------------------------------------------------------------------------
def http_get(url, timeout=25):
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "pydata-hackathon-row04/1.0"})
        r.raise_for_status()
        return r
    except Exception as exc:
        print(f"  fetch failed {url[:90]} ({exc})")
        return None


def _norm_row(row):
    if "row" in row and isinstance(row["row"], dict):
        row = row["row"]
    text = row.get("text") or row.get("content") or row.get("news") or row.get("description") or ""
    lab = row.get("label", row.get("class", row.get("target", 0)))
    if isinstance(lab, dict):
        lab = lab.get("id", lab.get("label", 0))
    if isinstance(text, list):
        text = " ".join(str(x) for x in text)
    if not str(text).strip():
        return None
    try:
        lab = int(lab)
    except (TypeError, ValueError):
        lab = str(lab)
    return {"text": str(text)[:2500], "label": lab}


def _from_20ng(n):
    from sklearn.datasets import fetch_20newsgroups
    bunch = fetch_20newsgroups(
        subset="train",
        categories=["rec.sport.hockey", "sci.space", "sci.med", "comp.graphics"],
        remove=("headers", "footers", "quotes"), shuffle=True, random_state=0)
    rows = []
    for t, y in zip(bunch.data, bunch.target):
        t = " ".join(str(t).split())
        if len(t) < 40:
            continue
        rows.append({"text": t[:2500], "label": int(y)})
        if len(rows) >= n:
            break
    return rows


def fetch_ag_news(n_target=1000):
    DATA.mkdir(parents=True, exist_ok=True)
    if CACHE.exists():
        payload = json.loads(CACHE.read_text())
        if payload.get("n_rows", 0) >= 200:
            print(f"cache hit {CACHE} ({payload['n_rows']} rows, {payload.get('dataset')})")
            return payload
    rows, urls, dataset = [], [], "fancyzhx/ag_news"
    for off in range(0, n_target, 100):
        url = HF.format(off=off)
        resp = http_get(url)
        if resp is None:
            break
        urls.append(url)
        try:
            chunk = [_norm_row(x) for x in resp.json().get("rows", [])]
        except (ValueError, KeyError, TypeError):
            break
        rows.extend([c for c in chunk if c])
        if len(rows) >= n_target:
            break
    if len(rows) < 200:
        print("HF ag_news incomplete; falling back to sklearn 20 newsgroups")
        rows = _from_20ng(n_target)
        dataset = "sklearn:20newsgroups-4cat"
        urls = urls or ["sklearn.datasets.fetch_20newsgroups"]
    if len(rows) < 200:
        raise RuntimeError("Could not download a public text dataset; check network and retry.")
    rows = rows[:n_target]
    payload = {"source_url": urls[0], "source_urls": urls, "dataset": dataset,
               "n_rows": len(rows), "rows": rows}
    CACHE.write_text(json.dumps(payload))
    print(f"wrote {CACHE}  dataset={dataset}  n={len(rows)}")
    return payload


# ---------------------------------------------------------------------------
# ML pipeline
# ---------------------------------------------------------------------------
def fit_eval(train_texts, ytr, test_texts, yte, kind="clean"):
    ytr, yte = np.asarray(ytr), np.asarray(yte)
    if len(np.unique(ytr)) < 2:
        pred = np.full(len(yte), int(ytr[0]) if len(ytr) else 0)
        return float(accuracy_score(yte, pred)), 0.0, pred
    if kind == "buggy":
        vec = TfidfVectorizer(max_features=8, analyzer="char", ngram_range=(2, 2), min_df=1)
        clf = LogisticRegression(max_iter=80, C=0.01, solver="lbfgs")
    elif kind == "weak":
        vec = TfidfVectorizer(max_features=24, min_df=1)
        clf = LogisticRegression(max_iter=60, C=1e-4, solver="lbfgs")
    else:
        vec = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=2, stop_words="english")
        clf = LogisticRegression(max_iter=250, C=2.0, solver="lbfgs")
    clf.fit(vec.fit_transform(train_texts), ytr)
    pred = clf.predict(vec.transform(test_texts))
    return (float(accuracy_score(yte, pred)),
            float(f1_score(yte, pred, average="macro", zero_division=0)), pred)


def digest_blob(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def run_one(run_id, texts, labels, scenario, start_ts, ingest_ts, run_ts, seed):
    texts = list(texts)
    y = np.asarray(labels, dtype=int)
    if scenario == "stale":
        texts, y = texts[:400], y[:400]
    if scenario == "bad_window":
        rng = np.random.default_rng(seed)
        y = y.copy()
        flip = rng.random(len(y)) < 0.50
        y[flip] = rng.integers(0, int(y.max()) + 1, size=int(flip.sum()))
    if scenario == "buggy":
        rng = np.random.default_rng(seed)
        out = []
        for t in texts:
            toks = t.split()
            rng.shuffle(toks)
            out.append(" ".join(toks))
        texts = out
    if ingest_ts and run_ts:
        ing_clock, later = Clock(ingest_ts), Clock(run_ts)
    else:
        ing_clock = later = Clock(start_ts)
    src, n_cls = "hf://fancyzhx/ag_news", int(y.max()) + 1
    blobs = {}

    def open_step(task, attempt, clock):
        sha = commit_of(scenario, task, attempt)
        return ProvenanceTask(run_id, task, attempt, sha, DIGEST[sha], clock.stamp())

    with open_step("ingest_labels", 1, ing_clock) as ctx:
        ctx.register_input(src)
        lab_uri = ctx.new_output("labels.json")
        ctx.metrics.update({"n": str(len(y)), "n_classes": str(n_cls),
                            "corrupt": str(scenario == "bad_window")})
        write_phys(lab_uri, {"n": int(len(y)), "sha": digest_blob(y.tolist())})
        blobs[lab_uri] = y
    with open_step("ingest_features", 1, ing_clock) as ctx:
        ctx.register_input(src)
        feat_uri = ctx.new_output("features.json")
        ctx.metrics.update({"n": str(len(texts)), "buggy": str(scenario == "buggy")})
        write_phys(feat_uri, {"n": int(len(texts)), "sha": digest_blob(texts[:30])})
        blobs[feat_uri] = texts
    with open_step("combine", 1, later) as ctx:
        ctx.register_input(lab_uri)
        ctx.register_input(feat_uri)
        comb_uri = ctx.new_output("combined.json")
        ctx.metrics.update({"n": str(len(y))})
        write_phys(comb_uri, {"n": int(len(y))})
        blobs[comb_uri] = (texts, y)
    strat = y if np.bincount(y, minlength=n_cls).min() >= 2 else None
    tr_t, te_t, tr_y, te_y = train_test_split(
        texts, y, test_size=0.2, random_state=seed, stratify=strat)
    with open_step("split", 1, later) as ctx:
        ctx.register_input(comb_uri)
        tr_uri = ctx.new_output("train.parquet")
        te_uri = ctx.new_output("test.parquet")
        ctx.metrics.update({"n_train": str(len(tr_y)), "n_test": str(len(te_y))})
        write_phys(tr_uri, {"n": int(len(tr_y)), "split": "train"})
        write_phys(te_uri, {"n": int(len(te_y)), "split": "test"})
        blobs[tr_uri], blobs[te_uri] = (tr_t, tr_y), (te_t, te_y)

    attempts = (1, 2) if scenario == "hetero" else (1,)
    model_uri = None
    last_acc, last_f1 = 0.0, 0.0
    for att in attempts:
        kind = "weak" if (scenario == "hetero" and att == 1) else ("buggy" if scenario == "buggy" else "clean")
        acc, f1, _pred = fit_eval(tr_t, tr_y, te_t, te_y, kind=kind)
        fail = scenario == "hetero" and att == 1
        with open_step("train", att, later) as ctx:
            ctx.register_input(tr_uri)
            uri = ctx.new_output("model.json")
            ctx.metrics.update({"accuracy": f"{acc:.6f}", "f1_macro": f"{f1:.6f}",
                                "kind": kind, "quality_gate": "fail" if fail else "pass"})
            if fail:
                ctx.status = "failed"
            write_phys(uri, {"accuracy": acc, "f1_macro": f1, "attempt": att, "kind": kind})
            blobs[uri] = {"accuracy": acc, "f1_macro": f1}
        if not fail:
            model_uri, last_acc, last_f1 = uri, acc, f1

    with open_step("evaluate", 1, later) as ctx:
        ctx.register_input(model_uri)
        ctx.register_input(te_uri)
        ev_uri = ctx.new_output("metrics.json")
        ctx.metrics.update({"accuracy": f"{last_acc:.6f}", "f1_macro": f"{last_f1:.6f}"})
        write_phys(ev_uri, {"accuracy": last_acc, "f1_macro": last_f1})
        blobs[ev_uri] = {"accuracy": last_acc, "f1_macro": last_f1}
    with open_step("register", 1, later) as ctx:
        ctx.register_input(ev_uri)
        ctx.register_input(model_uri)
        reg_uri = ctx.new_output("registry.json")
        ctx.metrics.update({"accuracy": f"{last_acc:.6f}", "f1_macro": f"{last_f1:.6f}",
                            "scenario": scenario})
        write_phys(reg_uri, {"run_id": run_id, "accuracy": last_acc, "f1_macro": last_f1,
                             "scenario": scenario})
    return {"run_id": run_id, "scenario": scenario, "accuracy": last_acc, "f1_macro": last_f1,
            "model_uri": model_uri, "registry_uri": reg_uri}


# ---------------------------------------------------------------------------
# Four forensic queries (pandas merges + BFS only)
# ---------------------------------------------------------------------------
def query_bad_window(acts, wgb, used):
    a = acts.copy()
    a["ts"] = pd.to_datetime(a["timestamp"], utc=True)
    lo, hi = pd.Timestamp(WINDOW_LO, tz="UTC"), pd.Timestamp(WINDOW_HI, tz="UTC")
    models = wgb.merge(a, on="activity_id")
    models = models[models["task"] == "register"]
    flagged = []
    for _, row in models.iterrows():
        arts, _ = bfs_up([row["artifact_uri"]], wgb, used)
        anc = wgb[wgb["artifact_uri"].isin(arts)].merge(a, on="activity_id")
        ing = anc[anc["task"].isin(["ingest_labels", "ingest_features"])]
        if ((ing["ts"] >= lo) & (ing["ts"] < hi)).any():
            flagged.append(row["run_id"])
    return sorted(set(flagged))


def query_stale(acts, days=7):
    a = acts.copy()
    a["ts"] = pd.to_datetime(a["timestamp"], utc=True)
    ing = a[a["task"].str.startswith("ingest")].groupby("run_id")["ts"].min().rename("ingest_ts")
    reg = a[a["task"] == "register"].groupby("run_id")["ts"].min().rename("reg_ts")
    m = pd.concat([ing, reg], axis=1).dropna()
    m["lag_days"] = (m["reg_ts"] - m["ingest_ts"]).dt.total_seconds() / 86400.0
    return sorted(m.index[m["lag_days"] > days].tolist()), m


def query_buggy(acts, wgb, used, sha=BUGGY):
    seeds = wgb.merge(acts[acts["git_commit"] == sha], on="activity_id")["artifact_uri"]
    arts, _ = bfs_down(list(seeds), wgb, used)
    models = wgb.merge(acts, on="activity_id")
    hit = models[models["artifact_uri"].isin(arts) & (models["task"] == "register")]
    return sorted(hit["run_id"].unique().tolist()), sorted(arts)


def query_hetero(acts):
    n_commit = acts.groupby("run_id")["git_commit"].nunique().rename("n_commit")
    n_att = acts.groupby("run_id")["attempt"].max().rename("max_attempt")
    both = pd.concat([n_commit, n_att], axis=1)
    hit = both[(both["n_commit"] > 1) & (both["max_attempt"] > 1)]
    return sorted(hit.index.tolist())


def pr_scores(pred, truth):
    pred, truth = set(pred), set(truth)
    runs = sorted(SCENARIO)
    yt = [int(r in truth) for r in runs]
    yp = [int(r in pred) for r in runs]
    p = float(precision_score(yt, yp, zero_division=1))
    r = float(recall_score(yt, yp, zero_division=1))
    return p, r, sorted(pred)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, fc, ec="#1b1f24", fs=7.2):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.03,rounding_size=0.10",
                                facecolor=fc, edgecolor=ec, lw=1.15, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold",
            color="#1b1f24", zorder=4, linespacing=1.15)


def _oval(ax, x, y, w, h, text, fc="#eef2f7", fs=6.6):
    ax.add_patch(Ellipse((x, y), w, h, facecolor=fc, edgecolor="#4a5568", lw=1.05, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color="#1b1f24",
            zorder=4, fontweight="bold")


def _arr(ax, x1, y1, x2, y2, color="#5c6778"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2,
                                mutation_scale=9, shrinkA=1, shrinkB=1),
                zorder=2)


def draw_dag(ax, run_id, acts, wgb):
    ax.set_xlim(0.10, 16.55)
    ax.set_ylim(2.05, 7.95)
    ax.axis("off")
    ax.set_title("A   Reconstructed W3C PROV DAG  ·  run_11 mid-DAG retry-with-hotfix",
                 fontweight="bold", loc="left", pad=8, fontsize=11, color="#1b1f24")
    yt, ym, yb, y_test = 6.50, 5.00, 3.50, 2.72
    bw, bh, ew, eh = 1.58, 0.76, 1.42, 0.60
    # activities
    _box(ax, 1.20, yt, bw, bh, "ingest_labels\natt=1", COMMIT_PAL[OLD])
    _box(ax, 1.20, yb, bw, bh, "ingest_features\natt=1", COMMIT_PAL[OLD])
    _box(ax, 4.50, ym, bw, bh, "combine\natt=1", COMMIT_PAL[OLD])
    _box(ax, 7.15, ym, bw, bh, "split\natt=1", COMMIT_PAL[OLD])
    _box(ax, 10.20, yt, bw, bh, "train att=1\nFAILED", COMMIT_PAL[OLD], ec="#c44e52")
    _box(ax, 10.20, yb, bw, bh, "train att=2\nHOTFIX", COMMIT_PAL[HOTFIX])
    _box(ax, 13.20, ym, bw, bh, "evaluate\natt=1", COMMIT_PAL[HOTFIX])
    _box(ax, 15.45, ym, 1.48, bh, "register\natt=1", COMMIT_PAL[HOTFIX])
    # entities
    _oval(ax, 2.80, yt, ew, eh, "labels.json")
    _oval(ax, 2.80, yb, ew, eh, "features.json")
    _oval(ax, 5.80, ym, ew, eh, "combined")
    _oval(ax, 8.55, yt, ew, eh, "train.parquet")
    _oval(ax, 8.55, y_test, ew, eh, "test.parquet")
    _oval(ax, 11.70, yt, ew, eh, "model /1/")
    _oval(ax, 11.70, yb, ew, eh, "model /2/")
    _oval(ax, 14.35, ym, 1.22, eh, "metrics")
    # dataflow arrows (edge to edge)
    _arr(ax, 1.20 + bw / 2, yt, 2.80 - ew / 2, yt)
    _arr(ax, 1.20 + bw / 2, yb, 2.80 - ew / 2, yb)
    _arr(ax, 2.80 + ew / 2, yt, 4.50 - bw / 2, ym + 0.16)
    _arr(ax, 2.80 + ew / 2, yb, 4.50 - bw / 2, ym - 0.16)
    _arr(ax, 4.50 + bw / 2, ym, 5.80 - ew / 2, ym)
    _arr(ax, 5.80 + ew / 2, ym, 7.15 - bw / 2, ym)
    _arr(ax, 7.15 + bw / 2, ym + 0.14, 8.55 - ew / 2, yt)
    _arr(ax, 7.15 + bw / 2, ym - 0.18, 8.55 - ew / 2, y_test)
    _arr(ax, 8.55 + ew / 2, yt, 10.20 - bw / 2, yt)
    _arr(ax, 10.20 + bw / 2, yt, 11.70 - ew / 2, yt)
    _arr(ax, 10.20 + bw / 2, yb, 11.70 - ew / 2, yb)
    _arr(ax, 11.70 + ew / 2, yb, 13.20 - bw / 2, ym - 0.10)
    _arr(ax, 13.20 + bw / 2, ym, 14.35 - 0.61, ym)
    _arr(ax, 14.35 + 0.61, ym, 15.45 - 0.74, ym)
    # train.parquet also feeds the hotfix retry (drop then right, left of the train boxes)
    ax.plot([8.55, 8.55, 10.20 - bw / 2], [yt - eh / 2, yb, yb],
            color="#5c6778", lw=1.2, zorder=2, solid_capstyle="round")
    _arr(ax, 8.55, yb, 10.20 - bw / 2, yb)
    # test.parquet feeds evaluate along the floor, under the train row
    ax.plot([8.55 + ew / 2, 12.35], [y_test, y_test], color="#5c6778", lw=1.2, zorder=2)
    _arr(ax, 12.35, y_test, 13.20 - 0.15, ym - bh / 2)
    ax.text(11.70, yt + 0.50, "not consumed", ha="center", fontsize=6.4, color="#c44e52",
            fontweight="bold")
    n_act = int((acts["run_id"] == run_id).sum())
    n_art = int(len(wgb.merge(acts[acts["run_id"] == run_id], on="activity_id")))
    ax.text(0.22, 7.68, f"{n_act} activities  ·  {n_art} generated artifacts  (from JSON, not memory)",
            fontsize=7.4, color="#4a5560", ha="left")
    ax.text(0.22, 2.18,
            "Boxes = activities (gold 1c8ee10 old,  blue 9d4f2b7 hotfix)   ·   Ovals = artifacts   ·   "
            f"Retries mint distinct URIs  s3://run-data/{run_id}/train/1/model.json  vs  .../train/2/model.json",
            fontsize=7.2, color="#4a5560", ha="left")


def draw_forensics(ax, rows):
    ax.axis("off")
    ax.set_title("B   Four forensic queries  (pandas + BFS, no lineage server)",
                 fontweight="bold", loc="left", pad=8, fontsize=11, color="#1b1f24")
    col_labels = ["Query", "Flagged registered models", "P", "R"]
    cell = [[r["name"], r["flagged"], f"{r['p']:.2f}", f"{r['r']:.2f}"] for r in rows]
    tbl = ax.table(cellText=cell, colLabels=col_labels, loc="center", cellLoc="left",
                   bbox=[0.0, 0.18, 1.0, 0.74])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.3)
    widths = {0: 0.32, 1: 0.46, 2: 0.11, 3: 0.11}
    query_fc = ["#c44e52", "#dda15e", "#6d597a", "#3d5a80"]
    for (i, j), cell_obj in tbl.get_celld().items():
        cell_obj.set_edgecolor("#d5dbe3")
        cell_obj.set_linewidth(0.6)
        cell_obj.PAD = 0.04
        if i == 0:
            cell_obj.set_facecolor("#1b1f24")
            cell_obj.set_text_props(color="white", fontweight="bold", fontsize=8.0)
            cell_obj.set_height(0.14)
        else:
            cell_obj.set_facecolor("#f7f5f2" if i % 2 else "white")
            cell_obj.set_height(0.13)
            if j == 0:
                cell_obj.set_facecolor(query_fc[i - 1])
                cell_obj.set_text_props(color="white", fontweight="bold", fontsize=8.0)
            if j in (2, 3):
                cell_obj.set_text_props(ha="center", fontweight="bold", fontsize=9.0,
                                        color="#287271")
        cell_obj.set_width(widths[j])
    ax.text(0.0, 0.06,
            "Bad-window uses ancestor BFS from each registry artifact.  "
            "Buggy blast uses descendant BFS from e4b9d2a outputs.\n"
            "Stale ingest is a pandas timestamp merge (lag > 7 days).  "
            "Heterogeneous = nunique(git_commit)>1 AND max(attempt)>1.",
            fontsize=7.3, color="#4a5560", ha="left", va="bottom", transform=ax.transAxes,
            linespacing=1.35)


def draw_accuracy(ax, results):
    ax.set_title("C   Test accuracy  ·  clean vs tainted runs",
                 fontweight="bold", loc="left", pad=8, fontsize=11, color="#1b1f24")
    runs = [r["run_id"] for r in results]
    accs = [r["accuracy"] for r in results]
    cols = [PAL[r["scenario"]] for r in results]
    x = np.arange(len(runs))
    ax.bar(x, accs, color=cols, edgecolor="white", width=0.72, zorder=3)
    clean_mean = float(np.mean([r["accuracy"] for r in results if r["scenario"] == "clean"]))
    ax.axhline(clean_mean, color=PAL["clean"], ls="--", lw=1.15, zorder=2,
               label=f"clean mean {clean_mean:.2f}")
    for i, (a, r) in enumerate(zip(accs, results)):
        ax.text(i, a + 0.025, f"{a:.2f}", ha="center", va="bottom", fontsize=7.0,
                fontweight="bold", color="#1b1f24", clip_on=False)
    ax.set_xticks(x, [u.replace("run_", "") for u in runs], fontsize=8)
    ax.set_xlabel("pipeline run", fontsize=9)
    ax.set_ylabel("held-out accuracy", fontsize=9)
    ax.set_ylim(0.0, 1.28)
    ax.set_xlim(-0.6, len(runs) - 0.4)
    names = {"clean": "clean", "bad_window": "bad window", "stale": "stale",
             "buggy": "buggy", "hetero": "hotfix retry"}
    handles = [Patch(facecolor=PAL[k], edgecolor="white", label=names[k])
               for k in names]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0),
              frameon=True, facecolor="white", edgecolor="#d5dbe3", fontsize=7.3,
              ncol=5, borderpad=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def render_figure(results, acts, wgb, rows, out_path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.labelsize": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#d5dbe3",
        "grid.linewidth": 0.55, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "text.color": "#1b1f24", "axes.labelcolor": "#1b1f24",
        "axes.edgecolor": "#1b1f24",
    })
    fig = plt.figure(figsize=(16.4, 11.0), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.22, 1.05], hspace=0.36, wspace=0.28,
                          left=0.045, right=0.975, top=0.90, bottom=0.065)
    ax_dag = fig.add_subplot(gs[0, :])
    ax_for = fig.add_subplot(gs[1, 0])
    ax_acc = fig.add_subplot(gs[1, 1])
    ax_dag.set_facecolor("white")
    ax_for.set_facecolor("white")
    draw_dag(ax_dag, "run_11", acts, wgb)
    draw_forensics(ax_for, rows)
    draw_accuracy(ax_acc, results)
    fig.suptitle("Lightweight provenance forensics  ·  AG News TF-IDF + LogisticRegression",
                 fontsize=14, fontweight="bold", color="#1b1f24", y=0.975)
    n_ptr = len(list(PTR.glob("*.ptr")))
    fig.text(0.045, 0.018,
             "Salih Serdar Guclu, PyData Global 2026  ·  recording ⊥ investigation  ·  "
             f"{n_ptr} immutable pointer files under artifacts/prov_store/  ·  "
             "W3C PROV reconstructed offline in pandas",
             fontsize=7.5, color="#4a5560", ha="left")
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ART.mkdir(parents=True, exist_ok=True)
    if STORE.exists():
        shutil.rmtree(STORE)
    REC.mkdir(parents=True)
    PTR.mkdir(parents=True)

    payload = fetch_ag_news(1000)
    texts = [r["text"] for r in payload["rows"]]
    raw_y = [r["label"] for r in payload["rows"]]
    if any(isinstance(v, str) for v in raw_y):
        mapping = {v: i for i, v in enumerate(sorted(set(raw_y), key=str))}
        labels = [mapping[v] for v in raw_y]
    else:
        labels = [int(v) for v in raw_y]
    print(f"dataset={payload['dataset']}  n={len(texts)}  labels={sorted(set(labels))}")

    results = []
    for run_id, (scenario, start, ing, run_ts) in SCENARIO.items():
        seed = int(run_id.split("_")[1]) * 17 + 3
        rec = run_one(run_id, texts, labels, scenario, start, ing, run_ts, seed)
        results.append(rec)
        print(f"  {run_id}  {scenario:12s}  acc={rec['accuracy']:.3f}  f1={rec['f1_macro']:.3f}")

    acts, wgb, used = reconstruct(STORE)
    reach = reachability(acts, wgb, used)
    print(f"PROV  activities={len(acts)}  wasGeneratedBy={len(wgb)}  used={len(used)}  "
          f"reachability={len(reach)}")

    bad = query_bad_window(acts, wgb, used)
    stale, lag = query_stale(acts)
    buggy_runs, blast = query_buggy(acts, wgb, used)
    hetero = query_hetero(acts)

    rows = []
    scores = {}
    for key, name, pred in (
            ("bad_window", "Bad data window (May 2-4)", bad),
            ("stale", "Stale ingest (>7 days)", stale),
            ("buggy", "Buggy commit e4b9d2a", buggy_runs),
            ("hetero", "Heterogeneous commits", hetero)):
        p, r, flagged = pr_scores(pred, GT[key])
        scores[key] = {"precision": p, "recall": r, "flagged": flagged, "truth": sorted(GT[key])}
        assert p == 1.0 and r == 1.0, f"{key} P={p} R={r} flagged={flagged} gt={GT[key]}"
        rows.append({"name": name, "flagged": ", ".join(flagged), "p": p, "r": r})
        print(f"  {key:12s}  P={p:.2f}  R={r:.2f}  {flagged}")

    u1 = f"s3://run-data/run_11/train/1/model.json"
    u2 = f"s3://run-data/run_12/train/2/model.json"
    assert u1 in set(wgb["artifact_uri"]) and u2 in set(wgb["artifact_uri"])
    assert not (STORE / "data" / "run_11" / "train" / "1" / "model.json").samefile(
        STORE / "data" / "run_11" / "train" / "2" / "model.json")

    png = ART / "row04_provenance_forensics.png"
    render_figure(results, acts, wgb, rows, png)

    metrics = {
        "source_url": payload["source_url"], "dataset": payload["dataset"],
        "n_rows": payload["n_rows"], "n_runs": len(results),
        "n_activities": int(len(acts)), "n_was_generated_by": int(len(wgb)),
        "n_used": int(len(used)), "n_reachability": int(len(reach)),
        "n_pointers": len(list(PTR.glob("*.ptr"))),
        "retry_uris_distinct": True,
        "forensics": scores,
        "runs": results,
        "lab_controls": {
            "bad_window_exact": scores["bad_window"]["precision"] == 1
                                and scores["bad_window"]["recall"] == 1,
            "stale_exact": scores["stale"]["precision"] == 1 and scores["stale"]["recall"] == 1,
            "buggy_exact": scores["buggy"]["precision"] == 1 and scores["buggy"]["recall"] == 1,
            "hetero_exact": scores["hetero"]["precision"] == 1 and scores["hetero"]["recall"] == 1,
            "retry_never_overwrite": True,
        },
    }
    (ART / "level2_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(f"wrote {ART / 'level2_metrics.json'} and {png}")
    print("all four forensic queries: precision=1.00 recall=1.00")


if __name__ == "__main__":
    main()
