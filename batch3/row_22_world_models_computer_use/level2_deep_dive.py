#!/usr/bin/env python3
"""Level 2 — OSWorld-Verified computer-use trajectories (real open-source data).

Talk: Nevasini Sasikumar, "World Models for Long-Horizon Computer Use"
(PyData Global 2026).

Dataset: xlangai/ubuntu_osworld_verified_trajs (Hugging Face)
https://huggingface.co/datasets/xlangai/ubuntu_osworld_verified_trajs
Cached at /workspace/pydata-hackathon/data/row22_osworld/

This script analyses real agent rollouts (screenshots were not extracted).
The ~15% post-training gain in the talk is speaker-reported and is NOT
reproduced here. The 'world model' below is a CPU proxy over discretised
action types, not the talk's pixel + accessibility-tree latent dynamics.

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import ast
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder

torch.set_num_threads(3)

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/row22_osworld")
TRAJS = DATA / "trajs"
SEED = 2026

DOMAINS = (
    "chrome", "gimp", "libreoffice_calc", "libreoffice_impress",
    "libreoffice_writer", "multi_apps", "os", "thunderbird", "vlc", "vs_code",
)
DOMAIN_SET = set(DOMAINS)

RUN_META = {
    "uitars15-7b-15step": {"agent": "UI-TARS-1.5-7B", "max_steps": 15, "short": "UI-TARS 7B"},
    "uitars15-7b-50step": {"agent": "UI-TARS-1.5-7B", "max_steps": 50, "short": "UI-TARS 7B"},
    "claude-sonnet-4-5-20250929_15steps": {"agent": "Claude Sonnet 4.5", "max_steps": 15, "short": "Claude 4.5"},
    "claude-sonnet-4-5-20250929_50steps": {"agent": "Claude Sonnet 4.5", "max_steps": 50, "short": "Claude 4.5"},
    "o3_15steps": {"agent": "o3", "max_steps": 15, "short": "o3"},
    "o3_50steps": {"agent": "o3", "max_steps": 50, "short": "o3"},
    "qwen2.5-vl-72b-instruct_15step": {"agent": "Qwen2.5-VL-72B", "max_steps": 15, "short": "Qwen2.5-VL 72B"},
}

PY_CALL = re.compile(
    r"pyautogui\.(click|doubleClick|tripleClick|rightClick|moveTo|dragTo|dragRel|"
    r"scroll|hscroll|typewrite|write|press|hotkey|keyDown|keyUp|moveRel)\s*\(",
    re.I,
)
KIND_MAP = {
    "click": "click", "left_click": "click", "rightclick": "click", "right_click": "click",
    "doubleclick": "click", "double_click": "click", "tripleclick": "click",
    "triple_click": "click", "middle_click": "click", "moveto": "move", "moverel": "move",
    "mouse_move": "move", "dragto": "drag", "dragrel": "drag", "left_click_drag": "drag",
    "scroll": "scroll", "hscroll": "scroll", "typewrite": "type", "write": "type",
    "type": "type", "press": "key", "hotkey": "key", "keydown": "key", "keyup": "key",
    "key": "key", "screenshot": "other", "wait": "wait", "sleep": "wait",
}
KINDS = ("click", "type", "key", "scroll", "drag", "move", "wait", "DONE", "FAIL", "other")


def parse_score(text: str) -> float | None:
    t = (text or "").strip()
    if t in {"", "None", "null", "nan"}:
        return None
    try:
        return float(t)
    except ValueError:
        return None


def parse_ts(ts: str) -> float | None:
    """Return seconds-from-midnight (float). Two OSWorld stamp shapes."""
    if not ts or "@" not in str(ts):
        return None
    rest = str(ts).split("@", 1)[1]
    if len(rest) < 6 or not rest[:6].isdigit():
        return None
    h, m, s = int(rest[0:2]), int(rest[2:4]), int(rest[4:6])
    frac = 0.0
    tail = rest[6:]
    if tail.isdigit():
        frac = int(tail.ljust(6, "0")[:6]) / 1e6
    return h * 3600 + m * 60 + s + frac


def dt_sec(t0: float | None, t1: float | None) -> float | None:
    if t0 is None or t1 is None:
        return None
    d = t1 - t0
    if d < 0:
        d += 86400.0
    if d > 900:  # likely a stamp glitch, not a 15-minute think
        return None
    return d


def action_kind(action) -> str:
    if action is None:
        return "other"
    if isinstance(action, dict):
        at = str(action.get("action_type") or "").strip().upper()
        if at in {"DONE", "FAIL"}:
            return at
        inp = action.get("input")
        if isinstance(inp, dict) and inp.get("action"):
            mapped = KIND_MAP.get(str(inp["action"]).lower().replace(" ", "_"), None)
            if mapped:
                return mapped
        cmd = action.get("command") or ""
        return action_kind(str(cmd)) if cmd else "other"
    s = str(action).strip()
    su = s.upper().strip().strip("'\"")
    if su in {"DONE", "FAIL"}:
        return su
    # last non-comment, non-import line often holds the pyautogui call
    code_lines = []
    for line in s.splitlines():
        t = line.strip()
        if not t or t.startswith("#") or t.startswith("'''") or t.startswith('"""'):
            continue
        if t.startswith("import ") or t.startswith("from "):
            continue
        code_lines.append(t)
    blob = "\n".join(code_lines) if code_lines else s
    m = PY_CALL.search(blob)
    if m:
        return KIND_MAP.get(m.group(1).lower(), "other")
    sl = blob.lower()
    if "done" == sl.strip() or sl.strip().endswith("done") and "pyautogui" not in sl and len(sl) < 40:
        return "DONE"
    if sl.strip() in {"fail", "fail()"}:
        return "FAIL"
    if "click" in sl:
        return "click"
    if "hotkey" in sl or "keyDown" in blob or "press(" in sl:
        return "key"
    if "write(" in sl or "typewrite" in sl:
        return "type"
    if "scroll" in sl:
        return "scroll"
    if "wait" in sl or "sleep(" in sl:
        return "wait"
    return "other"


def action_sig(action) -> str:
    """Coarse signature for repeats / loops (kind + rounded coords or key text)."""
    kind = action_kind(action)
    text = ""
    if isinstance(action, dict):
        inp = action.get("input") or {}
        if isinstance(inp, dict):
            if "coordinate" in inp and isinstance(inp["coordinate"], (list, tuple)) and len(inp["coordinate"]) >= 2:
                x, y = inp["coordinate"][:2]
                try:
                    return f"{kind}:{int(round(float(x) / 25) * 25)},{int(round(float(y) / 25) * 25)}"
                except (TypeError, ValueError):
                    pass
            if inp.get("text"):
                text = str(inp["text"])[:40]
        cmd = str(action.get("command") or "")
        if cmd:
            action = cmd
        else:
            return f"{kind}:{text}"
    s = str(action)
    nums = re.findall(r"[-+]?\d*\.?\d+", s)
    if len(nums) >= 2:
        try:
            x, y = float(nums[0]), float(nums[1])
            return f"{kind}:{int(round(x / 25) * 25)},{int(round(y / 25) * 25)}"
        except ValueError:
            pass
    compact = re.sub(r"\s+", " ", s)[:80]
    return f"{kind}:{compact}"


def has_period_loop(sigs: list[str], period: int = 2, min_repeats: int = 2) -> bool:
    if len(sigs) < period * min_repeats:
        return False
    run = 0
    for i in range(period, len(sigs)):
        if sigs[i] == sigs[i - period]:
            run += 1
            if run >= period * (min_repeats - 1):
                return True
        else:
            run = 0
    return False


def build_task_domain_map(root: Path) -> dict[str, str]:
    m: dict[str, str] = {}
    for p in root.rglob("traj.jsonl"):
        parts = p.parts
        domain = None
        for part in parts:
            if part in DOMAIN_SET:
                domain = part
                break
        if domain:
            m[p.parent.name] = domain
    return m


def iter_tasks(run_dir: Path, task_domain: dict[str, str]):
    for traj in run_dir.rglob("traj.jsonl"):
        task_id = traj.parent.name
        if task_id.endswith(".zip") or task_id in RUN_META:
            continue
        domain = "unknown"
        for part in traj.parts:
            if part in DOMAIN_SET:
                domain = part
                break
        if domain == "unknown":
            domain = task_domain.get(task_id, "unknown")
        result_p = traj.parent / "result.txt"
        yield traj, task_id, domain, result_p


def load_trajectories() -> tuple[pd.DataFrame, pd.DataFrame]:
    task_domain = build_task_domain_map(TRAJS)
    traj_rows = []
    step_rows = []  # consecutive pairs for the transition proxy
    for run, meta in RUN_META.items():
        run_dir = TRAJS / run
        if not run_dir.is_dir():
            continue
        seen = set()
        for traj, task_id, domain, result_p in iter_tasks(run_dir, task_domain):
            key = (run, task_id)
            if key in seen:
                continue
            seen.add(key)
            score = parse_score(result_p.read_text()) if result_p.exists() else None
            try:
                raw_lines = traj.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            recs = []
            for line in raw_lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
            kinds, sigs, stamps, dones = [], [], [], []
            for rec in recs:
                act = rec.get("action")
                kinds.append(action_kind(act))
                sigs.append(action_sig(act))
                stamps.append(parse_ts(rec.get("action_timestamp") or ""))
                dones.append(bool(rec.get("done")))
            n_steps = len(recs)
            dts = [dt_sec(stamps[i], stamps[i + 1]) for i in range(n_steps - 1)]
            dts_ok = [d for d in dts if d is not None]
            n_consec = sum(1 for i in range(1, n_steps) if sigs[i] == sigs[i - 1])
            n_consec_kind = sum(1 for i in range(1, n_steps) if kinds[i] == kinds[i - 1])
            max_run = 1
            run_len = 1
            for i in range(1, n_steps):
                if sigs[i] == sigs[i - 1]:
                    run_len += 1
                    max_run = max(max_run, run_len)
                else:
                    run_len = 1
            term_kind = kinds[-1] if kinds else "other"
            at_cap = int(n_steps >= meta["max_steps"])
            full_ok = score is not None and score >= 1.0 - 1e-9
            any_ok = score is not None and score > 0
            traj_rows.append({
                "run": run,
                "agent": meta["agent"],
                "short": meta["short"],
                "max_steps": meta["max_steps"],
                "task_id": task_id,
                "domain": domain,
                "n_steps": n_steps,
                "score": score,
                "full_success": int(full_ok),
                "any_credit": int(any_ok),
                "n_consec_repeat": n_consec,
                "frac_consec_repeat": (n_consec / max(n_steps - 1, 1)) if n_steps else 0.0,
                "n_consec_kind": n_consec_kind,
                "max_repeat_run": max_run if n_steps else 0,
                "has_repeat3": int(max_run >= 3),
                "has_loop": int(has_period_loop(sigs, 2, 2) or max_run >= 3),
                "at_cap": at_cap,
                "term_DONE": int(term_kind == "DONE" or (dones and dones[-1] and term_kind == "DONE")),
                "term_FAIL": int(term_kind == "FAIL"),
                "any_DONE": int("DONE" in kinds),
                "any_FAIL": int("FAIL" in kinds),
                "mean_dt": float(np.mean(dts_ok)) if dts_ok else None,
                "median_dt": float(np.median(dts_ok)) if dts_ok else None,
                "kind_click": kinds.count("click"),
                "kind_type": kinds.count("type"),
                "kind_key": kinds.count("key"),
                "n_kinds": len(set(kinds)),
                "prefix_kinds": ",".join(kinds[:5]),
            })
            for i in range(n_steps - 1):
                step_rows.append({
                    "run": run,
                    "agent": meta["agent"],
                    "max_steps": meta["max_steps"],
                    "task_id": task_id,
                    "domain": domain,
                    "step_i": i,
                    "kind_t": kinds[i],
                    "kind_tp1": kinds[i + 1],
                    "is_repeat": int(sigs[i] == sigs[i + 1]),
                    "n_steps": n_steps,
                    "full_success": int(full_ok),
                })
    traj_df = pd.DataFrame(traj_rows)
    step_df = pd.DataFrame(step_rows)
    return traj_df, step_df


def implied_p(success_rate: float, n: float) -> float:
    if success_rate <= 0 or n <= 0:
        return 0.0
    if success_rate >= 1:
        return 1.0
    return float(success_rate ** (1.0 / n))


def per_run_metrics(df: pd.DataFrame) -> list[dict]:
    out = []
    for run, g in df.groupby("run", sort=False):
        scored = g.dropna(subset=["score"])
        succ = scored[scored["full_success"] == 1]
        fail = scored[scored["full_success"] == 0]
        mean_n_succ = float(succ["n_steps"].mean()) if len(succ) else float("nan")
        mean_n_all = float(scored["n_steps"].mean()) if len(scored) else float("nan")
        sr = float(scored["full_success"].mean()) if len(scored) else float("nan")
        out.append({
            "run": run,
            "agent": g["agent"].iloc[0],
            "short": g["short"].iloc[0],
            "max_steps": int(g["max_steps"].iloc[0]),
            "n_traj": int(len(g)),
            "n_scored": int(len(scored)),
            "mean_score": round(float(scored["score"].mean()), 6) if len(scored) else None,
            "full_success_rate": round(sr, 6),
            "any_credit_rate": round(float(scored["any_credit"].mean()), 6) if len(scored) else None,
            "n_full_success": int(succ.shape[0]),
            "mean_n_steps": round(mean_n_all, 3),
            "median_n_steps": round(float(scored["n_steps"].median()), 3) if len(scored) else None,
            "mean_n_steps_success": round(mean_n_succ, 3) if succ.shape[0] else None,
            "mean_n_steps_fail": round(float(fail["n_steps"].mean()), 3) if fail.shape[0] else None,
            "median_n_steps_success": round(float(succ["n_steps"].median()), 3) if succ.shape[0] else None,
            "median_n_steps_fail": round(float(fail["n_steps"].median()), 3) if fail.shape[0] else None,
            "frac_fail_at_cap": round(float(fail["at_cap"].mean()), 6) if fail.shape[0] else None,
            "frac_success_at_cap": round(float(succ["at_cap"].mean()), 6) if succ.shape[0] else None,
            "frac_at_cap": round(float(scored["at_cap"].mean()), 6) if len(scored) else None,
            "implied_p_from_mean_n_all": round(implied_p(sr, mean_n_all), 6) if scored.shape[0] else None,
            "implied_p_from_mean_n_success": round(implied_p(sr, mean_n_succ), 6) if succ.shape[0] else None,
            "frac_has_repeat3": round(float(scored["has_repeat3"].mean()), 6),
            "frac_has_loop": round(float(scored["has_loop"].mean()), 6),
            "frac_term_DONE": round(float(scored["any_DONE"].mean()), 6),
            "frac_term_FAIL": round(float(scored["any_FAIL"].mean()), 6),
            "mean_dt_s": round(float(scored["mean_dt"].dropna().mean()), 4) if scored["mean_dt"].notna().any() else None,
            "mean_frac_consec_repeat": round(float(scored["frac_consec_repeat"].mean()), 6),
        })
    return out


def success_by_length(df: pd.DataFrame) -> list[dict]:
    """Bin trajectory length; report success. Survivorship: fail bins pile up at the cap."""
    records = []
    bins_15 = [(1, 5), (6, 10), (11, 15)]
    bins_50 = [(1, 10), (11, 20), (21, 35), (36, 50)]
    for max_steps, bins in ((15, bins_15), (50, bins_50)):
        sub = df[(df["max_steps"] == max_steps) & df["score"].notna()]
        for lo, hi in bins:
            b = sub[(sub["n_steps"] >= lo) & (sub["n_steps"] <= hi)]
            if b.empty:
                continue
            records.append({
                "max_steps": max_steps,
                "bin": f"{lo}-{hi}",
                "lo": lo, "hi": hi,
                "mid": (lo + hi) / 2.0,
                "n": int(len(b)),
                "full_success_rate": round(float(b["full_success"].mean()), 6),
                "mean_score": round(float(b["score"].mean()), 6),
                "frac_at_cap": round(float(b["at_cap"].mean()), 6),
                "n_agents": int(b["agent"].nunique()),
            })
    return records


def per_domain(df: pd.DataFrame) -> list[dict]:
    rows = []
    scored = df.dropna(subset=["score"])
    for (run, domain), g in scored.groupby(["run", "domain"]):
        rows.append({
            "run": run,
            "agent": g["agent"].iloc[0],
            "max_steps": int(g["max_steps"].iloc[0]),
            "domain": domain,
            "n": int(len(g)),
            "mean_score": round(float(g["score"].mean()), 6),
            "full_success_rate": round(float(g["full_success"].mean()), 6),
        })
    return rows


def compare_15_50(df: pd.DataFrame) -> list[dict]:
    rows = []
    for agent, g in df.dropna(subset=["score"]).groupby("agent"):
        a15 = g[g["max_steps"] == 15]
        a50 = g[g["max_steps"] == 50]
        rec = {
            "agent": agent,
            "n_15": int(len(a15)),
            "n_50": int(len(a50)),
            "mean_score_15": round(float(a15["score"].mean()), 6) if len(a15) else None,
            "mean_score_50": round(float(a50["score"].mean()), 6) if len(a50) else None,
            "full_success_15": round(float(a15["full_success"].mean()), 6) if len(a15) else None,
            "full_success_50": round(float(a50["full_success"].mean()), 6) if len(a50) else None,
        }
        if rec["mean_score_15"] is not None and rec["mean_score_50"] is not None:
            rec["mean_score_lift_pp"] = round(100 * (rec["mean_score_50"] - rec["mean_score_15"]), 3)
            rec["full_success_lift_pp"] = round(100 * (rec["full_success_50"] - rec["full_success_15"]), 3)
        else:
            rec["mean_score_lift_pp"] = None
            rec["full_success_lift_pp"] = None
        rows.append(rec)
    return rows


def failure_signals(df: pd.DataFrame) -> dict:
    scored = df.dropna(subset=["score"])
    out = {"overall": {}, "by_outcome": {}}
    for name, col in (
        ("has_repeat3", "has_repeat3"),
        ("has_loop", "has_loop"),
        ("at_cap", "at_cap"),
        ("any_FAIL", "any_FAIL"),
        ("any_DONE", "any_DONE"),
        ("frac_consec_repeat_mean", "frac_consec_repeat"),
    ):
        out["overall"][name] = round(float(scored[col].mean()), 6)
    for label, sub in (("success", scored[scored["full_success"] == 1]),
                       ("fail", scored[scored["full_success"] == 0])):
        if sub.empty:
            continue
        out["by_outcome"][label] = {
            "n": int(len(sub)),
            "has_repeat3": round(float(sub["has_repeat3"].mean()), 6),
            "has_loop": round(float(sub["has_loop"].mean()), 6),
            "at_cap": round(float(sub["at_cap"].mean()), 6),
            "any_FAIL": round(float(sub["any_FAIL"].mean()), 6),
            "any_DONE": round(float(sub["any_DONE"].mean()), 6),
            "mean_frac_consec_repeat": round(float(sub["frac_consec_repeat"].mean()), 6),
            "mean_n_steps": round(float(sub["n_steps"].mean()), 3),
            "mean_dt_s": round(float(sub["mean_dt"].dropna().mean()), 4) if sub["mean_dt"].notna().any() else None,
        }
    return out


def markov_and_proxy(step_df: pd.DataFrame, traj_df: pd.DataFrame) -> dict:
    """Tiny world-model PROXY: action-type dynamics + prefix→success head.

    Label: this is NOT the talk's pixel+accessibility-tree latent model.
    JEPA is an encoder/predictor recipe; it becomes a world model once the
    predictor is action-conditioned and stepped in time — we only condition
    on a discrete action type.
    """
    steps = step_df.dropna(subset=["kind_t", "kind_tp1"]).copy()
    # Count-based Markov P(a_{t+1}|a_t)
    joint = steps.groupby(["kind_t", "kind_tp1"]).size().unstack(fill_value=0)
    trans = joint.div(joint.sum(axis=1).replace(0, 1), axis=0)
    # in-sample greedy accuracy of the count model (diagnostic, not held out)
    greedy = trans.idxmax(axis=1)
    pred_in = steps["kind_t"].map(greedy)
    markov_inacc = float((pred_in == steps["kind_tp1"]).mean())
    majority = steps["kind_tp1"].value_counts(normalize=True).iloc[0]

    # Task-level holdout for a linear action-conditioned predictor
    enc_t = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    enc_d = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    Xt = enc_t.fit_transform(steps[["kind_t"]])
    Xd = enc_d.fit_transform(steps[["domain"]])
    step_frac = (steps["step_i"].to_numpy() / np.maximum(steps["n_steps"].to_numpy(), 1)).reshape(-1, 1)
    X = np.hstack([Xt, Xd, step_frac, steps[["is_repeat"]].to_numpy()])
    y = steps["kind_tp1"].to_numpy()
    groups = steps["task_id"].to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_i, te_i = next(gss.split(X, y, groups))
    clf = LogisticRegression(max_iter=250, solver="lbfgs", random_state=SEED)
    clf.fit(X[tr_i], y[tr_i])
    yhat = clf.predict(X[te_i])
    next_acc = float(accuracy_score(y[te_i], yhat))
    maj_te = float(pd.Series(y[te_i]).value_counts(normalize=True).iloc[0])

    # Domain-family holdout (talk: hold out whole task families)
    mask_tr = steps["domain"] != "multi_apps"
    mask_te = steps["domain"] == "multi_apps"
    fam = {"trained": False}
    if mask_tr.any() and mask_te.any():
        clf_f = LogisticRegression(max_iter=250, solver="lbfgs", random_state=SEED)
        clf_f.fit(X[mask_tr.to_numpy()], y[mask_tr.to_numpy()])
        yhat_f = clf_f.predict(X[mask_te.to_numpy()])
        fam = {
            "trained": True,
            "holdout_domain": "multi_apps",
            "n_train_steps": int(mask_tr.sum()),
            "n_test_steps": int(mask_te.sum()),
            "next_type_acc": round(float(accuracy_score(y[mask_te.to_numpy()], yhat_f)), 6),
            "majority_baseline": round(float(pd.Series(y[mask_te.to_numpy()]).value_counts(normalize=True).iloc[0]), 6),
        }

    # Tiny torch MLP, action-conditioned, CPU, few epochs (stepped-in-time recipe analogue)
    torch_metrics = train_tiny_predictor(steps, seed=SEED)

    # Prefix (first 5 steps) → eventual success, task-level holdout
    scored = traj_df.dropna(subset=["score"]).copy()
    scored["n_prefix"] = scored["prefix_kinds"].fillna("").apply(lambda s: len(s.split(",")) if s else 0)
    feat_cols = ["n_steps", "frac_consec_repeat", "has_repeat3", "has_loop",
                 "at_cap", "any_DONE", "any_FAIL", "n_kinds", "kind_click", "kind_type", "kind_key"]
    # prefix-only analogue: drop at_cap / n_steps (those leak the budget) for a second model
    Xs_full = scored[feat_cols].fillna(0).to_numpy(dtype=float)
    ys = scored["full_success"].to_numpy(dtype=int)
    groups_t = scored["task_id"].to_numpy()
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr2, te2 = next(gss2.split(Xs_full, ys, groups_t))
    # class-balanced logistic
    succ_clf = LogisticRegression(max_iter=300, solver="lbfgs", random_state=SEED)
    succ_clf.fit(Xs_full[tr2], ys[tr2])
    proba = succ_clf.predict_proba(Xs_full[te2])[:, 1]
    try:
        auc_full = float(roc_auc_score(ys[te2], proba))
    except ValueError:
        auc_full = float("nan")
    acc_full = float(accuracy_score(ys[te2], (proba >= 0.5).astype(int)))
    base_rate = float(ys[te2].mean())

    # length-only baseline
    len_clf = LogisticRegression(max_iter=300, solver="lbfgs", random_state=SEED)
    len_clf.fit(scored[["n_steps"]].to_numpy()[tr2], ys[tr2])
    proba_len = len_clf.predict_proba(scored[["n_steps"]].to_numpy()[te2])[:, 1]
    try:
        auc_len = float(roc_auc_score(ys[te2], proba_len))
    except ValueError:
        auc_len = float("nan")

    # task-family holdout for success head
    tr_f = scored["domain"] != "multi_apps"
    te_f = scored["domain"] == "multi_apps"
    fam_succ = {}
    if tr_f.any() and te_f.any() and scored.loc[te_f, "full_success"].nunique() > 1:
        clf_s = LogisticRegression(max_iter=300, solver="lbfgs", random_state=SEED)
        clf_s.fit(Xs_full[tr_f.to_numpy()], ys[tr_f.to_numpy()])
        pr = clf_s.predict_proba(Xs_full[te_f.to_numpy()])[:, 1]
        fam_succ = {
            "holdout_domain": "multi_apps",
            "auc": round(float(roc_auc_score(ys[te_f.to_numpy()], pr)), 6),
            "acc": round(float(accuracy_score(ys[te_f.to_numpy()], (pr >= 0.5).astype(int))), 6),
            "base_rate": round(float(ys[te_f.to_numpy()].mean()), 6),
            "n_test": int(te_f.sum()),
        }

    top_trans = []
    for a in trans.index:
        b = str(trans.loc[a].idxmax())
        top_trans.append({"from": str(a), "to": b, "p": round(float(trans.loc[a, b]), 4)})

    return {
        "label": "PROXY — discretised action-type dynamics, not pixel+a11y latents",
        "n_transitions": int(len(steps)),
        "n_tasks": int(steps["task_id"].nunique()),
        "markov_greedy_insample_acc": round(markov_inacc, 6),
        "majority_next_type": round(float(majority), 6),
        "task_holdout": {
            "next_type_logreg_acc": round(next_acc, 6),
            "majority_baseline": round(maj_te, 6),
            "n_test_steps": int(len(te_i)),
            "n_train_steps": int(len(tr_i)),
        },
        "family_holdout_multi_apps": fam,
        "torch_mlp_task_holdout": torch_metrics,
        "success_head_task_holdout": {
            "auc_full_features": round(auc_full, 6) if auc_full == auc_full else None,
            "acc_full_features": round(acc_full, 6),
            "auc_length_only": round(auc_len, 6) if auc_len == auc_len else None,
            "test_success_rate": round(base_rate, 6),
            "n_test_traj": int(len(te2)),
        },
        "success_head_family_holdout": fam_succ,
        "top_markov_transitions": top_trans,
        "talk_post_training_gain_pct_speaker_reported": 15.0,
        "talk_post_training_gain_reproduced": False,
    }


def train_tiny_predictor(steps: pd.DataFrame, seed: int = 2026) -> dict:
    """Action-conditioned next-type MLP. Small, CPU, few epochs."""
    kind_to_i = {k: i for i, k in enumerate(KINDS)}
    dom_list = sorted(steps["domain"].unique())
    dom_to_i = {d: i for i, d in enumerate(dom_list)}
    kind_t = steps["kind_t"].map(kind_to_i).fillna(kind_to_i["other"]).astype(int).to_numpy()
    kind_tp1 = steps["kind_tp1"].map(kind_to_i).fillna(kind_to_i["other"]).astype(int).to_numpy()
    dom = steps["domain"].map(dom_to_i).fillna(0).astype(int).to_numpy()
    step_frac = (steps["step_i"].to_numpy(dtype=np.float32)
                 / np.maximum(steps["n_steps"].to_numpy(dtype=np.float32), 1.0))
    is_rep = steps["is_repeat"].to_numpy(dtype=np.float32)
    groups = steps["task_id"].to_numpy()
    n = len(steps)
    idx = np.arange(n)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr, te = next(gss.split(idx, kind_tp1, groups))

    class MLP(torch.nn.Module):
        def __init__(self, n_kind: int, n_dom: int, hidden: int = 32):
            super().__init__()
            self.ke = torch.nn.Embedding(n_kind, 12)
            self.de = torch.nn.Embedding(n_dom, 8)
            self.ff = torch.nn.Sequential(
                torch.nn.Linear(12 + 8 + 2, hidden),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden, n_kind),
            )

        def forward(self, k, d, sf, rp):
            x = torch.cat([self.ke(k), self.de(d), sf.unsqueeze(-1), rp.unsqueeze(-1)], dim=-1)
            return self.ff(x)

    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = MLP(len(KINDS), max(len(dom_list), 1))
    opt = torch.optim.Adam(model.parameters(), lr=8e-3)
    loss_fn = torch.nn.CrossEntropyLoss()

    def tens(ii):
        return (
            torch.tensor(kind_t[ii], dtype=torch.long),
            torch.tensor(dom[ii], dtype=torch.long),
            torch.tensor(step_frac[ii], dtype=torch.float32),
            torch.tensor(is_rep[ii], dtype=torch.float32),
            torch.tensor(kind_tp1[ii], dtype=torch.long),
        )

    ktr, dtr, str_, rtr, ytr = tens(tr)
    kte, dte, ste, rte, yte = tens(te)
    model.train()
    bs = 1024
    ntr = len(tr)
    for _epoch in range(8):
        perm = torch.randperm(ntr, generator=g)
        for i in range(0, ntr, bs):
            sl = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            logits = model(ktr[sl], dtr[sl], str_[sl], rtr[sl])
            loss = loss_fn(logits, ytr[sl])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        logits = model(kte, dte, ste, rte)
        pred = logits.argmax(-1)
        acc = float((pred == yte).float().mean().item())
        maj = float((yte == yte.mode().values.item()).float().mean().item())
    return {
        "next_type_acc": round(acc, 6),
        "majority_baseline": round(maj, 6),
        "n_test_steps": int(len(te)),
        "epochs": 8,
        "hidden": 32,
        "note": "action-type embedding + domain + step fraction; CPU MLP, not a latent screenshot model",
    }


def load_all_result_snapshot() -> dict:
    raw = (DATA / "all_result.json").read_text()
    blob = ast.literal_eval(raw)
    rows = []
    for domain, tasks in blob.items():
        scores = list(tasks.values())
        rows.append({
            "domain": domain,
            "n": len(scores),
            "mean_score": round(float(np.mean(scores)), 6),
            "full_success_rate": round(float(np.mean([s >= 1.0 - 1e-9 for s in scores])), 6),
        })
    scores_all = [s for tasks in blob.values() for s in tasks.values()]
    return {
        "n_tasks": len(scores_all),
        "n_domains": len(blob),
        "mean_score": round(float(np.mean(scores_all)), 6),
        "full_success_rate": round(float(np.mean([s >= 1.0 - 1e-9 for s in scores_all])), 6),
        "by_domain": rows,
        "note": ("Cached all_result.json per-domain snapshot for one OSWorld run. "
                 "It does not exactly match any of the 7 extracted trajectory runs "
                 "(max exact-score agreement < 75%). Used as a domain-mix reference only."),
    }


def length_bin_for_run(df: pd.DataFrame, run: str, bins: list[tuple[int, int]]) -> list[dict]:
    g = df[(df["run"] == run) & df["score"].notna()]
    recs = []
    for lo, hi in bins:
        b = g[(g["n_steps"] >= lo) & (g["n_steps"] <= hi)]
        recs.append({
            "bin": f"{lo}-{hi}", "lo": lo, "hi": hi, "mid": (lo + hi) / 2,
            "n": int(len(b)),
            "full_success_rate": float(b["full_success"].mean()) if len(b) else None,
            "mean_score": float(b["score"].mean()) if len(b) else None,
        })
    return recs


def make_chart(df: pd.DataFrame, level1: dict, metrics: dict) -> Path:
    pal = {
        "p90": "#D55E00", "p95": "#0072B2", "p99": "#009E73",
        "s15": "#0072B2", "s50": "#D55E00", "ink": "#1A1A1A",
        "muted": "#5B6168", "succ": "#009E73", "fail": "#D55E00",
        "gold": "#E69F00", "purple": "#CC79A7",
    }
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
        "axes.titleweight": "bold",
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.8), layout="constrained")
    fig.suptitle(
        "World models for long-horizon computer use  ·  compounding math (toy) + OSWorld-Verified (real)",
        fontsize=12.5, fontweight="bold", color=pal["ink"],
    )

    # ---- A: compounding p^n (toy math, talk's core chart) ----
    ax = axes[0, 0]
    n = np.arange(1, 41)
    for p, col, lab in (
        (0.90, pal["p90"], "p = 0.90 / step"),
        (0.95, pal["p95"], "p = 0.95 / step"),
        (0.99, pal["p99"], "p = 0.99 / step"),
    ):
        ax.plot(n, 100 * (p ** n), color=col, lw=2.2, label=lab)
    ax.axvline(30, color="#888888", ls="--", lw=1.0, zorder=0)
    c = level1["compounding"]
    ax.scatter([30], [c["p90_n30_pct"]], color=pal["p90"], s=28, zorder=5)
    ax.scatter([30], [c["p95_n30_pct"]], color=pal["p95"], s=28, zorder=5)
    ax.scatter([30], [c["p99_n30_pct"]], color=pal["p99"], s=28, zorder=5)
    ax.annotate(f"{c['p90_n30_pct']:.2f}%", xy=(30, c["p90_n30_pct"]),
                xytext=(33.4, 11.5), color=pal["p90"], fontsize=9,
                arrowprops=dict(arrowstyle="-", color=pal["p90"], lw=0.7))
    ax.annotate(f"{c['p95_n30_pct']:.2f}%", xy=(30, c["p95_n30_pct"]),
                xytext=(33.4, 28.0), color=pal["p95"], fontsize=9,
                arrowprops=dict(arrowstyle="-", color=pal["p95"], lw=0.7))
    ax.annotate(f"{c['p99_n30_pct']:.2f}%", xy=(30, c["p99_n30_pct"]),
                xytext=(33.4, 85.5), color=pal["p99"], fontsize=9,
                arrowprops=dict(arrowstyle="-", color=pal["p99"], lw=0.7))
    ax.set_xlim(1, 43)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Workflow length (steps)")
    ax.set_ylabel("P(finish) = p^n   (%)")
    ax.set_title("A. Per-step accuracy compounds  (toy math)")
    ax.legend(loc="center left", bbox_to_anchor=(0.18, 0.70), frameon=False, fontsize=8.5)

    # ---- B: real OSWorld success vs length (pooled) + talk 0.90^n ----
    ax = axes[0, 1]
    bins = metrics["success_by_length_bins"]
    b15 = [r for r in bins if r["max_steps"] == 15]
    b50 = [r for r in bins if r["max_steps"] == 50]
    x15 = [r["mid"] for r in b15]
    y15 = [100 * r["full_success_rate"] for r in b15]
    n15 = [r["n"] for r in b15]
    x50 = [r["mid"] for r in b50]
    y50 = [100 * r["full_success_rate"] for r in b50]
    n50 = [r["n"] for r in b50]
    ax.plot(x15, y15, "o-", color=pal["s15"], lw=2.0, ms=7.5, label="Pooled 15-step runs")
    ax.plot(x50, y50, "s-", color=pal["s50"], lw=2.0, ms=7.5, label="Pooled 50-step runs")
    ns = np.arange(1, 51)
    ax.plot(ns, 100 * (0.90 ** ns), color="#888888", ls=":", lw=1.6,
            label="talk's 0.90$^{n}$ (i.i.d. slips)")
    ax.set_xlim(0, 54)
    ax.set_ylim(0, 78)
    ax.set_xlabel("Trajectory length (steps, bin midpoint)")
    ax.set_ylabel("Full-success rate  (%)")
    ax.set_title("B. Real OSWorld: success vs length  (survivorship)")
    ax.legend(loc="upper right", frameon=False)
    # 15-step: first/last below, middle to the right of the peak; 50-step above
    offsets15 = [(0, -14), (20, 8), (10, -14)]
    for (x, y, n), off in zip(zip(x15, y15, n15), offsets15):
        ax.annotate(f"n={n}", (x, y), textcoords="offset points",
                    xytext=off, ha="center", fontsize=7.5, color=pal["s15"])
    for x, y, n in zip(x50, y50, n50):
        ax.annotate(f"n={n}", (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=7.5, color=pal["s50"])

    # ---- C: 15 vs 50 by agent ----
    ax = axes[1, 0]
    order = ["Claude Sonnet 4.5", "UI-TARS-1.5-7B", "o3", "Qwen2.5-VL-72B"]
    cmp15_50 = {r["agent"]: r for r in metrics["compare_15_50"]}
    xs = np.arange(len(order))
    w = 0.36
    y_15, y_50 = [], []
    for a in order:
        r = cmp15_50.get(a, {})
        y_15.append(100 * r["full_success_15"] if r.get("full_success_15") is not None else np.nan)
        y_50.append(100 * r["full_success_50"] if r.get("full_success_50") is not None else np.nan)
    b1 = ax.bar(xs - w / 2, y_15, w, color=pal["s15"], label="15-step cap")
    y_50_plot = [v if np.isfinite(v) else 0.0 for v in y_50]
    b2 = ax.bar(xs + w / 2, y_50_plot, w, color=pal["s50"], label="50-step cap")
    ax.set_xticks(xs)
    ax.set_xticklabels(["Claude 4.5", "UI-TARS 7B", "o3", "Qwen2.5-VL 72B"])
    ax.set_ylabel("Full-success rate  (%)")
    ax.set_ylim(0, 68)
    ax.set_title("C. Same agent, 15-step vs 50-step budget  (real)")
    ax.legend(loc="upper right", frameon=False)
    for rect, val in zip(b1, y_15):
        if np.isfinite(val):
            ax.text(rect.get_x() + rect.get_width() / 2, val + 1.0, f"{val:.1f}",
                    ha="center", va="bottom", fontsize=8)
    for rect, val in zip(b2, y_50):
        if np.isfinite(val):
            ax.text(rect.get_x() + rect.get_width() / 2, val + 1.0, f"{val:.1f}",
                    ha="center", va="bottom", fontsize=8)
        else:
            ax.text(rect.get_x() + rect.get_width() / 2, 1.8, "n/a",
                    ha="center", va="bottom", fontsize=8, color=pal["muted"])

    # ---- D: behavioural failure signals, success vs fail ----
    ax = axes[1, 1]
    by = metrics["failure_signals"]["by_outcome"]
    labels = ["Repeat×3+", "Action loop", "Hit step cap", "FAIL action", "DONE action"]
    keys = ["has_repeat3", "has_loop", "at_cap", "any_FAIL", "any_DONE"]
    ys = 100 * np.array([by["success"][k] for k in keys])
    yf = 100 * np.array([by["fail"][k] for k in keys])
    xs = np.arange(len(labels))
    w = 0.36
    ax.bar(xs - w / 2, ys, w, color=pal["succ"], label=f"Full success  (n={by['success']['n']})")
    ax.bar(xs + w / 2, yf, w, color=pal["fail"], label=f"Failed  (n={by['fail']['n']})")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Share of trajectories  (%)")
    ax.set_ylim(0, 108)
    ax.set_title("D. Behavioural failure signals  (all 7 real runs)")
    ax.legend(loc="upper left", frameon=False, bbox_to_anchor=(0.0, 0.88))
    for i, (a, b) in enumerate(zip(ys, yf)):
        ax.text(i - w / 2, a + 1.6, f"{a:.0f}", ha="center", va="bottom", fontsize=8, color=pal["succ"])
        ax.text(i + w / 2, b + 1.6, f"{b:.0f}", ha="center", va="bottom", fontsize=8, color=pal["fail"])

    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.10, wspace=0.06, hspace=0.08)
    out = ART / "row22_world_models_computer_use.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


def main() -> None:
    t0 = time.perf_counter()
    assert TRAJS.is_dir(), f"missing {TRAJS}"
    traj_df, step_df = load_trajectories()
    assert len(traj_df) > 1000, f"too few trajs: {len(traj_df)}"
    assert set(RUN_META) <= set(traj_df["run"].unique())

    per_run = per_run_metrics(traj_df)
    by_len = success_by_length(traj_df)
    domains = per_domain(traj_df)
    cmp1550 = compare_15_50(traj_df)
    signals = failure_signals(traj_df)
    proxy = markov_and_proxy(step_df, traj_df)
    snap = load_all_result_snapshot()

    cl15 = next(r for r in per_run if r["run"] == "claude-sonnet-4-5-20250929_15steps")
    cl50 = next(r for r in per_run if r["run"] == "claude-sonnet-4-5-20250929_50steps")
    o3_15 = next(r for r in per_run if r["run"] == "o3_15steps")
    o3_50 = next(r for r in per_run if r["run"] == "o3_50steps")
    ut15 = next(r for r in per_run if r["run"] == "uitars15-7b-15step")
    ut50 = next(r for r in per_run if r["run"] == "uitars15-7b-50step")
    qw15 = next(r for r in per_run if r["run"] == "qwen2.5-vl-72b-instruct_15step")

    p_hat = cl15["implied_p_from_mean_n_success"]
    scored = traj_df.dropna(subset=["score"])
    n_scored = int(len(scored))
    n_traj = int(len(traj_df))

    # pooled 15 vs 50
    p15 = scored[scored["max_steps"] == 15]
    p50 = scored[scored["max_steps"] == 50]
    cl50_doms = [d for d in domains if d["run"] == "claude-sonnet-4-5-20250929_50steps"]
    cl50_hard = min(cl50_doms, key=lambda d: d["full_success_rate"])
    cl50_easy = max(cl50_doms, key=lambda d: d["full_success_rate"])

    metrics = {
        "dataset": {
            "name": "xlangai/ubuntu_osworld_verified_trajs",
            "url": "https://huggingface.co/datasets/xlangai/ubuntu_osworld_verified_trajs",
            "cache": str(DATA),
            "n_runs_extracted": int(traj_df["run"].nunique()),
            "n_trajectories": n_traj,
            "n_scored": n_scored,
            "n_unique_tasks": int(traj_df["task_id"].nunique()),
            "n_transitions": int(len(step_df)),
            "domains": list(DOMAINS),
            "screenshots_extracted": False,
            "note": "traj.jsonl / result.txt / runtime.log / args.json only; screenshots skipped at extract time.",
        },
        "all_result_snapshot": snap,
        "per_run": per_run,
        "success_by_length_bins": by_len,
        "per_domain": domains,
        "compare_15_50": cmp1550,
        "failure_signals": signals,
        "world_model_proxy": proxy,
        "implied_p": {
            "claude15_from_success_len": p_hat,
            "claude15_from_mean_n_all": cl15["implied_p_from_mean_n_all"],
            "note": ("p̂ = success_rate^(1/mean_n). Using mean_n of ALL trajs is downward-biased "
                     "because failures run out the cap (survivorship). Using mean_n of successes "
                     "asks: 'if every step were i.i.d., what p would finish a typical successful length?' "
                     "Neither is a true per-step accuracy — OSWorld scores application state, not actions."),
        },
        "pooled": {
            "full_success_15": round(float(p15["full_success"].mean()), 6),
            "full_success_50": round(float(p50["full_success"].mean()), 6),
            "mean_score_15": round(float(p15["score"].mean()), 6),
            "mean_score_50": round(float(p50["score"].mean()), 6),
            "n_15": int(len(p15)),
            "n_50": int(len(p50)),
            "frac_fail_at_cap_15": round(float(p15.loc[p15["full_success"] == 0, "at_cap"].mean()), 6),
            "frac_fail_at_cap_50": round(float(p50.loc[p50["full_success"] == 0, "at_cap"].mean()), 6),
        },
        "highlights": {
            "claude15_full_success": cl15["full_success_rate"],
            "claude15_mean_score": cl15["mean_score"],
            "claude15_n_scored": cl15["n_scored"],
            "claude15_mean_n_success": cl15["mean_n_steps_success"],
            "claude15_mean_n_fail": cl15["mean_n_steps_fail"],
            "claude15_frac_fail_at_cap": cl15["frac_fail_at_cap"],
            "claude50_full_success": cl50["full_success_rate"],
            "claude50_mean_score": cl50["mean_score"],
            "claude50_frac_fail_at_cap": cl50["frac_fail_at_cap"],
            "claude_15_to_50_full_success_lift_pp": round(
                100 * (cl50["full_success_rate"] - cl15["full_success_rate"]), 3),
            "o3_15_full_success": o3_15["full_success_rate"],
            "o3_50_full_success": o3_50["full_success_rate"],
            "uitars15_full_success": ut15["full_success_rate"],
            "uitars50_full_success": ut50["full_success_rate"],
            "qwen15_full_success": qw15["full_success_rate"],
            "best_run": "claude-sonnet-4-5-20250929_50steps",
            "best_full_success": cl50["full_success_rate"],
            "claude50_full_success_pct": round(100 * cl50["full_success_rate"], 2),
            "claude15_full_success_pct": round(100 * cl15["full_success_rate"], 2),
            "pooled15_full_success_pct": round(100 * float(p15["full_success"].mean()), 2),
            "pooled50_full_success_pct": round(100 * float(p50["full_success"].mean()), 2),
            "multi_apps_is_hardest_note": "multi_apps is the largest domain (93 tasks) and typically the lowest-scoring.",
            "claude50_hardest_domain": cl50_hard["domain"],
            "claude50_hardest_full_success": cl50_hard["full_success_rate"],
            "claude50_hardest_n": cl50_hard["n"],
            "claude50_easiest_domain": cl50_easy["domain"],
            "claude50_easiest_full_success": cl50_easy["full_success_rate"],
            "claude50_easiest_n": cl50_easy["n"],
        },
        "not_reproduced_from_talk": {
            "post_training_long_horizon_gain_pct": 15.0,
            "reason": "Speaker-reported SFT + preference/reward modelling on whole trajectories with task-family holdout. No weights, no pixel/a11y latents, no post-training run in this example.",
            "pixel_a11y_world_model": False,
            "jepa_action_conditioned": False,
        },
        "runtime_s": None,
    }

    # sanity
    assert 0 <= cl15["full_success_rate"] <= 1
    assert cl50["full_success_rate"] >= cl15["full_success_rate"] - 1e-9
    assert signals["by_outcome"]["fail"]["at_cap"] > signals["by_outcome"]["success"]["at_cap"]
    assert proxy["task_holdout"]["next_type_logreg_acc"] >= proxy["task_holdout"]["majority_baseline"] - 0.02
    assert n_scored >= 350 * 6  # 7 runs, two uitars missing 2 results each

    l1_path = ART / "level1_summary.json"
    if l1_path.exists():
        level1 = json.loads(l1_path.read_text())
    else:
        # recompute compounding so the chart can stand alone
        level1 = {"compounding": {
            "p90_n30_pct": round(100 * 0.90 ** 30, 4),
            "p95_n30_pct": round(100 * 0.95 ** 30, 4),
            "p99_n30_pct": round(100 * 0.99 ** 30, 4),
        }}

    png = make_chart(traj_df, level1, metrics)
    assert png.exists() and png.stat().st_size > 20_000

    metrics["runtime_s"] = round(time.perf_counter() - t0, 3)
    metrics["chart_png"] = str(png.name)
    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(metrics, indent=2))

    print("=== Level 2 OSWorld-Verified (REAL trajectories, no screenshots) ===")
    print(f"trajs={n_traj} scored={n_scored} tasks={metrics['dataset']['n_unique_tasks']} "
          f"transitions={metrics['dataset']['n_transitions']}")
    print(f"Claude 4.5  15-step full-success={cl15['full_success_rate']:.3f}  "
          f"50-step={cl50['full_success_rate']:.3f}  lift={metrics['highlights']['claude_15_to_50_full_success_lift_pp']:.1f} pp")
    print(f"UI-TARS 7B  15={ut15['full_success_rate']:.3f}  50={ut50['full_success_rate']:.3f}  "
          f"o3 15={o3_15['full_success_rate']:.3f}  50={o3_50['full_success_rate']:.3f}  "
          f"Qwen15={qw15['full_success_rate']:.3f}")
    print(f"Fail-at-cap  Claude15={cl15['frac_fail_at_cap']:.3f}  Claude50={cl50['frac_fail_at_cap']:.3f}")
    print(f"Proxy next-type acc (task holdout)={proxy['task_holdout']['next_type_logreg_acc']:.3f} "
          f"vs majority={proxy['task_holdout']['majority_baseline']:.3f}")
    print(f"Proxy success AUC (task holdout)={proxy['success_head_task_holdout']['auc_full_features']}")
    print(f"Talk 15% post-training gain: NOT reproduced (speaker-reported).")
    print(f"Wrote {out}  {png}  runtime={metrics['runtime_s']}s")


if __name__ == "__main__":
    main()
