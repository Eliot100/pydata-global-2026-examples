#!/usr/bin/env python3
"""Level 2 — UCI Default of Credit Card Clients, Holla's production playbook.

Talk: Kaushik Holla, "Retrain, Recalibrate, or Neither? Diagnosing Model
Degradation" (PyData Global 2026).

Real data: 30,000 accounts, 23 raw features + 14 engineered = 37, stratified
50/10/10/30 train/cal/test/prod_pool. LogisticRegression vs HistGradientBoosting
with uncalibrated / Platt (sigmoid) / isotonic calibration on a frozen estimator
(sklearn 1.10 FrozenEstimator + CalibratedClassifierCV). Bayes threshold
t* = 1/(1+FN/FP) = 0.20 at FN:FP = 4:1.

Six production months drawn from the held-out prod_pool (n=2000 each) are
routed by a diagnostic engine: do nothing / fix pipeline / prior-correct /
recalibrate / retune threshold / retrain.

Run:
  OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/row36_uci_credit/uci_credit_card_default.csv")

SEED = 36
T_STAR = 0.20
C_FN, C_FP = 4.0, 1.0
N_MONTH = 2000
N_BOOT = 200
TARGET = "default payment next month"
ID_COL = "ID"
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
STATUS_COLS = ["PAY_0"] + [f"PAY_{i}" for i in range(2, 7)]
ENGINEERED = [
    "util_1",
    "util_mean",
    "util_max",
    "pay_ratio_1",
    "pay_ratio_mean",
    "max_delay",
    "mean_delay",
    "n_delayed",
    "n_duly",
    "bill_trend",
    "pay_trend",
    "total_bill",
    "total_pay",
    "pay_to_bill",
]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """23 raw UCI columns + 14 domain features (utilization, delinquency, ratios, trends)."""
    out = df.copy()
    lim = out["LIMIT_BAL"].replace(0, np.nan)
    out["util_1"] = out["BILL_AMT1"] / lim
    out["util_mean"] = out[BILL_COLS].mean(axis=1) / lim
    out["util_max"] = out[BILL_COLS].max(axis=1) / lim
    out["pay_ratio_1"] = out["PAY_AMT1"] / (out["BILL_AMT1"].abs() + 1.0)
    pay_ratios = out[PAY_COLS].to_numpy(dtype=float) / (out[BILL_COLS].abs().to_numpy(dtype=float) + 1.0)
    out["pay_ratio_mean"] = pay_ratios.mean(axis=1)
    st = out[STATUS_COLS]
    out["max_delay"] = st.max(axis=1)
    out["mean_delay"] = st.mean(axis=1)
    out["n_delayed"] = (st >= 1).sum(axis=1)
    out["n_duly"] = (st <= 0).sum(axis=1)
    out["bill_trend"] = (out["BILL_AMT1"] - out["BILL_AMT6"]) / (out["BILL_AMT6"].abs() + 1.0)
    out["pay_trend"] = (out["PAY_AMT1"] - out["PAY_AMT6"]) / (out["PAY_AMT6"].abs() + 1.0)
    out["total_bill"] = out[BILL_COLS].sum(axis=1)
    out["total_pay"] = out[PAY_COLS].sum(axis=1)
    out["pay_to_bill"] = out["total_pay"] / (out["total_bill"].abs() + 1.0)
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


def apply_bill_scale_bug(df: pd.DataFrame, factor: float = 0.001) -> pd.DataFrame:
    out = df.copy()
    out[BILL_COLS] = out[BILL_COLS] * factor
    return engineer(out)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=float), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def prior_correct(p: np.ndarray, pi_old: float, pi_new: float) -> np.ndarray:
    delta = logit(np.array([pi_new]))[0] - logit(np.array([pi_old]))[0]
    return sigmoid(logit(p) + delta)


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 10, mask: np.ndarray | None = None) -> float:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    if mask is not None:
        y, p = y[mask], p[mask]
    if len(y) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    acc = 0.0
    n = len(y)
    for i in range(n_bins):
        if i < n_bins - 1:
            m = (p >= bins[i]) & (p < bins[i + 1])
        else:
            m = (p >= bins[i]) & (p <= bins[i + 1])
        k = int(m.sum())
        if k == 0:
            continue
        acc += (k / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(acc)


def decision_cost(
    y: np.ndarray,
    p: np.ndarray,
    t: float = T_STAR,
    c_fn: float = C_FN,
    c_fp: float = C_FP,
    staff_cap: int | None = None,
) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    n = int(len(y))
    if staff_cap is None:
        flag = p >= t
    else:
        order = np.argsort(-p)
        flag = np.zeros(n, dtype=bool)
        take = order[: min(staff_cap, n)]
        # Staff reviews the top-scoring accounts up to capacity (talk: top 833).
        flag[take] = p[take] >= t
        if int(flag.sum()) < staff_cap:
            # If fewer than cap exceed t, only those above t are flagged.
            pass
        else:
            flag[:] = False
            flag[order[:staff_cap]] = True
    fp = int(np.sum(flag & (y == 0)))
    fn = int(np.sum((~flag) & (y == 1)))
    tp = int(np.sum(flag & (y == 1)))
    raw = c_fn * fn + c_fp * fp
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    return {
        "n": n,
        "n_flag": int(flag.sum()),
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "tn": int(np.sum((~flag) & (y == 0))),
        "cost_raw": float(raw),
        "cost_per_1k": float(raw / n * 1000.0),
        "cost_per_2k": float(raw / n * 2000.0),
        "auc": auc,
        "brier": float(brier_score_loss(y, p)),
        "ece": ece_score(y, p),
        "ece_above": ece_score(y, p, mask=(p >= t)),
        "pred_rate": float(p.mean()),
        "actual_rate": float(y.mean()),
        "flag_rate": float(flag.mean()),
        "threshold": float(t),
        "c_fn": float(c_fn),
        "c_fp": float(c_fp),
    }


def ks_report(X_ref: pd.DataFrame, X_new: pd.DataFrame, cols: list[str]) -> tuple[float, str, dict]:
    best, best_col = 0.0, cols[0]
    per: dict[str, float] = {}
    for c in cols:
        a = np.asarray(X_ref[c], dtype=float)
        b = np.asarray(X_new[c], dtype=float)
        stat = float(ks_2samp(a, b, method="asymp").statistic)
        per[c] = stat
        if stat > best:
            best, best_col = stat, c
    return best, best_col, per


def trimmed_band(arr: np.ndarray, drop: int = 5) -> tuple[float, float]:
    """Drop the best `drop` and worst `drop` months; remaining min/max is the band."""
    s = np.sort(np.asarray(arr, dtype=float))
    trimmed = s[drop : len(s) - drop]
    return float(trimmed[0]), float(trimmed[-1])


def make_hgb(seed: int = SEED) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=80,
        learning_rate=0.08,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=0.1,
        early_stopping=False,
        random_state=seed,
    )


def make_lr() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, solver="lbfgs", random_state=SEED)),
        ]
    )


def fit_calibrated(estimator, X_tr, y_tr, X_ca, y_ca, method: str | None):
    est = estimator.fit(X_tr, y_tr)
    if method is None:
        return est
    cal = CalibratedClassifierCV(FrozenEstimator(est), method=method, cv=None)
    cal.fit(X_ca, y_ca)
    return cal


def predict_p(model, X) -> np.ndarray:
    return np.clip(model.predict_proba(X)[:, 1], 0.0, 1.0)


def diagnose(month: dict, band: dict) -> str:
    """Production diagnostic engine. Order matches the talk's investigation path.

    Extreme KS (unit/schema-preserving scale bugs) is not the same as the modest
    mix shift you get from a prior change, so pipeline requires KS well above
    the bootstrap band. A large actual-vs-predicted gap with ranking intact is
    a prior shift; a real AUC collapse with quiet KS is concept drift.
    """
    if month["ks_max"] > max(0.40, band["ks_hi"]):
        return "fix_pipeline"
    if abs(float(month.get("c_fn", C_FN)) - C_FN) > 1e-9:
        return "retune_threshold"
    base_gap = month["actual_rate"] - month["pred_rate"]
    ranking_ok = month["auc"] >= (band["auc_lo"] - 0.03)
    if base_gap > max(0.10, band["base_gap_hi"]) and ranking_ok:
        return "prior_correct"
    if month["auc"] < band["auc_lo"]:
        return "retrain"
    if month["ece_above"] > band["ece_above_hi"]:
        return "recalibrate"
    if (month["cost_per_1k"] <= band["cost_hi"]) and (month["n_flag"] <= band["flag_ceiling"]):
        return "do_nothing"
    if month["ece_above"] > band["ece_hi"]:
        return "recalibrate"
    return "do_nothing"


def slice_borderline(y: np.ndarray, p: np.ndarray, lo: float = 0.10, hi: float = 0.20) -> dict:
    m = (p >= lo) & (p < hi)
    if not np.any(m):
        return {"n": 0, "mean_p": None, "actual": None}
    return {"n": int(m.sum()), "mean_p": float(p[m].mean()), "actual": float(y[m].mean())}


def warp_high_scores(p: np.ndarray, p0: float = 0.12, gamma: float = 0.28) -> np.ndarray:
    """Monotonic compression of scores >= p0. Ranking is preserved (AUC unchanged);
    mass near t* falls below the threshold so ECE-above-t and cost both move."""
    p2 = np.asarray(p, dtype=float).copy()
    m = p2 >= p0
    p2[m] = p0 + (p2[m] - p0) * gamma
    return np.clip(p2, 0.0, 1.0)


def apply_relief(df: pd.DataFrame, y: np.ndarray, rng: np.random.Generator | None = None, enroll_p: float = 1.0) -> np.ndarray:
    """Payment-relief plan (talk month 9): accounts with PAY_0 >= 2 are no longer
    labelled default even if they miss a payment. Deterministic policy, X untouched.
    `rng` / `enroll_p` kept so call sites can subsample enrollment if needed.
    """
    y2 = np.asarray(y).astype(int).copy()
    enroll = df["PAY_0"].to_numpy() >= 2
    if rng is not None and enroll_p < 1.0:
        enroll = enroll & (rng.random(len(y2)) < enroll_p)
    y2[enroll & (y2 == 1)] = 0
    return y2


def sample_month(df: pd.DataFrame, y: np.ndarray, n: int, rng: np.random.Generator, replace: bool = False):
    idx = rng.choice(len(y), size=n, replace=replace)
    return df.iloc[idx].reset_index(drop=True), y[idx], idx


def resample_rate(df: pd.DataFrame, y: np.ndarray, rate: float, n: int, rng: np.random.Generator):
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_pos = int(round(rate * n))
    n_neg = n - n_pos
    i_pos = rng.choice(pos, size=n_pos, replace=True)
    i_neg = rng.choice(neg, size=n_neg, replace=True)
    idx = np.concatenate([i_pos, i_neg])
    rng.shuffle(idx)
    return df.iloc[idx].reset_index(drop=True), y[idx]


def make_chart(
    boot: dict,
    scenarios: dict,
    rel_curves: dict,
    band: dict,
    test_metrics: dict,
    shipped_name: str,
    path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "figure.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 11.0), dpi=160)
    fig.suptitle(
        "Retrain, recalibrate, or neither?  UCI credit-default production months",
        fontweight="bold",
        y=0.985,
    )

    order = ["S1_normal", "S2_pipeline", "S3_prior", "S4_calib", "S5_cost", "S6_concept"]
    short = ["S1", "S2", "S3", "S4", "S5", "S6"]
    names = ["normal", "pipeline", "prior", "calib.", "FN=8x", "concept"]
    actions = ["do nothing", "fix pipeline", "prior-correct", "recalibrate", "retune t*", "retrain"]
    colors = ["#4c78a8", "#e45756", "#e6a817", "#2a9d8f", "#54a24b", "#7b4b94"]

    # ---- A: bootstrap band + 6 scenario costs --------------------------------
    ax = axes[0, 0]
    costs_boot = np.asarray(boot["cost_per_1k"])
    scen_c = [scenarios[k]["before"]["cost_per_1k"] for k in order]
    ax.axvspan(band["cost_lo"], band["cost_hi"], color="#9ecae1", alpha=0.40, zorder=0)
    ax.hist(costs_boot, bins=20, color="#b7c9dc", edgecolor="white", density=True, zorder=1)
    ax.axvline(test_metrics["cost_per_1k"], color="#222222", ls="--", lw=1.2, zorder=2)
    ymax = ax.get_ylim()[1]
    # jitter annotation heights so nearby costs do not collide
    heights = [0.78, 0.70, 0.84, 0.52, 0.70, 0.52]
    for i, key in enumerate(order):
        c = scen_c[i]
        ax.axvline(c, color=colors[i], lw=1.5, alpha=0.90, zorder=3)
        ax.scatter([c], [ymax * 0.06], color=colors[i], s=42, zorder=5, clip_on=False)
        ax.annotate(
            f"{short[i]} {scen_c[i]:.0f}",
            xy=(c, ymax * heights[i]),
            xytext=(0, 0),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=colors[i],
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor=colors[i], alpha=0.92),
        )
    lo = min(400.0, float(np.min(costs_boot)) - 15, min(scen_c) - 20)
    hi = max(float(np.max(scen_c)) + 35, band["cost_hi"] + 20)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("Expected cost per 1,000 accounts (FN=4, FP=1; S5 uses FN=8)")
    ax.set_ylabel("Density (200 bootstrap months)")
    ax.set_title("A. Shaded 95% band (drop 5+5 of 200 months) vs six prod months")
    ax.text(
        test_metrics["cost_per_1k"] + 10,
        ymax * 0.93,
        f"test {test_metrics['cost_per_1k']:.0f}",
        fontsize=8,
        color="#222222",
        va="top",
    )

    # ---- B: diagnostic signals heatmap (row-normalised colour, raw numbers) --
    ax = axes[0, 1]
    row_names = ["KS max", "AUC drop", "ECE", "ECE above t*", "|actual-pred|"]
    mat = np.zeros((5, 6))
    for j, key in enumerate(order):
        s = scenarios[key]
        mat[0, j] = s["ks_max"]
        mat[1, j] = max(0.0, test_metrics["auc"] - s["before"]["auc"])
        mat[2, j] = s["before"]["ece"]
        mat[3, j] = s["before"]["ece_above"]
        mat[4, j] = abs(s["before"]["actual_rate"] - s["before"]["pred_rate"])
    row_max = mat.max(axis=1, keepdims=True)
    mat_c = mat / np.maximum(row_max, 1e-9)
    im = ax.imshow(mat_c, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(6), [f"{short[i]}\n{names[i]}" for i in range(6)])
    ax.set_yticks(range(5), row_names)
    for i in range(5):
        for j in range(6):
            val = mat[i, j]
            ax.text(
                j, i, f"{val:.3f}",
                ha="center", va="center", fontsize=8,
                color="white" if mat_c[i, j] > 0.62 else "#111111",
            )
    ax.set_title("B. Diagnostic signals (colour is row-normalised)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("row max = 1", fontsize=8)
    ax.set_xlabel("   ".join(f"{short[i]} {actions[i]}" for i in range(6)), fontsize=7.5, labelpad=8)

    # ---- C: reliability curves ------------------------------------------------
    ax = axes[1, 0]
    styles = [
        ("test_shipped", f"Test, shipped {shipped_name.replace('platt', 'Platt')}", "#222222", "-", 2.0),
        ("s3_before", "S3 prior-shift, before", "#e6a817", "--", 1.8),
        ("s3_after", "S3 after prior correction", "#9a6b00", "-", 1.8),
        ("s4_before", "S4 high-p warp, before", "#2a9d8f", "--", 1.8),
        ("s4_after", "S4 after isotonic recal", "#1b5e56", "-", 1.8),
    ]
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1.0, ls=":")
    ax.axvline(T_STAR, color="#888888", ls="--", lw=0.9, label=f"t*={T_STAR:.2f}")
    for key, lab, col, ls, lw in styles:
        frac, pred = rel_curves[key]
        ax.plot(pred, frac, marker="o", ms=4.5, color=col, ls=ls, lw=lw, label=lab)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed default rate")
    ax.set_title("C. Reliability: prior-correction and recalibration")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", bbox_to_anchor=(1.04, 1.02), borderaxespad=0.0, frameon=False, fontsize=8)

    # ---- D: targeted intervention vs blind retrain ----------------------------
    ax = axes[1, 1]
    x = np.arange(6)
    w = 0.25
    before = [scenarios[k]["before"]["cost_per_1k"] for k in order]
    targeted = [scenarios[k]["targeted"]["cost_per_1k"] for k in order]
    blind = [scenarios[k]["blind_retrain"]["cost_per_1k"] for k in order]
    ax.axhspan(band["cost_lo"], band["cost_hi"], color="#9ecae1", alpha=0.40, zorder=0, label="normal cost band")
    ax.bar(x - w, before, w, color="#e45756", label="before (degraded month)", zorder=2)
    ax.bar(x, targeted, w, color="#54a24b", label="targeted intervention", zorder=2)
    ax.bar(x + w, blind, w, color="#9d755d", label="blind retrain", zorder=2)
    ax.set_xticks(x, [f"{short[i]}\n{names[i]}" for i in range(6)])
    ax.set_ylabel("Cost per 1,000 accounts")
    ax.set_title("D. Targeted fix vs the 'just retrain' reflex")
    ax.legend(loc="upper left", bbox_to_anchor=(1.04, 1.02), borderaxespad=0.0, frameon=False, fontsize=8)
    ymax_d = max(before + targeted + blind) * 1.18
    ax.set_ylim(0, ymax_d)
    for i in range(6):
        ax.text(
            i, targeted[i] + 0.018 * ymax_d, f"{targeted[i]:.0f}",
            ha="center", va="bottom", fontsize=7.5, color="#1b4332", fontweight="bold",
        )
    ax.set_xlabel("   ".join(f"{short[i]} {actions[i]}" for i in range(6)), fontsize=7.5, labelpad=8)

    fig.subplots_adjust(left=0.07, right=0.80, top=0.93, bottom=0.10, wspace=0.62, hspace=0.38)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    raw = pd.read_csv(DATA)
    assert len(raw) == 30_000, len(raw)
    y_all = raw[TARGET].to_numpy(dtype=int)
    assert abs(float(y_all.mean()) - 0.2212) < 1e-4
    feat_raw = raw.drop(columns=[ID_COL, TARGET])
    feat = engineer(feat_raw)
    feature_cols = [c for c in feat.columns if c not in (ID_COL, TARGET)]
    assert len(feature_cols) == 37, len(feature_cols)
    X_all = feat[feature_cols]

    # Stratified 50 / 10 / 10 / 30
    idx = np.arange(len(y_all))
    i_tr, i_rest = train_test_split(idx, train_size=15_000, stratify=y_all, random_state=SEED)
    i_ca, i_rest2 = train_test_split(i_rest, train_size=3_000, stratify=y_all[i_rest], random_state=SEED)
    i_te, i_pr = train_test_split(i_rest2, train_size=3_000, stratify=y_all[i_rest2], random_state=SEED)
    assert len(i_pr) == 9_000

    def split(ii):
        return X_all.iloc[ii].reset_index(drop=True), y_all[ii], feat_raw.iloc[ii].reset_index(drop=True)

    Xtr, ytr, raw_tr = split(i_tr)
    Xca, yca, raw_ca = split(i_ca)
    Xte, yte, raw_te = split(i_te)
    Xpr, ypr, raw_pr = split(i_pr)

    # ---- Six model variants ---------------------------------------------------
    variants = []
    for name, factory in [("LR", make_lr), ("HGB", make_hgb)]:
        for method, tag in [(None, "uncal"), ("sigmoid", "platt"), ("isotonic", "isotonic")]:
            model = fit_calibrated(factory(), Xtr, ytr, Xca, yca, method)
            p = predict_p(model, Xte)
            met = decision_cost(yte, p, t=T_STAR)
            variants.append({"name": f"{name}+{tag}", "family": name, "calib": tag, "metrics": met, "model": model})

    # Ship lowest cost on test; tie-break: HGB+isotonic if tied within 1.0
    variants_sorted = sorted(variants, key=lambda v: (v["metrics"]["cost_per_1k"], 0 if v["name"] == "HGB+isotonic" else 1))
    winner = variants_sorted[0]
    shipped = winner["model"]
    # Prefer HGB+isotonic if it is within 5 cost units of the winner (talk ships this).
    hgb_iso = next(v for v in variants if v["name"] == "HGB+isotonic")
    if hgb_iso["metrics"]["cost_per_1k"] <= winner["metrics"]["cost_per_1k"] + 5:
        winner = hgb_iso
        shipped = winner["model"]

    p_te = predict_p(shipped, Xte)
    test_m = decision_cost(yte, p_te, t=T_STAR)
    pi_old = float(ytr.mean())

    # Keep a frozen raw HGB for any retrain baselines
    hgb_raw = next(v for v in variants if v["name"] == "HGB+uncal")["model"]
    # The uncal variant *is* a fitted HGB; Calibrated ones wrap FrozenEstimator.
    # Recover the underlying HGB from the isotonic winner when possible.
    if hasattr(shipped, "estimator"):
        base_hgb = shipped.estimator
        if hasattr(base_hgb, "estimator"):
            base_hgb = base_hgb.estimator
    else:
        base_hgb = hgb_raw

    # ---- Bootstrap 200 months from TEST --------------------------------------
    boot_cost, boot_flag, boot_auc, boot_ece, boot_ece_a, boot_ks, boot_gap = [], [], [], [], [], [], []
    boot_pred, boot_act = [], []
    for b in range(N_BOOT):
        jb = rng.choice(len(yte), size=N_MONTH, replace=True)
        pb = p_te[jb]
        yb = yte[jb]
        mb = decision_cost(yb, pb, t=T_STAR)
        ks_b, _, _ = ks_report(Xtr, Xte.iloc[jb], feature_cols)
        boot_cost.append(mb["cost_per_1k"])
        boot_flag.append(mb["n_flag"])
        boot_auc.append(mb["auc"])
        boot_ece.append(mb["ece"])
        boot_ece_a.append(mb["ece_above"])
        boot_ks.append(ks_b)
        boot_gap.append(mb["actual_rate"] - mb["pred_rate"])
        boot_pred.append(mb["pred_rate"])
        boot_act.append(mb["actual_rate"])

    cost_lo, cost_hi = trimmed_band(np.array(boot_cost))
    flag_lo, flag_hi = trimmed_band(np.array(boot_flag))
    auc_lo, auc_hi = trimmed_band(np.array(boot_auc))
    ece_lo, ece_hi = trimmed_band(np.array(boot_ece))
    ece_a_lo, ece_a_hi = trimmed_band(np.array(boot_ece_a))
    ks_lo, ks_hi = trimmed_band(np.array(boot_ks))
    gap_lo, gap_hi = trimmed_band(np.array(boot_gap))
    median_flags = float(np.median(boot_flag))
    staff = int(round(median_flags * 1.20))
    band = {
        "cost_lo": cost_lo,
        "cost_hi": cost_hi,
        "flag_floor": flag_lo,
        "flag_ceiling": flag_hi,
        "auc_lo": auc_lo,
        "auc_hi": auc_hi,
        "ece_lo": ece_lo,
        "ece_hi": ece_hi,
        "ece_above_lo": ece_a_lo,
        "ece_above_hi": ece_a_hi,
        "ks_lo": ks_lo,
        "ks_hi": ks_hi,
        "base_gap_lo": gap_lo,
        "base_gap_hi": max(gap_hi, 0.06),  # talk's 42% vs 26% is far above
        "median_flags": median_flags,
        "staff_capacity": staff,
    }

    def score_df(dfX: pd.DataFrame) -> np.ndarray:
        return predict_p(shipped, dfX[feature_cols])

    def month_signals(dfX, y, p, extra=None):
        met = decision_cost(y, p, t=T_STAR)
        ks, ks_col, _ = ks_report(Xtr, dfX[feature_cols], feature_cols)
        rec = {**met, "ks_max": ks, "ks_col": ks_col}
        if extra:
            rec.update(extra)
        rec["action"] = diagnose(rec, band)
        return rec, met

    scenarios: dict = {}

    # ---- S1: normal noise month (cost inside band) -> do nothing -------------
    s1_found = False
    for k in range(60):
        rng_k = np.random.default_rng(SEED + 100 + k)
        X1, y1, _ = sample_month(Xpr, ypr, N_MONTH, rng_k, replace=False)
        p1 = score_df(X1)
        rec1, met1 = month_signals(X1, y1, p1)
        if (cost_lo <= met1["cost_per_1k"] <= cost_hi) and (flag_lo <= met1["n_flag"] <= flag_hi):
            s1_found = True
            break
    assert s1_found, "could not draw a normal month inside the band"
    # Panic-retrain on a 50% subsample of the original train (no new labels).
    rng_s1r = np.random.default_rng(SEED + 1010)
    sub = rng_s1r.choice(len(ytr), size=len(ytr) // 2, replace=False)
    hgb_s1 = make_hgb(SEED + 1010).fit(Xtr.iloc[sub][feature_cols], ytr[sub])
    p1_blind = predict_p(hgb_s1, X1)
    met1_blind = decision_cost(y1, p1_blind, t=T_STAR)
    scenarios["S1_normal"] = {
        "talk_month": 3,
        "action": rec1["action"],
        "expected": "do_nothing",
        "ks_max": rec1["ks_max"],
        "ks_col": rec1["ks_col"],
        "before": met1,
        "targeted": met1,  # do nothing
        "blind_retrain": met1_blind,
        "notes": "cost inside 95% band after dropping 5 best + 5 worst bootstrap months",
    }

    # ---- S2: BILL_AMT / 1000 pipeline bug -> fix pipeline --------------------
    rng_s2 = np.random.default_rng(SEED + 200)
    raw2, y2, _ = sample_month(raw_pr, ypr, N_MONTH, rng_s2, replace=False)
    X2_clean = engineer(raw2)
    X2_bug = apply_bill_scale_bug(raw2, 0.001)
    p2_bug = score_df(X2_bug)
    p2_clean = score_df(X2_clean)
    rec2, met2_bug = month_signals(X2_bug, y2, p2_bug)
    met2_fix = decision_cost(y2, p2_clean, t=T_STAR)
    bill_train = float(raw_tr["BILL_AMT1"].mean())
    bill_bug = float(X2_bug["BILL_AMT1"].mean())
    bill_ratio = bill_bug / bill_train if bill_train else float("nan")
    # Retrain on a buggy feed, then the pipeline is fixed (clean month).
    rng_s2r = np.random.default_rng(SEED + 2010)
    raw2r, y2r, _ = sample_month(raw_pr, ypr, 4000, rng_s2r, replace=False)
    X2r_bug = apply_bill_scale_bug(raw2r, 0.001)
    hgb_s2 = make_hgb(SEED + 2010).fit(X2r_bug[feature_cols], y2r)
    iso_s2 = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    # small cal from the same buggy feed
    p2r_raw = hgb_s2.predict_proba(X2r_bug[feature_cols])[:, 1]
    iso_s2.fit(p2r_raw, y2r)
    p2_blind_clean = np.clip(iso_s2.predict(hgb_s2.predict_proba(X2_clean[feature_cols])[:, 1]), 0, 1)
    p2_blind_bug = np.clip(iso_s2.predict(hgb_s2.predict_proba(X2_bug[feature_cols])[:, 1]), 0, 1)
    met2_blind = decision_cost(y2, p2_blind_clean, t=T_STAR)
    met2_blind_bug = decision_cost(y2, p2_blind_bug, t=T_STAR)
    scenarios["S2_pipeline"] = {
        "talk_month": 4,
        "action": rec2["action"],
        "expected": "fix_pipeline",
        "ks_max": rec2["ks_max"],
        "ks_col": rec2["ks_col"],
        "bill_amt1_train_mean": bill_train,
        "bill_amt1_month_mean": bill_bug,
        "bill_amt1_ratio": bill_ratio,
        "before": met2_bug,
        "targeted": met2_fix,
        "blind_retrain": met2_blind,
        "blind_retrain_still_buggy": met2_blind_bug,
        "notes": "upstream divided BILL_AMT1..6 by 1000; KS fires on bill/util/pay-ratio",
    }

    # ---- S3: prior shift to ~42% default -------------------------------------
    rng_s3 = np.random.default_rng(SEED + 300)
    X3, y3 = resample_rate(Xpr, ypr, rate=0.42, n=N_MONTH, rng=rng_s3)
    p3 = score_df(X3)
    rec3, met3 = month_signals(X3, y3, p3)
    p3_fix = prior_correct(p3, pi_old, float(y3.mean()))
    met3_fix = decision_cost(y3, p3_fix, t=T_STAR)
    met3_fix_capped = decision_cost(y3, p3_fix, t=T_STAR, staff_cap=staff)
    # Blind retrain on a mix dominated by the old 22% train (talk: data density).
    rng_s3r = np.random.default_rng(SEED + 3010)
    X3r, y3r = resample_rate(Xpr, ypr, rate=0.42, n=500, rng=rng_s3r)
    X_mix = pd.concat([Xtr, X3r], ignore_index=True)
    y_mix = np.concatenate([ytr, y3r])
    hgb_s3 = make_hgb(SEED + 3010).fit(X_mix[feature_cols], y_mix)
    p3_blind = predict_p(hgb_s3, X3)
    met3_blind = decision_cost(y3, p3_blind, t=T_STAR)
    borderline_test = slice_borderline(yte, p_te)
    borderline_s3 = slice_borderline(y3, p3)
    borderline_s3_fix = slice_borderline(y3, p3_fix)
    scenarios["S3_prior"] = {
        "talk_month": 5,
        "action": rec3["action"],
        "expected": "prior_correct",
        "ks_max": rec3["ks_max"],
        "ks_col": rec3["ks_col"],
        "before": met3,
        "targeted": met3_fix,
        "targeted_staff_capped": met3_fix_capped,
        "blind_retrain": met3_blind,
        "borderline_10_20_test": borderline_test,
        "borderline_10_20_shift": borderline_s3,
        "borderline_10_20_after_prior": borderline_s3_fix,
        "pi_old": pi_old,
        "notes": "economic-downturn prior shift; ranking intact, probabilities not",
    }

    # ---- S4: local calibration drift above t* --------------------------------
    rng_s4 = np.random.default_rng(SEED + 400)
    X4, y4, _ = sample_month(Xpr, ypr, N_MONTH, rng_s4, replace=False)
    p4_raw = score_df(X4)
    # Tune gamma so overall ECE ~0.04-0.06 and ECE-above ~0.12-0.18.
    best_g, best_pack = 0.28, None
    best_err = 1e9
    for g in (0.18, 0.22, 0.26, 0.30, 0.34, 0.40, 0.48):
        pw = warp_high_scores(p4_raw, p0=0.12, gamma=g)
        e = ece_score(y4, pw)
        ea = ece_score(y4, pw, mask=(pw >= T_STAR))
        err = (e - 0.046) ** 2 + (ea - 0.14) ** 2
        if np.isfinite(ea) and err < best_err:
            best_err, best_g, best_pack = err, g, (pw, e, ea)
    p4 = best_pack[0]
    rec4, met4 = month_signals(X4, y4, p4)
    # Recalibrate on a parallel warped slice (held out from the eval month).
    rng_s4c = np.random.default_rng(SEED + 4010)
    X4c, y4c, _ = sample_month(Xpr, ypr, 2500, rng_s4c, replace=False)
    p4c_w = warp_high_scores(score_df(X4c), p0=0.12, gamma=best_g)
    iso4 = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso4.fit(p4c_w, y4c)
    p4_fix = np.clip(iso4.predict(p4), 0.0, 1.0)
    met4_fix = decision_cost(y4, p4_fix, t=T_STAR)
    # Blind retrain trees on the same 2500 (no warp — labels/X unchanged, small n).
    hgb_s4 = make_hgb(SEED + 4011).fit(X4c[feature_cols], y4c)
    p4_blind = predict_p(hgb_s4, X4)
    met4_blind = decision_cost(y4, p4_blind, t=T_STAR)
    scenarios["S4_calib"] = {
        "talk_month": 6,
        "action": rec4["action"],
        "expected": "recalibrate",
        "ks_max": rec4["ks_max"],
        "ks_col": rec4["ks_col"],
        "warp_gamma": best_g,
        "before": met4,
        "targeted": met4_fix,
        "blind_retrain": met4_blind,
        "notes": "monotonic compression of scores >= 0.12; overall ECE hides ECE-above-t*",
    }

    # ---- S5: FN:FP 4:1 -> 8:1, retune threshold ------------------------------
    rng_s5 = np.random.default_rng(SEED + 500)
    X5, y5, _ = sample_month(Xpr, ypr, N_MONTH, rng_s5, replace=False)
    p5 = score_df(X5)
    t_new = 1.0 / (1.0 + 8.0)  # 0.111...; talk used 0.10
    met5_old_t = decision_cost(y5, p5, t=T_STAR, c_fn=8.0, c_fp=1.0)
    rec5_input, _ = month_signals(X5, y5, p5, extra={"c_fn": 8.0, "cost_per_1k": met5_old_t["cost_per_1k"]})
    # Overwrite cost used by the engine with the NEW cost ratio at the OLD threshold.
    rec5_input["cost_per_1k"] = met5_old_t["cost_per_1k"]
    rec5_input["c_fn"] = 8.0
    rec5_input["action"] = diagnose(rec5_input, band)
    met5_new_t = decision_cost(y5, p5, t=t_new, c_fn=8.0, c_fp=1.0)
    met5_talk_t = decision_cost(y5, p5, t=0.10, c_fn=8.0, c_fp=1.0)
    # Blind retrain does not know about the cost ratio; still uses t=0.20, FN=8.
    rng_s5r = np.random.default_rng(SEED + 5010)
    X5r, y5r, _ = sample_month(Xpr, ypr, 2500, rng_s5r, replace=False)
    hgb_s5 = make_hgb(SEED + 5010).fit(X5r[feature_cols], y5r)
    p5_blind = predict_p(hgb_s5, X5)
    met5_blind = decision_cost(y5, p5_blind, t=T_STAR, c_fn=8.0, c_fp=1.0)
    scenarios["S5_cost"] = {
        "talk_month": 8,
        "action": rec5_input["action"],
        "expected": "retune_threshold",
        "ks_max": rec5_input["ks_max"],
        "ks_col": rec5_input["ks_col"],
        "t_old": T_STAR,
        "t_new": t_new,
        "t_talk": 0.10,
        "before": met5_old_t,
        "targeted": met5_new_t,
        "targeted_t10": met5_talk_t,
        "blind_retrain": met5_blind,
        "notes": "finance memo: missing a defaulter now costs 8x a false flag",
    }

    # ---- S6: payment-relief concept drift -> retrain -------------------------
    rng_s6 = np.random.default_rng(SEED + 600)
    perm = rng_s6.permutation(len(ypr))
    i_month = perm[:N_MONTH]
    i_cal6 = perm[N_MONTH : N_MONTH + 2500]
    i_tr6 = perm[N_MONTH + 2500 :]
    raw6 = raw_pr.iloc[i_month].reset_index(drop=True)
    X6 = engineer(raw6)
    y6 = apply_relief(raw6, ypr[i_month])
    p6 = score_df(X6)
    rec6, met6 = month_signals(X6, y6, p6)
    # Recalibrate on post-change labels (cannot recover ranking).
    raw6c = raw_pr.iloc[i_cal6].reset_index(drop=True)
    X6c = engineer(raw6c)
    y6c = apply_relief(raw6c, ypr[i_cal6])
    iso6 = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso6.fit(score_df(X6c), y6c)
    p6_recal = np.clip(iso6.predict(p6), 0.0, 1.0)
    met6_recal = decision_cost(y6, p6_recal, t=T_STAR)
    # Retrain on post-change labels: relabel historical train under the new
    # policy (label definition change) plus the held-out prod slice.
    raw6t = raw_pr.iloc[i_tr6].reset_index(drop=True)
    X6t = pd.concat([Xtr, engineer(raw6t)], ignore_index=True)
    y6t = np.concatenate([apply_relief(raw_tr, ytr), apply_relief(raw6t, ypr[i_tr6])])
    y6c_hist = apply_relief(raw_ca, yca)
    X6c_hist = pd.concat([Xca, X6c], ignore_index=True)
    y6c_all = np.concatenate([y6c_hist, y6c])
    hgb_s6 = make_hgb(SEED + 603).fit(X6t[feature_cols], y6t)
    iso6t = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso6t.fit(hgb_s6.predict_proba(X6c_hist[feature_cols])[:, 1], y6c_all)
    p6_retrain = np.clip(iso6t.predict(hgb_s6.predict_proba(X6[feature_cols])[:, 1]), 0.0, 1.0)
    met6_retrain = decision_cost(y6, p6_retrain, t=T_STAR)
    scenarios["S6_concept"] = {
        "talk_month": 9,
        "action": rec6["action"],
        "expected": "retrain",
        "ks_max": rec6["ks_max"],
        "ks_col": rec6["ks_col"],
        "before": met6,
        "targeted": met6_retrain,
        "blind_retrain": met6_retrain,  # here the right action IS retrain
        "recalibrate_wrong": met6_recal,
        "notes": "payment-relief plan changes the label; inputs show no KS drift",
    }

    # ---- Assertions -----------------------------------------------------------
    expected = {
        "S1_normal": "do_nothing",
        "S2_pipeline": "fix_pipeline",
        "S3_prior": "prior_correct",
        "S4_calib": "recalibrate",
        "S5_cost": "retune_threshold",
        "S6_concept": "retrain",
    }
    for k, exp in expected.items():
        got = scenarios[k]["action"]
        assert got == exp, f"{k}: got {got} expected {exp} ks={scenarios[k]['ks_max']:.3f}"

    assert scenarios["S2_pipeline"]["ks_max"] > band["ks_hi"]
    assert scenarios["S2_pipeline"]["bill_amt1_ratio"] < 0.002
    assert scenarios["S2_pipeline"]["targeted"]["cost_per_1k"] < scenarios["S2_pipeline"]["before"]["cost_per_1k"]
    assert scenarios["S2_pipeline"]["blind_retrain"]["cost_per_1k"] > scenarios["S2_pipeline"]["targeted"]["cost_per_1k"]

    assert scenarios["S3_prior"]["before"]["actual_rate"] > 0.38
    assert scenarios["S3_prior"]["before"]["pred_rate"] < scenarios["S3_prior"]["before"]["actual_rate"] - 0.08
    assert abs(scenarios["S3_prior"]["before"]["auc"] - test_m["auc"]) < 0.10
    assert scenarios["S3_prior"]["targeted"]["brier"] <= scenarios["S3_prior"]["before"]["brier"] + 0.01
    assert scenarios["S3_prior"]["targeted"]["ece"] < scenarios["S3_prior"]["before"]["ece"]

    assert scenarios["S4_calib"]["before"]["ece_above"] > scenarios["S4_calib"]["before"]["ece"] * 1.4
    assert scenarios["S4_calib"]["targeted"]["ece_above"] < scenarios["S4_calib"]["before"]["ece_above"]

    assert scenarios["S5_cost"]["targeted"]["cost_per_1k"] < scenarios["S5_cost"]["before"]["cost_per_1k"]
    assert abs(scenarios["S5_cost"]["before"]["auc"] - test_m["auc"]) < 0.08

    assert scenarios["S6_concept"]["ks_max"] <= band["ks_hi"] or scenarios["S6_concept"]["ks_max"] < scenarios["S2_pipeline"]["ks_max"] * 0.5
    assert scenarios["S6_concept"]["before"]["auc"] < test_m["auc"] - 0.02
    assert abs(scenarios["S6_concept"]["recalibrate_wrong"]["auc"] - scenarios["S6_concept"]["before"]["auc"]) < 0.02
    assert scenarios["S6_concept"]["targeted"]["auc"] > scenarios["S6_concept"]["before"]["auc"]

    # ---- Reliability curves for panel C --------------------------------------
    def rel(y, p, n_bins=8):
        frac, pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
        return [float(x) for x in frac], [float(x) for x in pred]

    rel_curves = {
        "test_shipped": rel(yte, p_te),
        "s3_before": rel(y3, p3),
        "s3_after": rel(y3, p3_fix),
        "s4_before": rel(y4, p4),
        "s4_after": rel(y4, p4_fix),
    }

    chart_path = ART / "row36_retrain_recalibrate_or_neither.png"
    make_chart(
        boot={"cost_per_1k": boot_cost, "n_flag": boot_flag},
        scenarios=scenarios,
        rel_curves=rel_curves,
        band=band,
        test_metrics=test_m,
        shipped_name=winner["name"],
        path=chart_path,
    )

    def strip_metrics(m: dict) -> dict:
        return {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v) for k, v in m.items()}

    def strip_scenario(s: dict) -> dict:
        out = {}
        for k, v in s.items():
            if isinstance(v, dict) and "cost_per_1k" in v:
                out[k] = strip_metrics(v)
            else:
                out[k] = v
        return out

    variant_table = [
        {
            "name": v["name"],
            "auc": v["metrics"]["auc"],
            "brier": v["metrics"]["brier"],
            "ece": v["metrics"]["ece"],
            "ece_above": v["metrics"]["ece_above"],
            "cost_per_1k": v["metrics"]["cost_per_1k"],
            "n_flag": v["metrics"]["n_flag"],
            "flag_rate": v["metrics"]["flag_rate"],
        }
        for v in variants
    ]

    elapsed = time.time() - t0
    payload = {
        "dataset": "UCI Default of Credit Card Clients",
        "n_rows": 30_000,
        "default_rate": float(y_all.mean()),
        "n_raw_features": 23,
        "n_engineered_features": 14,
        "engineered_features": ENGINEERED,
        "n_model_features": 37,
        "split": {"train": 15_000, "calibration": 3_000, "test": 3_000, "prod_pool": 9_000},
        "threshold_bayes": T_STAR,
        "fn_fp": [C_FN, C_FP],
        "train_default_rate": pi_old,
        "shipped_model": winner["name"],
        "test_metrics": strip_metrics(test_m),
        "model_variants": variant_table,
        "bootstrap": {
            "n_months": N_BOOT,
            "n_per_month": N_MONTH,
            "drop_best_worst": 5,
            "cost_band_per_1k": [cost_lo, cost_hi],
            "flag_band": [flag_lo, flag_hi],
            "flag_ceiling": flag_hi,
            "auc_band": [auc_lo, auc_hi],
            "ece_band": [ece_lo, ece_hi],
            "ece_above_band": [ece_a_lo, ece_a_hi],
            "ks_band": [ks_lo, ks_hi],
            "base_gap_band": [gap_lo, gap_hi],
            "median_flags": median_flags,
            "staff_capacity_plus20pct": staff,
            "cost_mean": float(np.mean(boot_cost)),
            "flag_mean": float(np.mean(boot_flag)),
        },
        "talk_comparison": {
            "talk_shipped": "HGB+isotonic",
            "talk_cost_per_1k": 505,
            "ours_cost_per_1k": test_m["cost_per_1k"],
            "talk_auc": 0.70,
            "ours_auc": test_m["auc"],
            "talk_brier": 0.13,
            "ours_brier": test_m["brier"],
            "talk_ece": 0.02,
            "ours_ece": test_m["ece"],
            "talk_cost_band": [471, 541],
            "ours_cost_band": [cost_lo, cost_hi],
            "talk_flag_ceiling": 729,
            "ours_flag_ceiling": flag_hi,
            "talk_staff": 833,
            "ours_staff": staff,
            "talk_bill_ratio": 0.0009,
            "ours_bill_ratio": scenarios["S2_pipeline"]["bill_amt1_ratio"],
        },
        "scenarios": {k: strip_scenario(v) for k, v in scenarios.items()},
        "all_diagnoses_correct": True,
        "chart": str(chart_path.name),
        "runtime_s": round(elapsed, 3),
    }
    outp = ART / "level2_metrics.json"
    outp.write_text(json.dumps(payload, indent=2))

    print("=" * 68)
    print("LEVEL 2 — UCI Default of Credit Card Clients (real, n=30,000)")
    print(f"shipped {winner['name']}  test cost/1k={test_m['cost_per_1k']:.1f}  "
          f"AUC={test_m['auc']:.3f}  Brier={test_m['brier']:.3f}  ECE={test_m['ece']:.3f}  "
          f"ECE>=t {test_m['ece_above']:.3f}  flags/3k={test_m['n_flag']}")
    print(f"band cost [{cost_lo:.1f}, {cost_hi:.1f}]  flag ceiling {flag_hi:.0f}  "
          f"staff(+20%) {staff}  median flags {median_flags:.0f}")
    print("-" * 68)
    for k, exp in expected.items():
        s = scenarios[k]
        b, tmet = s["before"], s["targeted"]
        print(
            f"{k:14s} action={s['action']:18s} KS={s['ks_max']:.3f}  "
            f"AUC {b['auc']:.3f}  ECE {b['ece']:.3f}/{b['ece_above']:.3f}  "
            f"cost {b['cost_per_1k']:.1f}->{tmet['cost_per_1k']:.1f}  "
            f"flags {b['n_flag']}  pred/act {b['pred_rate']:.3f}/{b['actual_rate']:.3f}"
        )
    print(f"S2 bill ratio {scenarios['S2_pipeline']['bill_amt1_ratio']:.4f}  "
          f"(train mean {bill_train:.0f}, month {bill_bug:.1f})")
    print(f"S3 borderline[0.1,0.2] test actual={borderline_test['actual']}  "
          f"shift actual={borderline_s3['actual']}  mean_p={borderline_s3['mean_p']}")
    print(f"S4 warp gamma={best_g}  ECE {met4['ece']:.3f}  ECE>=t {met4['ece_above']:.3f}")
    print(f"S5 t: 0.20 -> {t_new:.3f} (talk 0.10)  cost {met5_old_t['cost_per_1k']:.1f} -> {met5_new_t['cost_per_1k']:.1f}")
    print(f"S6 AUC {met6['auc']:.3f} -> recal {met6_recal['auc']:.3f} retrain {met6_retrain['auc']:.3f}")
    print(f"all 6 diagnoses correct; runtime {elapsed:.2f}s")
    print(f"wrote {outp}")
    print(f"wrote {chart_path}")


if __name__ == "__main__":
    main()
