#!/usr/bin/env python3
"""Level 2 — Hillstrom 3-arm RCT, LightGBM T-learner, fake-uplift diagnostics.

Talk: Avik Basu & Beata Luczywek, "What Your Uplift Curve Isn't Telling You"
(PyData Global 2026).

Kevin Hillstrom MineThatData 64,000-customer e-mail RCT (Mens / Womens / No E-Mail).
Fit a 3-arm T-learner on `visit`, report `spend`, bin holdout as mini-experiments,
draw cumulative incremental gain vs always-Mens / always-Womens / propensity, and
run a 200× treatment-label permutation test.

Run: OMP_NUM_THREADS=3 python level2_deep_dive.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "3")
os.environ.setdefault("LGB_NUM_THREADS", "3")

import matplotlib
matplotlib.use("Agg")
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
CACHE = Path("/workspace/pydata-hackathon/data/row09_hillstrom_rct.csv")
URLS = [
    "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
    "https://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
    "https://raw.githubusercontent.com/skalskip/pyuplift/master/datasets/data/hillstrom.csv",
]
CONTROL, MENS, WOMENS = 0, 1, 2
ARM_NAME = ("No E-Mail", "Mens E-Mail", "Womens E-Mail")
N_PERM, SEED, COST = 200, 42, 0.0
PREREG_K = 0.40
KS = np.linspace(0.05, 1.00, 20)
KS_PERM = np.linspace(0.10, 1.00, 10)
LGB = dict(
    n_estimators=35, num_leaves=10, min_child_samples=80, learning_rate=0.08,
    subsample=0.85, colsample_bytree=0.85, verbosity=-1, n_jobs=1, random_state=SEED,
)
PAL = {
    "uplift": "#1f7a6c", "prop": "#c44e52", "mens": "#1f4e79",
    "womens": "#b15928", "random": "#6b7280", "null": "#8aa0b3",
    "gold": "#c9a227", "muted": "#5c6570",
}
FEATS = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]


def load_hillstrom() -> pd.DataFrame:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    if CACHE.exists() and CACHE.stat().st_size > 100_000:
        print(f"cache hit {CACHE} ({CACHE.stat().st_size} bytes)")
        return pd.read_csv(CACHE)
    last_err = None
    for url in URLS:
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": "pydata-hackathon-row09/1.0"})
            r.raise_for_status()
            if len(r.content) < 100_000:
                raise ValueError(f"too small ({len(r.content)} bytes)")
            CACHE.write_bytes(r.content)
            print(f"downloaded {url} -> {CACHE} ({len(r.content)} bytes)")
            return pd.read_csv(CACHE)
        except Exception as exc:
            last_err = exc
            print(f"download failed {url}: {exc}")
    raise RuntimeError(f"could not fetch Hillstrom RCT; last error: {last_err}")


def design(df: pd.DataFrame) -> np.ndarray:
    X = pd.get_dummies(df[FEATS], columns=["zip_code", "channel"], drop_first=True)
    return X.astype(np.float32).to_numpy()


def encode_arm(seg: pd.Series) -> np.ndarray:
    m = {"No E-Mail": CONTROL, "Mens E-Mail": MENS, "Womens E-Mail": WOMENS}
    return seg.map(m).to_numpy(np.int8)


def fit_t(X, y, a, seed=SEED):
    params = dict(LGB, random_state=seed)
    models = []
    for arm in (CONTROL, MENS, WOMENS):
        m = lgb.LGBMRegressor(**params)
        sel = a == arm
        m.fit(X[sel], y[sel])
        models.append(m)
    return models


def predict_tau(models, X):
    mu = np.column_stack([m.predict(X) for m in models])
    tau = mu[:, 1:] - mu[:, [0]]
    best = tau.max(1)
    rec_forced = (1 + tau.argmax(1)).astype(np.int8)
    rec = np.where(best > COST, rec_forced, CONTROL).astype(np.int8)
    return tau, best, rec, rec_forced, mu


def ipw_value(y, a, pi, invp):
    return float(np.mean((a == pi) * invp * y))


def cig_curve(y, a, rec, score, invp, y0, ks):
    n = y.size
    order = np.argsort(-score, kind="mergesort")
    curve = np.empty(len(ks), dtype=np.float64)
    for i, k in enumerate(ks):
        m = int(round(k * n))
        pi = np.full(n, CONTROL, dtype=np.int8)
        if m > 0:
            take = order[:m]
            pi[take] = rec[take]
        curve[i] = ipw_value(y, a, pi, invp) - y0
    return curve


def decile_table(y, a, rec, score, n_bins=10):
    q = pd.qcut(score, n_bins, labels=False, duplicates="drop")
    n_q = int(q.max()) + 1
    pred, actual, n_rec, n_ctl = [], [], [], []
    for b in range(n_q):
        inb = q == b
        rec_m = inb & (a == rec)
        ctl_m = inb & (a == CONTROL)
        actual.append(float(y[rec_m].mean() - y[ctl_m].mean()) if rec_m.any() and ctl_m.any() else np.nan)
        pred.append(float(score[inb].mean()))
        n_rec.append(int(rec_m.sum()))
        n_ctl.append(int(ctl_m.sum()))
    return np.array(pred), np.array(actual), np.array(n_rec), np.array(n_ctl)


def ate(y, a, arm):
    return float(y[a == arm].mean() - y[a == CONTROL].mean())


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.55,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "text.color": "#1b1f24",
        "axes.labelcolor": "#1b1f24", "axes.edgecolor": "#1b1f24",
        "xtick.color": "#1b1f24", "ytick.color": "#1b1f24",
        "legend.frameon": True, "legend.edgecolor": "none",
        "legend.facecolor": "white", "legend.framealpha": 0.94,
    })


def _label_hline(ax, y, text, color):
    ax.axhline(y, color=color, lw=1.2, alpha=0.9, zorder=1)
    ax.text(
        0.02, y, text, transform=ax.get_yaxis_transform(), ha="left", va="bottom",
        fontsize=7.4, fontweight="bold", color=color, clip_on=True, zorder=6,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.92),
    )


def draw_figure(pred, actual, ks, cig_v, cig_s, prop_v, prop_s,
                ate_m_v, ate_w_v, ate_m_s, ate_w_s,
                null_peaks, obs_peak, p_emp, rho, k_star, runtime_s):
    style()
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.7))
    fig.suptitle(
        "What Your Uplift Curve Isn't Telling You   ·   Hillstrom 3-arm e-mail RCT",
        fontsize=14, fontweight="bold", y=0.985, color="#1b1f24",
    )

    ax = axes[0, 0]
    order = np.arange(len(actual))[::-1]
    actual_hi = actual[order]
    colors = plt.cm.GnBu(np.linspace(0.82, 0.32, len(actual_hi)))
    x = np.arange(1, len(actual_hi) + 1)
    ax.bar(x, actual_hi, color=colors, edgecolor="white", width=0.82, zorder=2)
    ax.axhline(0.0, color="#1b1f24", lw=0.9, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"D{len(x) - i}" for i in range(len(x))])
    ax.set_xlabel("predicted-uplift decile  (D10 = highest τ̂)", fontweight="bold")
    ax.set_ylabel("actual visit uplift   (mini-experiment)", fontweight="bold")
    mono = "monotone" if rho >= 0.7 else "not monotone"
    ax.set_title(
        f"A   Mini-experiments by decile   ·   Spearman ρ = {rho:.2f}  ({mono})",
        fontweight="bold", pad=8,
    )

    ax = axes[0, 1]
    pct = 100.0 * ks
    ax.plot(pct, cig_v, color=PAL["uplift"], lw=2.4, label="multi-arm T-learner", zorder=4)
    ax.plot(pct, prop_v, color=PAL["prop"], lw=2.0, ls="--", label="propensity (P(visit))", zorder=3)
    ax.plot(pct, ks * ate_m_v, color=PAL["random"], lw=1.5, ls=":", label="random targeting → Mens")
    _label_hline(ax, ate_m_v, f"always Mens  {ate_m_v:+.3f}", PAL["mens"])
    _label_hline(ax, ate_w_v, f"always Womens  {ate_w_v:+.3f}", PAL["womens"])
    ax.axvline(100 * PREREG_K, color=PAL["muted"], lw=1.0, ls="--", zorder=1)
    ax.text(100 * PREREG_K + 1.2, 0.012, "pre-reg 40%", fontsize=7.4,
            color=PAL["muted"], fontweight="bold")
    if k_star < 0.97:
        ax.axvline(100 * k_star, color=PAL["gold"], lw=1.2, ls="--", zorder=2)
        ax.scatter([100 * k_star], [cig_v.max()], color=PAL["gold"], s=42, zorder=5)
    ax.set_xlim(5, 100)
    ax.set_ylim(0, max(ate_m_v, float(cig_v.max()), float(prop_v.max())) * 1.14)
    ax.set_xlabel("% of holdout targeted, ranked by predicted uplift", fontweight="bold")
    ax.set_ylabel("cumulative incremental visit rate", fontweight="bold")
    ax.set_title(
        "B   Cumulative incremental gain (visit)   ·   CIG can hide a weak ranking",
        fontweight="bold", pad=8,
    )
    ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[1, 0]
    ax.plot(pct, cig_s, color=PAL["uplift"], lw=2.4, label="multi-arm T-learner", zorder=4)
    ax.plot(pct, prop_s, color=PAL["prop"], lw=2.0, ls="--", label="propensity (P(visit))", zorder=3)
    ax.plot(pct, ks * ate_m_s, color=PAL["random"], lw=1.5, ls=":", label="random targeting → Mens")
    _label_hline(ax, ate_m_s, f"always Mens   {ate_m_s:+.2f} $/cust", PAL["mens"])
    _label_hline(ax, ate_w_s, f"always Womens   {ate_w_s:+.2f} $/cust", PAL["womens"])
    ax.axvline(100 * PREREG_K, color=PAL["muted"], lw=1.0, ls="--", zorder=1)
    ax.set_xlim(5, 100)
    ax.set_ylim(min(0.0, float(np.min(cig_s)), float(np.min(prop_s))) - 0.05,
                max(ate_m_s, float(cig_s.max()), float(prop_s.max())) * 1.14)
    ax.set_xlabel("% of holdout targeted, ranked by predicted spend uplift", fontweight="bold")
    ax.set_ylabel("cumulative incremental spend  ($ / customer)", fontweight="bold")
    ax.set_title("C   Cumulative incremental gain (spend)", fontweight="bold", pad=8)
    ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[1, 1]
    lo, hi = float(np.min(null_peaks)), float(np.max(null_peaks))
    left = min(lo, obs_peak) - 0.003
    right = max(hi, obs_peak) + 0.006
    bins = np.linspace(left, right, 28)
    ax.hist(null_peaks, bins=bins, color=PAL["null"], edgecolor="white",
            linewidth=0.45, density=True, zorder=2, label="200 permutation peaks")
    p95 = float(np.quantile(null_peaks, 0.95))
    ax.axvline(p95, color=PAL["prop"], lw=1.5, ls="--", zorder=3,
               label=f"95th percentile of null  ({p95:+.4f})")
    ax.axvline(obs_peak, color=PAL["uplift"], lw=2.3, zorder=4,
               label=f"observed peak  ({obs_peak:+.4f})")
    ax.set_xlim(left, right)
    ax.set_xlabel("peak cumulative incremental visit gain", fontweight="bold")
    ax.set_ylabel("density", fontweight="bold")
    ax.set_title(
        f"D   200× treatment-label permutation   ·   p̂ = {p_emp:.3f}",
        fontweight="bold", pad=8,
    )
    ax.legend(fontsize=7.5, loc="upper left")

    fig.tight_layout(rect=(0.012, 0.050, 0.988, 0.948), w_pad=2.2, h_pad=2.4)
    fig.text(
        0.012, 0.012,
        "Hillstrom MineThatData 64,000-customer 3-arm RCT (No / Mens / Womens E-Mail)   ·   "
        "60/40 stratified holdout   ·   LightGBM T-learner on visit; spend T-learner in panel C   ·   "
        f"runtime {runtime_s:.1f}s   ·   Basu & Luczywek, PyData Global 2026",
        fontsize=7.4, color=PAL["muted"],
    )
    out = ART / "row09_uplift_diagnostics.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main():
    t0 = time.perf_counter()
    df = load_hillstrom()
    df = df.dropna(subset=["segment", "visit", "spend"]).copy()
    df["segment"] = df["segment"].astype(str)
    X = design(df)
    a = encode_arm(df["segment"])
    y_visit = df["visit"].to_numpy(np.float64)
    y_spend = df["spend"].to_numpy(np.float64)
    idx = np.arange(len(df))
    tr, ho = train_test_split(idx, test_size=0.4, random_state=SEED, stratify=a)
    Xtr, Xho = X[tr], X[ho]
    atr, aho = a[tr], a[ho]
    yv_tr, yv_ho = y_visit[tr], y_visit[ho]
    ys_tr, ys_ho = y_spend[tr], y_spend[ho]

    p_arm = np.array([(aho == k).mean() for k in (CONTROL, MENS, WOMENS)], dtype=np.float64)
    invp = 1.0 / p_arm[aho]
    y0_v = ipw_value(yv_ho, aho, np.full(len(ho), CONTROL, np.int8), invp)
    y0_s = ipw_value(ys_ho, aho, np.full(len(ho), CONTROL, np.int8), invp)

    models = fit_t(Xtr, yv_tr, atr)
    tau, best, rec, rec_forced, _ = predict_tau(models, Xho)

    prop = lgb.LGBMRegressor(**LGB)
    prop.fit(Xtr, yv_tr)
    prop_score = prop.predict(Xho)
    rec_prop = np.full(len(ho), MENS, dtype=np.int8)

    models_s = fit_t(Xtr, ys_tr, atr)
    _, best_s, _, rec_s, _ = predict_tau(models_s, Xho)

    cig_v = cig_curve(yv_ho, aho, rec_forced, best, invp, y0_v, KS)
    cig_s = cig_curve(ys_ho, aho, rec_s, best_s, invp, y0_s, KS)
    prop_v = cig_curve(yv_ho, aho, rec_prop, prop_score, invp, y0_v, KS)
    prop_s = cig_curve(ys_ho, aho, rec_prop, prop_score, invp, y0_s, KS)

    k_star = float(KS[int(np.argmax(cig_v))])
    obs_peak = float(cig_v.max())
    ate_m_v, ate_w_v = ate(yv_ho, aho, MENS), ate(yv_ho, aho, WOMENS)
    ate_m_s, ate_w_s = ate(ys_ho, aho, MENS), ate(ys_ho, aho, WOMENS)

    pred_bin, actual_bin, n_rec, n_ctl = decile_table(yv_ho, aho, rec_forced, best)
    rho, rho_p = spearmanr(pred_bin, actual_bin, nan_policy="omit")
    rho, rho_p = float(rho), float(rho_p)

    print(f"holdout n={len(ho)}  ATE visit Mens={ate_m_v:+.4f} Womens={ate_w_v:+.4f}  "
          f"spend Mens={ate_m_s:+.3f} Womens={ate_w_s:+.3f}")
    print(f"T-learner peak CIG visit={obs_peak:+.4f} at top {100 * k_star:.0f}%   "
          f"CIG(100%)={cig_v[-1]:+.4f}   Spearman ρ={rho:.3f}")
    print(f"propensity peak CIG visit={float(prop_v.max()):+.4f}   running {N_PERM} permutations …")

    rng = np.random.default_rng(SEED + 7)
    null_peaks = np.empty(N_PERM, dtype=np.float64)
    for i in range(N_PERM):
        a_perm = rng.permutation(atr)
        m_perm = fit_t(Xtr, yv_tr, a_perm, seed=SEED + 1 + i)
        _, best_p, _, rec_p, _ = predict_tau(m_perm, Xho)
        curve = cig_curve(yv_ho, aho, rec_p, best_p, invp, y0_v, KS_PERM)
        null_peaks[i] = float(curve.max())
        if (i + 1) % 50 == 0:
            print(f"  permutation {i + 1}/{N_PERM}")

    p_emp = float((1 + np.sum(null_peaks >= obs_peak)) / (1 + N_PERM))
    runtime_s = time.perf_counter() - t0
    print(f"null mean={null_peaks.mean():+.4f}  p95={np.quantile(null_peaks, 0.95):+.4f}  "
          f"max={null_peaks.max():+.4f}  p̂={p_emp:.4f}  runtime={runtime_s:.1f}s")

    out_png = draw_figure(
        pred_bin, actual_bin, KS, cig_v, cig_s, prop_v, prop_s,
        ate_m_v, ate_w_v, ate_m_s, ate_w_s,
        null_peaks, obs_peak, p_emp, rho, k_star, runtime_s,
    )

    prereg_i = int(np.argmin(np.abs(KS - PREREG_K)))
    metrics = {
        "talk": "Avik Basu & Beata Luczywek — What Your Uplift Curve Isn't Telling You",
        "dataset": "Kevin Hillstrom MineThatData E-Mail Analytics 64,000-customer 3-arm RCT",
        "cache": str(CACHE),
        "n_rows": int(len(df)),
        "n_train": int(len(tr)),
        "n_holdout": int(len(ho)),
        "split": "60/40 stratified on segment",
        "outcome_modeled": "visit",
        "outcome_reported": ["visit", "spend"],
        "arms": list(ARM_NAME),
        "contact_cost_visit": COST,
        "holdout_ate": {
            "visit_mens": ate_m_v, "visit_womens": ate_w_v,
            "spend_mens": ate_m_s, "spend_womens": ate_w_s,
        },
        "decile_mini_experiment": {
            "n_bins": int(len(actual_bin)),
            "predicted_uplift_bin_mean": pred_bin.tolist(),
            "actual_visit_uplift": actual_bin.tolist(),
            "n_recommended": n_rec.tolist(),
            "n_control": n_ctl.tolist(),
            "spearman_rho": rho,
            "spearman_p": rho_p,
            "monotone_decreasing_high_to_low": bool(np.all(np.diff(actual_bin[::-1][np.isfinite(actual_bin[::-1])]) <= 1e-12)),
        },
        "cumulative_incremental_gain": {
            "k_grid": KS.tolist(),
            "tlearner_visit": cig_v.tolist(),
            "tlearner_spend": cig_s.tolist(),
            "propensity_visit": prop_v.tolist(),
            "propensity_spend": prop_s.tolist(),
            "peak_visit": obs_peak,
            "peak_visit_k": k_star,
            "peak_spend": float(cig_s.max()),
            "visit_at_100pct": float(cig_v[-1]),
            "spend_at_100pct": float(cig_s[-1]),
            "preregistered_k": PREREG_K,
            "visit_at_preregistered_k": float(cig_v[prereg_i]),
            "spend_at_preregistered_k": float(cig_s[prereg_i]),
            "propensity_peak_visit": float(prop_v.max()),
            "treating_everyone_drops_vs_peak": bool(cig_v[-1] < obs_peak),
            "tlearner_beats_always_mens_at_peak": bool(obs_peak > ate_m_v),
            "tlearner_beats_propensity_peak": bool(obs_peak > float(prop_v.max())),
        },
        "permutation_test": {
            "n_permutations": N_PERM,
            "statistic": "peak cumulative incremental visit gain",
            "observed_peak": obs_peak,
            "null_mean": float(null_peaks.mean()),
            "null_p95": float(np.quantile(null_peaks, 0.95)),
            "null_max": float(null_peaks.max()),
            "empirical_p_value": p_emp,
            "beats_chance": bool(p_emp < 0.05),
        },
        "runtime_seconds": runtime_s,
        "figure": str(out_png),
    }
    (ART / "level2_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Wrote {ART / 'level2_metrics.json'}")
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
