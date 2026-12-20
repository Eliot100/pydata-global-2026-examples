#!/usr/bin/env python3
"""Level 2 — Hillstrom MineThatData email RCT, sequential two-group HDI+ROPE.

Talk: Eyal Kazin, "Don't Stop 'til You Get Enough — Precision Is the Goal"
(PyData Global 2026). Appendix D: Welch SE as a 95% HDI surrogate for μ1−μ2.

Real data: Kevin Hillstrom MineThatData email RCT, 64,000 customers, cached at
/workspace/pydata-hackathon/data/row09_hillstrom_rct.csv.

The talk's retrospective demo used a published two-group continuous study
(RTKR vs CTKR) whose raw data are not public. We do not fabricate it.

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/row09_hillstrom_rct.csv")

Z_STAR = float(norm.ppf(0.975))
CRED = 0.95
N_MIN_PER_GROUP = 30
N_SEEDS = 10
SEEDS = [26, 126, 260, 599, 804, 2026, 7, 13, 42, 99]
PLOT_SEED = 26

# Analyst ROPE choices (not in the data). Primary spend ROPE ±1 USD/customer:
# a round campaign-level threshold (~USD 21k on a 21k-person arm). ω = 0.8 ΔROPE
# follows the talk default. Sensitivity at ±0.50 and ±2.00.
ROPE_SPEND_PRIMARY = 1.00
ROPE_SPEND_SENS = (0.50, 1.00, 2.00)
ROPE_VISIT = 0.02  # ±2 percentage points
OMEGA_FRAC = 0.80

PAL = {
    "hdi_rope": "#c44e52",
    "pitg": "#4c78a8",
    "dpitg": "#2a9d8f",
    "nhst": "#e07a3d",
    "rope": "#c4a35a",
    "hdi": "#9b8ec4",
    "mean": "#1f4e79",
    "muted": "#6b7280",
    "accept": "#2a9d8f",
    "reject": "#c44e52",
    "inconc": "#9aa0a6",
}


def n_goal_two_group_continuous(s1: float, s2: float, omega: float, z: float = Z_STAR) -> float:
    """Appendix D Eq. 15: N per group ≈ 4 z^2 (σ1^2+σ2^2) / ω^2 (equal arms)."""
    return 4.0 * z * z * (s1 * s1 + s2 * s2) / (omega * omega)


def n_goal_two_group_binomial(p1: float, p2: float, omega: float, z: float = Z_STAR) -> float:
    """Appendix D Eq. 12: N per group ≈ 4 z^2 [θ1(1-θ1)+θ2(1-θ2)] / ω^2."""
    v = p1 * (1.0 - p1) + p2 * (1.0 - p2)
    return 4.0 * z * z * v / (omega * omega)


def welch_hdi(n1, mean1, var1, n2, mean2, var2, use_t: bool = True):
    """95% HDI surrogate for mean1-mean2 via Welch SE (Appendix D)."""
    n1 = np.asarray(n1, dtype=np.float64)
    n2 = np.asarray(n2, dtype=np.float64)
    diff = mean1 - mean2
    se = np.sqrt(var1 / n1 + var2 / n2)
    if use_t:
        u1 = (var1 / n1) ** 2 / np.maximum(n1 - 1.0, 1.0)
        u2 = (var2 / n2) ** 2 / np.maximum(n2 - 1.0, 1.0)
        df = (var1 / n1 + var2 / n2) ** 2 / np.maximum(u1 + u2, 1e-18)
        crit = student_t.ppf(0.975, df)
    else:
        crit = Z_STAR
        df = np.nan
    half = crit * se
    return diff, se, diff - half, diff + half, half * 2.0, df


def welch_p(n1, mean1, var1, n2, mean2, var2) -> float:
    n1 = float(n1)
    n2 = float(n2)
    se = np.sqrt(var1 / n1 + var2 / n2)
    if se == 0.0:
        return 1.0 if mean1 == mean2 else 0.0
    tstat = (mean1 - mean2) / se
    u1 = (var1 / n1) ** 2 / max(n1 - 1.0, 1.0)
    u2 = (var2 / n2) ** 2 / max(n2 - 1.0, 1.0)
    df = (var1 / n1 + var2 / n2) ** 2 / max(u1 + u2, 1e-18)
    return float(2.0 * student_t.sf(abs(tstat), df))


def decide(lo: float, hi: float, rope_lo: float, rope_hi: float) -> str:
    if lo >= rope_lo and hi <= rope_hi:
        return "accept"
    if hi < rope_lo or lo > rope_hi:
        return "reject"
    return "inconclusive"


class Welford:
    __slots__ = ("n", "mean", "m2")

    def __init__(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def add(self, x: float) -> None:
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    @property
    def var(self) -> float:
        return self.m2 / (self.n - 1) if self.n > 1 else np.nan


def sequential_two_group(
    y: np.ndarray,
    treat: np.ndarray,
    rope: float,
    omega: float,
    record_every: int = 25,
    record_all_for_plot: bool = False,
) -> dict:
    """Replay one random arrival order. treat=True is group 1 (e.g. Mens E-Mail)."""
    rope_lo, rope_hi = -abs(rope), abs(rope)
    g1, g0 = Welford(), Welford()
    stops = {
        "hdi_rope": None,
        "pitg": None,
        "dpitg": None,
        "nhst": None,
    }
    trail_n = []
    trail_n1 = []
    trail_n0 = []
    trail_diff = []
    trail_lo = []
    trail_hi = []
    trail_width = []
    trail_p = []

    n_total = y.size
    last_pack = None
    for i in range(n_total):
        if treat[i]:
            g1.add(float(y[i]))
        else:
            g0.add(float(y[i]))
        n1, n0 = g1.n, g0.n
        if n1 < 2 or n0 < 2 or not np.isfinite(g1.var) or not np.isfinite(g0.var):
            continue
        if g1.var == 0.0 and g0.var == 0.0:
            continue
        # Sequential looks use the normal HDI surrogate (Appendix D, N ≳ 30).
        # Retrospective full-n metrics keep the Student-t critical value.
        diff = g1.mean - g0.mean
        se = math.sqrt(g1.var / n1 + g0.var / n0)
        half = Z_STAR * se
        lo, hi, width = diff - half, diff + half, 2.0 * half
        zstat = abs(diff / se) if se > 0.0 else 0.0
        pval = math.erfc(zstat / math.sqrt(2.0))  # two-sided normal p
        ready = n1 >= N_MIN_PER_GROUP and n0 >= N_MIN_PER_GROUP
        verdict = decide(lo, hi, rope_lo, rope_hi)
        prec = width <= omega
        pack = {
            "n_total": i + 1,
            "n1": n1,
            "n0": n0,
            "diff": float(diff),
            "se": float(se),
            "hdi": [float(lo), float(hi)],
            "width": float(width),
            "pval": float(pval),
            "verdict": verdict,
            "precision_met": bool(prec),
        }
        last_pack = pack
        if record_all_for_plot or ((i + 1) % record_every == 0) or i == n_total - 1:
            trail_n.append(i + 1)
            trail_n1.append(n1)
            trail_n0.append(n0)
            trail_diff.append(float(diff))
            trail_lo.append(float(lo))
            trail_hi.append(float(hi))
            trail_width.append(float(width))
            trail_p.append(float(pval))

        if ready:
            if stops["hdi_rope"] is None and verdict != "inconclusive":
                stops["hdi_rope"] = dict(pack)
            if stops["pitg"] is None and prec:
                stops["pitg"] = dict(pack)
            if stops["dpitg"] is None and prec and verdict != "inconclusive":
                stops["dpitg"] = dict(pack)
            if stops["nhst"] is None and pval < 0.05:
                nh = dict(pack)
                nh["verdict"] = "reject"  # NHST can only reject H0: Δ = 0
                stops["nhst"] = nh

        if (
            stops["hdi_rope"] is not None
            and stops["pitg"] is not None
            and stops["dpitg"] is not None
            and stops["nhst"] is not None
            and not record_all_for_plot
        ):
            # Still need the full-n retrospective, so we cannot break early.
            # Cheap enough to finish the pass.
            pass

    def finalize(name: str) -> dict:
        if stops[name] is not None:
            return stops[name]
        if last_pack is None:
            return {
                "n_total": n_total,
                "n1": g1.n,
                "n0": g0.n,
                "verdict": "inconclusive",
                "precision_met": False,
                "hit_nmax": True,
            }
        pack = dict(last_pack)
        pack["hit_nmax"] = True
        if name == "nhst":
            pack["verdict"] = "reject" if pack["pval"] < 0.05 else "inconclusive"
        elif name == "pitg":
            pack["verdict"] = pack["verdict"] if pack["precision_met"] else "inconclusive"
        elif name == "dpitg":
            if not (pack["precision_met"] and pack["verdict"] != "inconclusive"):
                pack["verdict"] = "inconclusive"
        elif name == "hdi_rope":
            if pack["n1"] < N_MIN_PER_GROUP or pack["n0"] < N_MIN_PER_GROUP:
                pack["verdict"] = "inconclusive"
        return pack

    return {
        "stops": {k: finalize(k) for k in stops},
        "full": last_pack,
        "trail": {
            "n_total": trail_n,
            "n1": trail_n1,
            "n0": trail_n0,
            "diff": trail_diff,
            "lo": trail_lo,
            "hi": trail_hi,
            "width": trail_width,
            "pval": trail_p,
        },
        "final_n1": g1.n,
        "final_n0": g0.n,
        "final_mean1": g1.mean,
        "final_mean0": g0.mean,
        "final_var1": g1.var,
        "final_var0": g0.var,
    }


def bootstrap_diff_ci(y1: np.ndarray, y0: np.ndarray, rng: np.random.Generator, b: int = 800):
    """Percentile interval for mean difference (robustness to zero-inflation)."""
    n1, n0 = y1.size, y0.size
    d = np.empty(b, dtype=np.float64)
    for i in range(b):
        d[i] = y1[rng.integers(0, n1, n1)].mean() - y0[rng.integers(0, n0, n0)].mean()
    lo, hi = np.quantile(d, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


def load_arms(df: pd.DataFrame):
    mens = df["segment"].to_numpy() == "Mens E-Mail"
    ctrl = df["segment"].to_numpy() == "No E-Mail"
    spend = df["spend"].to_numpy(dtype=np.float64)
    visit = df["visit"].to_numpy(dtype=np.float64)
    return {
        "spend_m": spend[mens],
        "spend_c": spend[ctrl],
        "visit_m": visit[mens],
        "visit_c": visit[ctrl],
        "n_m": int(mens.sum()),
        "n_c": int(ctrl.sum()),
        "n_w": int((df["segment"] == "Womens E-Mail").sum()),
        "n_all": int(len(df)),
    }


def retrospective(y1: np.ndarray, y0: np.ndarray, ropes: tuple[float, ...], rng) -> dict:
    n1, n0 = y1.size, y0.size
    m1, m0 = float(y1.mean()), float(y0.mean())
    v1, v0 = float(y1.var(ddof=1)), float(y0.var(ddof=1))
    s1, s0 = float(np.sqrt(v1)), float(np.sqrt(v0))
    diff_t, se_t, lo_t, hi_t, w_t, df = welch_hdi(n1, m1, v1, n0, m0, v0, use_t=True)
    diff_z, se_z, lo_z, hi_z, w_z, _ = welch_hdi(n1, m1, v1, n0, m0, v0, use_t=False)
    pval = welch_p(n1, m1, v1, n0, m0, v0)
    boot_mean, boot_lo, boot_hi = bootstrap_diff_ci(y1, y0, rng, b=600)
    zero_frac = float(((y1 == 0).mean() * n1 + (y0 == 0).mean() * n0) / (n1 + n0))
    rope_table = {}
    for r in ropes:
        omega = OMEGA_FRAC * (2.0 * r)
        ngoal = n_goal_two_group_continuous(s1, s0, omega)
        rope_table[f"pm_{r:.2f}"] = {
            "rope": [-r, r],
            "omega": float(omega),
            "n_goal_per_group": float(ngoal),
            "n_goal_total": float(2.0 * ngoal),
            "precision_met_t": bool(w_t <= omega),
            "precision_met_z": bool(w_z <= omega),
            "verdict_t": decide(lo_t, hi_t, -r, r),
            "verdict_z": decide(lo_z, hi_z, -r, r),
            "verdict_boot": decide(boot_lo, boot_hi, -r, r),
            "budget_covers_ngoal": bool(min(n1, n0) >= ngoal),
        }
    return {
        "n1": int(n1),
        "n0": int(n0),
        "mean1": m1,
        "mean0": m0,
        "diff": float(diff_t),
        "std1": s1,
        "std0": s0,
        "zero_frac_combined": zero_frac,
        "positive_frac1": float((y1 > 0).mean()),
        "positive_frac0": float((y0 > 0).mean()),
        "welch_t": {
            "se": float(se_t),
            "hdi": [float(lo_t), float(hi_t)],
            "width": float(w_t),
            "df": float(df),
            "pval": float(pval),
        },
        "welch_z": {
            "se": float(se_z),
            "hdi": [float(lo_z), float(hi_z)],
            "width": float(w_z),
        },
        "bootstrap_percentile": {
            "mean": boot_mean,
            "ci": [boot_lo, boot_hi],
            "width": float(boot_hi - boot_lo),
            "b": 600,
        },
        "ropes": rope_table,
    }


def run_seed_battery(y1, y0, rope, omega, seeds, plot_seed=None) -> dict:
    y = np.concatenate([y1, y0])
    treat = np.concatenate([np.ones(y1.size, dtype=bool), np.zeros(y0.size, dtype=bool)])
    rows = []
    plot_run = None
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(y.size)
        rec_all = seed == plot_seed
        run = sequential_two_group(
            y[perm],
            treat[perm],
            rope=rope,
            omega=omega,
            record_every=40,
            record_all_for_plot=rec_all,
        )
        if rec_all:
            plot_run = run
        rec = {"seed": int(seed)}
        for name in ("hdi_rope", "pitg", "dpitg", "nhst"):
            st = run["stops"][name]
            rec[f"{name}_n"] = int(st.get("n_total", y.size))
            rec[f"{name}_n1"] = int(st.get("n1", -1))
            rec[f"{name}_n0"] = int(st.get("n0", -1))
            rec[f"{name}_verdict"] = st.get("verdict", "inconclusive")
            rec[f"{name}_diff"] = st.get("diff")
            rec[f"{name}_width"] = st.get("width")
            rec[f"{name}_pval"] = st.get("pval")
        rows.append(rec)

    def summarize(name: str) -> dict:
        ns = np.array([r[f"{name}_n"] for r in rows], dtype=float)
        verd = [r[f"{name}_verdict"] for r in rows]
        return {
            "median_n": float(np.median(ns)),
            "mean_n": float(ns.mean()),
            "min_n": float(ns.min()),
            "max_n": float(ns.max()),
            "accept_rate": verd.count("accept") / len(verd),
            "reject_rate": verd.count("reject") / len(verd),
            "inconclusive_rate": verd.count("inconclusive") / len(verd),
            "verdicts": verd,
            "n_stops": [int(x) for x in ns],
        }

    return {
        "per_seed": rows,
        "by_rule": {k: summarize(k) for k in ("hdi_rope", "pitg", "dpitg", "nhst")},
        "plot_run": plot_run,
    }


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if np.isfinite(v) else None
    if isinstance(x, (np.integer, int)):
        return int(x)
    if x is None:
        return None
    return x


def downsample_trail(trail: dict, max_points: int = 500) -> dict:
    n = len(trail["n_total"])
    if n <= max_points:
        idx = np.arange(n)
    else:
        # denser early, then even spacing (early peeking is the interesting region)
        n_early = min(n, max(80, max_points // 3))
        rest = np.linspace(n_early, n - 1, max_points - n_early).astype(int)
        idx = np.unique(np.concatenate([np.arange(n_early), rest]))
    out = {}
    for k, vals in trail.items():
        sl = [vals[i] for i in idx]
        out[k] = [int(v) if isinstance(v, (int, np.integer)) else float(v) for v in sl]
    return out


def make_chart(level1: dict, level2: dict, path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "figure.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.6), dpi=160)
    fig.suptitle(
        "Precision is the Goal: stop on HDI width, then decide with HDI+ROPE",
        fontweight="bold",
        y=0.995,
    )

    # ----- A: illustrative fair-coin sequence -----
    ax = axes[0, 0]
    seq = level1["plot"]["sequence"]
    n = np.asarray(seq["n"])
    mu = np.asarray(seq["mu"])
    lo = np.asarray(seq["lo"])
    hi = np.asarray(seq["hi"])
    ax.axhspan(0.45, 0.55, color=PAL["rope"], alpha=0.28, zorder=0, label="ROPE [0.45, 0.55]")
    ax.fill_between(n, lo, hi, color=PAL["hdi"], alpha=0.35, zorder=1, label="95% HDI")
    ax.plot(n, mu, color=PAL["mean"], lw=1.3, zorder=2, label="posterior mean")
    ax.axhline(0.5, color=PAL["muted"], ls=":", lw=0.9, zorder=1)
    stops = level1["plot"]["stops"]
    stop_style = [
        ("hdi_rope", "HDI+ROPE", PAL["hdi_rope"], "--"),
        ("pitg", "PitG", PAL["pitg"], "-."),
        ("dpitg", "DPitG", PAL["dpitg"], "-"),
    ]
    ax.set_xlim(0, 1250)
    ax.set_ylim(0.30, 0.86)
    for key, lab, col, ls in stop_style:
        st = stops[key]
        ax.axvline(st["n_stop"], color=col, ls=ls, lw=1.4, zorder=3)
        ax.scatter([st["n_stop"]], [st["mu"]], color=col, s=28, zorder=4,
                   edgecolors="white", linewidths=0.4)
    for i, (key, lab, col, ls) in enumerate(stop_style):
        st = stops[key]
        ax.text(
            0.98, 0.97 - i * 0.075,
            f"{lab}  n={st['n_stop']}  {st['verdict']}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            color=col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#e6e6e6", alpha=0.92),
        )
    ax.set_xlabel("tosses n")
    ax.set_ylabel("fair-coin rate θ")
    ax.set_title("A. Same fair-coin sequence, three stopping rules")
    ax.legend(loc="lower right", frameon=False, ncol=1)

    # ----- B: MC decision mix -----
    ax = axes[0, 1]
    methods = ["HDI+ROPE", "PitG", "DPitG", "NHST peek"]
    keys = ["hdi_rope", "pitg", "dpitg", "nhst_peek"]
    acc = [level1["monte_carlo"][k]["rates"]["accept"] * 100 for k in keys]
    rej = [level1["monte_carlo"][k]["rates"]["reject"] * 100 for k in keys]
    inc = [level1["monte_carlo"][k]["rates"]["inconclusive"] * 100 for k in keys]
    x = np.arange(len(methods))
    w = 0.62
    ax.bar(x, rej, w, color=PAL["reject"], label="reject (false + on a fair coin)")
    ax.bar(x, acc, w, bottom=rej, color=PAL["accept"], label="accept null (correct)")
    ax.bar(x, inc, w, bottom=np.array(rej) + np.array(acc), color=PAL["inconc"], label="inconclusive")
    for i in range(len(methods)):
        parts = [(rej[i], 0.0, "white"), (acc[i], rej[i], "white"),
                 (inc[i], rej[i] + acc[i], "white")]
        for h, bot, col in parts:
            if h >= 6.0:
                ax.text(x[i], bot + h / 2.0, f"{h:.1f}%", ha="center", va="center",
                        fontsize=8, color=col, fontweight="bold")
        if 2.0 <= rej[i] < 6.0:
            ax.text(x[i] + 0.40, rej[i] * 0.5, f"{rej[i]:.1f}%", ha="left", va="center",
                    fontsize=8, color=PAL["reject"], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 100)
    ax.set_ylabel("percent of 5,000 fair-coin sequences")
    ax.set_title("B. Fair coin: false positives vs inconclusiveness")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        frameon=False,
        handlelength=0.9,
        columnspacing=1.0,
    )

    # ----- C: cumulative reject -----
    ax = axes[1, 0]
    cum = level1["plot"]["cum"]
    cn = np.asarray(cum["n"])
    ax.plot(cn, np.asarray(cum["hdi_rope_reject"]) * 100, color=PAL["hdi_rope"], lw=2.0, label="HDI+ROPE reject")
    ax.plot(cn, np.asarray(cum["pitg_reject"]) * 100, color=PAL["pitg"], lw=2.0, label="PitG reject (0%)")
    ax.plot(cn, np.asarray(cum["dpitg_reject"]) * 100, color=PAL["dpitg"], lw=2.0, ls="--", label="DPitG reject (0%)")
    ax.plot(cn, np.asarray(cum["nhst_reject"]) * 100, color=PAL["nhst"], lw=2.0, label="NHST p<0.05 peek")
    ax.axhline(5.0, color=PAL["muted"], ls=":", lw=1.0, label="5% reference")
    ax.set_xlim(0, 1500)
    ax.set_ylim(-1, max(48, float(np.max(cum["nhst_reject"])) * 100 + 8))
    ax.set_xlabel("n (fair-coin tosses)")
    ax.set_ylabel("cumulative reject rate (%)")
    ax.set_title("C. Peeking NHST accumulates false alarms; PitG/DPitG stay at 0")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ext = level1["nhst_extended"]["reject_rate_at_n"]
    ax.text(
        0.98,
        0.06,
        f"NHST extended (M={level1['nhst_extended']['m']}): "
        f"{ext['1500']*100:.0f}% @1.5k  →  {ext['6000']*100:.0f}% @6k  →  {ext['12000']*100:.0f}% @12k",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=PAL["muted"],
    )

    # ----- D: Hillstrom sequential VISIT (clean two-group Bernoulli) -----
    ax = axes[1, 1]
    trail = level2["plot"]["visit_trail"]
    tn = np.asarray(trail["n_total"], dtype=float)
    td = np.asarray(trail["diff"]) * 100.0
    tlo = np.asarray(trail["lo"]) * 100.0
    thi = np.asarray(trail["hi"]) * 100.0
    rope_pp = abs(level2["visit"]["retrospective"]["rope"][1]) * 100.0
    ax.axhspan(-rope_pp, rope_pp, color=PAL["rope"], alpha=0.30, zorder=0,
               label=f"ROPE ±{rope_pp:.0f} pp")
    ax.fill_between(tn, tlo, thi, color=PAL["hdi"], alpha=0.35, zorder=1, label="Welch 95% HDI")
    ax.plot(tn, td, color=PAL["mean"], lw=1.3, zorder=2, label="visit-rate difference")
    ax.axhline(0.0, color=PAL["muted"], ls=":", lw=0.9)
    d_stops = level2["plot"]["visit_stops"]
    n_pitg = d_stops["pitg"]["n_total"]
    n_dp = d_stops["dpitg"]["n_total"]
    merged_dp = abs(n_pitg - n_dp) <= 5
    vis_style = [
        ("nhst", "NHST", PAL["nhst"], ":"),
        ("hdi_rope", "HDI+ROPE", PAL["hdi_rope"], "--"),
        ("pitg", "PitG" + (" = DPitG" if merged_dp else ""), PAL["pitg"], "-."),
    ]
    if not merged_dp:
        vis_style.append(("dpitg", "DPitG", PAL["dpitg"], "-"))
    for key, lab, col, ls in vis_style:
        ax.axvline(d_stops[key]["n_total"], color=col, ls=ls, lw=1.4, zorder=3)
    ax.set_ylim(-7.0, 22.0)
    ax.set_xscale("log")
    ax.set_xlim(80, 18000)
    ax.set_xticks([100, 300, 1000, 3000, 10000])
    ax.set_xticklabels(["100", "300", "1,000", "3,000", "10,000"])
    for i, (key, lab, col, ls) in enumerate(vis_style):
        st = d_stops[key]
        ax.text(
            0.98, 0.97 - i * 0.075,
            f"{lab}  n={st['n_total']}  {st['verdict']}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            color=col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#e6e6e6", alpha=0.92),
        )
    ax.set_xlabel("customers observed (Mens E-Mail vs No E-Mail, random order)")
    ax.set_ylabel("visit-rate difference (percentage points)")
    ax.set_title("D. Hillstrom RCT sequential visit (one permutation, seed 26)")
    ax.legend(loc="lower right", frameon=False, fontsize=8)

    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.97), w_pad=2.6, h_pad=2.6)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.32)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    df = pd.read_csv(DATA)
    assert len(df) == 64_000, len(df)
    arms = load_arms(df)

    rng = np.random.default_rng(26)
    spend_ret = retrospective(arms["spend_m"], arms["spend_c"], ROPE_SPEND_SENS, rng)

    # Visit retrospective (single ROPE ±2pp)
    v1, v0 = arms["visit_m"], arms["visit_c"]
    p1, p0 = float(v1.mean()), float(v0.mean())
    visit_omega = OMEGA_FRAC * (2.0 * ROPE_VISIT)
    n1, n0 = v1.size, v0.size
    # Bernoulli sample variance
    vv1, vv0 = float(v1.var(ddof=1)), float(v0.var(ddof=1))
    vd, vse, vlo, vhi, vw, vdf = welch_hdi(n1, p1, vv1, n0, p0, vv0, use_t=True)
    visit_ngoal = n_goal_two_group_binomial(p1, p0, visit_omega)
    visit_ret = {
        "n1": int(n1),
        "n0": int(n0),
        "mean1": p1,
        "mean0": p0,
        "diff": float(vd),
        "welch_t": {"se": float(vse), "hdi": [float(vlo), float(vhi)], "width": float(vw), "df": float(vdf),
                    "pval": welch_p(n1, p1, vv1, n0, p0, vv0)},
        "rope": [-ROPE_VISIT, ROPE_VISIT],
        "omega": float(visit_omega),
        "n_goal_per_group": float(visit_ngoal),
        "precision_met": bool(vw <= visit_omega),
        "verdict": decide(vlo, vhi, -ROPE_VISIT, ROPE_VISIT),
    }

    rope_p = ROPE_SPEND_PRIMARY
    omega_p = OMEGA_FRAC * (2.0 * rope_p)
    spend_batt = run_seed_battery(
        arms["spend_m"], arms["spend_c"], rope=rope_p, omega=omega_p, seeds=SEEDS, plot_seed=PLOT_SEED
    )
    visit_batt = run_seed_battery(
        arms["visit_m"], arms["visit_c"], rope=ROPE_VISIT, omega=visit_omega, seeds=SEEDS, plot_seed=PLOT_SEED
    )

    # Sensitivity sequential on spend: 3 seeds × 3 ROPEs (cheap).
    sens_seq = {}
    for r in ROPE_SPEND_SENS:
        om = OMEGA_FRAC * (2.0 * r)
        batt = run_seed_battery(arms["spend_m"], arms["spend_c"], rope=r, omega=om, seeds=SEEDS[:5], plot_seed=None)
        sens_seq[f"pm_{r:.2f}"] = batt["by_rule"]

    runtime = time.perf_counter() - t0

    # Assertions: real data, planning formula, sequential battery ran.
    assert spend_ret["n1"] + spend_ret["n0"] == arms["n_m"] + arms["n_c"]
    assert spend_ret["diff"] > 0.3  # Mens email spend lift is well-known and positive
    assert visit_ret["diff"] > 0.05
    assert all(k in spend_batt["by_rule"] for k in ("hdi_rope", "pitg", "dpitg", "nhst"))
    ngoal_check = n_goal_two_group_continuous(spend_ret["std1"], spend_ret["std0"], omega_p)
    assert abs(ngoal_check - spend_ret["ropes"]["pm_1.00"]["n_goal_per_group"]) < 1e-9

    plot_stops = spend_batt["plot_run"]["stops"]
    level2 = {
        "talk": "Eyal Kazin — Don't Stop 'til You Get Enough — Precision Is the Goal",
        "level": 2,
        "dataset": {
            "name": "Hillstrom MineThatData email RCT",
            "path": str(DATA),
            "n": 64000,
            "arms": {
                "Mens E-Mail": arms["n_m"],
                "Womens E-Mail": arms["n_w"],
                "No E-Mail": arms["n_c"],
            },
            "comparison": "Mens E-Mail vs No E-Mail (two-group continuous + binary)",
            "note": (
                "Real open-source RCT. The talk's RTKR vs CTKR FGS study "
                "(means ~49.2 vs ~50.2, ROPE width 20, goal 18) is not public; not used."
            ),
        },
        "analyst_choices": {
            "spend_rope_primary_usd": rope_p,
            "spend_rope_sensitivity_usd": list(ROPE_SPEND_SENS),
            "visit_rope_pp": ROPE_VISIT,
            "omega_frac_of_rope_width": OMEGA_FRAC,
            "n_min_per_group": N_MIN_PER_GROUP,
            "hdi_surrogate": "Welch SE with Student-t critical value (Appendix D)",
            "justification_spend": (
                "ROPE of ±1 USD per customer is an analyst decision: a round "
                "campaign-level threshold (about USD 21k on a 21k-person arm). "
                "Email marginal cost is near zero, so a tighter ROPE is defensible; "
                "sensitivity at ±0.50 and ±2.00 is reported. ω_goal = 0.8 × ROPE width "
                "matches the talk default."
            ),
            "justification_visit": (
                "ROPE of ±2 percentage points on visit rate is a typical marketing "
                "minimum-interesting-difference for email; observed lift is ~7.6 pp."
            ),
        },
        "spend": {
            "primary_rope": rope_p,
            "primary_omega": omega_p,
            "retrospective": spend_ret,
            "sequential": {
                "n_seeds": N_SEEDS,
                "seeds": SEEDS,
                "by_rule": spend_batt["by_rule"],
                "per_seed": spend_batt["per_seed"],
            },
            "sensitivity_sequential_5_seeds": sens_seq,
        },
        "visit": {
            "retrospective": visit_ret,
            "sequential": {
                "n_seeds": N_SEEDS,
                "seeds": SEEDS,
                "by_rule": visit_batt["by_rule"],
            },
        },
        "plot": {
            "spend_trail": downsample_trail(spend_batt["plot_run"]["trail"], max_points=400),
            "spend_stops": plot_stops,
            "spend_full": spend_batt["plot_run"]["full"],
            "visit_trail": downsample_trail(visit_batt["plot_run"]["trail"], max_points=450),
            "visit_stops": visit_batt["plot_run"]["stops"],
            "visit_full": visit_batt["plot_run"]["full"],
        },
        "runtime_s": float(runtime),
        "robustness_note": (
            "Spend is 99% zeros with a heavy right tail (max 499). Welch/t HDI "
            "assumes approximate normality of the mean; the percentile bootstrap "
            "interval is reported as a check. Visit is a well-behaved Bernoulli two-group."
        ),
    }
    level2 = _jsonable(level2)
    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(level2, indent=2))

    l1_path = ART / "level1_summary.json"
    if not l1_path.exists():
        raise FileNotFoundError("Run level1_toy.py first so artifacts/level1_summary.json exists.")
    level1 = json.loads(l1_path.read_text())
    chart_path = ART / "row26_precision_is_the_goal.png"
    make_chart(level1, level2, chart_path)

    print("=== Level 2 Hillstrom RCT sequential two-group ===")
    print(
        f"Mens n={arms['n_m']} vs No E-Mail n={arms['n_c']}; "
        f"spend Δ={spend_ret['diff']:.3f} USD, visit Δ={visit_ret['diff']*100:.2f} pp"
    )
    wt = spend_ret["welch_t"]
    print(
        f"Spend 95% Welch-t HDI [{wt['hdi'][0]:.3f}, {wt['hdi'][1]:.3f}] "
        f"width={wt['width']:.3f}; bootstrap [{spend_ret['bootstrap_percentile']['ci'][0]:.3f}, "
        f"{spend_ret['bootstrap_percentile']['ci'][1]:.3f}]"
    )
    for r, rec in spend_ret["ropes"].items():
        print(
            f"  ROPE {rec['rope']}: ω={rec['omega']:.2f} Ngoal/group={rec['n_goal_per_group']:.0f} "
            f"verdict_t={rec['verdict_t']} prec={rec['precision_met_t']}"
        )
    print(f"Visit ROPE ±{ROPE_VISIT}: verdict={visit_ret['verdict']} Ngoal/group={visit_ret['n_goal_per_group']:.0f}")
    print("Spend sequential (10 permutations), primary ROPE ±1 USD:")
    for name, s in spend_batt["by_rule"].items():
        print(
            f"  {name:10s} reject={s['reject_rate']:.2f} accept={s['accept_rate']:.2f} "
            f"inconc={s['inconclusive_rate']:.2f}  n50={s['median_n']:.0f}"
        )
    print("Visit sequential (10 permutations), ROPE ±2 pp:")
    for name, s in visit_batt["by_rule"].items():
        print(
            f"  {name:10s} reject={s['reject_rate']:.2f} accept={s['accept_rate']:.2f} "
            f"inconc={s['inconclusive_rate']:.2f}  n50={s['median_n']:.0f}"
        )
    print(f"runtime={runtime:.2f}s")
    print(f"Wrote {out}")
    print(f"Wrote {chart_path}")


if __name__ == "__main__":
    main()
