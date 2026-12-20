#!/usr/bin/env python3
"""Level 2 — GSS period–cohort college + volatile vocab RW2 vs RW2+OD.

Talk: Allen Downey, “Beyond Trend Lines — Bayesian Period–Cohort Models with PyMC”
(PyData Global 2026). Real NORC GSS microdata (Rdatasets GSSvocab.csv).

Run: OMP_NUM_THREADS=3 python level2_deep_dive.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import requests
from scipy.special import expit

URL = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/carData/GSSvocab.csv"
CACHE = Path("/workspace/pydata-hackathon/data/row06_gss_vocab.csv")
ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
SAMP = dict(draws=500, tune=500, chains=2, cores=2, target_accept=0.9,
            progressbar=False, random_seed=42, init="adapt_diag")
FUTURE = np.array([2018, 2020, 2022, 2024, 2026])
C_OBS, C_RW2, C_OD = "#5c6570", "#c44e52", "#1f7a6c"
C_PER, C_COH, C_NAT = "#5f3a8f", "#b15928", "#1f4e79"


def load_gss() -> pd.DataFrame:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    if CACHE.exists() and CACHE.stat().st_size > 10_000:
        print(f"cache hit {CACHE}")
        return pd.read_csv(CACHE)
    r = requests.get(URL, timeout=30, headers={"User-Agent": "pydata-hackathon-row06/1.0"})
    r.raise_for_status()
    CACHE.write_bytes(r.content)
    print(f"downloaded {URL} -> {CACHE} ({len(r.content)} bytes)")
    return pd.read_csv(CACHE)


def rw2(name: str, n: int, sigma, *, centered: bool = False):
    """Mean-centered RW2 with initial slope v0 (Downey)."""
    m = pm.math
    v0 = pm.Normal(f"{name}_v0", 0.0, 0.25)
    if centered:
        d = pm.Normal(f"{name}_d", 0.0, sigma, shape=n - 2)
    else:
        d = sigma * pm.Normal(f"{name}_z", 0.0, 1.0, shape=n - 2)
    v = v0 + m.concatenate([m.zeros(1), m.cumsum(d)])
    raw = m.concatenate([m.zeros(1), m.cumsum(v)])
    return pm.Deterministic(name, raw - m.mean(raw))


def nuts(model, initvals=None):
    kw = dict(SAMP)
    if initvals is not None:
        kw["initvals"] = initvals
    with model:
        try:
            return pm.sample(**kw)
        except Exception as exc:
            print(f"  cores=2 failed ({exc}); retrying cores=1")
            kw["cores"] = 1
            return pm.sample(**kw)


def max_rhat(idata) -> float:
    rh = az.rhat(idata)
    return float(np.nanmax([np.asarray(rh[v].values, float).max() for v in rh.data_vars]))


def n_div(idata) -> int:
    return int(np.asarray(idata.sample_stats.diverging).sum())


def flat(idata, name: str) -> np.ndarray:
    x = np.asarray(idata.posterior[name], float)
    return x.reshape(-1, *x.shape[2:])


def rw2_forecast(eta: np.ndarray, sigma: np.ndarray, h: int, seed: int) -> np.ndarray:
    """Advance an RW2 path h steps: v <- v + N(0, sigma), level <- level + v."""
    rng = np.random.default_rng(seed)
    s, last, v = eta.shape[0], eta[:, -1].copy(), eta[:, -1] - eta[:, -2]
    sig = np.broadcast_to(np.asarray(sigma, float).ravel(), (s,))
    fut = np.empty((s, h))
    for i in range(h):
        v = v + rng.normal(0.0, sig)
        last = last + v
        fut[:, i] = last
    return fut


def summarize_path(eta_obs: np.ndarray, eta_fut: np.ndarray):
    p = expit(np.c_[eta_obs, eta_fut])
    return p.mean(0), np.quantile(p, 0.03, 0), np.quantile(p, 0.97, 0)


def fit_wave_model(k, n, overdisp: bool):
    T = len(k)
    with pm.Model() as model:
        a = pm.Normal("a", 0.0, 1.0)
        if overdisp:
            s = pm.HalfNormal("s", 0.08)
            eta = pm.Deterministic("eta", a + rw2("per", T, s, centered=False))
            sod = pm.HalfNormal("sod", 0.25)
            eps = pm.ZeroSumNormal("eps", 1.0, shape=T)
            p = pm.math.invlogit(eta + sod * eps)
            initvals = {"s": 0.04, "sod": 0.12}
        else:
            s = pm.HalfNormal("s", 0.30)
            eta = pm.Deterministic("eta", a + rw2("per", T, s, centered=True))
            p = pm.math.invlogit(eta)
            initvals = {"s": 0.08}
        pm.Binomial("y", n=n, p=p, observed=k)
        idata = nuts(model, initvals=initvals)
    return idata


def main():
    raw = load_gss()
    n_rows = int(len(raw))
    h = len(FUTURE)

    # --- volatile series: high vocabulary (vocab >= 8) by survey year ---
    vv = raw.dropna(subset=["year", "vocab"]).copy()
    vv["hi"] = (vv["vocab"] >= 8).astype(int)
    vagg = vv.groupby("year").agg(n=("hi", "size"), k=("hi", "sum")).reset_index()
    v_years = vagg["year"].to_numpy(int)
    v_n, v_k = vagg["n"].to_numpy(int), vagg["k"].to_numpy(int)
    v_p = v_k / v_n
    years_ext = np.r_[v_years, FUTURE]
    print(f"vocab>=8 years={len(v_years)} n={int(v_n.sum())} last={v_p[-1]:.3f}")

    id_rw2 = fit_wave_model(v_k, v_n, overdisp=False)
    id_od = fit_wave_model(v_k, v_n, overdisp=True)
    eta2, eta_o = flat(id_rw2, "eta"), flat(id_od, "eta")
    s2, so = flat(id_rw2, "s").ravel(), flat(id_od, "s").ravel()
    fut2, futo = rw2_forecast(eta2, s2, h, 1), rw2_forecast(eta_o, so, h, 2)
    m2, lo2, hi2 = summarize_path(eta2, fut2)
    mo, loo, hio = summarize_path(eta_o, futo)
    slope2 = float((eta2[:, -1] - eta2[:, -2]).mean())
    slopeo = float((eta_o[:, -1] - eta_o[:, -2]).mean())
    w2, wo = float(hi2[-1] - lo2[-1]), float(hio[-1] - loo[-1])
    sod_mean = float(flat(id_od, "sod").mean())
    print(f"RW2  last_slope={slope2:+.3f}  fcst_width={100 * w2:.1f}pp  rhat={max_rhat(id_rw2):.3f}  div={n_div(id_rw2)}")
    print(f"RW2+OD last_slope={slopeo:+.3f} fcst_width={100 * wo:.1f}pp  rhat={max_rhat(id_od):.3f}  "
          f"div={n_div(id_od)} sod={sod_mean:.3f}")

    # --- college (educ >= 16), ages 25+ so degrees are mostly complete ---
    cc = raw.dropna(subset=["year", "age", "educ"]).copy()
    cc["birth"] = (cc["year"] - cc["age"]).astype(int)
    cc = cc[(cc["birth"] >= 1900) & (cc["birth"] <= 1991) & (cc["age"] >= 25)].copy()
    cc["cohort"] = 1900 + ((cc["birth"] - 1900) // 3) * 3
    cc["college"] = (cc["educ"] >= 16).astype(int)
    cells = (cc.groupby(["year", "cohort"], as_index=False)
               .agg(n=("college", "size"), k=("college", "sum")))
    cells = cells[cells["n"] >= 8].copy()
    years = np.sort(cells["year"].unique())
    cohorts = np.sort(cells["cohort"].unique())
    y2i = {int(y): i for i, y in enumerate(years)}
    c2i = {int(c): i for i, c in enumerate(cohorts)}
    ti = cells["year"].map(y2i).to_numpy(int)
    ci = cells["cohort"].map(c2i).to_numpy(int)
    n_cell, k_cell = cells["n"].to_numpy(int), cells["k"].to_numpy(int)
    nT, nC = len(years), len(cohorts)
    print(f"college cells={len(cells)} years={nT} cohorts={nC} ({cohorts[0]}-{cohorts[-1]}) n={int(n_cell.sum())}")

    with pm.Model() as pc:
        a = pm.Normal("a", 0.0, 1.0)
        sc = pm.HalfNormal("sc", 0.15)
        st = pm.HalfNormal("st", 0.12)
        coh = rw2("coh", nC, sc, centered=False)
        per = rw2("per", nT, st, centered=False)
        pm.Binomial("y", n=n_cell, p=pm.math.invlogit(a + coh[ci] + per[ti]), observed=k_cell)
        id_pc = nuts(pc, initvals={"sc": 0.08, "st": 0.05})

    rh_pc = max_rhat(id_pc)
    print(f"period-cohort max R-hat={rh_pc:.4f} divergences={n_div(id_pc)}")
    a_s = flat(id_pc, "a").ravel()
    coh_s, per_s = flat(id_pc, "coh"), flat(id_pc, "per")
    p_s = expit(a_s[:, None, None] + coh_s[:, :, None] + per_s[:, None, :])  # S, nC, nT

    w = np.zeros((nT, nC))
    for t, c, nn in zip(ti, ci, n_cell):
        w[t, c] += nn
    rs = w.sum(1, keepdims=True)
    w = np.divide(w, rs, out=np.zeros_like(w), where=rs > 0)
    nat = np.einsum("sct,tc->st", p_s, w)
    w_pool = w.sum(0)
    w_pool = w_pool / max(w_pool.sum(), 1e-12)
    std_period = np.einsum("sct,c->st", p_s, w_pool)
    std_cohort = p_s.mean(axis=2)

    yagg = cc.groupby("year").agg(n=("college", "size"), k=("college", "sum"))
    obs_year = yagg.index.to_numpy(int)
    obs_p = (yagg["k"] / yagg["n"]).to_numpy(float)

    i0, i1 = 0, nT - 1
    m00 = np.einsum("sc,c->s", p_s[:, :, i0], w[i0])
    m01 = np.einsum("sc,c->s", p_s[:, :, i1], w[i0])
    m10 = np.einsum("sc,c->s", p_s[:, :, i0], w[i1])
    m11 = np.einsum("sc,c->s", p_s[:, :, i1], w[i1])
    d_tot, d_per = m11 - m00, 0.5 * ((m01 - m00) + (m11 - m10))
    d_coh = 0.5 * ((m10 - m00) + (m11 - m01))
    tot_pp, per_pp, coh_pp = 100 * float(d_tot.mean()), 100 * float(d_per.mean()), 100 * float(d_coh.mean())
    per_share, coh_share = float(np.median(d_per / d_tot)), float(np.median(d_coh / d_tot))

    eta_mean = a_s.mean() + coh_s.mean(0)[:, None] + per_s.mean(0)[None, :]
    max_cross = float(np.ptp(np.diff(eta_mean, axis=0), axis=1).max())
    parallel = bool(max_cross < 1e-8)
    print(f"Δ college {tot_pp:+.1f} pp  period {per_pp:+.1f} ({100 * per_share:.0f}%)  "
          f"cohort {coh_pp:+.1f} ({100 * coh_share:.0f}%)  parallel={parallel}")

    p78 = float(obs_p[obs_year == 1978][0])
    p16 = float(obs_p[obs_year == 2016][0])
    metrics = {
        "source_url": URL, "cache": str(CACHE), "n_rows": n_rows,
        "n_valid_vocab": int(len(vv)), "n_valid_college": int(len(cc)),
        "years": [int(y) for y in years], "n_cohorts": int(nC),
        "cohort_span": [int(cohorts[0]), int(cohorts[-1])], "cohort_width_years": 3,
        "sample": {**{k: v for k, v in SAMP.items() if k != "init"}, "init": "adapt_diag"},
        "vocab_volatile": {
            "threshold": "vocab >= 8", "n": int(v_n.sum()),
            "p_by_year": {int(y): float(p) for y, p in zip(v_years, v_p)},
            "rw2": {
                "max_rhat": max_rhat(id_rw2), "divergences": n_div(id_rw2),
                "last_slope_logit": slope2, "forecast_mean": float(m2[-1]),
                "forecast_width_94": w2, "fitted_last": float(m2[len(v_k) - 1]),
                "sigma_rw": float(s2.mean()),
            },
            "rw2_od": {
                "max_rhat": max_rhat(id_od), "divergences": n_div(id_od),
                "last_slope_logit": slopeo, "forecast_mean": float(mo[-1]),
                "forecast_width_94": wo, "fitted_last": float(mo[len(v_k) - 1]),
                "sigma_od": sod_mean, "sigma_rw": float(so.mean()),
            },
            "od_narrows_forecast": bool(wo < w2),
            "od_damps_last_slope": bool(abs(slopeo) < abs(slope2)),
        },
        "college": {
            "age_min": 25, "p_1978": p78, "p_2016": p16,
            "observed_delta_pp": float(100 * (p16 - p78)),
            "modeled_delta_pp": tot_pp, "period_pp": per_pp, "cohort_pp": coh_pp,
            "period_share": per_share, "cohort_share": coh_share,
            "max_rhat": rh_pc, "divergences": n_div(id_pc),
            "rhat_ok": bool(rh_pc < 1.05),
            "parallel_logit_trajectories": parallel, "max_logit_nonparallel": max_cross,
        },
    }
    (ART / "level2_metrics.json").write_text(json.dumps(metrics, indent=2))

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.labelsize": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#d5dbe3",
        "grid.linewidth": 0.5, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "text.color": "#1b1f24", "axes.labelcolor": "#1b1f24",
    })
    fig, axes = plt.subplots(2, 3, figsize=(14.6, 8.8), dpi=180)
    fig.suptitle("Beyond Trend Lines  ·  Bayesian Period–Cohort Models with PyMC",
                 fontsize=14, fontweight="bold", y=0.985, color="#1b1f24")

    def forecast_panel(ax, mean, lo, hi, color, title, width, slope, note):
        n_obs = len(v_years)
        ax.axvspan(2016.4, 2027.2, color="#eef1f4", lw=0, zorder=0)
        ax.fill_between(years_ext[:n_obs], 100 * lo[:n_obs], 100 * hi[:n_obs],
                        color=color, alpha=0.20, lw=0)
        ax.fill_between(years_ext[n_obs - 1:], 100 * lo[n_obs - 1:], 100 * hi[n_obs - 1:],
                        color=color, alpha=0.32, lw=0)
        ax.plot(years_ext, 100 * mean, color=color, lw=2.15, zorder=3)
        ax.scatter(v_years, 100 * v_p, s=20, color=C_OBS, zorder=4)
        ax.axvline(2016.4, color="#98a2ae", lw=0.8, ls="--")
        ax.set_xlim(1976.5, 2027.4)
        ax.set_ylim(0, 55)
        ax.set_xlabel("Survey year")
        ax.set_ylabel("Percent vocab ≥ 8")
        ax.set_title(title, fontweight="bold", loc="left", pad=8)
        ax.text(2017.0, 51.5, "forecast", fontsize=8, color="#5c6570", fontweight="bold")
        ax.text(0.03, 0.07, note, transform=ax.transAxes, fontsize=8, color="#1b1f24",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#d5dbe3"))

    forecast_panel(
        axes[0, 0], m2, lo2, hi2, C_RW2,
        "A  RW2  ·  high vocab, wide forecast", w2, slope2,
        f"last slope {slope2:+.3f} logit/wave\n94% width @ 2026  {100 * w2:.1f} pp",
    )
    forecast_panel(
        axes[0, 1], mo, loo, hio, C_OD,
        "B  RW2 + overdispersion  ·  calmer", wo, slopeo,
        f"last slope {slopeo:+.3f} logit/wave\n94% width @ 2026  {100 * wo:.1f} pp"
        f"\nσ_od = {sod_mean:.2f}  (year shocks)",
    )

    ax = axes[0, 2]
    nat_m, nat_lo, nat_hi = nat.mean(0), np.quantile(nat, 0.03, 0), np.quantile(nat, 0.97, 0)
    sp_m = std_period.mean(0)
    sp_lo, sp_hi = np.quantile(std_period, 0.03, 0), np.quantile(std_period, 0.97, 0)
    ax.fill_between(years, 100 * nat_lo, 100 * nat_hi, color=C_NAT, alpha=0.15, lw=0)
    ax.plot(years, 100 * nat_m, color=C_NAT, lw=2.2, label="National (mix changes)")
    ax.fill_between(years, 100 * sp_lo, 100 * sp_hi, color=C_PER, alpha=0.12, lw=0)
    ax.plot(years, 100 * sp_m, color=C_PER, lw=2.0, ls="--", label="Period, mix held fixed")
    ax.scatter(obs_year, 100 * obs_p, s=20, color=C_OBS, zorder=4, label="GSS % college, age 25+")
    ax.set_xlim(1976.5, 2017.5)
    ax.set_ylim(8, 48)
    ax.set_xlabel("Survey year")
    ax.set_ylabel("Percent college (educ ≥ 16)")
    ax.set_title("C  College  ·  period vs generational mix", fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="none",
              fontsize=7.5, loc="upper left")
    ax.text(0.97, 0.07, "gap = cohort replacement", transform=ax.transAxes,
            ha="right", fontsize=8, color=C_COH, fontweight="bold")

    ax = axes[1, 0]
    cmap = plt.cm.plasma
    pick = cohorts[np.linspace(0, len(cohorts) - 1, 8).astype(int)]
    p_c = p_s.mean(0)
    for j, c in enumerate(pick):
        color = cmap(0.06 + 0.88 * j / max(len(pick) - 1, 1))
        idx = int(c2i[int(c)])
        birth = int(c) + 1.5
        vis = np.array([18 <= (yr - birth) <= 89 for yr in years], bool)
        if vis.sum() < 2:
            continue
        ax.plot(years[vis], 100 * p_c[idx, vis], color=color, lw=1.95, label=str(int(c)))
    ax.set_xlim(1976.5, 2017.8)
    ax.set_ylim(0, 58)
    ax.set_xlabel("Survey year")
    ax.set_ylabel("Percent college")
    ax.set_title("D  Cohort paths  ·  parallel, non-crossing", fontweight="bold", loc="left", pad=8)
    ax.legend(title="Born", title_fontproperties={"weight": "bold"},
              frameon=True, facecolor="white", framealpha=0.94, edgecolor="none",
              fontsize=7, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.3)

    ax = axes[1, 1]
    sc_m = std_cohort.mean(0)
    sc_lo, sc_hi = np.quantile(std_cohort, 0.03, 0), np.quantile(std_cohort, 0.97, 0)
    ax.fill_between(cohorts, 100 * sc_lo, 100 * sc_hi, color=C_COH, alpha=0.22, lw=0)
    ax.plot(cohorts, 100 * sc_m, color=C_COH, lw=2.2)
    ax.set_xlim(int(cohorts[0]) - 3, int(cohorts[-1]) + 3)
    ax.set_ylim(0, 55)
    ax.set_xlabel("Birth cohort (3-year bins)")
    ax.set_ylabel("Percent college (period mix fixed)")
    ax.set_title("E  Cohort effect  ·  later generations more educated", fontweight="bold", loc="left", pad=8)
    ax.text(0.04, 0.90, f"{int(cohorts[0])}–{int(cohorts[-1])}   ·   age 25+",
            transform=ax.transAxes, fontsize=8, color=C_COH, fontweight="bold")

    ax = axes[1, 2]
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.15, 2.65)
    ax.axis("off")
    ax.set_title("F  1978–2016 college  ·  Shapley split", fontweight="bold", loc="left", pad=8)
    ax.text(0.0, 2.32, f"Observed  {100 * p78:.1f}%  →  {100 * p16:.1f}%",
            fontsize=12, fontweight="bold", color="#1b1f24")
    ax.text(0.0, 2.04, f"Δ  {100 * (p16 - p78):+.1f} pp     modeled {tot_pp:+.1f} pp",
            fontsize=9, color="#4a5560")
    ax.barh(1.22, per_share, height=0.46, color=C_PER, left=0.0)
    ax.barh(1.22, coh_share, height=0.46, color=C_COH, left=per_share)
    ax.text(0.0, 1.58, f"Period  {100 * per_share:.0f}%   ({per_pp:+.1f} pp)",
            fontsize=9, fontweight="bold", color=C_PER)
    ax.text(1.0, 1.58, f"Cohort  {100 * coh_share:.0f}%   ({coh_pp:+.1f} pp)",
            fontsize=9, fontweight="bold", color=C_COH, ha="right")
    ax.text(0.0, 0.62, "Period: hold cohort mix fixed (people changing).", fontsize=8, color=C_PER)
    ax.text(0.0, 0.36, "Cohort: hold period mix fixed (generational replacement).", fontsize=8, color=C_COH)
    ax.text(0.0, 0.04,
            f"max R-hat {rh_pc:.3f}  (< 1.05)    parallel logit {str(parallel).upper()}",
            fontsize=8, fontweight="bold", color="#1b1f24")
    ax.plot([0, 1], [0.88, 0.88], color="#d5dbe3", lw=0.7, clip_on=False)

    fig.tight_layout(rect=(0.012, 0.045, 0.992, 0.945), w_pad=3.2, h_pad=2.8)
    fig.text(0.015, 0.012,
             "NORC General Social Survey via Rdatasets GSSvocab.csv (28,867 US adults, 1978–2016)  ·  "
             "PyMC NUTS  draws=500 tune=500 chains=2  ·  Allen Downey, PyData Global 2026",
             fontsize=8, color="#4a5560")
    out = ART / "row06_bayesian_period_cohort.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {ART / 'level2_metrics.json'} and {out}")


if __name__ == "__main__":
    main()
