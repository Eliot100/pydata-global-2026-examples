#!/usr/bin/env python3
"""Level 2 — Bayesian SCM, confounder sensitivity, real cigarette elasticities.

Talk: Benjamin Vincent, "Accurate Predictions, Wrong Decisions" (PyData Global 2026).
Run: python level2_deep_dive.py
"""
from __future__ import annotations

import json
import os
import warnings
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

warnings.filterwarnings("ignore", category=UserWarning, module="pytensor")
warnings.filterwarnings("ignore", category=FutureWarning)

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data")
CACHE = DATA / "row05_cigarette_panel.csv"
CIG_URL = (
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/"
    "csv/Ecdat/Cigarette.csv"
)
N, HOLD, SEED = 156, 52, 42
TRUE_ATE = -3.0
KAPPA = 5.0  # sales loading on hidden confounder U
PAL = {
    "wrong": "#c44e52", "causal": "#2a9d8f", "true": "#1f4e79",
    "gold": "#dda15e", "demand": "#3d5a80", "muted": "#6b7280",
}


def ols(X, y):
    X = np.column_stack([np.ones(len(y)), np.asarray(X, dtype=float)])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def ols0(X, y):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return np.linalg.lstsq(X, y, rcond=None)[0]


def fitted(b, X):
    return np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)]) @ b


def r2(y, yhat):
    return float(1.0 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))


def holdout(X, y, n=HOLD):
    b = ols(X[:-n], y[:-n])
    return r2(y[-n:], fitted(b, X[-n:])), b


def hdi94(x, prob=0.94):
    x = np.sort(np.asarray(x, dtype=float).ravel())
    n = x.size
    k = max(1, int(np.floor(prob * n)))
    widths = x[k - 1:] - x[: n - k + 1]
    i = int(np.argmin(widths))
    return float(x[i]), float(x[i + k - 1])


def simulate(n=N, seed=SEED, gamma=0.0, kappa=KAPPA):
    """Retail SCM. Hidden U confounds price and sales when gamma != 0."""
    rng = np.random.default_rng(seed)
    season = np.sin(2 * np.pi * np.arange(n) / 52.0)
    demand = 50.0 + 22.0 * season + rng.normal(0, 2.0, n)
    discount = np.clip(np.where(demand < 50.0, 5.0, 0.0) + rng.normal(0, 0.2, n), 0, None)
    price = 22.0 + rng.normal(0, 0.3, n) - discount + rng.normal(0, 1.2, n)
    u = np.random.default_rng(seed + 7).normal(0.0, 1.0, n)
    price = price + gamma * u
    cart = 45.0 - 2.0 * price + 1.10 * demand + rng.normal(0, 2.0, n)
    sales = 10.0 + 1.5 * cart + 0.0 * price + 1.0 * demand + kappa * gamma * u + rng.normal(0, 1.5, n)
    return dict(season=season, demand=demand, discount=discount, price=price, cart=cart, sales=sales)


def scm_ate(d):
    mc = ols(np.column_stack([d["price"], d["demand"]]), d["cart"])
    ms = ols(np.column_stack([d["cart"], d["price"], d["demand"]]), d["sales"])
    return float(ms[1] * mc[1] + ms[2]), mc, ms


def max_rhat(idata):
    rh = az.rhat(idata)
    return float(np.max([np.asarray(rh[v]).max() for v in rh.data_vars]))


def fit_pymc_scm(d):
    season, demand, discount = d["season"], d["demand"], d["discount"]
    price, cart, sales = d["price"], d["cart"], d["sales"]
    with pm.Model():
        a0 = pm.Normal("a0", 50, 15)
        a1 = pm.Normal("a1", 20, 10)
        sd_d = pm.HalfNormal("sd_d", 4)
        pm.Normal("obs_d", a0 + a1 * season, sd_d, observed=demand)
        g0 = pm.Normal("g0", 2, 4)
        g1 = pm.Normal("g1", -0.05, 0.2)
        sd_g = pm.HalfNormal("sd_g", 3)
        pm.Normal("obs_g", g0 + g1 * demand, sd_g, observed=discount)
        p0 = pm.Normal("p0", 22, 4)
        p1 = pm.Normal("p1", -1, 0.8)
        sd_p = pm.HalfNormal("sd_p", 3)
        pm.Normal("obs_p", p0 + p1 * discount, sd_p, observed=price)
        c0 = pm.Normal("c0", 45, 15)
        c_p = pm.Normal("c_p", -2, 1.5)
        c_d = pm.Normal("c_d", 1, 1.5)
        sd_c = pm.HalfNormal("sd_c", 4)
        pm.Normal("obs_c", c0 + c_p * price + c_d * demand, sd_c, observed=cart)
        s0 = pm.Normal("s0", 10, 15)
        s_c = pm.Normal("s_c", 1.5, 1.5)
        s_p = pm.Normal("s_p", 0, 1.5)
        s_d = pm.Normal("s_d", 1, 1.5)
        sd_s = pm.HalfNormal("sd_s", 4)
        pm.Normal("obs_s", s0 + s_c * cart + s_p * price + s_d * demand, sd_s, observed=sales)
        pm.Deterministic("ate", s_c * c_p + s_p)
        idata = pm.sample(
            draws=500, tune=500, chains=2, cores=2, progressbar=False,
            random_seed=42, target_accept=0.85, init="adapt_diag",
        )
    ate = np.asarray(idata.posterior["ate"]).ravel()
    return idata, ate


def sensitivity_curve(n_grid=41):
    gammas = np.linspace(0.0, 4.0, n_grid)
    ates = np.array([scm_ate(simulate(gamma=g))[0] for g in gammas])
    tip = None
    for g0, g1, a0, a1 in zip(gammas[:-1], gammas[1:], ates[:-1], ates[1:]):
        if a0 < 0.0 <= a1:
            tip = float(g0 + (0.0 - a0) / (a1 - a0) * (g1 - g0))
            break
    null = None
    for g, a in zip(gammas, ates):
        if abs(a) < 0.15:
            null = float(g)
            break
    return gammas, ates, tip, null


def load_cigarettes():
    DATA.mkdir(parents=True, exist_ok=True)
    if CACHE.exists() and CACHE.stat().st_size > 1000:
        print(f"cache hit {CACHE} ({CACHE.stat().st_size} bytes)")
        source = "cache"
    else:
        r = requests.get(CIG_URL, timeout=30, headers={"User-Agent": "pydata-hackathon-row05/1.0"})
        r.raise_for_status()
        CACHE.write_text(r.text)
        source = "http"
        print(f"downloaded {CACHE} ({CACHE.stat().st_size} bytes)")
    df = pd.read_csv(CACHE)
    assert len(df) == 528, f"expected 528 rows, got {len(df)}"
    df["real_price"] = df["avgprs"] / df["cpi"]
    df["real_inc_pc"] = df["income"] / (df["pop"] * df["cpi"])
    df["sales_tax"] = df["taxs"] - df["tax"]
    df["real_stax"] = df["sales_tax"] / df["cpi"]
    df["lnq"] = np.log(df["packpc"])
    df["lnp"] = np.log(df["real_price"])
    df["lny"] = np.log(df["real_inc_pc"])
    return df, source


def demean(s, g):
    return s - s.groupby(g).transform("mean")


def twoway(s, state, year):
    s1 = demean(s, state)
    return demean(s1, year)


def first_stage_f(p, z, controls):
    controls = np.asarray(controls, dtype=float)
    if controls.ndim == 1:
        controls = controls[:, None]
    Xf = np.column_stack([z, controls])
    e = p - Xf @ ols0(Xf, p)
    er = p - controls @ ols0(controls, p)
    n, k = len(p), Xf.shape[1]
    return float(((er @ er - e @ e) / 1.0) / ((e @ e) / (n - k)))


def twosls(y, endog, exo, inst):
    X = np.column_stack([endog, exo])
    Z = np.column_stack([inst, exo])
    pi = np.linalg.lstsq(Z, X, rcond=None)[0]
    return np.linalg.lstsq(Z @ pi, y, rcond=None)[0], Z @ pi


def cigarette_models(df):
    y, p, inc = df["lnq"].values, df["lnp"].values, df["lny"].values
    naive = float(ols(p[:, None], y)[1])
    naive_inc = float(ols(np.column_stack([p, inc]), y)[1])
    ys = demean(df["lnq"], df["state"]).values
    ps = demean(df["lnp"], df["state"]).values
    incs = demean(df["lny"], df["state"]).values
    zs = demean(df["real_stax"], df["state"]).values
    fe = float(ols0(np.column_stack([ps, incs]), ys)[0])
    b_iv, _ = twosls(ys, ps, incs, zs)
    iv = float(b_iv[0])
    fstat = first_stage_f(ps, zs, incs)
    y2 = twoway(df["lnq"], df["state"], df["year"]).values
    p2 = twoway(df["lnp"], df["state"], df["year"]).values
    i2 = twoway(df["lny"], df["state"], df["year"]).values
    z2 = twoway(df["real_stax"], df["state"], df["year"]).values
    fe2 = float(ols0(np.column_stack([p2, i2]), y2)[0])
    b_iv2, _ = twosls(y2, p2, i2, z2)
    iv2 = float(b_iv2[0])
    with pm.Model():
        pi_z = pm.Normal("pi_z", 0.03, 0.05)
        pi_i = pm.Normal("pi_inc", 0, 1)
        sig_p = pm.HalfNormal("sig_p", 0.2)
        mu_p = pi_z * zs + pi_i * incs
        pm.Normal("obs_p", mu_p, sig_p, observed=ps)
        el = pm.Normal("elasticity", -1.0, 1.0)
        b_inc = pm.Normal("b_inc", 0, 1)
        sig_q = pm.HalfNormal("sig_q", 0.2)
        pm.Normal("obs_q", el * mu_p + b_inc * incs, sig_q, observed=ys)
        idata = pm.sample(
            draws=400, tune=400, chains=2, cores=2, progressbar=False,
            random_seed=42, target_accept=0.85, init="adapt_diag",
        )
    el_draws = np.asarray(idata.posterior["elasticity"]).ravel()
    el_hdi = hdi94(el_draws)
    return {
        "n_rows": int(len(df)), "n_states": int(df["state"].nunique()),
        "n_years": int(df["year"].nunique()),
        "naive_ols": naive, "naive_ols_income": naive_inc,
        "state_fe": fe, "twoway_fe": fe2,
        "iv_sales_tax_state_fe": iv, "iv_sales_tax_twoway_fe": iv2,
        "iv_first_stage_F": fstat,
        "bayes_iv_mean": float(el_draws.mean()),
        "bayes_iv_hdi94": list(el_hdi),
        "bayes_iv_rhat": max_rhat(idata),
        "el_draws": el_draws,
    }


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10.5,
        "axes.titleweight": "bold", "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.55,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "text.color": "#1b1f24",
        "axes.labelcolor": "#1b1f24", "axes.edgecolor": "#1b1f24",
        "xtick.color": "#1b1f24", "ytick.color": "#1b1f24",
    })


def draw_figure(d, r2_1, slope1, r2_2, slope2, ols_ate, ate_draws, hdi,
                gammas, sens, tip, cig, df):
    style()
    fig, axes = plt.subplots(2, 3, figsize=(14.6, 8.6))
    fig.suptitle(
        "Accurate Predictions, Wrong Decisions   ·   observational R² vs causal do(price)",
        fontsize=13.5, fontweight="bold", y=0.98, color="#1b1f24",
    )
    week = np.arange(1, N + 1)

    ax = axes[0, 0]
    ax.fill_between(week, d["demand"], color=PAL["demand"], alpha=0.22, label="demand")
    ax.plot(week, d["demand"], color=PAL["demand"], lw=1.4)
    ax.axvspan(N - HOLD + 0.5, N + 0.5, color="#e5e7eb", alpha=0.7, zorder=0)
    ax.set_ylabel("market demand", fontweight="bold")
    ax.set_xlabel("week", fontweight="bold")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(PAL["gold"])
    ax2.plot(week, d["price"], color=PAL["gold"], lw=1.6, label="effective price")
    ax2.set_ylabel("effective price ($)", fontweight="bold", color=PAL["gold"])
    ax2.tick_params(axis="y", colors=PAL["gold"])
    ax2.grid(False)
    ax.set_xlim(1, N)
    ax.set_title("A  Seasonality drives demand; discounts cut price", fontweight="bold", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.92,
              edgecolor="none", fontsize=8, loc="upper left")
    ax.text(N - HOLD + 2, ax.get_ylim()[0] + 2.0, "holdout", fontsize=7.5,
            color=PAL["muted"], fontweight="bold")

    ax = axes[0, 1]
    labels = ["True ATE", "SCM  do($21)−do($20)", "Model 2  (+ mediator)", "Model 1  (price only)"]
    vals = [TRUE_ATE, float(ate_draws.mean()), slope2, slope1]
    colors = [PAL["true"], PAL["causal"], PAL["gold"], PAL["wrong"]]
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=colors, height=0.62, edgecolor="white", lw=0.8)
    ax.axvline(0, color="#1b1f24", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontweight="bold")
    ax.set_xlabel("Δ sales per +$1 effective price", fontweight="bold")
    ax.set_title(f"B  Same units, opposite advice   ·  R² {r2_1:.2f} vs {r2_2:.3f}",
                 fontweight="bold", pad=8)
    xmax = max(vals) + 2.6
    xmin = min(vals) - 2.2
    ax.set_xlim(xmin, xmax)
    for yi, v, c in zip(y, vals, colors):
        dx = 0.22 if v >= 0 else -0.22
        ax.text(v + dx, yi, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5, fontweight="bold",
                color=c, clip_on=False)

    ax = axes[0, 2]
    lo, hi = hdi
    ax.hist(ate_draws, bins=36, color=PAL["causal"], edgecolor="white",
            linewidth=0.4, density=True, alpha=0.9, zorder=2)
    ax.axvline(TRUE_ATE, color=PAL["true"], lw=2.0, zorder=3, label=f"true ATE {TRUE_ATE:.1f}")
    ax.axvline(0, color=PAL["wrong"], lw=1.2, ls="--", zorder=3, label="null")
    ax.axvspan(lo, hi, color=PAL["causal"], alpha=0.18, zorder=0)
    ax.set_xlabel("E[sales | do($21)] − E[sales | do($20)]", fontweight="bold")
    ax.set_ylabel("posterior density", fontweight="bold")
    ax.set_title(
        f"C  Bayesian SCM  ·  mean {ate_draws.mean():+.2f}   94% HDI [{lo:.2f}, {hi:.2f}]",
        fontweight="bold", pad=8,
    )
    ax.set_xlim(-4.15, 0.45)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="none",
              fontsize=8, loc="upper right")

    ax = axes[1, 0]
    ax.plot(gammas, sens, color=PAL["causal"], lw=2.2)
    ax.fill_between(gammas, sens, 0, where=sens < 0, color=PAL["causal"], alpha=0.16)
    ax.fill_between(gammas, sens, 0, where=sens >= 0, color=PAL["wrong"], alpha=0.16)
    ax.axhline(0, color="#1b1f24", lw=0.9)
    if tip is not None:
        ax.axvline(tip, color=PAL["wrong"], lw=1.4, ls="--")
        ax.scatter([tip], [0], color=PAL["wrong"], s=36, zorder=5)
        ax.annotate(
            f"tipping γ = {tip:.2f}", xy=(tip, 0), xytext=(tip + 0.25, 1.15),
            fontsize=8, fontweight="bold", color=PAL["wrong"],
            arrowprops=dict(arrowstyle="->", color=PAL["wrong"], lw=1.0),
        )
    ax.set_xlabel("hidden confounder strength  γ  (U → price and sales)", fontweight="bold")
    ax.set_ylabel("estimated ATE  (sales / $)", fontweight="bold")
    ax.set_title("D  How strong must U be to overturn do(price)?", fontweight="bold", pad=8)
    ax.set_xlim(0, 4.0)
    ax.set_ylim(-3.35, 1.55)

    ax = axes[1, 1]
    names = ["OLS naive", "State FE", "IV sales tax", "Bayes IV"]
    els = [cig["naive_ols"], cig["state_fe"], cig["iv_sales_tax_state_fe"], cig["bayes_iv_mean"]]
    cols = [PAL["wrong"], PAL["gold"], PAL["causal"], PAL["true"]]
    y = np.arange(len(names))[::-1]
    ax.barh(y, els, color=cols, height=0.62, edgecolor="white")
    ax.axvline(0, color="#1b1f24", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontweight="bold")
    ax.set_xlabel("price elasticity of packs / capita", fontweight="bold")
    ax.set_title(
        f"E  Cigarette  ·  OLS vs FE vs IV   ·  F={cig['iv_first_stage_F']:.0f}  n={cig['n_rows']}",
        fontweight="bold", pad=8,
    )
    ax.set_xlim(min(els) - 0.35, 0.08)
    for yi, v in zip(y, els):
        ax.text(v / 2.0, yi, f"{v:.2f}", va="center", ha="center", fontsize=8.5,
                fontweight="bold", color="white")

    ax = axes[1, 2]
    sc = ax.scatter(df["lnp"], df["lnq"], c=df["year"], cmap="viridis", s=14,
                    alpha=0.72, edgecolors="none", linewidths=0)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("year", fontweight="bold")
    cb.outline.set_visible(False)
    xr = np.linspace(df["lnp"].min(), df["lnp"].max(), 50)
    b_ols = ols(df["lnp"].values[:, None], df["lnq"].values)
    ax.plot(xr, b_ols[0] + b_ols[1] * xr, color=PAL["wrong"], lw=2.1,
            label=f"OLS  {b_ols[1]:.2f}")
    mx, my = float(df["lnp"].mean()), float(df["lnq"].mean())
    ax.plot(xr, my + cig["iv_sales_tax_state_fe"] * (xr - mx), color=PAL["causal"],
            lw=2.1, label=f"IV  {cig['iv_sales_tax_state_fe']:.2f}")
    ax.set_xlabel("log real price  (avgprs / cpi)", fontweight="bold")
    ax.set_ylabel("log packs per capita", fontweight="bold")
    ax.set_title("F  528 state–years  ·  OLS vs IV slope", fontweight="bold", pad=8)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
              fontsize=8, loc="upper right")

    fig.tight_layout(rect=(0.012, 0.045, 0.988, 0.945), w_pad=2.2, h_pad=2.4)
    fig.text(
        0.012, 0.012,
        "Retail DGP: true ATE = −3.0 sales / $   ·   Cigarette: Gruber panel via Rdatasets/Ecdat  "
        "(instrument = real sales tax  taxs − tax)   ·   PyMC NUTS  500/500, 2 chains",
        fontsize=7.5, color=PAL["muted"],
    )
    out = ART / "row05_causal_vs_observational.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main():
    d = simulate()
    y = d["sales"]
    r2_1, b1 = holdout(d["price"][:, None], y)
    slope1 = float(b1[1])
    X2 = np.column_stack([d["price"], d["demand"], d["cart"]])
    r2_2, b2 = holdout(X2, y)
    slope2 = float(ols(X2, y)[1])
    ols_ate, mc, ms = scm_ate(d)
    print(f"observational  M1 R²={r2_1:.3f} slope={slope1:+.2f}   "
          f"M2 R²={r2_2:.3f} price={slope2:+.2f}   OLS-SCM ATE={ols_ate:.3f}")

    print("fitting 5-equation PyMC SCM …")
    idata, ate_draws = fit_pymc_scm(d)
    rh = max_rhat(idata)
    hdi = hdi94(ate_draws)
    print(f"PyMC ATE mean={ate_draws.mean():.3f}  94% HDI=[{hdi[0]:.3f}, {hdi[1]:.3f}]  max R-hat={rh:.4f}")

    gammas, sens, tip, null = sensitivity_curve()
    print(f"sensitivity  tipping γ={tip}  nullify γ={null}")

    df, src = load_cigarettes()
    cig = cigarette_models(df)
    print(
        f"cigarette n={cig['n_rows']}  OLS={cig['naive_ols_income']:.3f}  "
        f"FE={cig['state_fe']:.3f}  IV={cig['iv_sales_tax_state_fe']:.3f}  "
        f"Bayes={cig['bayes_iv_mean']:.3f}  F={cig['iv_first_stage_F']:.1f}"
    )

    el_draws = cig.pop("el_draws")
    metrics = {
        "talk": "Benjamin Vincent — Accurate Predictions, Wrong Decisions",
        "true_ate": TRUE_ATE,
        "retail": {
            "n_weeks": N, "holdout_weeks": HOLD,
            "model1_holdout_r2": r2_1, "model1_price_slope": slope1,
            "model2_holdout_r2": r2_2, "model2_price_coef": slope2,
            "ols_scm_ate": ols_ate,
            "pymc_ate_mean": float(ate_draws.mean()),
            "pymc_ate_hdi94": list(hdi),
            "pymc_max_rhat": rh, "pymc_draws": 500, "pymc_tune": 500,
            "pymc_chains": 2, "pymc_cores": 2,
            "rhat_ok": bool(rh < 1.05),
        },
        "sensitivity": {
            "kappa": KAPPA, "gamma_grid": gammas.tolist(),
            "ate_by_gamma": sens.tolist(),
            "tipping_gamma": tip, "nullify_gamma": null,
        },
        "cigarette": {
            "source_url": CIG_URL, "cache": str(CACHE), "fetch": src,
            **cig,
        },
    }
    (ART / "level2_metrics.json").write_text(json.dumps(metrics, indent=2))
    cig["el_draws"] = el_draws
    out = draw_figure(d, r2_1, slope1, r2_2, slope2, ols_ate, ate_draws, hdi,
                      gammas, sens, tip, cig, df)
    print(f"Wrote {ART / 'level2_metrics.json'} and {out}")


if __name__ == "__main__":
    main()
