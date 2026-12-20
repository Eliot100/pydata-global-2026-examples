#!/usr/bin/env python3
"""Level 1 — Logistic vs RW1 vs RW2 vs RW2+overdispersion (Downey, PyData Global 2026).

A 25-year synthetic binomial series with a noisy final shock. RW2 treats the
shock as a new slope and extrapolates it; RW2+OD soaks the shock into sigma_od
and the forecast stays calm. MAP/Laplace-style fit in PyMC (FAST_COMPILE).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import pytensor
pytensor.config.mode = "FAST_COMPILE"

import numpy as np
import pymc as pm
from scipy.special import expit

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
RNG, T, H, N = np.random.default_rng(42), 25, 5, 360
TSC = (np.arange(T) - (T - 1) / 2) / ((T - 1) / 2)
logit = -1.15 + 0.085 * np.arange(T) + RNG.normal(0, 0.10, T)
logit[-1] -= 1.05
NVEC, Y = np.full(T, N), RNG.binomial(np.full(T, N), expit(logit))
OBS = Y / N


def fit(kind: str) -> dict:
    m = pm.math
    with pm.Model():
        a = pm.Normal("a", 0.0, 1.0)
        if kind == "logistic":
            eta = a + pm.Normal("b", 0.0, 1.0) * TSC
        else:
            s = pm.HalfNormal("s", 0.25)
            if kind == "rw1":
                z = pm.Normal("z", 0.0, 1.0, shape=T - 1)
                raw = m.concatenate([m.zeros(1), m.cumsum(s * z)])
            else:
                z = pm.Normal("z", 0.0, 1.0, shape=T - 2)
                v0 = pm.Normal("v0", 0.0, 0.25)
                v = v0 + m.concatenate([m.zeros(1), m.cumsum(s * z)])
                raw = m.concatenate([m.zeros(1), m.cumsum(v)])
            eta = a + raw - m.mean(raw)
            if kind == "rw2_od":
                eta = eta + pm.HalfNormal("sod", 0.4) * pm.Normal("eps", 0.0, 1.0, shape=T)
        pm.Binomial("y", n=NVEC, p=m.invlogit(eta), observed=Y)
        return pm.find_MAP(progressbar=False, jitter=False)


def eta_hat(kind: str, mp: dict) -> np.ndarray:
    a = float(mp["a"])
    if kind == "logistic":
        return a + float(mp["b"]) * TSC
    s, z = float(mp["s"]), np.asarray(mp["z"], float).ravel()
    if kind == "rw1":
        raw = np.concatenate([[0.0], np.cumsum(s * z)])
    else:
        v = float(mp["v0"]) + np.concatenate([[0.0], np.cumsum(s * z)])
        raw = np.concatenate([[0.0], np.cumsum(v)])
    return a + raw - raw.mean()  # OD path is the smooth RW2 (eps dropped)


def forecast(kind: str, eta: np.ndarray, mp: dict) -> np.ndarray:
    if kind == "logistic":
        tsc = (np.arange(T + H) - (T - 1) / 2) / ((T - 1) / 2)
        return expit(float(mp["a"]) + float(mp["b"]) * tsc)
    if kind == "rw1":
        return np.r_[expit(eta), np.full(H, expit(eta[-1]))]
    extra = eta[-1] + (eta[-1] - eta[-2]) * np.arange(1, H + 1)
    return np.r_[expit(eta), expit(extra)]


kinds = ("logistic", "rw1", "rw2", "rw2_od")
rows, models = {}, {}
for kind in kinds:
    mp = fit(kind)
    eta = eta_hat(kind, mp)
    p = forecast(kind, eta, mp)
    slope = 0.0 if kind == "rw1" else (float(mp["b"]) if kind == "logistic" else float(eta[-1] - eta[-2]))
    rec = {
        "fitted_last": float(p[T - 1]), "forecast_h5": float(p[-1]), "last_slope_logit": slope,
        "sigma_rw": None if kind == "logistic" else float(mp["s"]),
        "sigma_od": float(mp["sod"]) if kind == "rw2_od" else 0.0,
        "path": [float(x) for x in p],
    }
    models[kind] = rec
    rows[kind] = rec

summary = {
    "n_years": T, "n_forecast": H, "n_trials": N, "observed": [float(x) for x in OBS],
    "observed_last": float(OBS[-1]), "observed_prev": float(OBS[-2]),
    "shock_drop_pp": float(100 * (OBS[-2] - OBS[-1])),
    "models": models,
    "lesson": {
        "rw1_forecast_is_flat": abs(models["rw1"]["forecast_h5"] - models["rw1"]["fitted_last"]) < 1e-9,
        "rw2_extrapolates_shock": models["rw2"]["forecast_h5"] < models["rw2"]["fitted_last"] - 0.05,
        "rw2_od_damps_shock": models["rw2_od"]["forecast_h5"] > models["rw2"]["forecast_h5"] + 0.15,
        "rw2_od_last_slope_smaller": abs(models["rw2_od"]["last_slope_logit"]) < abs(models["rw2"]["last_slope_logit"]),
    },
}
(ART / "level1_summary.json").write_text(json.dumps(summary, indent=2))
print(f"{'model':<10} {'obs_last':>8} {'fit_last':>8} {'fcst_h5':>8} {'slope':>9} {'s_rw':>7} {'s_od':>7}")
for k in kinds:
    r = models[k]
    print(f"{k:<10} {OBS[-1]:8.3f} {r['fitted_last']:8.3f} {r['forecast_h5']:8.3f} "
          f"{r['last_slope_logit']:9.3f} {r['sigma_rw'] or 0:7.3f} {r['sigma_od']:7.3f}")
print("lesson", json.dumps(summary["lesson"]))
print(f"Wrote {ART / 'level1_summary.json'}")
