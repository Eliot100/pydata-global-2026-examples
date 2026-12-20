#!/usr/bin/env python3
"""Level 1 — simulated row leakage within units (Tunçarslan, PyData Global 2026).

Six simulated aging devices, 80 cycles each. State of health (SOH) follows a
unit-specific intercept and fade rate. Features mix (a) a leaky within-unit
tracker (energy proxy = SOH + unit secret) with (b) a global physics-like
voltage-slope proxy that does transfer. A random row split lets a flexible
model fill gaps on devices it has already seen; LeaveOneGroupOut asks the
production question: a device it has never seen.

This file is SIMULATED. Real NASA cells are in level2_deep_dive.py.

Run:
  OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

N_UNITS = 6
N_CYCLES = 80
SEED = 2030
RANDOM_SEEDS = (0, 1, 2, 3, 4)
FEATURE_NAMES = ["energy_proxy", "early_slope", "mean_temp"]


def _as_float(x) -> float:
    return float(np.asarray(x, dtype=float).reshape(-1)[0])


def simulate(n_units: int = N_UNITS, n_cycles: int = N_CYCLES, seed: int = SEED):
    """Unit-specific intercepts/secrets + a global slope–SOH link."""
    rng = np.random.default_rng(seed)
    intercepts = 0.95 + 0.08 * rng.standard_normal(n_units)
    rates = np.clip(0.0028 + 0.0007 * rng.standard_normal(n_units), 0.0012, 0.005)
    secrets = 0.22 * rng.standard_normal(n_units)
    rows = []
    units = []
    for i in range(n_units):
        sohs = []
        for t in range(n_cycles):
            soh = intercepts[i] - rates[i] * t + rng.normal(0, 0.004)
            soh = float(np.clip(soh, 0.50, 1.10))
            energy = soh + secrets[i] + rng.normal(0, 0.003)
            slope = -0.0008 - 0.0035 * (1.0 - soh) + rng.normal(0, 0.00008)
            temp = 24.0 + 2.5 * i + rng.normal(0, 0.4)
            rows.append((i, t, soh, energy, slope, temp))
            sohs.append(soh)
        soh_arr = np.asarray(sohs, dtype=float)
        units.append(
            {
                "unit_id": i,
                "intercept": _as_float(intercepts[i]),
                "fade_rate": _as_float(rates[i]),
                "secret_offset": _as_float(secrets[i]),
                "soh_start": _as_float(soh_arr[0]),
                "soh_end": _as_float(soh_arr[-1]),
                "soh_mean": _as_float(soh_arr.mean()),
                "soh_std": _as_float(soh_arr.std(ddof=0)),
                "n_cycles": n_cycles,
            }
        )
    arr = np.asarray(rows, dtype=float)
    groups = arr[:, 0].astype(int)
    y = arr[:, 2]
    X = arr[:, 3:6]
    return X, y, groups, units


def make_models(rng_seed: int = 0) -> dict:
    return {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "RandomForest": RandomForestRegressor(
            n_estimators=80,
            max_depth=None,
            min_samples_leaf=1,
            random_state=rng_seed,
            n_jobs=1,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=80, max_depth=4, random_state=rng_seed
        ),
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", KNeighborsRegressor(n_neighbors=3)),
            ]
        ),
        "DummyMean": DummyRegressor(strategy="mean"),
    }


def eval_random_with_groups(model, X, y, groups, seeds=RANDOM_SEEDS) -> dict:
    r2s, rmses, leak_fracs = [], [], []
    idx = np.arange(len(y))
    for s in seeds:
        tr, te = train_test_split(idx, test_size=0.25, random_state=s)
        train_units = set(groups[tr].tolist())
        test_units = set(groups[te].tolist())
        leak_fracs.append(float(np.mean([g in train_units for g in groups[te]])))
        m = clone(model)
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        r2s.append(float(r2_score(y[te], pred)))
        rmses.append(float(mean_squared_error(y[te], pred) ** 0.5))
    return {
        "r2_mean": float(np.mean(r2s)),
        "r2_std": float(np.std(r2s, ddof=0)),
        "rmse_mean": float(np.mean(rmses)),
        "rmse_std": float(np.std(rmses, ddof=0)),
        "r2_per_seed": [float(v) for v in r2s],
        "frac_test_rows_whose_unit_is_in_train_mean": float(np.mean(leak_fracs)),
        "n_seeds": len(seeds),
        "test_size": 0.25,
    }


def eval_logo(model, X, y, groups) -> dict:
    logo = LeaveOneGroupOut()
    folds = []
    pooled_pred = np.zeros_like(y, dtype=float)
    for train, test in logo.split(X, y, groups):
        train_u = set(groups[train].tolist())
        test_u = set(groups[test].tolist())
        assert train_u.isdisjoint(test_u), "LOGO leak: unit in both sides"
        assert len(test_u) == 1
        m = clone(model)
        m.fit(X[train], y[train])
        pred = m.predict(X[test])
        pooled_pred[test] = pred
        uid = int(groups[test][0])
        folds.append(
            {
                "unit_id": uid,
                "n_test": int(len(test)),
                "r2": float(r2_score(y[test], pred)),
                "rmse": float(mean_squared_error(y[test], pred) ** 0.5),
                "y_mean": float(y[test].mean()),
                "y_std": float(y[test].std(ddof=0)),
                "pred_mean": float(np.mean(pred)),
            }
        )
    r2s = [f["r2"] for f in folds]
    rmses = [f["rmse"] for f in folds]
    ss_res = float(np.sum((y - pooled_pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "r2_mean": float(np.mean(r2s)),
        "r2_std": float(np.std(r2s, ddof=0)),
        "r2_min": float(np.min(r2s)),
        "rmse_mean": float(np.mean(rmses)),
        "rmse_std": float(np.std(rmses, ddof=0)),
        "pooled_r2": float(1.0 - ss_res / ss_tot),
        "pooled_rmse": float(np.sqrt(np.mean((y - pooled_pred) ** 2))),
        "per_unit": folds,
        "n_folds": len(folds),
    }


def main() -> None:
    t0 = time.perf_counter()
    X, y, groups, units = simulate()
    assert X.shape == (N_UNITS * N_CYCLES, 3)
    assert len(np.unique(groups)) == N_UNITS
    assert np.isfinite(X).all() and np.isfinite(y).all()

    models = make_models(rng_seed=0)
    results = {}
    for name, model in models.items():
        rnd = eval_random_with_groups(model, X, y, groups)
        logo = eval_logo(model, X, y, groups)
        results[name] = {
            "random_split": rnd,
            "leave_one_group_out": logo,
            "memorization_gap_r2": float(rnd["r2_mean"] - logo["r2_mean"]),
        }

    # ranking among non-dummy models
    scored = [k for k in results if k != "DummyMean"]
    random_rank = sorted(scored, key=lambda k: results[k]["random_split"]["r2_mean"], reverse=True)
    logo_rank = sorted(
        scored, key=lambda k: results[k]["leave_one_group_out"]["r2_mean"], reverse=True
    )

    rf = results["RandomForest"]
    ridge = results["Ridge"]
    knn = results["KNN"]
    dummy = results["DummyMean"]

    # Flexible model interpolates; Ridge transfers via the global slope feature.
    assert rf["random_split"]["r2_mean"] > 0.97
    assert rf["leave_one_group_out"]["r2_mean"] < 0.0
    assert ridge["leave_one_group_out"]["r2_mean"] > rf["leave_one_group_out"]["r2_mean"]
    assert random_rank[0] != logo_rank[0] or (
        knn["random_split"]["r2_mean"] > ridge["random_split"]["r2_mean"]
        and ridge["leave_one_group_out"]["r2_mean"] > knn["leave_one_group_out"]["r2_mean"]
    )
    assert rf["random_split"]["frac_test_rows_whose_unit_is_in_train_mean"] == 1.0
    assert dummy["leave_one_group_out"]["r2_mean"] < 0.0  # mean shift across units

    elapsed = float(time.perf_counter() - t0)
    summary = {
        "simulated": True,
        "description": (
            "Six simulated aging devices with unit-specific SOH intercepts and a "
            "leaky within-unit energy proxy; early-slope transfers across units."
        ),
        "n_units": N_UNITS,
        "n_cycles_per_unit": N_CYCLES,
        "n_rows": int(len(y)),
        "seed": SEED,
        "random_seeds": list(RANDOM_SEEDS),
        "feature_names": FEATURE_NAMES,
        "target": "soh",
        "soh_mean": float(y.mean()),
        "soh_std": float(y.std(ddof=0)),
        "soh_min": float(y.min()),
        "soh_max": float(y.max()),
        "units": units,
        "models": results,
        "ranking_random_split": random_rank,
        "ranking_leave_one_group_out": logo_rank,
        "ranking_flipped": random_rank[0] != logo_rank[0],
        "headline_model": "RandomForest",
        "headline_random_r2": rf["random_split"]["r2_mean"],
        "headline_logo_r2_mean": rf["leave_one_group_out"]["r2_mean"],
        "headline_logo_r2_min": rf["leave_one_group_out"]["r2_min"],
        "headline_random_rmse": rf["random_split"]["rmse_mean"],
        "headline_logo_rmse_mean": rf["leave_one_group_out"]["rmse_mean"],
        "ridge_logo_r2_mean": ridge["leave_one_group_out"]["r2_mean"],
        "talk_reference_random_r2": 0.99,
        "talk_reference_logo_r2": -3.06,
        "elapsed_s": elapsed,
    }
    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2))

    print("=== Level 1 toy (SIMULATED) ===")
    print(f"n={len(y)} rows, {N_UNITS} units x {N_CYCLES} cycles, seed={SEED}")
    print(f"{'model':18s}  random R2          LOGO R2 mean        gap     LOGO RMSE")
    for name in ["RandomForest", "GradientBoosting", "KNN", "Ridge", "DummyMean"]:
        r = results[name]
        print(
            f"{name:18s}  {r['random_split']['r2_mean']:+.3f}±{r['random_split']['r2_std']:.3f}"
            f"     {r['leave_one_group_out']['r2_mean']:+.3f}±{r['leave_one_group_out']['r2_std']:.3f}"
            f"     {r['memorization_gap_r2']:+.2f}   {r['leave_one_group_out']['rmse_mean']:.4f}"
        )
    print(f"random ranking: {random_rank}")
    print(f"LOGO ranking:   {logo_rank}")
    print(
        f"RF headline: random R2={rf['random_split']['r2_mean']:.3f} vs "
        f"LOGO mean R2={rf['leave_one_group_out']['r2_mean']:.3f} "
        f"(min fold {rf['leave_one_group_out']['r2_min']:.2f}); "
        f"Ridge LOGO R2={ridge['leave_one_group_out']['r2_mean']:.3f}"
    )
    print(f"wrote {out}")
    print(f"elapsed_s={elapsed:.2f}")


if __name__ == "__main__":
    main()
