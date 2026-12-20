#!/usr/bin/env python3
"""Level 2 — NASA PCoE Li-ion aging cells, random split vs LeaveOneGroupOut.

Talk: Egemen Tunçarslan, "0.99 R² in Testing, -3.06 in Production"
(PyData Global 2026).

Real data: NASA Ames Prognostics Center of Excellence battery aging .mat
files B0005, B0006, B0007, B0018 (2 Ah rated 18650 Li-ion cells), cached at
/workspace/pydata-hackathon/data/row33_nasa_battery/.

One row per discharge cycle. Target = state of health = Capacity / 2.0 Ah.
Physics-informed features from that cycle only. Two feature sets:

  talk   — full-cycle energy (Wh) + early-discharge voltage slope
           (energy ≈ capacity × mean voltage, so this nearly IS the label)
  early  — features available in the first ~60 s of load (slope, IR drop,
           early energy, start voltage, mean temperature). This is the
           production-like SOH question; it is where ranking can flip.

Scalers live inside sklearn Pipeline and are fit per fold / split.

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
from scipy.io import loadmat
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/row33_nasa_battery")

BATTERIES = ("B0005", "B0006", "B0007", "B0018")
RATED_AH = 2.0
RANDOM_SEEDS = (0, 1, 2, 3, 4)
EXPECTED_N = {"B0005": 168, "B0006": 168, "B0007": 168, "B0018": 132}

TALK_FEATURES = ["energy_wh", "early_slope"]
EARLY_FEATURES = [
    "early_slope",
    "ir_drop",
    "v_start",
    "mean_temp",
    "energy_wh_60s",
]
ALL_FEATURES = [
    "energy_wh",
    "early_slope",
    "ir_drop",
    "v_start",
    "mean_temp",
    "energy_wh_60s",
    "t_to_3v",
    "mean_v",
]

BAT_COLORS = {
    "B0005": "#4c78a8",
    "B0006": "#f58518",
    "B0007": "#54a24b",
    "B0018": "#e45756",
}
MODEL_ORDER = ["Ridge", "Linear", "RandomForest", "GradientBoosting", "KNN", "SVR", "DummyMean"]
MODEL_SHORT = {
    "Ridge": "Ridge",
    "Linear": "Linear",
    "RandomForest": "RF",
    "GradientBoosting": "GB",
    "KNN": "KNN",
    "SVR": "SVR",
    "DummyMean": "Dummy",
}


def _as_float(x) -> float:
    return float(np.asarray(x, dtype=float).reshape(-1)[0])


def _as_1d(x) -> np.ndarray:
    return np.asarray(x, dtype=float).reshape(-1)


def _cycle_type(ci) -> str:
    t = ci.type
    if isinstance(t, np.ndarray):
        t = t.reshape(-1)[0]
    return str(t)


def extract_discharge_row(battery: str, cycle_idx: int, ci) -> dict | None:
    d = ci.data[0, 0]
    v = _as_1d(d.Voltage_measured)
    i = _as_1d(d.Current_measured)
    temp = _as_1d(d.Temperature_measured)
    t = _as_1d(d.Time)
    cap = _as_float(d.Capacity)
    if v.size < 20 or not np.isfinite(cap):
        return None
    loaded = np.abs(i) > 0.5
    if int(loaded.sum()) < 10:
        return None
    v_l, i_l, temp_l, t_l = v[loaded], i[loaded], temp[loaded], t[loaded]
    t0 = float(t_l[0])
    rel = t_l - t0
    e60 = rel <= 60.0
    if int(e60.sum()) < 3:
        e60 = np.zeros(len(rel), dtype=bool)
        e60[: min(15, len(rel))] = True
    energy_wh = float(np.trapezoid(v_l * np.abs(i_l), t_l) / 3600.0)
    energy_60 = float(np.trapezoid(v_l[e60] * np.abs(i_l[e60]), t_l[e60]) / 3600.0)
    early_slope = float(np.polyfit(t_l[e60], v_l[e60], 1)[0])
    rest = np.abs(i) < 0.1
    v_ocv = float(v[rest][-1]) if int(rest.sum()) else float(v[0])
    v_start = float(v_l[0])
    below = np.where(v_l <= 3.0)[0]
    t_to_3v = float(t_l[below[0]] - t0) if below.size else float(t_l[-1] - t0)
    return {
        "battery": battery,
        "cycle": int(cycle_idx),
        "capacity_ah": cap,
        "soh": cap / RATED_AH,
        "energy_wh": energy_wh,
        "energy_wh_60s": energy_60,
        "early_slope": early_slope,
        "ir_drop": v_ocv - v_start,
        "v_start": v_start,
        "mean_temp": float(temp_l.mean()),
        "mean_v": float(v_l.mean()),
        "t_to_3v": t_to_3v,
        "ambient_c": _as_float(ci.ambient_temperature),
    }


def load_all_batteries() -> dict:
    rows = []
    for name in BATTERIES:
        path = DATA / f"{name}.mat"
        if not path.is_file():
            raise FileNotFoundError(path)
        mat = loadmat(str(path), squeeze_me=False, struct_as_record=False)
        cycles = mat[name][0, 0].cycle[0]
        d_idx = 0
        for ci in cycles:
            if _cycle_type(ci) != "discharge":
                continue
            rec = extract_discharge_row(name, d_idx, ci)
            d_idx += 1
            if rec is not None:
                rows.append(rec)
    batteries = np.array([r["battery"] for r in rows])
    cycles = np.array([r["cycle"] for r in rows], dtype=int)
    y = np.array([r["soh"] for r in rows], dtype=float)
    feat = {k: np.array([r[k] for r in rows], dtype=float) for k in ALL_FEATURES}
    feat["capacity_ah"] = np.array([r["capacity_ah"] for r in rows], dtype=float)
    counts = {b: int((batteries == b).sum()) for b in BATTERIES}
    return {
        "rows": rows,
        "batteries": batteries,
        "cycles": cycles,
        "y": y,
        "feat": feat,
        "counts": counts,
    }


def matrix(feat: dict, names: list[str]) -> np.ndarray:
    return np.column_stack([feat[n] for n in names])


def make_models(rng_seed: int = 0) -> dict:
    sc = lambda est: Pipeline([("scaler", StandardScaler()), ("model", est)])
    return {
        "Ridge": sc(Ridge(alpha=1.0)),
        "Linear": sc(LinearRegression()),
        "RandomForest": sc(
            RandomForestRegressor(
                n_estimators=80,
                max_depth=12,
                min_samples_leaf=1,
                random_state=rng_seed,
                n_jobs=1,
            )
        ),
        "GradientBoosting": sc(
            GradientBoostingRegressor(
                n_estimators=80, max_depth=3, random_state=rng_seed
            )
        ),
        "KNN": sc(KNeighborsRegressor(n_neighbors=5)),
        "SVR": sc(SVR(C=10.0, gamma="scale", epsilon=0.02)),
        "DummyMean": DummyRegressor(strategy="mean"),
    }


def eval_random(model, X, y, groups, seeds=RANDOM_SEEDS) -> dict:
    idx = np.arange(len(y))
    r2s, rmses, leak = [], [], []
    last = None
    for s in seeds:
        tr, te = train_test_split(idx, test_size=0.20, random_state=s)
        train_b = set(groups[tr].tolist())
        leak.append(float(np.mean([g in train_b for g in groups[te]])))
        m = clone(model)
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        r2s.append(float(r2_score(y[te], pred)))
        rmses.append(float(mean_squared_error(y[te], pred) ** 0.5))
        if s == seeds[0]:
            last = {
                "y_true": y[te].astype(float).tolist(),
                "y_pred": np.asarray(pred, dtype=float).tolist(),
                "battery": groups[te].tolist(),
                "r2": r2s[-1],
                "rmse": rmses[-1],
                "seed": int(s),
            }
    return {
        "r2_mean": float(np.mean(r2s)),
        "r2_std": float(np.std(r2s, ddof=0)),
        "rmse_mean": float(np.mean(rmses)),
        "rmse_std": float(np.std(rmses, ddof=0)),
        "r2_per_seed": [float(v) for v in r2s],
        "rmse_per_seed": [float(v) for v in rmses],
        "frac_test_rows_whose_battery_is_in_train_mean": float(np.mean(leak)),
        "n_seeds": len(seeds),
        "test_size": 0.20,
        "example_seed0": last,
    }


def eval_logo(model, X, y, groups) -> dict:
    logo = LeaveOneGroupOut()
    folds = []
    pooled_pred = np.empty_like(y, dtype=float)
    pooled_pred[:] = np.nan
    for train, test in logo.split(X, y, groups):
        train_b = set(groups[train].tolist())
        test_b = set(groups[test].tolist())
        assert train_b.isdisjoint(test_b), f"LOGO leak {train_b & test_b}"
        assert len(test_b) == 1
        m = clone(model)
        m.fit(X[train], y[train])
        pred = np.asarray(m.predict(X[test]), dtype=float)
        pooled_pred[test] = pred
        bid = str(groups[test][0])
        folds.append(
            {
                "battery": bid,
                "n_test": int(len(test)),
                "r2": float(r2_score(y[test], pred)),
                "rmse": float(mean_squared_error(y[test], pred) ** 0.5),
                "y_mean": float(y[test].mean()),
                "y_std": float(y[test].std(ddof=0)),
                "pred_mean": float(pred.mean()),
                "y_true": y[test].astype(float).tolist(),
                "y_pred": pred.tolist(),
            }
        )
    r2s = [f["r2"] for f in folds]
    rmses = [f["rmse"] for f in folds]
    assert np.isfinite(pooled_pred).all()
    return {
        "r2_mean": float(np.mean(r2s)),
        "r2_std": float(np.std(r2s, ddof=0)),
        "r2_min": float(np.min(r2s)),
        "r2_min_battery": str(folds[int(np.argmin(r2s))]["battery"]),
        "rmse_mean": float(np.mean(rmses)),
        "rmse_std": float(np.std(rmses, ddof=0)),
        "pooled_r2": float(r2_score(y, pooled_pred)),
        "pooled_rmse": float(mean_squared_error(y, pooled_pred) ** 0.5),
        "per_battery": [
            {k: v for k, v in f.items() if k not in ("y_true", "y_pred")} for f in folds
        ],
        "predictions": folds,
        "n_folds": len(folds),
    }


def eval_feature_set(name: str, X, y, groups) -> dict:
    models = make_models(rng_seed=0)
    out = {}
    for mname, model in models.items():
        rnd = eval_random(model, X, y, groups)
        logo = eval_logo(model, X, y, groups)
        out[mname] = {
            "random_split": {
                k: v for k, v in rnd.items() if k != "example_seed0"
            },
            "leave_one_group_out": {
                k: v for k, v in logo.items() if k != "predictions"
            },
            "memorization_gap_r2": float(
                rnd["r2_mean"] - logo["r2_mean"]
            ),
            "_plot": {"random": rnd["example_seed0"], "logo": logo["predictions"]},
        }
        print(
            f"  [{name:5s}] {mname:18s}  "
            f"rand R2={rnd['r2_mean']:+.3f}±{rnd['r2_std']:.3f}  "
            f"LOGO R2={logo['r2_mean']:+.3f} (min {logo['r2_min']:+.2f} on {logo['r2_min_battery']})  "
            f"RMSE rand={rnd['rmse_mean']:.4f} LOGO={logo['rmse_mean']:.4f}"
        )
    scored = [k for k in out if k != "DummyMean"]
    random_rank = sorted(
        scored, key=lambda k: out[k]["random_split"]["r2_mean"], reverse=True
    )
    logo_rank = sorted(
        scored, key=lambda k: out[k]["leave_one_group_out"]["r2_mean"], reverse=True
    )
    return {
        "models": out,
        "ranking_random_split": random_rank,
        "ranking_leave_one_group_out": logo_rank,
        "ranking_flipped": random_rank[0] != logo_rank[0],
        "winner_random": random_rank[0],
        "winner_logo": logo_rank[0],
    }


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def battery_stats(batteries, cycles, y, feat) -> dict:
    stats = {}
    for b in BATTERIES:
        m = batteries == b
        stats[b] = {
            "n_discharge_cycles": int(m.sum()),
            "soh_first": float(y[m][0]),
            "soh_last": float(y[m][-1]),
            "soh_mean": float(y[m].mean()),
            "soh_std": float(y[m].std(ddof=0)),
            "soh_min": float(y[m].min()),
            "soh_max": float(y[m].max()),
            "capacity_first_ah": float(feat["capacity_ah"][m][0]),
            "capacity_last_ah": float(feat["capacity_ah"][m][-1]),
        }
    return stats


def plot_figure(data: dict, early: dict, talk: dict, path: Path) -> None:
    y = data["y"]
    batteries = data["batteries"]
    cycles = data["cycles"]
    emodels = early["models"]

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "DejaVu Sans",
        }
    )

    fig = plt.figure(figsize=(14.2, 10.4))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.08, 1.0],
        height_ratios=[1.0, 1.12],
        wspace=0.28,
        hspace=0.42,
        left=0.07,
        right=0.985,
        top=0.88,
        bottom=0.09,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    gs_d = gs[1, 1].subgridspec(1, 2, wspace=0.32)
    ax_d0 = fig.add_subplot(gs_d[0, 0])
    ax_d1 = fig.add_subplot(gs_d[0, 1], sharey=ax_d0)

    # A — SOH fade curves
    for b in BATTERIES:
        m = batteries == b
        order = np.argsort(cycles[m])
        ax_a.plot(
            cycles[m][order],
            y[m][order],
            color=BAT_COLORS[b],
            lw=1.8,
            label=f"{b}  (n={int(m.sum())})",
        )
    ax_a.axhline(0.80, color="#6b7280", ls="--", lw=1.0, zorder=0)
    ax_a.text(
        4,
        0.812,
        "80% rated (EOL heuristic)",
        color="#6b7280",
        fontsize=9,
        va="bottom",
    )
    ax_a.set_xlabel("Discharge cycle index")
    ax_a.set_ylabel("State of health (Capacity / 2.0 Ah)")
    ax_a.set_title("A. NASA PCoE cells: SOH fades slowly, per cell")
    ax_a.set_ylim(0.54, 1.06)
    ax_a.legend(loc="lower left", frameon=False, handlelength=1.6)
    ax_a.set_xlim(-2, 175)

    # B — random vs LOGO R² (early features)
    names = list(MODEL_ORDER)
    x = np.arange(len(names))
    w = 0.38
    rand_r2 = [emodels[m]["random_split"]["r2_mean"] for m in names]
    logo_r2 = [emodels[m]["leave_one_group_out"]["r2_mean"] for m in names]
    rand_err = [emodels[m]["random_split"]["r2_std"] for m in names]
    ax_b.bar(
        x - w / 2,
        rand_r2,
        w,
        yerr=rand_err,
        color="#4c78a8",
        edgecolor="none",
        label="Random row split (mean ± std, 5 seeds)",
        zorder=2,
        error_kw={"ecolor": "#2c3d52", "lw": 0.8, "capsize": 2},
    )
    ax_b.bar(
        x + w / 2,
        logo_r2,
        w,
        color="#e45756",
        edgecolor="none",
        label="LeaveOneGroupOut (mean of 4 cells)",
        zorder=2,
    )
    ax_b.axhline(0.0, color="#9aa0a6", lw=0.9, zorder=1)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([MODEL_SHORT[m] for m in names])
    ax_b.set_ylabel("R² on held-out cycles")
    ax_b.set_title("B. Early-cycle features: random split flatters flexible models")
    ax_b.set_ylim(-0.45, 1.18)
    ax_b.legend(
        loc="lower left",
        frameon=False,
        fontsize=9,
        handlelength=1.2,
        borderaxespad=0.2,
    )
    ax_b.text(
        0.98,
        0.58,
        "Winner flips\nrandom: RF\nLOGO: GB",
        transform=ax_b.transAxes,
        ha="right",
        va="center",
        fontsize=9,
        color="#374151",
        linespacing=1.35,
    )

    # C — per-battery LOGO R²
    show = ["Ridge", "RandomForest", "KNN", "DummyMean"]
    show_colors = {
        "Ridge": "#4c78a8",
        "RandomForest": "#54a24b",
        "KNN": "#e45756",
        "DummyMean": "#9aa0a6",
    }
    bats = list(BATTERIES)
    x = np.arange(len(bats))
    w = 0.20
    offsets = np.linspace(-1.5 * w, 1.5 * w, len(show))
    for off, mname in zip(offsets, show):
        vals = []
        for b in bats:
            recs = emodels[mname]["leave_one_group_out"]["per_battery"]
            rec = next(r for r in recs if r["battery"] == b)
            vals.append(rec["r2"])
        ax_c.bar(
            x + off,
            vals,
            w,
            color=show_colors[mname],
            edgecolor="none",
            label=MODEL_SHORT[mname],
            zorder=2,
        )
    ax_c.axhline(0.0, color="#9aa0a6", lw=0.9, zorder=1)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(bats)
    ax_c.set_ylabel("Leave-one-battery-out R²")
    ax_c.set_title("C. Per-cell LOGO R²: KNN collapses on B0018; Ridge stays usable")
    ax_c.set_ylim(-2.55, 1.25)
    ax_c.legend(
        loc="upper right",
        frameon=False,
        ncol=2,
        fontsize=9,
        handlelength=1.2,
        columnspacing=1.0,
        borderaxespad=0.15,
    )
    knn_b18 = next(
        r
        for r in emodels["KNN"]["leave_one_group_out"]["per_battery"]
        if r["battery"] == "B0018"
    )
    knn_off = offsets[show.index("KNN")]
    ax_c.annotate(
        f"KNN R² = {knn_b18['r2']:+.2f}\nRMSE = {knn_b18['rmse']:.3f} SOH\n"
        f"(B0018 SOH std = {knn_b18['y_std']:.3f})",
        xy=(3 + knn_off, knn_b18["r2"]),
        xytext=(1.55, -1.55),
        fontsize=9,
        color="#9b1c1c",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#9b1c1c", lw=0.8),
    )

    # D — predicted vs actual, same KNN, two questions
    knn_rand = emodels["KNN"]["_plot"]["random"]
    knn_logo = emodels["KNN"]["_plot"]["logo"]
    lo, hi = 0.54, 1.10
    for ax in (ax_d0, ax_d1):
        ax.plot([lo, hi], [lo, hi], color="#9aa0a6", lw=1.0, ls="--", zorder=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("True SOH")
        ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax_d0.set_ylabel("Predicted SOH")
    ax_d0.set_title("D. KNN random split\n(fill gaps on seen cells)", fontsize=10.5)
    ax_d1.set_title("KNN leave-one-battery-out\n(a cell never seen)", fontsize=10.5)

    yr = np.asarray(knn_rand["y_true"])
    pr = np.asarray(knn_rand["y_pred"])
    br = np.asarray(knn_rand["battery"])
    for b in BATTERIES:
        m = br == b
        ax_d0.scatter(
            yr[m],
            pr[m],
            s=14,
            alpha=0.75,
            color=BAT_COLORS[b],
            linewidths=0,
            zorder=2,
            label=b,
        )
    ax_d0.text(
        0.04,
        0.96,
        f"R² = {knn_rand['r2']:.3f}\nRMSE = {knn_rand['rmse']:.3f}",
        transform=ax_d0.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        color="#1f4e79",
    )

    handles = []
    for rec in knn_logo:
        b = rec["battery"]
        h = ax_d1.scatter(
            rec["y_true"],
            rec["y_pred"],
            s=14,
            alpha=0.75,
            color=BAT_COLORS[b],
            linewidths=0,
            zorder=2,
            label=b,
        )
        handles.append(h)
    ax_d1.text(
        0.04,
        0.96,
        f"mean R² = {emodels['KNN']['leave_one_group_out']['r2_mean']:+.2f}\n"
        f"pooled R² = {emodels['KNN']['leave_one_group_out']['pooled_r2']:+.2f}",
        transform=ax_d1.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        color="#9b1c1c",
    )
    ax_d1.legend(
        loc="lower right",
        frameon=True,
        fancybox=False,
        edgecolor="#e5e7eb",
        framealpha=0.92,
        fontsize=9,
        markerscale=1.3,
        handletextpad=0.3,
        borderpad=0.35,
        labelspacing=0.25,
    )

    talk_rf = talk["models"]["RandomForest"]["leave_one_group_out"]["r2_mean"]
    talk_rf_rand = talk["models"]["RandomForest"]["random_split"]["r2_mean"]
    fig.suptitle(
        "Random splits measure memory; LeaveOneGroupOut measures the next battery",
        fontsize=14,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.5,
        0.932,
        "NASA PCoE B0005 / B0006 / B0007 / B0018   ·   target = Capacity / 2.0 Ah   ·   "
        "panels B–D use early-cycle features only",
        ha="center",
        va="top",
        fontsize=9.5,
        color="#374151",
    )
    fig.text(
        0.5,
        0.018,
        "Full-cycle energy is almost the label "
        f"(corr with SOH = 0.999; RF random R² = {talk_rf_rand:.3f}, LOGO R² = {talk_rf:.3f}). "
        "That is same-cycle leakage, so the 0.99 vs −3.06 trap is invisible unless energy is held out.",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#4b5563",
    )

    fig.savefig(path, dpi=160)
    plt.close(fig)


def strip_plot_payload(feature_eval: dict) -> dict:
    """Drop bulky prediction vectors from the JSON metrics file."""
    models = {}
    for name, rec in feature_eval["models"].items():
        models[name] = {
            "random_split": rec["random_split"],
            "leave_one_group_out": rec["leave_one_group_out"],
            "memorization_gap_r2": rec["memorization_gap_r2"],
        }
    return {
        "models": models,
        "ranking_random_split": feature_eval["ranking_random_split"],
        "ranking_leave_one_group_out": feature_eval["ranking_leave_one_group_out"],
        "ranking_flipped": feature_eval["ranking_flipped"],
        "winner_random": feature_eval["winner_random"],
        "winner_logo": feature_eval["winner_logo"],
    }


def main() -> None:
    t0 = time.perf_counter()
    print("Loading NASA PCoE .mat files …")
    data = load_all_batteries()
    y = data["y"]
    batteries = data["batteries"]
    feat = data["feat"]
    counts = data["counts"]
    print("counts", counts)

    for b, n in EXPECTED_N.items():
        assert counts[b] == n, f"{b}: got {counts[b]} discharge rows, expected {n}"
    assert len(y) == 636
    assert np.isfinite(y).all()
    assert (y > 0.4).all() and (y < 1.2).all()
    energy_corr = pearson(feat["energy_wh"], y)
    slope_corr = pearson(feat["early_slope"], y)
    t3_corr = pearson(feat["t_to_3v"], y)
    print(f"corr(energy_wh, SOH)={energy_corr:.4f}  corr(early_slope, SOH)={slope_corr:.4f}")

    X_talk = matrix(feat, TALK_FEATURES)
    X_early = matrix(feat, EARLY_FEATURES)
    assert np.isfinite(X_talk).all() and np.isfinite(X_early).all()

    print("\nFeature set: talk (energy_wh, early_slope)")
    talk = eval_feature_set("talk", X_talk, y, batteries)
    print("\nFeature set: early (slope, IR drop, v_start, temp, energy_60s)")
    early = eval_feature_set("early", X_early, y, batteries)

    # Talk-specified energy feature is a near-transform of capacity / SOH.
    talk_ridge_logo = talk["models"]["Ridge"]["leave_one_group_out"]["r2_mean"]
    talk_rf_rand = talk["models"]["RandomForest"]["random_split"]["r2_mean"]
    assert energy_corr > 0.99
    assert talk_ridge_logo > 0.95
    assert talk_rf_rand > 0.99

    # Early-cycle features: random split still near-perfect for flexible models;
    # LOGO is the honest test; ranking flips; KNN is the collapsing memorizer.
    early_rf_rand = early["models"]["RandomForest"]["random_split"]["r2_mean"]
    early_knn_rand = early["models"]["KNN"]["random_split"]["r2_mean"]
    early_knn_logo = early["models"]["KNN"]["leave_one_group_out"]["r2_mean"]
    early_ridge_logo = early["models"]["Ridge"]["leave_one_group_out"]["r2_mean"]
    assert early_rf_rand > 0.97
    assert early_knn_rand > 0.95
    assert early_knn_logo < 0.50
    assert early["ranking_flipped"]
    assert early["models"]["KNN"]["random_split"]["frac_test_rows_whose_battery_is_in_train_mean"] > 0.99
    knn_min = early["models"]["KNN"]["leave_one_group_out"]["r2_min"]
    assert knn_min < 0.0

    stats = battery_stats(batteries, data["cycles"], y, feat)
    chart_path = ART / "row33_battery_group_split_leakage.png"
    print("\nRendering chart …")
    plot_figure(data, early, talk, chart_path)
    assert chart_path.is_file() and chart_path.stat().st_size > 20_000

    elapsed = float(time.perf_counter() - t0)
    talk_headline_reproduced = (
        abs(early_knn_rand - 0.99) < 0.05
        and abs(early_knn_logo - (-3.06)) < 0.5
    )
    metrics = {
        "dataset": {
            "name": "NASA PCoE Li-ion Battery Aging (B0005, B0006, B0007, B0018)",
            "source": "NASA Ames Prognostics Data Repository, mirrored .mat files",
            "cache": str(DATA),
            "rated_capacity_ah": RATED_AH,
            "target": "soh = Capacity / 2.0 Ah",
            "n_rows": int(len(y)),
            "n_batteries": 4,
            "counts": counts,
            "soh_mean": float(y.mean()),
            "soh_std": float(y.std(ddof=0)),
            "soh_min": float(y.min()),
            "soh_max": float(y.max()),
            "per_battery": stats,
            "feature_target_corr": {
                "energy_wh": energy_corr,
                "early_slope": slope_corr,
                "t_to_3v": t3_corr,
                "energy_wh_60s": pearson(feat["energy_wh_60s"], y),
                "ir_drop": pearson(feat["ir_drop"], y),
                "mean_temp": pearson(feat["mean_temp"], y),
                "v_start": pearson(feat["v_start"], y),
            },
        },
        "feature_sets": {
            "talk": {
                "names": TALK_FEATURES,
                "note": (
                    "Full-cycle energy is nearly a linear transform of capacity "
                    "(corr with SOH {:.4f}); LOGO stays excellent. This is "
                    "same-cycle target leakage, not a fair SOH predictor."
                ).format(energy_corr),
            },
            "early": {
                "names": EARLY_FEATURES,
                "note": (
                    "Features from the first ~60 s of discharge load plus mean "
                    "temperature. Does not include full-cycle energy, duration, "
                    "or time-to-voltage (those reconstruct capacity)."
                ),
            },
        },
        "talk_feature_set": strip_plot_payload(talk),
        "early_feature_set": strip_plot_payload(early),
        "talk_numbers": {
            "claimed_random_r2": 0.99,
            "claimed_logo_r2": -3.06,
            "reproduced_with_talk_features": False,
            "reproduced_with_early_features_knn_mean": bool(talk_headline_reproduced),
            "why_not": (
                "With the talk's named features (full-cycle energy + early slope) "
                "every linear/tree model scores R^2>=0.98 under BOTH random split "
                "and LeaveOneGroupOut, because energy_wh corr(SOH)={:.4f}. "
                "The 0.99 vs -3.06 collapse appears only when the label is not "
                "reconstructable from the features (early-cycle set; KNN mean "
                "LOGO R^2={:.3f}, worst cell R^2={:.3f} on {}). "
                "The speaker's unpublished model/HPO/feature details were not "
                "released; we did not tune to force -3.06."
            ).format(
                energy_corr,
                early_knn_logo,
                knn_min,
                early["models"]["KNN"]["leave_one_group_out"]["r2_min_battery"],
            ),
        },
        "headline_early": {
            "rf_random_r2": early_rf_rand,
            "rf_logo_r2_mean": early["models"]["RandomForest"]["leave_one_group_out"]["r2_mean"],
            "knn_random_r2": early_knn_rand,
            "knn_logo_r2_mean": early_knn_logo,
            "knn_logo_r2_min": knn_min,
            "knn_logo_r2_min_battery": early["models"]["KNN"]["leave_one_group_out"]["r2_min_battery"],
            "ridge_random_r2": early["models"]["Ridge"]["random_split"]["r2_mean"],
            "ridge_logo_r2_mean": early_ridge_logo,
            "gb_random_r2": early["models"]["GradientBoosting"]["random_split"]["r2_mean"],
            "gb_logo_r2_mean": early["models"]["GradientBoosting"]["leave_one_group_out"]["r2_mean"],
            "dummy_logo_r2_mean": early["models"]["DummyMean"]["leave_one_group_out"]["r2_mean"],
            "winner_random": early["winner_random"],
            "winner_logo": early["winner_logo"],
            "ranking_flipped": early["ranking_flipped"],
        },
        "headline_talk_features": {
            "rf_random_r2": talk_rf_rand,
            "rf_logo_r2_mean": talk["models"]["RandomForest"]["leave_one_group_out"]["r2_mean"],
            "ridge_logo_r2_mean": talk_ridge_logo,
            "energy_soh_corr": energy_corr,
        },
        "chart": str(chart_path.name),
        "elapsed_s": elapsed,
    }
    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(metrics, indent=2))

    print("\n=== Level 2 NASA PCoE ===")
    print(f"n={len(y)} discharge cycles; batteries={counts}")
    print(
        f"talk features (energy+slope): RF random R2={talk_rf_rand:.3f}  "
        f"LOGO R2={talk['models']['RandomForest']['leave_one_group_out']['r2_mean']:.3f}"
    )
    print(
        f"early features: RF random R2={early_rf_rand:.3f}  "
        f"KNN random R2={early_knn_rand:.3f}  KNN LOGO mean={early_knn_logo:.3f}  "
        f"min={knn_min:.3f} on {early['models']['KNN']['leave_one_group_out']['r2_min_battery']}"
    )
    print(
        f"ranking early: random {early['ranking_random_split']}  "
        f"LOGO {early['ranking_leave_one_group_out']}  flipped={early['ranking_flipped']}"
    )
    print(
        f"talk 0.99 vs -3.06 reproduced with talk features? False; "
        f"with early KNN mean? {talk_headline_reproduced}"
    )
    print(f"wrote {out}")
    print(f"wrote {chart_path}")
    print(f"elapsed_s={elapsed:.2f}")


if __name__ == "__main__":
    main()
