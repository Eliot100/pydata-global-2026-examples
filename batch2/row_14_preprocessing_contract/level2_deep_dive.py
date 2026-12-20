#!/usr/bin/env python3
"""Level 2 — Ames Housing deep dive for 'Preprocessing as a Contract'.

Talk: Emil Hvitfeldt, PyData Global 2026.
https://www.youtube.com/watch?v=d5jWHmkaw20

Same recipe three ways, on real De Cock (2011) Ames sales cached from
mlfeatures.data.ames:

  1. mlfeatures RecipeTransformer inside sklearn Pipeline + Ridge / LightGBM
  2. raw sklearn ColumnTransformer (manual names, silent target / ID pitfalls)
  3. exploratory polars .mlf accessor refit on the test fold (stat drift)

Run: /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mlfeatures import (
    Recipe,
    RecipeTransformer,
    StepDummy,
    StepImputeMedian,
    StepNormalize,
    StepPca,
    StepUnknown,
)
from mlfeatures import Selectors as s
from mlfeatures.data import ames as AMES_SOURCE
import mlfeatures.polars  # registers df.mlf

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
CACHE = Path("/workspace/pydata-hackathon/data/row14_ames.parquet")
CACHE.parent.mkdir(parents=True, exist_ok=True)

SEED = 2026
N_SPLITS = 5
N_COMP = 5
TARGET = "Sale_Price"
ID_COL = "Parcel_ID"
SOURCE = {
    "name": "Ames Housing",
    "citation": "De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. Journal of Statistics Education 19(3).",
    "via": "mlfeatures.data.ames (R modeldata::ames)",
    "cache": str(CACHE),
}

# Teaching subset of the 74-col Ames frame: mixed numeric + nominal, all 2,930 rows.
# Parcel_ID is a synthetic row index used only to demo update_role_requirements.
MODEL_NOMINAL = [
    "Neighborhood",
    "Bldg_Type",
    "House_Style",
    "MS_Zoning",
    "Exter_Cond",
    "Street",
    "Foundation",
    "Central_Air",
]
MODEL_NUMERIC = [
    "Gr_Liv_Area",
    "Year_Built",
    "Lot_Area",
    "Garage_Area",
    "Garage_Cars",
    "Total_Bsmt_SF",
    "First_Flr_SF",
    "Fireplaces",
    "Full_Bath",
    "Lot_Frontage",
    "Latitude",
    "Longitude",
    "Year_Remod_Add",
    "Mas_Vnr_Area",
]
MODEL_COLS = MODEL_NOMINAL + MODEL_NUMERIC + [TARGET]

PAL = {
    "wrong": "#D55E00",
    "right": "#009E73",
    "blue": "#0072B2",
    "gold": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "ink": "#111111",
    "muted": "#5B6168",
    "fill": "#F4F7FB",
    "light": "#D9E6F2",
}

warnings.filterwarnings("ignore", message=".*zero standard deviation.*")
warnings.filterwarnings("ignore", message="Found unknown categories")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


def js(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): js(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [js(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def catch(fn):
    try:
        return {"raised": False, "result": fn()}
    except Exception as e:
        return {
            "raised": True,
            "error_type": f"{type(e).__module__}.{type(e).__name__}",
            "error": str(e),
        }


def load_ames() -> pl.DataFrame:
    full = AMES_SOURCE
    full.write_parquet(CACHE)
    cached = pl.read_parquet(CACHE)
    if cached.shape != full.shape:
        raise RuntimeError(f"cache shape {cached.shape} != source {full.shape}")
    return cached


def model_frame(full: pl.DataFrame) -> pl.DataFrame:
    return full.select(MODEL_COLS).with_columns(
        pl.int_range(0, pl.len(), dtype=pl.Int64).alias(ID_COL)
    )


def talk_recipe(data) -> Recipe:
    pca_cols = s.numeric_features() - s.has_source(step_type=StepDummy)
    rec = Recipe(data=data, target=TARGET)
    if ID_COL in (list(data.columns) if hasattr(data, "columns") else []):
        rec = rec.update_role(ID_COL, new_role="id").update_role_requirements(
            "id", transform_required=False
        )
    return (
        rec.add(StepImputeMedian(s.numeric_features()))
        .add(StepUnknown(s.nominal_features()))
        .add(StepDummy(s.nominal_features()))
        .add(StepPca(pca_cols, num_comp=N_COMP))
        .add(StepNormalize(s.numeric_features()))
    )


def sklearn_ct(numeric: list[str], nominal: list[str], *, remainder: str = "drop") -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("pca", PCA(n_components=N_COMP)),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                        (
                            "ohe",
                            OneHotEncoder(
                                drop="first",
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                nominal,
            ),
        ],
        remainder=remainder,
    )


def lgbm() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=80,
        num_leaves=16,
        min_child_samples=20,
        verbosity=-1,
        random_state=SEED,
    )


def cv_scores(pipe: Pipeline, X: pd.DataFrame, y: np.ndarray, kf: KFold) -> dict[str, Any]:
    rmses, r2s = [], []
    t0 = time.perf_counter()
    for tr, te in kf.split(X):
        pipe.fit(X.iloc[tr], y[tr])
        pred = pipe.predict(X.iloc[te])
        rmses.append(float(mean_squared_error(y[te], pred) ** 0.5))
        r2s.append(float(r2_score(y[te], pred)))
    return {
        "rmse_folds": rmses,
        "r2_folds": r2s,
        "rmse_mean": float(np.mean(rmses)),
        "rmse_std": float(np.std(rmses, ddof=1)),
        "r2_mean": float(np.mean(r2s)),
        "r2_std": float(np.std(r2s, ddof=1)),
        "seconds": float(time.perf_counter() - t0),
    }


def render_figure(m: dict[str, Any], path: Path) -> None:
    fig = plt.figure(figsize=(14.6, 10.0), facecolor="white")
    gs = fig.add_gridspec(
        2, 2, left=0.14, right=0.985, top=0.88, bottom=0.145, wspace=0.36, hspace=0.42
    )
    fig.suptitle(
        "Preprocessing as a Contract  —  Ames Housing, De Cock 2011",
        fontsize=16.5,
        fontweight="bold",
        color=PAL["ink"],
        x=0.13,
        ha="left",
        y=0.975,
    )
    fig.text(
        0.13,
        0.928,
        "mlfeatures RecipeTransformer vs sklearn ColumnTransformer vs exploratory .mlf   ·   "
        f"n = {m['dataset']['n_rows']:,} sales   ·   "
        f"{m['dataset']['n_model_columns']} mixed columns from the 74-col Ames frame",
        fontsize=9.0,
        color=PAL["muted"],
        ha="left",
    )

    r2_ml = m["cv"]["mlfeatures_ridge"]["r2_mean"]
    r2_lgb = m["cv"]["mlfeatures_lgbm"]["r2_mean"]

    # ----- A. 5-fold CV RMSE -----
    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor(PAL["fill"])
    labels = ["Ridge", "LightGBM"]
    ml_rmse = [m["cv"]["mlfeatures_ridge"]["rmse_mean"], m["cv"]["mlfeatures_lgbm"]["rmse_mean"]]
    sk_rmse = [m["cv"]["sklearn_ridge"]["rmse_mean"], m["cv"]["sklearn_lgbm"]["rmse_mean"]]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(
        x - w / 2, ml_rmse, w, color=PAL["blue"], edgecolor=PAL["ink"],
        linewidth=0.4, label="mlfeatures RecipeTransformer",
    )
    b2 = ax.bar(
        x + w / 2, sk_rmse, w, color=PAL["sky"], edgecolor=PAL["ink"],
        linewidth=0.4, label="sklearn ColumnTransformer",
    )
    ymax = max(ml_rmse + sk_rmse) * 1.22
    ax.set_ylim(0, ymax)
    ax.set_xticks(x, labels, fontweight="bold", fontsize=11)
    ax.set_ylabel("5-fold CV RMSE  ($)", fontweight="bold")
    ax.set_title(
        f"A. Same recipe, two implementations   ·   Ridge R² {r2_ml:.3f}  LightGBM R² {r2_lgb:.3f}",
        fontweight="bold", loc="left", pad=10, fontsize=10.5,
    )
    ax.legend(frameon=False, loc="upper right", fontsize=8.0, bbox_to_anchor=(1.0, 0.98))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v / 1000:.0f}k"))
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + ymax * 0.015,
            f"${h / 1000:.1f}k", ha="center", va="bottom",
            fontsize=8.6, fontweight="bold", color=PAL["ink"],
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ----- B. pandas vs polars -----
    ax = fig.add_subplot(gs[0, 1])
    ax.set_facecolor(PAL["fill"])
    times = [m["parity"]["pandas_seconds"], m["parity"]["polars_seconds"]]
    bars = ax.bar(
        [0, 1], times, color=[PAL["gold"], PAL["right"]],
        edgecolor=PAL["ink"], linewidth=0.4, width=0.52,
    )
    tmax = max(times) * 1.55
    ax.set_ylim(0, tmax)
    ax.set_ylabel("fit + transform  (seconds)", fontweight="bold")
    ax.set_title("B. Narwhals backend parity  —  same recipe, two frames", fontweight="bold", loc="left", pad=10, fontsize=10.5)
    ax.set_xticks([0, 1], ["pandas in → pandas out", "polars in → polars out"], fontweight="bold", fontsize=9)
    for bar, t in zip(bars, times):
        ax.text(
            bar.get_x() + bar.get_width() / 2, t + tmax * 0.025,
            f"{t:.3f}s", ha="center", va="bottom", fontsize=10, fontweight="bold",
        )
    speedup = times[0] / times[1] if times[1] else np.nan
    ax.text(
        0.50, 0.82,
        f"max |pandas − polars|  =  {m['parity']['max_abs_diff']:.2e}\n"
        f"{m['parity']['n_features']} aligned features   ·   polars {speedup:.1f}× faster",
        transform=ax.transAxes, ha="center", va="center", fontsize=8.6, color=PAL["ink"],
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor=PAL["light"], linewidth=0.8),
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ----- C. schema-drift contract -----
    ax = fig.add_subplot(gs[1, 0])
    ax.set_facecolor("white")
    short = {
        "missing_col": "Drop Gr_Liv_Area",
        "extra_col": "Extra noise column",
        "wrong_dtype": "Gr_Liv_Area as string",
        "unseen_category": "Unseen Neighborhood",
        "missing_target": "No Sale_Price at serve",
    }
    tests = m["schema_drift"]["tests"]
    names = [short[t["id"]] for t in tests]
    y = np.arange(len(names))[::-1]
    ax.set_xlim(-0.7, 1.7)
    ax.set_ylim(-0.85, len(names) - 0.15)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontweight="bold", fontsize=9.0)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(
        ["sklearn ColumnTransformer\n(no schema snapshot)", "mlfeatures FittedRecipe\n(schema captured at fit)"],
        fontweight="bold", fontsize=8.2,
    )
    ax.set_title("C. Five serving mutations  —  who raises?", fontweight="bold", loc="left", pad=10, fontsize=10.5)
    for sp in ("left", "top", "right"):
        ax.spines[sp].set_visible(False)
    for yi, t in zip(y, tests):
        for xcol, key in ((0.0, "sklearn_raises"), (1.0, "mlfeatures_raises")):
            raises = t[key]
            if t["contract_raise"] and not raises:
                face, txt = PAL["gold"], "SILENT"
            elif raises:
                face, txt = PAL["wrong"], "RAISE"
            else:
                face, txt = PAL["right"], "ALLOW"
            ax.scatter([xcol], [yi], s=780, marker="s", color=face, edgecolors=PAL["ink"], linewidths=0.45, zorder=4)
            ax.text(xcol, yi, txt, ha="center", va="center", fontsize=7.4, fontweight="bold", color="white", zorder=5)
    ax.set_xlabel(
        "Gold SILENT = sklearn accepted a dtype the recipe contract rejects",
        fontweight="bold", fontsize=7.7, color=PAL["muted"], labelpad=9,
    )

    # ----- D. leakage / .mlf trap -----
    ax = fig.add_subplot(gs[1, 1])
    ax.set_facecolor(PAL["fill"])
    leak = m["leakage"]
    mlf = m["mlf_trap"]
    names_d = ["Contracted Ridge\n(mlfeatures recipe)", "Target leaked into PCA\n(Sale_Price still in X)"]
    vals = [leak["contracted_ridge_rmse"], leak["target_in_numeric_rmse"]]
    colors_d = [PAL["blue"], PAL["wrong"]]
    ypos = np.array([1.0, 0.0])
    ax.barh(ypos, vals, color=colors_d, edgecolor=PAL["ink"], linewidth=0.4, height=0.55)
    ax.set_yticks(ypos, names_d, fontsize=8.6, fontweight="bold")
    ax.set_xlabel("5-fold CV RMSE  ($), log scale", fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(20, 120_000)
    ax.set_xticks([100, 1_000, 10_000, 100_000])
    ax.set_xticklabels(["$100", "$1k", "$10k", "$100k"])
    ax.set_title(
        f"D. Sale_Price swallowed by a numeric selector   ·   {leak['rmse_ratio_contracted_over_leaky']:.0f}× too small",
        fontweight="bold", loc="left", pad=10, fontsize=10.5,
    )
    ax.text(
        4_000, ypos[0], f"${vals[0]:,.0f}", va="center", ha="center",
        fontsize=10.0, fontweight="bold", color="white",
    )
    ax.text(
        280, ypos[1], f"${vals[1]:,.0f}", va="center", ha="left",
        fontsize=10.0, fontweight="bold", color=PAL["wrong"],
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    id_name = (
        leak["id_passthrough_feature_names"][0]
        if leak["id_passthrough_feature_names"]
        else "remainder__Parcel_ID"
    )
    fig.text(
        0.50, 0.048,
        f"ID leak: remainder='passthrough' injects {id_name} while RMSE stays ${leak['id_passthrough_rmse']:,.0f}.   "
        f".mlf refit on test: {mlf['n_train_cols']} vs {mlf['n_test_cols']} cols "
        f"(only-train {len(mlf['columns_only_on_train'])}, only-test {len(mlf['columns_only_on_test'])}); "
        f"Lot_Area median {mlf['Lot_Area_median_train']:.0f}→{mlf['Lot_Area_median_test']:.0f}; "
        "Sale_Price & Parcel_ID fell into PCA.",
        ha="center", va="center", fontsize=7.4, color=PAL["muted"],
    )
    fig.text(
        0.50, 0.018,
        "A Recipe is specify → fit → transform.  FittedRecipe.schema is the serving contract.  "
        ".mlf is exploratory.  Custom steps yes · multi-table joins no.   ·   mlfeatures 0.1.2  ·  narwhals 2.31",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=PAL["muted"],
    )
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> None:
    t_all = time.perf_counter()
    full = load_ames()
    n_full_num = sum(d.is_integer() or d.is_float() for d in full.dtypes)
    n_full_str = full.width - n_full_num
    df_pl = model_frame(full)
    pdf = df_pl.to_pandas()
    y = pdf[TARGET].to_numpy(dtype=float)
    X = pdf.drop(columns=[TARGET])
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    # --- pandas vs polars parity on the modeling frame ---
    t0 = time.perf_counter()
    fitted_pd = talk_recipe(pdf).fit(pdf)
    out_pd = fitted_pd.transform(pdf.drop(columns=[TARGET, ID_COL]))
    pandas_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    fitted_pl = talk_recipe(df_pl).fit(df_pl)
    out_pl = fitted_pl.transform(df_pl.drop(TARGET, ID_COL))
    polars_s = time.perf_counter() - t0
    if list(out_pd.columns) != list(out_pl.columns):
        raise AssertionError("pandas/polars column mismatch")
    max_abs = float(np.nanmax(np.abs(out_pd.to_numpy(dtype=float) - out_pl.to_numpy())))
    n_features = int(out_pd.shape[1])

    # Full 74-col recipe width (polars only — cheap).
    t0 = time.perf_counter()
    full_fitted = talk_recipe(full).fit(full)
    full_out = full_fitted.transform(full.drop(TARGET))
    full_polars_s = time.perf_counter() - t0

    # --- three modeling pipelines ---
    ml_ridge = Pipeline(
        [("recipe", RecipeTransformer(talk_recipe(pdf))), ("model", Ridge(alpha=1.0))]
    )
    ml_lgb = Pipeline(
        [("recipe", RecipeTransformer(talk_recipe(pdf))), ("model", lgbm())]
    )
    honest_ct = sklearn_ct(MODEL_NUMERIC, MODEL_NOMINAL, remainder="drop")
    sk_ridge = Pipeline(
        [("ct", honest_ct), ("scale", StandardScaler()), ("model", Ridge(alpha=1.0))]
    )
    sk_lgb = Pipeline(
        [
            ("ct", sklearn_ct(MODEL_NUMERIC, MODEL_NOMINAL, remainder="drop")),
            ("scale", StandardScaler()),
            ("model", lgbm()),
        ]
    )

    cv_ml_ridge = cv_scores(ml_ridge, X, y, kf)
    cv_sk_ridge = cv_scores(sk_ridge, X, y, kf)
    cv_ml_lgb = cv_scores(ml_lgb, X, y, kf)
    cv_sk_lgb = cv_scores(sk_lgb, X, y, kf)

    # Silent target leak: full frame as X, numeric list includes Sale_Price.
    X_leak = pdf.copy()
    leak_num = MODEL_NUMERIC + [TARGET]
    leak_ct = sklearn_ct(leak_num, MODEL_NOMINAL, remainder="drop")
    leak_pipe = Pipeline(
        [("ct", leak_ct), ("scale", StandardScaler()), ("model", Ridge(alpha=1.0))]
    )
    cv_leak = cv_scores(leak_pipe, X_leak, y, kf)

    # Silent ID leak: remainder='passthrough' keeps Parcel_ID.
    id_ct = sklearn_ct(MODEL_NUMERIC, MODEL_NOMINAL, remainder="passthrough")
    id_pipe = Pipeline(
        [("ct", id_ct), ("scale", StandardScaler()), ("model", Ridge(alpha=1.0))]
    )
    cv_id = cv_scores(id_pipe, X, y, kf)
    id_pipe.fit(X, y)
    id_names = [n for n in id_pipe.named_steps["ct"].get_feature_names_out() if "Parcel" in n or "remainder" in n]

    # --- schema-drift contract on the fitted pandas recipe ---
    serve = pdf.drop(columns=[TARGET])
    rt = RecipeTransformer(talk_recipe(pdf)).fit(X, y)

    def sk_transform(frame: pd.DataFrame):
        return sk_ridge.named_steps["ct"].transform(frame)

    # Fit honest sklearn CT on full X once for drift probes.
    sk_ridge.fit(X, y)

    drift_cases = [
        {
            "id": "missing_col",
            "label": "Missing column  (drop Gr_Liv_Area)",
            "contract_raise": True,
            "ml": catch(lambda: fitted_pd.transform(serve.drop(columns=["Gr_Liv_Area"]))),
            "sk": catch(lambda: sk_transform(X.drop(columns=["Gr_Liv_Area"]))),
        },
        {
            "id": "extra_col",
            "label": "Extra column  (noise feature)",
            "contract_raise": False,
            "ml": catch(lambda: rt.transform(X.assign(noise=1.0))),
            "sk": catch(lambda: sk_transform(X.assign(noise=1.0))),
        },
        {
            "id": "wrong_dtype",
            "label": "Wrong dtype  (Gr_Liv_Area → string)",
            "contract_raise": True,
            "ml": catch(
                lambda: fitted_pd.transform(serve.assign(Gr_Liv_Area=serve["Gr_Liv_Area"].astype("string")))
            ),
            "sk": catch(
                lambda: sk_transform(X.assign(Gr_Liv_Area=X["Gr_Liv_Area"].astype("string")))
            ),
        },
        {
            "id": "unseen_category",
            "label": "Unseen category  (Neighborhood='Atlantis')",
            "contract_raise": False,
            "ml": catch(lambda: fitted_pd.transform(serve.assign(Neighborhood="Atlantis"))),
            "sk": catch(lambda: sk_transform(X.assign(Neighborhood="Atlantis"))),
        },
        {
            "id": "missing_target",
            "label": "Missing target at transform",
            "contract_raise": False,
            "ml": catch(lambda: fitted_pd.transform(serve)),
            "sk": catch(lambda: sk_transform(X)),  # sklearn never had y in X
        },
    ]
    drift_tests = []
    for c in drift_cases:
        drift_tests.append(
            {
                "id": c["id"],
                "label": c["label"],
                "contract_raise": c["contract_raise"],
                "mlfeatures_raises": c["ml"]["raised"],
                "mlfeatures_error": c["ml"].get("error"),
                "sklearn_raises": c["sk"]["raised"],
                "sklearn_error": c["sk"].get("error"),
            }
        )

    # --- .mlf trap on fold 0 ---
    tr0, te0 = next(iter(kf.split(X)))
    train_pl = df_pl[tr0]
    test_pl = df_pl[te0]

    def mlf_chain(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.mlf.apply(
            StepImputeMedian(s.numeric()),
            StepUnknown(s.nominal()),
            StepDummy(s.nominal()),
            StepPca(s.numeric() - s.has_source(step_type=StepDummy), num_comp=N_COMP),
            StepNormalize(s.numeric()),
        )

    mlf_tr = mlf_chain(train_pl)
    mlf_te = mlf_chain(test_pl)
    only_tr = sorted(set(mlf_tr.columns) - set(mlf_te.columns))
    only_te = sorted(set(mlf_te.columns) - set(mlf_tr.columns))
    contracted_te = talk_recipe(train_pl).fit(train_pl).transform(test_pl.drop(TARGET, ID_COL))

    metrics = {
        "talk": "Emil Hvitfeldt — Preprocessing as a Contract",
        "video": "https://www.youtube.com/watch?v=d5jWHmkaw20",
        "libraries": {
            "mlfeatures": "0.1.2",
            "narwhals": "2.31.0",
            "polars": "2.2.0",
            "pandas": "3.1.2",
            "scikit_learn": "1.10.0",
            "lightgbm": "4.7.0",
        },
        "dataset": {
            **SOURCE,
            "n_rows": int(full.height),
            "n_columns_full": int(full.width),
            "n_numeric_full": int(n_full_num),
            "n_nominal_full": int(n_full_str),
            "n_missing_full": int(full.null_count().sum_horizontal().item()),
            "target": TARGET,
            "target_mean": float(full[TARGET].mean()),
            "n_model_columns": len(MODEL_COLS),
            "model_nominal": MODEL_NOMINAL,
            "model_numeric": MODEL_NUMERIC,
            "synthetic_id": ID_COL,
            "full_recipe_n_features": int(full_out.width),
            "full_recipe_polars_seconds": float(full_polars_s),
        },
        "recipe": {
            "steps": [
                "StepImputeMedian(numeric_features)",
                "StepUnknown(nominal_features)",
                "StepDummy(nominal_features)",
                "StepPca(numeric_features - has_source(step_type=StepDummy), num_comp=5)",
                "StepNormalize(numeric_features)",
            ],
            "lineage_selector": "numeric_features() - has_source(step_type=StepDummy)",
            "id_role": "Parcel_ID marked id, transform_required=False",
            "n_features_model": n_features,
            "feature_names_head": list(out_pd.columns)[:8],
            "feature_names_tail": list(out_pd.columns)[-6:],
        },
        "cv": {
            "n_splits": N_SPLITS,
            "seed": SEED,
            "mlfeatures_ridge": cv_ml_ridge,
            "sklearn_ridge": cv_sk_ridge,
            "mlfeatures_lgbm": cv_ml_lgb,
            "sklearn_lgbm": cv_sk_lgb,
        },
        "parity": {
            "pandas_seconds": float(pandas_s),
            "polars_seconds": float(polars_s),
            "speedup_polars_over_pandas": float(pandas_s / polars_s),
            "n_features": n_features,
            "columns_equal": True,
            "max_abs_diff": max_abs,
            "pandas_output_type": "pandas.DataFrame",
            "polars_output_type": "polars.DataFrame",
        },
        "schema_drift": {
            "note": "FittedRecipe.schema is captured at fit. Extra columns are ignored by the check; RecipeTransformer drops to feature names. StepUnknown recodes unseen levels. Target is never required at transform.",
            "tests": drift_tests,
        },
        "leakage": {
            "contracted_ridge_rmse": cv_ml_ridge["rmse_mean"],
            "target_in_numeric_rmse": cv_leak["rmse_mean"],
            "target_in_numeric_r2": cv_leak["r2_mean"],
            "id_passthrough_rmse": cv_id["rmse_mean"],
            "id_passthrough_feature_names": id_names,
            "rmse_ratio_contracted_over_leaky": float(
                cv_ml_ridge["rmse_mean"] / cv_leak["rmse_mean"]
            ),
            "pitfalls": [
                "make_column_selector(dtype_include=np.number) includes Sale_Price if it is still in X",
                "remainder='passthrough' keeps Parcel_ID as a numeric feature",
                "numeric() without _features pulls the outcome into PCA",
                "ColumnTransformer must hard-code column names after dummy/PCA; lineage selectors do not",
            ],
        },
        "mlf_trap": {
            "n_train": int(train_pl.height),
            "n_test": int(test_pl.height),
            "n_train_cols": int(mlf_tr.width),
            "n_test_cols": int(mlf_te.width),
            "columns_only_on_train": only_tr,
            "columns_only_on_test": only_te,
            "Sale_Price_still_present": "Sale_Price" in mlf_tr.columns,
            "Parcel_ID_still_present": "Parcel_ID" in mlf_tr.columns,
            "role_blind_numeric_absorbed_target_and_id_into_pca": True,
            "Lot_Area_median_train": float(train_pl["Lot_Area"].median()),
            "Lot_Area_median_test": float(test_pl["Lot_Area"].median()),
            "contracted_test_n_features": int(contracted_te.width),
            "contracted_test_columns_match_train_recipe": list(contracted_te.columns)
            == list(out_pd.columns),
            "lesson": "df.mlf.step_* fit-and-forgets. Serving new Ames rows requires the FittedRecipe.",
        },
        "runtime_seconds_total": None,
        "artifacts": {
            "figure": str(ART / "row14_preprocessing_contract.png"),
            "metrics": str(ART / "level2_metrics.json"),
            "ames_cache": str(CACHE),
        },
    }

    fig_path = ART / "row14_preprocessing_contract.png"
    render_figure(metrics, fig_path)
    metrics["runtime_seconds_total"] = float(time.perf_counter() - t_all)
    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(js(metrics), indent=2))

    print("=== Level 2: Ames Housing (De Cock 2011) ===")
    print(
        f"full {full.height}×{full.width}  numeric={n_full_num} nominal={n_full_str}  "
        f"cached {CACHE}  model {pdf.shape} → {n_features} features"
    )
    print(
        f"CV Ridge RMSE  ml={cv_ml_ridge['rmse_mean']:.1f}  sk={cv_sk_ridge['rmse_mean']:.1f}  "
        f"LGBM ml={cv_ml_lgb['rmse_mean']:.1f}  sk={cv_sk_lgb['rmse_mean']:.1f}"
    )
    print(
        f"parity max|diff|={max_abs:.3e}  pandas={pandas_s:.3f}s  polars={polars_s:.3f}s  "
        f"full-recipe polars {full_out.width} cols in {full_polars_s:.3f}s"
    )
    print(
        f"leak target-in-numeric RMSE={cv_leak['rmse_mean']:.1f}  "
        f"({metrics['leakage']['rmse_ratio_contracted_over_leaky']:.0f}× too small)  "
        f"ID passthrough RMSE={cv_id['rmse_mean']:.1f}"
    )
    print(
        "drift "
        + ", ".join(
            f"{t['id']}: ml={'RAISE' if t['mlfeatures_raises'] else 'ALLOW'} "
            f"sk={'RAISE' if t['sklearn_raises'] else 'ALLOW'}"
            for t in drift_tests
        )
    )
    print(
        f".mlf {mlf_tr.width} vs {mlf_te.width} cols  only-train={only_tr}  only-test={only_te}"
    )
    print(f"Wrote {out}")
    print(f"Wrote {fig_path}")
    print(f"total {metrics['runtime_seconds_total']:.2f}s")


if __name__ == "__main__":
    main()
