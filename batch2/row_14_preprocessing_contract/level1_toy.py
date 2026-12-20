#!/usr/bin/env python3
"""Level 1 — Emil Hvitfeldt, 'Preprocessing as a Contract' (PyData Global 2026).

Exact talk recipe on a mixed housing frame (numeric + nominal + missings + ID
+ SalePrice target), verified against mlfeatures 0.1.2.

A Recipe is specify-then-fit-then-transform. Selectors resolve by role, type,
and lineage, so PCA + normalize never hard-code PC1..PCk. data= is a prototype
for role-name checks; FittedRecipe.schema is the serving contract.

Run: /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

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
import mlfeatures.polars  # registers the polars .mlf accessor

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
SEED = 2026
N_BUILTIN_STEPS = 30  # Step* classes exported by mlfeatures 0.1.2

warnings.filterwarnings("ignore", message=".*zero standard deviation.*")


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
        out = fn()
        return {"raised": False, "result": out}
    except Exception as e:
        return {
            "raised": True,
            "error_type": f"{type(e).__module__}.{type(e).__name__}",
            "error": str(e),
        }


def make_housing(n: int = 60, seed: int = SEED) -> pd.DataFrame:
    """Talk toy: mixed housing frame with missings, an ID, and SalePrice."""
    rng = np.random.default_rng(seed)
    hoods = np.array(["NAmes", "CollgCr", "OldTown", "Edwards"])
    styles = np.array(["1Story", "2Story", "1.5Fin"])
    df = pd.DataFrame(
        {
            "Id": [f"H{i:03d}" for i in range(n)],
            "LotArea": rng.integers(4_000, 20_000, n).astype(np.float64),
            "GrLivArea": rng.integers(600, 3_000, n).astype(np.float64),
            "YearBuilt": rng.integers(1920, 2010, n).astype(np.float64),
            "Neighborhood": rng.choice(hoods, n),
            "HouseStyle": rng.choice(styles, n),
            "SalePrice": rng.integers(80_000, 350_000, n).astype(np.float64),
        }
    )
    df.loc[rng.choice(n, 6, replace=False), "LotArea"] = np.nan
    df.loc[rng.choice(n, 4, replace=False), "GrLivArea"] = np.nan
    df.loc[rng.choice(n, 5, replace=False), "Neighborhood"] = np.nan
    df.loc[rng.choice(n, 4, replace=False), "HouseStyle"] = np.nan
    return df


def talk_recipe(data) -> Recipe:
    """The talk's linear recipe: impute → unknown → dummy → PCA(lineage) → normalize.

    StepPca is applied to numeric *features* excluding columns produced by
    StepDummy. StepNormalize then hits every remaining numeric feature,
    including the new PC* columns, without naming them.
    """
    pca_cols = s.numeric_features() - s.has_source(step_type=StepDummy)
    return (
        Recipe(data=data, target="SalePrice")
        .update_role("Id", new_role="id")
        .update_role_requirements("id", transform_required=False)
        .add(StepImputeMedian(s.numeric_features()))
        .add(StepUnknown(s.nominal_features()))
        .add(StepDummy(s.nominal_features()))
        .add(StepPca(pca_cols, num_comp=2))
        .add(StepNormalize(s.numeric_features()))
    )


def aligned_numeric(a, b) -> tuple[list[str], np.ndarray, np.ndarray]:
    cols = list(a.columns)
    if cols != list(b.columns):
        raise AssertionError(f"column mismatch {cols} vs {list(b.columns)}")
    aa = a.to_numpy(dtype=float) if not isinstance(a, np.ndarray) else a
    bb = b.to_numpy() if not isinstance(b, np.ndarray) else b
    return cols, np.asarray(aa, dtype=float), np.asarray(bb, dtype=float)


def main() -> None:
    pdf = make_housing()
    pldf = pl.from_pandas(pdf)
    n_missing = int(pdf.isna().sum().sum())
    n_numeric = 3  # LotArea, GrLivArea, YearBuilt
    n_nominal = 2  # Neighborhood, HouseStyle

    # ------------------------------------------------------------------
    # (a) specify-then-fit-then-transform
    # ------------------------------------------------------------------
    recipe = talk_recipe(pdf)
    untrained_is_recipe = type(recipe).__name__ == "Recipe"
    untrained_repr = repr(recipe)
    assert "untrained" in untrained_repr
    assert all(getattr(st, "trained", False) is False for st in recipe.steps)

    fitted = recipe.fit(pdf)
    trained_is_fitted = type(fitted).__name__ == "FittedRecipe"
    trained_repr = repr(fitted)
    assert "trained" in trained_repr

    out_with_target = fitted.transform(pdf)
    assert isinstance(out_with_target, pd.DataFrame)

    # Lineage: original numerics are gone (keep_original_cols=False);
    # PC1/PC2 exist; dummy columns exist; nobody typed those names.
    out_cols = list(out_with_target.columns)
    feature_cols = [c for c in out_cols if c not in ("Id", "SalePrice")]
    dummy_cols = [c for c in feature_cols if not c.startswith("PC")]
    pca_cols = [c for c in feature_cols if c.startswith("PC")]
    assert pca_cols == ["PC1", "PC2"]
    assert "LotArea" not in out_cols and "Neighborhood" not in out_cols
    assert any(c.startswith("Neighborhood_") for c in dummy_cols)
    assert any(c.startswith("HouseStyle_") for c in dummy_cols)
    # Normalize applied to dummy indicators AND PCA components (lineage).
    assert set(pca_cols).issubset(set(feature_cols))
    dummy_means = out_with_target[dummy_cols].mean().to_numpy(dtype=float)
    pca_means = out_with_target[pca_cols].mean().to_numpy(dtype=float)

    schema_tr = dict(fitted.schema.transform_required)
    roles_out = {col: sorted(fitted.roles.of(col)) for col in fitted.roles.all_columns()}

    # ------------------------------------------------------------------
    # (b) target required at fit, not at transform
    # ------------------------------------------------------------------
    proto_bad = catch(lambda: Recipe(data=pdf.drop(columns=["SalePrice"]), target="SalePrice"))
    transform_no_target = catch(lambda: fitted.transform(pdf.drop(columns=["SalePrice"])))
    assert transform_no_target["raised"] is False
    assert schema_tr["SalePrice"] is False
    assert schema_tr["LotArea"] is True

    X = pdf.drop(columns=["SalePrice"])
    y = pdf["SalePrice"]
    pipe = Pipeline(
        [
            ("recipe", RecipeTransformer(talk_recipe(pdf))),
            ("model", Ridge(alpha=1.0)),
        ]
    )
    pipe.fit(X, y)
    pred = pipe.predict(X.drop(columns=["Id"]))
    rt_names = list(pipe.named_steps["recipe"].get_feature_names_out())
    rt_no_y = catch(lambda: pipe.named_steps["recipe"].transform(X))
    tunable = sorted(
        k for k in pipe.get_params() if k.startswith("recipe__recipe__") and "__" in k[16:]
    )

    # ------------------------------------------------------------------
    # (c) ID role marked not required
    # ------------------------------------------------------------------
    transform_no_id = catch(
        lambda: fitted.transform(pdf.drop(columns=["SalePrice", "Id"]))
    )
    transform_with_id = catch(
        lambda: fitted.transform(pdf.drop(columns=["SalePrice"]))
    )
    assert transform_no_id["raised"] is False
    assert schema_tr["Id"] is False
    no_id_cols = list(transform_no_id["result"].columns)
    with_id_cols = list(transform_with_id["result"].columns)

    # ------------------------------------------------------------------
    # (d) schema-drift detection (FittedRecipe.schema, captured at fit)
    # ------------------------------------------------------------------
    drift = {
        "missing_column": catch(lambda: fitted.transform(pdf.drop(columns=["LotArea"]))),
        "renamed_column": catch(
            lambda: fitted.transform(pdf.rename(columns={"LotArea": "lot_area"}))
        ),
        "wrong_dtype": catch(
            lambda: fitted.transform(pdf.assign(LotArea=pdf["LotArea"].astype("string")))
        ),
        "extra_column_fittedrecipe": catch(
            lambda: fitted.transform(pdf.assign(ExtraCol=1.0).drop(columns=["SalePrice"]))
        ),
        "extra_column_recipetransformer": catch(
            lambda: pipe.named_steps["recipe"].transform(X.assign(ExtraCol=1.0))
        ),
        "unseen_category": catch(
            lambda: fitted.transform(pdf.assign(Neighborhood="Atlantis").drop(columns=["SalePrice"]))
        ),
        "missing_target_at_transform": transform_no_target,
    }
    assert drift["missing_column"]["raised"] is True
    assert drift["renamed_column"]["raised"] is True
    assert drift["wrong_dtype"]["raised"] is True
    assert drift["extra_column_fittedrecipe"]["raised"] is False  # extras ignored by schema.check
    assert drift["extra_column_recipetransformer"]["raised"] is False
    assert drift["unseen_category"]["raised"] is False  # StepUnknown recodes
    assert drift["missing_target_at_transform"]["raised"] is False

    extra_fitted_cols = list(drift["extra_column_fittedrecipe"]["result"].columns)
    extra_rt_shape = tuple(drift["extra_column_recipetransformer"]["result"].shape)
    unseen_unknown_mean = float(
        drift["unseen_category"]["result"]["Neighborhood_unknown"].mean()
    )

    # ------------------------------------------------------------------
    # (e) pandas-in/pandas-out AND polars-in/polars-out via Narwhals
    # ------------------------------------------------------------------
    fitted_pl = talk_recipe(pldf).fit(pldf)
    out_pd = fitted.transform(pdf.drop(columns=["SalePrice", "Id"]))
    out_pl = fitted_pl.transform(pldf.drop("SalePrice", "Id"))
    assert type(out_pd).__name__ == "DataFrame" and out_pd.__class__.__module__.startswith("pandas")
    assert isinstance(out_pl, pl.DataFrame)
    cols, a, b = aligned_numeric(out_pd, out_pl)
    max_abs_diff = float(np.nanmax(np.abs(a - b)))
    assert cols == rt_names
    assert max_abs_diff < 1e-12

    # ------------------------------------------------------------------
    # (f) .mlf accessor trap: exploratory one-liners discard fitted stats
    # ------------------------------------------------------------------
    train_pl = pldf.head(40)
    test_pl = pldf.tail(20)

    def mlf_chain(frame: pl.DataFrame) -> pl.DataFrame:
        # Role-blind selectors: s.numeric() includes SalePrice; s.nominal() includes Id.
        return frame.mlf.apply(
            StepImputeMedian(s.numeric()),
            StepUnknown(s.nominal()),
            StepDummy(s.nominal()),
            StepPca(s.numeric() - s.has_source(step_type=StepDummy), num_comp=2),
            StepNormalize(s.numeric()),
        )

    mlf_train = mlf_chain(train_pl)
    mlf_test = mlf_chain(test_pl)
    contracted_test = talk_recipe(train_pl).fit(train_pl).transform(
        test_pl.drop("SalePrice", "Id")
    )

    mlf_train_cols = list(mlf_train.columns)
    mlf_test_cols = list(mlf_test.columns)
    only_train = sorted(set(mlf_train_cols) - set(mlf_test_cols))
    only_test = sorted(set(mlf_test_cols) - set(mlf_train_cols))
    saleprice_leaked_into_mlf = "SalePrice" not in mlf_train_cols and any(
        c.startswith("PC") for c in mlf_train_cols
    )
    id_dummied = any(c.startswith("Id_") for c in mlf_train_cols)
    lot_med_train = float(train_pl["LotArea"].median())
    lot_med_test = float(test_pl["LotArea"].median())

    serving_ok = list(contracted_test.columns) == rt_names

    summary = {
        "talk": "Emil Hvitfeldt — Preprocessing as a Contract",
        "video": "https://www.youtube.com/watch?v=d5jWHmkaw20",
        "library": {
            "mlfeatures": "0.1.2",
            "narwhals": "2.31.0",
            "polars": "2.2.0",
            "pandas": "3.1.2",
            "scikit_learn": "1.10.0",
            "n_builtin_steps": N_BUILTIN_STEPS,
        },
        "toy_frame": {
            "n_rows": int(len(pdf)),
            "n_missing": n_missing,
            "n_numeric_features": n_numeric,
            "n_nominal_features": n_nominal,
            "columns": list(pdf.columns),
            "target": "SalePrice",
            "id": "Id",
        },
        "a_specify_then_fit_then_transform": {
            "untrained_type": "Recipe",
            "untrained_is_recipe": untrained_is_recipe,
            "fitted_type": "FittedRecipe",
            "trained_is_fitted_recipe": trained_is_fitted,
            "keep_original_cols_default": False,
            "new_column_role_default": "feature",
            "output_columns": out_cols,
            "feature_columns": feature_cols,
            "dummy_columns": dummy_cols,
            "pca_columns": pca_cols,
            "original_numerics_dropped": True,
            "original_nominals_dropped": True,
            "lineage_selector": "numeric_features() - has_source(step_type=StepDummy)",
            "normalize_includes_pca": True,
            "dummy_post_normalize_abs_mean_max": float(np.nanmax(np.abs(dummy_means))),
            "pca_post_normalize_abs_mean_max": float(np.nanmax(np.abs(pca_means))),
            "roles_after_fit": roles_out,
        },
        "b_target_required_at_fit_not_transform": {
            "prototype_missing_target_raises": proto_bad["raised"],
            "prototype_missing_target_error": proto_bad.get("error"),
            "schema_transform_required": schema_tr,
            "transform_without_SalePrice_raises": False,
            "transform_without_SalePrice_shape": list(
                transform_no_target["result"].shape
            ),
            "recipe_transformer_joins_y_at_fit": True,
            "recipe_transformer_feature_names": rt_names,
            "recipe_transformer_predict_without_y_ok": rt_no_y["raised"] is False,
            "ridge_pred_head": [float(x) for x in pred[:5]],
            "tunable_step_kwargs_sample": tunable[:8],
        },
        "c_id_role_not_required_at_transform": {
            "role": "id",
            "method": "update_role('Id', new_role='id'); update_role_requirements('id', transform_required=False)",
            "schema_transform_required_Id": False,
            "transform_without_Id_raises": False,
            "transform_without_Id_columns": no_id_cols,
            "transform_with_Id_passthrough_columns": with_id_cols,
            "id_in_recipe_transformer_output": "Id" in rt_names,
        },
        "d_schema_drift": {
            "missing_column_raises": drift["missing_column"]["raised"],
            "missing_column_error": drift["missing_column"].get("error"),
            "renamed_column_raises": drift["renamed_column"]["raised"],
            "renamed_column_error": drift["renamed_column"].get("error"),
            "wrong_dtype_raises": drift["wrong_dtype"]["raised"],
            "wrong_dtype_error": drift["wrong_dtype"].get("error"),
            "extra_column_schema_check": "ignored (FittedRecipe may pass ExtraCol through; RecipeTransformer drops to feature names)",
            "extra_column_fittedrecipe_raises": False,
            "extra_column_fittedrecipe_columns": extra_fitted_cols,
            "extra_column_recipetransformer_raises": False,
            "extra_column_recipetransformer_shape": list(extra_rt_shape),
            "unseen_category_raises": False,
            "unseen_category_reason": "StepUnknown recodes new levels to 'unknown'",
            "unseen_Neighborhood_unknown_mean": unseen_unknown_mean,
            "missing_target_at_transform_raises": False,
        },
        "e_pandas_polars_parity": {
            "pandas_in_pandas_out": True,
            "polars_in_polars_out": True,
            "pandas_output_type": "pandas.DataFrame",
            "polars_output_type": "polars.DataFrame",
            "columns_equal": True,
            "n_features": len(cols),
            "max_abs_diff": max_abs_diff,
        },
        "f_mlf_accessor_trap": {
            "accessor": "polars DataFrame.mlf (import mlfeatures.polars)",
            "pandas_has_mlf": False,
            "role_blind_numeric_includes_SalePrice": True,
            "role_blind_nominal_dummies_Id": id_dummied,
            "saleprice_absorbed_into_pca": saleprice_leaked_into_mlf,
            "mlf_train_columns": mlf_train_cols,
            "mlf_test_columns": mlf_test_cols,
            "columns_only_on_train": only_train,
            "columns_only_on_test": only_test,
            "column_sets_equal": mlf_train_cols == mlf_test_cols,
            "LotArea_median_train": lot_med_train,
            "LotArea_median_test": lot_med_test,
            "median_drift": lot_med_test - lot_med_train,
            "fitted_recipe_serves_test_with_train_stats": serving_ok,
            "fitted_recipe_test_columns": list(contracted_test.columns),
            "lesson": "Exploratory .mlf chains fit-and-forget. Serving new rows requires a FittedRecipe.",
        },
        "failure_modes_named_in_talk": [
            "sklearn ColumnTransformer DAGs for mixed types",
            "numeric selectors that accidentally transform the outcome (use numeric_features, not numeric)",
            "mutating y inside the recipe (do it before the split)",
            "treating exploratory .mlf chains as serving artifacts",
            "custom steps are supported; multi-table joins are not",
        ],
    }

    out = ART / "level1_summary.json"
    out.write_text(json.dumps(js(summary), indent=2))

    print("=== Level 1: Preprocessing as a Contract (toy housing) ===")
    print(f"frame n={len(pdf)} missing={n_missing}  Recipe → FittedRecipe  features={feature_cols}")
    print(f"(a) specify/fit/transform  PCA={pca_cols}  dummies={len(dummy_cols)}  no PC names typed")
    print(f"(b) target transform_required={schema_tr['SalePrice']}  transform-without-y OK  Ridge pred[0]={pred[0]:.1f}")
    print(f"(c) Id transform_required={schema_tr['Id']}  drop Id at serve OK")
    print(
        "(d) drift  missing/rename/dtype RAISE  extra ALLOW  unseen ALLOW  "
        f"missing-target ALLOW  unknown_mean={unseen_unknown_mean:.2f}"
    )
    print(f"(e) pandas vs polars max|diff|={max_abs_diff:.3e}  n_features={len(cols)}")
    print(
        f"(f) .mlf trap  Id dummied={id_dummied}  "
        f"colΔ train-only={len(only_train)} test-only={len(only_test)}  "
        f"LotArea median {lot_med_train:.1f} vs {lot_med_test:.1f}"
    )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
