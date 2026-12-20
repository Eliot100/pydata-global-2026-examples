# Slide Plan — Row 14: Preprocessing as a Contract

- **Source Talk**: Emil Hvitfeldt — *Preprocessing as a Contract* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=d5jWHmkaw20
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_14_preprocessing_contract/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_14_preprocessing_contract/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch2/row_14_preprocessing_contract/artifacts/row14_preprocessing_contract.png`
  - Ames cache: `/workspace/pydata-hackathon/data/row14_ames.parquet`
- **GPU Needed**: No (CPU, mlfeatures 0.1.2 / narwhals 2.31 / sklearn 1.10 / LightGBM 4.7)
- **Combined runtime**: 12.9 s (level1 1.5 s + level2 11.4 s, exit code 0)

---

## Slide 1 — A Recipe Is Specify, Then Fit, Then Transform

**Headline**: *Selectors resolve by role, type, and lineage — you never type `PC1`…`PCk`. The schema captured at fit is the serving contract.*

**Core Idea (Level 1 Toy Takeaways — mixed housing frame, seed 2026, n = 60)**:

- **Linear steps, not a ColumnTransformer DAG.** `Recipe(data=df, target="SalePrice")` plus `StepImputeMedian(numeric_features)` → `StepUnknown` + `StepDummy` on nominals → `StepPca(numeric_features - has_source(step_type=StepDummy))` → `StepNormalize(numeric_features)`. Dummy-produced columns are excluded from PCA; the new `PC1`/`PC2` are included in normalize without being named.
- **Roles are the contract.** Features are always required at transform. `SalePrice` is a target: required in the `data=` prototype and joined at `RecipeTransformer.fit(X, y)`, **not** required at transform (`transform_required=False`). `Id` is a custom role marked `update_role_requirements("id", transform_required=False)` — serving frames may drop it.
- **Schema drift raises.** Missing `LotArea`, a rename, or `LotArea` as string → `ValueError`. Extra columns are ignored by the check (`RecipeTransformer` drops to feature names). Unseen `"Atlantis"` is recoded by `StepUnknown`. pandas-in/pandas-out and polars-in/polars-out: **max |diff| = 4.4×10⁻¹⁶** on 9 features.
- **The `.mlf` trap.** `import mlfeatures.polars` gives `df.mlf.step_*` one-liners that **fit-and-forget**. Role-blind `s.numeric()` / `s.nominal()` dummy-encode `Id` (different dummy columns on train vs test) and fold `SalePrice` into PCA. Serving new rows requires the `FittedRecipe`.

**Short Code Snippet (talk recipe, mlfeatures 0.1.2)**:

```python
from mlfeatures import Recipe, StepImputeMedian, StepUnknown, StepDummy, StepPca, StepNormalize
from mlfeatures import Selectors as s

recipe = (
    Recipe(data=df, target="SalePrice")
    .update_role("Id", new_role="id")
    .update_role_requirements("id", transform_required=False)
    .add(StepImputeMedian(s.numeric_features()))
    .add(StepUnknown(s.nominal_features()))
    .add(StepDummy(s.nominal_features()))
    .add(StepPca(s.numeric_features() - s.has_source(step_type=StepDummy), num_comp=2))
    .add(StepNormalize(s.numeric_features()))
)
fitted = recipe.fit(df)                  # Recipe → FittedRecipe
X_new = fitted.transform(df.drop(columns=["SalePrice", "Id"]))
```

**Bottom Takeaway**: *Treat preprocessing like a tokenizer spec: specify once, fit on train, refuse drifted serve. Exploratory `.mlf` chains are not that artifact.*

---

## Slide 2 — Ames Housing: The Same Recipe vs ColumnTransformer vs `.mlf`

**Headline**: *On 2,930 De Cock (2011) sales, Ridge RMSE matches to the dollar — until a numeric selector swallows `Sale_Price` and RMSE collapses 581×.*

**Real Open-Source Dataset**:
- **Source**: Ames Housing, De Cock 2011, via `mlfeatures.data.ames` (R `modeldata::ames`), cached at `/workspace/pydata-hackathon/data/row14_ames.parquet`.
- **Frame**: 2,930 sales × 74 columns (34 numeric, 40 nominal, 0 missings). Modeling recipe uses 8 nominal + 14 numeric + `Sale_Price` + a synthetic `Parcel_ID` role (all 2,930 rows). Full 74-col recipe emits **286** features in 0.83 s (polars).

**Verified Deep-Dive Metrics**:
- **A. 5-fold CV** (same splits): mlfeatures RecipeTransformer + Ridge **RMSE $35,197, R² 0.804**; sklearn ColumnTransformer + Ridge **$35,197, R² 0.804**. LightGBM **$32,432** (mlfeatures) vs **$32,782** (sklearn). Lineage PCA vs a hardcoded numeric list, same dollars.
- **B. pandas vs polars**: fit+transform **0.478 s vs 0.105 s** (4.6×), **68** aligned features, **max |diff| = 1.42×10⁻¹⁴**.
- **C. Five serving mutations**: missing `Gr_Liv_Area` → both RAISE. Extra column → both ALLOW. `Gr_Liv_Area` as string → sklearn **SILENT**, mlfeatures **RAISE**. Unseen `Neighborhood='Atlantis'` → both ALLOW (`StepUnknown` / `handle_unknown='ignore'`). Missing target at transform → both ALLOW (that is the contract).
- **D. Silent leaks**: put `Sale_Price` in the sklearn numeric list (the `make_column_selector(np.number)` foot-gun) → Ridge RMSE **$61** (**581× too small**). `remainder='passthrough'` injects `remainder__Parcel_ID` while RMSE stays ~$35k — the leak is in the columns. Exploratory `.mlf` refit on the test fold: **67 vs 65** columns (`MS_Zoning_C_all` / `I_all` / `Exter_Cond_Fair` only on train; `Neighborhood_Landmark` only on test); `Lot_Area` median 9484 → 9240; `Sale_Price` and `Parcel_ID` folded into PCA by role-blind `s.numeric()`.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch2/row_14_preprocessing_contract/artifacts/row14_preprocessing_contract.png` (4-panel figure: A. CV RMSE, B. pandas vs polars, C. five-mutation RAISE/ALLOW/SILENT grid, D. target-in-PCA log-RMSE).

**Bottom Takeaway**: *A tokenizer that refits on the test set is a bug. A recipe that refits on the test set is the same bug. Keep the FittedRecipe.*
