# Slide Plan — Row 33: 0.99 R² in Testing, −3.06 in Production

- **Source Talk**: Egemen Tunçarslan — *0.99 R² in Testing, -3.06 in Production* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=1OoV_iuLxOY
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_33_battery_group_split_leakage/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_33_battery_group_split_leakage/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_33_battery_group_split_leakage/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_33_battery_group_split_leakage/artifacts/row33_battery_group_split_leakage.png`
- **GPU Needed**: No (sklearn pipelines on CPU; both scripts exit 0)

---

## Slide 1 — The split is the question: interpolation vs the next unit

**Headline**: *A random row split scores R² = 0.989; LeaveOneGroupOut on the same RandomForest scores −2.87. Only the split changed.*

**Core Idea (Level 1 Toy — SIMULATED, 6 aging devices × 80 cycles = 480 rows, seed 2030)**:
- Each unit has its own SOH intercept and fade rate. Features mix a **leaky within-unit energy proxy** (SOH + unit secret) with a **global early-slope** that does transfer. Target = SOH.
- `train_test_split` puts **every unit on both sides** (fraction of test rows whose unit is also in train = **1.0**). Neighboring cycles are almost the same row, so a flexible model fills gaps.
- `LeaveOneGroupOut(groups=unit_id)` is deployment: a unit the model has never seen, not even one cycle.

| Model | Random R² (mean±std, 5 seeds) | Random RMSE | LOGO R² mean (min fold) | LOGO RMSE |
|---|---|---|---|---|
| KNN (k=3) | **0.990±0.001** | 0.016 | −2.04 (min −12.95) | 0.075 |
| RandomForest | **0.989±0.001** | 0.0165 | **−2.87** (min **−19.97**) | 0.052 |
| GradientBoosting | 0.988±0.002 | 0.017 | −2.83 (min −19.42) | 0.060 |
| Ridge (scaled) | 0.982±0.001 | 0.021 | **+0.781** (min +0.268) | **0.025** |
| Dummy mean | −0.008±0.006 | 0.155 | −21.03 | 0.167 |

- **Ranking flips**: random winner = **KNN**; LOGO winner = **Ridge**. Trees/KNN memorize unit curves; Ridge uses the transferable slope.
- **Why R² = −19.97 is not “20× worse in engineering units”**: held-out unit 3 is almost flat (SOH std = 0.028, mean = 1.075) while the forest predicts ~0.946 (RMSE = 0.129 SOH). Always put **RMSE in the target’s units** next to R². Talk headline 0.99 vs −3.06 is the same mechanism; this toy is simulated (RF 0.989 vs −2.87).

**Short Code Snippet (the honest split is a group array + a Pipeline)**:
```python
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

cv = LeaveOneGroupOut()
pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
for train, test in cv.split(X, y, groups=unit_id):
    assert set(unit_id[train]).isdisjoint(set(unit_id[test]))
    pipe.fit(X[train], y[train])   # scaler fit on this fold only
    pred = pipe.predict(X[test])
# many units: GroupKFold(groups=unit_id) instead of LOGO
```

**Bottom Takeaway**: *A random split asks “can you fill gaps in units you have already seen?” Production asks “will you work on the next unit?” Copy the deployment split.*

---

## Slide 2 — NASA PCoE cells: energy leaks the label; early-cycle features expose the trap

**Headline**: *On 636 real discharge cycles, full-cycle energy keeps LOGO R² at 0.99. Hold energy out, and KNN goes from R² = 0.982 (random) to −2.25 on battery B0018.*

**Real Open-Source Dataset**:
- NASA Ames PCoE Li-ion aging, files `B0005.mat`, `B0006.mat`, `B0007.mat`, `B0018.mat` (rated 2.0 Ah), cached at `/workspace/pydata-hackathon/data/row33_nasa_battery/`. One row per discharge cycle: **168 + 168 + 168 + 132 = 636**. Target **SOH = Capacity / 2.0 Ah** (range 0.577–1.018, mean 0.791).
- Physics-informed features from that cycle only. **Talk set**: `energy_wh` (trapezoid of V·|I| / 3600) + `early_slope` (dV/dt in first 60 s of load). **Early set** (production-like): `early_slope`, `ir_drop`, `v_start`, `mean_temp`, `energy_wh_60s` — no full-cycle energy, duration, or time-to-voltage.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

**Talk features leak the label.** `corr(energy_wh, SOH) = 0.9988` (`t_to_3v` = 0.9990). Every linear/tree model is excellent under **both** splits (RF random R² = **0.9986**, LOGO R² = **0.9879**; Ridge LOGO R² = **0.9954**, RMSE = 0.0060 SOH). The talk’s 0.99 vs −3.06 is **not reproduced** with the named features, because energy ≈ capacity × mean voltage.

**Early-cycle features (panels B–D). Scaler inside Pipeline. Random split: 100% of test rows have their battery in train.**

| Model | Random R² | Random RMSE | LOGO R² mean (min cell) | LOGO RMSE | Pooled LOGO R² |
|---|---|---|---|---|---|
| RandomForest | **0.9888±0.0011** | 0.0105 | 0.750 (min 0.612 B0005) | 0.046 | 0.775 |
| GradientBoosting | 0.9849±0.0013 | 0.0122 | **0.784** (min 0.608 B0005) | **0.043** | **0.792** |
| KNN (k=5) | 0.9818±0.0070 | 0.0131 | **−0.078** (min **−2.254 B0018**) | 0.078 | 0.332 |
| SVR | 0.9783±0.0065 | 0.0144 | −0.247 (min −1.20 B0018) | 0.098 | −0.004 |
| Linear / Ridge | 0.932±0.005 | 0.026 | 0.703 / 0.702 (min 0.43 B0006) | 0.051 | 0.66 |
| Dummy mean | −0.004±0.007 | 0.099 | −0.090 (min −0.283 B0007) | 0.098 | −0.031 |

- **Ranking flips**: random winner **RandomForest**; LOGO winner **GradientBoosting**. KNN is 3rd on the leaked leaderboard and 5th (worse than a mean predictor on B0018) on the honest one.
- **B0018 KNN**: R² = **−2.25**, RMSE = **0.139 SOH**, cell SOH std = **0.077**. Squared error ≈ 3.3× a mean predictor on that cell — the same R²-vs-RMSE warning as the talk. Per-cell SOH: B0005 0.928→0.663, B0006 1.018→0.593 (fastest fade), B0007 0.946→0.716, B0018 0.928→0.671.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_33_battery_group_split_leakage/artifacts/row33_battery_group_split_leakage.png` (4-panel: A. NASA SOH fade curves; B. random vs LOGO R² by model on early features; C. per-cell LOGO R² with KNN collapse on B0018; D. same KNN, predicted vs true, random split vs leave-one-battery-out).

**What is real vs simulated / not reproduced**:
- Real: NASA PCoE `.mat` discharge cycles, physics-informed features, sklearn `Pipeline` + `StandardScaler` per split, `LeaveOneGroupOut` with the assertion that no battery is on both sides, 5-seed random `train_test_split`.
- Simulated: Level 1 DGP only (unit intercepts + leaky energy proxy).
- Not reproduced: the talk’s exact **−3.06** on NASA with the named full-cycle energy feature (LOGO stays ~0.99 because energy *is* the label). Closest analogue: KNN on held-out **B0018**, R² = **−2.25**. Speaker’s unpublished model, hyperparameters, and feature code were not released; we did not tune to force −3.06. The 2026 literature study cited in the talk was not re-run.

**Bottom Takeaway**: *The gap between random-split R² and group-split R² is the memorization diagnostic. Fit scalers inside the fold, report RMSE next to R², and pick the model on the group-aware score — patients, machines, inverters, and solar panels included.*
