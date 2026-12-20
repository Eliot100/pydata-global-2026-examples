# PyData Global 2026 — Batch 4 Consolidated Slide Plan (Rows 31–41)

- **Target Audience**: NLP & Data Science community (up to 2 HTML slides per idea)
- **Verification**: All 10 actionable rows drafted with SuperGrok CLI (`grok-4.6 --reasoning-effort high`), executed on CPU with exit code 0, backed by real open-source datasets, and visually audited charts.
- **Skipped**: Row 31 — Keynote - Dr. Kari L. Jordan - Because of You - A Love Letter to Our Community - PyData Global 2026 (Low relevance keynote; no example built).
- **Manifest JSON**: `/workspace/pydata-hackathon/batch4/manifest.json`

## Quick Index

| Row | Talk | Real Dataset | Chart PNG | Slide Plan |
|---:|---|---|---|---|
| 32 | Jennifer Jiang-Kells - When Valid JSON Isn’t Enough - PyData Global 2026 | Synthea FHIR R4 sample (118 patients, 21,272 resources) + NLM RxNav RxNorm API JSON | `/workspace/pydata-hackathon/batch4/row_32_valid_json_not_enough/artifacts/row32_valid_json_not_enough.png` | `/workspace/pydata-hackathon/batch4/row_32_valid_json_not_enough/slide_plan.md` |
| 33 | Egemen Tunçarslan - 0.99 R² in Testing, -3.06 in Production - PyData Global 2026 | NASA Ames PCoE Li-ion Battery Aging (B0005/B0006/B0007/B0018, 636 discharge cycles) | `/workspace/pydata-hackathon/batch4/row_33_battery_group_split_leakage/artifacts/row33_battery_group_split_leakage.png` | `/workspace/pydata-hackathon/batch4/row_33_battery_group_split_leakage/slide_plan.md` |
| 34 | Reuven M. Lerner - The PyArrow revolution in Pandas - PyData Global 2026 | NYC TLC Yellow Taxi Jan 2023 (3,066,766 rows x 19 cols, 322 MB CSV & 47.7 MB Parquet) | `/workspace/pydata-hackathon/batch4/row_34_pyarrow_pandas/artifacts/row34_pyarrow_pandas.png` | `/workspace/pydata-hackathon/batch4/row_34_pyarrow_pandas/slide_plan.md` |
| 35 | Pier Paolo La Pastina - The illusion of sequential execution in PySpark - PyData Global 2026 | NYC TLC Yellow Taxi Jan 2023 (400,000-trip deterministic sample) + taxi_zone_lookup.csv (265 zones), live PySpark 4.3.0 | `/workspace/pydata-hackathon/batch4/row_35_pyspark_sequential_illusion/artifacts/row35_pyspark_sequential_illusion.png` | `/workspace/pydata-hackathon/batch4/row_35_pyspark_sequential_illusion/slide_plan.md` |
| 36 | Kaushik Holla - Retrain, Recalibrate, or Neither? Diagnosing Model Degradation - PyData Global 2026 | UCI Default of Credit Card Clients (30,000 accounts, 22.12% default, 23 raw + 14 engineered features) | `/workspace/pydata-hackathon/batch4/row_36_retrain_recalibrate_or_neither/artifacts/row36_retrain_recalibrate_or_neither.png` | `/workspace/pydata-hackathon/batch4/row_36_retrain_recalibrate_or_neither/slide_plan.md` |
| 37 | Bruno Gonçalves - From Loop to Harness - Reliable LLM Agents in Pure Python - PyData Global 2026 | GeoNames cities15000.txt (34,298 world cities, 244 countries) + real Pydantic v2, DAG waves, 3-tier memory & budget controller | `/workspace/pydata-hackathon/batch4/row_37_llm_agent_harness_pure_python/artifacts/row37_llm_agent_harness_pure_python.png` | `/workspace/pydata-hackathon/batch4/row_37_llm_agent_harness_pure_python/slide_plan.md` |
| 38 | Scott Routledge - Text-to-Analytics with Iceberg, PyDough, and BodoSQL - PyData Global 2026 | NYC TLC Yellow Taxi Jan 2023 (500,000 trips) + 265 taxi zones in local PyIceberg 0.12 warehouse + PyDough KG + DuckDB | `/workspace/pydata-hackathon/batch4/row_38_text_to_analytics_iceberg_pydough/artifacts/row38_text_to_analytics_iceberg_pydough.png` | `/workspace/pydata-hackathon/batch4/row_38_text_to_analytics_iceberg_pydough/slide_plan.md` |
| 39 | Shaurita D. Hutchins - Building HPC Interfaces with Flask and Open OnDemand - PyData Global 2026 | Parallel Workloads Archive SDSC-SP2 supercomputer trace (59,715 real HPC jobs) + NYC TLC 3.07M Parquet & 200k CSV | `/workspace/pydata-hackathon/batch4/row_39_hpc_interfaces_flask_ood/artifacts/row39_hpc_interfaces_flask_ood.png` | `/workspace/pydata-hackathon/batch4/row_39_hpc_interfaces_flask_ood/slide_plan.md` |
| 40 | Pushkar Devanahalli Gopalakrishna - Sketching at Scale with Apache DataSketches - PyData Global 2026 | NYC TLC Yellow Taxi Jan 2023 (all 3,066,766 real trips) + 265 taxi zones in SQLite KV of Apache DataSketches blobs | `/workspace/pydata-hackathon/batch4/row_40_apache_datasketches_at_scale/artifacts/row40_apache_datasketches_at_scale.png` | `/workspace/pydata-hackathon/batch4/row_40_apache_datasketches_at_scale/slide_plan.md` |
| 41 | Alain Andrade Valenzuela - Data Science in Observational Astrophysics - PyData Global 2026 | Two real SDSS DR17 star-forming/starburst galaxy FITS spectra (plate-mjd-fiber 0266-51630-0001 & 0275-51910-0275) + Astropy/Specutils/PyNeb | `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/artifacts/row41_observational_astrophysics_fits_pyneb.png` | `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/slide_plan.md` |

Notes:
- Row 31 skipped (Low-relevance keynote).
- Row 32: Synthea is synthetic FHIR R4; agent drafts are deterministic scripts, not live LLM calls.
- Row 33: Full-cycle energy correlates 0.9988 with SOH; early-cycle features expose the random-vs-LOGO collapse.
- Row 35: Runs live PySpark 4.3.0 on OpenJDK 17 (`.jdk/`); Airflow is sketched, not executed.
- Row 36: Prod-month faults are injected on the held-out 9,000 UCI rows to match the talk mechanisms.
- Row 37: Pure-Python harness, Pydantic v2, DAG waves, 3-tier memory & GeoNames are real; LLM planner/worker/critic calls are deterministic offline stand-ins.
- Row 38: PyDough KG & PyIceberg file/partition pruning are real; execution uses SQLite/DuckDB (BodoSQL/aisuite not installed offline).
- Row 39: Flask Blueprints, Jinja2 sbatch validation, Polars lazy preview & SDSC-SP2 trace are real; Lmod/Slurm/Passenger daemons are local stand-ins.
- Row 40: Real Apache DataSketches on 3.07M NYC TLC trips in SQLite KV (analog of talk US property stream on BigQuery/Beam/Kafka/Bigtable).
- Row 41: Real SDSS DR17 FITS spectra + Astropy/Specutils/PyNeb (talk VLT/VIMOS Leo A cube not cached; Level 1 cube is simulated).

---

# Slide Plan — Row 32: When Valid JSON Isn’t Enough

- **Source Talk**: Jennifer Jiang-Kells — *When Valid JSON Isn’t Enough* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=80-sD_5yjzM
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_32_valid_json_not_enough/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_32_valid_json_not_enough/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_32_valid_json_not_enough/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_32_valid_json_not_enough/artifacts/row32_valid_json_not_enough.png`
- **GPU Needed**: No (healthchain 0.18.1 FHIR validator + RxNorm JSON; no LLM)

---

## Slide 1 — Schema-valid JSON can still deny the MRI and drop the ward

**Headline**: *A FHIR Task for MRI prior auth is valid JSON with the symptom code “Low back pain” (SNOMED 279039007) while the same note holds lumbar radiculopathy (128196005) — 3 of 4 layers pass, meaning fails, the scan is denied.*

**Core Idea (Level 1 toy — healthchain FHIRToolkit, scripted agent drafts)**:
- Four layers: **shape** (fields/types), **workflow** (allowed statuses), **meaning** (right code for this patient), **relationships** (subject points at a real Patient).
- **Story 1 — MRI Task**: `validate_resource` returns `valid=true`, 0 issues. Shape, workflow (`Task.status` = `requested`), and relationships pass. Meaning fails: the coded concept is the symptom; the diagnosis that would justify the MRI sits in `description`. Correcting the code to 128196005 keeps the Task schema-valid and passes meaning.
- **Story 2 — ICU occupancy**: 8 Encounter shells, 4 site A with FHIR R4 live-stay status `in-progress`, 4 site B with the site-local synonym `current`. Filter on `in-progress` keeps **4**, silently drops **4** (**50.0%**). Filter on the talk’s word `active` keeps **0** / drops **8** (**100.0%**) — `active` is not in Encounter.status. Validation flags all **4** site-B rows (`Encounter.status`, `code-invalid`). Bed names `ICU-3` vs `dependency-3` still need a mapping; that difference is allowed.
- **Story 3 — three gates**: (1) `lookup_code("metoprolol 25")` returns rxcui **866427** (the 25 mg ER tablet); name-only `"metoprolol"` is already **2** hits (25 mg vs 100 mg ER); invented `"METO-25-ER"` is rejected. (2) `build_resource(..., status="discontinued")` fails with a structured report: *Value 'discontinued' is not in the required value set* on `MedicationStatement.status` — **8** allowed values, hint **stopped**. Retry with `stopped` passes, still rxcui **866427**. (3) The MRI wrong-code Task still needs a clinician. Agent drafts are a **deterministic simulation**, not LLM output.

**Short Code Snippet (gate 2 — errors as data)**:
```python
kit = FHIRToolkit(bundle=patient_bundle)          # healthchain 0.18.1
code = kit.run_tool("lookup_code", {"query": "metoprolol 25"})[0]
draft = kit.run_tool("build_resource", {
    "resource_type": "MedicationStatement", "subject": "Patient/pat-meds",
    "code": code["code"], "status": "discontinued",   # English, not in the 8-value set
})
# draft["ok"] is False; issues[0]["expression"] == "MedicationStatement.status"
# diagnostics lists: active, completed, entered-in-error, intended, stopped, ...
draft = kit.run_tool("build_resource", {**same, "status": "stopped"})  # ok True
```

**Bottom Takeaway**: *Validate actions, not payloads. Narrow typed tools so the agent is not relying on memory; validation so it can fix its own mistakes; a person in the loop for the things that are valid but still wrong.*

---

## Slide 2 — 21,272 Synthea resources are 100% schema-valid; meaning and swapped patients still sail through

**Headline**: *On 118 Synthea patients, healthchain accepts every Encounter, Condition, and MedicationRequest (21,272/21,272 = 100.0%). Illegal status is caught 100% on Encounter/MedicationRequest and 0% on Condition.clinicalStatus. A 50% site-B remap of “finished” → “current” silently drops 3,443 encounters; RxNorm “metoprolol” hits 36 products, the 25 mg ER tablet is 2 (rxcui 866427).*

**Real Open-Source Dataset**:
- [Synthea FHIR R4 sample](https://synthetichealth.github.io/synthea-sample-data/) (synthetic, openly licensed), cached at `/workspace/pydata-hackathon/data/row32_fhir/`: **124** JSON files = **118** patient bundles + hospitalInformation + practitionerInformation + **4** RxNav RxNorm responses (metoprolol, ibuprofen, lisinopril, atorvastatin).
- **118** Patient, **6,886** Encounter (all `finished`), **4,686** MedicationRequest (**4,327** completed / **359** active), **4,453** Condition including **24** *Chronic low back pain (finding)* (SNOMED **278860009**), **1,906** Medication / MedicationAdministration, **517** ImagingStudy, **64,460** Observation.
- Validator: **healthchain 0.18.1** `validate_resource` / `FHIRToolkit` (structure + required primitive code bindings). It does **not** check CodeableConcept bindings, reference integrity, or clinical meaning.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

Corpus (all Patient, Encounter, Condition, MedicationRequest, Medication, MedicationAdministration, ImagingStudy, plus an 800-Observation sample): **21,272 / 21,272 valid (100.0%)** in **3.95 s**.

| Mutation (n) | Schema | Value set | Ref exists | Gold label |
|---|---|---|---|---|
| Shape extra/wrong type (650) | **100%** | 0% | 0% | 0% |
| Workflow illegal status (650) | 0% | **76.92%** | 0% | 0% |
| Dangling subject (650) | 0% | 0% | **100%** | 100% |
| Swapped subject, real other patient (650) | 0% | 0% | **0%** | **100%** |
| Wrong real code (549) | **0%** | **0%** | 0% | **100%** |

- Sample: **250** Encounter + **250** MedicationRequest + **150** Condition. Workflow **76.92%** is the mix: Encounter and MedicationRequest illegal status (`current` / `discontinued`) are caught **100%**; `Condition.clinicalStatus` is a CodeableConcept, so **150 / 150 = 100%** of `discontinued` Conditions still look valid.
- Silent drop on all **6,886** Encounters: remap a fraction from `finished` → `current`. At **50%** site B, a `status == finished` filter keeps **3,443 (50.0%)** and validation flags **3,443 (50.0%)**. At **25%**, filter keeps **74.99%**, validator flags **1,722 (25.01%)**. Occupancy sim on **400** real Encounter shells: filter `in-progress` keeps **200/400**; filter `active` keeps **0/400**.
- A `completed`-only MedicationRequest filter already drops the **359** legal `active` rows (**7.66%**) — an incomplete allowed-value list, on top of illegal synonyms.
- RxNorm (SBD+SCD): name-only vs product-level hits — metoprolol **36 vs 2**, ibuprofen **79 vs 24**, lisinopril **21 vs 5**, atorvastatin **32 vs 8**. FHIRToolkit `lookup_code("metoprolol")` returns **36**; `"metoprolol 25"` returns **10** and includes rxcui **866427**. Catalog size **168** product concepts.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_32_valid_json_not_enough/artifacts/row32_valid_json_not_enough.png` (4-panel: A. toy four-layer PASS/FAIL for the MRI Task, site-B Encounter, and agent draft 1; B. detection heatmap on labelled Synthea mutations; C. silent-drop curves as site-B share of Encounter.status `current` grows; D. RxNorm name-only vs product-level hit counts).

**What is real vs simulated / not reproduced**:
- Real: Synthea FHIR R4 sample bundles and NLM RxNav RxNorm JSON (cached); healthchain 0.18.1 validation, `FHIRToolkit.run_tool` lookup/build/validate; labelled mutations and the site-B status remap measured against that validator.
- Simulated: Level 1 MRI Task, 8-bed ICU, and agent drafts (scripted `discontinued` → `stopped`, not an LLM); occupancy statuses written onto real Encounter shells; gold-label meaning checks use the original Synthea code/subject, not a clinician.
- Not reproduced: the speaker’s NHS Mage deployment and clinician evaluation; the 2024 “70% of US hospitals using FHIR” figure; a live LLM in the agent loop (no model available offline); full `$validate` against US Core / UK Core profiles; SNOMED licensing (symptom/diagnosis codes are cited as in the talk, not expanded from a terminology server).
- Talk vs spec: the talk’s occupancy status `active` is **not** in FHIR R4 `Encounter.status` (live-stay value is `in-progress`; `active` is MedicationStatement / EpisodeOfCare / Condition language). The talk’s eight-value “stopped taking this medicine” record is **MedicationStatement.status**, not `Medication.status` (three values: active, inactive, entered-in-error). Both mismatches are measured.

**Bottom Takeaway**: *A 100% schema-valid extract can still drop a site, code the symptom instead of the diagnosis, and point at the wrong real patient. Work out what a correct action looks like in your domain — lookup, value-set, referential integrity, and a human for meaning — before it is saved or sent.*

---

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

---

# Slide Plan — Row 34: The PyArrow Revolution in Pandas

- **Source Talk**: Reuven M. Lerner — *The PyArrow revolution in pandas* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=1bfcYvhFFG8
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_34_pyarrow_pandas/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_34_pyarrow_pandas/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_34_pyarrow_pandas/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_34_pyarrow_pandas/artifacts/row34_pyarrow_pandas.png`
- **GPU Needed**: No (CPU pandas 3.1.2 + pyarrow 26.0.1; both scripts exit 0)
- **What is real**: Level 1 type/CSV demos are live pandas 3.1.2 behaviour. Level 2 uses the real NYC TLC Yellow Taxi January 2023 extract (`3,066,766` rows × `19` columns, `321.957` MB CSV).
- **What is not reproduced**: Speaker timings `8.47 s → 1.5 s` (pre-3.1 `~100 s`), on-disk sizes CSV `>2 GB` / Feather `1.5 GB` / Parquet `380 MB`, and object-string RAM `15 GB → ~1/3` come from a different ~2 GB parking-tickets file on different hardware.

---

## Slide 1 — Nullable types, no wraparound, and a parser you can fall back from

**Headline**: *Pandas 3 already stores strings in PyArrow (`dtype str`). The remaining win is types: `pd.NA` integers, overflow that upcasts, and `engine="pyarrow"` for ISO datetimes.*

**Core Idea (Level 1 Toy — verified in `artifacts/level1_summary.json`)**:
- **Nullable ints**: NumPy `int64` plus `NaN` upcasts the column to `float64` (`[10.0, null, 30.0]`). `int64[pyarrow]` stays integer and stores `pd.NA` (`[10, null, 30]`).
- **Overflow**: NumPy `int8` of `[10, 70, 100]` plus `100` wraps to `[110, -86, -56]`; plus `1000` raises `OverflowError` (`Python integer 1000 out of bounds for int8`). The same values as `int8[pyarrow]` upcast to `int64[pyarrow]`: `[110, 170, 200]` and `[1010, 1070, 1100]`.
- **Strings are already Arrow**: pandas `3.1.2` default dtype is `str` (`storage=pyarrow`, `ArrowStringArray`). On `200,000` medium zone labels, object strings use `17.5994` MB vs `str` `9.3994` MB (`1.8724×`). Short `Y/N` flags are `5.5552×` smaller as `str`.
- **Weird CSV fallback**: `sep="||"` makes `engine="pyarrow"` raise `ValueError` (*does not support separators > 1 char*); `engine="python"` with `sep=r'\|\|'` returns shape `(2, 3)`. Ragged rows raise Arrow `ParserError` (*Expected 3 columns, got 2*); pandas fills `NA`. Odd dates `31-Jan-2023 14:05` stay `str` on both engines (no crash). ISO `2023-01-31 14:05:00` becomes `datetime64[s]` with PyArrow and stays `str` with the C engine — no `parse_dates`. Tiny 20-row file: pandas `0.00045 s`, PyArrow `0.000891 s` — skip Arrow on tiny files.

**Short Code Snippet**:
```python
s = pd.Series([10, 70, 100], dtype="int8")
s + 100                          # [110, -86, -56]  wraps
pd.Series([10, 70, 100], dtype="int8[pyarrow]") + 100
                                 # [110, 170, 200]  int64[pyarrow]

pd.read_csv(path, engine="pyarrow")          # ISO datetimes inferred
pd.read_csv(path, sep=r"\|\|", engine="python")  # fallback: two-char sep
```

**Bottom Takeaway**: *Upgrade to pandas 3 + install PyArrow. Use `engine="pyarrow"` for CSV, and fall back to the pandas parser when the file is weird or tiny. Speed is no longer the whole story — nullable types are.*

---

## Slide 2 — 3.07M NYC taxi rows: PyArrow CSV is 2.62× faster; Parquet is 5.54× smaller

**Headline**: *On real TLC January 2023 trips, `engine="pyarrow"` loads CSV in `0.7077 s` vs C-engine `1.8537 s`, infers `datetime64[s]` without `parse_dates`, and Parquet shrinks `321.957` MB to `58.143` MB.*

**Real Open-Source Dataset**:
- **NYC TLC Yellow Taxi trip records, January 2023** — cached CSV `/workspace/pydata-hackathon/data/row34_pyarrow/yellow_tripdata_2023-01.csv` (`321.957` MB) and original Parquet `/workspace/pydata-hackathon/data/row29_nyc_taxi/yellow_tripdata_2023-01.parquet` (`47.673` MB). **`3,066,766` rows × `19` columns**. C-engine and PyArrow engines match on values (asserted).

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`; median of 3 runs, page cache warm, `OMP_NUM_THREADS=3`):

| What | This box (taxi CSV) | Speaker (other ~2 GB file) |
|---|---|---|
| pandas CSV load | `1.8537 s` (C, `low_memory=False`) | `8.47 s` (pandas 3.1 threads) |
| `engine="pyarrow"` | `0.7077 s` (`2.6192×`) | `1.5 s` (~5×) |
| `engine` + `dtype_backend="pyarrow"` | `0.5990 s` | (not quoted) |
| pre-pandas 3.1 CSV | not re-run | `~100 s` |
| On-disk CSV / Feather / Parquet | `321.957` / `114.849` / `58.143` MB (`5.537×` CSV/Parquet) | `>2 GB` / `1.5 GB` / `380 MB` |
| Load Feather / written Parquet / TLC Parquet | `0.3313 s` / `0.3450 s` / `0.3593 s` | Feather ~0.5 s, Parquet even less |
| RAM object-str / pandas 3 default / full PyArrow | `961.673` / `586.064` / `456.925` MB | object strings `15 GB` → ~1/3 |

- **Datetime**: C engine pickup dtype `str`; PyArrow engine `datetime64[s]`; `dtype_backend="pyarrow"` `timestamp[s][pyarrow]`. No `parse_dates`.
- **String RAM on this file**: the three `str` columns drop from object `569.127` MB to pandas 3 `str` `193.518` MB (`0.34` — the speaker’s “about one-third”). The full frame only falls to `0.6094` of object-string RAM because most taxi columns are numeric.
- **400k-row persist (same slice)**: CSV `42.131` MB load `0.2419 s` (C) / `0.1050 s` (PyArrow); Feather `15.393` MB / `0.0238 s`; Parquet `7.886` MB / `0.0312 s`.
- **Column vs row (400k slice)**: `str.contains` `1.0180×`, `nlargest` `1.0209×`, `groupby` `1.1482×` (near parity, as the speaker said after pandas 3 strings). `value_counts` on `PULocationID` is `1.4064×` with the PyArrow backend (`2.5466` vs `1.8107` ms). Scalar `df.iloc[i]` row rebuilds are `1.9933×` slower (`25.7023` vs `12.8947` ms for 400 lookups) — columnar Arrow still pays for row assembly (speaker cited ~25–30% on a different workload). Vectorized `iloc[idx]` take of 3,000 rows is `0.8679×` (not the slow path). Timings are medians on a shared 8-core box and vary by ~10–20% between runs; sizes and memory figures are stable.
- **Interop**: `pa.Table.from_pandas` `0.0018 s` / `.to_pandas` `0.0017 s` (400k). DuckDB `count(*)` on the TLC Parquet: `3,066,766` in `0.0342 s`; `avg(fare_amount)` on the pandas frame `19.977713` (matches pandas). Polars `scan_parquet` count `0.0058 s`.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_34_pyarrow_pandas/artifacts/row34_pyarrow_pandas.png` (4-panel: full-file load time, on-disk size, in-memory footprint, column-vs-row time ratios).

**Bottom Takeaway**: *On this taxi extract, PyArrow is already in pandas 3 — `engine="pyarrow"` is the remaining CSV lever, Parquet/Feather beat CSV on size and load, and `dtype_backend="pyarrow"` is a type/NA choice, not a must for speed. Do not quote the speaker’s 8.47 s / 15 GB numbers as if they were this file.*

---

# Slide Plan — Row 35: The illusion of sequential execution in PySpark

- **Source Talk**: Pier Paolo La Pastina — *The illusion of sequential execution in PySpark* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=7AQYPFu_HJI
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_35_pyspark_sequential_illusion/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_35_pyspark_sequential_illusion/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_35_pyspark_sequential_illusion/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_35_pyspark_sequential_illusion/artifacts/row35_pyspark_sequential_illusion.png`
- **GPU Needed**: No (PySpark 4.3.0, OpenJDK 17, `local[3]`, CPU-only)
- **What is real**: Both scripts run live Spark 4.3.0. Level 2 uses the real NYC TLC Yellow Taxi January 2023 Parquet (`3,066,766` trips) plus `taxi_zone_lookup.csv` (`265` zones). Sample is a deterministic `400,000` rows (`random_state=35`).
- **What is not reproduced**: The speaker’s original production pipeline (years-old two-table overwrite at Agile Lab); Airflow orchestration (Airflow is not installed — DAG is sketched, not executed); Spark SQL `INSERT OVERWRITE` of a table being read (Spark 4.3 raises `UNSUPPORTED_OVERWRITE.TABLE`).

---

## Slide 1 — Lazy plans, not Python order: the second write re-scans table1

**Headline**: *Two `.write.mode("overwrite")` calls are two actions. Each builds its own plan. The second FileScan of `table1` sees the rows the first write just put there.*

**Core Idea (Level 1 toy — verified in `artifacts/level1_summary.json`, Spark 4.3.0, `8` rows, `11.4088 s`)**:
- Transformations (`read`, `withColumn`, `join`) do nothing. Each action compiles a plan. Action 2’s plan still says `FileScan parquet …/table1` (`n_filescan=2` on the join).
- Naive sequential overwrite **silently doubles** every joined value: ground-truth sum `360` becomes `720` (`delta=360`). All `8/8` rows are wrong. No exception.
- `cache()` / `persist(MEMORY_ONLY)` held the original snapshot (`held_matches_gt=true`, `InMemoryTableScan`). `unpersist()` rebuilt `FileScan` of the overwritten table and restored the doubled rows. Talk score **1/5**.
- `checkpoint()` rewired the plan: `FileScan parquet` → `LogicalRDD` / `Scan ExistingRDD` (`rewired_filescan_to_existing_rdd=true`). Join matches ground truth. Talk score **4/5**.
- Medallion bronze → silver (different paths) matches ground truth; bronze is untouched. Talk score **5/5**.
- Spark SQL: `CREATE TABLE silver_t1 AS SELECT id, value*2 …`; joining `silver_t1` matches the naive corruption. Joining `bronze_t1` matches GT. Spark 4.3 blocks `INSERT OVERWRITE` of a table being read.

**Short Code Snippet**:
```python
df1 = spark.read.parquet(table1)          # transformation
df2 = spark.read.parquet(table2)
out1 = df1.withColumn("value", col("value") * 2)
out2 = df2.join(df1, "id")                # expects ORIGINAL table1
out1.write.mode("overwrite").parquet(table1)   # action 1
out2.write.mode("overwrite").parquet(table2)   # action 2: FileScan table1 AGAIN
# fix: df1_cp = df1.checkpoint()  →  Scan ExistingRDD, not FileScan
```

**Bottom Takeaway**: *The DataFrame API is declarative. If you did not tell Spark to snapshot source1, the second action re-reads the table you just overwrote. Prefer one job, one table; `checkpoint()` is the code-level patch.*

---

## Slide 2 — 400k NYC taxi trips: naive overwrite moves USD 454,909.92 and corrupts 7/7 boroughs

**Headline**: *On a `400,000`-trip sample of TLC January 2023, a two-table job that cleans trips then overwrites zone stats from “the original trips” silently drops `23,811` trips and shifts fares by `454,909.92` USD — unless the source is checkpointed or written bronze → silver.*

**Real Open-Source Dataset**:
- NYC TLC Yellow Taxi, January 2023 — `/workspace/pydata-hackathon/data/row29_nyc_taxi/yellow_tripdata_2023-01.parquet` (`3,066,766` rows). Deterministic sample `n=400,000`, `seed=35`.
- Taxi zone lookup — `/workspace/pydata-hackathon/data/taxi_zone_lookup.csv` (`265` zones, `69` Manhattan LocationIDs).
- Pipeline: overwrite `trips_tbl` (drop `fare<=0` / `distance<=0` / `passenger_count<1`, then add USD `2.50` Manhattan congestion surcharge); overwrite `zones_tbl` with per-borough stats joined from the **pre-overwrite** trips.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`; Spark 4.3.0 `local[3]`; GT fare `7,374,167.12` USD, GT tip `1,349,586.15` USD, GT trips `400,000`; `376,189` trips survive cleaning):

| Strategy | Matches GT | Fare delta (USD) | Tip delta (USD) | Trip delta | Wall-clock (s) | Source1 scan |
|---|---|---|---|---|---|---|
| Naive in-place overwrite | no | `454,909.92` | `-70,068.71` | `-23,811` | `2.4168` | FileScan `trips_tbl` |
| cache() held | yes | `0.0` | `0.0` | `0` | `1.3658` | InMemoryTableScan |
| cache() + unpersist | no | `454,909.92` | `-70,068.71` | `-23,811` | `1.0689` | FileScan `trips_tbl` |
| checkpoint() | yes | `0.0` | `0.0` | `0` | `1.2956` | Scan ExistingRDD |
| Medallion bronze → silver | yes | `0.0` | `0.0` | `0` | `0.8747` | FileScan `bronze_trips` |

- **7/7 boroughs** corrupted under naive / evicted cache. Manhattan: trips `354,096 → 334,029` (`-20,067`), fare `5,250,426.36 → 5,796,296.6` (`+545,870.24` USD) — filter drop plus `2.50 × 334,029` surcharge. Other boroughs only lose invalid rows (Queens fare `-40,509.86` USD).
- `checkpoint()` plan: `FileScan parquet` (`n_filescan=1`) → `LogicalRDD` / `Scan ExistingRDD` (`n_filescan=0`, `n_existing_rdd=1`).
- Spark SQL two `CREATE TABLE AS` statements: joining bronze trips matches GT; joining `silver_trips` matches the naive `454,909.92` USD fare delta.
- Spark 4.3 extra: a Spark overwrite of a cached parquet path **recaches from the new files** (`400,000 → 376,189`). The held-cache case pins `MEMORY_AND_DISK` and swaps the directory outside Spark so the snapshot can survive; `unpersist()` plus a fresh `FileScan` restores the bug. Talk still scores cache **1/5**.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_35_pyspark_sequential_illusion/artifacts/row35_pyspark_sequential_illusion.png` (4-panel: A. fare delta by borough, naive/evicted vs checkpoint/medallion; B. strategy scorecard vs talk scores; C. wall-clock on this box; D. whether the zones join re-scans mutated `trips_tbl`).

**What is real vs simulated / not reproduced**:
- Real: PySpark 4.3.0 plans and writes; TLC January 2023 Parquet + zone lookup; asserted GT vs naive vs cache vs checkpoint vs medallion; SQL `CREATE TABLE AS` mental model.
- Simulated: USD `2.50` Manhattan surcharge and the cleaning rule (talk did not specify this transform); `unpersist()` as eviction; directory-swap so a held cache can be measured against Spark 4.3 `recacheByPath`.
- Not reproduced: Agile Lab production tables; Airflow (`executed=false`); `INSERT OVERWRITE` of a table being read (`UNSUPPORTED_OVERWRITE.TABLE`); self-overwrite of a parquet path in the **same** action without `persist` (Spark 4.3 deletes the files it is reading). Action 1 is materialized so action 2 can show the talk’s re-scan.

**Bottom Takeaway**: *Architecture beats the checkpoint patch: one Spark job writes one table, sequence jobs in Airflow, keep bronze → silver so sources and targets are different paths. If you must self-update, land a staging table — or `checkpoint()` source1 so the logical plan says `Scan ExistingRDD`, not `FileScan parquet`.*

---

# Slide Plan — Row 36: Retrain, Recalibrate, or Neither?

- **Source Talk**: Kaushik Holla — *Retrain, Recalibrate, or Neither? Diagnosing Model Degradation* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=7iD3zd-Jc28
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_36_retrain_recalibrate_or_neither/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_36_retrain_recalibrate_or_neither/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_36_retrain_recalibrate_or_neither/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_36_retrain_recalibrate_or_neither/artifacts/row36_retrain_recalibrate_or_neither.png`
- **GPU Needed**: No (sklearn HGB + FrozenEstimator/CalibratedClassifierCV on CPU; both scripts exit 0)

---

## Slide 1 — Cost spiked. Blind retrain is the wrong default.

**Headline**: *Three months can post the same “cost jumped” Slack. Only one of them wants a new model.*

**Core Idea (Level 1 Toy — SIMULATED credit DGP, 16,000 rows, seed 36; FN:FP = 4:1, Bayes t* = 0.20)**:
- Shipped HGB + isotonic on a 6k/1.2k/1.2k/7.6k train/cal/test/prod split. Test cost/1k = **479.2**, AUC = **0.761**, train default rate = **20.6%**.
- Each failure mode is a 2,000-account month whose *headline* is a cost spike. A diagnostic engine that looks at KS, AUC, and the predicted-vs-actual base rate routes all three correctly.

| Failure mode | What you see | Wrong reflex | Targeted fix | Cost /1k |
|---|---|---|---|---|
| **Upstream bill/1000** | KS = **1.00**, bill mean × **0.0010**, flags → 0 | Retrain on the buggy feed | **Fix the pipeline** | **812.0 → 494.5** (−39.1%). Retrain-then-score-on-clean: **797.0** (bug baked in). |
| **Prior shift to 42%** | Pred **24.4%** vs actual **42%**, AUC **0.735** (test 0.761) | Retrain on old+new mix | **Prior log-odds correction** (0 retrain) | **706.5 → 574.0** (−18.8%). Mix-retrain (old data dominates): **712.5**. |
| **Payment-relief labels** | KS = **0.024** (quiet), AUC **0.636** | Recalibrate | **Retrain on post-change labels** | AUC recal **0.622** (ranking unchanged). Retrain AUC **0.681**, cost **581.5 → 532.5**. |

- Borderline scores in [0.10, 0.20]: test actual default **11.6%** (mean p **16.3%**); after the prior shift they default at **31.9%** with mean p still **17.0%** — the ranking is fine, the probabilities are from a 21% world.

**Short Code Snippet (Bayes threshold + prior correction + the routing)**:
```python
t_star = 1 / (1 + c_fn / c_fp)   # 0.20 when FN:FP = 4:1

def prior_correct(p, pi_old, pi_new):
    lo = np.log(p / (1 - p))
    lo += np.log((pi_new / (1 - pi_new)) / (pi_old / (1 - pi_old)))
    return 1 / (1 + np.exp(-lo))

# extreme KS (unit bug) → fix pipeline
# actual − pred gap, AUC still in ballpark → prior_correct
# ECE-above-t* spike, ranking intact → recalibrate
# FN:FP memo → retune t* = 1/(1+c_fn)
# AUC collapsed, KS quiet → retrain
# else in-band → do nothing
```

**Bottom Takeaway**: *The metric that moved tells you which tool to reach for. Retraining is for a changed P(y|x), not for a broken export, a new base rate, or a new loss ratio.*

---

## Slide 2 — UCI credit default: six production months, six different fixes

**Headline**: *On 30,000 real UCI accounts we ship HGB+Platt (cost/1k **482.7**, AUC **0.784**, Brier **0.134**, ECE **0.012**). A 200-month band plus six injected prod months recovers Holla’s playbook.*

**Real Open-Source Dataset**:
- UCI Default of Credit Card Clients, cached at `/workspace/pydata-hackathon/data/row36_uci_credit/uci_credit_card_default.csv`. **30,000** accounts, default rate **22.12%**, 23 raw columns (LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE, PAY_0..PAY_6, BILL_AMT1..6, PAY_AMT1..6).
- **14 engineered features** (37 total): `util_1`, `util_mean`, `util_max`, `pay_ratio_1`, `pay_ratio_mean`, `max_delay`, `mean_delay`, `n_delayed`, `n_duly`, `bill_trend`, `pay_trend`, `total_bill`, `total_pay`, `pay_to_bill`.
- Stratified split **15,000 / 3,000 / 3,000 / 9,000** train/cal/test/prod_pool. sklearn 1.10 `FrozenEstimator` + `CalibratedClassifierCV` (`cv=None`) for Platt and isotonic. t* = **0.20**. Cost = (4·FN + 1·FP) per 1,000 accounts.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

Six model variants on test (n=3,000). Cost winner, and the model we ship, is **HGB+Platt**. Talk shipped HGB+isotonic.

| Model | AUC | Brier | ECE | ECE ≥ t* | Cost /1k | Flags /3k |
|---|---|---|---|---|---|---|
| **HGB+Platt (shipped)** | **0.784** | **0.134** | 0.012 | 0.022 | **482.7** | 1,046 |
| HGB+isotonic (talk’s pick) | 0.783 | 0.134 | **0.010** | **0.019** | 491.3 | 772 |
| HGB uncalibrated | 0.784 | 0.133 | 0.015 | 0.026 | 484.7 | 1,057 |
| LR+Platt | 0.746 | 0.142 | 0.013 | 0.027 | 510.0 | 948 |
| LR uncalibrated | 0.746 | 0.142 | 0.012 | 0.026 | 510.3 | 954 |
| LR+isotonic | 0.744 | 0.143 | 0.020 | 0.051 | 515.3 | 799 |

**Normal operating band** (bootstrap 200 months of n=2,000 from test, drop 5 best + 5 worst): cost **437.5–534.5** (talk 471–541); flag ceiling **734** (talk **729**); median flags **696.5**; staff = 1.2× median = **836** (talk **833**).

| Month (talk) | Injected failure | Key signals | Action | Cost /1k before → targeted |
|---|---|---|---|---|
| S1 (M3) | Noise | Cost **461.0** in band, flags **716**, KS **0.029** | **Do nothing** | 461.0 → 461.0 |
| S2 (M4) | BILL_AMT ÷ 1000 | KS **0.958** (`util_max`); bill mean **51,151 → 52.4** (×**0.0010**); flags **1,309** | **Fix pipeline** | **625.0 → 491.0**. Blind retrain, then score on *clean* data: **538.5** (bug baked in). |
| S3 (M5) | 42% default mix | Pred **26.8%** vs actual **42%**, AUC **0.780** (flat), ECE **0.152**. Slice p∈[0.10,0.20]: actual **32.2%** vs mean p **14.5%** (test slice **14.6%** / **14.1%**) | **Prior-correct** | **691.5 → 503.0** (Brier 0.210→0.185, ECE 0.152→0.027), flags **908 → 1,571**. Staff-capped at **836**: cost **703.0** — the model is fixed, the queue is not. Mix-retrain (15k old + 500 new): **617.0**. |
| S4 (M6) | High-p score warp | Flags **517** (floor **652**); overall ECE **0.062** vs ECE≥t* **0.219** | **Recalibrate** | ECE≥t* **0.219 → 0.060**, overall ECE **0.062 → 0.027**. Cost **430.5 → 435.0** (already a quiet month; the win is calibration). |
| S5 (M8) | FN:FP 4:1 → 8:1 | AUC **0.782**, ECE **0.019**, KS quiet, cost **779.5** at t=0.20 | **Retune t*** = 1/(1+8) = **0.111** | **779.5 → 619.0**, flags **710 → 1,244**. Talk’s t=0.10: **627.5**. Blind retrain still at t=0.20: **728.5**. |
| S6 (M9) | Payment-relief labels | KS **0.033** (quiet), actual **15.5%**, AUC **0.629** (test 0.784) | **Retrain** | AUC **0.629 → 0.752**, cost **585.0 → 467.0**. Isotonic-only: AUC **0.644**, cost **578.0** (cannot recover ranking). |

The diagnostic engine routed all **6/6** months to the talk’s action.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_36_retrain_recalibrate_or_neither/artifacts/row36_retrain_recalibrate_or_neither.png` (4-panel: A. 200-month cost band + six prod months; B. row-normalised KS / AUC-drop / ECE / ECE≥t* / base-rate gap; C. reliability before vs after prior-correction and isotonic recalibration; D. cost before vs targeted intervention vs blind retrain).

**What is real vs simulated / not reproduced**:
- Real: UCI 30,000-row CSV, 14 documented domain features, stratified 50/10/10/30 split, sklearn HGB vs LR × {uncal, Platt, isotonic} via `FrozenEstimator`, 200-month bootstrap band, KS two-sample on inputs, Bayes t*=0.20, all six routing decisions.
- Simulated: Level 1 DGP; Level 2 prod *injections* on the held-out 9,000 (bill/1000, 42% resample, monotonic high-p warp, FN=8 memo, PAY_0≥2 relief relabel). The warp and relief policy are ours, not the speaker’s unpublished notebook.
- Not reproduced: talk’s shipped **HGB+isotonic cost 505 / AUC 0.70 / ECE 0.02** — we get AUC **0.78** (standard for this dataset) and ship **HGB+Platt** at **482.7** because it wins on cost; isotonic is **491.3** with ECE **0.010**. Talk M4 flags **770** vs our **1,309** (same /1000 bug, larger flag spike). Talk prior+staff **751→746**; our unconstrained prior **691.5→503**, and a staff cap of **836** leaves cost at **703** (same staffing lesson). Talk ECE **0.046 / 0.14** vs our injected **0.062 / 0.219**. Talk typical bill **22,400→21** (ratio 0.0009, near the UCI median); we report means **51,151→52.4** (ratio 0.0010). Speaker hyperparameters / notebook were not released; we did not tune to force 0.70 AUC.

**Bottom Takeaway**: *Stand up the band before you ship (here cost 437.5–534.5, flag ceiling 734, staff 836). Then let KS, the base-rate gap, ECE-above-t*, the FN:FP memo, and AUC tell you whether to fix the pipe, shift log-odds, recalibrate, retune t*, retrain — or go back to lunch.*

---

# Slide Plan — Row 37: From Loop to Harness — Reliable LLM Agents in Pure Python

- **Source Talk**: Bruno Gonçalves — *From Loop to Harness — Reliable LLM Agents in Pure Python* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=3WjmJKWnXGg
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_37_llm_agent_harness_pure_python/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_37_llm_agent_harness_pure_python/level2_deep_dive.py`
  - Shared harness: `/workspace/pydata-hackathon/batch4/row_37_llm_agent_harness_pure_python/harness.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_37_llm_agent_harness_pure_python/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_37_llm_agent_harness_pure_python/artifacts/row37_llm_agent_harness_pure_python.png`
- **GPU Needed**: No (pure Python + GeoNames TSV; LLM calls are deterministic offline stand-ins)

---

## Slide 1 — A `while True` LLM+tools loop dies four ways; typed tools and a DAG catch all four before a tool runs

**Headline**: *Markdown-fenced JSON with the wrong field name, a hallucinated `get_weather` tool, an A↔B cycle, and uncapped retries all crash or spin a naive loop. A Pydantic v2 harness returns those failures as data, then halts at budget pressure 1.0.*

**Core Idea (Level 1 toy — Tokyo / Lisbon / Nairobi on real GeoNames)**:
- GeoNames `cities15000` has **34,298** cities in **244** countries. Real lookups: Tokyo **9,733,276** (`Asia/Tokyo`), Lisbon **517,802**, Nairobi **4,397,073**.
- Four naive `while True` outcomes: (1) fenced JSON + `city_name` instead of `name` → **crash**; (2) `get_weather` → **crash** (`hallucinated_tool:get_weather`); (3) cyclic DAG A↔B → **runaway** at 12 steps; (4) timeout retries with no cap → **runaway** at 12 steps.
- Harness: `extract_json` strips fences; `LookupCityArgs.model_validate` returns error-as-data (`name` field required); DAG validator rejects unknown tools and cycles **before** any call; budget pressure **1.0** action is `halt`. Thresholds **0.5** skip-optional, **0.8** skip-LLM, **1.0** halt.
- JSON-fix path (talk: ~95%): **19 / 20 = 95%** of scripted malformed payloads recovered (parser + one retry after the Pydantic error). One garbage string stayed unrecoverable.
- `LookupCity` JSON schema properties exported to the model: `country_code`, `name`. Runtime **0.148 s**.

**Short Code Snippet (error-as-data, then retry)**:
```python
parsed, perr = extract_json(llm_text)          # strips ```json fences
model, verr = LookupCityArgs.model_validate(parsed["args"])
# verr = {'loc': ('name',), 'type': 'missing', ...}  → send back as data
text2 = lm.complete(system="Fix this tool call", user=json.dumps(verr))
ok = LookupCityArgs.model_validate(extract_json(text2)[0]["args"])
# DAG: reject unknown tools / missing deps / cycles before execute_dag()
if budget.pressure() >= 1.0:  # also 0.5 skip optional, 0.8 skip critic
    return halt_with_partial()
```

**Bottom Takeaway**: *Stop before you call anything broken. Typed tools turn parse failures into retry fuel; a DAG check kills hallucinated tools and cycles; a [0, 1] budget is the only thing that stops the loop.*

---

## Slide 2 — 30 real GeoNames tasks: harness 30/30 vs naive 10/30; 4.55× / 3.86× parallel waves; 8.89× billed-token ratio; 50.9% cheaper than all-Opus

**Headline**: *On 34,298 GeoNames cities the naive loop finishes 10/30 tasks (14 crashes, 6 runaway, 3/3 hallucinated-tool escapes). The same 30 tasks through the harness finish 30/30, recover 8/8 malformed JSON plans, and replan 3 missing cities, with ThreadPoolExecutor speedups of 4.55× / 3.86×.*

**Real Open-Source Dataset**:
- [GeoNames cities15000](https://download.geonames.org/export/dump/cities15000.zip) (CC BY 4.0), cached at `/workspace/pydata-hackathon/data/row37_geonames/cities15000.txt`.
- **34,298** cities with population ≥ 15,000, **244** countries, **356** IANA timezones, total population **4,081,885,598**. Largest city: Shanghai **24,874,500**.
- Grounded facts used as tools: Tokyo **9,733,276** vs New York City **8,804,190**; London (GB) **8,961,989**; Sydney **5,638,830**; haversine Tokyo–Sydney **7,826.5 km**; UTC offsets at 2026-06-15 12:00Z — Tokyo **+9.0**, Nairobi **+3.0**, London BST **+1.0**. Japan: **1,300** GeoNames cities, total pop **141,330,654**. India **3,788** cities / **365,084,853**; US **3,413** / **217,282,396**; Brazil **2,379** cities.
- Tools are Pydantic v2 models (`LookupCity`, `GetTimezoneOffset`, `ComputeDistanceKm`, `CountryCityStats`, `FormatReport`) with JSON schema export, `model_validate` before every call, DAG waves on `ThreadPoolExecutor`, 3-tier memory, and a single `LM.complete` wrapper for the waterfall.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

| | Naive `while True` | Pure-Python harness |
|---|---|---|
| Completed / 30 | **10 (33.3%)** | **30 (100%)** |
| Uncaught crashes | **14** | **0** |
| Runaway (cycle / timeout) | **6** | **0** |
| Hallucinated-tool escapes | **3 / 3** | **0 / 3** |
| Malformed JSON recovered | 0 / 8 | **8 / 8 (100%)** |
| Missing-city replan | 0 (crash) | **3 / 3** |

- **Parallel waves** (real 8.00–14.99 ms simulated I/O, GIL released): 1-wave, 6 lookups **68.6 ms → 15.2 ms (4.52×)**; multi-wave, 10 tools in 2 waves of 4 then 6 **120.9 ms → 29.7 ms (4.07×)**.
- **3-tier memory** vs unbounded history over a 30-task session: last-call prompt **15,274** tok unbounded vs **985** tok 3-tier; cumulative billed **249,908** vs **28,097** (**8.89×**). Semantic cache **24 / 98 = 24.5%** hit on repeated city/country lookups (71 cached facts, 30 episodic summaries).
- **Budget pressure** on the Tokyo–Lisbon–Nairobi DAG: p=0.0 full (7 tools, 3 LLM); p=0.5 skip optional `CountryCityStats` (6 tools, 3 LLM, critic still runs); p=0.8 skip critic (6 tools, 1 planner LLM, asserts kept); p=1.0 halt (0 tools, 0 LLM, outcome `halt`).
- **Tiered cost** (scripted tokens × list prices Opus USD 15/75, Sonnet 3/15, Haiku 0.25/1.25 per MTok): all-Opus **USD 1.7570** vs Opus planner **0.7520** + Haiku worker **0.0083** + Sonnet critic **0.1017** = **USD 0.8620** (**50.9%** saved).
- Waterfall of one report from the `LM.complete` wrapper: plan **0.042 ms**, tools **85.7 ms**, deterministic assert **0.014 ms**, critic **0.024 ms** (11 spans). Runtime **1.049 s**.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_37_llm_agent_harness_pure_python/artifacts/row37_llm_agent_harness_pure_python.png` (4-panel: A. naive vs harness completion by fault class; B. unbounded quadratic vs 3-tier linear prompt tokens + semantic cache; C. sequential vs ThreadPoolExecutor waves and the LM.complete waterfall; D. budget pressure 0.5 / 0.8 / 1.0 and Opus/Haiku/Sonnet cost).

**What is real vs simulated / not reproduced**:
- Real: GeoNames `cities15000` index and every population, timezone, country aggregate, and haversine; Pydantic v2 schemas + `model_validate`; DAG cycle/unknown-tool/missing-dep rejection; `ThreadPoolExecutor` wave timings; 3-tier memory retrieval; budget controller; `zoneinfo` UTC offsets at a fixed 2026-06-15 snapshot.
- Simulated: planner / worker / critic **LLM strings** (deterministic adapters injecting fences, wrong fields, `web_search`, cycles, timeouts); **8–15 ms** tool I/O sleep so parallel speedups are measurable; USD cost from `len(text)//4` tokens at public Anthropic-like list prices; unbounded-history token series reconstructed from stored tool traces.
- Missing-info cities are **Xyzzyville / Rlyeh-on-Sea / Gondolin**. Atlantis (ZA, **82,736**), Shangri-La (CN, **186,400**), and El Dorado (US, **18,386**) are real GeoNames rows.
- Not reproduced: live Opus / Haiku / Sonnet API calls; the speaker’s GitHub notebooks against a live client; the travel-booking agent; evals from the Substack follow-up; human-in-the-loop async mentioned in Q&A.

**Bottom Takeaway**: *The product is the harness around the loop. On 34,298 real cities, Pydantic tools, a validated DAG, bounded 3-tier memory, and a [0, 1] budget turn four failure modes into a 30/30 geography agent that degrades cleanly.*

---

# Slide Plan — Row 38: Text-to-Analytics with Iceberg, PyDough, and BodoSQL

- **Source Talk**: Scott Routledge — *Text-to-Analytics with Iceberg, PyDough, and BodoSQL* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=8k1TLCVrBvc
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_38_text_to_analytics_iceberg_pydough/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_38_text_to_analytics_iceberg_pydough/level2_deep_dive.py`
  - Shared catalog: `/workspace/pydata-hackathon/batch4/row_38_text_to_analytics_iceberg_pydough/local_iceberg_catalog.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_38_text_to_analytics_iceberg_pydough/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_38_text_to_analytics_iceberg_pydough/artifacts/row38_text_to_analytics_iceberg_pydough.png`
- **GPU Needed**: No (CPU, PyDough + PyIceberg + DuckDB/SQLite)

---

## Slide 1 — Emit PyDough, not SQL: the knowledge graph rejects `suppliers.customers` before a join ever runs

**Headline**: *A Color Shop star schema with six named relationships compiles a 3-join light-color query and throws `PyDoughQDAGException` on the undefined `suppliers.customers` edge. The same hallucination is valid SQL and returns a 12-row cartesian.*

**Core Idea (Level 1 toy — Color Shop, synthetic, matching the talk)**:
- Four tables: **13** colors (RGB), **4** customers (incl. Quinton Sharma), **3** suppliers (Palette Emporium, Rainbow Ink, Midnight Paints), **48** shipments. Domain term: `light_color` ⇔ R, G, B all **> 100** (**5** light colors).
- PyDough metadata maps tables → collections and equijoins → named relationships: `colors.shipments`, `suppliers.shipments`, `customers.shipments` and the reverse `color` / `supplier` / `customer`.
- Valid NL stand-in (*five highest-price light shipments for Palette Emporium and Rainbow Ink*) compiles to SQL with **3 JOINs** (color + supplier + customer) and returns **5** rows: pale lavender / lavender / mint at prices **92, 79, 75, 72, 60**.
- Hallucinated `suppliers.CALCULATE(customer_name=customers.name)` is rejected (`PyDoughQDAGException`, unrecognized term `customers`). **4 / 4** invalid relationships caught (catch rate **100%**). Hand-written SQL `JOIN` with no key returns **12** = 3 × 4 rows.
- Real PyIceberg warehouse: RGB filter R,G,B > 100 scans **2 / 3** color files (prunes the dark file with max R = **80**). Runtime join filter discovers supplier IDs **{1, 2}** and drops partition **3** (files **3 → 2**). Selective supplier join materialises **34** rows vs unfiltered customer join **48**. Runtime **0.346 s**.

**Short Code Snippet (PyDough compiles; the KG blocks the hallucination)**:
```python
result = shipments.WHERE(
    (color.r > 100) & (color.g > 100) & (color.b > 100)
    & ISIN(supplier.name, ["Palette Emporium", "Rainbow Ink"])
).TOP_K(5, by=price.DESC()).CALCULATE(
    color_name=color.name, supplier_name=supplier.name,
    customer_name=customer.name, price=price)
# → 3 JOINs.  suppliers.customers → PyDoughQDAGException
# Iceberg: In("supplier_id", {1, 2}) drops partition 3
```

**Bottom Takeaway**: *Have the LLM emit PyDough over a knowledge graph. Undefined relationships fail at compile time; Iceberg min/max and partitions then skip the files a naive SQL scan would read.*

---

## Slide 2 — 500,000 real TLC trips: PyDough catches 3/3 bad joins; Iceberg prunes 12–16 of 24 files; selective join cuts 91.88% of intermediate rows

**Headline**: *On a 500,000-trip Iceberg warehouse over Jan 2023 Yellow Taxi, PyDough compiles 7/7 named-relationship analytics and rejects 3/3 hallucinated edges (raw SQL silently returns up to 132,500,000 cartesian rows). File-level min/max and partition pushdown cut the scan from 24 files to 8.*

**Real Open-Source Dataset**:
- [NYC TLC Yellow Taxi](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) `yellow_tripdata_2023-01.parquet`: **3,066,766** trips; this run uses a stride sample of **500,000** rows covering all **31** days, **243** pickup LocationIDs, **5** payment types.
- [TLC taxi zone lookup](https://d37ci6vzurychx.cloudfront.net/misc/taxi+_zone_lookup.csv): **265** zones, **7** borough labels. Airports: Newark (1), JFK (132), LaGuardia (138).
- Local PyIceberg warehouse (SQLite catalog, partitioned by `location_bucket = PULocationID // 50`, **6** partitions, **24** Parquet files). PyDough graph: `trips.pickup_zone` / `trips.dropoff_zone` and reverse `pickup_trips` / `dropoff_trips`. Domain terms: `high_tip`, `airport_trip`.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

| Guardrail | PyDough | Raw SQL |
|---|---|---|
| Valid multi-join queries compiled / executed | **7 / 7** | 7 / 7 |
| Nonsensical relationships (`zones.vendors`, `trips.driver`, `trips.customers`) | **3 / 3 rejected** | **3 / 3 ran** (132,500,000 / 500,000 / 70,225 rows) |
| Invalid catch rate | **100%** | **0%** |

- **Analytics (executed PyDough)**: top pickup zone JFK Airport **26,052** trips (avg tip **8.38**); airport pickups JFK **26,052** / LGA **14,459** / EWR **66** (mean fares **58.79 / 40.91 / 102.10**); Queens→Manhattan from JFK **12,987** trips, total fare **900,315.4**; credit-card dropoffs peak at Upper East Side North **19,637**.
- **Iceberg pruning** (24 files, 500,000 records): fare > 25 USD scans **12** (prunes **12**, **91,192** rows); pickup_day ≤ 10 scans **12** (prunes **12**, **147,123** rows); airport LocationIDs {1, 132, 138} and partition buckets {0, 2} scan **8** (prunes **16**, **167,589** rows in files, **40,577** airport trips after residual filter).
- **Latency (median of 3)**: Iceberg full scan **35.250 ms**; fare pushdown **29.440 ms**; partition + runtime join filter **19.436 ms**. DuckDB join unfiltered-first **32.880 ms** vs selective-first **10.254 ms**.
- **Join order**: unfiltered `trips JOIN zones` materialises **500,000** rows; filter 3 airport zones first materialises **40,577** (**91.88%** fewer; **459,423** rows saved). NDV pulocation_id **243**, zones **265**. Runtime **1.314 s**.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_38_text_to_analytics_iceberg_pydough/artifacts/row38_text_to_analytics_iceberg_pydough.png` (4-panel: A. PyDough compile/reject vs raw SQL on valid and nonsensical queries; B. Iceberg files scanned vs pruned; C. scan and join wall-clock; D. intermediate rows when the selective filter runs first vs last).

**What is real vs simulated / not reproduced**:
- Real: TLC Jan 2023 parquet and 265-zone lookup; PyDough V2 knowledge graph, `from_string` / `to_sql` / `to_df`; PyIceberg manifests with file-level min/max and identity partitions; DuckDB execution of compiled SQL; materialised join-order row counts.
- Simulated / stand-in: **LLM text-to-PyDough** is a deterministic question→code map (aisuite / pydough-analytics / live OpenAI not installed). **BodoSQL / Apache Calcite** runtime join filters are demonstrated by pushing discovered LocationIDs / supplier IDs into a PyIceberg `scan(row_filter=...)`, then executing with DuckDB, not Calcite+MPI.
- Not reproduced: Bodo DataFrames Iceberg writer, BodoSQL `sql()` over a filesystem catalog, live `client.ask`, HPC worker launch, remote object-store IO cost.

**Bottom Takeaway**: *Trustworthiness is a compiler over a knowledge graph; scale is metadata-aware scans. On 500,000 real taxi trips, PyDough stops 100% of undefined joins that SQL would run, and Iceberg skips two-thirds of the files before a byte of the residual join is read.*

---

# Slide Plan — Row 39: Building HPC Interfaces with Flask and Open OnDemand

- **Source Talk**: Shaurita D. Hutchins — *Building HPC Interfaces with Flask and Open OnDemand* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=9lZbuI7xbCQ
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_39_hpc_interfaces_flask_ood/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_39_hpc_interfaces_flask_ood/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_39_hpc_interfaces_flask_ood/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_39_hpc_interfaces_flask_ood/artifacts/row39_hpc_interfaces_flask_ood.png`
- **GPU Needed**: No (Flask 3.1 `test_client`, Jinja2, Polars lazy scan, pandas eager load; CPU-only)
- **What is real**: Flask app with Blueprints + a real `passenger_wsgi.py` entry (syntax/import, interpreter on `PATH`); Jinja2 sbatch renderer with numeric field checks; Polars lazy 100×50 preview of real cached GSS CSV (Level 1) and NYC TLC Parquet/CSV (Level 2); 59,715-job Parallel Workloads Archive SDSC-SP2 trace.
- **What is stand-in / not reproduced**: No Open OnDemand Passenger, Lmod, Slurm, or pysam on this box. `spiderT.lua` is generated in Lmod’s schema from real scientific Python/HPC module names. `python -c pass` stands in for `module spider`. Talk wall-clock of ~3 min (per-package spider) and 1–2 s (Cheaha’s full spider cache) is Cheaha, not this box. VCF preview uses the stdlib (pysam is not installed).

---

## Slide 1 — Parse Lmod’s spider cache; type-check `#SBATCH` numbers

**Headline**: *Open OnDemand will not boot a Flask app without `passenger_wsgi.py` and the right Python on `PATH`. Do not shell out `module spider` per package — parse `spiderT.lua` and cache completed jobs forever.*

**Core Idea (Level 1 Toy — verified in `artifacts/level1_summary.json`, elapsed `0.4623` s, Python `3.12.16`)**:
- **Passenger entry**: `passenger_wsgi.py` parses, exports `application`, pins `INTERP=/workspace/pydata-hackathon/.venv/bin/python`, and puts the interpreter directory on `PATH`. Missing this file is a hard OOD failure (talk).
- **Lmod cache vs subprocess**: 20-module `spiderT.lua` (`13,350` bytes) parses in `0.001480` s. Cached dict lookup is `5.62e-08` s. Eight real `python -c pass` spawns average `0.01553` s; projected 20 spawns `0.3106` s. Talk: per-package `module spider` ~3 min (`180` s) and threading is not viable under Passenger memory limits.
- **TTL**: completed-job cache hit `3.35e-07` s (forever). Git freshness with TTL `0.05` s: miss, hit, then miss after expiry (`git_factory_calls=2`); jobs stay cached. Production git TTL in the app is `3600` s.
- **Explorer + security**: Polars lazy preview of real GSS vocab CSV is `100` rows × `9` cols in `0.01058` s. Four traversal paths (`../../etc/passwd`, `/etc/passwd`, …) return HTTP **403**. Valid `cpus_per_task=8`, `mem_gb=32`, `time='02:00:00'` renders `#SBATCH --cpus-per-task=8`; 10/10 injection and schema payloads (`8; rm -rf /`, negative memory, `../../etc/passwd` output, `{{config}}`) return HTTP **400**.

**Short Code Snippet**:
```python
# passenger_wsgi.py — OOD boots this file, not app.py
if sys.executable != INTERP:
    os.execl(INTERP, INTERP, *sys.argv)
application = create_app()   # WSGI callable

modules = extract_modules(parse_spider_t_lua("spiderT.lua"))  # 0.001480 s, n=20
# cpus_per_task must be an int in [1, 128] — "8; rm -rf /" is HTTP 400
fields, script = render_sbatch({"cpus_per_task": 8, "mem_gb": 32, "time": "02:00:00"})
```

**Bottom Takeaway**: *The dashboard is a memory-constrained Passenger process. Parse the Lmod cache, cache immutable Slurm rows forever, and refuse non-numeric `#SBATCH` fields before Jinja2 runs.*

---

## Slide 2 — 59,715 real SDSC-SP2 jobs: cache the history, lazy-scan the files

**Headline**: *On the real 59,715-job SDSC-SP2 trace, Flask `/slurm/history` drops from `0.2935` s cold to `0.00810` s cached (`36.22×`, 50 hits). Polars `scan_parquet().head(100)` is `0.03350` s / `21.35` MB vs pandas eager `0.5409` s / `1000.4` MB on 3,066,766 TLC rows (`16.14×` / `46.86×`).*

**Real Open-Source Dataset**:
- **Parallel Workloads Archive** `SDSC-SP2-1998-4.2-cln.swf.gz` (`1,205,570` bytes) — IBM SP2 at SDSC, 1998-04-24 to 2000-04-29, max 128 procs. **`59,715` jobs**, **`43,117` completed**, **`16,598` failed_to_start**, **`437` users**, **6** queues. Local stand-in for live `sacct`.
- **NYC TLC Yellow Taxi** Parquet Jan 2023 (`45.465` MB, `3,066,766` rows × `19` cols) and CSV slice Jan 2024 (`11.364` MB, `200,000` rows × `11` cols).

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`; `OMP_NUM_THREADS=3`; elapsed `7.055` s):

| What | This box | Talk (Cheaha / OOD) |
|---|---|---|
| Lmod spiderT.lua | `400` modules, `228` families, `258.97` KB, parse `0.02825` s | 1–2 s on the full Cheaha cache |
| Per-module subprocess | `python -c pass` mean `0.01646` s; 25 spawns `0.3890` s; ×400 = `6.583` s (`233.0×` vs parse) | `module spider` ~3 min (`180` s) |
| Cached module lookup | all `400` names `2.78e-05` s | (in-process Flask cache) |
| `/slurm/history` | cold `0.2935` s → cached median `0.008103` s (`36.22×`, n=50) | completed jobs cached forever |
| Wait / runtime | median wait `121.0` s, mean `26474.2` s (max `5,398,691` s); median run `237.0` s | — |
| CPU efficiency | median `0.6857` on `41,425` completed jobs with `avg_cpu>0` | talk: efficiency tab still in progress |
| Parquet preview | Polars lazy `100×19` in `0.03350` s / `21.35` MB RSS Δ; HTTP `0.03404` s | first 100 rows × 50 cols, lazy |
| Parquet eager pandas | `3,066,766` rows in `0.5409` s / `1000.4` MB | Passenger cannot afford this |
| CSV 200k | Polars `0.01520` s / `0.0` MB RSS Δ vs pandas `0.02455` s / `52.77` MB (`1.615×`) | — |
| sbatch + explorer | `10/10` valid → 200, `10/10` invalid → 400; `4/4` traversals → 403 | type-check cpus-per-task |

Queue profile (median wait / run, jobs): express `23` / `62` s (`5,244`); high `374` / `287` s (`9,965`); normal `256` / `218` s (`30,141`, `22,474` completed); low `117` / `1,095` s (`14,009`); standby `23` / `35` s (`283`); No_Class wait `1,258` s (`73` jobs, `0` completed, runtime unknown). `/modules/?q=python` returns `62` hits after a `0.03342` s cold parse, then `0.000896` s cached.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_39_hpc_interfaces_flask_ood/artifacts/row39_hpc_interfaces_flask_ood.png` (4-panel: A. Polars lazy 100-row preview vs pandas eager full load — latency and RSS on the 3.07M Parquet and 200k CSV; B. Lmod spiderT.lua parse/cache vs per-module subprocess scaling, with Cheaha talk markers; C. SDSC-SP2 wait/runtime by queue plus Flask cold vs cached API latency; D. sbatch Jinja2 and explorer confinement scorecard, `20/20` + `4/4`).

**What is real vs simulated / not reproduced**:
- Real: SDSC-SP2 SWF job records; TLC Parquet/CSV; Flask 3.1 `test_client` HTTP; Jinja2 render; Polars lazy scans; pandas eager loads; `passenger_wsgi.py` import with `OOD_SKIP_REEXEC=1`.
- Stand-in: `spiderT.lua` generated from real package metadata (Lmod schema, no Lmod daemon); `python -c pass` for `module spider`; toy 12-row SWF and 20-module cache in Level 1; stdlib VCF reader.
- Not reproduced: UAB Cheaha / Ohio Supercomputer live OOD apps; Passenger memory envelope; pysam; talk’s ~3 min / 1–2 s wall-clock on Cheaha’s full module tree.

**Bottom Takeaway**: *A portal that lists modules, jobs, and parquet previews has to run inside Passenger’s RAM budget. Parse `spiderT.lua` once, cache completed jobs forever, lazy-scan `head(100)`, and reject `cpus_per_task='8; rm -rf /'` with HTTP 400 — the 59,715-job trace and the 3.07M-row taxi file both fit that pattern.*

---

# Slide Plan — Row 40: Sketching at Scale with Apache DataSketches

- **Source Talk**: Pushkar Devanahalli Gopalakrishna — *Sketching at Scale with Apache DataSketches* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=QyEPopQ9akU
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_40_apache_datasketches_at_scale/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_40_apache_datasketches_at_scale/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_40_apache_datasketches_at_scale/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_40_apache_datasketches_at_scale/artifacts/row40_apache_datasketches_at_scale.png`
- **GPU Needed**: No (Apache DataSketches Python bindings + 3.07M NYC TLC rows, CPU)

---

## Slide 1 — Distinct counts, set ops, and quantiles in a few kilobytes — if you shard at query grain

**Headline**: *A 50,000-event property stream (2,684 distinct sold IDs, 488 KB raw) compresses to a 4,136-byte HLL (lg_k=12, 1.01% error); investor-owned ∩ high-rent is exact at 354 via Theta; a late 400-key correction cannot be subtracted — 2/70 dirty leaves rebuilt from raw drop error from 14.4% to 1.06%.*

**Core Idea (Level 1 toy — simulated US listings/rents, labelled illustrative)**:
- **HLL** answers “how many unique properties sold?” Size grows with `lg_k`, not with the stream. Across `lg_k` in {8, 10, 12, 14}: **296 B / 3.36%**, **1,064 B / 0.420%**, **4,136 B / 1.01%**, **16,424 B / 0.905%**. Two 25k “month” shards unioned at `lg_k=12` sit **0.186%** from a single-pass HLL. Theoretical RSE is `1.04/sqrt(2^lg_k)`.
- **Theta** answers how populations relate. Investor-owned (3,517) ∩ high-rent ≥ $3,000 (1,245) = **354** (rel. error **0.00%**); investor-not-high A\\B = **3,163** (**0.00%**). Union of the two sets: 4,408 exact vs 4,381 estimate (**0.61%**).
- **KLL** answers the distribution. At `k=200` (2,332 B, normalized rank error 1.33%): P50 **$2,211** vs exact **$2,198** (rank error **0.0020**); P90 **$4,466** vs **$4,464**; P99 **$7,988** vs **$7,963**. Larger `k` buys rank accuracy and bytes.
- **You cannot filter inside a sketch.** A citywide HLL estimates **2,657** distinct; Seattle is **987** exact. The Seattle answer comes from merging the Seattle leaves (**990.2**, **0.33%** error). Shard daily × city × cohort at ingest; merge at query time.
- **Insert-only failure.** Sketches accept `update`, never delete. 400 phantom IDs flushed into 2 of **70** (day, city) leaves (**2.86%**) leave the parent HLL at **14.4%** error vs 2,684. A dirty-partition ledger plus rebuild of those 2 leaves and the parent from raw rows restores **1.06%**.

**Short Code Snippet (HLL merge + Theta ∩ + the delete you cannot run)**:
```python
from datasketches import hll_sketch, hll_union, update_theta_sketch, theta_intersection

h = hll_sketch(12)
for pid in sold_ids:
    h.update(int(pid))                 # single pass, ~4 KB compact
u = hll_union(12)
u.update(january_hll); u.update(february_hll)   # mergeable months

inter = theta_intersection()
inter.update(investor.compact()); inter.update(high_rent.compact())
# late void: there is no h.delete(pid). Flag the leaf, rebuild from raw.
```

**Bottom Takeaway**: *Trade a K-tuned statistical error bound for sublinear RAM and mergeable, one-pass summaries — and shard at the grain of the question, because a sketch is all-or-nothing.*

---

## Slide 2 — 3.07M real NYC taxi trips: 47.67 MB parquet → 155.8 KB of sketches; 3 weekly blobs beat 147 leaves

**Headline**: *On all 3,066,766 NYC TLC Yellow Taxi trips (Jan 2023), HLL lg_k=12 counts 139,033 distinct (PU, DO, hour) keys at 0.263% error in 4.04 KB; a 3-week citywide query reads 3 weekly rollups instead of 147 daily×borough leaves (49× fewer blobs); rebuilding 2/217 dirty leaves (0.92%) cuts naive HLL error from 6.74% to 1.30% and KLL fare P99 from 8.71% to 0.97%.*

**Real Open-Source Dataset**:
- [NYC TLC Yellow Taxi trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), January 2023 parquet cached at `/workspace/pydata-hackathon/data/row29_nyc_taxi/yellow_tripdata_2023-01.parquet` (**3,066,766** rows, **47.67 MB**) plus `/workspace/pydata-hackathon/data/taxi_zone_lookup.csv` (**265** zones, **7** boroughs including EWR and Unknown).
- **3,066,718** rows fall in January 2023; **48** out-of-range timestamps (2008/2022/Feb 2023) are included in citywide sweeps and omitted from the 31-day leaf store.
- Analog of the talk’s property IDs / rents / investor ∩ high-value: distinct `(PULocationID, DOLocationID, pickup_hour)` via HLL, trip-ID set ops via Theta (`payment_type==1` credit-card, `tip_amount>=5`, airport = RatecodeID ∈ {2,3} or PU/DO ∈ {1,132,138}), fare/tip quantiles via KLL.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

Accuracy vs size on all **3,066,766** trips (exact distinct OD-hour = **139,033**; credit-card **2,411,462**; high-tip **559,929**; airport **323,407**; credit ∩ high-tip **543,434**; airport ∩ high-tip **213,426**; triple **209,832**):

| Sketch | K / lg_k | Serialized | Estimate vs exact | Rel. error |
|---|---|---|---|---|
| HLL distinct OD-hour | 8 | 0.29 KB | 142,531 / 139,033 | **2.52%** |
| HLL | 10 | 1.04 KB | 141,114 / 139,033 | **1.50%** |
| HLL | 12 | **4.04 KB** | 139,399 / 139,033 | **0.263%** |
| HLL | 14 | 16.04 KB | 139,446 / 139,033 | **0.297%** |
| Theta credit ∩ high-tip | 10 | 32.4 KB (3 sketches) | 568,794 / 543,434 | **4.67%** |
| Theta credit ∩ high-tip | 12 | 146.8 KB | 553,412 / 543,434 | **1.84%** |
| Theta credit ∩ high-tip | 14 | 625.5 KB | 553,188 / 543,434 | **1.79%** |
| KLL fare P50 / P90 / P99 (exact $12.80 / $38.70 / $72.30) | k=100 | 1.43 KB | $12.80 / $38.70 / $89.10 | P99 **23.2%** |
| KLL fare | k=200 | 2.50 KB | $12.80 / $38.00 / $70.00 | P90 **1.81%**, P99 **3.18%** |
| KLL fare | k=400 | 4.77 KB | $12.80 / $38.70 / $70.00 | P90 **0.00%**, P99 **3.18%** |

Working set at production-like K (HLL-12 + 3× Theta-12 + KLL-200 fare + KLL-200 tip) = **159,536 B = 155.8 KB** vs **47.67 MB** parquet (**299×**), **153.3 MB** in-memory columns, **1.11 MB** exact unique-key array, **4.19 MB** Python `set`. Talk claim “~100 MB → ~2 KB” is the HLL-shaped end of this curve (4.04 KB HLL); Theta in estimation mode on millions of trip IDs is the larger blob.

**Hierarchical sketch store** (SQLite KV of serialized blobs, temp dir, cleaned up): **217** daily×borough leaves (31 × 7, all populated) plus weekly/monthly × borough/citywide rollups = **782** blobs, **1,192 KB**. 3-week citywide distinct OD-hour (Jan 1–21, exact **123,046**):

- Leaf-only: **147** blobs (21 days × 7 boroughs), **0.50 ms** median deserialize+merge, estimate **123,547** (**0.407%**).
- Weekly citywide rollups: **3** blobs (W1+W2+W3), **0.064 ms**, same estimate **123,547**. **49×** fewer blob reads, **7.85×** faster merge — the talk’s 18-month query as 1 year + 2 quarters.

**Late-correction dirty-partition ledger**: erroneous 8,000 phantom OD-hour keys (fare $999) plus **816** real voided (`fare<=0`) trips in **2023-01-15|Manhattan** (84,823 rows, 647 voids) and **2023-01-22|Queens** (9,725 rows, 169 voids). Naive insert-only keeps the phantoms. Flagging **2/217 = 0.92%** of leaves and rebuilding those 2 plus **7** parent week/month rollups from corrected raw rows:

- HLL: **6.74% → 1.30%** vs corrected exact 139,033.
- KLL fare P99: **8.71% → 0.97%**.
- KLL fare P90 stays **1.81%** both ways — $999 phantoms sit above P90, so P90 is the sketch’s own error, which a rebuild cannot beat.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_40_apache_datasketches_at_scale/artifacts/row40_apache_datasketches_at_scale.png` (4-panel: A. HLL / KLL-P99 / Theta relative error vs serialized KB on 3.07M trips; B. raw parquet vs exact set vs 155.8 KB sketches, 299×; C. 147 leaf blobs vs 3 weekly citywide rollups; D. naive insert-only drift vs 2-leaf rebuild).

**What is real vs simulated / not reproduced**:
- Real: all 3,066,766 TLC Yellow trips and the zone lookup; Apache DataSketches `hll_sketch` / `hll_union` / `update_theta_sketch` / `theta_intersection` / `theta_a_not_b` / `kll_floats_sketch`; SQLite KV of compact-serialized blobs; hierarchical daily→weekly→monthly and borough→citywide merges; dirty-partition rebuild from raw rows.
- Simulated / modelled: Level 1 property/rent stream (50k events); the 8,000 phantom keys and $999 fares injected into 2 leaves (the 816 voided fares are real `fare_amount<=0` rows in those partitions).
- Not reproduced: the talk’s US property/transaction extracts (~160M properties, 1.5B transactions, 2B rental records); BigQuery historical ingestion; Apache Beam/Dataflow fan-out; Postgres + Debezium CDC + Kafka + Flink streaming path; Bigtable as the hierarchical store. KLL compaction uses internal coin-flips, so P99 value-error varies slightly across runs; HLL and Theta estimates in these artifacts are deterministic for a fixed stream.

**Bottom Takeaway**: *A 47.67 MB month of trips collapses to 155.8 KB of mergeable sketches. Shard at query grain, keep coarse rollups so three weekly blobs cover three weeks, and treat late corrections as a dirty-leaf rebuild — sketches add, they never subtract.*

---

# Slide Plan — Row 41: Data Science in Observational Astrophysics

- **Source Talk**: Alain Andrade Valenzuela — *Data Science in Observational Astrophysics* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=PwGGzeQC8Zk
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/artifacts/row41_observational_astrophysics_fits_pyneb.png`
  - Extra PNG: `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/artifacts/level1_ifs_toy.png`
- **GPU Needed**: No (CPU; astropy 8.0.3, specutils 2.5.0, PyNeb 1.1.32)

---

## Slide 1 — A FITS cube is a NumPy array: median-combine, Gaussian1D, ring photometry

**Headline**: *Two simulated 1-hour VIMOS-style exposures reconstruct a 12×12×161 cube; 2-frame CR rejection leaves a 0.0007 residual (naive mean keeps 0.50), recovered Hβ / [O III] 5007 fluxes match truth to 11%, and oxygen is more compact than hydrogen (half-light 2.61 vs 3.82 spaxels).*

**Core Idea (Level 1 toy — simulated Leo A pointing, labelled as such)**:
- **FITS is parquet-with-a-telescope.** Primary header carries `OBJECT=LeoA_toy`, `TELESCOP=VLT`, `INSTRUME=VIMOS`, `EXPTIME=3600` s, and a TAN WCS at RA **149.858**°, Dec **30.746**°. HDU `STACK2D` is the fiber×wavelength product; `FIBERMAP` maps each `(y, x)` to a fiber (`−1` = missing).
- **Talk ETL, as a 3-D matrix problem.** Two 1-hour cubes, **36** cosmic-ray spikes each, **10** fibers missing in exp 1 only, **10** in exp 2 only, **6** missing in both. Combine: median of the pair when both exist (with min-of-pair when `|a−b|` flags a CR — median of two samples *is* the mean and would not reject spikes); copy the one available fiber; write **0** for the **6** missing-both spaxels (`n_zero_filled=6`).
- **CR rejection is a data-quality test.** Median residual at CR pixels = **0.0007** of the spike; a naive `nanmean` of the two frames leaves **0.50**.
- **Science on the cube.** Slice at Hβ **4862** Å and [O III] **5006** Å. Per-spaxel `astropy.modeling.Gaussian1D` (plus a `specutils.Spectrum` on the central spaxel) integrates the line. Median relative error vs ground truth: Hβ **0.113**, [O III] 5007 **0.111** on **75** high-SNR spaxels.
- **Talk morphology.** Half-light radius Hβ **3.82** pix > [O III] **2.61** pix. Ring photometry: [O III]/Hβ = **0.830** in the inner two rings vs **0.122** in the outer two — oxygen more centrally concentrated, hydrogen more extended.

**Short Code Snippet (reconstruct + Gaussian1D area)**:
```python
cube = robust_combine(exp1, exp2)          # median of two; min-of-pair on CR spikes
cube[missing_in_both] = 0.0                # talk: leave the array as zeros
spec = Spectrum(flux=cube[y, x] * u.adu, spectral_axis=wave * u.AA)
g = models.Gaussian1D(amplitude=peak, mean=4861.33, stddev=2.4)  # local window
fit = LevMarLSQFitter()(g, w_window, spec_minus_cont)
area = fit.amplitude * fit.stddev * np.sqrt(2 * np.pi)           # ADU Å
```

**Bottom Takeaway**: *The industry ETL analogy in this talk is literal: header + WCS is the schema, the cube is the table, and a Gaussian integral per spaxel is the metric you actually publish.*

---

## Slide 2 — Real SDSS DR17 spectra, PyNeb 2000-draw O/H, and why Leo A needs outflows

**Headline**: *On two real SDSS DR17 galaxies, Gaussian1D + PyNeb give PP04 O3N2 12+log(O/H) = 8.502 (star-forming, 266-51630-1) and 8.602 (starburst, 275-51910-275). Closed-box / accretion overpredict Leo A by +0.60 dex; leaky-box (−0.033) and the gas-regulator (+0.002) land on 7.38.*

**Real Open-Source Data (not synthetic)**:
- Cached SDSS DR17 `spSpec` FITS at `/workspace/pydata-hackathon/data/row41_astro/`:
  - `sdss_spec_0266_51630_0001.fits` — `CLASS=GALAXY`, `SUBCLASS=STARFORMING`, `z=0.02122`, **3818** pixels, `TELESCOP=SDSS 2.5-M`, `EXPTIME=3600` s, `SN_MEDIAN_ALL=39.05`. Rest-frame **3745–9019** Å (no [O II] 3727).
  - `sdss_spec_0275_51910_0275.fits` — `CLASS=GALAXY`, `SUBCLASS=STARBURST`, `z=0.10670`, **3820** pixels, `SN_MEDIAN_ALL=24.52`. Rest-frame **3446–8302** Å.
- Wrapped as `specutils.Spectrum` (`lambda_rest = 10**loglam / (1+z)`). Lines fit with `Gaussian1D` + `Linear1D` in the observed frame (tied widths; [O III] 4959/5007 = 1/2.98; [N II] 6548/6583 = 1/2.95). Cross-checked against HDU 3 `SPZLINE`.
- Talk instrument was VLT/VIMOS IFS of Leo A. That cube is **not** in the cache; Leo A enters as the talk’s literature point (`log M*=6.8`, `12+log(O/H)=7.38`, `μ=0.85`).

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

PyNeb Case B Hα/Hβ at `T_e=10,000 K`, `n_e=100 cm^-3` = **2.863**. **2000** flux MC draws; **1000** GCE tracks.

| Galaxy | log M*_fiber | Hβ / [O III] 5007 / Hα (ours vs SPZLINE rel. diff) | Hα/Hβ | c(Hβ) | PP04 O3N2 | PyNeb Te=10 kK |
|---|---|---|---|---|---|---|
| STARFORMING 266-51630-1 | **9.787** | 23.3 (20.4%) / 84.2 (3.3%) / 385.5 (22.0%) | **16.57** (stellar Hβ absorption; c set to **0**) | 0.00 | **8.502** [8.452, 8.543] | 8.105 (O++ only, lower limit) |
| STARBURST 275-51910-275 | **10.252** | 165.9 (14.2%) / 298.5 (17.7%) / 815.1 (15.8%) | **4.91** | **0.788** | **8.602** [8.591, 8.612] | **8.493** [8.456, 8.532] (O+ + O++) |

- Fiber M* is Bell+2003 M/L_r from fiber g−r (SF **0.826**, SB **0.509**), Chabrier −0.15 dex, Planck18 D_L (**95.6** and **510.0** Mpc) — a **3-arcsec fiber proxy**, not a Petrosian total mass. Tremonti et al. 2004 MZR at those masses: **8.897** and **9.008**; PP04 sits **0.395 / 0.406** dex lower (known T04 R23 vs PP04 O3N2 scale offset). At Leo A’s `log M*=6.8` the T04 polynomial (extrapolated below its fitted range) is **7.356**, next to the talk value **7.38**.
- Starburst [O II] 3726+3729 integrated flux **329.7**. No high-S/N auroral [O III] 4363, so PyNeb `getIonAbundance` uses assumed `T_e=10,000 K` and `12,000 K` (SB 12 kK: **8.190**). PP04 N2: SF **8.810**, SB **8.800**.
- GCE toys (`y=0.007`, `η=3.3`) at a Gaussian `μ` prior around **0.85**. Median 12+log(O/H) vs Leo A **7.38**: closed-box **7.979** (**+0.599** dex), accretion **7.977** (**+0.597**), leaky-box **7.347** (**−0.033**), gas-regulator **7.382** (**+0.002**). Star formation plus inflows/outflows beat closed-box/accretion for Leo A, as in the talk.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/artifacts/row41_observational_astrophysics_fits_pyneb.png` (4-panel: A. both real SDSS rest-frame spectra + Gaussian1D on Hβ / [O III] 4959/5007; B. 2000-draw PP04 O3N2 posteriors + PyNeb ionic for the starburst; C. Tremonti 2004 MZR with the 2 SDSS fiber-M* points and Leo A; D. 1000-track closed-box / accretion / leaky-box / gas-regulator vs Leo A).
- Extra toy pipeline: `/workspace/pydata-hackathon/batch4/row_41_observational_astrophysics_fits_pyneb/artifacts/level1_ifs_toy.png`.

**What is real vs simulated / not reproduced**:
- Real: both SDSS DR17 `spSpec` FITS (headers, `COADD` log-λ flux/ivar, `SPECOBJ` z/class, `SPZLINE` catalog); `specutils.Spectrum`; `astropy.modeling.Gaussian1D`; PyNeb `RecAtom('H',1)`, `Atom('O',3)`, `Atom('O',2)`, `RedCorr(law='CCM89')`; 2000-draw flux MC; 1000-draw GCE.
- Simulated / modelled: Level 1 VIMOS-style cube (the talk’s Leo A IFS cube is not cached); fiber stellar-mass proxy (Bell M/L, not an SDSS photometric catalog mass); GCE tracks are analytic toys with a Gaussian gas-fraction prior, not a hydro simulation; T04 curve below `log M*~8.5` is an extrapolation.
- Not reproduced: the VLT/VIMOS (or MUSE) Leo A data cube and the talk’s own 2000-draw PyNeb measurement on that cube; direct `T_e` from [O III] 4363; total-galaxy (Petrosian/cModel) stellar masses.

**Bottom Takeaway**: *Convert photons to a cube, fit Gaussians, push the line fluxes through PyNeb with their errors — and a dwarf like Leo A only sits at 12+log(O/H)=7.38 if the box is leaky.*

---
