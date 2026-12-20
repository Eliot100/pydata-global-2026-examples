# PyData Global 2026 — Verified DS & NLP Hackathon Examples

Runnable, **verified** two-level examples inspired by PyData Global 2026 talks:

- **Level 1 — Toy** (`level1_toy.py`): a small, self-contained demonstration of the core idea.
- **Level 2 — Deep Dive** (`level2_deep_dive.py`): the same idea applied to real open-source data
  (GSM8K, NYC TLC taxi trips, AG News, GSS, Hillstrom RCT, IBM Telco churn, …).

Each row folder contains the two scripts, an `artifacts/` folder with the verified outputs
(`level1_summary.json`, `level2_metrics.json`, and a chart PNG), and a `slide_plan.md`
describing the slides built from those results.

The talk index is in [`pydata_videos.csv`](pydata_videos.csv) / [`pydata_videos.xlsx`](pydata_videos.xlsx),
and the slide deck is [`pydata-nlp-deck.html`](pydata-nlp-deck.html) (single offline HTML file — download and open in a browser).

## Batch 1 (Rows 1–10)

Overview: [`batch1/SLIDE_PLAN_BATCH1.md`](batch1/SLIDE_PLAN_BATCH1.md) · manifest: [`batch1/manifest.json`](batch1/manifest.json)

| Row | Topic | Folder | Level 1 | Level 2 | Slide plan |
|---|---|---|---|---|---|
| 1 | Silent measurement bugs in LLM eval & telemetry | [row_01_silent_measurement_bugs](batch1/row_01_silent_measurement_bugs) | [level1_toy.py](batch1/row_01_silent_measurement_bugs/level1_toy.py) | [level2_deep_dive.py](batch1/row_01_silent_measurement_bugs/level2_deep_dive.py) | [slide_plan.md](batch1/row_01_silent_measurement_bugs/slide_plan.md) |
| 2 | Turning a Python bottleneck into a Rust module (Levenshtein) | [row_02_python_to_rust_levenshtein](batch1/row_02_python_to_rust_levenshtein) | [level1_toy.py](batch1/row_02_python_to_rust_levenshtein/level1_toy.py) | [level2_deep_dive.py](batch1/row_02_python_to_rust_levenshtein/level2_deep_dive.py) | [slide_plan.md](batch1/row_02_python_to_rust_levenshtein/slide_plan.md) |
| 3 | The database is not your data lake | [row_03_database_vs_datalake](batch1/row_03_database_vs_datalake) | [level1_toy.py](batch1/row_03_database_vs_datalake/level1_toy.py) | [level2_deep_dive.py](batch1/row_03_database_vs_datalake/level2_deep_dive.py) | [slide_plan.md](batch1/row_03_database_vs_datalake/slide_plan.md) |
| 4 | Lightweight provenance for large-scale ML experiments | [row_04_lightweight_ml_provenance](batch1/row_04_lightweight_ml_provenance) | [level1_toy.py](batch1/row_04_lightweight_ml_provenance/level1_toy.py) | [level2_deep_dive.py](batch1/row_04_lightweight_ml_provenance/level2_deep_dive.py) | [slide_plan.md](batch1/row_04_lightweight_ml_provenance/slide_plan.md) |
| 5 | Accurate predictions, wrong decisions | [row_05_causal_vs_observational](batch1/row_05_causal_vs_observational) | [level1_toy.py](batch1/row_05_causal_vs_observational/level1_toy.py) | [level2_deep_dive.py](batch1/row_05_causal_vs_observational/level2_deep_dive.py) | [slide_plan.md](batch1/row_05_causal_vs_observational/slide_plan.md) |
| 6 | Beyond trend lines — Bayesian period–cohort models with PyMC | [row_06_bayesian_period_cohort](batch1/row_06_bayesian_period_cohort) | [level1_toy.py](batch1/row_06_bayesian_period_cohort/level1_toy.py) | [level2_deep_dive.py](batch1/row_06_bayesian_period_cohort/level2_deep_dive.py) | [slide_plan.md](batch1/row_06_bayesian_period_cohort/slide_plan.md) |
| 7 | Counting what you can't keep — LLM telemetry sketches | [row_07_llm_telemetry_sketches](batch1/row_07_llm_telemetry_sketches) | [level1_toy.py](batch1/row_07_llm_telemetry_sketches/level1_toy.py) | [level2_deep_dive.py](batch1/row_07_llm_telemetry_sketches/level2_deep_dive.py) | [slide_plan.md](batch1/row_07_llm_telemetry_sketches/slide_plan.md) |
| 8 | Build, trace, and evaluate a personalized shopping agent | [row_08_shopping_agent_eval](batch1/row_08_shopping_agent_eval) | [level1_toy.py](batch1/row_08_shopping_agent_eval/level1_toy.py) | [level2_deep_dive.py](batch1/row_08_shopping_agent_eval/level2_deep_dive.py) | [slide_plan.md](batch1/row_08_shopping_agent_eval/slide_plan.md) |
| 9 | What your uplift curve isn't telling you | [row_09_uplift_diagnostics](batch1/row_09_uplift_diagnostics) | [level1_toy.py](batch1/row_09_uplift_diagnostics/level1_toy.py) | [level2_deep_dive.py](batch1/row_09_uplift_diagnostics/level2_deep_dive.py) | [slide_plan.md](batch1/row_09_uplift_diagnostics/slide_plan.md) |
| 10 | Eval-as-code — the test harness your LLM system needed yesterday | [row_10_eval_as_code](batch1/row_10_eval_as_code) | [level1_toy.py](batch1/row_10_eval_as_code/level1_toy.py) | [level2_deep_dive.py](batch1/row_10_eval_as_code/level2_deep_dive.py) | [slide_plan.md](batch1/row_10_eval_as_code/slide_plan.md) |

`batch1/row_09_uplift_curve/` is an earlier run of Row 9 (same scripts, slightly different artifact numbers); `row_09_uplift_diagnostics/` is the canonical one used by the slides.

## Batch 2 (Rows 11–20)

| Row | Topic | Folder | Level 1 | Level 2 | Slide plan |
|---|---|---|---|---|---|
| 11 | Beyond hello world — gRPC in Python for real systems | [row_11_grpc_real_systems](batch2/row_11_grpc_real_systems) | [level1_toy.py](batch2/row_11_grpc_real_systems/level1_toy.py) | [level2_deep_dive.py](batch2/row_11_grpc_real_systems/level2_deep_dive.py) | [slide_plan.md](batch2/row_11_grpc_real_systems/slide_plan.md) |
| 12 | Silent wrong results — a Spark storage-partitioned join bug | [row_12_spark_spj_bug](batch2/row_12_spark_spj_bug) | [level1_toy.py](batch2/row_12_spark_spj_bug/level1_toy.py) | [level2_deep_dive.py](batch2/row_12_spark_spj_bug/level2_deep_dive.py) | [slide_plan.md](batch2/row_12_spark_spj_bug/slide_plan.md) |
| 13 | How AI agents work in a data scientist's workflow | [row_13_ai_agents_ds_workflow](batch2/row_13_ai_agents_ds_workflow) | [level1_toy.py](batch2/row_13_ai_agents_ds_workflow/level1_toy.py) | [level2_deep_dive.py](batch2/row_13_ai_agents_ds_workflow/level2_deep_dive.py) | [slide_plan.md](batch2/row_13_ai_agents_ds_workflow/slide_plan.md) |
| 14 | Emil Hvitfeldt — *Preprocessing as a Contract* | [folder](batch2/row_14_preprocessing_contract) | [toy](batch2/row_14_preprocessing_contract/level1_toy.py) | [deep dive](batch2/row_14_preprocessing_contract/level2_deep_dive.py) | [plan](batch2/row_14_preprocessing_contract/slide_plan.md) |
| 15 | Deepyaman Datta — *One backend to validate them all - Pandera and Narwhals* | [folder](batch2/row_15_pandera_narwhals) | [toy](batch2/row_15_pandera_narwhals/level1_toy.py) | [deep dive](batch2/row_15_pandera_narwhals/level2_deep_dive.py) | [plan](batch2/row_15_pandera_narwhals/slide_plan.md) |
| 16 | Alessandro Pireno — *Deterministic Knowledge Graphs from Text* | [folder](batch2/row_16_deterministic_kg) | [toy](batch2/row_16_deterministic_kg/level1_toy.py) | [deep dive](batch2/row_16_deterministic_kg/level2_deep_dive.py) | [plan](batch2/row_16_deterministic_kg/slide_plan.md) |

| 17 | Rich Iannone — *How Your Docs Are Already Your API* | [folder](batch2/row_17_docs_as_api) | [toy](batch2/row_17_docs_as_api/level1_toy.py) | [deep dive](batch2/row_17_docs_as_api/level2_deep_dive.py) | [plan](batch2/row_17_docs_as_api/slide_plan.md) |
| 18 | Sheetal Borar & Niharika Krishnan — *Personalization in the Era of AI* | [folder](batch2/row_18_ai_personalization) | [toy](batch2/row_18_ai_personalization/level1_toy.py) | [deep dive](batch2/row_18_ai_personalization/level2_deep_dive.py) | [plan](batch2/row_18_ai_personalization/slide_plan.md) |
| 19 | Takeo Shibata — *CAD as Code - Reproducible Parametric 3D Design with Python* | [folder](batch2/row_19_cad_as_code) | [toy](batch2/row_19_cad_as_code/level1_toy.py) | [deep dive](batch2/row_19_cad_as_code/level2_deep_dive.py) | [plan](batch2/row_19_cad_as_code/slide_plan.md) |
| 20 | Todd Anderson — *Building Bodo’s High-Performance, Scalable GPU DataFrame Engine* | [folder](batch2/row_20_bodo_gpu_dataframe) | [toy](batch2/row_20_bodo_gpu_dataframe/level1_toy.py) | [deep dive](batch2/row_20_bodo_gpu_dataframe/level2_deep_dive.py) | [plan](batch2/row_20_bodo_gpu_dataframe/slide_plan.md) |

Overview: [`batch2/SLIDE_PLAN_BATCH2.md`](batch2/SLIDE_PLAN_BATCH2.md) · manifest: [`batch2/manifest.json`](batch2/manifest.json)

## Batch 3 (Rows 21–30; 9 actionable rows, Row 25 keynote skipped)

| Row | Topic | Folder | Level 1 | Level 2 | Slide plan |
|---|---|---|---|---|---|
| 21 | Paco Nathan — *How to get started in money laundering* (OCCRP Azerbaijani Laundromat graph) | [folder](batch3/row_21_az_laundromat_graph) | [toy](batch3/row_21_az_laundromat_graph/level1_toy.py) | [deep dive](batch3/row_21_az_laundromat_graph/level2_deep_dive.py) | [plan](batch3/row_21_az_laundromat_graph/slide_plan.md) |
| 22 | Nevasini Sasikumar — *World Models for Long-Horizon Computer Use* (OSWorld-Verified trajectories) | [folder](batch3/row_22_world_models_computer_use) | [toy](batch3/row_22_world_models_computer_use/level1_toy.py) | [deep dive](batch3/row_22_world_models_computer_use/level2_deep_dive.py) | [plan](batch3/row_22_world_models_computer_use/slide_plan.md) |
| 23 | Kavit Tolia — *Stress-testing multilingual embeddings beyond single words* (FLORES+ / Belebele) | [folder](batch3/row_23_multilingual_embeddings) | [toy](batch3/row_23_multilingual_embeddings/level1_toy.py) | [deep dive](batch3/row_23_multilingual_embeddings/level2_deep_dive.py) | [plan](batch3/row_23_multilingual_embeddings/slide_plan.md) |
| 24 | Dr. Nisha Arora — *Images Are Data - A scikit-image Segmentation Playbook* (BBBC039 nuclei) | [folder](batch3/row_24_skimage_segmentation) | [toy](batch3/row_24_skimage_segmentation/level1_toy.py) | [deep dive](batch3/row_24_skimage_segmentation/level2_deep_dive.py) | [plan](batch3/row_24_skimage_segmentation/slide_plan.md) |
| 26 | Eyal Kazin — *Don't Stop 'til You Get Enough - Precision Is the Goal* (Hillstrom RCT) | [folder](batch3/row_26_precision_is_the_goal) | [toy](batch3/row_26_precision_is_the_goal/level1_toy.py) | [deep dive](batch3/row_26_precision_is_the_goal/level2_deep_dive.py) | [plan](batch3/row_26_precision_is_the_goal/slide_plan.md) |
| 27 | Ángel Álvarez Pascua — *The Graph Is Guilty - Fraud Investigation in Python* (PaySim / Elliptic) | [folder](batch3/row_27_graph_is_guilty) | [toy](batch3/row_27_graph_is_guilty/level1_toy.py) | [deep dive](batch3/row_27_graph_is_guilty/level2_deep_dive.py) | [plan](batch3/row_27_graph_is_guilty/slide_plan.md) |
| 28 | Vincent D. Warmerdam — *Python, meet Red Alert (and friends)* (speaker's C&C unit-duel Datasette, OpenRA) | [folder](batch3/row_28_red_alert_nash) | [toy](batch3/row_28_red_alert_nash/level1_toy.py) | [deep dive](batch3/row_28_red_alert_nash/level2_deep_dive.py) | [plan](batch3/row_28_red_alert_nash/slide_plan.md) |
| 29 | Zulfian — *From Messy CSV to Natural-Language Insights* (NYC TLC Yellow Taxi Jan 2023) | [folder](batch3/row_29_messy_csv_nl_insights) | [toy](batch3/row_29_messy_csv_nl_insights/level1_toy.py) | [deep dive](batch3/row_29_messy_csv_nl_insights/level2_deep_dive.py) | [plan](batch3/row_29_messy_csv_nl_insights/slide_plan.md) |
| 30 | Nitish Agarwal — *Your RAG Pipeline Is a Data Pipeline - Freshness as a Contract* (posit-dev/pointblank docstring CDC) | [folder](batch3/row_30_rag_freshness_contract) | [toy](batch3/row_30_rag_freshness_contract/level1_toy.py) | [deep dive](batch3/row_30_rag_freshness_contract/level2_deep_dive.py) | [plan](batch3/row_30_rag_freshness_contract/slide_plan.md) |

Consolidated Batch 3 index: [SLIDE_PLAN_BATCH3.md](batch3/SLIDE_PLAN_BATCH3.md) · [manifest.json](batch3/manifest.json)

## Batch 4 (Rows 31–41; 10 actionable rows, Row 31 keynote skipped)

| Row | Topic | Folder | Level 1 | Level 2 | Slide plan |
|---|---|---|---|---|---|
| 32 | Jennifer Jiang-Kells — *When Valid JSON Isn't Enough* (Synthea FHIR R4 + RxNorm, healthchain) | [folder](batch4/row_32_valid_json_not_enough) | [toy](batch4/row_32_valid_json_not_enough/level1_toy.py) | [deep dive](batch4/row_32_valid_json_not_enough/level2_deep_dive.py) | [plan](batch4/row_32_valid_json_not_enough/slide_plan.md) |
| 33 | Egemen Tunçarslan — *0.99 R² in Testing, -3.06 in Production* (NASA PCoE Li-ion battery aging, group splits) | [folder](batch4/row_33_battery_group_split_leakage) | [toy](batch4/row_33_battery_group_split_leakage/level1_toy.py) | [deep dive](batch4/row_33_battery_group_split_leakage/level2_deep_dive.py) | [plan](batch4/row_33_battery_group_split_leakage/slide_plan.md) |
| 34 | Reuven M. Lerner — *The PyArrow revolution in Pandas* (NYC TLC Yellow Taxi Jan 2023) | [folder](batch4/row_34_pyarrow_pandas) | [toy](batch4/row_34_pyarrow_pandas/level1_toy.py) | [deep dive](batch4/row_34_pyarrow_pandas/level2_deep_dive.py) | [plan](batch4/row_34_pyarrow_pandas/slide_plan.md) |
| 35 | Pier Paolo La Pastina — *The illusion of sequential execution in PySpark* (NYC TLC Yellow Taxi + zones, Spark 4.3) | [folder](batch4/row_35_pyspark_sequential_illusion) | [toy](batch4/row_35_pyspark_sequential_illusion/level1_toy.py) | [deep dive](batch4/row_35_pyspark_sequential_illusion/level2_deep_dive.py) | [plan](batch4/row_35_pyspark_sequential_illusion/slide_plan.md) |
| 36 | Kaushik Holla — *Retrain, Recalibrate, or Neither? Diagnosing Model Degradation* (UCI Credit Card Default, 30k accounts) | [folder](batch4/row_36_retrain_recalibrate_or_neither) | [toy](batch4/row_36_retrain_recalibrate_or_neither/level1_toy.py) | [deep dive](batch4/row_36_retrain_recalibrate_or_neither/level2_deep_dive.py) | [plan](batch4/row_36_retrain_recalibrate_or_neither/slide_plan.md) |
| 37 | Bruno Gonçalves — *From Loop to Harness - Reliable LLM Agents in Pure Python* (GeoNames 34,298 cities, Pydantic v2 + DAG waves) | [folder](batch4/row_37_llm_agent_harness_pure_python) | [toy](batch4/row_37_llm_agent_harness_pure_python/level1_toy.py) | [deep dive](batch4/row_37_llm_agent_harness_pure_python/level2_deep_dive.py) | [plan](batch4/row_37_llm_agent_harness_pure_python/slide_plan.md) |
| 38 | Scott Routledge — *Text-to-Analytics with Iceberg, PyDough, and BodoSQL* (NYC TLC 500k in PyIceberg + PyDough KG + DuckDB) | [folder](batch4/row_38_text_to_analytics_iceberg_pydough) | [toy](batch4/row_38_text_to_analytics_iceberg_pydough/level1_toy.py) | [deep dive](batch4/row_38_text_to_analytics_iceberg_pydough/level2_deep_dive.py) | [plan](batch4/row_38_text_to_analytics_iceberg_pydough/slide_plan.md) |
| 39 | Shaurita D. Hutchins — *Building HPC Interfaces with Flask and Open OnDemand* (SDSC-SP2 59,715 HPC jobs + Polars lazy explorer + Flask) | [folder](batch4/row_39_hpc_interfaces_flask_ood) | [toy](batch4/row_39_hpc_interfaces_flask_ood/level1_toy.py) | [deep dive](batch4/row_39_hpc_interfaces_flask_ood/level2_deep_dive.py) | [plan](batch4/row_39_hpc_interfaces_flask_ood/slide_plan.md) |
| 40 | Pushkar Devanahalli Gopalakrishna — *Sketching at Scale with Apache DataSketches* (NYC TLC 3.07M trips, HLL/Theta/KLL in SQLite KV) | [folder](batch4/row_40_apache_datasketches_at_scale) | [toy](batch4/row_40_apache_datasketches_at_scale/level1_toy.py) | [deep dive](batch4/row_40_apache_datasketches_at_scale/level2_deep_dive.py) | [plan](batch4/row_40_apache_datasketches_at_scale/slide_plan.md) |
| 41 | Alain Andrade Valenzuela — *Data Science in Observational Astrophysics* (SDSS DR17 galaxy FITS + Astropy/Specutils/PyNeb) | [folder](batch4/row_41_observational_astrophysics_fits_pyneb) | [toy](batch4/row_41_observational_astrophysics_fits_pyneb/level1_toy.py) | [deep dive](batch4/row_41_observational_astrophysics_fits_pyneb/level2_deep_dive.py) | [plan](batch4/row_41_observational_astrophysics_fits_pyneb/slide_plan.md) |

Consolidated Batch 4 index: [SLIDE_PLAN_BATCH4.md](batch4/SLIDE_PLAN_BATCH4.md) · [manifest.json](batch4/manifest.json)

## Setup

```bash
git clone https://github.com/Eliot100/pydata-global-2026-examples.git
cd pydata-global-2026-examples
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Verified with Python 3.12.

## Run

```bash
cd batch1/row_01_silent_measurement_bugs
python level1_toy.py
python level2_deep_dive.py
```

Outputs are written to the row's `artifacts/` folder.

### Notes

- **Data cache path.** The Level 2 scripts cache downloaded datasets in `/workspace/pydata-hackathon/data`
  (hard-coded). Either create that folder (`mkdir -p /workspace/pydata-hackathon/data`) or change the
  `DATA` / `CACHE` path near the top of the script to a folder of your choice.
  Cached raw datasets, generated `.parquet` / `.sqlite` / `.duckdb` files and build outputs are not committed; the scripts download or regenerate them.
- **Row 2 (Rust).** Build the extension first:
  ```bash
  pip install maturin
  cd batch1/row_02_python_to_rust_levenshtein/rust_lev && maturin develop --release
  ```
- **Row 12 (Spark).** Needs a local Java runtime (Java 17+).
- **Row 19 (CAD).** gmsh needs `libGLU.so.1`; the scripts add `/workspace/pydata-hackathon/.venv/local_libs/usr/lib/x86_64-linux-gnu` to `LD_LIBRARY_PATH` themselves (or install `libglu1-mesa`).
- **Row 20 (Bodo).** In containers where Bodo's spawner cannot call `MPI_Comm_spawn`, the scripts relaunch themselves under the venv's `mpiexec -n 1`. The optional `gpu_bodo_vs_pandas.py` is unverified (no GPU on the build box).
- **Optional GPU / local-LLM scripts** (`gpu_local_llm_eval.py`, `gpu_local_judge_eval.py` in Rows 8 and 10) expect a local OpenAI-compatible server such as Ollama.
