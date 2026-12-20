# PyData Global 2026 — Batch 2 Consolidated Slide Plan (Rows 11–20)

- **Target Audience**: NLP & Data Science community (up to 2 HTML slides per idea)
- **Verification**: All 10 rows drafted with SuperGrok CLI (`grok-4.6 --reasoning-effort high`), executed on CPU with exit code 0, backed by real open-source datasets, and visually inspected charts.
- **Manifest JSON**: `/workspace/pydata-hackathon/batch2/manifest.json`

## Quick Index

| Row | Talk | Real Dataset | Chart PNG | Slide Plan |
|---:|---|---|---|---|
| 11 | Palak Jain & Stuti Jain - Beyond Hello World - gRPC in Python for Real Systems - PyData Global 2026 | AG News (fancyzhx/ag_news, n=1,000) | `/workspace/pydata-hackathon/batch2/row_11_grpc_real_systems/artifacts/row11_grpc_real_systems.png` | `/workspace/pydata-hackathon/batch2/row_11_grpc_real_systems/slide_plan.md` |
| 12 | Naveen Kumar Puppala - Silent Wrong Results - A Spark Join Correctness Bug - PyData Global 2026 | NYC TLC Yellow Taxi Jan 2024 (2,964,624 trips) + taxi zone lookup | `/workspace/pydata-hackathon/batch2/row_12_spark_spj_bug/artifacts/row12_spark_spj_bug.png` | `/workspace/pydata-hackathon/batch2/row_12_spark_spj_bug/slide_plan.md` |
| 13 | Maksym Bilychenko - How AI Agents Work in a Data Scientist's Workflow - PyData Global 2026 | IBM Telco Customer Churn (n=7,043) | `/workspace/pydata-hackathon/batch2/row_13_ai_agents_ds_workflow/artifacts/row13_ai_agents_ds_workflow.png` | `/workspace/pydata-hackathon/batch2/row_13_ai_agents_ds_workflow/slide_plan.md` |
| 14 | Emil Hvitfeldt - Preprocessing as a Contract - PyData Global 2026 | Ames Housing, De Cock 2011 (2,930 x 74) | `/workspace/pydata-hackathon/batch2/row_14_preprocessing_contract/artifacts/row14_preprocessing_contract.png` | `/workspace/pydata-hackathon/batch2/row_14_preprocessing_contract/slide_plan.md` |
| 15 | Deepyaman Datta - One backend to validate them all - Pandera and Narwhals - PyData Global 2026 | NYC TLC Yellow Taxi Jan 2024 (2,964,624 rows; 500k timed slice) | `/workspace/pydata-hackathon/batch2/row_15_pandera_narwhals/artifacts/row15_pandera_narwhals.png` | `/workspace/pydata-hackathon/batch2/row_15_pandera_narwhals/slide_plan.md` |
| 16 | Alessandro Pireno - Deterministic Knowledge Graphs from Text - PyData Global 2026 | 24 Wikipedia directors & films articles (61 gold triples) | `/workspace/pydata-hackathon/batch2/row_16_deterministic_kg/artifacts/row16_deterministic_kg.png` | `/workspace/pydata-hackathon/batch2/row_16_deterministic_kg/slide_plan.md` |
| 17 | Rich Iannone - How Your Docs Are Already Your API - PyData Global 2026 | pointblank 1.5.0 real docstrings/API corpus (505 objects, PyPI wheel) | `/workspace/pydata-hackathon/batch2/row_17_docs_as_api/artifacts/row17_docs_as_api.png` | `/workspace/pydata-hackathon/batch2/row_17_docs_as_api/slide_plan.md` |
| 18 | Sheetal Borar & Niharika Krishnan - Personalization in the Era of AI - PyData Global 2026 | MovieLens Latest Small (610 users, 100,836 ratings, 9,742 movies) | `/workspace/pydata-hackathon/batch2/row_18_ai_personalization/artifacts/row18_ai_personalization.png` | `/workspace/pydata-hackathon/batch2/row_18_ai_personalization/slide_plan.md` |
| 19 | Takeo Shibata - CAD as Code - Reproducible Parametric 3D Design with Python - PyData Global 2026 | European structural steel sections table (273 IPE/HEA/HEB/HEM/UB/UC rows, EN 10365 / ArcelorMittal) | `/workspace/pydata-hackathon/batch2/row_19_cad_as_code/artifacts/row19_cad_as_code.png` | `/workspace/pydata-hackathon/batch2/row_19_cad_as_code/slide_plan.md` |
| 20 | Todd Anderson - Building Bodo’s High-Performance, Scalable GPU DataFrame Engine - PyData Global 2026 | NYC TLC Yellow Taxi Jan 2024 (2,964,624 trips) + taxi zone lookup | `/workspace/pydata-hackathon/batch2/row_20_bodo_gpu_dataframe/artifacts/row20_bodo_dataframe.png` | `/workspace/pydata-hackathon/batch2/row_20_bodo_gpu_dataframe/slide_plan.md` |

Notes:
- Row 17: the coding agent is a deterministic offline simulator grounded in the real pointblank 1.5.0 API (no LLM API on this box); the talk's Claude Code numbers are cited, not reproduced.
- Row 20: Bodo runs on CPU via `/workspace/pydata-hackathon/.venv/bin/mpiexec -n 1` (plain `python` fails at MPI_Comm_spawn in this container; the script relaunches itself). The talk's GPU vs Dask-cuDF results are reported-by-speaker only; optional unverified GPU script `gpu_bodo_vs_pandas.py`.
- Row 19: gmsh needs libGLU; the scripts make `/workspace/pydata-hackathon/.venv/local_libs/usr/lib/x86_64-linux-gnu` available automatically.

---

# Slide Plan — Row 11: Beyond Hello World — gRPC in Python for Real Systems

- **Source Talk**: Palak Jain & Stuti Jain — *Beyond Hello World: gRPC in Python for Real Systems* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=Z50D11DbpPI
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_11_grpc_real_systems/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_11_grpc_real_systems/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch2/row_11_grpc_real_systems/artifacts/row11_grpc_real_systems.png`
- **GPU Needed**: No (CPU + grpcio 1.86.1 / protobuf 7.37.1 loopback, exit code 0)
- **Combined runtime**: ~9.6 s (level1 2.32 s + level2 7.25 s)

---

## Slide 1 — Four Decisions gRPC Will Not Make For You

**Headline**: *gRPC handles encoding, HTTP/2, and status codes. Schema compatibility, deadlines, memory bounds, and process lifecycle still belong to us.*

**Core Idea (Level 1 Toy Takeaways)**:

1. **Field numbers are forever.** Serialize `visitor_count=42000` as protobuf **int32 field #1** (`wire=0890c802`). Parse with a schema that **reused field #1 as string** → silent empty string `''`, **zero exceptions**, count vanishes. Safe evolution: keep field #1, add **field #2**, and `reserved 1, "visitor_count"` when deleting.
2. **Bound the wait.** gRPC has **no deadline by default**. A server that sleeps **2.5 s** against a client `timeout=0.25 s` raises `StatusCode.DEADLINE_EXCEEDED` in **0.25 s** (fail-fast). A timeout is not proof the server failed — a budget-aware retry helper **refused further attempts once remaining budget ≤ 0** (4 attempts × 0.12 s inside a 0.45 s budget).
3. **Every buffer needs a bound.** HTTP/2 flow control does not bound application queues. Streaming **16 × 96 KiB** distinct tokens: unbounded `list.append` peak **1.65 MiB** (linear curve); `asyncio.Queue(maxsize=4)` process-and-release peak **0.49 MiB** (flat).
4. **A channel belongs to its process.** After `os.fork()`, the child inherits the Python channel object but not gRPC-core C threads. An in-flight stream is **`CANCELLED: Stream removed (Closed on fork)`**. Fork-first workers that create a **fresh channel after fork** all succeed. Isolated in a subprocess so the parent always exits 0.

**Short Code Snippet (silent schema break vs reserved evolution)**:

```python
wire = VisitorV1(visitor_count=42000).SerializeToString()  # int32 field 1
broken = VisitorBroken(); broken.ParseFromString(wire)     # field 1 now string
assert broken.visitor_count == "" and broken.visitor_count.__class__ is str
# no exception — the integer was skipped (varint vs length-delimited)

safe = VisitorSafe(); safe.ParseFromString(wire)           # keep field 1, add field 2
assert safe.visitor_count == 42000
```

**Bottom Takeaway**: *Keep the magic, control the chaos — field numbers, deadlines, bounded queues, and per-process channels are policy, not library defaults.*

---

## Slide 2 — Four Experiments on 1,000 Real AG News Documents

**Headline**: *A local gRPC NLP scorer on `fancyzhx/ag_news` makes every pitfall measurable: 100% silent label loss, 84% timeouts at 10 ms, 38 MiB unbounded streams, and `Closed on fork`.*

**Real Open-Source Dataset**:
- **Source**: `fancyzhx/ag_news` (`default`, `train`, **n = 1,000**) via HuggingFace Datasets Server (`https://datasets-server.huggingface.co/rows?dataset=fancyzhx/ag_news&config=default&split=train&offset=0&length=100`), cached at `/workspace/pydata-hackathon/data/row04_ag_news.json`.
- **Labels**: World 212, Sports 142, Business 174, Sci/Tech 472; mean text 250 chars.

**Verified Deep-Dive Metrics**:
- **A. Schema evolution audit**: v1 wire = `int32 doc_id` + `int32 label` + `string text`. Broken v2 reuses **field #2 as string** → **1000/1000** silent empty labels (**100% corruption, 0 exceptions**). Safe v2 keeps field #2, adds **field #4 `label_name`**, reserves deleted #2 → **0% corruption** (1000/1000 int32 labels recovered).
- **B. Deadline sweep** (same 32 lognormal 16 ms + 5% 82–95 ms tail draws): **10 ms → 84.4%** `DEADLINE_EXCEEDED` (p50 **12.2 ms**, budget exhausted); **25/50 ms → 6.2%** (the two tail draws); **100 ms / 250 ms / none → 0%**. Uncensored p50 **~16 ms**, p95 **~52 ms**, p99 **~87 ms**. Retry-budget exhaustion tracks the deadline rate when each attempt consumes the remaining budget.
- **C. Streaming embeddings**: **150 × 256 KiB = 37.5 MiB** frames derived from real article text. Unbounded list peak **37.8 MiB**; bounded `Queue(maxsize=4)` **1.8 MiB**; `maxsize=16` **4.8 MiB**. Backpressure trades ~850 MiB/s for ~230 MiB/s and a flat RSS.
- **D. Multiprocessing lifecycle**: inherited in-flight stream → **`CANCELLED / Closed on fork` (0% success)**; fork-first pool of **4 workers**, fresh post-fork channels, **40/40 AG News RPCs (100%)**, 4 unique PIDs, p50 **1.0 ms**.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch2/row_11_grpc_real_systems/artifacts/row11_grpc_real_systems.png` (4-panel figure: A. 100% vs 0% silent corruption, B. deadline rate + p50/p95, C. peak memory unbounded vs bounded queues, D. inherited `Closed on fork` vs fork-first 40/40).

**Bottom Takeaway**: *Prediction reliability in a Python NLP service comes from schema discipline, explicit deadlines, bounded queues, and process-local channels — not from gRPC defaults.*

---

# Slide Plan — Row 12: Silent Wrong Results from a Spark Storage-Partitioned Join

- **Source Talk**: Naveen Kumar Puppala — *Silent Wrong Results: Diagnosing a Storage Partitioned Join Bug in Apache Spark* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=bJZQSErRRio
- **Audience**: NLP / Data Science / Data Engineering community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_12_spark_spj_bug/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_12_spark_spj_bug/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `artifacts/row12_spark_spj_bug.png`
  - PySpark 4.0.2 vs 4.0.3 snippet: `artifacts/pyspark_4.0.2_vs_4.0.3_reproducer.py`
- **GPU Needed**: No (Python Catalyst port + DuckDB oracle; no JVM on this box)

---

## Slide 1 — A DISTINCT that returns 505 instead of 500, with no error and no log

**Headline**: *Storage-Partitioned Join skipped the shuffle, then skipped the note that the hot key was split — Spark counted it six times.*

**Core Idea (Level 1 Toy Takeaways)**:
1. **SPJ trades a shuffle for trust in Iceberg layout.** Two tables (`orders`, `order_items`) partitioned by `order_id`, `spark.sql.autoBroadcastJoinThreshold=-1` and `spark.sql.sources.v2.bucketing.partiallyClusteredDistribution.enabled=true`. Spark walks the aisles instead of dumping every box on the floor.
2. **Partial clustering (SPARK-42038) splits a skewed key.** `order_id=123` lives in 20 files; the planner packs them into **6 tasks** and replicates the matching aisle. That is supposed to leave a marker: `KeyGroupedPartitioning(isPartiallyClustered=true)`.
3. **The marker was never written (SPARK-54378).** Buggy Spark 3.5.0–3.5.8 / 4.0.2 lets `HashPartitioningLike.satisfies0` treat the join output as a `ClusteredDistribution`. `EnsureRequirements` skips `Exchange` before `DISTINCT` / `GROUP BY` / `COUNT`. Each of the 6 tasks dedupes only its slice → **505** instead of **500** (+5 phantom rows). `error=None`, `warning=None`, job succeeded.
4. **SPARK-55848 (3.5.9 / 4.0.3 / 4.1.2 / master) restores the flag.** `satisfies0(ClusteredDistribution)` returns `false` when partially clustered, so an `Exchange(hashpartitioning(order_id))` is inserted and the count is 500. **Plain SPJ without downstream dedup still skips the shuffle.** NVIDIA RAPIDS marked the gap P0; Stackable shipped the patch.

**Short Code Snippet (Catalyst rule)**:
```python
def satisfies0(self, required):  # KeyGroupedPartitioning, SPARK-55848
    if isinstance(required, ClusteredDistribution) and self.is_partially_clustered:
        return False   # same key lives in several tasks → insert Exchange
    return super().satisfies0(required)  # buggy 4.0.2: super() matched ClusteredDistribution first
```

**Bottom Takeaway**: *Silent wrong results are the worst failure class — assert a golden distinct count, never that the job finished.*

---

## Slide 2 — Real NYC TLC skew splits JFK; a 1% laptop sample never does

**Headline**: *On 2.96M Yellow Taxi trips the same missing marker inflates DISTINCT 260 → 300+; a 1% laptop sample reports 260 and hides the bug.*

**Real Open-Source Dataset**:
- **Trips**: NYC TLC Yellow Taxi January 2024 parquet, `n = 2,964,624`, 260 distinct `PULocationID`s (https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet). Natural skew: JFK 132 = 145,240 trips, Midtown Center 161 = 143,471.
- **Zones**: `taxi_zone_lookup.csv`, 265 rows, inner-joined on `PULocationID = LocationID`.
- **Oracle**: DuckDB exact SQL. Planner: Python port of Catalyst SPJ (no JVM).

**Verified Deep-Dive Metrics** (DuckDB oracle, 2,964,624 trips, 260 distinct PULocationIDs):
- **(A) DISTINCT** (true = 260; patched SPARK-55848 and DuckDB stay at 260):
  - `rows_per_split=50k` → buggy **293** (+33) · 25 keys split, max 3 tasks
  - `25k` → buggy **349** (+89) · 37 keys, max 6
  - `10k` → buggy **520** (+260) · 49 keys, max 15 (JFK/Midtown/UES South = 15 tasks each)
  - `5k` → buggy **810** (+550) · 53 keys, max 30
- **(B) GROUP BY at 10k**: 520 group rows vs 260 true. JFK fare $8,627,709 splits into 15 fragments; a naive “first fragment” ($610,234) is **−93%** wrong. Summing fragments recovers the oracle (the join itself was correct).
- **(C) Scale × split sweep**: laptop **1% sample → 0 phantom at every budget** (HIDDEN/HIDDEN/HIDDEN/HIDDEN). 10% sample is still HIDDEN at 50k and 25k, then +8 / +33 at 10k / 5k. Full 2.96M is +33 / +89 / +260 / +550. This is why CI on a laptop never caught SPARK-54378.
- **(D) Harness 27/27 (100%)**: optimization ON vs OFF + golden DISTINCT + 20-file/6-task injector on the 1% sample (Midtown 161) recreates the talk’s +5 phantoms (buggy 201 vs golden 196). Version bisect: 3.5.0–3.5.8 / 4.0.2 wrong; 3.5.9 / 4.0.3 / 4.1.2 / master right. NVIDIA RAPIDS P0; Stackable shipped the patch.

**Visual**:
- Embed `artifacts/row12_spark_spj_bug.png` (4-panel: A DISTINCT vs split size, B GROUP BY fragments for hot zones, C scale×split heatmap with “HIDDEN” on the 1% row, D version bisect + harness checklist).

**Bottom Takeaway**: *Hunt silent wrong results by flipping the optimization, asserting golden counts, bisecting when a number moves with no code change, and seeding a hot key large enough to split.*

---

# Slide Plan — Row 13: How AI Agents Work in a Data Scientist's Workflow

- **Source Talk**: Maksym Bilychenko — *How AI Agents Work in a Data Scientist's Workflow* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=h9dCOvHOv8A
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_13_ai_agents_ds_workflow/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_13_ai_agents_ds_workflow/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `artifacts/row13_ai_agents_ds_workflow.png`
  - MDL contracts: `artifacts/saas_churn.mdl.yaml`, `artifacts/telco_churn.mdl.yaml`
- **GPU Needed**: No (CPU LightGBM + DuckDB, combined runtime 5.0s, exit code 0)

---

## Slide 1 — Three Silent Agent Failures on a Simulated SaaS Schema

**Headline**: *The query runs, the number is clean, and the meaning is still wrong — 82% of text-to-SQL errors are schema and semantics.*

**Core Idea (Level 1 Toy Takeaways — DuckDB SaaS, seed 2026)**:
- **Trap 1 (text-to-SQL)**: “Q1 2026 churn rate” has three legal SQLs and **zero SQL errors**: logo counting reactivations **6.30%** (the talk’s silent number), 90-day-reactivation-excluded **4.50%**, trial-included **8.84%**. A Wren AI–style YAML MDL pins paid logo churn excluding 90-day reactivation at **4.50%**.
- **Trap 2 (notebook agent)**: Customers who contacted support are **3.52×** more likely to churn; the agent recommends investing in support quality. Cancel-path tickets are the only cancel flow — drop them and the risk ratio is **1.00×**.
- **Trap 3 (AutoML leakage)**: Unsupervised-agent LightGBM with a post-churn `winback_flag` / exit NPS hits holdout **ROC-AUC = 0.992**. Human+AI leakage-free LightGBM on pre-churn features is **0.835**. A deterministic temporal + univariate-AUC≥0.90 validator catches the leak.

**Short Code Snippet (MDL pin vs three agent SQLs)**:
```python
# Wren AI MDL: paid logo, trials out, 90-day reactivation is NOT churn
pinned = mdl["metrics"][0]["sql"]          # -> 4.50%
agent  = AGENT_SQL["strict_logo_counting_reactivations"]  # -> 6.30%
assert abs(con.execute(pinned).fetchone()[0] - 0.045) < 1e-12
```

**Bottom Takeaway**: *Put a semantic layer in front of the LLM, force the assumption list, and keep a deterministic validator beside every agent number.*

---

## Slide 2 — Deep Dive: IBM Telco (n = 7,043) and the Verification Tax

**Headline**: *Four legal churn rates span 6.76%–30.50% on the same 7,043 rows; a five-check verifier turns 0/5 into 5/5.*

**Real Open-Source Dataset**:
- **Source**: IBM Telco Customer Churn (`n = 7,043` customers, `1,869` churned = **26.54%**), cached at `/workspace/pydata-hackathon/data/row13_telco_churn.csv` (URL `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`).

**Verified Deep-Dive Metrics**:
- **Pillar A (semantic layer)**: All customers **26.54%** (MDL pin) · mature tenure≥6 **19.83%** (what the unverified agent reported) · recurring contract **6.76%** · revenue-weighted MRR **30.50%**. Spread **23.75 pp**, max/min **4.5×**, SQL errors = 0.
- **Pillar B (confounding & reverse causation)**: Support-contact crude **RR = 3.56×**; product-tickets-only **RR = 1.01×**. Fiber crude RR **2.89** vs Contract-stratified MH RR **2.06**; TechSupport=`No` crude RR **3.51** (same 3.5× headline, a paid add-on, not a ticket).
- **Pillar C (5-fold stratified CV)**: Leaky agent AutoML **ROC-AUC = 0.996** · Human+AI LightGBM **0.846** · LogisticRegression **0.846** · label-shuffle null **0.501**.
- **Pillar D (verifier suite)**: Unverified agent **0/5** · Agent + deterministic verifier **5/5** (MDL pin, leakage AUC screen, shuffle null, reverse-causation, golden-set cohorts). Verification tax: **70/30 → 20/80**. Speaker token cost **~$20**.

**Visual**:
- Embed `artifacts/row13_ai_agents_ds_workflow.png` (4-panel figure: A. SQL metric spread, B. crude vs stratified RR, C. leaky vs clean ROC-AUC, D. five-check verifier gate).

**Bottom Takeaway**: *You can delegate SQL, EDA, and AutoML. Keep the metric definition, the leakage check, and the decision.*

---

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

---

# Slide Plan — Row 15: One backend to validate them all — Pandera and Narwhals

- **Source Talk**: Deepyaman Datta — *One backend to validate them all — Pandera and Narwhals* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=Z05Up_U4do0
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_15_pandera_narwhals/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_15_pandera_narwhals/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch2/row_15_pandera_narwhals/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch2/row_15_pandera_narwhals/artifacts/row15_pandera_narwhals.png`
- **GPU Needed**: No (CPU, pandera 0.37.1 / narwhals 2.31.0 / polars 2.2.0 / ibis 12.0.0 + DuckDB / pyarrow 26.0.1 / pandas 3.1.2)
- **Combined runtime**: 5.7 s (level1 1.8 s + level2 3.9 s), well under 25 s

---

## Slide 1 — One feeding-log schema, five dataframe types

**Headline**: *Declare the schema once. Opt into Narwhals (`pandera.set_config(use_narwhals_backend=True)`) and the same checks run on pandas, Polars, PyArrow, and Ibis — `from_native` → 14 lazy expressions → `to_native`.*

**Core Idea (Level 1 Toy Takeaways)**:

1. **The feeding log.** Unique `timestamp`, `amount` float `> 0`, `type ∈ {breast milk, formula}`. A −60 ml typo at 05:00 and a `'beast milk'` value fail; `validate()` returns the frame or a failure-cases table. `drop_invalid_rows=True` keeps the single 90 ml breast-milk row on every engine.
2. **Failure cases stay in-engine.** Native Ibis pulls failing rows into **pandas**. With the Narwhals backend they come back as an **Ibis table** — still a query, so a warehouse-sized NLP corpus is not collected just to print the error.
3. **One algorithm for `drop_invalid_rows`.** Native backends were ~2,700 (Polars) / 2,100 (Ibis) / 3,300 (PySpark) lines doing the same job, so PySpark accepted the option and returned every row. PyArrow and DataFusion later registered the shared backend in **51** and **64** lines.
4. **Documented gaps (asserted).** Wrapping pandas is still eager. Index / MultiIndex and Series schemas stay native. Element-wise Python UDFs **raise** on Ibis/SQL rather than silently collecting. Column `coerce` is a no-op with a warning on Narwhals Polars/Ibis. Uniqueness failures are **not** dropped.

**Short Code Snippet (opt-in shared backend, talk's feeding log)**:

```python
from pandera import set_config
import pandera.polars as pa   # or pandera.ibis / pandera.pandas / pandera.pyarrow

set_config(use_narwhals_backend=True)  # or PANDERA_USE_NARWHALS_BACKEND=True

schema = pa.DataFrameSchema({
    "timestamp": pa.Column(pl.Datetime, unique=True),
    "amount":    pa.Column(pl.Float64, pa.Check.gt(0)),
    "type":      pa.Column(pl.String, pa.Check.isin(["breast milk", "formula"])),
}, drop_invalid_rows=True)

clean = schema.validate(feeds, lazy=True)  # same native type you passed in
```

**Bottom Takeaway**: *Narwhals is an implementation detail — keep passing your LazyFrame, Ibis table, or PyArrow Table. Opt in until 1.0; the gaps above are why it is still a flag.*

---

## Slide 2 — The same schema on 2.96M real NYC taxi trips

**Headline**: *One taxi schema, four real engines: `drop_invalid_rows` row-count parity is exact, and Ibis failure cases stay a DuckDB query instead of a pandas pull of warehouse rows.*

**Real Open-Source Dataset**:
- **Source**: NYC TLC Yellow Taxi trip records, January 2024 (`yellow_tripdata_2024-01.parquet`, **n = 2,964,624**), official URL `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet`, cached at `/workspace/pydata-hackathon/data/yellow_tripdata_2024-01.parquet`.
- **Shared schema**: `fare_amount > 0`, `trip_distance >= 0`, `passenger_count ∈ [1, 6]`, `payment_type ∈ {1,2,3,4,5,6}`, `total_amount > 0`. Real TLC data has negative refunds/voids, zero-passenger rows, and `payment_type = 0` null-coded trips.

**Verified Deep-Dive Metrics** (`artifacts/level2_metrics.json`):
- **Full file census (2,964,624 trips):** 2,756,751 pass the schema; **207,873** fail at least one check. Real anomalies: `fare_amount ≤ 0` **38,341**, `passenger_count` null **140,162**, `passenger_count = 0` **31,465**, `payment_type ∉ {1..6}` **140,162** (the null-coded trips), `total_amount ≤ 0` **35,920**.
- **A. Latency on the 500k timed slice** (12,424 dirty rows). Pandas ~21–65 ms; Polars LazyFrame ~13–24 ms; PyArrow ~15–39 ms; Ibis/DuckDB native clean **290 ms** / dirty **189 ms** (pandas pull) vs Narwhals clean **63 ms** / dirty **121 ms**.
- **B. `drop_invalid_rows` parity.** All four engines × both backends keep **487,576** of 500,000 rows — exact match to the Polars ground-truth filter.
- **C. Failure-case type.** Native Ibis `fare_amount > 0` pulls **7,126** failing rows into a `pandas.DataFrame`. Narwhals returns an `ibis.Table`; `count()` runs in DuckDB in **8 ms** and returns the same 7,126. Polars / PyArrow stay in-engine. (Mixed-dtype `SchemaErrors` concat on Ibis Narwhals still raises `RelationError` in 0.37.1; per-check tables and `drop_invalid_rows` are fine.)
- **D. Code footprint.** Talk's **2,700 / 2,100 / 3,300** native lines vs **51** (PyArrow) / **64** (DataFusion) registers against **14** built-in checks written once.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch2/row_15_pandera_narwhals/artifacts/row15_pandera_narwhals.png` (4-panel figure: A. log-scale validate latency, B. surviving-row parity, C. failure_cases return-type table, D. log-scale code-footprint).

**Bottom Takeaway**: *For NLP/DS tables that already live in Polars, DuckDB, or a warehouse, validate where the data sits. One schema, one backend, failure reports that do not pull a million rows into pandas.*

---

# Slide Plan — Row 16: Deterministic Knowledge Graphs from Text

- **Source Talk**: Alessandro Pireno — *Deterministic Knowledge Graphs from Text* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=iXruVeOYGOU
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_16_deterministic_kg/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_16_deterministic_kg/level2_deep_dive.py`
  - YAML bundles: `artifacts/films_bundle.yaml`, `artifacts/films_wiki24_bundle.yaml` (kgspin-blueprint schema **6.3.48**)
  - Verified metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `artifacts/row16_deterministic_kg.png`
- **GPU Needed**: No. kgspin 0.3.3 GLiNER/LLM backends need a ~3.4 GB Hugging Face download and an API key; this demo runs the **cue / anchor / threshold path on CPU** using kgspin's real bundle schema, lineage types, `stamp_source_spans`, and `freeze_for_extraction`. Combined runtime **1.1 s**, exit code 0.
- **Note**: Transcript said “Glimmer”; the library is **GLiNER**.

---

## Slide 1 — Same bundle, two runs: Jaccard = 1.00 only when it is deterministic

**Headline**: *A YAML bundle is the contract. Temperature ≠ 0 never yields the same graph twice.*

**Core Idea (Level 1 Toy — 6 Wikipedia-style directors/films passages, seed 2026)**:
- **Bundle (kgspin 0.3.3 / schema 6.3.48)**: entity types `DIRECTOR`, `FILM`, `STUDIO`, `AWARD`; predicates `DIRECTED`, `PRODUCED_BY`, `WON_AWARD`, `STARRED_IN`; spaCy/GLiNER evidence weights, cue tokens, confidence floor — levers live in YAML, not in extractor code.
- **Deterministic × 2**: **17 / 17** triples identical, **Jaccard = 1.00**, **0 diff**. Every triple is attributed to a verbatim source sentence (`kgspin_core.provenance.source_span`); **17 / 17** spans stamp. CPU **0.66 ms**.
- **Stochastic + schema (T = 0.70)**: same 4 predicates, different graphs, **Jaccard = 0.35**, TP/FP horse-trading.
- **Free-form OpenIE**: **12** surface predicates (`directed` / `helmed` / `wrote_and_directed` / `created_by` / `filmmaker_of`, …) vs **4** schema names.
- **DuckDB COUNT/JOIN**: `COUNT(*) WHERE predicate='DIRECTED' GROUP BY director` matches gold under the schema (Nolan **2**, Tarantino **1**, Miyazaki **1**) and returns **empty** on OpenIE. `JOIN directed ∩ won_award` recovers Nolan and Tarantino only on the schema graph.

**Short Code Snippet (bundle lever + identical-graph assert)**:
```python
bundle = yaml.safe_load(Path("artifacts/films_bundle.yaml").read_text())
g1 = extract_deterministic(docs, bundle)   # cue_claim × weight ≥ floor
g2 = extract_deterministic(docs, bundle)
assert jaccard({t.key for t in g1}, {t.key for t in g2}) == 1.00
assert all(t.source_sentence in doc_text[t.source_doc_id] for t in g1)
```

**Bottom Takeaway**: *If you need the same graph twice — audits, regression tests, air-gapped text, CPU/low-latency — the bundle plus a deterministic executor is the product, not the LLM call.*

---

## Slide 2 — 2×2 on 24 real Wikipedia directors-and-films articles

**Headline**: *Schema recovers queryable triples; OpenIE recovers the same pairs and explodes the predicates so COUNT/JOIN die.*

**Real Open-Source Dataset**:
- **Source**: Wikipedia REST API v1, **24** articles (CC BY-SA 4.0) — Christopher Nolan, Quentin Tarantino, Greta Gerwig, Denis Villeneuve, Bong Joon-ho, Hayao Miyazaki + 17 films + Studio Ghibli.
- Cached at `/workspace/pydata-hackathon/data/row16_wiki_films_corpus.json`.
- Curated gold: **61** attested triples over 5 predicates (`DIRECTED`, `RELEASED_IN`, `PRODUCED_BY`, `WON_AWARD`, `COLLABORATED_WITH`).

**Verified Deep-Dive Metrics**:
- **(A) 10-run Jaccard**: Det+schema **1.00** (every run). Stoch+schema mean pairwise **0.46** (min 0.35). OpenIE mean **0.34**.
- **(B) Predicates & queries**: schema **5** predicates, DuckDB `COUNT(*) … predicate='DIRECTED'` **exact rate = 100%**, `JOIN directed ∩ won_award` **F1 = 1.00**. OpenIE **21** predicates; COUNT exact **0%**, JOIN F1 **0%**.
- **(C) P / R / F1 vs gold**: Det+schema **1.00 / 1.00 / 1.00** (61 TP, formulaic “directed by X” extracts). Stoch+schema **0.92 / 0.77 / 0.84**. OpenIE typed-triple F1 **0.00**; **gold-pair recovery = 1.00** — the talk’s point: pairs survive, queryable predicates do not. (SEC 10-Ks in the talk hit only **~30–40%** triple recall at six predicates.)
- **(D) Ablation + latency**: raising the cue floor **0.05 → 0.90** drops TPs **61 → 37** (F1 **1.00 → 0.76**); one `directed by` weight step **1.00 → 1.20** (cue-window off) drops F1 **1.00 → 0.87**. CPU **~4 ms** vs talk-scale agentic estimate **~48 s** (2 s/doc × 24; demo was sped 40×).

**Visual**:
- Embed `artifacts/row16_deterministic_kg.png` (4-panel: A. 10-run Jaccard, B. COUNT/JOIN vs 5 vs 21 predicates, C. P/R/F1 + gold-pair recovery, D. bundle-lever sensitivity + CPU vs LLM-scale latency).

**2×2 (use this, not “LLM vs NLP”)**:
|                    | No schema                         | Schema                                      |
|--------------------|-----------------------------------|---------------------------------------------|
| **Stochastic**     | Discovery / GraphRAG (HippoRAG, KGGen still win retrieval) | Queryable types; graphs still differ across runs |
| **Deterministic**  | Classic OpenIE (few remaining uses) | Audits, regression tests, air-gapped text, CPU |

**Bottom Takeaway**: *LLM self-scores are not calibrated confidence. Put the schema in a bundle you can ablate; keep the executor deterministic when the graph has to be the same graph.*

---

# Slide Plan — Row 17: How Your Docs Are Already Your API

- **Source Talk**: Rich Iannone — *How Your Docs Are Already Your API* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=_X5dQfEuhPI
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_17_docs_as_api/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_17_docs_as_api/level2_deep_dive.py`
  - Verified metrics: `/workspace/pydata-hackathon/batch2/row_17_docs_as_api/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch2/row_17_docs_as_api/artifacts/row17_docs_as_api.png`
- **GPU Needed**: No. No LLM API keys on this box. The coding agent is a **deterministic offline simulator** grounded in the real pointblank 1.5.0 API (live introspect of classes, methods, signatures, docstrings + bundled `api-docs.txt` + MCP tool descriptions). Talk-reported Claude Code (Haiku 4.5 / Opus 5) numbers are **cited**, not reproduced.
- **Combined runtime**: ~4 s (level1 ~1.3 s + level2 ~2.3 s), well under 90 s.

---

## Slide 1 — HTML-only agents invent APIs; `na_pass` never raises

**Headline**: *Your docs are already your API. HTML makes agents scrape menus; `llms.txt` + `.md` twins + `SKILL.md` let them look the answer up.*

**Core Idea (Level 1 Toy — five Pointblank 1.5.0 footguns, two builds of the same site)**:

1. **Who reads the docs first is an agent.** It scrapes rendered HTML, burns tokens on nav/CSS/JS, then guesses. Invented classes (`RangeValidator`) and parameters (`allow_na=`, `values=`, `regex=`) raise and cost an error-fix round trip. **Some misses never raise**: `col_vals_between(..., na_pass=False)` by default fails nulls; the call returns, `all_passed()` is just `False`.
2. **Two builds of one toy Great Docs-style site.** *Before*: HTML only. *After*: HTML + `llms.txt` + per-page `.md` twins + `SKILL.md` with a decision table and YAML gotchas (starter skill generated from docstrings, then the talk’s middle path). Agents already request `/llms.txt` (404 in the before arm).
3. **Verified sizes (this run, real docstrings).** `col_vals_between.md` **14.9 KB** vs HTML **59 KB** (talk production: ~15 KB vs ~200 KB). Homepage markdown **293 tokens** vs HTML **11k** (talk production homepage: ~2k vs ~300k). Skill name + description **181 tokens** (talk ~200).
4. **Simulated Haiku × 5 tasks, 1 rep.** HTML-only: **2/5** correct, **1 silent** `na_pass` miss, invented `RangeValidator` / `allow_na` / `values=` / `regex=`. After arm: **5/5**, **0** inventions, fetches **11.4 → 3.0**. Opus analogue: **5/5 both arms**, tokens **23.0k → 3.8k**.

**Short Code Snippet (the silent footgun + the skill lookup)**:

```python
# Gold (pointblank 1.5.0). Default na_pass=False fails the null; this does not raise.
pb.Validate(df).col_vals_between("score", left=0, right=100, na_pass=True).interrogate()

# SKILL.md decision table (after arm). YAML workflows route here too:
# | Range check; nulls must pass | col_vals_between(..., na_pass=True) |
# | YAML workflow                | yaml_interrogate(yaml, set_tbl=df)  |  # not Validate.from_yaml
```

**Bottom Takeaway**: *Progressive disclosure: skill name+description (~200 tokens) → skill body → one `page.md`. HTML has no small way in. Write the gotcha down, or the agent will fail nulls and never know.*

---

## Slide 2 — 60-run deep dive on the real pointblank 1.5.0 docstring corpus

**Headline**: *Same 60-run design as the talk (2 × 5 × 3 × 2). Correctness holds; fetches and tokens fall. Opus analogue opened a skill in 10/15 after runs.*

**Real Open-Source Corpus**:
- **Library**: pointblank **1.5.0** on PyPI (`https://pypi.org/project/pointblank/`, GitHub `https://github.com/posit-dev/pointblank`), installed at `/workspace/pydata-hackathon/.venv/lib/python3.12/site-packages/pointblank`.
- **Extracted**: **505** live objects (signatures + docstrings), **19** MCP tools (`pointblank.mcp` — tool descriptions are docs too), plus bundled `data/api-docs.txt` (**1.51 MB**). Cached at `/workspace/pydata-hackathon/data/row17_pointblank_docs.json`.
- **Site (after arm)**: `llms-full.txt` **3.50 MB / 876k tokens** (talk production: ~3 MB / ~850k — retrieval, not a single-task load). great-docs **0.18.0** is installed; this run generates `llms.txt` / `.md` / `SKILL.md` deterministically from those docstrings (offline analogue of the Great Docs pipeline). Sphinx and MkDocs have `llms.txt` plugins if you are not on Great Docs.

**Verified Deep-Dive Metrics** (`artifacts/level2_metrics.json`) — **simulated agent**, 60 runs:

| Cell (15 runs) | Correct | Mean fetches | Mean tokens | Silent | Skill opened |
|----------------|---------|--------------|-------------|--------|--------------|
| Haiku before   | 6/15    | 11.3         | 9,515       | 3      | 0            |
| Haiku after    | 15/15   | 2.7          | 3,930       | 0      | 11           |
| Opus before    | 15/15   | 16.2         | 22,995      | 0      | 0            |
| Opus after     | 15/15   | 3.5          | 6,174       | 0      | **10/15**    |

- **Fetch drop**: Haiku **−76%**, Opus **−78%**. Talk live Claude Code: Haiku **−62%**, Opus **−96%**.
- **Token drop**: Haiku **−59%**, Opus **−73%**. Talk live: **30–40%** less tokens/cost.
- **Opus wall-time analogue** (fetch-ms in the simulator): **−97%**. Talk live wall clock: **~20% faster**. Prompts never mention skills; Opus still requests `/llms.txt` (404 in before).
- Invented names in the HTML-only arm: `RangeValidator`, `allow_na`, `omit_na_pass`, `values=`, `regex=`. After arm: **zero** invented APIs. The silent miss is always the null-through-range check.

**Talk live (cited, not this box)**: Opus **15/15** both arms; correctness barely moved; after-arm cost/tokens **−30–40%**; Opus fetches **−96%**, Haiku **−62%**; Opus ~20% faster; Opus opened a skill in **10/15** after runs.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch2/row_17_docs_as_api/artifacts/row17_docs_as_api.png` (4-panel: A. correctness, B. tokens, C. fetches, D. invented APIs + silent misses + round trips).

**Bottom Takeaway**: *Ship `llms.txt` at the site root, a markdown twin of every page, and a `SKILL.md` with a decision table and YAML gotchas. Correctness stays; the agent stops inventing your API.*

---

# Slide Plan — Row 18: Personalization in the Era of AI

- **Source Talk**: Sheetal Borar & Niharika Krishnan — *Personalization in the Era of AI — What happens to feature engineering?* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=ZFWtUqzZagc
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_18_ai_personalization/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_18_ai_personalization/level2_deep_dive.py`
  - Verified metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch2/row_18_ai_personalization/artifacts/row18_ai_personalization.png`
- **GPU Needed**: No (CPU LightGBM 4.7 + torch 2.15). Combined runtime **~5 s**, exit code 0.
- **Honest scope**: Level 1 is a 24-SKU **simulated** catalog (Priya is the talk’s toy). Level 2 is **real** MovieLens Latest Small. Era 4–5 LLM generation is **templated / tags.csv** — no LLM API in this environment. Transcript said “Pinformer”; the paper is **PinnerFormer**.

---

## Slide 1 — Priya’s Saturday night: bag-of-events reads home-decor, the sequence reads gift

**Headline**: *The same four events are two different users. Feature work is now tokenization, and the 590-token packet is a feature budget.*

**Core Idea (Level 1 Toy — 24-SKU catalog, Priya session, seed 2026)**:
- **Session**: search `ceramic vase` → click planter A → click planter B → view gift wrap. Bag-of-events votes **home-decor**; the order-aware journey is **gift**.
- **Era 1 (proxies + GBDT / logistic)**: 62% minimalist-click share × item tag. The untagged new listing scores **0.002** vs **0.993** for the tagged earthy vase — unlabeled SKUs and unstated gift intent are invisible.
- **Era 2 (two-tower, score = dot, brute-force ANN)**: query-only retrieve of `ceramic vase` returns **7 / 10** slim-vase colourways in the top 10 (talk: ten identical vases). Intra-list diversity **0.34**.
- **Era 3 (DIN-style attention over tokenized events)** + **re-rank**: stock filter drops `planter_c_oos`; MMR (λ = 0.55) serves `[planter A, gift wrap, earthy vase, photo frame, candles]`, ILD **0.85**.
- **Era 4–5 analogue (offline, cached)**: persona *“shops for others in Q4, earthy minimalist ceramics, price-sensitive above $60”* is prefix-cached. **No LLM call.**
- **Context packet**: **584** whitespace tokens (talk cited ~590). Candidates **73%** of the budget (429 / 584). One SKU per family — zero of the ten colourways. Map: feature selection → context window, feature store → memory, feature budget → token budget, drift → prompt versioning.

**Short Code Snippet (intent split + packet budget)**:
```python
assert bag_of_events_intent(session) == "home-decor"
assert sequential_intent(session) == "gift"          # wrap after two planter clicks
packet = assemble(objective, persona, session, cands, rules)
assert 520 <= count_tokens(packet) <= 660            # 584; candidates 73%
assert n_slim_colourways_in_packet <= 1              # do not send ten colours of one vase
served = mmr(stock_filter(retrieved), lam=0.55, k=5) # diversity + in_stock are rules
```

**Bottom Takeaway**: *Retrieval → rank → re-rank (stock, diversity) → log. Semantic neighbours of “ceramic vase” are ten colourways; the gift is a sequence plus a constraint.*

---

## Slide 2 — MovieLens Latest Small: persona lifts two-tower; leakage inflates NDCG; MMR trades NDCG for diversity

**Headline**: *On 610 real users, +persona Δ Recall@10 = +0.144. Putting the target in the profile adds +0.018 NDCG. Popularity wins the head; genre/tag persona wins the tail.*

**Real Open-Source Dataset**:
- **Source**: MovieLens Latest Small (GroupLens, Harper & Konstan 2015) — **100,836** ratings, **610** users, **9,742** movies, **3,683** tags.
- Cached at `/workspace/pydata-hackathon/data/row18_movielens_small/` (zip: `https://files.grouplens.org/datasets/movielens/ml-latest-small.zip`).
- **Protocol (point-in-time)**: time-ordered per-user sequences; leave-one-out **last** rating as target; **99** user-unseen negatives; history and train-set item stats **exclude** the target. `tags.csv` top-40 tags + genre/year parse stand in for the talk’s offline-generated item attributes (no LLM API).

**Verified Deep-Dive Metrics** (CPU torch two-tower / GRU4Rec + LightGBM LambdaRank):

| Method | Recall@10 | NDCG@10 | MRR | Notes |
|---|---:|---:|---:|---|
| Popularity | 0.620 | 0.361 | 0.298 | Last-item LOO is a blockbuster contest |
| Bag-of-history (genres + tags) | 0.241 | 0.138 | 0.131 | Weak overall; **tail R@10 = 0.177** vs pop **0.061** |
| LightGBM (hand-built proxies) | **0.623** | **0.369** | 0.308 | Era-1 GBDT; pop + genre + last-item match |
| Two-tower + persona | 0.603 | 0.367 | **0.309** | User/item embeddings, score = dot + item bias |
| GRU4Rec (last-20 events) | 0.554 | 0.319 | 0.265 | ML-small “sessions” are rating dumps (median last burst = 28 titles) |

- **Ablation (talk: base → +persona → +session)**: ID two-tower **R@10 = 0.459** → +persona (genres + `tags.csv`) **0.603** → GRU last-20 **0.554**. Long-term persona is the lift that sticks on this split.
- **Leakage**: bag NDCG@10 **0.123** (history < target) → **0.141** when the target’s genres are mixed into the profile (**+0.018**). Popularity with test counts included: R@10 **0.620 → 0.631**.
- **MMR** on GRU’s 100-candidate lists: λ = 1.0 → NDCG@10 **0.319**, ILD **0.828**; λ = 0.2 → NDCG@10 **0.286**, ILD **0.917**. Diversity is a re-rank rule, paid for in NDCG.
- **Head vs tail** (held-out item above/below 90th pct train popularity, n = 379 / 231): popularity R@10 **0.960 / 0.061**; LightGBM **0.887 / 0.190**. Hybrid production: numeric popularity for the head, persona/tags for the tail, sequences when the journey is real, stock as an explicit rule.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch2/row_18_ai_personalization/artifacts/row18_ai_personalization.png` (4-panel: A. sampled Recall@10 / NDCG@10 / MRR, B. context ablation, C. MMR λ trade-off, D. point-in-time vs leaky joins).

**Bottom Takeaway**: *Engineer the fresh numeric signals, learn the sequence, generate sparse labels offline (`tags.csv` here), keep hard constraints as rules, and evaluate with Recall / NDCG / MRR plus an ablation — ten identical vases can look like a ranking win.*

---

# Slide Plan — Row 19: CAD as Code — Reproducible Parametric 3D Design with Python

- **Source Talk**: Takeo Shibata — *CAD as Code: Reproducible Parametric 3D Design with Python* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=aytH6uxYiG0
- **Audience**: NLP / Data Science community (talk DS/NLP relevance: **Low** — frame as experiment reproducibility, parametric sweeps, and verification against a closed-form check)
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_19_cad_as_code/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_19_cad_as_code/level2_deep_dive.py`
  - Verified metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch2/row_19_cad_as_code/artifacts/row19_cad_as_code.png`
- **GPU Needed**: No. build123d 0.15.0 + gmsh 5.0.0 + scikit-fem 12.0.2 on CPU (`OMP_NUM_THREADS=3`). Combined runtime **~35 s**, both scripts exit 0.
- **Real vs modelled**: Geometry and the EN 10365 / ArcelorMittal section table are **real**. Steel E = 210 GPa, ν = 0.3, ρ = 7850 kg/m³, Euler–Bernoulli cantilever theory, and the modal-superposition FRF (ζ = 0.00325) are **modelled**. CAD I-sections omit the mill root radius (table I includes it). The talk’s 154× figure was an engine-mount bracket at ~1514 Hz; we compute the same 1 N protocol on a real IPE 80.

---

## Slide 1 — Same parameters, same STEP hash. A GUI miss-click is a different artifact.

**Headline**: *CAD as code is the experiment-reproducibility contract: one Python function, one parameter table, a hash you can test.*

**Core Idea (Level 1 Toy — talk plate 90 × 115 × 20 mm)**:

1. **Three steps, one function.** Box → 8 mm fillets on the four vertical edges → four 5 mm holes, 10 mm deep. Closed-form volume **205 115.840 mm³** matches build123d to **0.00e+00** relative error (steel mass **1.610 kg** at 7850 kg/m³).
2. **One parameter, regenerate.** Thickness **3 → 5 mm** (talk’s example) scales volume **30 650 → 51 083 mm³**, ratio **5/3** exactly once holes are through-thickness. Hole depth 5/10/15/20 mm is the same lever.
3. **Hash is the test.** Two reruns, identical params → **identical SHA-256 of the STEP DATA section** (HEADER timestamp stripped). A simulated GUI miss (one hole dragged **+0.5 mm**) → **different hash**, even though volume is unchanged. That is the DS analogue of a silent schema change: the number looked fine, the artifact did not.

**Short Code Snippet (talk geometry, one thickness knob)**:

```python
def make_plate(thickness=20, hole_depth=10, fillet_r=8):
    with BuildPart() as p:
        Box(90, 115, thickness)
        fillet(p.edges().filter_by(Axis.Z), radius=fillet_r)
        for loc in corner_centres:
            with Locations(loc):
                Hole(radius=2.5, depth=min(hole_depth, thickness))
    return p.part
# same params → same STEP sha256; thickness=3 vs 5 is one argument
```

**Bottom Takeaway**: *If the design lives in Python, a parameter sweep is a script and a regression test is a hash — the same discipline we already want for DS pipelines.*

---

## Slide 2 — Real IPE table → family of beams → FEM vs Euler–Bernoulli, then a rib.

**Headline**: *273 published EN 10365 sections. Quadratic tets recover f1 to ≤ 1.7 %. A rib raises f1 ×1.29, cuts tip drop 42 %, and a 1 N drive at the unreinforced mode is 113× louder than the ribbed part.*

**Real Open-Source Dataset**:
- **Source**: ArcelorMittal hot-rolled section table compiled by Pedro Biel (2016-02-01) from `http://sections.arcelormittal.com/`, gist `https://gist.github.com/PedroBiel/980d8bc914d8abffca6d`. Dimensions **EN 10365**; properties from the mill catalogue.
- Cached at `/workspace/pydata-hackathon/data/row19_steel_sections.csv` (**273** rows: IPE 23, HEA 24, HEB 24, HEM 24, UB 136, UC 42).
- Spot checks against published values: **IPE 300** h=300, b=150, tw=7.1, tf=10.7, Iy=8356 cm⁴, Wel,y=557 cm³, 42.2 kg/m; **HEA 200** h=190, Iy=3692 cm⁴. Every IPE row satisfies Wel,y = Iy / (h/2) within 3 %.

**Verified Deep-Dive Metrics** (L = 400 mm cantilever, E = 210 GPa, ρ = 7850 kg/m³; **modelled** material / BCs):

- **(A) Toy plate** — thickness sweep 3 / 5 / 10 / 20 mm; CAD volume sits on the closed-form line; STEP hash identity vs GUI miss (panel A).
- **(B) Family vs theory** — Euler–Bernoulli `f1 = (β² / 2π) √(E I / (ρ A L⁴))` with **βL = 1.8751** and the table’s real Iz, A. scikit-fem P2 tets (gmsh) on IPE 80 / 100 / 120:
  | Section | FEM f1 (Hz) | EB theory (Hz) | rel. err |
  |---------|-------------:|---------------:|---------:|
  | IPE 80  | 194.0 | 190.7 | **+1.7 %** |
  | IPE 100 | 225.4 | 224.8 | **+0.3 %** |
  | IPE 120 | 258.6 | 262.0 | **−1.3 %** |
- **(C) Triangular haunch on IPE 80** — first five 3D modes all rise (194→250, 295→445, 531→825, 1096→1238, 1296→1358 Hz). 1 N static tip: **1.22 → 0.70 µm** (**42 %** less). f1 **×1.29**.
- **(D) Resonance analogue** — 1 N harmonic drive at unreinforced f1 = 194 Hz, modal superposition of 6 modes, ζ = 0.00325 (Q ≈ 154, the talk’s figure). **|u_plain| / |u_rib| = 113×**. Talk reported ~154× on a *different* engine-mount bracket at ~1514 Hz; this is the same protocol on a real IPE 80.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch2/row_19_cad_as_code/artifacts/row19_cad_as_code.png` (4-panel: A. parametric plate volume vs thickness + STEP hash identity, B. IPE family FEM vs Euler–Bernoulli, C. five modes plain vs ribbed + tip deflection, D. FRF 1 N drive, 113× at unreinforced f1).

**Bottom Takeaway**: *A versioned parameter table plus an analytical check is the verification suite. Here the table is EN 10365, the check is Euler–Bernoulli, and the hash is the STEP — the same pattern as a frozen DS experiment: data → code → metric, with the closed form as the unit test.*

---

# Slide Plan — Row 20: Building Bodo’s High-Performance, Scalable GPU DataFrame Engine

- **Source Talk**: Todd Anderson — *Building Bodo’s High-Performance, Scalable GPU DataFrame Engine* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=VDISiowQh_I
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_20_bodo_gpu_dataframe/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_20_bodo_gpu_dataframe/level2_deep_dive.py`
  - Optional GPU script (unverified): `/workspace/pydata-hackathon/batch2/row_20_bodo_gpu_dataframe/gpu_bodo_vs_pandas.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch2/row_20_bodo_gpu_dataframe/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch2/row_20_bodo_gpu_dataframe/artifacts/row20_bodo_dataframe.png`
- **GPU Needed**: No for the verified slides (Bodo 2026.12 CPU wheel, `gpu_build=False`). Talk GPU / Dask-cuDF numbers are reported-by-speaker only.
- **Combined runtime**: **19.3 s** (level1 3.3 s + level2 16.0 s) under `mpiexec -n 1`, well under 90 s.

---

## Slide 1 — Ordinary pandas against `bodo.pandas` is a lazy DAG until data escapes

**Headline**: *Pandas calls accumulate on the driver. `print` / `to_parquet` extracts a C++ relational plan, MPI-broadcasts it, then runs cache-friendly batches — predicate pushdown and column prune are real optimizer rewrites, not comments.*

**Core Idea (Level 1 Toy Takeaways)**:

1. **Import is `bodo.pandas`, not `bodo.dataframe`.** `import bodo.pandas as bpd` (Bodo 2026.12). Passing `columns=` to `read_parquet` falls back to pandas; project after the lazy scan instead.
2. **Nothing runs until materialization.** An 8-row orders DAG (`qty > 5` → groupby region revenue) and an 8k-row TLC parquet DAG both stay `ExecState.PLAN` with `PlanExecutionCounter == 0` until `execute_plan()` or `to_parquet()`.
3. **The optimizer is inspectable.** Unoptimized plan has a `FILTER` node above `BODO_READ_PARQUET`. Optimized plan writes `Filters: fare_amount>0.0` and `trip_distance>1.0` onto the parquet scan (predicate pushdown) and keeps only `PULocationID` / `fare_amount` / `trip_distance` (column prune).
4. **`to_parquet` is a distributed write.** 5,384 filtered rows landed in **8 MPI part files** even under `mpiexec -n 1` (spawn_mode worker pool). Identical pandas groupby on the 8k slice (98 groups, mean_fare max |Δ| = 1.4e-14).
5. **Documented, not invented.** `bodosql_streaming_batch_size = 32,768`; `to_iceberg(..., partition_spec=, sort_order=)` exists but was not executed. `gpu_build=False` — libcudf GPU operators, GPU-aware MPI, and Iceberg hidden-partition GPU sorts are talk architecture.

**Short Code Snippet (lazy parquet DAG + pushdown)**:

```python
import bodo.pandas as bpd
trips = bpd.read_parquet(path)                 # LogicalGetParquetRead, still PLAN
q = trips[["PULocationID", "fare_amount", "trip_distance"]]
q = q[(q.fare_amount > 0) & (q.trip_distance > 1)]
agg = q.groupby("PULocationID", as_index=False)["fare_amount"].mean()
assert agg.is_lazy_plan()                      # PlanExecutionCounter == 0
agg.to_parquet(out)                            # C++ plan, MPI broadcast, batches
# optimized scan: Filters: fare_amount>0.0, trip_distance>1.0
```

**Bottom Takeaway**: *Write pandas. Pay for a plan only when the frame escapes — and read the optimized plan to confirm the scan shrank.*

---

## Slide 2 — 2.96M real TLC trips: identity is exact; GPU 3× vs Dask-cuDF is the talk, not this box

**Headline**: *On January 2024 Yellow Taxi parquet, pandas ≡ DuckDB ≡ Bodo CPU for four TPC-H-style queries. DuckDB wins at 50 MB; Bodo’s published 1.6–5.8× vs Dask-cuDF is 1 TB / 8 GPU, IO included, and is not reproduced here.*

**Real Open-Source Dataset**:
- **Source**: NYC TLC Yellow Taxi trip records, January 2024 (`yellow_tripdata_2024-01.parquet`, **n = 2,964,624**, 3 row groups, 50.0 MB) from `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet`, cached at `/workspace/pydata-hackathon/data/yellow_tripdata_2024-01.parquet`.
- **Dimension**: `/workspace/pydata-hackathon/data/taxi_zone_lookup.csv` (**265** zones). Literal `"N/A"` / `"Unknown"` boroughs kept (LocationID 265 / 264).
- **Engines (measured, CPU)**: pandas 3.1.2 eager, DuckDB 2.0.1 parquet scan, Bodo 2026.12 via `/workspace/pydata-hackathon/.venv/bin/mpiexec -n 1` (`gpu_build=False`).

**Verified Deep-Dive Metrics** (`artifacts/level2_metrics.json`):
- **Identity (pandas ≡ DuckDB ≡ Bodo)**: Q1 **257** PULocationID groups; Q2 **8** boroughs (Manhattan 2,615,888 paid trips); Q3 top-10 `trip_distance` identical including the 312,722-mile GPS outlier; Q4 top zone **JFK Airport**, revenue **$8,995,995**. Max |Δ| on means/sums ≤ 2e-6.
- **A. Query wall time (IO included)**: Q1 pandas **0.28 s** / DuckDB **0.022 s** / Bodo CPU **0.53 s**; Q4 pandas **0.75 s** / DuckDB **0.038 s** / Bodo **0.86 s**. DuckDB wins ~10–20× at 50 MB; Bodo CPU is in the pandas ballpark after the worker pool is warm.
- **B. Q1 scaling**: 200k / 800k / 2.96M → pandas 0.021 / 0.047 / 0.23 s; DuckDB 0.006 / 0.015 / 0.035 s; Bodo 0.29 / 0.30 / 0.36 s (almost flat — MPI spawn overhead, not kernel).
- **C. Scan (measured)**: pandas full 19-col read **318 ms** vs 4-col prune **57 ms** vs prune+filter **156 ms**. DuckDB 110 / 25 / 11 ms; PyArrow 195 / 39 / 82 ms. Bodo’s optimized Q1 plan pushes `Filters: fare_amount>0.0, trip_distance>0.0` into `BODO_READ_PARQUET`; Q2 inserts `LogicalJoinFilter`; Q3 `sort+head` rewrites to `TOP_N`.
- **D. Talk-reported, NOT measured (no GPU)**: TPC-H SF1000, 1 TB parquet on S3, 4× g7.12xlarge, **8× RTX Pro 6000**, IO included. Bodo GPU **1.6–5.8×** vs Dask-cuDF, **~3× overall**. Of the gap: **32% IO**, **64% shuffle**, not kernel time (same NVIDIA cuDF kernels). Dask-cuDF / pandas-on-Spark CUDA pay task-scheduling, spill, shuffle, serialization.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch2/row_20_bodo_gpu_dataframe/artifacts/row20_bodo_dataframe.png` (4-panel figure: A. Q1–Q4 wall times, B. Q1 scaling, C. full vs pruned vs filtered scans, D. speaker-reported 32/64 IO/shuffle attribution with an explicit “NOT measured here” stamp).

**Bottom Takeaway**: *Verify the optimizer on CPU (pushdown, prune, join filters, TOP_N, exact identity). Cite the 1.6–5.8× vs Dask-cuDF only as speaker-measured 1 TB / 8 GPU, IO included — this box has no GPU.*

---
