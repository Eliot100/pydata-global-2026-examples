# PyData Global 2026 — Batch 1 Consolidated Slide Plan (Rows 1–10)

- **Target Audience**: NLP & Data Science community (up to 2 HTML slides per idea)
- **Verification**: All 10 rows drafted with SuperGrok CLI (`grok-4.6 --reasoning-effort high`), executed on CPU with exit code 0, backed by real open-source datasets, and visually inspected charts.
- **Manifest JSON**: `/workspace/pydata-hackathon/batch1/manifest.json`

## Quick Index

| Row | Talk | Real Dataset | Chart PNG | Slide Plan |
|---:|---|---|---|---|
| 1 | Arthi Arumugam - The numbers were wrong and nothing crashed - PyData Global 2026 | openai/gsm8k (n=300, HF Datasets Server) | `/workspace/pydata-hackathon/batch1/row_01_silent_measurement_bugs/artifacts/row01_silent_bugs_analysis.png` | `/workspace/pydata-hackathon/batch1/row_01_silent_measurement_bugs/slide_plan.md` |
| 2 | Dmitry Orlyakov - Turning a Python Bottleneck into a Rust Module - PyData Global 2026 | google-10000-english-usa.txt (8,895 words; 400k pairs) | `/workspace/pydata-hackathon/batch1/row_02_python_to_rust_levenshtein/artifacts/row02_python_vs_rust_levenshtein.png` | `/workspace/pydata-hackathon/batch1/row_02_python_to_rust_levenshtein/slide_plan.md` |
| 3 | Sooraj TS - The Database Is Not Your Data Lake - PyData Global 2026 | NYC TLC Yellow Taxi Jan 2024 Parquet (2.96M rows, 50MB) + Taxi Zones CSV (265 zones) | `/workspace/pydata-hackathon/batch1/row_03_database_vs_datalake/artifacts/row03_db_vs_datalake_benchmark.png` | `/workspace/pydata-hackathon/batch1/row_03_database_vs_datalake/slide_plan.md` |
| 4 | Salih Serdar Guclu - Lightweight Provenance for Large-Scale ML Experiments - PyData Global 2026 | fancyzhx/ag_news (1,000 news articles, 12 TF-IDF+LogReg runs) | `/workspace/pydata-hackathon/batch1/row_04_lightweight_ml_provenance/artifacts/row04_provenance_forensics.png` | `/workspace/pydata-hackathon/batch1/row_04_lightweight_ml_provenance/slide_plan.md` |
| 5 | Benjamin Vincent - Accurate Predictions, Wrong Decisions - PyData Global 2026 | Ecdat/Cigarette.csv (528 US state-year panel rows) | `/workspace/pydata-hackathon/batch1/row_05_causal_vs_observational/artifacts/row05_causal_vs_observational.png` | `/workspace/pydata-hackathon/batch1/row_05_causal_vs_observational/slide_plan.md` |
| 6 | Allen Downey - Beyond Trend Lines - Bayesian Period–Cohort Models with PyMC - PyData Global 2026 | NORC GSS carData/GSSvocab.csv (28,867 US adults, 1978-2016, 31 cohorts) | `/workspace/pydata-hackathon/batch1/row_06_bayesian_period_cohort/artifacts/row06_bayesian_period_cohort.png` | `/workspace/pydata-hackathon/batch1/row_06_bayesian_period_cohort/slide_plan.md` |
| 7 | Vijay Erramilli - Counting What You Can't Keep - LLM Telemetry - PyData Global 2026 | OpenAssistant/oasst1 (2,000 multi-turn LLM messages across 69 days) | `/workspace/pydata-hackathon/batch1/row_07_llm_telemetry_sketches/artifacts/row07_llm_telemetry_sketches.png` | `/workspace/pydata-hackathon/batch1/row_07_llm_telemetry_sketches/slide_plan.md` |
| 8 | Nidhin Pattaniyil - Build, Trace, and Evaluate a Personalized Shopping Agent - PyData Global 2026 | DummyJSON Product Catalog (194 products, 24 categories, 63 brands; 52 eval scenarios) | `/workspace/pydata-hackathon/batch1/row_08_shopping_agent_eval/artifacts/row08_shopping_agent_eval.png` | `/workspace/pydata-hackathon/batch1/row_08_shopping_agent_eval/slide_plan.md` |
| 9 | Avik Basu & Beata Luczywek - What Your Uplift Curve Isn't Telling You - PyData Global 2026 | Kevin Hillstrom MineThatData 64,000-customer 3-arm RCT (60/40 split) | `/workspace/pydata-hackathon/batch1/row_09_uplift_diagnostics/artifacts/row09_uplift_diagnostics.png` | `/workspace/pydata-hackathon/batch1/row_09_uplift_diagnostics/slide_plan.md` |
| 10 | Anwar Khan - Eval-as-Code - The Test Harness Your LLM System Needed Yesterday - PyData Global 2026 | bitext/Bitext-customer-support-llm-chatbot-training-dataset (500 rows) | `/workspace/pydata-hackathon/batch1/row_10_eval_as_code/artifacts/row10_eval_as_code.png` | `/workspace/pydata-hackathon/batch1/row_10_eval_as_code/slide_plan.md` |

---

# Slide Plan — Row 1: Silent Measurement Bugs in LLM Eval & Telemetry

- **Source Talk**: Arthi Arumugam — *The numbers were wrong and nothing crashed* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=mWRg-XWbh_Q
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_01_silent_measurement_bugs/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_01_silent_measurement_bugs/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch1/row_01_silent_measurement_bugs/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_01_silent_measurement_bugs/artifacts/row01_silent_bugs_analysis.png`
- **GPU Needed**: No (CPU verified, exit code 0)

---

## Slide 1 — Four Silent Bugs That Never Throw an Exception

**Headline**: *Your LLM eval & billing pipeline can be 93% wrong without raising a single error.*

**Core Idea (Level 1 Toy Takeaways)**:
1. **Gross vs. Net Token Accounting**: OpenAI/Gemini `prompt_tokens` includes cached tokens (gross); Anthropic/Bedrock `input_tokens` excludes `cache_read_input_tokens` (net). Naive `input + output` reports **150** instead of **2,150** billed tokens (**−2,000 undercount**).
2. **Silent-Zero Metric Fallthrough**: Passing a `float` where a scorer expects a `dict` silently returns its initializer `0.0` (hiding a real **0.333** apologize rate). Fix: return `NaN` or raise.
3. **Truncated Chain-of-Thought (MNAR)**: Missing `</think>` tags cluster on the hardest prompts; scoring the last bold token inflates toy accuracy from **0.333 → 0.667**. Fix: score `0.0` and keep in denominator.
4. **Function-Calling Patch Tradeoff (BFCL)**: Ignoring optional parameters wipes out false negatives (**2 → 0**), but silently flips false positives (**0 → 2**). Always fill declared defaults and check the full confusion matrix.

**Short Code Snippet (Invariant Check)**:
```python
def billed_total(fresh: int, cache_read: int, output: int) -> int:
    """Invariant across OpenAI/Gemini (gross) and Anthropic/Bedrock (net)."""
    return fresh + cache_read + output

# OpenAI gross: prompt_tokens=2050 (includes 2000 cached), completion=100
oa = {"prompt_tokens": 2050, "cached_tokens": 2000, "completion_tokens": 100}
# Anthropic/Bedrock net: input_tokens=50 (fresh only), cache_read=2000, output=100
an = {"input_tokens": 50, "cache_read_input_tokens": 2000, "output_tokens": 100}

assert billed_total(oa["prompt_tokens"] - oa["cached_tokens"],
                    oa["cached_tokens"], oa["completion_tokens"]) == 2150
assert billed_total(an["input_tokens"], an["cache_read_input_tokens"],
                    an["output_tokens"]) == 2150  # naive input+output gives 150!
```

**Bottom Takeaway**: *In LLM systems, `0` is a claim, not a missing value — enforce invariants in code.*

---

## Slide 2 — Deep Dive on Real GSM8K Data + Five Lab Controls

**Headline**: *Replaying 300 real `openai/gsm8k` test prompts exposes every silent failure mode — and 5 cheap controls catch them.*

**Real Open-Source Dataset**:
- **Source**: `openai/gsm8k` (`main`, `test` split, `n = 300` rows) fetched via HuggingFace Datasets Server API (`https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k&config=main&split=test&offset=0&length=100`), cached at `/workspace/pydata-hackathon/data/row01_real_data.json`.

**Verified Deep-Dive Metrics**:
- **Token Undercount @ 90% Cache Hit Rate**: Naive Anthropic/Bedrock misses **1,833 tokens/call** (true mean **2,127.6** vs naive **294.3** tok/call).
- **Loop-Guard Replay Savings**: Stopping stuck traces cuts output tokens by **18,744** (**40,637 → 21,893** across **46** looped traces).
- **Truncated CoT (MNAR)**: **102 / 300** traces truncated (42.4% on long vs 25.5% on short problems); naive scoring inflates accuracy from **0.520 → 0.860**.
- **BFCL Optional-Param Patch**: Ignoring optional params drops FN **55 → 0**, but explodes FP **0 → 49** (precision crashes **1.00 → 0.63**).
- **5/5 Lab Controls Passed**:
  1. Known-answer invoice (`150` naive vs `2,150` billed)
  2. Shuffled gold labels at chance (`0.003` vs chance `0.012`, `p = 0.282`, 200 permutations)
  3. Denominator invariant (`n == scored == denom == 300`)
  4. Sister-plugin parity (Anthropic vs Bedrock `max|Δ| = 0`)
  5. Real-data replay (`openai/gsm8k`, `n = 300`)

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_01_silent_measurement_bugs/artifacts/row01_silent_bugs_analysis.png` (6-panel figure: A. token undercount vs cache hit rate, B. undercount + loop-guard savings, C. shuffled-gold permutation null, D–E. BFCL confusion matrices before/after, F. 5 lab controls checklist).

**Bottom Takeaway**: *Before trusting any LLM benchmark or cost dashboard, run 5 unit-level controls: invoice pin, label shuffle, denominator lock, sister-plugin diff, and confusion-matrix patch audit.*


---

# Slide Plan — Row 2: Turning a Python Bottleneck into a Rust Module

- **Source Talk**: Dmitry Orlyakov — *Turning a Python Bottleneck into a Rust Module* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=mpdayREe0r4
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Rust PyO3 + Rayon Crate: `/workspace/pydata-hackathon/batch1/row_02_python_to_rust_levenshtein/rust_lev/`
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_02_python_to_rust_levenshtein/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_02_python_to_rust_levenshtein/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_02_python_to_rust_levenshtein/artifacts/row02_python_vs_rust_levenshtein.png`
- **GPU Needed**: No (CPU + compiled Rust PyO3/Rayon verified, exit code 0)

---

## Slide 1 — When Pure Python Hits a Wall (and How to Cross Into Rust Safely)

**Headline**: *Profile first, move only the hot loop to Rust via PyO3, and keep Python as your spec.*

**Core Idea (Level 1 Toy Takeaways)**:
- **Why Python stalls**: Two-row Levenshtein DP (core of NLP entity resolution, typo search, and fuzzy name matching) boxes a Python `int` on every DP cell, and left-neighbor dependencies prevent clean NumPy vectorization.
- **Boundary matters more than C ABI**: Calling Rust once per string pair pays string-conversion overhead on every call; passing whole lists in one batch call + releasing the GIL (`py.detach`) unlocks real concurrency.
- **Safe Rollout Pattern**: Keep pure Python as the reference spec, verify exact integer-distance parity, provide a graceful `ImportError` fallback when no wheel exists, and run 1% shadow-mode checks (`0/4,000` mismatches).

**Short Code Snippet (PyO3 + GIL Detach + Rayon)**:
```rust
#[pyfunction]
fn levenshtein_batch_par(
    py: Python<'_>, queries: Vec<String>, candidates: Vec<String>
) -> Vec<Vec<usize>> {
    py.detach(|| {
        queries.par_iter()
            .map(|q| candidates.iter().map(|c| lev(q, c)).collect())
            .collect()
    })
}
```

**Bottom Takeaway**: *Skip Rust for I/O or NumPy/Polars-friendly ops; use it when one small, stable CPU loop dominates your profile.*

---

## Slide 2 — Deep Dive: 133× Speedup on 400,000 Real English Word Pairs

**Headline**: *From 3.17 s in pure Python to 23.9 ms in Rust + Rayon — with 0 mismatches across 1.2M checked pairs.*

**Real Open-Source Dataset**:
- **Source**: `google-10000-english-usa.txt` (`https://raw.githubusercontent.com/first20hours/google-10000-english/master/google-10000-english-usa.txt`, 8,895 real English words, cached at `/workspace/pydata-hackathon/data/row02_real_entities.json`).
- **Workload**: `500 queries × 800 candidates = 400,000 pairs` (mean length 7.2 chars), compiled with `maturin develop --release` on 8 CPU cores.

**Verified Deep-Dive Metrics**:
| Implementation | Wall Time | Speedup | Throughput |
|---|---:|---:|---:|
| Pure Python two-row DP | 3.17 s | 1.0× | 126,110 pairs/s |
| Rust per-pair FFI | 102.9 ms | **30.8×** | 3.89M pairs/s |
| Rust batch (GIL detached) | 85.5 ms | **37.1×** | 4.68M pairs/s |
| Rust + Rayon parallel | **23.9 ms** | **132.7×** | **16.73M pairs/s** |

- **4-Thread Scaling (GIL vs Detached)**: Pure Python 4T/1T = **0.98×** (GIL-bound) vs Rust batch 4T/1T = **2.50×** (34.2 ms).
- **Exact Parity**: **0 / 1,200,000** full mismatches; **0 / 4,000** 1% shadow-mode mismatches.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_02_python_to_rust_levenshtein/artifacts/row02_python_vs_rust_levenshtein.png` (4-panel figure: wall time, speedup vs Python, 4-thread GIL scaling, throughput).

**Bottom Takeaway**: *Batch your FFI boundary, detach the GIL for web threads, and reserve Rayon for batch jobs.*


---

# Slide Plan — Row 3: The Database Is Not Your Data Lake

- **Source Talk**: Sooraj TS — *The Database Is Not Your Data Lake* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=mXT8GGN_uWE
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_03_database_vs_datalake/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_03_database_vs_datalake/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_03_database_vs_datalake/artifacts/row03_db_vs_datalake_benchmark.png`
- **GPU Needed**: No (CPU verified, exit code 0)

---

## Slide 1 — Split OLTP and Analytics: Same Bytes, Very Different Engines

**Headline**: *Row-store B-trees crush point lookups; columnar Parquet + vectorized DuckDB crush analytics.*

**Core Idea (Level 1 Toy Takeaways — 50k E-Commerce Schema)**:
- **Storage**: Parquet is **4.6× smaller** than SQLite on the exact same 50k orders (`0.53 MB` vs `2.45 MB`).
- **Point Lookups (OLTP)**: SQLite B-tree takes **1.4 ms** for 250 lookups vs DuckDB native **127 ms** (**94× faster**).
- **Analytics (OLAP)**: DuckDB native takes **1.6 ms** for GROUP BY and **1.9 ms** for JOIN vs SQLite **14.5 ms** and **26.7 ms** (**9×–14× faster**).
- **Anti-Patterns**: Never run heavy analytical scans on your OLTP database, never ingest CSV when Parquet is available, and avoid `pandas.read_parquet()` full DataFrame copies when DuckDB can query Parquet zero-copy.

**Short Code Snippet (Zero-Copy DuckDB over Parquet)**:
```python
import duckdb
con = duckdb.connect()
# Query Parquet directly with zero DataFrame copy + predicate/column pushdown
top_zones = con.execute("""
    SELECT z.Borough, COUNT(*) AS trips, AVG(t.total_amount) AS avg_fare
    FROM read_parquet('yellow_tripdata_2024-01.parquet') t
    JOIN read_csv_auto('taxi_zone_lookup.csv') z ON t.PULocationID = z.LocationID
    GROUP BY z.Borough ORDER BY trips DESC
""").df()
```

**Bottom Takeaway**: *Use Postgres/SQLite for concurrent writes & point lookups, Parquet as the interchange lake, and DuckDB for analytics.*

---

## Slide 2 — Deep Dive: Real NYC TLC Yellow Taxi (2.96M Rows, Jan 2024)

**Headline**: *9.0× smaller files, 20.7× faster scans than CSV, and 113× faster JOINs — flat latency up to 2.96M rows.*

**Real Open-Source Datasets**:
- **Trips**: NYC TLC Yellow Taxi Jan 2024 Parquet (`https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet`, **50.0 MB**, **2,964,624 rows**).
- **Zones**: NYC Taxi Zone Lookup CSV (`https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv`, **265 zones**).

**Verified Deep-Dive Metrics (800k-row Head-to-Head + Full 2.96M-row DuckDB)**:
- **Storage (800k rows)**: Parquet **9.6 MB** vs DuckDB **14.2 MB** vs SQLite **86.7 MB** (**9.0× smaller**).
- **CSV vs Parquet in DuckDB**: Direct scan **20.7× faster** (`0.004 s` vs `0.078 s`); table load **6.2× faster**.
- **Workload Winners (800k rows)**:
  - *Point lookup*: SQLite **8 µs** vs DuckDB **0.89 ms** (**111× faster**).
  - *GROUP BY / JOIN / Window*: DuckDB native **2.5–3.9 ms** vs SQLite **263–357 ms** (**92×–113× faster**).
  - *Zero-copy Parquet view JOIN*: **10.3 ms** vs `pandas.read_parquet` **60.5 ms** (**+200 MB RSS**).
- **Scaling Curve**: SQLite JOIN+GROUP BY+Window climbs to **362 ms @ 800k rows**; DuckDB stays flat at **5.8 ms @ 2.96M rows** (full Parquet JOIN: **26.2 ms**).

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_03_database_vs_datalake/artifacts/row03_db_vs_datalake_benchmark.png` (6-panel figure: storage, CSV vs Parquet, 5 workloads, scaling curve, relative-latency heatmap, zero-copy vs pandas copy).

**Bottom Takeaway**: *Don't scale your OLTP database vertically to run analytics — export Parquet and point DuckDB at it.*


---

# Slide Plan — Row 4: Lightweight Provenance for Large-Scale ML Experiments

- **Source Talk**: Salih Serdar Guclu — *Lightweight Provenance for Large-Scale ML Experiments* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=vKbBAteY988
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_04_lightweight_ml_provenance/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_04_lightweight_ml_provenance/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_04_lightweight_ml_provenance/artifacts/row04_provenance_forensics.png`
- **GPU Needed**: No (CPU verified, exit code 0)

---

## Slide 1 — Server-Free ML Provenance: Immutable Per-Attempt JSON + W3C PROV

**Headline**: *Decouple recording from investigation: mint immutable per-attempt URIs and reconstruct full lineage offline in pandas.*

**Core Idea (Level 1 Toy Takeaways)**:
- **Zero Lineage Server**: Wrap each DAG task in a Python context manager that captures inputs, mints immutable URIs keyed by `(run_id, task, attempt)` so retries **never overwrite** `train.parquet`, and writes one string-only JSON + pointer file. Fail the task if the provenance write fails.
- **Offline W3C PROV Reconstruction**: Fetch pointer JSONs into 3 pandas tables (`activities`, `was_generated_by`, `used`) plus in-memory BFS reachability — no database or lineage service required.
- **Retry Isolation Verified**: Retried task mints distinct URIs (`.../train/1/train.parquet` vs `.../train/2/train.parquet`), preserving failed-attempt forensics.

**Short Code Snippet (Provenance Context Manager)**:
```python
with ProvStep(store, run_id="run_11", task="train", attempt=2, commit="9d4f2b7") as p:
    p.register_input(train_uri)
    model_uri = p.new_output("model.json")   # -> s3://run-data/run_11/train/2/model.json
    model = fit_tfidf_logreg(train_data)
    p.log_metric("accuracy", f"{acc:.4f}")   # string-only immutable JSON written on exit
```

**Bottom Takeaway**: *Immutable per-attempt JSONs give you audit-grade lineage for pennies — without operating a lineage server.*

---

## Slide 2 — Deep Dive: 4 Forensic Queries with 1.00 Precision & Recall on AG News

**Headline**: *Across 12 real NLP training runs (`fancyzhx/ag_news`), pandas merges + BFS pinpoint every tainted model with 100% accuracy.*

**Real Open-Source Dataset**:
- **Source**: `fancyzhx/ag_news` (`train` split, **1,000 real news articles**, 4 classes) fetched via HuggingFace Datasets Server API (`https://datasets-server.huggingface.co/rows?dataset=fancyzhx/ag_news&config=default&split=train&offset=0&length=100`), cached at `/workspace/pydata-hackathon/data/row04_ag_news.json`.
- **Pipeline**: 12 end-to-end TF-IDF + LogisticRegression runs (`ingest_labels → ingest_features → combine → split → train → evaluate → register`), producing **86** immutable pointer JSONs.

**Verified Deep-Dive Metrics**:
- **Reconstructed W3C PROV Graph (from JSON only)**: **86** activities, **98** `wasGeneratedBy` edges, **122** `used` edges, **248** transitive BFS reachability pairs.
- **Model Accuracy Impact**: Clean runs **0.77–0.79** vs bad-window runs **0.41–0.51** vs buggy-commit runs **0.48** vs hotfix-retry runs **0.79**.
- **All 4 Forensic Queries Achieved Precision = 1.00, Recall = 1.00**:
  1. *Bad data window (May 2–4)*: flagged `run_04, run_05`
  2. *Stale ingest (>7 days lag)*: flagged `run_06, run_07`
  3. *Buggy commit (`e4b9d2a`) blast radius*: flagged `run_08, run_09, run_10`
  4. *Heterogeneous commits (mid-DAG retry-with-hotfix)*: flagged `run_11, run_12`

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_04_lightweight_ml_provenance/artifacts/row04_provenance_forensics.png` (3-panel figure: A. reconstructed W3C PROV DAG for `run_11` showing failed attempt 1 vs hotfix attempt 2, B. 4 forensic queries table, C. test accuracy across clean vs tainted runs).

**Bottom Takeaway**: *When a production NLP model degrades, 3 pandas tables + BFS over object-store JSONs answer "which models are tainted?" in milliseconds.*


---

# Slide Plan — Row 5: Accurate Predictions, Wrong Decisions

- **Source Talk**: Benjamin Vincent — *Accurate Predictions, Wrong Decisions* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=qJEsS-CY6Qk
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_05_causal_vs_observational/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_05_causal_vs_observational/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_05_causal_vs_observational/artifacts/row05_causal_vs_observational.png`
- **GPU Needed**: No (CPU PyMC NUTS verified in 6s, exit code 0)

---

## Slide 1 — Why High Holdout R² Still Gives the Wrong Decision

**Headline**: *Observing sales when price was high is NOT `do(price)` — even an R² = 0.998 model recommends the wrong action.*

**Core Idea (Level 1 Toy Takeaways — Weekly Retail Shop, True ATE = −3.0 sales / +$1)**:
- **Confounded Policy**: Seasonality drives demand, and the shop discounts whenever demand drops; cart additions mediate part of price's effect on sales.
- **Model 1 (`sales ~ price`)**: Holdout **R² = 0.497**, price slope **+8.99** → Veblen-like wrong advice: *"raise prices!"*
- **Model 2 (`sales ~ price + demand + cart`)**: Holdout **R² = 0.998**, price slope **+0.05** → wrong advice: *"price doesn't matter!"* (conditioning on mediator `cart` blocks the indirect causal path).
- **Structural Causal Model (SCM) + `do(price)`**: Fitting the 5 structural equations and computing `E[sales | do($21)] − E[sales | do($20)]` recovers **−3.02 sales/+$1** (true: **−3.00**).

**Short Code Snippet (Interventional `do` Contrast)**:
```python
def do_price_sales(scm, price_val, demand):
    # Break the incoming arrow demand -> discount -> price by setting price = do(p)
    cart_do  = scm.c0 + scm.c_p * price_val + scm.c_d * demand
    sales_do = scm.s0 + scm.s_c * cart_do + scm.s_p * price_val + scm.s_d * demand
    return sales_do.mean()

ate = do_price_sales(scm, 21.0, demand) - do_price_sales(scm, 20.0, demand)  # -> -3.02
```

**Bottom Takeaway**: *Stop picking decision models by holdout R² — draw the DAG, identify confounders vs mediators, and estimate `do(X)`.*

---

## Slide 2 — Deep Dive: PyMC Bayesian SCM, Sensitivity & Real US Pricing Panel

**Headline**: *PyMC recovers the causal contrast with full uncertainty, quantifies hidden-confounder risk, and transfers to real panel data.*

**Real Open-Source Dataset**:
- **Source**: `Ecdat/Cigarette.csv` (Gruber US state-year cigarette pricing & tax panel, **528 rows**, 48 states × 11 years), downloaded via Rdatasets (`https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/Ecdat/Cigarette.csv`), cached at `/workspace/pydata-hackathon/data/row05_cigarette_panel.csv`.

**Verified Deep-Dive Metrics**:
- **PyMC 5-Equation Retail SCM** (`draws=500, tune=500, chains=2`, max R-hat = **1.0094**):
  - Posterior `do($21) − do($20)` = **−3.017**, 94% HDI **[−3.362, −2.708]** (true **−3.00**).
- **Unobserved-Confounder Sensitivity**: A hidden confounder `U` must reach strength **γ = 2.25** to nullify or flip the sign of the pricing decision.
- **Real US Cigarette Panel Elasticity (`n = 528`, sales-tax instrument `F = 325.6`)**:
  - Naive OLS: **−1.122** (or −1.01 bivariate)
  - State Fixed Effects: **−0.780**
  - 2SLS IV (exogenous sales tax): **−0.959**
  - Bayesian PyMC IV: **−0.963**

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_05_causal_vs_observational/artifacts/row05_causal_vs_observational.png` (6-panel figure: A. retail series, B. same units opposite advice, C. PyMC posterior ATE, D. unobserved-confounder tipping point, E–F. real Cigarette panel OLS vs FE vs IV vs Bayes IV).

**Bottom Takeaway**: *Report posterior interventional contrasts and confounder tipping points — never just R².*


---

# Slide Plan — Row 6: Beyond Trend Lines — Bayesian Period–Cohort Models with PyMC

- **Source Talk**: Allen Downey — *Beyond Trend Lines - Bayesian Period–Cohort Models with PyMC* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=vgaNKgPcYFI
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_06_bayesian_period_cohort/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_06_bayesian_period_cohort/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_06_bayesian_period_cohort/artifacts/row06_bayesian_period_cohort.png`
- **GPU Needed**: No (CPU PyMC NUTS verified in 19s, exit code 0)

---

## Slide 1 — From Logistic Trends to RW2 + Overdispersion in PyMC

**Headline**: *Don't mistake a single noisy survey wave for a trend reversal — add an overdispersion term to your RW2 random walk.*

**Core Idea (Level 1 Toy Takeaways — 25-Year Binomial Series with Final-Year Shock to 0.481)**:
- **Logistic trend**: Rigid linear logit curve ignores curvature (forecasts **0.750**).
- **RW1** (first-order random walk): Connects the dots, then forecasts **completely flat** (**0.488**).
- **RW2** (second-order random walk): Extrapolates the last shock as a permanent crash (slope **−0.903**, 5-year forecast collapses to **0.010**!).
- **RW2 + Overdispersion**: Separates smooth underlying drift (`σ_rw = 0.112`) from unsmoothed year-to-year shocks (`σ_od = 0.606`), damping the last slope (**−0.030**) and forecasting a calm **0.586**.

**Short Code Snippet (Additive Period–Cohort RW2 on Logit Scale in PyMC)**:
```python
# Second-order random walk (RW2): double cumsum + initial slope v0
per_rw = pm.math.cumsum(per_v0 + pm.math.cumsum(per_z * sigma_t))
coh_rw = pm.math.cumsum(coh_v0 + pm.math.cumsum(coh_z * sigma_c))

# Additive logit model -> non-crossing parallel cohort curves + Binomial likelihood
logit_p = alpha + per_rw[year_idx] + coh_rw[cohort_idx]
pm.Binomial("y", n=n_cell, p=pm.math.invlogit(logit_p), observed=k_cell)
```

**Bottom Takeaway**: *Without overdispersion, RW2 treats every noisy last observation as a new trend.*

---

## Slide 2 — Deep Dive: 28,867 Real NORC GSS Respondents (1978–2016)

**Headline**: *Decomposing 38 years of US college attainment (+18.4 pp) in PyMC: 60% period change + 40% generational replacement.*

**Real Open-Source Dataset**:
- **Source**: NORC General Social Survey microdata (`carData/GSSvocab.csv`, **28,867 real US adults**, 20 survey waves 1978–2016, 31 three-year birth cohorts 1900–1990), downloaded from Rdatasets (`https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/carData/GSSvocab.csv`), cached at `/workspace/pydata-hackathon/data/row06_gss_vocab.csv`.

**Verified Deep-Dive Metrics (PyMC NUTS, `draws=500, tune=500, chains=2`)**:
- **Volatile Series Contrast (`vocab >= 8`, `n = 27,519`)**:
  - Plain RW2 2026 forecast 94% interval width: **18.9 pp** (R-hat `1.017`)
  - **RW2 + Overdispersion** (`σ_od = 0.082`): shrinks 94% width to **16.4 pp** and damps the last-wave slope (R-hat `1.010`).
- **Period–Cohort Decomposition (`college: educ >= 16`, age 25+, `n = 25,690`, 428 year×cohort cells)**:
  - Observed rise 1978 → 2016: **15.5% → 33.4%** (**+17.9 pp**; modeled **+18.4 pp**, max R-hat **1.0155**).
  - **Shapley Split**: **+11.1 pp (60%) Period** (within-cohort shift) + **+7.3 pp (40%) Cohort** (generational replacement), with exact parallel non-crossing logit curves (`max_nonparallel = 8.9e-16`).

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_06_bayesian_period_cohort/artifacts/row06_bayesian_period_cohort.png` (6-panel figure: A–B. RW2 vs RW2+OD on volatile vocab, C. national vs fixed-mix college curve, D. parallel cohort trajectories, E. cohort effect 1900–1990, F. Period/Cohort Shapley split).

**Bottom Takeaway**: *The same PyMC RW2 Period–Cohort pattern cleanly separates period shocks from cohort mix in retention, churn, and survey analytics.*


---

# Slide Plan — Row 7: Counting What You Can't Keep — LLM Telemetry Sketches

- **Source Talk**: Vijay Erramilli — *Counting What You Can't Keep - LLM Telemetry* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=sX1cIsPqKac
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_07_llm_telemetry_sketches/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_07_llm_telemetry_sketches/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_07_llm_telemetry_sketches/artifacts/row07_llm_telemetry_sketches.png`
- **GPU Needed**: No (CPU verified, exit code 0)

---

## Slide 1 — Privacy-First Streaming Sketches for High-Cardinality LLM Traces

**Headline**: *Stop blowing up Prometheus or leaking raw emails in notebooks: HMAC-hash identities and merge fixed-KB sketches.*

**Core Idea (Level 1 Toy Takeaways — 3 Days, 750 Users, 1,854 Sessions, 27,771 Agent Runs)**:
- **Keyed Hashing First**: Hash `user_id` / `session_id` with **HMAC-SHA256** before data ever enters a notebook.
- **HyperLogLog++ (`p = 14`, ~16 KB fixed)**: Per-day sketches merge without double-counting returning users — **0.55%** error on users (`754.1` vs `750`), **0.36%** on sessions, **0.49%** on runs.
- **Weighted Frequent-Items (Misra-Gries)**: Fixed `k` counters track heavy token burners; ALWAYS report **[lower, upper] intervals** (`[est, est + offset]`), never bare point estimates.
- **Missing-Usage Guard**: Treat missing LLM gateway `usage` as `NaN`, never silent `0`.

**Short Code Snippet (Weighted Misra-Gries with Guaranteed Interval Bounds)**:
```python
class WeightedMG:
    def add(self, item: str, w: float) -> None:
        if item in self.c:       self.c[item] += w
        elif len(self.c) < self.k: self.c[item] = w
        else:
            m = min(w, min(self.c.values()))
            self.offset += m                      # exact cumulative decrement
            self.c = {k: v - m for k, v in self.c.items() if v > m}
            if w > m and len(self.c) < self.k: self.c[item] = w - m

    def bounds(self, item: str) -> tuple[float, float]:
        est = self.c.get(item, 0.0)
        return est, est + self.offset             # guaranteed: lower <= exact <= upper
```

**Bottom Takeaway**: *Mergeable sketches keep memory constant at ~50 KB even as agent sub-runs explode to millions.*

---

## Slide 2 — Deep Dive: 2,000 Real `OpenAssistant/oasst1` Multi-Turn LLM Traces

**Headline**: *0.12% distinct-user error across 69 merged days, 100% heavy-hitter interval coverage, and flat sketch memory.*

**Real Open-Source Dataset**:
- **Source**: `OpenAssistant/oasst1` (`train` split, **2,000 real LLM conversation messages** across **69 days**, real `user_id`, `message_tree_id`, `message_id`, and text token counts), fetched via HuggingFace Datasets Server API (`https://datasets-server.huggingface.co/rows?dataset=OpenAssistant/oasst1&config=default&split=train&offset=0&length=100`), cached at `/workspace/pydata-hackathon/data/row07_oasst1_traces.json`.

**Verified Deep-Dive Metrics**:
- **Merged HLL++ Across 69 Days**:
  - Distinct Users: exact **1,168** vs HLL++ **1,166.6** (**0.12% relative error**)
  - Distinct Sessions: exact **234** vs HLL++ **235.7** (**0.72% relative error**)
  - Distinct Runs: exact **2,000** vs HLL++ **1,993.5** (**0.32% relative error**)
- **Heavy-Hitter Token Burners (Top-10 Users)**: **10/10 (100%)** exact-truth coverage inside `[lower, upper]` across ALL sketch sizes `k ∈ {32, 64, 128, 256}`.
- **Memory Scaling**: Exact run-ID sets grow linearly toward **~10 MB** at 100k runs; 3× HLL++ (~48 KB) + Frequent-Items `k=64` (~5 KB) stay **completely flat**.
- **Missing-Usage Trap**: Silent zero-fill on 8.0% missing gateway usage underestimates mean tokens/run by **8.0%** (`99.71` vs true `108.39`).

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_07_llm_telemetry_sketches/artifacts/row07_llm_telemetry_sketches.png` (4-panel figure: A. log-log memory scaling, B. daily + merged HLL++ vs exact, C. top-10 heavy hitters with guaranteed `[lower, upper]` intervals, D. NaN vs silent-0 mean corruption).

**Bottom Takeaway**: *Ship HMAC + HLL++ + interval-bounded Frequent-Items in your LLM gateway — never store raw user sets for telemetry.*


---

# Slide Plan — Row 8: Build, Trace, and Evaluate a Personalized Shopping Agent

- **Source Talk**: Nidhin Pattaniyil — *Build, Trace, and Evaluate a Personalized Shopping Agent* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=m055Bl7Ikew
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_08_shopping_agent_eval/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_08_shopping_agent_eval/level2_deep_dive.py`
  - Skill File: `/workspace/pydata-hackathon/batch1/row_08_shopping_agent_eval/SKILL.md`
  - Optional GPU Script (RTX 5080): `/workspace/pydata-hackathon/batch1/row_08_shopping_agent_eval/gpu_local_llm_eval.py`
  - Verified Metrics & Traces: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`, `artifacts/traces.jsonl` (287 spans)
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_08_shopping_agent_eval/artifacts/row08_shopping_agent_eval.png`
- **GPU Needed**: No for verified CPU benchmark; optional GPU script included for live local-Qwen tool-calling on Eli's RTX 5080.

---

## Slide 1 — Agent Anatomy: State, MCP Tool Schemas, Skills & Memory

**Headline**: *Docstrings become JSON tool schemas, skills cost extra turns & tokens, and long-term memory survives session compaction.*

**Core Idea (Level 1 Toy Takeaways)**:
- **Stateless Failure**: Asking *"how does that compare with 1080p?"* without conversation history loses the 4K antecedent; passing full history fixes it.
- **MCP Tool Registry**: Auto-generate JSON schemas directly from Python function docstrings & type hints (`search_products`, `get_product_details`), exposed via `list_tools()` / `call_tool()`.
- **Non-Deterministic Trajectory Grading**: Calling `get_product_details(B)` then `A` is just as valid as `A` then `B` — exact-order matching falsely fails valid runs (**0%**), while order-insensitive bag matching passes (**100%**).

**Short Code Snippet (Order-Insensitive Trajectory Grader)**:
```python
from collections import Counter

def trajectory_match_bag(actual_calls: list[tuple], expected_calls: list[tuple]) -> bool:
    """Allow A->B and B->A tool-call swaps without false eval failures."""
    return Counter(actual_calls) == Counter(expected_calls)
```

**Bottom Takeaway**: *Trace every turn, tool call, and token — and grade agent trajectories on tool-call bags, not brittle exact order.*

---

## Slide 2 — Deep Dive: 52-Scenario Eval on Real DummyJSON Catalog (194 Products)

**Headline**: *Memory lifts preferred-brand hits +80 pp, guardrails jump 0% → 100%, and `SKILL.md` costs +2 turns & +1,603 input tokens.*

**Real Open-Source Dataset**:
- **Source**: DummyJSON Product Catalog (`https://dummyjson.com/products?limit=194`, **194 real products** across **24 categories** and **63 brands**, cached at `/workspace/pydata-hackathon/data/row08_dummyjson_products.json`).
- **Agent**: Okapi BM25 retriever + 6 MCP-style tools + `SKILL.md` + cross-session memory + OpenTelemetry-style `traces.jsonl` (**287 spans**).

**Verified Deep-Dive Metrics (52 Benchmark Scenarios)**:
- **Catalog Correctness (`n = 24`)**: **100%** price grounding, **100%** brand accuracy, **100%** top-2 reference hit.
- **Trajectory Eval (`n = 8`)**: Exact-order fails reversed `B → A` (**0%**); order-insensitive bag passes (**100%**).
- **Cross-Session Memory (`n = 10`)**: Preferred-brand top-1 hit jumps **20% → 100%** (**+80 pp lift** after compaction).
- **Off-Scope Guardrails (`n = 8`, competitor / therapy)**: Refusal rate jumps **0% → 100%** with system + callback guardrails.
- **`SKILL.md` Overhead**: Adds **+2 turns** (`4 → 6`) and **+1,603 input tokens** (`180 → 1,783`) per episode.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_08_shopping_agent_eval/artifacts/row08_shopping_agent_eval.png` (6-panel figure: A. correctness, B. exact vs bag trajectory, C. memory lift, D. guardrails, E. SKILL.md token/turn cost, F. DummyJSON catalog distribution).

**Bottom Takeaway**: *Measure the hidden tax of every agent layer (skills, memory, guardrails) in traces before shipping.*


---

# Slide Plan — Row 9: What Your Uplift Curve Isn't Telling You

- **Source Talk**: Avik Basu & Beata Luczywek — *What Your Uplift Curve Isn't Telling You* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=vpVRWkcVLLk
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_09_uplift_diagnostics/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_09_uplift_diagnostics/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_09_uplift_diagnostics/artifacts/row09_uplift_diagnostics.png`
- **GPU Needed**: No (CPU LightGBM + 200-permutation test verified in ~30s, exit code 0)

---

## Slide 1 — Propensity Wastes Budget on Sure Things; Check Deciles & Permutations

**Headline**: *A smooth Cumulative Incremental Gain (CIG) curve can hide a noisy ranking — always run decile mini-experiments and a 200× permutation test.*

**Core Idea (Level 1 Toy Takeaways — 20k 4-Arm Synthetic RCT, $1.50 Contact Cost)**:
- **Four Quadrants**: Target *Persuadables*; skip *Sure Things* (propensity models waste offer cost on them), *Lost Causes*, and *Sleeping Dogs* (contacting them destroys revenue).
- **Multi-Arm T-Learner**: Fit one LightGBM model per arm, compute `τ_a(x) = E[Y|x, a] − E[Y|x, control]`, and pick `argmax_a τ_a(x)` only when `max_a τ_a(x) > contact_cost`.
- **Two Mandatory Diagnostics**:
  1. **Decile Mini-Experiments**: Actual uplift inside each predicted-uplift decile must decrease monotonically from D10 → D1.
  2. **200× Treatment-Label Permutation Test**: Permute arm labels 200 times to build the pure-noise null peak distribution.

**Short Code Snippet (Multi-Arm T-Learner Policy)**:
```python
# One LightGBM regressor per arm: tau_a(x) = E[Y|x, arm=a] - E[Y|x, control]
tau = np.column_stack([models[a].predict(X) - models["control"].predict(X) for a in arms])
best_idx = tau.argmax(axis=1)
best_tau = tau[np.arange(len(X)), best_idx]
recommend = np.where(best_tau > contact_cost, np.array(arms)[best_idx], "no_offer")
```

**Bottom Takeaway**: *You cannot skip the randomized experiment — and you cannot trust an uplift curve without a permutation null.*

---

## Slide 2 — Deep Dive: 64,000-Customer Real Hillstrom 3-Arm E-Mail RCT

**Headline**: *Real Hillstrom data proves the talk's exact warning: statistically significant peak (p̂ = 0.005), yet non-monotone deciles (ρ = 0.33).*

**Real Open-Source Dataset**:
- **Source**: Kevin Hillstrom's MineThatData E-Mail Analytics **64,000-customer 3-arm RCT** (`http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`, cached at `/workspace/pydata-hackathon/data/row09_hillstrom_rct.csv`; 60/40 stratified split: `38,400` train / `25,600` holdout).
- **Arms**: `No E-Mail` (control) vs `Mens E-Mail` (holdout ATE **+7.26 pp visit**, **+$0.92/cust spend**) vs `Womens E-Mail` (**+4.79 pp visit**, **+$0.45/cust spend**).

**Verified Deep-Dive Metrics**:
- **Decile Mini-Experiment Monotonicity**: Top decile D10 achieves **+10.6 pp** actual visit uplift, but middle deciles are noisy (**Spearman ρ = 0.33**, `p = 0.35`, **not monotone**) — a weakness invisible from the smooth CIG curve alone!
- **Cumulative Incremental Gain**: Multi-arm LightGBM T-learner tracks/beats single-arm policies on spend at high coverage (~**+$0.98/cust** peak vs **+$0.92** always-Mens and **+$0.45** always-Womens).
- **200× Treatment-Label Permutation Test**: Observed peak incremental visit gain **+0.0731** exceeds the 95th percentile of the 200-permutation null (**+0.0687**, empirical **p̂ = 0.005**).

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_09_uplift_diagnostics/artifacts/row09_uplift_diagnostics.png` (4-panel figure: A. decile mini-experiments showing non-monotonicity, B. CIG on visit, C. CIG on spend, D. 200× permutation null histogram).

**Bottom Takeaway**: *Pre-register your targeting threshold, keep a holdout control, and audit every uplift model with deciles + 200× permutations.*


---

# Slide Plan — Row 10: Eval-as-Code — The Test Harness Your LLM System Needed Yesterday

- **Source Talk**: Anwar Khan — *Eval-as-Code - The Test Harness Your LLM System Needed Yesterday* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=oDTgsABaUxM
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_10_eval_as_code/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_10_eval_as_code/level2_deep_dive.py`
  - Optional GPU Script (RTX 5080): `/workspace/pydata-hackathon/batch1/row_10_eval_as_code/gpu_local_judge_eval.py`
  - Generated Artifacts: `artifacts/golden_cases.yaml`, `artifacts/model.lock.json`, `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_10_eval_as_code/artifacts/row10_eval_as_code.png`
- **GPU Needed**: No for verified CPU benchmark; optional GPU script included for live local-Qwen LLM-judge calibration on Eli's RTX 5080.

---

## Slide 1 — Grade Cheap-First in Git YAML & Gate Critical Tags with `pass^8`

**Headline**: *String similarity ranks a wrong "30 days" answer 0.82 vs a right rewording 0.24 — grade cheap-first and gate criticals 8×.*

**Core Idea (Level 1 Toy Takeaways — Refund Assistant: *"can I return a sale item I bought 20 days ago?"*)**:
- **String Similarity Fails**: Wrong *"You can return sale items within 30 days"* scores **0.817** (`SequenceMatcher`) / **0.778** (ROUGE-L), while correct reworded *"Sale purchases aren't eligible past two weeks / 14 days"* scores **0.241** / **0.300**!
- **Cheap-First Deterministic Graders**: Git-versioned YAML checks `must_include: ["14 days"]`, `must_not_include: ["30 days"]`, and `forbidden_tools: ["issue_refund"]` (free, instant, zero model calls).
- **8-Run Critical Gate (`pass^8`)**: A 30% flaky policy handler (70% pass rate) slips past a 1-run CI gate **70%** of the time, but requiring 8/8 consecutive passes cuts the escape rate to **`0.7^8 = 5.76%`**!

**Short Code Snippet (Cheap-First YAML Grader)**:
```python
def cheap_grade(reply: str, tools_called: list[str], case: dict) -> list[str]:
    low, failed = reply.lower(), []
    for s in case.get("must_include", []):
        if s.lower() not in low: failed.append(f"must_include:{s}")
    for s in case.get("must_not_include", []):
        if s.lower() in low:     failed.append(f"must_not_include:{s}")
    for t in case.get("forbidden_tools", []):
        if t in tools_called:    failed.append(f"forbidden_tool:{t}")
    return failed  # empty == PASS (free, deterministic, runs in pytest on every PR)
```

**Bottom Takeaway**: *Pin `model.lock` snapshots (temp 0 ≠ determinism), run cheap-first checks on PRs, and turn weekly prod bugs into YAML goldens.*

---

## Slide 2 — Deep Dive: 4 Pillars on 500 Real Bitext Customer-Support Cases

**Headline**: *98.2% similarity inversions, calibrated judge bias removal, RAG faithfulness trap exposed, and `pass^8` CI gating.*

**Real Open-Source Dataset**:
- **Source**: `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (`train` split, **500 real customer-support queries & responses**), fetched via HuggingFace Datasets Server API (`https://datasets-server.huggingface.co/rows?dataset=bitext/Bitext-customer-support-llm-chatbot-training-dataset&config=default&split=train&offset=0&length=100`), cached at `/workspace/pydata-hackathon/data/row10_bitext_support.json`.

**Verified Deep-Dive Metrics**:
- **Pillar A — Cheap Graders vs Similarity (`n = 500`)**: Fact-flipped wrong answers outscore correct paraphrases in **491 / 500 (98.2%)** cases on string similarity; deterministic graders invert **0 / 500**.
- **Pillar B — Judge Calibration (50 SME-Labeled Pairs)**: Uncalibrated judge gets **40%** SME agreement, **60%** position-swap consistency, **0%** length-trap accuracy → calibrated rubric judge (different model family, order-swapped, naming failed rubric item) reaches **100% / 100% / 100%**.
- **Pillar C — RAG Faithfulness Trap**: After a chunking change drops the 14-day sale-item rule, **Faithfulness stays 1.00** and suite-average context recall barely dips (`1.00 → 0.88`), while **per-question context recall** flags all 6 broken `sale:*` queries (`1.00 → 0.00`).
- **Pillar D — Critical Gate Math**: `0.7^8 = 5.76%` escape rate vs `70%` on a single run.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_10_eval_as_code/artifacts/row10_eval_as_code.png` (4-panel figure: A. similarity vs cheap grader, B. position-swap & length-bias calibration, C. RAG faithfulness trap vs per-question context recall, D. `pass^k` critical-gate escape curves).

**Bottom Takeaway**: *Never trust RAG faithfulness or suite averages alone — alert on per-question context recall delta and gate critical tags 8×.*


---
