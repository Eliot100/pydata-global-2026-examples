# Slide Plan — Row 29: From Messy CSV to Natural-Language Insights

- **Source Talk**: Zulfian — *From Messy CSV to Natural-Language Insights* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=JEr0FG4ZyeY
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/level2_deep_dive.py`
  - Shared pipeline: `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/nl_pipeline.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/artifacts/row29_messy_csv_nl_insights.png`
  - Extra PNG: `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/artifacts/row29_guards_and_normalizers.png`
- **GPU Needed**: No (CPU PyArrow + DuckDB + pandas; both scripts exit 0)
- **LLM**: **No LLM was executed.** Schema fills are recorded stand-ins. The speaker’s IBM Granite 4.1 3B (Ollama) vs a 20B cloud model vs Mistral 7B free-form comparison is **reported-by-speaker only**.

---

## Slide 1 — Only column names cross the privacy line; code owns the rest

**Headline**: *Munquet keeps NaN/Inf and rejects bad headers. Moon AI lets a model fill `group_by`/`measure` — then normalizers, a substitution guard, and DuckDB do the real work.*

**Core Idea (Level 1 Toy — 48-row messy lab CSV → 48 × 6 Parquet via PyArrow 26.0.1)**:
- **Munquet-style conversion** (Flathub; transcript also said Mooncake/Mancate): raw headers `pressure [Pa]#`, *(empty)*, `temp_C`, `temp_C` fail validation — **1 empty** (index 1) and **1 duplicate** `temp_C` (index 3). User edits to unique names `pressure_PA, humidity, temp_C, concentration, batch, reading_time`. **2 Inf** and **2 NaN** values are kept as data, not conversion errors.
- **Keyword router** picks one of six analyzers (`summary`, `trend`, `filter`, `compare`, `distribution`, `correlation`) *before* any schema fill. `"please print a receipt"` is rejected here.
- **TypeChat-shaped JSON** uses meaningful field names (`group_by`, `measure`, `aggregation`) rather than generic `x`/`y`. Chart type and time granularity are **not in the schema** — code chooses them (`summary` → bar, `trend` → line, `correlation` → scatter).
- **Normalizer**: `"top 15 batches by how many records"` filled `measure="count"` with `aggregation` empty. Code moves count into `aggregation` and clears `measure`. DuckDB then returns **5** batch groups.
- **Silent substitution (unguarded failure)**: `"correlation between age and salary"` on a file with neither column. The stand-in filled `pressure_PA` and `concentration` and would have answered **r = 0.0888** with no error. The guard refuses: requested `age`/`salary` are missing.
- **Ambiguity must ask**: `"trend of concentration over time grouped by batch 2 and 4"` has filter *values* and no filter *column* → clarify `"Use batch?"` (do not guess).
- **Known schema limit**: two numeric predicates (`concentration > 10` and `temp_C < 0`) keep one clause and drop the other **with no warning**.

**Short Code Snippet (normalizer + substitution guard)**:
```python
spec = normalize_count({"group_by": "batch", "measure": "count", "aggregation": None})
# → aggregation="count", measure=None

guard = substitution_guard("correlation between age and salary", filled, columns)
# → ok=False; requested_missing=["age","salary"]; refuse to substitute
if needs_filter_column_clarification(spec):
    ask("Filter values [2, 4] have no column. Use batch?")  # do not guess
```

**Bottom Takeaway**: *The model only ever sees column names. Deterministic code fixes `count`, asks when the filter column is missing, and must refuse substituted columns — TypeChat validity is not a semantic guarantee.*

---

## Slide 2 — 3.07M NYC taxi rows: 2008 is row 1 of the monthly result

**Headline**: *Filter PT 2+4 → 565,538 trip-level rows (too many for a line). Pandas monthly resample = 172 (166 zeros). DuckDB monthly = 6, and the first period is 2008-12.*

**Real Open-Source Dataset**:
- **NYC TLC Yellow Taxi trip records, January 2023**, cached at `/workspace/pydata-hackathon/data/row29_nyc_taxi/yellow_tripdata_2023-01.parquet` — **3,066,766** rows × **19** columns, **47.673 MB**. Pickup range **2008-12-31 23:01:42** → **2023-02-01 00:56:53**.
- **Real vs stand-in**: every DuckDB/pandas number below is computed on this file. Schema fills, keyword routing, and the substitution guard are deterministic stand-ins; **no Granite / Mistral / 20B model ran**.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

**Walkthrough** — *“trend of fare amount over time grouped by payment type 2 and 4”*:
- Keyword → **trend**. Stand-in omits `filter_column`, keeps `filter_values=[2,4]` → clarifying question *“Use payment_type?”* (user says yes). Chart type **line** is chosen by code.
- Payment type 2 (cash) **532,241** trips; type 4 (dispute) **33,297**; combined **565,538** trip-level rows — matches the speaker’s “more than half a million,” too many for a line chart.
- Daily (`day` × payment_type) = **67** rows. Monthly DuckDB (no zero-fill) = **6** rows. Pandas `groupby.resample("ME")` = **172** rows (**171** for type 2 + **1** for type 4), of which **166** are zero-filled months — **exact match** to the speaker’s 172.
- First DuckDB monthly period is **2008-12** (2 cash trips, fare **$70.00**). Also present: **2022-10** (4, $154), **2022-12** (5, $84.30), **2023-01** (532,227 cash + 33,297 dispute), **2023-02** (3 cash, $34.20). **Leave them.**

**Dirty dates and other quality issues kept as data**:
- Pickup year **2008 = 2**, **2022 = 36**, **2023 = 3,066,728** (10 of those are February, not January). Dropoff year **2009 = 2**. Dropoff before pickup = **3**.
- Negative `fare_amount` **25,049**; zero fare **1,110**; zero `trip_distance` **45,862**; negative `total_amount` **25,204**; `passenger_count` null **71,743** (equals `payment_type=0`); `passenger_count=0` **51,164**.
- Max `trip_distance` = **258,928.15** miles. Unguarded Pearson **corr(trip_distance, fare_amount) = 0.0163** on all **3,066,766** rows; on the **2,992,417** rows with distance in [0.1, 100] and fare in [0, 500], **r = 0.961**. A quality summary would hide this; the tool must not.

**Six analyzers as real DuckDB SQL** (on-disk Parquet; pandas holds only the result):

| Analyzer | Question (taxi) | Result | Time |
|---|---|---|---|
| summary | top 15 PULocationID by how many records | **15** groups; `count` moved off `measure` | 0.037 s |
| trend | walkthrough, monthly | **6** rows, first = 2008-12 | 0.144 s |
| filter | fare_amount > 50 **and** trip_distance < 1 | kept `fare_amount > 50` → **201,458** rows; second clause dropped, no warning | 0.036 s |
| compare | mean fare_amount by VendorID | **2** vendors | 0.063 s |
| distribution | trip_distance, 8 equal-width bins | **7** occupied bins | 0.112 s |
| correlation | trip_distance vs fare_amount | **r = 0.0163**, n = 3,066,766 | 0.114 s |

**Age vs salary on taxi data** (speaker’s named failure): stand-in substitutes `trip_distance` and `fare_amount` and would return **r = 0.0163** with no error. The guard rejects (`requested_missing = age, salary`).

**Compute path** (fresh subprocess per path, same 6-row monthly PT 2/4 aggregate, fare sum **$9,689,481.63**):
- DuckDB on disk: **0.47 s**, peak RSS **294.1 MB**.
- pandas `read_parquet` + groupby: **0.95 s** (load 0.83 s + groupby 0.12 s), peak RSS **1,152.0 MB**, loads all **3,066,766** rows.
- **2.03×** wall time, **3.92×** peak RSS. pandas holding the whole file is the wrong compute path. Timings vary slightly between runs; the chart shows the values from the latest run.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/artifacts/row29_messy_csv_nl_insights.png` (4-panel: A. walkthrough row-count funnel; B. monthly trips for PT 2/4 with 2008/2022 in red; C. data-quality inventory; D. isolated pandas vs DuckDB time and peak RSS).
- Extra: `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/artifacts/row29_guards_and_normalizers.png` (keyword router / normalizers / guards).

**What is real vs not reproduced**:
- Real: TLC Parquet, Munquet-style header rules + PyArrow Parquet, keyword routing, count normalizer, filter-column clarification, DuckDB-on-disk SQL, pandas 172-row zero-filled resample, dirty 2008/2022 dates left in the monthly result, pandas-vs-DuckDB time/RSS, the six analyzer queries.
- Stand-in (labelled): TypeChat schema fills, including the recorded mistakes (count-in-measure, age/salary substitution, dropped second numeric filter).
- Not reproduced (and not claimed): IBM Granite 4.1 3B via Ollama, the 20B cloud model, Mistral 7B free-form collapse across datasets, TypeChat as a library, the Moon AI Linux GUI, Munquet on Flathub as a running app, the speaker’s 7 datasets / 196 test questions, COVID “top 15 countries” (replayed on PULocationID / toy batches).

**Bottom Takeaway**: *Ask when the question is ambiguous, refuse substituted columns, run DuckDB on the file on disk, and leave the 2008-12 trips in the answer — a quality summary that says “January 2023” is how those two rows disappear.*
