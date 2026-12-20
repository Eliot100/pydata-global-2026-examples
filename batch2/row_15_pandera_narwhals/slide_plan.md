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
