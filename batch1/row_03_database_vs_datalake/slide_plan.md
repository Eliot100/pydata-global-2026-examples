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
