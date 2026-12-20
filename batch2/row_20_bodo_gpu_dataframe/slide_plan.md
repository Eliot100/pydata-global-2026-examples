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
