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
