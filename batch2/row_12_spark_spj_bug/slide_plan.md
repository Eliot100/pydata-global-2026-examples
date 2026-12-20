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
