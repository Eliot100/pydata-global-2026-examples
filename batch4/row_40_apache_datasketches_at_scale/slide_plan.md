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
