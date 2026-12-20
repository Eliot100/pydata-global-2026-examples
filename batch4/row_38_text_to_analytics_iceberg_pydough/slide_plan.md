# Slide Plan — Row 38: Text-to-Analytics with Iceberg, PyDough, and BodoSQL

- **Source Talk**: Scott Routledge — *Text-to-Analytics with Iceberg, PyDough, and BodoSQL* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=8k1TLCVrBvc
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_38_text_to_analytics_iceberg_pydough/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_38_text_to_analytics_iceberg_pydough/level2_deep_dive.py`
  - Shared catalog: `/workspace/pydata-hackathon/batch4/row_38_text_to_analytics_iceberg_pydough/local_iceberg_catalog.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_38_text_to_analytics_iceberg_pydough/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_38_text_to_analytics_iceberg_pydough/artifacts/row38_text_to_analytics_iceberg_pydough.png`
- **GPU Needed**: No (CPU, PyDough + PyIceberg + DuckDB/SQLite)

---

## Slide 1 — Emit PyDough, not SQL: the knowledge graph rejects `suppliers.customers` before a join ever runs

**Headline**: *A Color Shop star schema with six named relationships compiles a 3-join light-color query and throws `PyDoughQDAGException` on the undefined `suppliers.customers` edge. The same hallucination is valid SQL and returns a 12-row cartesian.*

**Core Idea (Level 1 toy — Color Shop, synthetic, matching the talk)**:
- Four tables: **13** colors (RGB), **4** customers (incl. Quinton Sharma), **3** suppliers (Palette Emporium, Rainbow Ink, Midnight Paints), **48** shipments. Domain term: `light_color` ⇔ R, G, B all **> 100** (**5** light colors).
- PyDough metadata maps tables → collections and equijoins → named relationships: `colors.shipments`, `suppliers.shipments`, `customers.shipments` and the reverse `color` / `supplier` / `customer`.
- Valid NL stand-in (*five highest-price light shipments for Palette Emporium and Rainbow Ink*) compiles to SQL with **3 JOINs** (color + supplier + customer) and returns **5** rows: pale lavender / lavender / mint at prices **92, 79, 75, 72, 60**.
- Hallucinated `suppliers.CALCULATE(customer_name=customers.name)` is rejected (`PyDoughQDAGException`, unrecognized term `customers`). **4 / 4** invalid relationships caught (catch rate **100%**). Hand-written SQL `JOIN` with no key returns **12** = 3 × 4 rows.
- Real PyIceberg warehouse: RGB filter R,G,B > 100 scans **2 / 3** color files (prunes the dark file with max R = **80**). Runtime join filter discovers supplier IDs **{1, 2}** and drops partition **3** (files **3 → 2**). Selective supplier join materialises **34** rows vs unfiltered customer join **48**. Runtime **0.346 s**.

**Short Code Snippet (PyDough compiles; the KG blocks the hallucination)**:
```python
result = shipments.WHERE(
    (color.r > 100) & (color.g > 100) & (color.b > 100)
    & ISIN(supplier.name, ["Palette Emporium", "Rainbow Ink"])
).TOP_K(5, by=price.DESC()).CALCULATE(
    color_name=color.name, supplier_name=supplier.name,
    customer_name=customer.name, price=price)
# → 3 JOINs.  suppliers.customers → PyDoughQDAGException
# Iceberg: In("supplier_id", {1, 2}) drops partition 3
```

**Bottom Takeaway**: *Have the LLM emit PyDough over a knowledge graph. Undefined relationships fail at compile time; Iceberg min/max and partitions then skip the files a naive SQL scan would read.*

---

## Slide 2 — 500,000 real TLC trips: PyDough catches 3/3 bad joins; Iceberg prunes 12–16 of 24 files; selective join cuts 91.88% of intermediate rows

**Headline**: *On a 500,000-trip Iceberg warehouse over Jan 2023 Yellow Taxi, PyDough compiles 7/7 named-relationship analytics and rejects 3/3 hallucinated edges (raw SQL silently returns up to 132,500,000 cartesian rows). File-level min/max and partition pushdown cut the scan from 24 files to 8.*

**Real Open-Source Dataset**:
- [NYC TLC Yellow Taxi](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) `yellow_tripdata_2023-01.parquet`: **3,066,766** trips; this run uses a stride sample of **500,000** rows covering all **31** days, **243** pickup LocationIDs, **5** payment types.
- [TLC taxi zone lookup](https://d37ci6vzurychx.cloudfront.net/misc/taxi+_zone_lookup.csv): **265** zones, **7** borough labels. Airports: Newark (1), JFK (132), LaGuardia (138).
- Local PyIceberg warehouse (SQLite catalog, partitioned by `location_bucket = PULocationID // 50`, **6** partitions, **24** Parquet files). PyDough graph: `trips.pickup_zone` / `trips.dropoff_zone` and reverse `pickup_trips` / `dropoff_trips`. Domain terms: `high_tip`, `airport_trip`.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

| Guardrail | PyDough | Raw SQL |
|---|---|---|
| Valid multi-join queries compiled / executed | **7 / 7** | 7 / 7 |
| Nonsensical relationships (`zones.vendors`, `trips.driver`, `trips.customers`) | **3 / 3 rejected** | **3 / 3 ran** (132,500,000 / 500,000 / 70,225 rows) |
| Invalid catch rate | **100%** | **0%** |

- **Analytics (executed PyDough)**: top pickup zone JFK Airport **26,052** trips (avg tip **8.38**); airport pickups JFK **26,052** / LGA **14,459** / EWR **66** (mean fares **58.79 / 40.91 / 102.10**); Queens→Manhattan from JFK **12,987** trips, total fare **900,315.4**; credit-card dropoffs peak at Upper East Side North **19,637**.
- **Iceberg pruning** (24 files, 500,000 records): fare > 25 USD scans **12** (prunes **12**, **91,192** rows); pickup_day ≤ 10 scans **12** (prunes **12**, **147,123** rows); airport LocationIDs {1, 132, 138} and partition buckets {0, 2} scan **8** (prunes **16**, **167,589** rows in files, **40,577** airport trips after residual filter).
- **Latency (median of 3)**: Iceberg full scan **35.250 ms**; fare pushdown **29.440 ms**; partition + runtime join filter **19.436 ms**. DuckDB join unfiltered-first **32.880 ms** vs selective-first **10.254 ms**.
- **Join order**: unfiltered `trips JOIN zones` materialises **500,000** rows; filter 3 airport zones first materialises **40,577** (**91.88%** fewer; **459,423** rows saved). NDV pulocation_id **243**, zones **265**. Runtime **1.314 s**.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_38_text_to_analytics_iceberg_pydough/artifacts/row38_text_to_analytics_iceberg_pydough.png` (4-panel: A. PyDough compile/reject vs raw SQL on valid and nonsensical queries; B. Iceberg files scanned vs pruned; C. scan and join wall-clock; D. intermediate rows when the selective filter runs first vs last).

**What is real vs simulated / not reproduced**:
- Real: TLC Jan 2023 parquet and 265-zone lookup; PyDough V2 knowledge graph, `from_string` / `to_sql` / `to_df`; PyIceberg manifests with file-level min/max and identity partitions; DuckDB execution of compiled SQL; materialised join-order row counts.
- Simulated / stand-in: **LLM text-to-PyDough** is a deterministic question→code map (aisuite / pydough-analytics / live OpenAI not installed). **BodoSQL / Apache Calcite** runtime join filters are demonstrated by pushing discovered LocationIDs / supplier IDs into a PyIceberg `scan(row_filter=...)`, then executing with DuckDB, not Calcite+MPI.
- Not reproduced: Bodo DataFrames Iceberg writer, BodoSQL `sql()` over a filesystem catalog, live `client.ask`, HPC worker launch, remote object-store IO cost.

**Bottom Takeaway**: *Trustworthiness is a compiler over a knowledge graph; scale is metadata-aware scans. On 500,000 real taxi trips, PyDough stops 100% of undefined joins that SQL would run, and Iceberg skips two-thirds of the files before a byte of the residual join is read.*
