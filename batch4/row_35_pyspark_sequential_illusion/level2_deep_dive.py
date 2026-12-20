#!/usr/bin/env python3
"""Level 2 — Two-table overwrite on real NYC TLC Yellow Taxi + zone lookup.

Talk: Pier Paolo La Pastina, "The illusion of sequential execution in PySpark"
(PyData Global 2026).

Pipeline (mirrors the talk's two-table self-overwrite):

  trips_tbl  : sampled Jan 2023 yellow trips
  zones_tbl  : taxi_zone_lookup (LocationID, Borough, Zone, service_zone)

  step 1 — overwrite trips_tbl:
      drop invalid rows (fare <= 0 or distance <= 0 or passenger_count < 1)
      add a USD 2.50 Manhattan congestion surcharge to fare_amount
  step 2 — overwrite zones_tbl:
      join the PRE-overwrite trips to zones, aggregate per borough
      (n_trips, total_fare, total_tip, mean_distance)

Four strategies on the same data:
  1. naive in-place overwrite          — second action re-scans mutated trips
  2. cache() held vs unpersist()       — hint; eviction restores the bug
  3. checkpoint()                      — FileScan -> Scan ExistingRDD
  4. medallion bronze -> silver        — sources and targets are different paths

Also: Spark SQL two-statement mental model (CREATE TABLE AS), and an Airflow
DAG sketch (not executed — Airflow is not in this environment).

Chart: artifacts/row35_pyspark_sequential_illusion.png
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import warnings
from pathlib import Path

_JDK = "/workspace/pydata-hackathon/.jdk"
_PY = "/workspace/pydata-hackathon/.venv/bin/python"
os.environ.setdefault("JAVA_HOME", _JDK)
os.environ["PATH"] = str(Path(_JDK) / "bin") + os.pathsep + os.environ.get("PATH", "")
os.environ["PYSPARK_PYTHON"] = _PY
os.environ["PYSPARK_DRIVER_PYTHON"] = _PY
os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

warnings.filterwarnings("ignore", category=FutureWarning)

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data")
TAXI = DATA / "row29_nyc_taxi" / "yellow_tripdata_2023-01.parquet"
ZONES = DATA / "taxi_zone_lookup.csv"

N_SAMPLE = 400_000
SEED = 35
SURCHARGE = 2.50
FULL_TRIPS = 3_066_766
COLS = [
    "PULocationID",
    "fare_amount",
    "tip_amount",
    "trip_distance",
    "passenger_count",
]
BOROUGH_ORDER = [
    "Manhattan",
    "Queens",
    "Brooklyn",
    "Bronx",
    "Staten Island",
    "EWR",
    "Unknown",
]


def make_spark(tmp: str) -> SparkSession:
    spark = (
        SparkSession.builder.master("local[3]")
        .appName("row35-level2-nyc-taxi")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.adaptive.enabled", "false")
        .config("spark.sql.warehouse.dir", str(Path(tmp) / "warehouse"))
        .config("spark.pyspark.python", _PY)
        .config("spark.pyspark.driver.python", _PY)
        .config("spark.driver.memory", "2g")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def executed_plan(df) -> str:
    return str(df._jdf.queryExecution().executedPlan())


def optimized_plan(df) -> str:
    return str(df._jdf.queryExecution().optimizedPlan())


def materialize(df):
    pinned = df.persist(StorageLevel.MEMORY_AND_DISK)
    pinned.count()
    return pinned


def overwrite_inplace(df, path: str) -> None:
    """Persist, then Spark-overwrite path (refreshes FileIndexes on that path)."""
    pinned = materialize(df)
    pinned.write.mode("overwrite").parquet(path)
    pinned.unpersist()


def overwrite_dir_swap(df, path: str) -> None:
    """Replace `path` via a staging dir + os.rename.

    Spark 4.3 recacheByPath rebuilds a cached FileScan from the new files
    when Spark itself overwrites that path. Swapping the directory outside
    Spark leaves the in-memory snapshot in place (the talk's 'cache held'
    case). Eviction is then unpersist() + a fresh spark.read of the new files.
    """
    stg = path.rstrip("/") + "__stg"
    if os.path.exists(stg):
        shutil.rmtree(stg)
    df.write.mode("overwrite").parquet(stg)
    shutil.rmtree(path)
    os.rename(stg, path)


def copy_dir(src: str, dst: str) -> None:
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def transform_trips(trips, manhattan_ids):
    """Cleaning + Manhattan congestion surcharge (the table1 mutation)."""
    cleaned = trips.filter(
        (F.col("fare_amount") > 0)
        & (F.col("trip_distance") > 0)
        & (F.col("passenger_count") >= 1)
    )
    return cleaned.withColumn(
        "fare_amount",
        F.when(
            F.col("PULocationID").isin(manhattan_ids),
            F.col("fare_amount") + F.lit(SURCHARGE),
        ).otherwise(F.col("fare_amount")),
    )


def borough_stats(trips, zones):
    """Join pre-overwrite trips to zones; one row per borough."""
    z = zones.select(
        F.col("LocationID").cast("int").alias("LocationID"),
        F.col("Borough"),
        F.col("Zone"),
        F.col("service_zone"),
    )
    joined = trips.join(z, trips["PULocationID"] == z["LocationID"], "left")
    boro = F.coalesce(F.col("Borough"), F.lit("Unknown"))
    return (
        joined.groupBy(boro.alias("Borough"))
        .agg(
            F.count(F.lit(1)).alias("n_trips"),
            F.sum("fare_amount").alias("total_fare"),
            F.sum("tip_amount").alias("total_tip"),
            F.avg("trip_distance").alias("mean_distance"),
        )
        .orderBy("Borough")
    )


def stats_to_dict(df) -> dict:
    out = {}
    for r in df.collect():
        b = r["Borough"]
        out[b] = {
            "n_trips": int(r["n_trips"]),
            "total_fare": float(r["total_fare"]),
            "total_tip": float(r["total_tip"]),
            "mean_distance": float(r["mean_distance"]),
        }
    return out


def compare(got: dict, gt: dict, atol: float = 1e-4) -> dict:
    boroughs = sorted(set(got) | set(gt))
    corrupted = []
    fare_delta = 0.0
    tip_delta = 0.0
    trip_delta = 0
    per = {}
    for b in boroughs:
        g = gt.get(b, {"n_trips": 0, "total_fare": 0.0, "total_tip": 0.0, "mean_distance": 0.0})
        x = got.get(b, {"n_trips": 0, "total_fare": 0.0, "total_tip": 0.0, "mean_distance": 0.0})
        d_fare = x["total_fare"] - g["total_fare"]
        d_tip = x["total_tip"] - g["total_tip"]
        d_n = x["n_trips"] - g["n_trips"]
        bad = (
            abs(d_fare) > atol
            or abs(d_tip) > atol
            or d_n != 0
            or abs(x["mean_distance"] - g["mean_distance"]) > 1e-6
        )
        if bad:
            corrupted.append(b)
        fare_delta += d_fare
        tip_delta += d_tip
        trip_delta += d_n
        per[b] = {
            "n_trips_gt": g["n_trips"],
            "n_trips_got": x["n_trips"],
            "n_trips_delta": d_n,
            "total_fare_gt": round(g["total_fare"], 4),
            "total_fare_got": round(x["total_fare"], 4),
            "total_fare_delta": round(d_fare, 4),
            "total_tip_gt": round(g["total_tip"], 4),
            "total_tip_got": round(x["total_tip"], 4),
            "total_tip_delta": round(d_tip, 4),
            "corrupted": bad,
        }
    return {
        "n_boroughs": len(boroughs),
        "n_corrupted_boroughs": len(corrupted),
        "corrupted_boroughs": corrupted,
        "trip_count_delta": int(trip_delta),
        "total_fare_delta": round(fare_delta, 4),
        "total_tip_delta": round(tip_delta, 4),
        "matches_gt": len(corrupted) == 0 and trip_delta == 0,
        "per_borough": per,
    }


def plan_counts(plan: str) -> dict:
    return {
        "n_filescan": plan.count("FileScan"),
        "n_existing_rdd": plan.count("ExistingRDD"),
        "n_inmemory_scan": plan.count("InMemoryTableScan"),
        "has_filescan": "FileScan" in plan,
        "has_existing_rdd": "ExistingRDD" in plan,
        "has_inmemory": "InMemoryTableScan" in plan,
        "snippet": plan[:1200],
    }


def seed_sample(spark, tmp: str) -> tuple[str, str, list[int], int, int]:
    """Write bronze trips (exact 400k sample) and zones parquet; return paths."""
    pdf = pd.read_parquet(TAXI, columns=COLS)
    n_full = int(len(pdf))
    assert n_full == FULL_TRIPS, n_full
    sample = pdf.sample(n=N_SAMPLE, random_state=SEED)
    n_sample = int(len(sample))
    assert n_sample == N_SAMPLE

    bronze_trips = os.path.join(tmp, "bronze_orig", "trips")
    bronze_zones = os.path.join(tmp, "bronze_orig", "zones")
    os.makedirs(bronze_trips, exist_ok=True)
    os.makedirs(bronze_zones, exist_ok=True)
    sample.to_parquet(os.path.join(bronze_trips, "part.parquet"), index=False)
    zpdf = pd.read_csv(ZONES)
    assert len(zpdf) == 265, len(zpdf)
    zpdf.to_parquet(os.path.join(bronze_zones, "part.parquet"), index=False)

    manhattan_ids = [
        int(x) for x in zpdf.loc[zpdf["Borough"] == "Manhattan", "LocationID"].tolist()
    ]
    return bronze_trips, bronze_zones, manhattan_ids, n_full, n_sample


def run_naive(spark, trips_path, zones_path, manhattan_ids):
    spark.catalog.clearCache()
    t0 = time.perf_counter()
    trips = spark.read.parquet(trips_path)
    zones = spark.read.parquet(zones_path)
    out_trips = transform_trips(trips, manhattan_ids)
    out_zones = borough_stats(trips, zones)  # expects ORIGINAL trips
    # sibling plan only — do not plan out_zones before the overwrite
    plan = executed_plan(borough_stats(trips, zones))
    overwrite_inplace(out_trips, trips_path)
    got = stats_to_dict(out_zones)  # action 2: re-scans mutated trips
    overwrite_inplace(out_zones, zones_path)
    return got, plan, time.perf_counter() - t0


def run_cache_held(spark, trips_path, zones_path, manhattan_ids):
    spark.catalog.clearCache()
    t0 = time.perf_counter()
    trips = spark.read.parquet(trips_path)
    zones = spark.read.parquet(zones_path)
    # MEMORY_AND_DISK so the snapshot survives the 400k parquet write;
    # MEMORY_ONLY is the talk's 1/5 hint and is what unpersist() models.
    trips_c = trips.persist(StorageLevel.MEMORY_AND_DISK)
    n_pin = trips_c.count()
    out_trips = transform_trips(trips_c, manhattan_ids)
    out_zones = borough_stats(trips_c, zones)
    overwrite_dir_swap(out_trips, trips_path)
    if not trips_c.is_cached:
        raise RuntimeError("source1 cache dropped during overwrite of trips_tbl")
    if trips_c.count() != n_pin:
        raise RuntimeError(
            f"cached trips rowcount changed {n_pin} -> {trips_c.count()} (re-read mutated table)"
        )
    got = stats_to_dict(out_zones)
    plan = executed_plan(out_zones)
    trips_c.unpersist()
    return got, plan, time.perf_counter() - t0


def run_cache_evicted(spark, trips_path, zones_path, manhattan_ids):
    spark.catalog.clearCache()
    t0 = time.perf_counter()
    trips = spark.read.parquet(trips_path)
    zones = spark.read.parquet(zones_path)
    trips_c = trips.persist(StorageLevel.MEMORY_AND_DISK)
    trips_c.count()
    out_trips = transform_trips(trips_c, manhattan_ids)
    overwrite_dir_swap(out_trips, trips_path)
    trips_c.unpersist()  # simulated eviction / memory pressure
    # Fresh read: Spark 4.3 FileIndex on the old DF still lists deleted files.
    trips_fresh = spark.read.parquet(trips_path)
    out_zones = borough_stats(trips_fresh, zones)
    plan = executed_plan(out_zones)
    got = stats_to_dict(out_zones)
    return got, plan, time.perf_counter() - t0


def run_checkpoint(spark, trips_path, zones_path, manhattan_ids):
    spark.catalog.clearCache()
    t0 = time.perf_counter()
    trips = spark.read.parquet(trips_path)
    zones = spark.read.parquet(zones_path)
    plan_before = executed_plan(trips)
    opt_before = optimized_plan(trips)
    trips_cp = trips.checkpoint()
    plan_after = executed_plan(trips_cp)
    opt_after = optimized_plan(trips_cp)
    logical_after = str(trips_cp._jdf.queryExecution().logical())
    out_trips = transform_trips(trips, manhattan_ids)
    out_zones = borough_stats(trips_cp, zones)
    overwrite_inplace(out_trips, trips_path)
    got = stats_to_dict(out_zones)
    plan_join = executed_plan(out_zones)
    elapsed = time.perf_counter() - t0
    return got, {
        "elapsed_s": elapsed,
        "plan_before": plan_counts(plan_before),
        "plan_after": plan_counts(plan_after),
        "plan_join": plan_counts(plan_join),
        "optimized_before": opt_before.strip()[:500],
        "optimized_after": opt_after.strip()[:500],
        "logical_after": logical_after.strip()[:500],
        "rewired": "FileScan" in plan_before and "ExistingRDD" in plan_after,
    }


def run_medallion(spark, bronze_trips, bronze_zones, silver_trips, silver_zones, manhattan_ids):
    spark.catalog.clearCache()
    t0 = time.perf_counter()
    trips = spark.read.parquet(bronze_trips)
    zones = spark.read.parquet(bronze_zones)
    out_trips = transform_trips(trips, manhattan_ids)
    out_zones = borough_stats(trips, zones)
    plan = executed_plan(out_zones)
    out_trips.write.mode("overwrite").parquet(silver_trips)
    out_zones.write.mode("overwrite").parquet(silver_zones)
    got = stats_to_dict(spark.read.parquet(silver_zones))
    return got, plan, time.perf_counter() - t0


def draw_chart(m: dict, path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.55,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "text.color": "#1b1f24",
            "axes.labelcolor": "#1b1f24",
            "xtick.color": "#1b1f24",
            "ytick.color": "#1b1f24",
        }
    )
    c_bad = "#D55E00"
    c_evict = "#E69F00"
    c_ok = "#009E73"
    c_med = "#0072B2"
    c_cache = "#56B4E9"

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.6), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.08, hspace=0.14, wspace=0.08)
    n = m["data"]["n_sample"]
    naive_total = m["strategies"]["naive"]["compare"]["total_fare_delta"]
    n_corr = m["strategies"]["naive"]["compare"]["n_corrupted_boroughs"]
    n_boro = m["strategies"]["naive"]["compare"]["n_boroughs"]
    fig.suptitle(
        "The illusion of sequential execution in PySpark   ·   "
        f"NYC TLC Yellow Taxi Jan 2023 ({n:,} trips)",
        fontsize=13.5,
        fontweight="bold",
        color="#1b1f24",
    )

    # ---- A: fare delta by borough ----
    ax = axes[0, 0]
    per_n = m["strategies"]["naive"]["compare"]["per_borough"]
    per_e = m["strategies"]["cache_evicted"]["compare"]["per_borough"]
    per_c = m["strategies"]["checkpoint"]["compare"]["per_borough"]
    per_md = m["strategies"]["medallion"]["compare"]["per_borough"]
    short = {
        "Manhattan": "Manhattan",
        "Queens": "Queens",
        "Brooklyn": "Brooklyn",
        "Bronx": "Bronx",
        "Staten Island": "Staten Is.",
        "EWR": "EWR",
        "Unknown": "Unknown",
    }
    boros = [b for b in BOROUGH_ORDER if b in per_n]
    x = list(range(len(boros)))
    w = 0.20
    d_naive = [per_n[b]["total_fare_delta"] / 1000.0 for b in boros]
    d_evict = [per_e[b]["total_fare_delta"] / 1000.0 for b in boros]
    d_cp = [per_c[b]["total_fare_delta"] / 1000.0 for b in boros]
    d_med = [per_md[b]["total_fare_delta"] / 1000.0 for b in boros]
    ax.bar([i - 1.5 * w for i in x], d_naive, w, color=c_bad, label="Naive overwrite")
    ax.bar([i - 0.5 * w for i in x], d_evict, w, color=c_evict, label="cache + unpersist")
    ax.bar([i + 0.5 * w for i in x], d_cp, w, color=c_ok, label="checkpoint()")
    ax.bar([i + 1.5 * w for i in x], d_med, w, color=c_med, label="Medallion")
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([short[b] for b in boros], rotation=25, ha="right")
    ax.set_ylabel("Fare delta vs ground truth (USD thousands)")
    ax.set_title(
        f"A   Silent fare corruption by borough\n"
        f"naive total {naive_total:,.0f} USD  ·  {n_corr}/{n_boro} boroughs corrupted  ·  "
        "checkpoint / medallion = 0",
        pad=8,
    )
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ymin = min(d_naive + d_evict + d_cp + d_med) * 1.35
    ymax = max(d_naive + d_evict + d_cp + d_med) * 1.18
    ax.set_ylim(ymin, ymax)

    # ---- B: scorecard heatmap ----
    ax = axes[0, 1]
    rows = [
        "Naive overwrite",
        "cache() held",
        "cache() + unpersist",
        "checkpoint()",
        "Medallion (bronze to silver)",
    ]
    cols = ["Matches GT", "Eviction-safe", "Plan truncated", "Talk score"]
    grid = [
        [0, 0, 0, 0.0],
        [1, 0, 0, 0.2],
        [0, 0, 0, 0.2],
        [1, 1, 1, 0.8],
        [1, 1, 0, 1.0],
    ]
    labels = [
        ["FAIL", "no", "no", "--"],
        ["PASS", "no", "no", "1/5"],
        ["FAIL", "no", "no", "1/5"],
        ["PASS", "yes", "yes", "4/5"],
        ["PASS", "yes", "n/a", "5/5"],
    ]
    cmap = plt.cm.RdYlGn
    im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_title("B   Strategy scorecard (talk + this box)")
    ax.grid(False)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    for i in range(len(rows)):
        for j in range(len(cols)):
            val = grid[i][j]
            txt_color = "white" if val < 0.35 or val > 0.85 else "#1b1f24"
            ax.text(
                j,
                i,
                labels[i][j],
                ha="center",
                va="center",
                fontsize=9,
                color=txt_color,
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="better \u2192")

    # ---- C: wall clock ----
    ax = axes[1, 0]
    names = ["Naive", "cache held", "cache evicted", "checkpoint", "Medallion"]
    times = [
        m["strategies"]["naive"]["elapsed_s"],
        m["strategies"]["cache_held"]["elapsed_s"],
        m["strategies"]["cache_evicted"]["elapsed_s"],
        m["strategies"]["checkpoint"]["elapsed_s"],
        m["strategies"]["medallion"]["elapsed_s"],
    ]
    colors = [c_bad, c_cache, c_evict, c_ok, c_med]
    bars = ax.bar(range(len(names)), times, color=colors, width=0.68, edgecolor="white")
    ax.set_ylabel("Wall-clock (s)")
    ax.set_title("C   Strategy wall-clock on this box (local[3])")
    ymax_t = max(times) * 1.28 if times else 1
    ax.set_ylim(0, ymax_t)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=15, ha="right")
    for b, v in zip(bars, times):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + ymax_t * 0.03,
            f"{v:.2f} s",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # ---- D: source1 scan kind used by the zones join ----
    ax = axes[1, 1]
    scan_names = ["Naive", "cache held", "cache evicted", "checkpoint", "Medallion"]
    # 1 = that strategy's zones-join actually re-reads mutated trips_tbl
    mutated_reread = [1, 0, 1, 0, 0]
    snapshot = [0, 1, 0, 1, 1]  # cache / checkpoint / bronze path
    x = list(range(len(scan_names)))
    w2 = 0.36
    ax.bar(
        [i - w2 / 2 for i in x],
        mutated_reread,
        w2,
        color=c_bad,
        label="Re-reads mutated trips_tbl",
    )
    ax.bar(
        [i + w2 / 2 for i in x],
        snapshot,
        w2,
        color=c_ok,
        label="Uses a snapshot / other path",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "Naive\nFileScan",
            "cache held\nInMemoryTableScan",
            "cache evicted\nFileScan",
            "checkpoint\nScan ExistingRDD",
            "Medallion\nFileScan bronze",
        ],
        fontsize=8,
    )
    ax.set_ylabel("Yes = 1")
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 1])
    ax.set_title(
        "D   Does the zones join re-scan overwritten trips?\n"
        "orange = FileScan of mutated trips_tbl   ·   green = snapshot or other path"
    )

    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.32)
    plt.close(fig)


def main() -> int:
    t_all = time.perf_counter()
    tmp = tempfile.mkdtemp(prefix="row35_l2_")
    spark = None
    try:
        spark = make_spark(tmp)
        spark.sparkContext.setCheckpointDir(os.path.join(tmp, "ckpt"))
        bronze_trips, bronze_zones, manhattan_ids, n_full, n_sample = seed_sample(
            spark, tmp
        )
        zpdf = pd.read_csv(ZONES)
        n_zones = int(len(zpdf))

        trips_tbl = os.path.join(tmp, "trips_tbl")
        zones_tbl = os.path.join(tmp, "zones_tbl")
        silver_trips = os.path.join(tmp, "silver", "trips")
        silver_zones = os.path.join(tmp, "silver", "zones")

        # Ground truth from original bronze (never overwritten).
        gt_df = borough_stats(
            spark.read.parquet(bronze_trips), spark.read.parquet(bronze_zones)
        )
        gt = stats_to_dict(gt_df)
        gt_trips = int(sum(v["n_trips"] for v in gt.values()))
        gt_fare = float(sum(v["total_fare"] for v in gt.values()))
        gt_tip = float(sum(v["total_tip"] for v in gt.values()))

        # Cleaned+surcharged trips stats (what naive step 2 actually computes).
        mutated = transform_trips(spark.read.parquet(bronze_trips), manhattan_ids)
        n_after_clean = mutated.count()
        n_dropped = n_sample - n_after_clean
        n_manh = (
            spark.read.parquet(bronze_trips)
            .filter(F.col("PULocationID").isin(manhattan_ids))
            .count()
        )
        n_manh_kept = mutated.filter(F.col("PULocationID").isin(manhattan_ids)).count()

        # 1. Naive
        copy_dir(bronze_trips, trips_tbl)
        copy_dir(bronze_zones, zones_tbl)
        naive_got, naive_plan, naive_t = run_naive(
            spark, trips_tbl, zones_tbl, manhattan_ids
        )
        naive_cmp = compare(naive_got, gt)
        assert naive_cmp["matches_gt"] is False
        assert naive_cmp["n_corrupted_boroughs"] >= 1

        # 2a. cache held
        copy_dir(bronze_trips, trips_tbl)
        copy_dir(bronze_zones, zones_tbl)
        held_got, held_plan, held_t = run_cache_held(
            spark, trips_tbl, zones_tbl, manhattan_ids
        )
        held_cmp = compare(held_got, gt)
        assert held_cmp["matches_gt"] is True, held_cmp

        # 2b. cache evicted
        copy_dir(bronze_trips, trips_tbl)
        copy_dir(bronze_zones, zones_tbl)
        evict_got, evict_plan, evict_t = run_cache_evicted(
            spark, trips_tbl, zones_tbl, manhattan_ids
        )
        evict_cmp = compare(evict_got, gt)
        assert evict_cmp["matches_gt"] is False
        assert evict_cmp["n_corrupted_boroughs"] == naive_cmp["n_corrupted_boroughs"]

        # 3. checkpoint
        copy_dir(bronze_trips, trips_tbl)
        copy_dir(bronze_zones, zones_tbl)
        cp_got, cp_meta = run_checkpoint(spark, trips_tbl, zones_tbl, manhattan_ids)
        cp_cmp = compare(cp_got, gt)
        assert cp_cmp["matches_gt"] is True, cp_cmp
        assert cp_meta["rewired"] is True

        # 4. medallion
        med_got, med_plan, med_t = run_medallion(
            spark, bronze_trips, bronze_zones, silver_trips, silver_zones, manhattan_ids
        )
        med_cmp = compare(med_got, gt)
        assert med_cmp["matches_gt"] is True, med_cmp
        # bronze still original
        bronze_n = spark.read.parquet(bronze_trips).count()
        assert bronze_n == n_sample

        # Spark SQL two-query mental model
        spark.read.parquet(bronze_trips).write.mode("overwrite").saveAsTable(
            "bronze_trips"
        )
        spark.read.parquet(bronze_zones).write.mode("overwrite").saveAsTable(
            "bronze_zones"
        )
        spark.sql(
            "CREATE TABLE silver_trips AS "
            "SELECT PULocationID, "
            f"CASE WHEN PULocationID IN ({','.join(str(i) for i in manhattan_ids)}) "
            f"THEN fare_amount + {SURCHARGE} ELSE fare_amount END AS fare_amount, "
            "tip_amount, trip_distance, passenger_count "
            "FROM bronze_trips "
            "WHERE fare_amount > 0 AND trip_distance > 0 AND passenger_count >= 1"
        )
        spark.sql(
            "CREATE TABLE gold_zones_correct AS "
            "SELECT coalesce(z.Borough, 'Unknown') AS Borough, "
            "count(*) AS n_trips, sum(t.fare_amount) AS total_fare, "
            "sum(t.tip_amount) AS total_tip, avg(t.trip_distance) AS mean_distance "
            "FROM bronze_trips t LEFT JOIN bronze_zones z "
            "ON t.PULocationID = z.LocationID "
            "GROUP BY coalesce(z.Borough, 'Unknown')"
        )
        spark.sql(
            "CREATE TABLE gold_zones_naive_sql AS "
            "SELECT coalesce(z.Borough, 'Unknown') AS Borough, "
            "count(*) AS n_trips, sum(t.fare_amount) AS total_fare, "
            "sum(t.tip_amount) AS total_tip, avg(t.trip_distance) AS mean_distance "
            "FROM silver_trips t LEFT JOIN bronze_zones z "
            "ON t.PULocationID = z.LocationID "
            "GROUP BY coalesce(z.Borough, 'Unknown')"
        )
        sql_correct = compare(stats_to_dict(spark.table("gold_zones_correct")), gt)
        sql_naive = compare(stats_to_dict(spark.table("gold_zones_naive_sql")), naive_got)
        assert sql_correct["matches_gt"] is True
        assert sql_naive["matches_gt"] is True  # naive SQL matches naive DF

        elapsed = round(time.perf_counter() - t_all, 4)
        metrics = {
            "talk": (
                "Pier Paolo La Pastina — The illusion of sequential execution "
                "in PySpark (PyData Global 2026)"
            ),
            "spark_version": spark.version,
            "data": {
                "trips_path": str(TAXI),
                "zones_path": str(ZONES),
                "n_full_trips": n_full,
                "n_sample": n_sample,
                "sample_seed": SEED,
                "n_zones": n_zones,
                "n_manhattan_location_ids": len(manhattan_ids),
                "surcharge_usd": SURCHARGE,
                "n_trips_after_clean": int(n_after_clean),
                "n_trips_dropped": int(n_dropped),
                "n_manhattan_pickups_sample": int(n_manh),
                "n_manhattan_pickups_kept": int(n_manh_kept),
                "gt_n_trips": gt_trips,
                "gt_total_fare": round(gt_fare, 4),
                "gt_total_tip": round(gt_tip, 4),
                "gt_boroughs": sorted(gt.keys()),
            },
            "strategies": {
                "naive": {
                    "elapsed_s": round(naive_t, 4),
                    "plan": plan_counts(naive_plan),
                    "source1_scan": "FileScan parquet trips_tbl",
                    "compare": naive_cmp,
                },
                "cache_held": {
                    "elapsed_s": round(held_t, 4),
                    "plan": plan_counts(held_plan),
                    "source1_scan": "InMemoryTableScan",
                    "compare": held_cmp,
                    "talk_score": "1/5",
                    "note": (
                        "Spark 4.3 recacheByPath rebuilds a cached FileScan from "
                        "the new files if Spark itself overwrites that path. The "
                        "held case pins MEMORY_AND_DISK and swaps the directory "
                        "outside Spark so the in-memory snapshot survives; a "
                        "Spark overwrite of the same path recached 400,000 -> "
                        f"{int(n_after_clean)} rows from the mutated table."
                    ),
                },
                "cache_evicted": {
                    "elapsed_s": round(evict_t, 4),
                    "plan": plan_counts(evict_plan),
                    "source1_scan": "FileScan parquet trips_tbl",
                    "compare": evict_cmp,
                    "talk_score": "1/5",
                },
                "checkpoint": {
                    "elapsed_s": round(cp_meta["elapsed_s"], 4),
                    "plan_before": cp_meta["plan_before"],
                    "plan_after": cp_meta["plan_after"],
                    "plan_join": cp_meta["plan_join"],
                    "optimized_before": cp_meta["optimized_before"],
                    "optimized_after": cp_meta["optimized_after"],
                    "logical_after": cp_meta["logical_after"],
                    "rewired_filescan_to_existing_rdd": cp_meta["rewired"],
                    "source1_scan": "Scan ExistingRDD",
                    "compare": cp_cmp,
                    "talk_score": "4/5",
                },
                "medallion": {
                    "elapsed_s": round(med_t, 4),
                    "plan": plan_counts(med_plan),
                    "source1_scan": "FileScan parquet bronze_trips",
                    "compare": med_cmp,
                    "bronze_rowcount_unchanged": bronze_n == n_sample,
                    "talk_score": "5/5",
                },
            },
            "spark_sql": {
                "correct_from_bronze_matches_gt": sql_correct["matches_gt"],
                "second_query_from_silver_trips_matches_naive": sql_naive["matches_gt"],
                "naive_sql_fare_delta": naive_cmp["total_fare_delta"],
                "note": (
                    "Spark 4.3 raises UNSUPPORTED_OVERWRITE.TABLE on INSERT "
                    "OVERWRITE of a table being read. Two CREATE TABLE AS "
                    "statements make the trap obvious: gold_zones_naive_sql "
                    "joins silver_trips (already cleaned + surcharged) and "
                    "matches the naive DataFrame corruption exactly."
                ),
            },
            "airflow": {
                "executed": False,
                "reason": "Airflow is not installed in this environment",
                "recommended_dag": (
                    "two SparkSubmitOperator tasks chained with t1 >> t2, "
                    "each job writes one table (single-responsibility); "
                    "sequential execution lives in the orchestrator, not "
                    "inside one lazy DataFrame script."
                ),
            },
            "self_overwrite_note": (
                "Spark 4.3 deletes source files before reading them when a "
                "parquet path is in the same action's FileScan lineage. Each "
                "in-place write is materialized (persist + count) so the write "
                "reads from cache; the overwrite refreshes FileIndexes on that "
                "path and the next action re-scans the new files — the talk's bug."
            ),
            "elapsed_s": elapsed,
            "chart": "artifacts/row35_pyspark_sequential_illusion.png",
        }
        json_path = ART / "level2_metrics.json"
        json_path.write_text(json.dumps(metrics, indent=2) + "\n")

        chart_path = ART / "row35_pyspark_sequential_illusion.png"
        draw_chart(metrics, chart_path)
        assert chart_path.exists() and chart_path.stat().st_size > 10_000

        print("LEVEL 2 SUMMARY")
        print(f"  Spark {spark.version}")
        print(f"  full trips={n_full:,}  sample={n_sample:,}  zones={n_zones}")
        print(
            f"  GT trips={gt_trips:,} fare={gt_fare:,.2f} tip={gt_tip:,.2f}  "
            f"dropped={n_dropped:,} surcharge={SURCHARGE}"
        )
        print(
            f"  naive fare_delta={naive_cmp['total_fare_delta']:,.2f}  "
            f"tip_delta={naive_cmp['total_tip_delta']:,.2f}  "
            f"trip_delta={naive_cmp['trip_count_delta']:,}  "
            f"corrupted_boroughs={naive_cmp['n_corrupted_boroughs']}"
        )
        print(f"  cache held matches GT={held_cmp['matches_gt']}")
        print(
            f"  cache evicted matches naive corruption="
            f"{evict_cmp['n_corrupted_boroughs'] == naive_cmp['n_corrupted_boroughs']}"
        )
        print(
            f"  checkpoint rewired={cp_meta['rewired']} matches GT={cp_cmp['matches_gt']}  "
            f"{cp_meta['elapsed_s']:.3f}s"
        )
        print(f"  medallion matches GT={med_cmp['matches_gt']}  {med_t:.3f}s")
        print(
            f"  SQL bronze=GT {sql_correct['matches_gt']}  "
            f"SQL silver=naive {sql_naive['matches_gt']}"
        )
        print(
            f"  times s: naive={naive_t:.3f} cache_held={held_t:.3f} "
            f"evict={evict_t:.3f} ckpt={cp_meta['elapsed_s']:.3f} med={med_t:.3f}"
        )
        print(f"  wrote {json_path}")
        print(f"  wrote {chart_path}")
        print(f"  elapsed_s={elapsed:.4f}")
        return 0
    finally:
        if spark is not None:
            spark.stop()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
