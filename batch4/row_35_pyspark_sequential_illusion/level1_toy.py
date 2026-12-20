#!/usr/bin/env python3
"""Level 1 — The illusion of sequential execution in PySpark.

Talk: Pier Paolo La Pastina, PyData Global 2026.

Reproduce the talk's two-table overwrite bug in real Spark 4.3:

  df1 = spark.read.parquet(table1)
  df2 = spark.read.parquet(table2)
  out1 = transform1(df1)          # lazy
  out2 = transform2(df2, df1)     # lazy, expects the ORIGINAL table1
  out1.write.mode("overwrite")    # action 1: mutates table1
  out2.write.mode("overwrite")    # action 2: builds a NEW plan, re-scans table1

Because transformations are lazy, each action compiles its own plan. Action 2
FileScans table1 AFTER action 1 overwrote it, so table2 is silently corrupted.

Fixes compared here:
  (a) naive sequential overwrite — corrupted (the bug)
  (b) cache() — works while the cache lives; unpersist() (eviction) re-reads
      the new table. Talk score: 1/5.
  (c) checkpoint() — materializes source1 and rewires the logical plan
      (FileScan parquet -> LogicalRDD / Scan ExistingRDD).
  (d) medallion / staging — write bronze -> silver (different paths). Preferred.

Spark 4.3 refuses to overwrite a parquet path that is also in the SAME
action's lineage (FILE_NOT_EXIST / UNSUPPORTED_OVERWRITE.TABLE). Action 1 is
committed via a staging directory so the overwrite of table1 can finish; action
2 then reproduces the talk's re-scan. Catalog INSERT OVERWRITE of a table
being read is blocked in 4.3; the SQL demo uses two sequential CREATE TABLE
statements so the second query's source is obvious.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import warnings
from pathlib import Path

# JVM + worker Python MUST be set before importing pyspark.
_JDK = "/workspace/pydata-hackathon/.jdk"
_PY = "/workspace/pydata-hackathon/.venv/bin/python"
os.environ.setdefault("JAVA_HOME", _JDK)
os.environ["PATH"] = str(Path(_JDK) / "bin") + os.pathsep + os.environ.get("PATH", "")
os.environ["PYSPARK_PYTHON"] = _PY
os.environ["PYSPARK_DRIVER_PYTHON"] = _PY
os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
os.environ.setdefault("OMP_NUM_THREADS", "3")

import pandas as pd
from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

warnings.filterwarnings("ignore", category=FutureWarning)

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

N_ROWS = 8
IDS = list(range(1, N_ROWS + 1))
VALUES = [10 * i for i in IDS]  # 10, 20, ..., 80
NAMES = list("abcdefgh")


def make_spark(tmp: str) -> SparkSession:
    spark = (
        SparkSession.builder.master("local[3]")
        .appName("row35-level1-sequential-illusion")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.adaptive.enabled", "false")
        .config("spark.sql.warehouse.dir", str(Path(tmp) / "warehouse"))
        .config("spark.pyspark.python", _PY)
        .config("spark.pyspark.driver.python", _PY)
        .config("spark.driver.memory", "1g")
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
    """Pin a DF so a later overwrite of its source path does not read deleted files."""
    pinned = df.persist(StorageLevel.MEMORY_AND_DISK)
    pinned.count()
    return pinned


def overwrite_inplace(df, path: str) -> None:
    """Persist, then Spark-overwrite path (refreshes FileIndexes on that path)."""
    pinned = materialize(df)
    pinned.write.mode("overwrite").parquet(path)
    pinned.unpersist()


def overwrite_unrelated(spark: SparkSession, df, path: str) -> None:
    """Write via a staging path so other caches on `path` stay valid.

    Overwriting `path` from a descendant of a cached FileScan can drop that
    cache in Spark 4.3. Writing from a freshly-read staging DF does not.
    `df` must already be safe to compute (cached parent or independent path).
    """
    stg = path.rstrip("/") + "__stg"
    if os.path.exists(stg):
        shutil.rmtree(stg)
    df.write.mode("overwrite").parquet(stg)
    spark.read.parquet(stg).write.mode("overwrite").parquet(path)
    shutil.rmtree(stg, ignore_errors=True)


def seed_tables(t1: str, t2: str) -> None:
    for p in (t1, t2):
        if os.path.exists(p):
            shutil.rmtree(p)
        os.makedirs(p)
    pd.DataFrame({"id": IDS, "value": VALUES}).to_parquet(
        os.path.join(t1, "part.parquet"), index=False
    )
    pd.DataFrame({"id": IDS, "name": NAMES}).to_parquet(
        os.path.join(t2, "part.parquet"), index=False
    )


def collect_join(df) -> list[tuple[int, str, int]]:
    return sorted((int(r["id"]), str(r["name"]), int(r["value"])) for r in df.collect())


def collect_vals(df) -> list[tuple[int, int]]:
    return sorted((int(r["id"]), int(r["value"])) for r in df.collect())


def plan_flags(plan: str) -> dict:
    return {
        "has_filescan": "FileScan" in plan,
        "has_existing_rdd": "ExistingRDD" in plan or "LogicalRDD" in plan,
        "has_inmemory": "InMemoryTableScan" in plan or "InMemoryRelation" in plan,
        "n_filescan": plan.count("FileScan"),
        "n_existing_rdd": plan.count("ExistingRDD"),
        "snippet": plan[:900],
    }


def main() -> int:
    t0 = time.perf_counter()
    tmp = tempfile.mkdtemp(prefix="row35_l1_")
    spark = None
    summary: dict = {}
    try:
        spark = make_spark(tmp)
        spark.sparkContext.setCheckpointDir(os.path.join(tmp, "ckpt"))
        t1 = os.path.join(tmp, "table1")
        t2 = os.path.join(tmp, "table2")
        gt_join = list(zip(IDS, NAMES, VALUES))
        doubled = [2 * v for v in VALUES]
        naive_join = list(zip(IDS, NAMES, doubled))

        # ------------------------------------------------------------------
        # (a) Naive sequential overwrite — silent corruption
        # Do NOT call explain/executedPlan on out2 before the write: Spark 4.3
        # would freeze the FileScan file list and action 2 would FileNotFound
        # instead of silently re-reading the mutated table.
        # ------------------------------------------------------------------
        seed_tables(t1, t2)
        df1 = spark.read.parquet(t1)
        df2 = spark.read.parquet(t2)
        out1 = df1.withColumn("value", F.col("value") * 2)
        out2 = df2.join(df1, "id").select("id", "name", "value")
        # sibling used only for the plan snapshot
        naive_plan_before = executed_plan(
            df2.join(df1, "id").select("id", "name", "value")
        )
        assert "FileScan" in naive_plan_before, naive_plan_before
        assert "table1" in naive_plan_before, naive_plan_before

        overwrite_inplace(out1, t1)  # action 1
        table1_after = collect_vals(spark.read.parquet(t1))
        assert table1_after == list(zip(IDS, doubled)), table1_after

        naive_result = collect_join(out2)  # action 2 — re-scans mutated table1
        assert naive_result == naive_join, naive_result
        assert naive_result != gt_join
        overwrite_inplace(out2, t2)
        naive_written = collect_join(spark.read.parquet(t2))
        assert naive_written == naive_join, naive_written
        naive_sum = sum(v for _, _, v in naive_result)
        gt_sum = sum(VALUES)
        naive_delta = naive_sum - gt_sum

        # ------------------------------------------------------------------
        # (b) cache() held vs unpersist() eviction
        # Overwrite table1 from an unrelated staging DF so the MEMORY_ONLY
        # cache of source1 is not dropped by Spark 4.3 path invalidation.
        # ------------------------------------------------------------------
        seed_tables(t1, t2)
        df1 = spark.read.parquet(t1)
        df2 = spark.read.parquet(t2)
        df1c = df1.persist(StorageLevel.MEMORY_ONLY)
        n_cached = df1c.count()
        assert n_cached == N_ROWS
        out1 = df1c.withColumn("value", F.col("value") * 2)
        out2_cached = df2.join(df1c, "id").select("id", "name", "value")
        before_overwrite = collect_join(out2_cached)
        assert before_overwrite == gt_join, before_overwrite
        overwrite_unrelated(spark, out1, t1)
        assert df1c.is_cached, "source1 cache dropped by overwrite of table1"
        cache_held_result = collect_join(out2_cached)
        assert cache_held_result == gt_join, cache_held_result
        cache_plan_held = executed_plan(out2_cached)
        assert "InMemoryTableScan" in cache_plan_held, cache_plan_held

        df1c.unpersist()
        assert df1c.is_cached is False
        out2_evicted = df2.join(df1c, "id").select("id", "name", "value")
        cache_plan_evicted = executed_plan(out2_evicted)
        assert "FileScan" in cache_plan_evicted
        assert "InMemoryTableScan" not in cache_plan_evicted
        cache_evicted_result = collect_join(out2_evicted)
        assert cache_evicted_result == naive_join, cache_evicted_result

        # ------------------------------------------------------------------
        # (c) checkpoint() — truncates lineage
        # ------------------------------------------------------------------
        seed_tables(t1, t2)
        df1 = spark.read.parquet(t1)
        df2 = spark.read.parquet(t2)
        plan_before_cp = executed_plan(df1)
        opt_before_cp = optimized_plan(df1)
        assert "FileScan" in plan_before_cp
        df1_cp = df1.checkpoint()
        plan_after_cp = executed_plan(df1_cp)
        opt_after_cp = optimized_plan(df1_cp)
        logical_after_cp = str(df1_cp._jdf.queryExecution().logical())
        assert "ExistingRDD" in plan_after_cp, plan_after_cp
        assert "LogicalRDD" in logical_after_cp, logical_after_cp
        assert "FileScan" not in plan_after_cp

        out1 = df1.withColumn("value", F.col("value") * 2)
        out2_cp = df2.join(df1_cp, "id").select("id", "name", "value")
        overwrite_inplace(out1, t1)
        cp_result = collect_join(out2_cp)
        assert cp_result == gt_join, cp_result
        assert collect_vals(spark.read.parquet(t1)) == list(zip(IDS, doubled))

        # ------------------------------------------------------------------
        # (d) Medallion bronze -> silver (sources != targets)
        # ------------------------------------------------------------------
        bronze1 = os.path.join(tmp, "bronze", "table1")
        bronze2 = os.path.join(tmp, "bronze", "table2")
        silver1 = os.path.join(tmp, "silver", "table1")
        silver2 = os.path.join(tmp, "silver", "table2")
        seed_tables(bronze1, bronze2)
        src1 = spark.read.parquet(bronze1)
        src2 = spark.read.parquet(bronze2)
        silver_out1 = src1.withColumn("value", F.col("value") * 2)
        silver_out2 = src2.join(src1, "id").select("id", "name", "value")
        silver_out1.write.mode("overwrite").parquet(silver1)
        silver_out2.write.mode("overwrite").parquet(silver2)
        medallion_result = collect_join(spark.read.parquet(silver2))
        assert medallion_result == gt_join, medallion_result
        # bronze sources untouched
        assert collect_vals(spark.read.parquet(bronze1)) == list(zip(IDS, VALUES))

        # ------------------------------------------------------------------
        # Spark SQL mental model: two sequential statements
        # ------------------------------------------------------------------
        spark.read.parquet(bronze1).write.mode("overwrite").saveAsTable("bronze_t1")
        spark.read.parquet(bronze2).write.mode("overwrite").saveAsTable("bronze_t2")
        spark.sql(
            "CREATE TABLE silver_t1 AS SELECT id, value * 2 AS value FROM bronze_t1"
        )
        spark.sql(
            "CREATE TABLE silver_t2_correct AS "
            "SELECT t2.id, t2.name, t1.value "
            "FROM bronze_t2 t2 JOIN bronze_t1 t1 ON t2.id = t1.id"
        )
        spark.sql(
            "CREATE TABLE silver_t2_naive_sql AS "
            "SELECT t2.id, t2.name, t1.value "
            "FROM bronze_t2 t2 JOIN silver_t1 t1 ON t2.id = t1.id"
        )
        sql_correct = collect_join(spark.table("silver_t2_correct"))
        sql_naive = collect_join(spark.table("silver_t2_naive_sql"))
        assert sql_correct == gt_join, sql_correct
        assert sql_naive == naive_join, sql_naive

        elapsed = round(time.perf_counter() - t0, 4)
        summary = {
            "talk": "Pier Paolo La Pastina — The illusion of sequential execution in PySpark",
            "spark_version": spark.version,
            "n_rows_table1": N_ROWS,
            "n_rows_table2": N_ROWS,
            "original_values": VALUES,
            "doubled_values": doubled,
            "ground_truth_join_value_sum": gt_sum,
            "naive": {
                "join_rows": [list(x) for x in naive_result],
                "value_sum": naive_sum,
                "value_sum_delta": naive_delta,
                "corrupted": True,
                "n_corrupted_rows": N_ROWS,
                "plan": plan_flags(naive_plan_before),
                "explain_has_filescan_table1": "table1" in naive_plan_before
                and "FileScan" in naive_plan_before,
            },
            "cache": {
                "talk_score": "1/5",
                "held_join_rows": [list(x) for x in cache_held_result],
                "held_matches_gt": cache_held_result == gt_join,
                "held_plan_inmemory": "InMemoryTableScan" in cache_plan_held,
                "evicted_join_rows": [list(x) for x in cache_evicted_result],
                "evicted_matches_naive": cache_evicted_result == naive_join,
                "evicted_plan_filescan": "FileScan" in cache_plan_evicted,
                "note": (
                    "cache() is a hint: MEMORY_ONLY persist held the original "
                    "snapshot, but unpersist() (simulated eviction / memory "
                    "pressure) rebuilt the plan as FileScan of the overwritten "
                    "table1 and silently reintroduced the corruption."
                ),
            },
            "checkpoint": {
                "talk_score": "4/5",
                "join_rows": [list(x) for x in cp_result],
                "matches_gt": cp_result == gt_join,
                "plan_before": plan_flags(plan_before_cp),
                "plan_after": plan_flags(plan_after_cp),
                "optimized_before": opt_before_cp.strip()[:400],
                "optimized_after": opt_after_cp.strip()[:400],
                "logical_after": logical_after_cp.strip()[:400],
                "rewired_filescan_to_existing_rdd": (
                    "FileScan" in plan_before_cp and "ExistingRDD" in plan_after_cp
                ),
            },
            "medallion": {
                "talk_score": "5/5",
                "join_rows": [list(x) for x in medallion_result],
                "matches_gt": medallion_result == gt_join,
                "bronze_untouched": True,
            },
            "spark_sql": {
                "correct_from_bronze_matches_gt": sql_correct == gt_join,
                "second_query_joining_silver_t1_matches_naive": sql_naive == naive_join,
                "note": (
                    "Spark 4.3 blocks INSERT OVERWRITE of a table being read "
                    "(UNSUPPORTED_OVERWRITE.TABLE). Two CREATE TABLE AS "
                    "statements make the same trap obvious: joining silver_t1 "
                    "after it was written sees the doubled values."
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
        }
        out = ART / "level1_summary.json"
        out.write_text(json.dumps(summary, indent=2) + "\n")
        print("LEVEL 1 SUMMARY")
        print(f"  Spark {spark.version}  rows={N_ROWS}")
        print(f"  GT value sum={gt_sum}  naive sum={naive_sum}  delta={naive_delta}")
        print(f"  naive corrupted rows={N_ROWS}  FileScan table1=True")
        print(f"  cache held matches GT={cache_held_result == gt_join}")
        print(f"  cache evicted matches naive={cache_evicted_result == naive_join}")
        print(
            f"  checkpoint FileScan->ExistingRDD="
            f"{summary['checkpoint']['rewired_filescan_to_existing_rdd']} "
            f"matches GT={cp_result == gt_join}"
        )
        print(f"  medallion matches GT={medallion_result == gt_join}")
        print(
            f"  SQL bronze-join GT={sql_correct == gt_join}  "
            f"SQL silver-join naive={sql_naive == naive_join}"
        )
        print(f"  wrote {out}")
        print(f"  elapsed_s={elapsed:.4f}")
        return 0
    finally:
        if spark is not None:
            spark.stop()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
