#!/usr/bin/env python3
"""Level 1 — SPARK-54378 / SPARK-55848 Storage-Partitioned Join silent wrong results.

Talk: Naveen Kumar Puppala, "Silent Wrong Results: Diagnosing a Storage
Partitioned Join Bug in Apache Spark" (PyData Global 2026).

This box has no JVM, so we faithfully reimplement Apache Spark Catalyst's
SPJ planner and executor in Python:

  * KeyGroupedPartitioning
  * isPartiallyClustered marker (missing in 3.5.0–3.5.8 / 4.0.2)
  * EnsureRequirements Exchange insertion
  * multi-file split assignment for a hot key (20 Iceberg files → 6 tasks)
  * per-task HashAggregate DISTINCT / GROUP BY

Toy from the talk: two Iceberg-style tables (orders, order_items) partitioned
by order_id, 500 distinct ids, one skewed order_id=123 spanning 20 files that
the planner splits into six tasks. SELECT DISTINCT after the SPJ returns 505
on buggy Spark because each task dedupes only its slice and the hot key is
counted six times. Zero error, zero log. SPARK-55848 restores the marker so
EnsureRequirements inserts Exchange(hashpartitioning(order_id)) and the
count is 500. Plain SPJ without downstream dedup still skips the shuffle.

Oracle: DuckDB exact SQL. Golden distinct count is 500, never "job succeeded".

Run: /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import duckdb
import pandas as pd

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

# Talk constants — Naveen Kumar Puppala, PyData Global 2026
N_ORDERS = 500
HOT_ORDER_ID = 123
N_HOT_FILES = 20
N_HOT_TASKS = 6  # Spark packs the 20 files into 6 partially-clustered tasks
N_BUCKETS = 2  # "small two-bucket tables"
ITEMS_PER_COLD = 3
ITEMS_PER_HOT_FILE = 3
GOLDEN_DISTINCT = 500
BUGGY_DISTINCT = 505  # 500 - 1 + 6  (hot key counted once per task)
PHANTOM = BUGGY_DISTINCT - GOLDEN_DISTINCT  # +5
NUM_SHUFFLE_PARTITIONS = 200

PYSPARK_REPRO = '''\
# FILE: artifacts/pyspark_4.0.2_vs_4.0.3_reproducer.py
# Verbatim PySpark 4.0.2 (buggy, SPARK-54378) vs 4.0.3 (SPARK-55848) reproducer.
# Requires a JVM Spark session — printed/saved as a reference; not executed here.
#
# Talk: Naveen Kumar Puppala, PyData Global 2026
# Original report : https://issues.apache.org/jira/browse/SPARK-54378
#                +  https://github.com/apache/spark/issues/54378
# Fix            : https://issues.apache.org/jira/browse/SPARK-55848
#                  PRs #54679 (master), #54749/#54751 (branch-4.1),
#                      #54851/#54852 (branch-4.0), #54875 (branch-3.5)
# Affected       : Spark 3.5.0–3.5.8, 4.0.2  (also 3.4.4 / 4.1.1 per JIRA)
# Fixed in       : Spark 3.5.9, 4.0.3, 4.1.2, master (4.2.0)
# Vendors        : NVIDIA RAPIDS (cudf-spark) marked P0; Stackable shipped the patch.

from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("SPARK-54378-SPJ-partial-clustering-repro")
    # --- the two configs from the talk that force a storage-partitioned join ---
    .config("spark.sql.autoBroadcastJoinThreshold", "-1")
    .config(
        "spark.sql.sources.v2.bucketing.partiallyClusteredDistribution.enabled",
        "true",
    )
    # --- additional V2 / Iceberg knobs required for SPJ to actually fire ---
    .config("spark.sql.sources.v2.bucketing.enabled", "true")
    .config("spark.sql.sources.v2.bucketing.pushPartValues.enabled", "true")
    .config("spark.sql.iceberg.planning.preserve-data-grouping", "true")
    .config("spark.sql.requireAllClusterKeysForCoPartition", "false")
    .getOrCreate()
)

# Two Iceberg tables, bucket(2, order_id) + identity(order_id).
# Seed order_id = 123 across ~20 data files so the planner splits it into 6 tasks.
df = spark.sql(
    """
    SELECT DISTINCT o.order_id
    FROM iceberg_catalog.db.orders o
    JOIN iceberg_catalog.db.order_items i
      ON o.order_id = i.order_id
    """
)
n = df.count()
# Spark 4.0.2 / 3.5.0–3.5.8  ->  505   silent wrong; job succeeded, no log
# Spark 4.0.3 / 3.5.9 / 4.1.2 ->  500   EnsureRequirements inserts Exchange
print("distinct order_id =", n)
'''


# ---------------------------------------------------------------------------
# Catalyst physical distributions & partitionings (faithful subset)
# ---------------------------------------------------------------------------
class Distribution:
    """org.apache.spark.sql.catalyst.plans.physical.Distribution"""


@dataclass(frozen=True)
class UnspecifiedDistribution(Distribution):
    pass


@dataclass(frozen=True)
class ClusteredDistribution(Distribution):
    """All rows for each clustering key must live in a single partition/task."""
    clustering: tuple[str, ...]
    require_all_cluster_keys: bool = True


@dataclass(frozen=True)
class HashClusteredDistribution(Distribution):
    clustering: tuple[str, ...]


class Partitioning:
    def satisfies(self, required: Distribution) -> bool:
        return self.satisfies0(required)

    def satisfies0(self, required: Distribution) -> bool:
        return isinstance(required, UnspecifiedDistribution)


@dataclass
class HashPartitioning(Partitioning):
    """HashPartitioningLike — matches ClusteredDistribution on expression equality."""
    expressions: tuple[str, ...]
    num_partitions: int

    def _clustered_keys_match(self, required: ClusteredDistribution) -> bool:
        got = set(self.expressions)
        need = set(required.clustering)
        if required.require_all_cluster_keys:
            return got == need
        return need.issubset(got)

    def satisfies0(self, required: Distribution) -> bool:
        if isinstance(required, UnspecifiedDistribution):
            return True
        if isinstance(required, ClusteredDistribution):
            return self._clustered_keys_match(required)
        if isinstance(required, HashClusteredDistribution):
            return tuple(self.expressions) == tuple(required.clustering)
        return False


@dataclass
class KeyGroupedPartitioning(HashPartitioning):
    """org.apache.spark.sql.catalyst.plans.physical.KeyGroupedPartitioning.

    partition_values may contain duplicate keys when partial clustering is
    active (the same Iceberg partition is split across several Spark tasks).

    spark_mode:
      "buggy"   — Spark 3.5.0–3.5.8 / 4.0.2 (SPARK-54378). The
                  isPartiallyClustered constructor arg does not exist, so
                  HashPartitioningLike.satisfies0 matches ClusteredDistribution
                  and EnsureRequirements skips Exchange before DISTINCT.
      "patched" — Spark 3.5.9 / 4.0.3 / 4.1.2 (SPARK-55848). ClusteredDistribution
                  is checked FIRST and returns false when is_partially_clustered,
                  so EnsureRequirements inserts Exchange(hashpartitioning(keys)).
    """
    partition_values: list[Any] = field(default_factory=list)
    is_partially_clustered: bool = False
    spark_mode: str = "patched"  # "buggy" | "patched"

    def satisfies0(self, required: Distribution) -> bool:
        if self.spark_mode == "buggy":
            # Missing marker. super().satisfies0 (HashPartitioningLike) matches
            # ClusteredDistribution on expressions alone and returns True,
            # short-circuiting any later isPartiallyClustered guard.
            return super().satisfies0(required)

        # SPARK-55848: check ClusteredDistribution BEFORE super.satisfies0().
        # HashPartitioningLike.satisfies0 also matches ClusteredDistribution
        # and would return true based on expression matching alone.
        if isinstance(required, ClusteredDistribution):
            if self.is_partially_clustered:
                return False
            return self._clustered_keys_match(required)
        return super().satisfies0(required)


@dataclass
class EnsureResult:
    partitioning: Partitioning
    inserted_exchange: bool
    exchange_expr: Optional[str]


def ensure_requirements(
    child: Partitioning,
    required: Distribution,
    num_shuffle: int = NUM_SHUFFLE_PARTITIONS,
) -> EnsureResult:
    """org.apache.spark.sql.execution.exchange.EnsureRequirements.

    If the child's output partitioning already satisfies the required
    distribution, skip the shuffle. Otherwise insert
    Exchange(hashpartitioning(keys, num_shuffle)).
    """
    if child.satisfies(required):
        return EnsureResult(child, False, None)
    if isinstance(required, (ClusteredDistribution, HashClusteredDistribution)):
        keys = required.clustering
        exch = HashPartitioning(keys, num_shuffle)
        expr = f"Exchange hashpartitioning({', '.join(keys)}, {num_shuffle})"
        return EnsureResult(exch, True, expr)
    return EnsureResult(child, False, None)


# ---------------------------------------------------------------------------
# Iceberg-style files, SPJ task assignment, per-task HashAggregate
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IcebergFile:
    """One Iceberg data file: identity-partitioned by join key, 2 buckets."""
    table: str
    key: int
    bucket: int
    file_id: int
    rows: tuple[dict, ...]


@dataclass
class SparkTask:
    task_id: int
    partition_key: int
    left_rows: list[dict]
    right_rows: list[dict]
    joined: list[dict] = field(default_factory=list)


def bucket_of(order_id: int) -> int:
    return int(order_id) % N_BUCKETS


def even_pack(items: Sequence[Any], n_groups: int) -> list[list[Any]]:
    """Pack n files into n_groups tasks (20 files → 6 tasks = [4,4,3,3,3,3])."""
    n = len(items)
    n_groups = max(1, min(n_groups, n))
    base, extra = divmod(n, n_groups)
    out, i = [], 0
    for g in range(n_groups):
        take = base + (1 if g < extra else 0)
        out.append(list(items[i:i + take]))
        i += take
    return out


def build_iceberg_tables() -> tuple[list[IcebergFile], list[IcebergFile], pd.DataFrame, pd.DataFrame]:
    """Two Iceberg-style tables partitioned by order_id (2 buckets).

    Cold keys: one file each. Hot order_id=123: 20 item files (talk setup).
    """
    orders_rows = []
    items_rows = []
    order_files: list[IcebergFile] = []
    item_files: list[IcebergFile] = []
    fid = 0
    for oid in range(1, N_ORDERS + 1):
        bkt = bucket_of(oid)
        o_row = {"order_id": oid, "customer_id": 1000 + oid, "bucket": bkt}
        orders_rows.append(o_row)
        order_files.append(IcebergFile("orders", oid, bkt, fid, (o_row,)))
        fid += 1
        n_files = N_HOT_FILES if oid == HOT_ORDER_ID else 1
        n_items = ITEMS_PER_HOT_FILE if oid == HOT_ORDER_ID else ITEMS_PER_COLD
        if oid == HOT_ORDER_ID:
            for f in range(n_files):
                chunk = []
                for j in range(n_items):
                    row = {
                        "order_id": oid,
                        "item_id": f * n_items + j + 1,
                        "amount": 10.0 + f + j / 10.0,
                        "bucket": bkt,
                    }
                    items_rows.append(row)
                    chunk.append(row)
                item_files.append(IcebergFile("order_items", oid, bkt, fid, tuple(chunk)))
                fid += 1
        else:
            chunk = []
            for j in range(n_items):
                row = {
                    "order_id": oid,
                    "item_id": j + 1,
                    "amount": 5.0 + j,
                    "bucket": bkt,
                }
                items_rows.append(row)
                chunk.append(row)
            item_files.append(IcebergFile("order_items", oid, bkt, fid, tuple(chunk)))
            fid += 1
    return (
        order_files,
        item_files,
        pd.DataFrame(orders_rows),
        pd.DataFrame(items_rows),
    )


def group_files_by_key(files: Iterable[IcebergFile]) -> dict[int, list[IcebergFile]]:
    grouped: dict[int, list[IcebergFile]] = {}
    for f in files:
        grouped.setdefault(f.key, []).append(f)
    return grouped


def plan_partially_clustered_spj(
    left_files: list[IcebergFile],
    right_files: list[IcebergFile],
    join_key: str,
    spark_mode: str,
    partially_clustered: bool,
    spj_enabled: bool,
    hot_key: int = HOT_ORDER_ID,
    hot_tasks: int = N_HOT_TASKS,
) -> tuple[list[SparkTask], KeyGroupedPartitioning, dict]:
    """Plan a storage-partitioned join with SPARK-42038 partial clustering.

    The side with more files for a key is partially clustered (split across
    tasks); the other side is fully clustered and *replicated* to each split
    (talk: "each cart gets a copy of the matching aisle").
    """
    left_g = group_files_by_key(left_files)
    right_g = group_files_by_key(right_files)
    keys = sorted(set(left_g) & set(right_g))

    tasks: list[SparkTask] = []
    partition_values: list[int] = []
    n_split_keys = 0
    max_splits = 1
    tid = 0

    if not spj_enabled:
        # Shuffle join: hash-partition both sides, one task per key (co-located).
        for k in keys:
            lrows = [r for f in left_g[k] for r in f.rows]
            rrows = [r for f in right_g[k] for r in f.rows]
            tasks.append(SparkTask(tid, k, lrows, rrows))
            partition_values.append(k)
            tid += 1
        part = KeyGroupedPartitioning(
            expressions=(join_key,),
            num_partitions=len(tasks),
            partition_values=partition_values,
            is_partially_clustered=False,
            spark_mode=spark_mode,
        )
        meta = {
            "spj_enabled": False,
            "partially_clustered": False,
            "n_tasks": len(tasks),
            "n_split_keys": 0,
            "max_splits": 1,
            "join_skipped_shuffle": False,
        }
        return tasks, part, meta

    for k in keys:
        lf, rf = left_g[k], right_g[k]
        # SPARK-42038: pick the side with more files as the PC (skewed) side.
        if partially_clustered and max(len(lf), len(rf)) > 1:
            n_files = max(len(lf), len(rf))
            n_splits = hot_tasks if (k == hot_key and n_files >= hot_tasks) else n_files
            n_splits = max(1, min(n_splits, n_files))
            if len(lf) >= len(rf):
                packs = even_pack(lf, n_splits)
                replicate = rf
                left_is_pc = True
            else:
                packs = even_pack(rf, n_splits)
                replicate = lf
                left_is_pc = False
            n_split_keys += 1
            max_splits = max(max_splits, n_splits)
            for pack in packs:
                if left_is_pc:
                    lrows = [r for f in pack for r in f.rows]
                    rrows = [r for f in replicate for r in f.rows]
                else:
                    lrows = [r for f in replicate for r in f.rows]
                    rrows = [r for f in pack for r in f.rows]
                tasks.append(SparkTask(tid, k, lrows, rrows))
                partition_values.append(k)
                tid += 1
        else:
            lrows = [r for f in lf for r in f.rows]
            rrows = [r for f in rf for r in f.rows]
            tasks.append(SparkTask(tid, k, lrows, rrows))
            partition_values.append(k)
            tid += 1

    any_pc = partially_clustered and n_split_keys > 0
    part = KeyGroupedPartitioning(
        expressions=(join_key,),
        num_partitions=len(tasks),
        partition_values=partition_values,
        is_partially_clustered=any_pc if spark_mode == "patched" else False,
        spark_mode=spark_mode,
    )
    meta = {
        "spj_enabled": True,
        "partially_clustered": any_pc,
        "n_tasks": len(tasks),
        "n_split_keys": n_split_keys,
        "max_splits": max_splits,
        "join_skipped_shuffle": True,
        "hot_key_task_ids": [t.task_id for t in tasks if t.partition_key == hot_key],
        "n_hot_tasks": sum(1 for t in tasks if t.partition_key == hot_key),
        "duplicate_keys_in_partition_values": len(partition_values) - len(set(partition_values)),
    }
    return tasks, part, meta


def execute_inner_join(tasks: list[SparkTask], join_key: str) -> list[SparkTask]:
    """Per-task nested-loop inner join (both sides already co-located / replicated)."""
    for t in tasks:
        joined = []
        for l in t.left_rows:
            for r in t.right_rows:
                if l[join_key] == r[join_key]:
                    row = dict(l)
                    for k, v in r.items():
                        if k not in row:
                            row[k] = v
                    joined.append(row)
        t.joined = joined
    return tasks


def hash_aggregate_distinct(
    tasks: list[SparkTask],
    key: str,
    insert_exchange: bool,
) -> list[Any]:
    """HashAggregate DISTINCT. Partial-per-task, then optional Exchange."""
    partial: list[Any] = []
    for t in tasks:
        seen = set()
        for row in t.joined:
            seen.add(row[key])
        partial.extend(sorted(seen))
    if insert_exchange:
        return sorted(set(partial))
    return partial  # buggy path: hot key survives once per split task


def hash_aggregate_groupby(
    tasks: list[SparkTask],
    key: str,
    insert_exchange: bool,
) -> list[dict]:
    """HashAggregate GROUP BY key → COUNT(*), SUM(amount)."""
    partials: list[dict] = []
    for t in tasks:
        buckets: dict[Any, list[float]] = {}
        for row in t.joined:
            k = row[key]
            rec = buckets.setdefault(k, [0.0, 0.0])  # sum, count
            rec[0] += float(row.get("amount", 0.0))
            rec[1] += 1.0
        for k, (s, c) in buckets.items():
            partials.append({"order_id": k, "sum_amount": s, "count": c, "task_id": t.task_id})
    if not insert_exchange:
        return partials
    merged: dict[Any, list[float]] = {}
    for p in partials:
        rec = merged.setdefault(p["order_id"], [0.0, 0.0])
        rec[0] += p["sum_amount"]
        rec[1] += p["count"]
    return [{"order_id": k, "sum_amount": s, "count": c} for k, (s, c) in sorted(merged.items())]


def explain_plan(join_meta: dict, ensure: EnsureResult, op: str) -> str:
    lines = [f"{op}"]
    if ensure.inserted_exchange:
        lines.append(f"+- {ensure.exchange_expr}")
        indent = "   "
    else:
        indent = ""
    spj = "StoragePartitionedJoin(order_id)" if join_meta["spj_enabled"] else "ShuffledHashJoin(order_id)"
    lines.append(f"{indent}+- {spj}")
    pc = ", partially clustered" if join_meta.get("partially_clustered") else ""
    lines.append(f"{indent}   :- BatchScan(orders, KeyGroupedPartitioning{pc})")
    lines.append(f"{indent}   +- BatchScan(order_items, KeyGroupedPartitioning{pc})")
    return "\n".join(lines)


def duckdb_oracle(orders: pd.DataFrame, items: pd.DataFrame) -> dict:
    con = duckdb.connect()
    con.register("orders", orders)
    con.register("order_items", items)
    distinct_n = int(con.execute(
        "SELECT COUNT(DISTINCT o.order_id) "
        "FROM orders o JOIN order_items i ON o.order_id = i.order_id"
    ).fetchone()[0])
    join_n = int(con.execute(
        "SELECT COUNT(*) FROM orders o JOIN order_items i ON o.order_id = i.order_id"
    ).fetchone()[0])
    grp = con.execute(
        "SELECT o.order_id, COUNT(*) AS n, SUM(i.amount) AS s "
        "FROM orders o JOIN order_items i ON o.order_id = i.order_id "
        "GROUP BY o.order_id ORDER BY o.order_id"
    ).fetchdf()
    con.close()
    return {"distinct": distinct_n, "join_rows": join_n, "n_groups": int(len(grp)), "groups": grp}


def run_mode(
    order_files, item_files, orders_df, items_df,
    spark_mode: str, spj_enabled: bool, partially_clustered: bool,
) -> dict:
    tasks, part, meta = plan_partially_clustered_spj(
        order_files, item_files, "order_id",
        spark_mode=spark_mode,
        partially_clustered=partially_clustered,
        spj_enabled=spj_enabled,
    )
    execute_inner_join(tasks, "order_id")
    join_rows = sum(len(t.joined) for t in tasks)

    required = ClusteredDistribution(("order_id",), require_all_cluster_keys=True)
    ens_distinct = ensure_requirements(part, required)
    ens_groupby = ensure_requirements(part, required)
    # Join itself: HashClusteredDistribution is satisfied by aligned KeyGrouped
    ens_join = ensure_requirements(part, UnspecifiedDistribution())

    distinct_keys = hash_aggregate_distinct(tasks, "order_id", ens_distinct.inserted_exchange)
    groups = hash_aggregate_groupby(tasks, "order_id", ens_groupby.inserted_exchange)

    hot_group_rows = [g for g in groups if g["order_id"] == HOT_ORDER_ID]
    return {
        "spark_mode": spark_mode,
        "spj_enabled": spj_enabled,
        "partially_clustered_config": partially_clustered,
        "is_partially_clustered_flag": part.is_partially_clustered,
        "flag_present_on_join_output": spark_mode == "patched" and part.is_partially_clustered,
        "satisfies_clustered_distribution": part.satisfies(required),
        "exchange_before_distinct": ens_distinct.inserted_exchange,
        "exchange_before_groupby": ens_groupby.inserted_exchange,
        "exchange_for_plain_join": ens_join.inserted_exchange,
        "exchange_expr": ens_distinct.exchange_expr,
        "distinct_count": len(distinct_keys),
        "distinct_multiset_size": len(distinct_keys),
        "n_unique_after_python_set": len(set(distinct_keys)),
        "join_rows": join_rows,
        "n_group_rows": len(groups),
        "hot_key_group_rows": len(hot_group_rows),
        "hot_key_fragment_counts": [g["count"] for g in hot_group_rows],
        "hot_key_fragment_sums": [round(g["sum_amount"], 4) for g in hot_group_rows],
        "n_tasks": meta["n_tasks"],
        "n_hot_tasks": meta.get("n_hot_tasks", 1),
        "join_skipped_shuffle": meta["join_skipped_shuffle"],
        "plan_distinct": explain_plan(meta, ens_distinct, "HashAggregate DISTINCT order_id"),
        "plan_plain_join": explain_plan(meta, ens_join, "Project (plain SPJ, no dedup)"),
        "error": None,
        "warning": None,
        "job_succeeded": True,
    }


def main() -> None:
    order_files, item_files, orders_df, items_df = build_iceberg_tables()
    oracle = duckdb_oracle(orders_df, items_df)

    buggy = run_mode(order_files, item_files, orders_df, items_df,
                     spark_mode="buggy", spj_enabled=True, partially_clustered=True)
    patched = run_mode(order_files, item_files, orders_df, items_df,
                       spark_mode="patched", spj_enabled=True, partially_clustered=True)
    spj_off = run_mode(order_files, item_files, orders_df, items_df,
                       spark_mode="buggy", spj_enabled=False, partially_clustered=False)
    # Partial clustering OFF: fully clustered SPJ, one task per key, DISTINCT correct
    spj_full = run_mode(order_files, item_files, orders_df, items_df,
                        spark_mode="buggy", spj_enabled=True, partially_clustered=False)

    # --- golden assertions (results, not "the job finished") ---
    assert oracle["distinct"] == GOLDEN_DISTINCT, oracle
    assert oracle["n_groups"] == GOLDEN_DISTINCT
    assert buggy["distinct_count"] == BUGGY_DISTINCT, buggy["distinct_count"]
    assert patched["distinct_count"] == GOLDEN_DISTINCT, patched["distinct_count"]
    assert spj_off["distinct_count"] == GOLDEN_DISTINCT
    assert spj_full["distinct_count"] == GOLDEN_DISTINCT
    assert buggy["n_hot_tasks"] == N_HOT_TASKS
    assert buggy["exchange_before_distinct"] is False
    assert patched["exchange_before_distinct"] is True
    assert patched["is_partially_clustered_flag"] is True
    assert buggy["is_partially_clustered_flag"] is False
    assert buggy["satisfies_clustered_distribution"] is True
    assert patched["satisfies_clustered_distribution"] is False
    assert buggy["error"] is None and buggy["warning"] is None and buggy["job_succeeded"]
    # Plain SPJ without downstream dedup: both modes skip Exchange, join rows match oracle
    assert buggy["exchange_for_plain_join"] is False
    assert patched["exchange_for_plain_join"] is False
    assert buggy["join_rows"] == oracle["join_rows"] == patched["join_rows"]
    assert patched["n_group_rows"] == GOLDEN_DISTINCT
    assert buggy["n_group_rows"] == BUGGY_DISTINCT
    assert buggy["hot_key_group_rows"] == N_HOT_TASKS
    assert patched["hot_key_group_rows"] == 1
    # Optimization ON vs OFF: totals disagree → the optimization is lying
    assert buggy["distinct_count"] != spj_off["distinct_count"]
    assert patched["distinct_count"] == spj_off["distinct_count"] == oracle["distinct"]

    hot_files = [f for f in item_files if f.key == HOT_ORDER_ID]
    assert len(hot_files) == N_HOT_FILES

    summary = {
        "talk": "Naveen Kumar Puppala - Silent Wrong Results - A Spark Join Correctness Bug - PyData Global 2026",
        "video": "https://www.youtube.com/watch?v=bJZQSErRRio",
        "jira": {
            "original_report": "SPARK-54378",
            "fix": "SPARK-55848",
            "partial_clustering": "SPARK-42038",
            "pre_join_fix": "SPARK-53074",
            "nvidia_rapids": "P0 (cudf-spark #15329)",
            "stackable": "shipped the patch in release notes",
        },
        "versions": {
            "affected": ["3.5.0-3.5.8", "4.0.2"],
            "affected_also_jira": ["3.4.4", "4.1.1"],
            "fixed": ["3.5.9", "4.0.3", "4.1.2", "master/4.2.0"],
        },
        "configs": {
            "spark.sql.autoBroadcastJoinThreshold": "-1",
            "spark.sql.sources.v2.bucketing.partiallyClusteredDistribution.enabled": True,
        },
        "toy": {
            "n_distinct_order_ids": N_ORDERS,
            "n_buckets": N_BUCKETS,
            "hot_order_id": HOT_ORDER_ID,
            "n_files_hot": N_HOT_FILES,
            "n_tasks_hot": N_HOT_TASKS,
            "expected_distinct": GOLDEN_DISTINCT,
            "buggy_spj_distinct": buggy["distinct_count"],
            "patched_spj_distinct": patched["distinct_count"],
            "spj_off_distinct": spj_off["distinct_count"],
            "duckdb_oracle_distinct": oracle["distinct"],
            "phantom_duplicates": buggy["distinct_count"] - GOLDEN_DISTINCT,
            "error": None,
            "warning": None,
            "job_succeeded": True,
        },
        "planner": {
            "buggy": {
                "spark_mode": "3.5.0-3.5.8 / 4.0.2 SPARK-54378",
                "isPartiallyClustered_on_join_output": buggy["is_partially_clustered_flag"],
                "satisfies_ClusteredDistribution": buggy["satisfies_clustered_distribution"],
                "exchange_before_distinct": buggy["exchange_before_distinct"],
                "plan": buggy["plan_distinct"],
            },
            "patched": {
                "spark_mode": "3.5.9 / 4.0.3 / 4.1.2 SPARK-55848",
                "isPartiallyClustered_on_join_output": patched["is_partially_clustered_flag"],
                "satisfies_ClusteredDistribution": patched["satisfies_clustered_distribution"],
                "exchange_before_distinct": patched["exchange_before_distinct"],
                "exchange_expr": patched["exchange_expr"],
                "plan": patched["plan_distinct"],
            },
            "plain_spj_no_dedup": {
                "exchange_for_join_buggy": buggy["exchange_for_plain_join"],
                "exchange_for_join_patched": patched["exchange_for_plain_join"],
                "join_rows_buggy": buggy["join_rows"],
                "join_rows_patched": patched["join_rows"],
                "join_rows_duckdb": oracle["join_rows"],
                "match": buggy["join_rows"] == patched["join_rows"] == oracle["join_rows"],
                "note": "Plain SPJ without downstream dedup still skips Exchange after SPARK-55848.",
            },
        },
        "groupby": {
            "buggy_n_group_rows": buggy["n_group_rows"],
            "patched_n_group_rows": patched["n_group_rows"],
            "oracle_n_group_rows": oracle["n_groups"],
            "buggy_hot_key_fragments": buggy["hot_key_group_rows"],
            "patched_hot_key_fragments": patched["hot_key_group_rows"],
            "buggy_hot_fragment_counts": buggy["hot_key_fragment_counts"],
        },
        "differential": {
            "optimization_on_vs_off_disagree": buggy["distinct_count"] != spj_off["distinct_count"],
            "golden_assertion": "assert distinct == 500, never assert job.succeeded",
            "version_bisect_flip": "count moves 500 -> 505 with no user code change on 3.5.0-3.5.8 / 4.0.2",
            "laptop_scale_hides_bug": "if the hot key does not split, DISTINCT is accidentally correct",
        },
        "assertions_passed": True,
        "pyspark_reproducer_path": str(ART / "pyspark_4.0.2_vs_4.0.3_reproducer.py"),
    }
    (ART / "level1_summary.json").write_text(json.dumps(summary, indent=2))
    (ART / "pyspark_4.0.2_vs_4.0.3_reproducer.py").write_text(PYSPARK_REPRO)

    tbl = pd.DataFrame(
        [
            ["DuckDB oracle", oracle["distinct"], "—", "—", 0, True],
            ["SPJ OFF (shuffle join)", spj_off["distinct_count"], "join shuffle", False, 0, True],
            ["SPJ fully clustered (PC off)", spj_full["distinct_count"], "SKIP", False, 0, True],
            ["Buggy SPJ 4.0.2 / 3.5.0-3.5.8", buggy["distinct_count"], "SKIP", False,
             buggy["distinct_count"] - GOLDEN_DISTINCT, True],
            ["Patched SPJ 4.0.3 SPARK-55848", patched["distinct_count"], "INSERT Exchange", True, 0, True],
        ],
        columns=["mode", "distinct_order_id", "exchange_before_DISTINCT",
                 "isPartiallyClustered", "phantom_rows", "job_succeeded"],
    )
    print("\n=== Level 1: SPARK-54378 silent wrong DISTINCT after Storage-Partitioned Join ===")
    print(tbl.to_string(index=False))
    print(f"\nHot order_id={HOT_ORDER_ID}: {N_HOT_FILES} Iceberg files packed into "
          f"{N_HOT_TASKS} tasks. Buggy HashAggregate emits the key {N_HOT_TASKS} times "
          f"(+{PHANTOM} phantom). error={buggy['error']!r} warning={buggy['warning']!r}.")
    print("\n--- Buggy plan (Spark 4.0.2) ---")
    print(buggy["plan_distinct"])
    print("\n--- Patched plan (Spark 4.0.3 / SPARK-55848) ---")
    print(patched["plan_distinct"])
    print("\n--- Plain SPJ, no DISTINCT (Exchange still skipped after the fix) ---")
    print(patched["plan_plain_join"])
    print(f"    join rows: buggy={buggy['join_rows']} patched={patched['join_rows']} "
          f"duckdb={oracle['join_rows']}")
    print("\n--- Verbatim PySpark 4.0.2 vs 4.0.3 reproducer ---")
    print(PYSPARK_REPRO)
    print(f"\nWrote {ART / 'level1_summary.json'}")
    print(f"Wrote {ART / 'pyspark_4.0.2_vs_4.0.3_reproducer.py'}")


if __name__ == "__main__":
    main()
