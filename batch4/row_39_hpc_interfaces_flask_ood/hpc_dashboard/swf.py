"""Standard Workload Format (SWF) parser for Parallel Workloads Archive traces.

Used as a local stand-in for a live `sacct` / Slurm daemon. Completed
jobs never change, so the parsed table is cached forever.
"""
from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any, Iterable

import polars as pl

SWF_COLUMNS = [
    "job_id",
    "submit_time",
    "wait_time",
    "run_time",
    "n_procs",
    "avg_cpu",
    "used_mem",
    "req_procs",
    "req_time",
    "req_mem",
    "status",
    "user_id",
    "group_id",
    "exec_id",
    "queue_id",
    "partition_id",
    "preceding_job",
    "think_time",
]

# SWF status codes (Feitelson / Parallel Workloads Archive).
STATUS_LABEL = {
    0: "failed",
    1: "completed",
    2: "partial",
    3: "cancelled",
    4: "not_started",
    5: "failed_to_start",
}

# SDSC-SP2-1998-4.2-cln.swf header Queue: lines.
QUEUE_LABEL = {
    0: "interactive",
    1: "express",
    2: "high",
    3: "normal",
    4: "low",
    5: "standby",
    6: "No_Class",
}


def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("rt", encoding="utf-8", errors="replace")


def parse_swf(path: Path | str) -> pl.DataFrame:
    path = Path(path)
    rows: list[tuple[int, ...]] = []
    with _open_text(path) as fh:
        for line in fh:
            if not line or line[0] == ";" or line.isspace():
                continue
            p = line.split()
            if len(p) < 18:
                continue
            rec = []
            for i in range(18):
                tok = p[i]
                if i == 5:
                    rec.append(float(tok))
                else:
                    rec.append(int(float(tok)))
            rows.append(tuple(rec))
    if not rows:
        schema = {c: (pl.Float64 if c == "avg_cpu" else pl.Int64) for c in SWF_COLUMNS}
        return pl.DataFrame(schema=schema)
    schema = {c: (pl.Float64 if c == "avg_cpu" else pl.Int64) for c in SWF_COLUMNS}
    df = pl.DataFrame(rows, schema=schema, orient="row")
    return df.with_columns(
        pl.col("status").replace_strict(STATUS_LABEL, default="unknown").alias("status_label"),
        pl.col("queue_id").replace_strict(QUEUE_LABEL, default="unknown").alias("queue"),
    )


def summarize_jobs(df: pl.DataFrame, *, top_users: int = 8) -> dict[str, Any]:
    n = df.height
    completed = df.filter(pl.col("status") == 1)
    n_completed = completed.height
    n_users = int(df["user_id"].n_unique())
    n_queues = int(df["queue_id"].n_unique())

    def _stats(s: pl.Series) -> dict[str, float]:
        if s.len() == 0:
            return {"n": 0, "mean": None, "median": None, "p90": None, "p99": None, "max": None}
        return {
            "n": int(s.len()),
            "mean": float(s.mean()),
            "median": float(s.median()),
            "p90": float(s.quantile(0.90)),
            "p99": float(s.quantile(0.99)),
            "max": float(s.max()),
        }

    wait_all = _stats(df["wait_time"])
    run_all = _stats(df["run_time"])
    wait_c = _stats(completed["wait_time"]) if n_completed else wait_all
    run_c = _stats(completed["run_time"]) if n_completed else run_all

    by_queue: list[dict[str, Any]] = []
    for row in (
        df.group_by(["queue_id", "queue"])
        .agg(
            pl.len().alias("n_jobs"),
            (pl.col("status") == 1).sum().alias("n_completed"),
            pl.col("wait_time").median().alias("median_wait_s"),
            pl.col("wait_time").quantile(0.90).alias("p90_wait_s"),
            pl.col("run_time").median().alias("median_run_s"),
            pl.col("run_time").quantile(0.90).alias("p90_run_s"),
            pl.col("n_procs").median().alias("median_n_procs"),
        )
        .sort("queue_id")
        .iter_rows(named=True)
    ):
        by_queue.append(
            {
                "queue_id": int(row["queue_id"]),
                "queue": str(row["queue"]),
                "n_jobs": int(row["n_jobs"]),
                "n_completed": int(row["n_completed"]),
                "median_wait_s": float(row["median_wait_s"]) if row["median_wait_s"] is not None else None,
                "p90_wait_s": float(row["p90_wait_s"]) if row["p90_wait_s"] is not None else None,
                "median_run_s": float(row["median_run_s"]) if row["median_run_s"] is not None else None,
                "p90_run_s": float(row["p90_run_s"]) if row["p90_run_s"] is not None else None,
                "median_n_procs": float(row["median_n_procs"]) if row["median_n_procs"] is not None else None,
            }
        )

    by_status = {
        str(k): int(v)
        for k, v in df.group_by("status_label").agg(pl.len().alias("n")).iter_rows()
    }

    # CPU efficiency from SWF: avg_cpu is average CPU seconds per allocated
    # processor. efficiency ≈ avg_cpu / run_time when both are positive.
    eff_src = completed.filter((pl.col("avg_cpu") > 0) & (pl.col("run_time") > 0))
    if eff_src.height:
        eff = (eff_src["avg_cpu"] / eff_src["run_time"]).clip(0.0, 2.0)
        efficiency = {
            "n_with_cpu": int(eff_src.height),
            "median": float(eff.median()),
            "mean": float(eff.mean()),
            "p10": float(eff.quantile(0.10)),
            "p90": float(eff.quantile(0.90)),
        }
    else:
        efficiency = {"n_with_cpu": 0, "median": None, "mean": None, "p10": None, "p90": None}

    top = (
        df.group_by("user_id")
        .agg(
            pl.len().alias("n_jobs"),
            pl.col("wait_time").median().alias("median_wait_s"),
            pl.col("run_time").median().alias("median_run_s"),
            pl.col("n_procs").max().alias("max_n_procs"),
        )
        .sort("n_jobs", descending=True)
        .head(top_users)
    )
    top_users_list = [
        {
            "user_id": int(r["user_id"]),
            "n_jobs": int(r["n_jobs"]),
            "median_wait_s": float(r["median_wait_s"]),
            "median_run_s": float(r["median_run_s"]),
            "max_n_procs": int(r["max_n_procs"]),
        }
        for r in top.iter_rows(named=True)
    ]

    return {
        "n_jobs": int(n),
        "n_completed": int(n_completed),
        "n_other_status": int(n - n_completed),
        "n_users": n_users,
        "n_queues": n_queues,
        "wait_s": wait_all,
        "run_s": run_all,
        "completed_wait_s": wait_c,
        "completed_run_s": run_c,
        "by_queue": by_queue,
        "by_status": by_status,
        "efficiency": efficiency,
        "top_users": top_users_list,
        "max_n_procs": int(df["n_procs"].max()) if n else 0,
        "median_n_procs": float(df["n_procs"].median()) if n else None,
    }


def jobs_to_preview(df: pl.DataFrame, n: int = 25) -> list[dict[str, Any]]:
    take = df.select(
        "job_id",
        "user_id",
        "queue",
        "status_label",
        "wait_time",
        "run_time",
        "n_procs",
        "req_time",
        "avg_cpu",
    ).head(n)
    return take.to_dicts()


def filter_jobs(
    df: pl.DataFrame,
    *,
    user_id: int | None = None,
    queue: str | None = None,
    status: str | None = None,
) -> pl.DataFrame:
    out = df
    if user_id is not None:
        out = out.filter(pl.col("user_id") == int(user_id))
    if queue:
        out = out.filter(pl.col("queue") == queue)
    if status:
        out = out.filter(pl.col("status_label") == status)
    return out
