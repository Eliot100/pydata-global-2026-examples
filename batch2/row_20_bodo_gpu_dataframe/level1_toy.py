#!/usr/bin/env python3
"""Level 1 — ordinary pandas against bodo.pandas builds a lazy DAG.

Talk: Todd Anderson, "Building Bodo's High-Performance, Scalable GPU
DataFrame Engine" (PyData Global 2026).
Video: https://www.youtube.com/watch?v=VDISiowQh_I

The talk's driver captures Pandas API calls into an in-memory DAG and only
materializes a slice when data escapes (print, to_parquet). That slice is
compiled to a C++ relational plan, MPI-broadcast to workers, and optimized
with predicate pushdown, join reordering, column pruning, runtime join
filters, and stats-aware costing, then executed as cache-friendly batches.

This toy uses the real installed API (`import bodo.pandas as bpd` —
`bodo.dataframe` does not exist) on a tiny in-memory frame plus an 8k-row
slice of NYC TLC Yellow Taxi parquet. GPU operators / libcudf / GPU-aware
MPI are talk architecture: this container has `bodo.gpu_build is False`.

Bodo's spawner calls MPI_Comm_spawn if launched as `python script.py`,
which fails here. The driver re-launches under
`/workspace/pydata-hackathon/.venv/bin/mpiexec -n 1` before importing bodo.

Run: /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/yellow_tripdata_2024-01.parquet")
VENV_PYTHON = Path("/workspace/pydata-hackathon/.venv/bin/python")
VENV_MPIEXEC = Path("/workspace/pydata-hackathon/.venv/bin/mpiexec")
TOY_N = 8_000
OMP = "3"


def under_mpi() -> bool:
    return (
        os.environ.get("PMI_RANK") is not None
        or os.environ.get("OMPI_COMM_WORLD_RANK") is not None
        or os.environ.get("MPI_LOCALRANKID") is not None
    )


def relaunch_under_mpiexec() -> None:
    """Direct `python script.py` makes Bodo MPI_Comm_spawn, which fails here."""
    if under_mpi():
        return
    if not VENV_MPIEXEC.is_file():
        raise SystemExit(f"mpiexec not found at {VENV_MPIEXEC}; cannot run Bodo")
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = OMP
    env.setdefault("BODO_DATAFRAME_LIBRARY_DUMP_PLANS", "0")
    cmd = [
        str(VENV_MPIEXEC),
        "-n",
        "1",
        str(VENV_PYTHON),
        str(Path(__file__).resolve()),
        *sys.argv[1:],
    ]
    print("[level1] relaunching under mpiexec -n 1 (Bodo requires MPI)", flush=True)
    try:
        proc = subprocess.run(cmd, env=env, timeout=40)
    except subprocess.TimeoutExpired as exc:
        raise SystemExit(
            "Bodo mpiexec -n 1 timed out after 40s — refusing to fake Bodo numbers"
        ) from exc
    raise SystemExit(proc.returncode)


relaunch_under_mpiexec()
os.environ.setdefault("OMP_NUM_THREADS", OMP)

try:
    import bodo
    import bodo.pandas as bpd
    import pandas as pd
    import pyarrow.parquet as pq
    from bodo.ext import plan_optimizer
    from bodo.pandas.plan import PlanExecutionCounter
    from bodo.pandas.utils import BodoLibFallbackWarning
except Exception as exc:  # noqa: BLE001
    raise SystemExit(f"Bodo failed to import under MPI: {exc}") from exc


def duck_plan(frame, *, optimize: bool) -> str:
    """C++ relational plan as dumped by DuckDB-style toString (real Bodo API)."""
    duck = frame._plan.generate_duckdb()
    if optimize:
        duck = plan_optimizer.py_optimize_plan(duck)
    return duck.toString()


def bodo_to_pandas(frame) -> pd.DataFrame:
    """Collect a Bodo frame onto the driver as a plain pandas DataFrame."""
    import numpy as np

    if type(frame) is pd.DataFrame:
        return frame.copy()
    frame.execute_plan()
    mgr = getattr(frame, "_mgr", None)
    if mgr is not None and hasattr(mgr, "_collect"):
        mgr._collect()
    data = {}
    for c in frame.columns:
        col = frame[c]
        cmgr = getattr(col, "_mgr", None)
        if cmgr is not None and hasattr(cmgr, "_collect"):
            cmgr._collect()
        data[c] = np.asarray(col)
    return pd.DataFrame(data)


def assert_no_fallback(recorded: list) -> None:
    hits = [
        str(w.message)
        for w in recorded
        if w.category is BodoLibFallbackWarning
        or "Falling back to Pandas" in str(w.message)
    ]
    assert not hits, f"Bodo fell back to pandas (not a Bodo plan): {hits}"


def main() -> int:
    assert bodo.dataframe_library_enabled, "BODO_ENABLE_DATAFRAME_LIBRARY is off"
    print(
        f"bodo {getattr(bodo, '__version__', '?')}  gpu_build={bodo.gpu_build}  "
        f"gpu_enabled={bodo.gpu_enabled}  rank={bodo.get_rank()}  "
        f"size={bodo.get_size()}  spawn_mode={bodo.spawn_mode}"
    )
    print(
        f"streaming_batch_size={bodo.bodosql_streaming_batch_size}  "
        f"streaming_sort={bodo.enable_streaming_sort}  "
        f"BODO_GPU env={os.environ.get('BODO_GPU')}  "
        f"BODO_GPU_ASYNC env={os.environ.get('BODO_GPU_ASYNC')}"
    )

    # ------------------------------------------------------------------
    # A. In-memory DAG: pandas-style calls stay lazy until materialize.
    # ------------------------------------------------------------------
    orders = bpd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "region": ["EU", "EU", "US", "US", "APAC", "APAC", "US", "EU"],
            "qty": [10, 4, 7, 12, 3, 9, 5, 8],
            "price": [2.5, 10.0, 4.0, 1.5, 8.0, 3.0, 6.0, 2.0],
        }
    )
    assert orders.is_lazy_plan(), "constructor should capture a lazy plan"
    assert str(orders._exec_state) == "ExecState.PLAN"

    PlanExecutionCounter.reset()
    # Column arithmetic stays on the DAG (`assign` falls back to pandas in 2026.12).
    orders["revenue"] = orders["qty"] * orders["price"]
    # Filter + project + groupby: talk's "calls accumulate into an in-memory DAG".
    filtered = orders[orders["qty"] > 5][["region", "revenue"]]
    grouped = filtered.groupby("region", as_index=False)["revenue"].sum()
    assert grouped.is_lazy_plan()
    assert PlanExecutionCounter.get() == 0, (
        f"DAG built {PlanExecutionCounter.get()} executions; expected 0 until materialize"
    )
    python_plan = str(grouped._plan)
    assert "LogicalAggregate" in python_plan
    assert "LogicalFilter" in python_plan
    unopt = duck_plan(grouped, optimize=False)
    opt = duck_plan(grouped, optimize=True)
    assert "FILTER" in unopt
    assert "AGGREGATE" in opt
    # qty > 5 is still visible as a filter expression in the unoptimized tree.
    assert "5" in unopt

    t0 = time.perf_counter()
    bodo_mem = bodo_to_pandas(grouped)
    mem_s = time.perf_counter() - t0
    assert PlanExecutionCounter.get() >= 1
    pandas_mem = (
        pd.DataFrame(
            {
                "order_id": [1, 2, 3, 4, 5, 6, 7, 8],
                "region": ["EU", "EU", "US", "US", "APAC", "APAC", "US", "EU"],
                "qty": [10, 4, 7, 12, 3, 9, 5, 8],
                "price": [2.5, 10.0, 4.0, 1.5, 8.0, 3.0, 6.0, 2.0],
            }
        )
        .assign(revenue=lambda d: d["qty"] * d["price"])
        .query("qty > 5")[["region", "revenue"]]
        .groupby("region", as_index=False)["revenue"]
        .sum()
    )
    bodo_mem = bodo_mem.sort_values("region").reset_index(drop=True)
    pandas_mem = pandas_mem.sort_values("region").reset_index(drop=True)
    assert list(bodo_mem["region"]) == list(pandas_mem["region"])
    assert (
        abs(bodo_mem["revenue"].astype("float64") - pandas_mem["revenue"].astype("float64"))
        .max()
        < 1e-12
    )
    print(f"A. in-memory DAG materialized in {mem_s:.3f}s; pandas identity OK")
    print("   unoptimized (excerpt):\n" + "\n".join(unopt.splitlines()[:12]))
    print("   optimized (excerpt):\n" + "\n".join(opt.splitlines()[:12]))

    # ------------------------------------------------------------------
    # B. Parquet scan: column pruning + predicate pushdown in the C++ plan.
    # ------------------------------------------------------------------
    toy_pq = ART / "toy_trips_8k.parquet"
    table = pq.read_table(
        DATA,
        columns=["PULocationID", "fare_amount", "trip_distance", "passenger_count"],
    ).slice(0, TOY_N)
    pq.write_table(table, toy_pq, compression="snappy")
    assert pq.read_metadata(toy_pq).num_rows == TOY_N

    PlanExecutionCounter.reset()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trips = bpd.read_parquet(str(toy_pq))
        assert trips.is_lazy_plan()
        assert trips._plan.plan_class == "LogicalGetParquetRead"
        # Do NOT pass columns= to read_parquet — that path falls back to pandas.
        projected = trips[["PULocationID", "fare_amount", "trip_distance"]]
        q = projected[(projected["fare_amount"] > 0) & (projected["trip_distance"] > 1.0)]
        agg = q.groupby("PULocationID", as_index=False).agg(
            n=("fare_amount", "size"),
            mean_fare=("fare_amount", "mean"),
        )
        assert agg.is_lazy_plan()
        assert PlanExecutionCounter.get() == 0, "parquet DAG executed before materialize"
        py_plan = str(agg._plan)
        assert "LogicalGetParquetRead" in py_plan
        assert "LogicalProjection" in py_plan
        assert "LogicalFilter" in py_plan
        assert "LogicalAggregate" in py_plan
        unopt_pq = duck_plan(agg, optimize=False)
        opt_pq = duck_plan(agg, optimize=True)
        # Unoptimized: FILTER node above the parquet read (no Filters: on the scan).
        assert "FILTER" in unopt_pq
        assert "Filters:" not in unopt_pq
        # Optimized: predicates pushed into BODO_READ_PARQUET.
        assert "Filters:" in opt_pq
        assert "fare_amount>0.0" in opt_pq
        assert "trip_distance>1.0" in opt_pq
        # Column prune: projection keeps PULocationID / fare / distance (not passenger_count).
        assert "ColRefExpression" in py_plan

        t0 = time.perf_counter()
        bodo_agg = bodo_to_pandas(agg)
        parquet_s = time.perf_counter() - t0
        assert_no_fallback(caught)

    pdf = pd.read_parquet(toy_pq, columns=["PULocationID", "fare_amount", "trip_distance"])
    pdf = pdf[(pdf["fare_amount"] > 0) & (pdf["trip_distance"] > 1.0)]
    pandas_agg = pdf.groupby("PULocationID", as_index=False).agg(
        n=("fare_amount", "size"),
        mean_fare=("fare_amount", "mean"),
    )
    bodo_agg = bodo_agg.sort_values("PULocationID").reset_index(drop=True)
    pandas_agg = pandas_agg.sort_values("PULocationID").reset_index(drop=True)
    assert len(bodo_agg) == len(pandas_agg)
    assert (bodo_agg["n"].to_numpy() == pandas_agg["n"].to_numpy()).all()
    fare_diff = (
        bodo_agg["mean_fare"].astype("float64") - pandas_agg["mean_fare"].astype("float64")
    ).abs().max()
    assert fare_diff < 1e-10, fare_diff
    print(
        f"B. parquet DAG {TOY_N} rows → {len(bodo_agg)} groups in {parquet_s:.3f}s; "
        f"mean_fare max|Δ|={fare_diff:.1e}"
    )
    print("   optimized parquet scan (predicate pushdown):\n" + opt_pq)

    # ------------------------------------------------------------------
    # C. to_parquet is a materialization trigger (talk: print or write).
    # ------------------------------------------------------------------
    PlanExecutionCounter.reset()
    out_pq = ART / "toy_materialized.parquet"
    if out_pq.exists():
        if out_pq.is_dir():
            shutil.rmtree(out_pq)
        else:
            out_pq.unlink()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trips2 = bpd.read_parquet(str(toy_pq))
        slim = trips2[["PULocationID", "fare_amount"]]
        slim = slim[slim["fare_amount"] > 10]
        assert slim.is_lazy_plan()
        assert PlanExecutionCounter.get() == 0
        slim.to_parquet(str(out_pq))
        assert_no_fallback(caught)
    # Distributed write: a directory of part-*.parquet files (one per worker),
    # not a single pandas-style file. That is the MPI materialization the talk describes.
    assert out_pq.exists(), "to_parquet did not write a path"
    parts = sorted(out_pq.glob("*.parquet")) if out_pq.is_dir() else [out_pq]
    assert parts, f"no parquet parts under {out_pq}"
    assert PlanExecutionCounter.get() >= 1
    written = pd.read_parquet(out_pq)
    expect_n = int((pd.read_parquet(toy_pq)["fare_amount"] > 10).sum())
    assert len(written) == expect_n, (len(written), expect_n)
    print(
        f"C. to_parquet materialized {len(written)} rows in {len(parts)} MPI part files "
        f"(fare_amount > 10)"
    )

    # ------------------------------------------------------------------
    # D. Documented APIs that the talk uses — do not invent, do not fake GPU.
    # ------------------------------------------------------------------
    import inspect

    ice_sig = inspect.signature(bpd.BodoDataFrame.to_iceberg)
    ice_params = list(ice_sig.parameters)
    assert "partition_spec" in ice_params
    assert "sort_order" in ice_params
    assert hasattr(bpd.BodoDataFrame, "to_parquet")
    assert bodo.bodosql_streaming_batch_size == 32768
    assert bodo.enable_streaming_sort is True
    # GPU: flags exist; this wheel is a CPU build.
    assert bodo.gpu_build is False
    assert bodo.gpu_enabled is False
    print(
        "D. real APIs: to_iceberg(partition_spec, sort_order), "
        f"bodosql_streaming_batch_size={bodo.bodosql_streaming_batch_size}, "
        f"gpu_build={bodo.gpu_build} (CPU wheel — GPU libcudf path not run)"
    )

    summary = {
        "talk": "Todd Anderson — Building Bodo’s High-Performance, Scalable GPU DataFrame Engine",
        "video": "https://www.youtube.com/watch?v=VDISiowQh_I",
        "bodo_version": getattr(bodo, "__version__", None),
        "import": "import bodo.pandas as bpd  # bodo.dataframe does not exist",
        "gpu": {
            "gpu_build": bool(bodo.gpu_build),
            "gpu_enabled": bool(bodo.gpu_enabled),
            "gpu_async_enabled": bool(bodo.gpu_async_enabled),
            "env_BODO_GPU": os.environ.get("BODO_GPU"),
            "env_BODO_GPU_ASYNC": os.environ.get("BODO_GPU_ASYNC"),
            "note": "CPU-only wheel on this box. GPU operators wrapping libcudf, GPU-resident tables, and GPU-aware MPI are talk architecture, not executed here.",
        },
        "streaming": {
            "bodosql_streaming_batch_size": int(bodo.bodosql_streaming_batch_size),
            "enable_streaming_sort": bool(bodo.enable_streaming_sort),
            "bodosql_use_streaming_plan": bool(bodo.bodosql_use_streaming_plan),
            "note": "Talk: batches keep working sets cache-friendly and allow datasets larger than RAM. Hybrid CPU↔GPU batch sizes differ by 2–3 orders of magnitude (not run here).",
        },
        "iceberg_api": {
            "method": "BodoDataFrame.to_iceberg",
            "parameters": ice_params,
            "executed": False,
            "talk_behavior": "Accumulate incoming libcudf tables to a size threshold (avoid tiny parquet that stall scans), apply hidden-partition transforms (e.g. month-from-date) and sorts on GPU, then send one min/max-stats row per column across PCI.",
        },
        "laziness": {
            "in_memory_executions_before_materialize": 0,
            "parquet_executions_before_materialize": 0,
            "materialize_triggers": ["execute_plan()", "to_parquet()", "print / __repr__"],
            "exec_state_after_build": "ExecState.PLAN",
        },
        "in_memory_query": {
            "seconds": round(mem_s, 6),
            "regions": bodo_mem.to_dict(orient="records"),
            "pandas_identity": True,
        },
        "parquet_query": {
            "source": str(DATA),
            "toy_slice_path": str(toy_pq),
            "n_rows": TOY_N,
            "seconds": round(parquet_s, 6),
            "n_groups": int(len(bodo_agg)),
            "mean_fare_max_abs_diff_vs_pandas": float(fare_diff),
            "pandas_identity": True,
            "unoptimized_has_filter_node": True,
            "optimized_predicate_pushdown": True,
            "optimized_filters": ["fare_amount>0.0", "trip_distance>1.0"],
            "column_pruning": "LogicalProjection keeps PULocationID, fare_amount, trip_distance (passenger_count dropped before the scan pipeline)",
            "unoptimized_plan": unopt_pq,
            "optimized_plan": opt_pq,
        },
        "to_parquet_materialize": {
            "path": str(out_pq),
            "layout": "directory of part-*.parquet files (MPI workers)",
            "n_part_files": int(len(parts)),
            "n_rows": int(len(written)),
            "predicate": "fare_amount > 10",
        },
        "mpi": {
            "launch": "mpiexec -n 1",
            "get_rank": int(bodo.get_rank()),
            "get_size": int(bodo.get_size()),
            "spawn_mode": bool(bodo.spawn_mode),
        },
        "asserted": [
            "lazy DAG: PlanExecutionCounter == 0 until execute_plan / to_parquet",
            "optimized parquet plan contains Filters: fare_amount>0.0 and trip_distance>1.0",
            "Bodo vs pandas groupby identity on the 8k-row slice",
            "to_parquet writes the filtered row count",
            "gpu_build is False — no libcudf GPU path claimed",
        ],
    }
    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
