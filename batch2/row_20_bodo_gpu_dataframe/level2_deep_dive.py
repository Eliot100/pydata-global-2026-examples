#!/usr/bin/env python3
"""Level 2 — TPC-H-style queries on 2.96M real NYC TLC Yellow Taxi trips.

Talk: Todd Anderson, "Building Bodo's High-Performance, Scalable GPU
DataFrame Engine" (PyData Global 2026).
Video: https://www.youtube.com/watch?v=VDISiowQh_I

pandas (eager) vs DuckDB vs Bodo CPU (`import bodo.pandas as bpd`) on
yellow_tripdata_2024-01.parquet (2,964,624 trips) joined to taxi_zone_lookup
(265 zones). Queries: filter+groupby, join+groupby, sort/top-k, multi-stage
top zones. Result identity is asserted. Scan vs compute is broken out as
full vs column-pruned vs filtered reads. Scaling uses 200k / 800k / 2.96M
row parquet slices of the same file.

GPU / Dask-cuDF comparison from the talk is NOT reproduced (no GPU;
bodo.gpu_build is False). TPC-H SF1000 numbers (1.6–5.8× vs Dask-cuDF,
~3× overall; 32% IO / 64% shuffle of the gap) are quoted as
reported-by-speaker.

Bodo is launched via mpiexec -n 1. Direct `python script.py` re-launches.
If Bodo cannot run, this script exits non-zero rather than faking numbers.

Run: /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/yellow_tripdata_2024-01.parquet")
ZONES = Path("/workspace/pydata-hackathon/data/taxi_zone_lookup.csv")
TRIPS_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet"
VENV_PYTHON = Path("/workspace/pydata-hackathon/.venv/bin/python")
VENV_MPIEXEC = Path("/workspace/pydata-hackathon/.venv/bin/mpiexec")
N_FULL = 2_964_624
SCALE_NS = (200_000, 800_000, N_FULL)
COLS4 = ["PULocationID", "fare_amount", "trip_distance", "passenger_count"]
NUMERIC_ALL = [
    "VendorID",
    "passenger_count",
    "trip_distance",
    "RatecodeID",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
    "congestion_surcharge",
    "Airport_fee",
]
OMP = "3"
PAL = {
    "pandas": "#0072B2",
    "duckdb": "#E69F00",
    "bodo": "#009E73",
    "pyarrow": "#56B4E9",
    "io": "#0072B2",
    "shuffle": "#D55E00",
    "other": "#BBBBBB",
    "ink": "#1A1A1A",
    "muted": "#5B6168",
    "fill": "#F7F9FC",
    "panel": "#FFFFFF",
    "warn": "#8B1E1E",
    "stamp": "#A32D2D",
}


def under_mpi() -> bool:
    return (
        os.environ.get("PMI_RANK") is not None
        or os.environ.get("OMPI_COMM_WORLD_RANK") is not None
        or os.environ.get("MPI_LOCALRANKID") is not None
    )


def relaunch_under_mpiexec() -> None:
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
    print("[level2] relaunching under mpiexec -n 1 (Bodo requires MPI)", flush=True)
    try:
        proc = subprocess.run(cmd, env=env, timeout=80)
    except subprocess.TimeoutExpired as exc:
        raise SystemExit(
            "Bodo mpiexec -n 1 timed out after 80s — refusing to fake Bodo numbers"
        ) from exc
    raise SystemExit(proc.returncode)


os.environ.setdefault("OMP_NUM_THREADS", OMP)

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullLocator


def duck_plan(frame, *, optimize: bool) -> str:
    duck = frame._plan.generate_duckdb()
    if optimize:
        duck = plan_optimizer.py_optimize_plan(duck)
    return duck.toString()


def bodo_to_pandas(frame) -> pd.DataFrame:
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


def timed(fn, *, warmup: int = 1, repeats: int = 1):
    for _ in range(warmup):
        fn()
    xs = []
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        xs.append(time.perf_counter() - t0)
    return out, float(np.median(xs)), [round(x, 6) for x in xs]


def load_zones_pandas() -> pd.DataFrame:
    # TLC uses the literal strings "N/A" and "Unknown". keep_default_na=False
    # so pandas does not merge "N/A" into NaN/Unknown and drift off DuckDB.
    z = pd.read_csv(ZONES, keep_default_na=False)
    z["LocationID"] = z["LocationID"].astype("int32")
    z["Borough"] = z["Borough"].astype(str)
    z["Zone"] = z["Zone"].astype(str)
    return z[["LocationID", "Borough", "Zone"]]


def scale_path(n: int) -> Path:
    if n == N_FULL:
        return DATA
    return ART / f"taxi_scale_{n}.parquet"


def ensure_scale_slices() -> None:
    if all(scale_path(n).is_file() for n in SCALE_NS if n != N_FULL):
        ok = True
        for n in SCALE_NS:
            if n == N_FULL:
                continue
            if pq.read_metadata(scale_path(n)).num_rows != n:
                ok = False
                break
        if ok:
            return
    print("writing 200k / 800k parquet slices from the full TLC file...", flush=True)
    table = pq.read_table(DATA)
    assert table.num_rows == N_FULL
    for n in SCALE_NS:
        if n == N_FULL:
            continue
        pq.write_table(table.slice(0, n), scale_path(n), compression="snappy")


# ---------- query implementations (same semantics, three engines) ----------


def pandas_q1(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["PULocationID", "fare_amount", "trip_distance"])
    df = df[(df["fare_amount"] > 0) & (df["trip_distance"] > 0)]
    return df.groupby("PULocationID", as_index=False).agg(
        n=("fare_amount", "size"),
        mean_fare=("fare_amount", "mean"),
        mean_miles=("trip_distance", "mean"),
    )


def pandas_q2(path: Path, zones: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["PULocationID", "fare_amount"])
    df = df[df["fare_amount"] > 0]
    j = df.merge(zones, left_on="PULocationID", right_on="LocationID", how="inner")
    return j.groupby("Borough", as_index=False).agg(
        n=("fare_amount", "size"),
        fare_sum=("fare_amount", "sum"),
    )


def pandas_q3(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["trip_distance", "fare_amount", "PULocationID"])
    df = df[df["trip_distance"] > 0]
    return df.sort_values("trip_distance", ascending=False, kind="mergesort").head(10)


def pandas_q4(path: Path, zones: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_parquet(
        path,
        columns=["PULocationID", "fare_amount", "trip_distance", "payment_type", "total_amount"],
    )
    df = df[
        (df["fare_amount"] > 0)
        & (df["trip_distance"] > 0)
        & (df["payment_type"] == 1)
    ]
    j = df.merge(zones, left_on="PULocationID", right_on="LocationID", how="inner")
    g = j.groupby(["Zone", "Borough"], as_index=False).agg(
        n=("total_amount", "size"),
        revenue=("total_amount", "sum"),
        mean_miles=("trip_distance", "mean"),
    )
    return g.sort_values("revenue", ascending=False, kind="mergesort").head(15)


def duckdb_q1(con: duckdb.DuckDBPyConnection, path: Path) -> pd.DataFrame:
    return con.execute(
        f"""
        SELECT PULocationID,
               COUNT(*)::BIGINT AS n,
               AVG(fare_amount) AS mean_fare,
               AVG(trip_distance) AS mean_miles
        FROM read_parquet('{path}')
        WHERE fare_amount > 0 AND trip_distance > 0
        GROUP BY 1
        """
    ).fetchdf()


def duckdb_q2(con: duckdb.DuckDBPyConnection, path: Path) -> pd.DataFrame:
    return con.execute(
        f"""
        SELECT z.Borough,
               COUNT(*)::BIGINT AS n,
               SUM(t.fare_amount) AS fare_sum
        FROM read_parquet('{path}') t
        INNER JOIN zones z ON t.PULocationID = z.LocationID
        WHERE t.fare_amount > 0
        GROUP BY 1
        """
    ).fetchdf()


def duckdb_q3(con: duckdb.DuckDBPyConnection, path: Path) -> pd.DataFrame:
    return con.execute(
        f"""
        SELECT trip_distance, fare_amount, PULocationID
        FROM read_parquet('{path}')
        WHERE trip_distance > 0
        ORDER BY trip_distance DESC
        LIMIT 10
        """
    ).fetchdf()


def duckdb_q4(con: duckdb.DuckDBPyConnection, path: Path) -> pd.DataFrame:
    return con.execute(
        f"""
        SELECT z.Zone, z.Borough,
               COUNT(*)::BIGINT AS n,
               SUM(t.total_amount) AS revenue,
               AVG(t.trip_distance) AS mean_miles
        FROM read_parquet('{path}') t
        INNER JOIN zones z ON t.PULocationID = z.LocationID
        WHERE t.fare_amount > 0 AND t.trip_distance > 0 AND t.payment_type = 1
        GROUP BY 1, 2
        ORDER BY revenue DESC
        LIMIT 15
        """
    ).fetchdf()


def bodo_q1(path: Path):
    df = bpd.read_parquet(str(path))
    q = df[["PULocationID", "fare_amount", "trip_distance"]]
    q = q[(q["fare_amount"] > 0) & (q["trip_distance"] > 0)]
    return q.groupby("PULocationID", as_index=False).agg(
        n=("fare_amount", "size"),
        mean_fare=("fare_amount", "mean"),
        mean_miles=("trip_distance", "mean"),
    )


def bodo_q2(path: Path, zones_bodo):
    df = bpd.read_parquet(str(path))
    left = df[["PULocationID", "fare_amount"]]
    left = left[left["fare_amount"] > 0]
    j = left.merge(zones_bodo, left_on="PULocationID", right_on="LocationID", how="inner")
    return j.groupby("Borough", as_index=False).agg(
        n=("fare_amount", "size"),
        fare_sum=("fare_amount", "sum"),
    )


def bodo_q3(path: Path):
    df = bpd.read_parquet(str(path))
    s = df[["trip_distance", "fare_amount", "PULocationID"]]
    s = s[s["trip_distance"] > 0]
    return s.sort_values("trip_distance", ascending=False).head(10)


def bodo_q4(path: Path, zones_bodo):
    df = bpd.read_parquet(str(path))
    q = df[["PULocationID", "fare_amount", "trip_distance", "payment_type", "total_amount"]]
    q = q[(q["fare_amount"] > 0) & (q["trip_distance"] > 0) & (q["payment_type"] == 1)]
    j = q.merge(zones_bodo, left_on="PULocationID", right_on="LocationID", how="inner")
    g = j.groupby(["Zone", "Borough"], as_index=False).agg(
        n=("total_amount", "size"),
        revenue=("total_amount", "sum"),
        mean_miles=("trip_distance", "mean"),
    )
    return g.sort_values("revenue", ascending=False).head(15)


def _as_int_series(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").to_numpy()


def assert_close(a: pd.DataFrame, b: pd.DataFrame, keys: list[str], label: str) -> dict:
    a = a.copy()
    b = b.copy()
    a.columns = [str(c) for c in a.columns]
    b.columns = [str(c) for c in b.columns]
    for k in keys:
        if k not in a.columns:
            continue
        kind = getattr(a[k].dtype, "kind", "O")
        if kind in "OUS" or str(a[k].dtype).startswith("str"):
            a[k] = a[k].astype(str)
            b[k] = b[k].astype(str)
        elif kind in "iu":
            a[k] = _as_int_series(a[k]).astype("int64")
            b[k] = _as_int_series(b[k]).astype("int64")
    a = a.sort_values(keys).reset_index(drop=True)
    b = b.sort_values(keys).reset_index(drop=True)
    assert len(a) == len(b), f"{label}: row count {len(a)} vs {len(b)}"
    diffs = {}
    for c in a.columns:
        if c not in b.columns:
            raise AssertionError(f"{label}: missing column {c}")
        kind = getattr(a[c].dtype, "kind", "O")
        if kind == "f" or getattr(b[c].dtype, "kind", "O") == "f":
            av = pd.to_numeric(a[c], errors="coerce").to_numpy(dtype="float64")
            bv = pd.to_numeric(b[c], errors="coerce").to_numpy(dtype="float64")
            max_abs = float(np.nanmax(np.abs(av - bv)))
            assert max_abs < 1e-5, f"{label}.{c}: max abs diff {max_abs}"
            diffs[c] = max_abs
        elif c in keys or kind in "iuO" or str(a[c].dtype).startswith("str"):
            av = a[c].astype(str).to_numpy()
            bv = b[c].astype(str).to_numpy()
            n_mismatch = int((av != bv).sum())
            assert n_mismatch == 0, f"{label}.{c}: {n_mismatch} mismatches"
            diffs[c] = 0.0
        else:
            av = pd.to_numeric(a[c], errors="coerce").to_numpy(dtype="float64")
            bv = pd.to_numeric(b[c], errors="coerce").to_numpy(dtype="float64")
            max_abs = float(np.nanmax(np.abs(av - bv)))
            assert max_abs < 1e-5, f"{label}.{c}: max abs diff {max_abs}"
            diffs[c] = max_abs
    return {"n": int(len(a)), "max_abs_diff": diffs}


def render_figure(
    query_times: dict,
    scale_times: dict,
    scan_times: dict,
    talk: dict,
    identity: dict,
    png: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "figure.facecolor": "white",
            "axes.facecolor": PAL["panel"],
            "axes.grid": True,
            "grid.color": "#E4EAF0",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#C5CDD6",
        }
    )
    fig = plt.figure(figsize=(15.6, 11.4), dpi=160)
    gs = fig.add_gridspec(
        2,
        2,
        hspace=0.32,
        wspace=0.26,
        left=0.07,
        right=0.985,
        top=0.88,
        bottom=0.07,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.set_facecolor(PAL["panel"])

    fig.suptitle(
        "Bodo DataFrames on 2.96M NYC TLC trips  ·  pandas vs DuckDB vs Bodo CPU",
        fontsize=14.5,
        fontweight="bold",
        color=PAL["ink"],
        y=0.98,
    )
    fig.text(
        0.5,
        0.935,
        "Todd Anderson, PyData Global 2026  ·  lazy DAG → C++ plan (predicate pushdown, column prune, "
        "runtime join filters, TOP_N) → batched MPI execution  ·  "
        "GPU / Dask-cuDF numbers in panel D are reported-by-speaker, not measured here",
        ha="center",
        va="top",
        fontsize=8.3,
        color=PAL["muted"],
    )

    # ---- A: query wall times ----
    q_labels = [
        "Q1 filter\n+ groupby",
        "Q2 join\n+ borough agg",
        "Q3 sort\n+ top-10",
        "Q4 multi-stage\ntop-15 zones",
    ]
    q_keys = ["q1", "q2", "q3", "q4"]
    engines = ["pandas", "duckdb", "bodo"]
    eng_labels = {"pandas": "pandas", "duckdb": "DuckDB", "bodo": "Bodo CPU"}
    x = np.arange(len(q_keys))
    width = 0.25
    for i, eng in enumerate(engines):
        vals = [query_times[eng][k] for k in q_keys]
        bars = ax_a.bar(
            x + (i - 1) * width,
            vals,
            width,
            color=PAL[eng],
            label=eng_labels[eng],
            zorder=3,
            edgecolor="white",
            linewidth=0.4,
        )
        for bar, v in zip(bars, vals):
            ax_a.annotate(
                f"{v:.2f}s",
                xy=(bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=PAL["ink"],
                fontweight="bold",
            )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(q_labels)
    ax_a.set_ylabel("wall time (seconds), IO included")
    ymax = max(query_times[e][k] for e in engines for k in q_keys)
    ax_a.set_ylim(0, ymax * 1.28)
    ax_a.set_title("A. TPC-H-style queries on 2.96M trips  (measured, CPU)", loc="left", pad=8)
    ax_a.legend(
        loc="upper left",
        frameon=True,
        fancybox=False,
        edgecolor="#E4EAF0",
        fontsize=8.2,
        handlelength=1.1,
        framealpha=0.95,
    )

    # ---- B: scaling ----
    ns = [p["n"] for p in scale_times]
    for eng in engines:
        ys = [p[eng] for p in scale_times]
        ax_b.plot(
            ns,
            ys,
            marker="o",
            color=PAL[eng],
            label=eng_labels[eng],
            linewidth=2.0,
            markersize=7,
            zorder=3,
        )
        if eng == "duckdb":
            # DuckDB sits on the axis; label only the last point to the right.
            ax_b.annotate(
                f"{ys[-1]:.2f}s",
                xy=(ns[-1], ys[-1]),
                xytext=(10, 4),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=7.2,
                color=PAL[eng],
                fontweight="bold",
            )
        else:
            for n, y in zip(ns, ys):
                ax_b.annotate(
                    f"{y:.2f}s",
                    xy=(n, y),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color=PAL[eng],
                    fontweight="bold",
                )
    ax_b.set_xscale("log")
    ax_b.xaxis.set_minor_locator(NullLocator())
    ax_b.set_xticks(ns)
    ax_b.set_xticklabels(["200k", "800k", "2.96M"])
    ax_b.set_xlim(ns[0] / 1.45, ns[-1] * 1.45)
    ax_b.set_xlabel("rows  ·  same Q1 on parquet slices of Jan 2024 TLC")
    ax_b.set_ylabel("Q1 wall time (seconds)")
    ymax = max(p[e] for p in scale_times for e in engines)
    ax_b.set_ylim(0, ymax * 1.22)
    ax_b.set_title("B. Scaling Q1 across 200k / 800k / 2.96M rows", loc="left", pad=8)
    ax_b.legend(
        loc="upper left",
        frameon=True,
        fancybox=False,
        edgecolor="#E4EAF0",
        fontsize=8.2,
        handlelength=1.6,
        framealpha=0.95,
    )

    # ---- C: scan breakdown ----
    modes = ["full", "pruned", "filtered"]
    mode_labels = ["Full\n(all columns)", "Column-pruned\n(4 cols)", "Pruned + predicate\n(fare>0, miles>1)"]
    scan_engines = ["pandas", "duckdb", "pyarrow"]
    scan_names = {"pandas": "pandas", "duckdb": "DuckDB", "pyarrow": "PyArrow"}
    x = np.arange(len(modes))
    width = 0.25
    for i, eng in enumerate(scan_engines):
        vals = [scan_times[eng][m] for m in modes]
        bars = ax_c.bar(
            x + (i - 1) * width,
            vals,
            width,
            color=PAL[eng],
            label=scan_names[eng],
            zorder=3,
            edgecolor="white",
            linewidth=0.4,
        )
        for bar, v in zip(bars, vals):
            ax_c.annotate(
                f"{v*1000:.0f} ms",
                xy=(bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color=PAL["ink"],
                fontweight="bold",
            )
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(mode_labels)
    ax_c.set_ylabel("scan wall time (seconds)")
    ymax = max(scan_times[e][m] for e in scan_engines for m in modes)
    ax_c.set_ylim(0, ymax * 1.22)
    ax_c.set_title("C. Scan work: full vs prune vs predicate  (measured)", loc="left", pad=8)
    ax_c.legend(
        loc="upper right",
        frameon=True,
        fancybox=False,
        edgecolor="#E4EAF0",
        fontsize=8.2,
        handlelength=1.1,
        framealpha=0.95,
    )

    # ---- D: talk-reported TPC-H SF1000 (NOT measured) ----
    ax_d.set_xlim(0, 1)
    ax_d.set_ylim(0, 1)
    ax_d.axis("off")
    ax_d.set_title(
        "D. Talk-reported TPC-H SF1000 vs Dask-cuDF  —  NOT measured here",
        loc="left",
        pad=8,
        color=PAL["warn"],
    )
    # stacked attribution bar
    ax_bar = ax_d.inset_axes([0.06, 0.58, 0.88, 0.16])
    io_p, sh_p, ot_p = 0.32, 0.64, 0.04
    ax_bar.barh([0], [io_p], color=PAL["io"], height=0.55, label="IO 32%")
    ax_bar.barh([0], [sh_p], left=[io_p], color=PAL["shuffle"], height=0.55, label="shuffle 64%")
    ax_bar.barh(
        [0], [ot_p], left=[io_p + sh_p], color=PAL["other"], height=0.55, label="other ~4%"
    )
    ax_bar.set_xlim(0, 1)
    ax_bar.set_yticks([])
    ax_bar.set_xticks([0, 0.5, 1.0])
    ax_bar.set_xticklabels(["0%", "50%", "100%"], fontsize=8.0)
    ax_bar.set_xlabel(
        "share of Bodo’s advantage vs Dask-cuDF  (IO 32%  ·  shuffle 64%  ·  other ~4%)",
        fontsize=7.8,
    )
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["left"].set_visible(False)
    ax_bar.text(io_p / 2, 0, "IO\n32%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
    ax_bar.text(
        io_p + sh_p / 2,
        0,
        "shuffle  64%",
        ha="center",
        va="center",
        color="white",
        fontsize=8.0,
        fontweight="bold",
    )
    box = FancyBboxPatch(
        (0.04, 0.08),
        0.92,
        0.44,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="#F8F1F1",
        edgecolor="#E0C8C8",
        transform=ax_d.transAxes,
        clip_on=False,
    )
    ax_d.add_patch(box)
    ax_d.text(
        0.50,
        0.46,
        "Reported by Todd Anderson  ·  not reproduced on this box",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=PAL["stamp"],
        transform=ax_d.transAxes,
    )
    ax_d.text(
        0.50,
        0.27,
        "TPC-H SF1000  ·  1 TB parquet on S3  ·  IO included\n"
        "4× g7.12xlarge  ·  8× RTX Pro 6000  ·  Bodo GPU vs Dask-cuDF\n"
        "speedup 1.6×–5.8× per query  ·  ~3× overall\n"
        "gap = IO (32%) + shuffle (64%), not kernel time\n"
        f"this container: gpu_build={talk['gpu_build']}  gpu_enabled={talk['gpu_enabled']}",
        ha="center",
        va="center",
        fontsize=8.0,
        color=PAL["ink"],
        linespacing=1.45,
        transform=ax_d.transAxes,
    )

    fig.text(
        0.5,
        0.012,
        "Data: NYC TLC Yellow Taxi, January 2024  "
        f"(n={N_FULL:,}, {TRIPS_URL})  +  taxi_zone_lookup.csv (265 zones).  "
        f"Q1–Q4 identity vs pandas asserted (max |Δ| fare < 1e-5).  "
        f"Chart: {png.name}",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color=PAL["muted"],
    )
    fig.savefig(png, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> int:
    relaunch_under_mpiexec()
    global bodo, bpd, plan_optimizer, BodoLibFallbackWarning
    try:
        import bodo
        import bodo.pandas as bpd
        from bodo.ext import plan_optimizer
        from bodo.pandas.utils import BodoLibFallbackWarning
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Bodo failed to import under MPI: {exc}") from exc

    warnings.filterwarnings(
        "ignore",
        message="Total number of row groups in parquet dataset",
    )
    assert DATA.is_file(), DATA
    assert ZONES.is_file(), ZONES
    assert bodo.dataframe_library_enabled, "BODO_ENABLE_DATAFRAME_LIBRARY is off"
    n_file = pq.read_metadata(DATA).num_rows
    assert n_file == N_FULL, (n_file, N_FULL)
    print(
        f"bodo {getattr(bodo, '__version__', '?')}  duckdb {duckdb.__version__}  "
        f"pandas {pd.__version__}  gpu_build={bodo.gpu_build}  gpu_enabled={bodo.gpu_enabled}"
    )
    print(f"parquet {DATA}  rows={n_file:,}  bytes={DATA.stat().st_size:,}")

    ensure_scale_slices()
    zones = load_zones_pandas()
    zones_bodo = bpd.from_pandas(zones)
    con = duckdb.connect()
    con.execute(
        f"""
        CREATE TABLE zones AS
        SELECT CAST(LocationID AS INTEGER) AS LocationID,
               Borough,
               Zone
        FROM read_csv('{ZONES}', header=true, auto_detect=true)
        """
    )

    # ---- identity (once) ----
    print("computing pandas / DuckDB / Bodo oracles...", flush=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        p1 = pandas_q1(DATA)
        p2 = pandas_q2(DATA, zones)
        p3 = pandas_q3(DATA)
        p4 = pandas_q4(DATA, zones)
        d1 = duckdb_q1(con, DATA)
        d2 = duckdb_q2(con, DATA)
        d3 = duckdb_q3(con, DATA)
        d4 = duckdb_q4(con, DATA)
        b1 = bodo_to_pandas(bodo_q1(DATA))
        b2 = bodo_to_pandas(bodo_q2(DATA, zones_bodo))
        b3 = bodo_to_pandas(bodo_q3(DATA))
        b4 = bodo_to_pandas(bodo_q4(DATA, zones_bodo))
        fallbacks = [
            str(w.message)
            for w in caught
            if w.category is BodoLibFallbackWarning
            or "Falling back to Pandas" in str(w.message)
        ]
        assert not fallbacks, f"Bodo fell back to pandas: {fallbacks[:3]}"

    identity = {
        "q1_duckdb": assert_close(p1, d1, ["PULocationID"], "q1 pandas vs duckdb"),
        "q1_bodo": assert_close(p1, b1, ["PULocationID"], "q1 pandas vs bodo"),
        "q2_duckdb": assert_close(p2, d2, ["Borough"], "q2 pandas vs duckdb"),
        "q2_bodo": assert_close(p2, b2, ["Borough"], "q2 pandas vs bodo"),
        "q3_duckdb": assert_close(p3, d3, ["trip_distance", "PULocationID"], "q3 pandas vs duckdb"),
        "q3_bodo": assert_close(p3, b3, ["trip_distance", "PULocationID"], "q3 pandas vs bodo"),
        "q4_duckdb": assert_close(p4, d4, ["Zone", "Borough"], "q4 pandas vs duckdb"),
        "q4_bodo": assert_close(p4, b4, ["Zone", "Borough"], "q4 pandas vs bodo"),
    }
    print("identity OK for Q1–Q4 (pandas ≡ DuckDB ≡ Bodo)")
    print("  Q2 boroughs:", list(p2.sort_values("Borough")["Borough"]))
    print("  Q3 top trip_distance:", [round(float(x), 2) for x in p3["trip_distance"].tolist()])
    print("  Q4 top zone:", str(p4.iloc[0]["Zone"]), "revenue", float(p4.iloc[0]["revenue"]))

    # ---- plans (Q1 pushdown, Q2 join filter, Q3 TOP_N) ----
    q1_plan = bodo_q1(DATA)
    q2_plan = bodo_q2(DATA, zones_bodo)
    q3_plan = bodo_q3(DATA)
    plans = {
        "q1_unoptimized": duck_plan(q1_plan, optimize=False),
        "q1_optimized": duck_plan(q1_plan, optimize=True),
        "q2_optimized": duck_plan(q2_plan, optimize=True),
        "q3_optimized": duck_plan(q3_plan, optimize=True),
    }
    assert "Filters:" in plans["q1_optimized"]
    assert "fare_amount>0.0" in plans["q1_optimized"]
    assert "trip_distance>0.0" in plans["q1_optimized"]
    assert "LogicalJoinFilter" in plans["q2_optimized"]
    assert "TOP_N" in plans["q3_optimized"]
    print("optimizer: Q1 predicate pushdown, Q2 LogicalJoinFilter, Q3 TOP_N")

    # ---- timed queries (1 warmup + 1 timed; oracles already warmed pandas/duckdb/bodo) ----
    print("timing Q1–Q4...", flush=True)
    query_times = {"pandas": {}, "duckdb": {}, "bodo": {}}
    query_repeats = {}

    def set_time(engine, key, seconds, reps):
        query_times[engine][key] = round(seconds, 6)
        query_repeats.setdefault(engine, {})[key] = reps

    _, s, reps = timed(lambda: pandas_q1(DATA), warmup=0, repeats=2)
    set_time("pandas", "q1", s, reps)
    _, s, reps = timed(lambda: pandas_q2(DATA, zones), warmup=0, repeats=2)
    set_time("pandas", "q2", s, reps)
    _, s, reps = timed(lambda: pandas_q3(DATA), warmup=0, repeats=2)
    set_time("pandas", "q3", s, reps)
    _, s, reps = timed(lambda: pandas_q4(DATA, zones), warmup=0, repeats=2)
    set_time("pandas", "q4", s, reps)

    _, s, reps = timed(lambda: duckdb_q1(con, DATA), warmup=0, repeats=2)
    set_time("duckdb", "q1", s, reps)
    _, s, reps = timed(lambda: duckdb_q2(con, DATA), warmup=0, repeats=2)
    set_time("duckdb", "q2", s, reps)
    _, s, reps = timed(lambda: duckdb_q3(con, DATA), warmup=0, repeats=2)
    set_time("duckdb", "q3", s, reps)
    _, s, reps = timed(lambda: duckdb_q4(con, DATA), warmup=0, repeats=2)
    set_time("duckdb", "q4", s, reps)

    _, s, reps = timed(lambda: bodo_to_pandas(bodo_q1(DATA)), warmup=0, repeats=1)
    set_time("bodo", "q1", s, reps)
    _, s, reps = timed(lambda: bodo_to_pandas(bodo_q2(DATA, zones_bodo)), warmup=0, repeats=1)
    set_time("bodo", "q2", s, reps)
    _, s, reps = timed(lambda: bodo_to_pandas(bodo_q3(DATA)), warmup=0, repeats=1)
    set_time("bodo", "q3", s, reps)
    _, s, reps = timed(lambda: bodo_to_pandas(bodo_q4(DATA, zones_bodo)), warmup=0, repeats=1)
    set_time("bodo", "q4", s, reps)

    for k in ("q1", "q2", "q3", "q4"):
        print(
            f"  {k}: pandas {query_times['pandas'][k]:.3f}s  "
            f"duckdb {query_times['duckdb'][k]:.3f}s  "
            f"bodo {query_times['bodo'][k]:.3f}s"
        )

    # ---- scaling ----
    print("timing Q1 scaling...", flush=True)
    scale_times = []
    for n in SCALE_NS:
        path = scale_path(n)
        _, pandas_s, _ = timed(lambda p=path: pandas_q1(p), warmup=0, repeats=1)
        _, duckdb_s, _ = timed(lambda p=path: duckdb_q1(con, p), warmup=0, repeats=1)
        _, bodo_s, _ = timed(lambda p=path: bodo_to_pandas(bodo_q1(p)), warmup=0, repeats=1)
        rec = {
            "n": int(n),
            "path": str(path),
            "pandas": round(pandas_s, 6),
            "duckdb": round(duckdb_s, 6),
            "bodo": round(bodo_s, 6),
        }
        scale_times.append(rec)
        print(f"  n={n:,}: pandas {pandas_s:.3f}s  duckdb {duckdb_s:.3f}s  bodo {bodo_s:.3f}s")

    # ---- scan breakdown ----
    print("timing scans...", flush=True)
    dataset = ds.dataset(str(DATA), format="parquet")
    filt = (pc.field("fare_amount") > 0) & (pc.field("trip_distance") > 1.0)

    def pandas_full():
        return pd.read_parquet(DATA)

    def pandas_pruned():
        return pd.read_parquet(DATA, columns=COLS4)

    def pandas_filtered():
        d = pd.read_parquet(DATA, columns=COLS4)
        return d[(d["fare_amount"] > 0) & (d["trip_distance"] > 1.0)]

    def duck_full():
        exprs = " + ".join(f"COALESCE(SUM({c}), 0)" for c in NUMERIC_ALL)
        return con.execute(f"SELECT {exprs} FROM read_parquet('{DATA}')").fetchone()

    def duck_pruned():
        return con.execute(
            f"SELECT SUM(fare_amount), SUM(trip_distance), SUM(PULocationID), SUM(passenger_count) "
            f"FROM read_parquet('{DATA}')"
        ).fetchone()

    def duck_filtered():
        return con.execute(
            f"SELECT SUM(fare_amount), COUNT(*) FROM read_parquet('{DATA}') "
            f"WHERE fare_amount > 0 AND trip_distance > 1.0"
        ).fetchone()

    def pa_full():
        return dataset.to_table()

    def pa_pruned():
        return dataset.to_table(columns=COLS4)

    def pa_filtered():
        return dataset.to_table(columns=COLS4, filter=filt)

    scan_times = {"pandas": {}, "duckdb": {}, "pyarrow": {}}
    for key, fn, eng in [
        ("full", pandas_full, "pandas"),
        ("pruned", pandas_pruned, "pandas"),
        ("filtered", pandas_filtered, "pandas"),
        ("full", duck_full, "duckdb"),
        ("pruned", duck_pruned, "duckdb"),
        ("filtered", duck_filtered, "duckdb"),
        ("full", pa_full, "pyarrow"),
        ("pruned", pa_pruned, "pyarrow"),
        ("filtered", pa_filtered, "pyarrow"),
    ]:
        _, s, _ = timed(fn, warmup=0, repeats=1)
        scan_times[eng][key] = round(s, 6)
    print("  scans", json.dumps(scan_times))

    talk = {
        "gpu_build": bool(bodo.gpu_build),
        "gpu_enabled": bool(bodo.gpu_enabled),
        "source": "Todd Anderson, PyData Global 2026, measured by speaker (not this box)",
        "workload": "TPC-H SF1000, 1 TB parquet on S3, IO included",
        "hardware": "4× g7.12xlarge, 8× RTX Pro 6000",
        "speedup_vs_dask_cudf_range": [1.6, 5.8],
        "speedup_vs_dask_cudf_overall": 3.0,
        "gap_attribution": {"io": 0.32, "shuffle": 0.64, "other_unattributed": 0.04},
        "kernels": "same NVIDIA cuDF / libcudf kernels; gap is orchestration + data movement",
        "reproduced_here": False,
    }

    png = ART / "row20_bodo_dataframe.png"
    render_figure(query_times, scale_times, scan_times, talk, identity, png)
    assert png.is_file() and png.stat().st_size > 20_000, png.stat().st_size
    print(f"wrote {png} ({png.stat().st_size:,} bytes)")

    metrics = {
        "talk": "Todd Anderson — Building Bodo’s High-Performance, Scalable GPU DataFrame Engine",
        "video": "https://www.youtube.com/watch?v=VDISiowQh_I",
        "dataset": {
            "path": str(DATA),
            "url": TRIPS_URL,
            "n_rows": int(n_file),
            "n_row_groups": int(pq.read_metadata(DATA).num_row_groups),
            "bytes": int(DATA.stat().st_size),
            "zones_path": str(ZONES),
            "n_zones": 265,
        },
        "libraries": {
            "bodo": getattr(bodo, "__version__", None),
            "pandas": pd.__version__,
            "duckdb": duckdb.__version__,
            "pyarrow": pq.__name__.split(".")[0],
        },
        "environment": {
            "gpu_build": bool(bodo.gpu_build),
            "gpu_enabled": bool(bodo.gpu_enabled),
            "gpu_async_enabled": bool(bodo.gpu_async_enabled),
            "spawn_mode": bool(bodo.spawn_mode),
            "get_rank": int(bodo.get_rank()),
            "get_size": int(bodo.get_size()),
            "bodosql_streaming_batch_size": int(bodo.bodosql_streaming_batch_size),
            "mpiexec": "mpiexec -n 1",
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "note": "No GPU on this box. Bodo still spawns a CPU worker pool (8 part files observed on a 8k-row to_parquet).",
        },
        "queries": {
            "q1": "filter fare_amount>0 AND trip_distance>0; groupby PULocationID → n, mean_fare, mean_miles",
            "q2": "filter fare_amount>0; inner join taxi_zone_lookup; groupby Borough → n, fare_sum",
            "q3": "filter trip_distance>0; sort trip_distance DESC; LIMIT 10 (optimizer rewrites to TOP_N)",
            "q4": "filter fare>0 AND miles>0 AND payment_type=1; join zones; groupby Zone,Borough; top 15 by revenue",
        },
        "identity": identity,
        "wall_times_seconds": query_times,
        "wall_time_repeats": query_repeats,
        "scaling_q1": scale_times,
        "scan_times_seconds": scan_times,
        "optimizer_evidence": {
            "q1_predicate_pushdown": True,
            "q1_optimized_contains": ["Filters:", "fare_amount>0.0", "trip_distance>0.0"],
            "q2_runtime_join_filter": True,
            "q3_topn": True,
            "q1_optimized_plan": plans["q1_optimized"],
            "q2_optimized_plan": plans["q2_optimized"],
            "q3_optimized_plan": plans["q3_optimized"],
        },
        "talk_reported_not_measured": talk,
        "q2_borough_n": {
            str(r.Borough): int(r.n) for r in p2.sort_values("Borough").itertuples()
        },
        "q3_top10_trip_distance": [float(x) for x in p3["trip_distance"].tolist()],
        "q4_top_zone": {
            "Zone": str(p4.iloc[0]["Zone"]),
            "Borough": str(p4.iloc[0]["Borough"]),
            "n": int(p4.iloc[0]["n"]),
            "revenue": float(p4.iloc[0]["revenue"]),
        },
        "chart": str(png),
        "honesty": {
            "bodo_engine": "real bodo.pandas 2026.12 via mpiexec -n 1, CPU workers",
            "gpu_dask_cudf": "NOT run — quoted from the talk only",
            "synthetic_data": False,
            "level2_rows": int(n_file),
        },
    }
    # pyarrow version properly
    import pyarrow as pa

    metrics["libraries"]["pyarrow"] = pa.__version__
    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
