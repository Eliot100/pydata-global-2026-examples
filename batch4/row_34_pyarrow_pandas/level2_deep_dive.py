#!/usr/bin/env python3
"""Level 2 — PyArrow in pandas on real NYC TLC Yellow Taxi CSV (Jan 2023).

Talk: Reuven M. Lerner, "The PyArrow revolution in pandas" (PyData Global 2026).

Real data (cached, no download):
  /workspace/pydata-hackathon/data/row34_pyarrow/yellow_tripdata_2023-01.csv
  /workspace/pydata-hackathon/data/row29_nyc_taxi/yellow_tripdata_2023-01.parquet
  3,066,766 rows × 19 columns.

Measures, with median of >=3 timed runs:
  * pd.read_csv default (C, low_memory=False) vs engine="pyarrow"
  * datetime inference without parse_dates
  * persist the same 400k-row slice as CSV / Feather / Parquet (size + load)
  * full-frame Feather / Parquet write sizes vs the source CSV
  * memory_usage(deep=True): object strings vs pandas 3 default vs dtype_backend=pyarrow
  * column ops (nlargest, value_counts, groupby, str.contains) vs row iloc
  * DuckDB / Polars / PyArrow Table.from_pandas interop

Speaker numbers (different hardware, ~2 GB parking-tickets CSV) are recorded for
comparison only and are not reproduced on this 308 MB taxi extract.

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import gc
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

DATA_CSV = Path("/workspace/pydata-hackathon/data/row34_pyarrow/yellow_tripdata_2023-01.csv")
DATA_PQ = Path("/workspace/pydata-hackathon/data/row29_nyc_taxi/yellow_tripdata_2023-01.parquet")

N_RUNS = 3
SUB_N = 400_000
ROW_SAMPLE = 3_000
ROW_LOOP_N = 400
DT_COLS = ["tpep_pickup_datetime", "tpep_dropoff_datetime"]
NUM_COLS = [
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
    "airport_fee",
]

T0 = time.perf_counter()


def _json_safe(x):
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if x is pd.NA or x is pd.NaT:
        return None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        if np.isnan(x):
            return None
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, Path):
        return str(x)
    return x


def median_time(fn, n: int = N_RUNS, warmup: bool = False):
    if warmup:
        fn()
    times = []
    result = None
    for _ in range(n):
        gc.collect()
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return float(statistics.median(times)), [float(t) for t in times], result


def mem_mb(df: pd.DataFrame) -> float:
    return float(df.memory_usage(deep=True).sum()) / 1e6


def dtypes_map(df: pd.DataFrame) -> dict[str, str]:
    return {c: str(t) for c, t in df.dtypes.items()}


def assert_values_equal(df_c: pd.DataFrame, df_a: pd.DataFrame) -> None:
    assert df_c.shape == df_a.shape, (df_c.shape, df_a.shape)
    assert list(df_c.columns) == list(df_a.columns)
    for col in NUM_COLS:
        a = pd.to_numeric(df_c[col], errors="coerce").to_numpy(dtype="float64")
        b = pd.to_numeric(df_a[col], errors="coerce").to_numpy(dtype="float64")
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)
    flag_c = df_c["store_and_fwd_flag"].astype("string").fillna("")
    flag_a = df_a["store_and_fwd_flag"].astype("string").fillna("")
    assert (flag_c.to_numpy() == flag_a.to_numpy()).all()
    for col in DT_COLS:
        ts_c = pd.to_datetime(df_c[col], errors="coerce")
        ts_a = pd.to_datetime(df_a[col], errors="coerce")
        # Arrow infers datetime64[s]; pandas to_datetime is us/ns. Compare at 1s.
        np.testing.assert_array_equal(
            ts_c.to_numpy(dtype="datetime64[s]"),
            ts_a.to_numpy(dtype="datetime64[s]"),
        )


def draw_chart(m: dict, out: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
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
    c_pd = "#D55E00"
    c_pa = "#0072B2"
    c_fe = "#009E73"
    c_pq = "#CC79A7"
    c_obj = "#7B2D8E"
    c_def = "#E69F00"

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.0), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.10, hspace=0.10, wspace=0.06)
    fig.suptitle(
        "The PyArrow revolution in pandas   ·   NYC TLC Yellow Taxi, January 2023",
        fontsize=14,
        fontweight="bold",
        color="#1b1f24",
    )
    n_rows = m["data"]["n_rows"]
    n_str = f"{n_rows:,} trips"

    # A — full-file load times
    ax = axes[0, 0]
    load = m["full_load"]
    labels_a = ["pandas CSV\n(C engine)", "pyarrow CSV", "Feather", "Parquet\n(written)"]
    vals_a = [
        load["csv_c_median_s"],
        load["csv_pyarrow_median_s"],
        load["feather_median_s"],
        load["parquet_written_median_s"],
    ]
    colors_a = [c_pd, c_pa, c_fe, c_pq]
    bars = ax.bar(labels_a, vals_a, color=colors_a, width=0.68, edgecolor="white")
    ax.set_ylabel("Median load time (s)")
    ax.set_title(f"A   Full-file load time  ({n_str})", pad=8)
    ymax = max(vals_a) * 1.28
    ax.set_ylim(0, ymax)
    for b, v in zip(bars, vals_a):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + ymax * 0.03,
            f"{v:.3f} s",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    speedup = load["csv_c_median_s"] / load["csv_pyarrow_median_s"]
    ax.text(
        0.97,
        0.96,
        f"CSV: pyarrow {speedup:.2f}× faster than C engine\n"
        f"speaker, other file: 8.47 s to 1.5 s",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cbd5e1", alpha=0.95),
    )

    # B — file sizes, same 3.07M-row frame
    ax = axes[0, 1]
    sz = m["full_sizes"]
    labels_b = ["CSV\n(source)", "Feather\n(written)", "Parquet\n(written)"]
    vals_b = [sz["csv_mb"], sz["feather_mb"], sz["parquet_written_mb"]]
    bars = ax.bar(labels_b, vals_b, color=[c_pd, c_fe, c_pq], width=0.64, edgecolor="white")
    ax.set_ylabel("File size (MB)")
    ax.set_title(f"B   On-disk size, same {n_str} frame", pad=8)
    ymax = max(vals_b) * 1.22
    ax.set_ylim(0, ymax)
    for b, v in zip(bars, vals_b):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + ymax * 0.025,
            f"{v:.1f} MB",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    csv_over_pq = sz["csv_mb"] / sz["parquet_written_mb"]
    ax.text(
        0.97,
        0.96,
        f"CSV / Parquet = {csv_over_pq:.2f}×\n"
        f"TLC original Parquet: {sz['parquet_original_mb']:.1f} MB\n"
        f"speaker: CSV >2 GB / Feather 1.5 GB / Parquet 380 MB",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cbd5e1", alpha=0.95),
    )

    # C — memory
    ax = axes[1, 0]
    mem = m["memory"]
    labels_c = [
        "object strings\n+ NumPy cols",
        "pandas 3 default\n(str + NumPy)",
        "dtype_backend\n= pyarrow",
    ]
    vals_c = [mem["object_strings_mb"], mem["default_mb"], mem["pyarrow_backend_mb"]]
    bars = ax.bar(labels_c, vals_c, color=[c_obj, c_def, c_pa], width=0.64, edgecolor="white")
    ax.set_ylabel("In-memory footprint (MB)")
    ax.set_title(f"C   In-memory footprint  ({n_str})", pad=8)
    ymax = max(vals_c) * 1.28
    ax.set_ylim(0, ymax)
    for b, v in zip(bars, vals_c):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + ymax * 0.02,
            f"{v:.0f} MB",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    str_frac = mem["string_cols_str_mb"] / mem["string_cols_object_mb"]
    ax.text(
        0.97,
        0.97,
        f"String columns only: object {mem['string_cols_object_mb']:.0f} MB to "
        f"str {mem['string_cols_str_mb']:.0f} MB ({str_frac:.0%})\n"
        f"Full frame is mostly numerics, so total RAM only drops to "
        f"{mem['default_as_frac_of_object']:.0%}.\n"
        f"speaker, other file: 15 GB object strings to about 1/3",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cbd5e1", alpha=0.95),
    )

    # D — op ratios
    ax = axes[1, 1]
    ops = m["ops"]
    names = [
        "nlargest",
        "value_counts",
        "groupby",
        "str.contains",
        "iloc take (vectorized)",
        "scalar row iloc[i]",
    ]
    keys = [
        "nlargest",
        "value_counts",
        "groupby_mean",
        "str_contains",
        "iloc_fancy",
        "row_loop",
    ]
    ratios = [ops[k]["ratio_pa_over_default"] for k in keys]
    colors_d = [c_pa if r <= 1.08 else c_pd for r in ratios]
    y_pos = np.arange(len(names))
    bars = ax.barh(
        y_pos[::-1],
        ratios[::-1],
        color=colors_d[::-1],
        height=0.62,
        edgecolor="white",
    )
    ax.axvline(1.0, color="#334155", linewidth=1.15, linestyle="--", zorder=0)
    ax.set_yticks(y_pos[::-1], labels=names[::-1])
    ax.set_xlabel("Median time ratio  (PyArrow backend / pandas 3 default).  >1 = PyArrow slower")
    ax.set_title(f"D   Column ops vs row access  ({SUB_N:,}-row slice)", pad=8)
    xmax = max(max(ratios) * 1.48, 1.85)
    ax.set_xlim(0, xmax)
    for b, r, k in zip(bars, ratios[::-1], keys[::-1]):
        d_ms = ops[k]["default_median_ms"]
        p_ms = ops[k]["pyarrow_median_ms"]
        label = f"{r:.2f}×  ({p_ms:.1f} vs {d_ms:.1f} ms)"
        ax.text(
            r + xmax * 0.015,
            b.get_y() + b.get_height() / 2,
            label,
            va="center",
            ha="left",
            fontsize=8.5,
            clip_on=False,
        )
    ax.text(
        0.0,
        -0.22,
        f"Speaker: row lookup about 25–30% slower. This box: scalar row "
        f"{ops['row_loop']['ratio_pa_over_default']:.2f}×, "
        f"vectorized iloc {ops['iloc_fancy']['ratio_pa_over_default']:.2f}×.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color="#334155",
    )

    fig.text(
        0.5,
        -0.035,
        "Verified: pandas 3.1.2 + pyarrow 26.0.1 · 8-core CPU, OMP_NUM_THREADS=3 · "
        "median of 3 timed runs · hardware and file size differ from the talk",
        ha="center",
        va="top",
        fontsize=8,
        color="#64748b",
    )
    fig.savefig(out, dpi=160, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)


def main() -> None:
    assert DATA_CSV.exists(), DATA_CSV
    assert DATA_PQ.exists(), DATA_PQ

    csv_bytes = DATA_CSV.stat().st_size
    pq_orig_bytes = DATA_PQ.stat().st_size

    tmp = Path(tempfile.mkdtemp(prefix="row34_", dir="/tmp"))

    # Warm the page cache once so timed CSV runs are comparable.
    _ = pd.read_csv(DATA_CSV, engine="pyarrow")
    del _
    gc.collect()

    def read_c():
        return pd.read_csv(DATA_CSV, low_memory=False)

    def read_pa():
        return pd.read_csv(DATA_CSV, engine="pyarrow")

    def read_pa_backend():
        return pd.read_csv(DATA_CSV, engine="pyarrow", dtype_backend="pyarrow")

    csv_c_med, csv_c_runs, df_c = median_time(read_c)
    csv_pa_med, csv_pa_runs, df_a = median_time(read_pa)
    csv_be_med, csv_be_runs, df_be = median_time(read_pa_backend)

    n_rows, n_cols = int(df_a.shape[0]), int(df_a.shape[1])
    assert n_rows == 3_066_766
    assert n_cols == 19
    assert_values_equal(df_c, df_a)
    assert_values_equal(df_c, df_be)

    pickup_c_dtype = str(df_c["tpep_pickup_datetime"].dtype)
    pickup_a_dtype = str(df_a["tpep_pickup_datetime"].dtype)
    pickup_be_dtype = str(df_be["tpep_pickup_datetime"].dtype)
    assert df_c["tpep_pickup_datetime"].dtype.name == "str"
    assert pd.api.types.is_datetime64_any_dtype(df_a["tpep_pickup_datetime"])
    assert "timestamp" in pickup_be_dtype or "datetime" in pickup_be_dtype

    # Full-frame binary writes from the Arrow-read frame (datetimes already inferred).
    feather_full = tmp / "full.feather"
    parquet_full = tmp / "full.parquet"
    t0 = time.perf_counter()
    df_a.to_feather(feather_full)
    feather_write_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    df_a.to_parquet(parquet_full, index=False)
    parquet_write_s = time.perf_counter() - t0
    feather_bytes = feather_full.stat().st_size
    parquet_written_bytes = parquet_full.stat().st_size

    fe_med, fe_runs, _ = median_time(lambda: pd.read_feather(feather_full))
    pq_w_med, pq_w_runs, _ = median_time(lambda: pd.read_parquet(parquet_full))
    pq_o_med, pq_o_runs, df_pq = median_time(lambda: pd.read_parquet(DATA_PQ))
    assert int(df_pq.shape[0]) == n_rows

    # Same-frame 400k slice persisted as CSV / Feather / Parquet.
    sub = df_a.iloc[:SUB_N].copy()
    sub_csv = tmp / "sub.csv"
    sub_fe = tmp / "sub.feather"
    sub_pq = tmp / "sub.parquet"
    t0 = time.perf_counter()
    sub.to_csv(sub_csv, index=False)
    sub_csv_write_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    sub.to_feather(sub_fe)
    sub_fe_write_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    sub.to_parquet(sub_pq, index=False)
    sub_pq_write_s = time.perf_counter() - t0

    sub_csv_c_med, sub_csv_c_runs, _ = median_time(
        lambda: pd.read_csv(sub_csv, low_memory=False)
    )
    sub_csv_pa_med, sub_csv_pa_runs, _ = median_time(
        lambda: pd.read_csv(sub_csv, engine="pyarrow")
    )
    sub_fe_med, sub_fe_runs, _ = median_time(lambda: pd.read_feather(sub_fe))
    sub_pq_med, sub_pq_runs, _ = median_time(lambda: pd.read_parquet(sub_pq))

    # Memory: reconstruct object strings column-by-column from the C-engine frame.
    str_cols = [c for c in df_c.columns if df_c[c].dtype.name == "str"]
    obj_extra = 0.0
    str_extra = 0.0
    for c in str_cols:
        str_extra += float(df_c[c].memory_usage(deep=True))
        obj_col = df_c[c].astype(object)
        obj_extra += float(obj_col.memory_usage(deep=True))
        del obj_col
    # Replace string-column bytes in the default frame with object-column bytes.
    default_bytes = float(df_c.memory_usage(deep=True).sum())
    object_bytes = default_bytes - str_extra + obj_extra
    be_bytes = float(df_be.memory_usage(deep=True).sum())
    pa_engine_bytes = float(df_a.memory_usage(deep=True).sum())

    default_mb = default_bytes / 1e6
    object_mb = object_bytes / 1e6
    be_mb = be_bytes / 1e6
    pa_engine_mb = pa_engine_bytes / 1e6
    str_cols_default_mb = str_extra / 1e6
    str_cols_object_mb = obj_extra / 1e6

    # Ops on 400k: pandas 3 default (numpy numerics + str) vs full pyarrow backend.
    sub_default = sub.copy()
    # sub came from pyarrow engine: datetimes are datetime64, flag is str.
    # Build a "pandas 3 default-like" frame: numpy numerics + str strings.
    sub_np = pd.DataFrame({c: sub_default[c] for c in sub_default.columns})
    for c in NUM_COLS:
        sub_np[c] = pd.to_numeric(sub_np[c], errors="coerce")
    sub_np["store_and_fwd_flag"] = sub_np["store_and_fwd_flag"].astype("str")
    sub_pa = sub.convert_dtypes(dtype_backend="pyarrow")

    rng = np.random.default_rng(42)
    fancy_idx = rng.integers(0, len(sub_np), size=ROW_SAMPLE)
    loop_idx = rng.integers(0, len(sub_np), size=ROW_LOOP_N)

    def row_loop(df):
        # Rebuild full rows from a columnar frame (the speaker's slow path).
        acc = 0.0
        for i in loop_idx:
            acc += float(df.iloc[int(i)]["fare_amount"])
        return acc

    op_specs = {
        "nlargest": (
            lambda: sub_np["fare_amount"].nlargest(5),
            lambda: sub_pa["fare_amount"].nlargest(5),
        ),
        "value_counts": (
            lambda: sub_np["PULocationID"].value_counts(),
            lambda: sub_pa["PULocationID"].value_counts(),
        ),
        "groupby_mean": (
            lambda: sub_np.groupby("payment_type", observed=True)["fare_amount"].mean(),
            lambda: sub_pa.groupby("payment_type", observed=True)["fare_amount"].mean(),
        ),
        "str_contains": (
            lambda: sub_np["store_and_fwd_flag"].str.contains("Y"),
            lambda: sub_pa["store_and_fwd_flag"].str.contains("Y"),
        ),
        "iloc_fancy": (
            lambda: sub_np.iloc[fancy_idx],
            lambda: sub_pa.iloc[fancy_idx],
        ),
        "row_loop": (
            lambda: row_loop(sub_np),
            lambda: row_loop(sub_pa),
        ),
    }

    ops_out = {}
    for name, (fn_np, fn_pa) in op_specs.items():
        n_op = 5 if name != "row_loop" else 3
        med_np, runs_np, _ = median_time(fn_np, n=n_op, warmup=True)
        med_pa, runs_pa, _ = median_time(fn_pa, n=n_op, warmup=True)
        ops_out[name] = {
            "default_median_s": round(med_np, 6),
            "pyarrow_median_s": round(med_pa, 6),
            "default_median_ms": round(med_np * 1000, 4),
            "pyarrow_median_ms": round(med_pa * 1000, 4),
            "default_runs_s": [round(t, 6) for t in runs_np],
            "pyarrow_runs_s": [round(t, 6) for t in runs_pa],
            "ratio_pa_over_default": round(med_pa / med_np, 4) if med_np > 0 else None,
        }

    # Interop: PyArrow Table, Polars, DuckDB. Optional zero-copy path.
    t0 = time.perf_counter()
    table = pa.Table.from_pandas(sub_pa, preserve_index=False)
    from_pandas_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    df_round = table.to_pandas()
    to_pandas_s = time.perf_counter() - t0
    assert len(df_round) == len(sub_pa)

    import polars as pl

    t0 = time.perf_counter()
    pl_df = pl.from_pandas(sub_np)
    pl_from_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pl_back = pl_df.to_pandas()
    pl_to_s = time.perf_counter() - t0
    assert pl_df.height == len(sub_np)
    assert len(pl_back) == len(sub_np)

    import duckdb

    t0 = time.perf_counter()
    duck_full_n = int(
        duckdb.sql(
            f"SELECT count(*) FROM read_parquet('{DATA_PQ.as_posix()}')"
        ).fetchall()[0][0]
    )
    duck_full_s = time.perf_counter() - t0
    assert duck_full_n == n_rows
    t0 = time.perf_counter()
    duck_avg = float(duckdb.sql("SELECT avg(fare_amount) FROM sub_np").fetchall()[0][0])
    duck_from_df_s = time.perf_counter() - t0
    pandas_avg = float(sub_np["fare_amount"].mean())
    assert abs(duck_avg - pandas_avg) < 1e-6

    t0 = time.perf_counter()
    pl_scan_n = pl.scan_parquet(str(DATA_PQ)).select(pl.len()).collect().item()
    pl_scan_s = time.perf_counter() - t0
    assert int(pl_scan_n) == n_rows

    # Speaker-cited numbers (not reproduced; different file + hardware).
    speaker = {
        "csv_pandas_s": 8.47,
        "csv_pyarrow_s": 1.5,
        "csv_pre_pandas_3_1_s": 100,
        "csv_size": ">2 GB",
        "feather_size": "1.5 GB",
        "parquet_size": "380 MB",
        "object_strings_ram": "15 GB",
        "pyarrow_strings_ram_note": "about one-third",
        "row_lookup_slower_pct": "25-30%",
        "dataset_note": "Speaker used a large parking-tickets CSV, not this taxi extract.",
    }

    runtime_s = time.perf_counter() - T0

    metrics = {
        "talk": "Reuven M. Lerner — The PyArrow revolution in pandas (PyData Global 2026)",
        "pandas_version": pd.__version__,
        "pyarrow_version": pa.__version__,
        "polars_version": pl.__version__,
        "duckdb_version": duckdb.__version__,
        "n_runs": N_RUNS,
        "timing_note": "Median of 3 runs after one pyarrow CSV warmup (page cache warm). Shared 8-core CPU, OMP_NUM_THREADS=3.",
        "data": {
            "csv_path": str(DATA_CSV),
            "parquet_original_path": str(DATA_PQ),
            "n_rows": n_rows,
            "n_cols": n_cols,
            "columns": list(df_a.columns),
            "csv_bytes": csv_bytes,
            "csv_mb": round(csv_bytes / 1e6, 3),
            "real_open_source": True,
            "source": "NYC TLC Yellow Taxi trip records, January 2023",
        },
        "full_load": {
            "csv_c_median_s": round(csv_c_med, 4),
            "csv_c_runs_s": [round(t, 4) for t in csv_c_runs],
            "csv_pyarrow_median_s": round(csv_pa_med, 4),
            "csv_pyarrow_runs_s": [round(t, 4) for t in csv_pa_runs],
            "csv_pyarrow_backend_median_s": round(csv_be_med, 4),
            "csv_pyarrow_backend_runs_s": [round(t, 4) for t in csv_be_runs],
            "csv_speedup_pyarrow_over_c": round(csv_c_med / csv_pa_med, 4),
            "feather_median_s": round(fe_med, 4),
            "feather_runs_s": [round(t, 4) for t in fe_runs],
            "parquet_written_median_s": round(pq_w_med, 4),
            "parquet_written_runs_s": [round(t, 4) for t in pq_w_runs],
            "parquet_original_median_s": round(pq_o_med, 4),
            "parquet_original_runs_s": [round(t, 4) for t in pq_o_runs],
            "feather_write_s": round(feather_write_s, 4),
            "parquet_write_s": round(parquet_write_s, 4),
        },
        "datetime_inference": {
            "pandas_c_pickup_dtype": pickup_c_dtype,
            "pyarrow_engine_pickup_dtype": pickup_a_dtype,
            "pyarrow_backend_pickup_dtype": pickup_be_dtype,
            "pyarrow_infers_datetime_without_parse_dates": True,
            "pandas_c_keeps_string_without_parse_dates": True,
        },
        "full_sizes": {
            "csv_bytes": csv_bytes,
            "csv_mb": round(csv_bytes / 1e6, 3),
            "feather_bytes": feather_bytes,
            "feather_mb": round(feather_bytes / 1e6, 3),
            "parquet_written_bytes": parquet_written_bytes,
            "parquet_written_mb": round(parquet_written_bytes / 1e6, 3),
            "parquet_original_bytes": pq_orig_bytes,
            "parquet_original_mb": round(pq_orig_bytes / 1e6, 3),
            "csv_over_parquet_written": round(csv_bytes / parquet_written_bytes, 3),
            "csv_over_feather": round(csv_bytes / feather_bytes, 3),
            "feather_over_parquet_written": round(feather_bytes / parquet_written_bytes, 3),
        },
        "subset_400k": {
            "n_rows": SUB_N,
            "write_csv_s": round(sub_csv_write_s, 4),
            "write_feather_s": round(sub_fe_write_s, 4),
            "write_parquet_s": round(sub_pq_write_s, 4),
            "csv_bytes": sub_csv.stat().st_size,
            "csv_mb": round(sub_csv.stat().st_size / 1e6, 3),
            "feather_bytes": sub_fe.stat().st_size,
            "feather_mb": round(sub_fe.stat().st_size / 1e6, 3),
            "parquet_bytes": sub_pq.stat().st_size,
            "parquet_mb": round(sub_pq.stat().st_size / 1e6, 3),
            "load_csv_c_median_s": round(sub_csv_c_med, 4),
            "load_csv_c_runs_s": [round(t, 4) for t in sub_csv_c_runs],
            "load_csv_pyarrow_median_s": round(sub_csv_pa_med, 4),
            "load_csv_pyarrow_runs_s": [round(t, 4) for t in sub_csv_pa_runs],
            "load_feather_median_s": round(sub_fe_med, 4),
            "load_feather_runs_s": [round(t, 4) for t in sub_fe_runs],
            "load_parquet_median_s": round(sub_pq_med, 4),
            "load_parquet_runs_s": [round(t, 4) for t in sub_pq_runs],
            "csv_over_parquet": round(sub_csv.stat().st_size / sub_pq.stat().st_size, 3),
        },
        "memory": {
            "n_rows": n_rows,
            "string_columns": str_cols,
            "object_strings_mb": round(object_mb, 3),
            "default_mb": round(default_mb, 3),
            "pyarrow_engine_mb": round(pa_engine_mb, 3),
            "pyarrow_backend_mb": round(be_mb, 3),
            "string_cols_object_mb": round(str_cols_object_mb, 3),
            "string_cols_str_mb": round(str_cols_default_mb, 3),
            "string_cols_str_as_frac_of_object": round(str_cols_default_mb / str_cols_object_mb, 4),
            "default_as_frac_of_object": round(default_mb / object_mb, 4),
            "backend_as_frac_of_default": round(be_mb / default_mb, 4),
            "dtypes_default": dtypes_map(df_c),
            "dtypes_pyarrow_engine": dtypes_map(df_a),
            "dtypes_pyarrow_backend": dtypes_map(df_be),
        },
        "ops": {
            "n_rows": SUB_N,
            "row_sample": ROW_SAMPLE,
            "row_loop_n": ROW_LOOP_N,
            **ops_out,
        },
        "interop": {
            "pyarrow_table_from_pandas_s": round(from_pandas_s, 4),
            "pyarrow_table_to_pandas_s": round(to_pandas_s, 4),
            "pyarrow_roundtrip_rows": int(len(df_round)),
            "polars_from_pandas_s": round(pl_from_s, 4),
            "polars_to_pandas_s": round(pl_to_s, 4),
            "polars_scan_parquet_count": int(pl_scan_n),
            "polars_scan_parquet_s": round(pl_scan_s, 4),
            "duckdb_parquet_count": duck_full_n,
            "duckdb_parquet_count_s": round(duck_full_s, 4),
            "duckdb_query_pandas_df_s": round(duck_from_df_s, 4),
            "duckdb_avg_fare": round(duck_avg, 6),
            "pandas_avg_fare": round(pandas_avg, 6),
        },
        "assertions": {
            "engines_equal_values": True,
            "n_rows": n_rows,
            "pyarrow_datetime_inference": True,
        },
        "speaker_cited": speaker,
        "not_reproduced": [
            "Speaker CSV load 8.47 s → 1.5 s (and pre-3.1 ~100 s) used a different, ~2 GB file on different hardware.",
            "Speaker on-disk sizes CSV >2 GB / Feather 1.5 GB / Parquet 380 MB are from that file, not this 322 MB taxi CSV.",
            "Speaker RAM 15 GB object strings → ~1/3 is from that file; this taxi extract is hundreds of MB.",
            "dtype_backend='pyarrow' is still documented as experimental in pandas.",
        ],
        "chart_png": str(ART / "row34_pyarrow_pandas.png"),
        "runtime_s": round(runtime_s, 4),
    }

    chart_path = ART / "row34_pyarrow_pandas.png"
    draw_chart(metrics, chart_path)
    metrics["runtime_s"] = round(time.perf_counter() - T0, 4)

    (ART / "level2_metrics.json").write_text(json.dumps(_json_safe(metrics), indent=2))

    # Cleanup large temp files.
    for p in tmp.glob("*"):
        try:
            p.unlink()
        except OSError:
            pass
    try:
        tmp.rmdir()
    except OSError:
        pass

    print("=== Level 2: NYC TLC Yellow Taxi Jan 2023 × PyArrow ===")
    print(f"rows={n_rows:,} cols={n_cols}  csv={csv_bytes/1e6:.1f} MB")
    print(
        f"CSV load median: C {csv_c_med:.3f}s  pyarrow {csv_pa_med:.3f}s  "
        f"({csv_c_med/csv_pa_med:.2f}×)  backend {csv_be_med:.3f}s"
    )
    print(
        f"Full sizes: CSV {csv_bytes/1e6:.1f} MB  Feather {feather_bytes/1e6:.1f} MB  "
        f"Parquet written {parquet_written_bytes/1e6:.1f} MB  original Parquet {pq_orig_bytes/1e6:.1f} MB"
    )
    print(
        f"Full load median: Feather {fe_med:.3f}s  Parquet written {pq_w_med:.3f}s  "
        f"original Parquet {pq_o_med:.3f}s"
    )
    print(
        f"Memory: object-str {object_mb:.1f} MB  default {default_mb:.1f} MB  "
        f"pyarrow backend {be_mb:.1f} MB"
    )
    print(
        f"Row access ratio pa/default: iloc {ops_out['iloc_fancy']['ratio_pa_over_default']:.2f}×  "
        f"loop {ops_out['row_loop']['ratio_pa_over_default']:.2f}×"
    )
    print(f"DuckDB parquet count {duck_full_n:,} in {duck_full_s:.3f}s")
    print(f"Wrote {ART / 'level2_metrics.json'}")
    print(f"Wrote {chart_path}")
    print(f"Elapsed {metrics['runtime_s']:.3f}s")


if __name__ == "__main__":
    main()
