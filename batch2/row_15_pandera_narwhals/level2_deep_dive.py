#!/usr/bin/env python3
"""Level 2 — one taxi DataFrameSchema across pandas / Polars / PyArrow / Ibis.

Talk: Deepyaman Datta, "One backend to validate them all — Pandera and Narwhals"
(PyData Global 2026). Video: https://www.youtube.com/watch?v=Z05Up_U4do0

The same schema (fare_amount > 0, trip_distance >= 0, passenger_count in
[1, 6], payment_type in {1,2,3,4,5,6}, total_amount > 0) runs on 500,000
real NYC TLC Yellow Taxi trips (Jan 2024 parquet, 2,964,624 rows on disk)
under native vs Narwhals backends. We measure:

  * validation latency on a passing clean slice vs the dirty slice
  * drop_invalid_rows surviving-row parity across all four engines
  * in-engine failure_cases type (Ibis stays an Ibis table under Narwhals)
  * code-footprint from the talk: 2,700 / 2,100 / 3,300 native lines vs
    51 (PyArrow) / 64 (DataFusion) registering the shared backend

Run: /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import warnings

import ibis
import ibis.expr.datatypes as dt
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import pyarrow as pa
from matplotlib.patches import Patch
from pandera import set_config
from pandera.config import ValidationDepth
from pandera.errors import SchemaError, SchemaErrors

import pandera.ibis as pai
import pandera.pandas as papd
import pandera.polars as papl
import pandera.pyarrow as papya

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/yellow_tripdata_2024-01.parquet")
TRIPS_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet"

N_SLICE = 500_000
COLS = [
    "fare_amount",
    "trip_distance",
    "passenger_count",
    "payment_type",
    "total_amount",
]
PASSENGERS = [1, 2, 3, 4, 5, 6]
PAYMENTS = [1, 2, 3, 4, 5, 6]

PAL = {
    "native": "#0072B2",
    "narwhals": "#009E73",
    "dirty": "#D55E00",
    "clean": "#56B4E9",
    "gold": "#E69F00",
    "purple": "#CC79A7",
    "ink": "#111111",
    "muted": "#5B6168",
    "fill": "#F4F7FB",
    "light": "#D9E6F2",
}


def type_name(obj: Any) -> str:
    if obj is None:
        return "None"
    mod, name = type(obj).__module__, type(obj).__name__
    if "ibis.expr.types.relations" in mod:
        return "ibis.Table"
    if "polars.lazyframe" in mod:
        return "polars.LazyFrame"
    if "polars.dataframe" in mod:
        return "polars.DataFrame"
    if mod.startswith("pyarrow"):
        return "pyarrow.Table"
    if "pandas" in mod:
        return f"pandas.{name}"
    return f"{mod}.{name}"


def is_pandas_frame(obj: Any) -> bool:
    return type(obj).__name__ == "DataFrame" and "pandas" in type(obj).__module__


def materialize_n(obj: Any) -> int:
    if hasattr(obj, "collect") and "polars.lazyframe" in type(obj).__module__:
        return int(obj.collect().height)
    if hasattr(obj, "height"):
        return int(obj.height)
    if hasattr(obj, "num_rows"):
        return int(obj.num_rows)
    if hasattr(obj, "count") and "ibis" in type(obj).__module__:
        return int(obj.count().execute())
    return int(len(obj))


def configure(*, narwhals: bool) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Re-registered pandera backends after use_narwhals_backend changed",
        )
        set_config(
            use_narwhals_backend=narwhals,
            validation_depth=ValidationDepth.SCHEMA_AND_DATA,
        )


def taxi_filter_expr() -> pl.Expr:
    return (
        (pl.col("fare_amount") > 0)
        & (pl.col("trip_distance") >= 0)
        & (pl.col("passenger_count").is_in(PASSENGERS))
        & (pl.col("payment_type").is_in(PAYMENTS))
        & (pl.col("total_amount") > 0)
    )


def pandas_schema(*, drop: bool = False) -> papd.DataFrameSchema:
    return papd.DataFrameSchema(
        {
            "fare_amount": papd.Column(float, papd.Check.gt(0)),
            "trip_distance": papd.Column(float, papd.Check.ge(0)),
            "passenger_count": papd.Column("int64", papd.Check.isin(PASSENGERS)),
            "payment_type": papd.Column("int64", papd.Check.isin(PAYMENTS)),
            "total_amount": papd.Column(float, papd.Check.gt(0)),
        },
        drop_invalid_rows=drop,
    )


def polars_schema(*, drop: bool = False) -> papl.DataFrameSchema:
    return papl.DataFrameSchema(
        {
            "fare_amount": papl.Column(pl.Float64, papl.Check.gt(0)),
            "trip_distance": papl.Column(pl.Float64, papl.Check.ge(0)),
            "passenger_count": papl.Column(pl.Int64, papl.Check.isin(PASSENGERS)),
            "payment_type": papl.Column(pl.Int64, papl.Check.isin(PAYMENTS)),
            "total_amount": papl.Column(pl.Float64, papl.Check.gt(0)),
        },
        drop_invalid_rows=drop,
    )


def pyarrow_schema(*, drop: bool = False) -> papya.DataFrameSchema:
    return papya.DataFrameSchema(
        {
            "fare_amount": papya.Column(pa.float64(), papya.Check.gt(0)),
            "trip_distance": papya.Column(pa.float64(), papya.Check.ge(0)),
            "passenger_count": papya.Column(pa.int64(), papya.Check.isin(PASSENGERS)),
            "payment_type": papya.Column(pa.int64(), papya.Check.isin(PAYMENTS)),
            "total_amount": papya.Column(pa.float64(), papya.Check.gt(0)),
        },
        drop_invalid_rows=drop,
    )


def ibis_schema(*, drop: bool = False, fare_only: bool = False) -> pai.DataFrameSchema:
    if fare_only:
        return pai.DataFrameSchema(
            {"fare_amount": pai.Column(dt.float64, pai.Check.gt(0))}
        )
    return pai.DataFrameSchema(
        {
            "fare_amount": pai.Column(dt.float64, pai.Check.gt(0)),
            "trip_distance": pai.Column(dt.float64, pai.Check.ge(0)),
            "passenger_count": pai.Column(dt.int64, pai.Check.isin(PASSENGERS)),
            "payment_type": pai.Column(dt.int64, pai.Check.isin(PAYMENTS)),
            "total_amount": pai.Column(dt.float64, pai.Check.gt(0)),
        },
        drop_invalid_rows=drop,
    )


def time_validate(schema, frame, *, lazy: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        out = schema.validate(frame, lazy=lazy)
        elapsed = time.perf_counter() - t0
        return {
            "passed": True,
            "seconds": round(elapsed, 6),
            "output_type": type_name(out),
            "failure_cases_type": None,
            "forced_to_pandas": False,
        }
    except SchemaErrors as err:
        elapsed = time.perf_counter() - t0
        fc = err.failure_cases
        return {
            "passed": False,
            "seconds": round(elapsed, 6),
            "output_type": None,
            "failure_cases_type": type_name(fc),
            "forced_to_pandas": is_pandas_frame(fc),
            "error_type": "SchemaErrors",
            "n_schema_errors": len(err.schema_errors),
        }
    except SchemaError as err:
        elapsed = time.perf_counter() - t0
        fc = err.failure_cases
        return {
            "passed": False,
            "seconds": round(elapsed, 6),
            "output_type": None,
            "failure_cases_type": type_name(fc),
            "forced_to_pandas": is_pandas_frame(fc),
            "error_type": "SchemaError",
        }
    except Exception as err:  # noqa: BLE001
        elapsed = time.perf_counter() - t0
        return {
            "passed": False,
            "seconds": round(elapsed, 6),
            "output_type": None,
            "failure_cases_type": None,
            "forced_to_pandas": False,
            "error_type": type(err).__name__,
            "message": str(err).split("\n")[0][:240],
        }


def time_drop(schema, frame) -> dict[str, Any]:
    t0 = time.perf_counter()
    out = schema.validate(frame, lazy=True)
    elapsed = time.perf_counter() - t0
    t1 = time.perf_counter()
    n = materialize_n(out)
    materialize_s = time.perf_counter() - t1
    return {
        "seconds": round(elapsed, 6),
        "materialize_seconds": round(materialize_s, 6),
        "n_kept": n,
        "output_type": type_name(out),
    }


def full_file_census() -> dict[str, Any]:
    lf = pl.scan_parquet(str(DATA)).select(COLS)
    n_full = int(lf.select(pl.len()).collect().item())
    n_valid = int(lf.filter(taxi_filter_expr()).select(pl.len()).collect().item())
    stats = lf.select(
        (pl.col("fare_amount") <= 0).sum().alias("fare_le_0"),
        (pl.col("trip_distance") < 0).sum().alias("distance_lt_0"),
        pl.col("passenger_count").is_null().sum().alias("passenger_null"),
        (pl.col("passenger_count") == 0).sum().alias("passenger_0"),
        (~pl.col("passenger_count").is_in(PASSENGERS)).sum().alias("passenger_not_1_6"),
        (~pl.col("payment_type").is_in(PAYMENTS)).sum().alias("payment_not_1_6"),
        (pl.col("total_amount") <= 0).sum().alias("total_le_0"),
    ).collect()
    row = stats.row(0, named=True)
    return {
        "path": str(DATA),
        "url": TRIPS_URL,
        "n_rows_full": n_full,
        "n_valid_full": n_valid,
        "n_invalid_full": n_full - n_valid,
        "anomaly_counts": {k: int(v) for k, v in row.items()},
    }


def run_engines(dirty_pl: pl.DataFrame, clean_pl: pl.DataFrame) -> dict[str, Any]:
    dirty_pd = dirty_pl.to_pandas()
    clean_pd = clean_pl.to_pandas()
    dirty_pa = dirty_pl.to_arrow()
    clean_pa = clean_pl.to_arrow()
    dirty_ib = ibis.memtable(dirty_pd)
    clean_ib = ibis.memtable(clean_pd)
    dirty_lf = dirty_pl.lazy()
    clean_lf = clean_pl.lazy()

    engines = {
        "pandas": {
            "schema": pandas_schema,
            "dirty": dirty_pd,
            "clean": clean_pd,
            "native_is_narwhals": False,
        },
        "polars_lazy": {
            "schema": polars_schema,
            "dirty": dirty_lf,
            "clean": clean_lf,
            "native_is_narwhals": False,
        },
        "pyarrow": {
            "schema": pyarrow_schema,
            "dirty": dirty_pa,
            "clean": clean_pa,
            "native_is_narwhals": True,  # talk: 51-line register, no native logic
        },
        "ibis": {
            "schema": ibis_schema,
            "dirty": dirty_ib,
            "clean": clean_ib,
            "native_is_narwhals": False,
        },
    }

    # Warm backends so timing is not dominated by first registration.
    configure(narwhals=False)
    pandas_schema().validate(clean_pd.head(8))
    configure(narwhals=True)
    pandas_schema().validate(clean_pd.head(8))

    results: dict[str, Any] = {}
    for engine, spec in engines.items():
        results[engine] = {"native_is_narwhals": spec["native_is_narwhals"]}
        for narwhals_on in (False, True):
            configure(narwhals=narwhals_on)
            tag = "narwhals" if narwhals_on else "native"
            schema_fn = spec["schema"]
            clean = time_validate(schema_fn(), spec["clean"], lazy=True)
            dirty = time_validate(schema_fn(), spec["dirty"], lazy=True)
            dropped = time_drop(schema_fn(drop=True), spec["dirty"])
            results[engine][tag] = {
                "clean": clean,
                "dirty": dirty,
                "drop_invalid_rows": dropped,
            }

        if engine == "ibis":
            # Mixed-dtype SchemaErrors concat can raise on Ibis Narwhals.
            # A single-check schema is the talk's failure-cases demonstration:
            # native -> pandas; Narwhals -> ibis.Table still sitting in DuckDB.
            for narwhals_on in (False, True):
                configure(narwhals=narwhals_on)
                tag = "narwhals" if narwhals_on else "native"
                t0 = time.perf_counter()
                try:
                    ibis_schema(fare_only=True).validate(dirty_ib, lazy=True)
                    fare: dict[str, Any] = {"passed": True, "seconds": round(time.perf_counter() - t0, 6)}
                except SchemaErrors as err:
                    fc = err.failure_cases
                    fare = {
                        "passed": False,
                        "seconds": round(time.perf_counter() - t0, 6),
                        "failure_cases_type": type_name(fc),
                        "forced_to_pandas": is_pandas_frame(fc),
                        "error_type": "SchemaErrors",
                    }
                    if is_pandas_frame(fc):
                        fare["pandas_rows_pulled"] = int(fc.shape[0])
                    elif type_name(fc) == "ibis.Table":
                        t1 = time.perf_counter()
                        fare["in_engine_count"] = int(fc.count().execute())
                        fare["in_engine_count_seconds"] = round(time.perf_counter() - t1, 6)
                results[engine][tag]["fare_amount_failure_cases"] = fare
    return results


def assert_parity(results: dict[str, Any], n_truth: int) -> list[str]:
    passed: list[str] = []
    kept = []
    for engine, payload in results.items():
        for tag in ("native", "narwhals"):
            n = payload[tag]["drop_invalid_rows"]["n_kept"]
            assert n == n_truth, f"{engine}/{tag} kept {n}, truth {n_truth}"
            kept.append(n)
            assert payload[tag]["clean"]["passed"] is True, f"{engine}/{tag} clean failed"
        passed.append(f"{engine}: drop_invalid_rows native==narwhals=={n_truth}")

    ibis_native_fc = results["ibis"]["native"]["fare_amount_failure_cases"]
    ibis_nw_fc = results["ibis"]["narwhals"]["fare_amount_failure_cases"]
    assert ibis_native_fc["failure_cases_type"] == "pandas.DataFrame", ibis_native_fc
    assert ibis_native_fc["forced_to_pandas"] is True
    assert ibis_nw_fc["failure_cases_type"] == "ibis.Table", ibis_nw_fc
    assert ibis_nw_fc["forced_to_pandas"] is False
    passed.append("Ibis failure_cases: native pandas pull vs Narwhals in-engine table")

    pa_native = results["pyarrow"]["native"]["dirty"]["failure_cases_type"]
    pa_nw = results["pyarrow"]["narwhals"]["dirty"]["failure_cases_type"]
    assert pa_native == "pyarrow.Table" and pa_nw == "pyarrow.Table"
    passed.append("PyArrow is Narwhals-only: failure_cases stay pyarrow.Table")

    pl_native = results["polars_lazy"]["native"]["dirty"]["failure_cases_type"]
    pl_nw = results["polars_lazy"]["narwhals"]["dirty"]["failure_cases_type"]
    assert pl_native == "polars.DataFrame" and pl_nw == "polars.DataFrame"
    passed.append("Polars failure_cases stay polars.DataFrame (not pandas)")
    return passed


def render_figure(
    results: dict[str, Any],
    census: dict[str, Any],
    n_dirty: int,
    n_clean: int,
    path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    fig = plt.figure(figsize=(16.6, 12.2), dpi=180, facecolor="white")
    gs = fig.add_gridspec(
        2, 2, hspace=0.70, wspace=0.30, left=0.07, right=0.985, top=0.84, bottom=0.12
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "One Pandera schema, four engines  —  native backends vs Narwhals",
        fontweight="bold",
        fontsize=14.4,
        color=PAL["ink"],
        y=0.975,
    )
    fig.text(
        0.50,
        0.928,
        "NYC TLC Yellow Taxi Jan 2024   ·   "
        f"full file {census['n_rows_full']:,} trips   ·   "
        f"timed slice {n_dirty:,} rows ({n_clean:,} pass the schema)   ·   "
        "pandera 0.37.1 + narwhals 2.31.0",
        ha="center",
        va="center",
        fontsize=8.7,
        color=PAL["muted"],
    )

    engine_order = ["pandas", "polars_lazy", "pyarrow", "ibis"]
    engine_labels = ["pandas", "Polars LazyFrame", "PyArrow Table", "Ibis / DuckDB"]

    # A — latency
    x = range(len(engine_order))
    width = 0.18
    series = [
        ("native", "clean", PAL["clean"], -1.5, "native clean"),
        ("native", "dirty", PAL["native"], -0.5, "native dirty"),
        ("narwhals", "clean", PAL["narwhals"], 0.5, "Narwhals clean"),
        ("narwhals", "dirty", PAL["dirty"], 1.5, "Narwhals dirty"),
    ]
    ymax = 0.0
    handles_a = []
    for tag, split, color, offset, label in series:
        vals = [
            max(results[eng][tag][split]["seconds"], 1e-6) * 1000.0
            for eng in engine_order
        ]
        ymax = max(ymax, max(vals))
        xs = [i + offset * width for i in x]
        bars = ax_a.bar(xs, vals, width=width, color=color, zorder=3, label=label)
        handles_a.append(bars)
        for bar, v in zip(bars, vals):
            ax_a.annotate(
                f"{v:.0f}" if v >= 10 else f"{v:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=PAL["ink"],
            )
    ax_a.set_xticks(list(x))
    ax_a.set_xticklabels(engine_labels, fontweight="bold", fontsize=8.4)
    ax_a.set_ylabel("validate()  (ms, log)", fontweight="bold")
    ax_a.set_yscale("log")
    ax_a.set_ylim(5, ymax * 3.2)
    ax_a.set_title("A. Validation latency — clean pass vs dirty fail", fontweight="bold", loc="left", pad=10)
    ax_a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        fontsize=7.6,
        frameon=False,
        ncol=4,
        handlelength=1.2,
        columnspacing=1.1,
    )

    # B — drop_invalid_rows parity
    native_kept = [results[e]["native"]["drop_invalid_rows"]["n_kept"] for e in engine_order]
    nw_kept = [results[e]["narwhals"]["drop_invalid_rows"]["n_kept"] for e in engine_order]
    xs = list(range(len(engine_order)))
    b1 = ax_b.bar([i - 0.18 for i in xs], native_kept, 0.34, color=PAL["native"], zorder=3, label="native")
    b2 = ax_b.bar([i + 0.18 for i in xs], nw_kept, 0.34, color=PAL["narwhals"], zorder=3, label="Narwhals")
    ax_b.axhline(n_clean, color=PAL["gold"], lw=1.8, ls="--", zorder=4)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(engine_labels, fontweight="bold", fontsize=8.4)
    ax_b.set_ylabel("rows kept", fontweight="bold")
    ax_b.set_ylim(0, max(native_kept + nw_kept) * 1.22)
    ax_b.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax_b.set_title(
        f"B. drop_invalid_rows parity  —  all keep {n_clean:,} of {n_dirty:,}",
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax_b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        fontsize=7.6,
        frameon=False,
        ncol=2,
        handlelength=1.2,
    )
    # One label per engine (native == Narwhals); sitting above the pair.
    for i, v in enumerate(native_kept):
        ax_b.annotate(
            f"{int(v):,}",
            xy=(i, v),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=PAL["ink"],
        )

    # C — failure_cases return type
    ax_c.set_axis_off()
    ax_c.set_title("C. failure_cases stay in-engine under Narwhals", fontweight="bold", loc="left", pad=8)
    table_rows = [
        ["engine", "native backend", "Narwhals backend", "pulled to pandas?"],
        [
            "pandas",
            results["pandas"]["native"]["dirty"]["failure_cases_type"],
            results["pandas"]["narwhals"]["dirty"]["failure_cases_type"],
            "eager pandas either way",
        ],
        [
            "Polars LazyFrame",
            results["polars_lazy"]["native"]["dirty"]["failure_cases_type"],
            results["polars_lazy"]["narwhals"]["dirty"]["failure_cases_type"],
            "no — stays Polars",
        ],
        [
            "PyArrow Table",
            results["pyarrow"]["native"]["dirty"]["failure_cases_type"],
            results["pyarrow"]["narwhals"]["dirty"]["failure_cases_type"],
            "no — Narwhals-only backend",
        ],
        [
            "Ibis / DuckDB",
            results["ibis"]["native"]["fare_amount_failure_cases"]["failure_cases_type"],
            results["ibis"]["narwhals"]["fare_amount_failure_cases"]["failure_cases_type"],
            "native YES  /  Narwhals NO",
        ],
    ]
    table = ax_c.table(
        cellText=table_rows[1:],
        colLabels=table_rows[0],
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)
    table.scale(1.05, 2.05)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#D0D7DE")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor("#1F4E79")
            cell.set_text_props(color="white", fontweight="bold", fontsize=8.0)
        elif r == 4:
            # Ibis row is the talk's punchline.
            cell.set_facecolor("#E8F5EE" if c in (2, 3) else "#FDECE4" if c == 1 else "#F7FBFF")
            cell.set_text_props(fontweight="bold" if c in (1, 2, 3) else "normal")
        else:
            cell.set_facecolor("#F7FBFF" if r % 2 else "white")
    ax_c.text(
        0.5,
        -0.08,
        "Native Ibis materialises failing warehouse rows as pandas.  "
        "Narwhals returns an Ibis table — count / head stay in DuckDB.",
        transform=ax_c.transAxes,
        ha="center",
        va="top",
        fontsize=8.0,
        color=PAL["muted"],
    )

    # D — code footprint (talk numbers at the 0.32-era shared-backend pitch)
    names = ["Polars\nnative", "Ibis\nnative", "PySpark\nnative", "PyArrow\nregister", "DataFusion\nregister"]
    lines = [2700, 2100, 3300, 51, 64]
    colors = [PAL["native"], PAL["native"], PAL["native"], PAL["narwhals"], PAL["narwhals"]]
    bars = ax_d.bar(names, lines, color=colors, width=0.72, zorder=3)
    ax_d.set_yscale("log")
    ax_d.set_ylabel("lines of Python (talk, ~0.32)", fontweight="bold")
    ax_d.set_title("D. Write once: 8,100 native lines vs 51 / 64 registers", fontweight="bold", loc="left", pad=10)
    ax_d.set_ylim(20, 12000)
    for bar, v in zip(bars, lines):
        ax_d.annotate(
            f"{v:,}",
            xy=(bar.get_x() + bar.get_width() / 2, v),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color=PAL["ink"],
        )
    ax_d.legend(
        handles=[
            Patch(facecolor=PAL["native"], label="hand-written backend + API  (~8,100 lines, 3 dialects)"),
            Patch(facecolor=PAL["narwhals"], label="register shared Narwhals backend  (14 checks, once)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        fontsize=7.6,
        frameon=False,
        ncol=1,
        handlelength=1.2,
    )

    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> int:
    print("NYC TLC Yellow Taxi — one schema, four engines, native vs Narwhals")
    print(f"parquet: {DATA}")
    t_load = time.perf_counter()
    census = full_file_census()
    dirty_pl = pl.scan_parquet(str(DATA)).select(COLS).head(N_SLICE).collect()
    clean_pl = dirty_pl.filter(taxi_filter_expr())
    print(
        f"full file {census['n_rows_full']:,}  valid {census['n_valid_full']:,}  "
        f"invalid {census['n_invalid_full']:,}  "
        f"slice {dirty_pl.height:,}  clean {clean_pl.height:,}  "
        f"load {time.perf_counter() - t_load:.3f}s"
    )
    print("anomalies (full file):", census["anomaly_counts"])

    t_run = time.perf_counter()
    results = run_engines(dirty_pl, clean_pl)
    print(f"engine matrix {time.perf_counter() - t_run:.3f}s")

    n_truth = int(clean_pl.height)
    passed = assert_parity(results, n_truth)
    for line in passed:
        print(f"  PASS  {line}")

    png = ART / "row15_pandera_narwhals.png"
    render_figure(results, census, int(dirty_pl.height), n_truth, png)
    print(f"wrote {png}")

    metrics = {
        "talk": "Deepyaman Datta — One backend to validate them all — Pandera and Narwhals",
        "video": "https://www.youtube.com/watch?v=Z05Up_U4do0",
        "libraries": {
            "pandera": "0.37.1",
            "narwhals": "2.31.0",
            "polars": "2.2.0",
            "ibis": "12.0.0",
            "pyarrow": "26.0.1",
            "pandas": "3.1.2",
            "duckdb": "2.0.1",
        },
        "config_api": {
            "set_config": "pandera.set_config(use_narwhals_backend=True)",
            "env": "PANDERA_USE_NARWHALS_BACKEND=True",
        },
        "schema": {
            "fare_amount": "> 0",
            "trip_distance": ">= 0",
            "passenger_count": "isin([1, 2, 3, 4, 5, 6])",
            "payment_type": "isin([1, 2, 3, 4, 5, 6])",
            "total_amount": "> 0",
        },
        "dataset": census,
        "slice": {
            "n_dirty": int(dirty_pl.height),
            "n_clean": n_truth,
            "n_invalid": int(dirty_pl.height) - n_truth,
        },
        "engines": results,
        "parity_passed": passed,
        "drop_invalid_rows_kept": n_truth,
        "code_footprint_talk": {
            "polars_native_lines": 2700,
            "ibis_native_lines": 2100,
            "pyspark_native_lines": 3300,
            "native_total_lines": 8100,
            "pyarrow_register_lines": 51,
            "datafusion_register_lines": 64,
            "builtin_checks_written_once": 14,
        },
        "chart": "artifacts/row15_pandera_narwhals.png",
    }
    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(metrics, indent=2, default=str) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
