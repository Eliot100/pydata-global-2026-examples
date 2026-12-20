#!/usr/bin/env python3
"""Level 2 — NYC TLC Yellow Taxi January 2023, NL-to-SQL walkthrough on disk.

Talk: Zulfian, "From Messy CSV to Natural-Language Insights" (PyData Global 2026).

Real data: /workspace/pydata-hackathon/data/row29_nyc_taxi/yellow_tripdata_2023-01.parquet
(~3.07M rows). DuckDB reads the Parquet on disk; pandas only holds small results
except in the explicit full-load benchmark.

No Ollama / no generative LLM on this box. Schema fills are recorded stand-ins.
The speaker's Granite 4.1 3B vs Mistral 7B vs 20B cloud comparison is
reported-by-speaker only.

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from nl_pipeline import (
    ANALYZERS,
    build_sql,
    choose_chart,
    choose_granularity,
    count_numeric_predicates,
    default_aggregation,
    needs_filter_column_clarification,
    normalize_count,
    route_analyzer,
    run_sql,
    substitution_guard,
)

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

DATA = Path(
    "/workspace/pydata-hackathon/data/row29_nyc_taxi/yellow_tripdata_2023-01.parquet"
)
PARQUET = str(DATA)

WALKTHROUGH_Q = "trend of fare amount over time grouped by payment type 2 and 4"
AGE_SALARY_Q = "correlation between age and salary"
COUNT_Q = "top 15 PULocationID by how many records"
TWO_FILTER_Q = "filter rows with fare_amount greater than 50 and trip_distance less than 1"

PAYMENT_LABEL = {0: "0 (void/flex)", 1: "1 (card)", 2: "2 (cash)", 3: "3 (no charge)", 4: "4 (dispute)"}


def rss_kb() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def duck(sql: str, con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    own = con is None
    if own:
        con = duckdb.connect()
    try:
        return con.execute(sql).fetchdf()
    finally:
        if own:
            con.close()


def data_quality(con: duckdb.DuckDBPyConnection) -> dict:
    row = duck(
        f"""
        SELECT
          COUNT(*) AS n_rows,
          SUM(CASE WHEN year(tpep_pickup_datetime)=2008 THEN 1 ELSE 0 END) AS pickup_y2008,
          SUM(CASE WHEN year(tpep_pickup_datetime)=2022 THEN 1 ELSE 0 END) AS pickup_y2022,
          SUM(CASE WHEN year(tpep_pickup_datetime)=2023 THEN 1 ELSE 0 END) AS pickup_y2023,
          SUM(CASE WHEN year(tpep_pickup_datetime)=2023
                    AND month(tpep_pickup_datetime)<>1 THEN 1 ELSE 0 END) AS pickup_2023_not_jan,
          SUM(CASE WHEN year(tpep_dropoff_datetime)=2009 THEN 1 ELSE 0 END) AS dropoff_y2009,
          SUM(CASE WHEN fare_amount < 0 THEN 1 ELSE 0 END) AS neg_fare,
          SUM(CASE WHEN fare_amount = 0 THEN 1 ELSE 0 END) AS zero_fare,
          SUM(CASE WHEN trip_distance = 0 THEN 1 ELSE 0 END) AS zero_distance,
          SUM(CASE WHEN trip_distance < 0 THEN 1 ELSE 0 END) AS neg_distance,
          SUM(CASE WHEN passenger_count IS NULL THEN 1 ELSE 0 END) AS null_passenger,
          SUM(CASE WHEN passenger_count = 0 THEN 1 ELSE 0 END) AS zero_passenger,
          SUM(CASE WHEN total_amount < 0 THEN 1 ELSE 0 END) AS neg_total,
          SUM(CASE WHEN tpep_dropoff_datetime < tpep_pickup_datetime THEN 1 ELSE 0 END)
              AS dropoff_before_pickup,
          SUM(CASE WHEN payment_type=0 THEN 1 ELSE 0 END) AS payment_type_0,
          MIN(tpep_pickup_datetime) AS min_pickup,
          MAX(tpep_pickup_datetime) AS max_pickup,
          MAX(trip_distance) AS max_trip_distance,
          MAX(fare_amount) AS max_fare_amount,
          corr(trip_distance, fare_amount) AS corr_distance_fare_raw
        FROM '{PARQUET}'
        """,
        con,
    ).iloc[0]
    schema = pq.read_schema(PARQUET)
    out = {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in row.items()}
    for k, v in list(out.items()):
        if isinstance(v, (np.floating,)) and float(v).is_integer():
            out[k] = int(v)
        elif hasattr(v, "item"):
            out[k] = v.item()
        elif hasattr(v, "isoformat"):
            out[k] = v.isoformat()
    out["n_columns"] = len(schema.names)
    out["column_names"] = list(schema.names)
    out["file_mb"] = round(DATA.stat().st_size / 1e6, 3)
    plausible = duck(
        f"""
        SELECT corr(trip_distance, fare_amount) AS r, COUNT(*) AS n
        FROM '{PARQUET}'
        WHERE trip_distance BETWEEN 0.1 AND 100
          AND fare_amount BETWEEN 0 AND 500
        """,
        con,
    ).iloc[0]
    out["corr_distance_fare_raw"] = float(out["corr_distance_fare_raw"])
    out["corr_distance_fare_plausible"] = float(plausible["r"])
    out["n_plausible_distance_fare"] = int(plausible["n"])
    out["max_trip_distance"] = float(out["max_trip_distance"])
    out["max_fare_amount"] = float(out["max_fare_amount"])
    return out


def payment_breakdown(con: duckdb.DuckDBPyConnection) -> list[dict]:
    df = duck(
        f"""
        SELECT payment_type, COUNT(*) AS n, SUM(fare_amount) AS fare_sum
        FROM '{PARQUET}' GROUP BY 1 ORDER BY 1
        """,
        con,
    )
    rows = []
    for r in df.itertuples(index=False):
        rows.append(
            {
                "payment_type": int(r.payment_type),
                "label": PAYMENT_LABEL.get(int(r.payment_type), str(int(r.payment_type))),
                "n": int(r.n),
                "fare_sum": float(r.fare_sum),
            }
        )
    return rows


def walkthrough(con: duckdb.DuckDBPyConnection) -> dict:
    """Reproduce the speaker's taxi question, including the 172-row pandas resample."""
    analyzer = route_analyzer(WALKTHROUGH_Q)
    assert analyzer == "trend"

    raw_fill = {
        "measure": "fare_amount",
        "time_column": "tpep_pickup_datetime",
        "group_by": "payment_type",
        "aggregation": None,
        "filter_column": None,
        "filter_values": [2, 4],
    }
    spec = default_aggregation(dict(raw_fill), analyzer)
    assert needs_filter_column_clarification(spec) is True
    # User answers "use payment_type" — the tool does not guess.
    spec["filter_column"] = "payment_type"
    spec["aggregation"] = "sum"
    chart = choose_chart(analyzer)
    assert chart == "line"

    n_trip = int(
        duck(
            f"SELECT COUNT(*) FROM '{PARQUET}' WHERE payment_type IN (2,4)",
            con,
        ).iloc[0, 0]
    )
    gran = choose_granularity(n_trip, analyzer)
    assert gran["ask_user"] is True
    assert n_trip > 500_000

    daily = duck(
        f"""
        SELECT date_trunc('day', tpep_pickup_datetime) AS period,
               payment_type, SUM(fare_amount) AS fare, COUNT(*) AS n
        FROM '{PARQUET}'
        WHERE payment_type IN (2, 4)
        GROUP BY 1, 2
        ORDER BY 1, 2
        """,
        con,
    )
    monthly = duck(
        f"""
        SELECT date_trunc('month', tpep_pickup_datetime) AS period,
               payment_type, SUM(fare_amount) AS fare, COUNT(*) AS n
        FROM '{PARQUET}'
        WHERE payment_type IN (2, 4)
        GROUP BY 1, 2
        ORDER BY 1, 2
        """,
        con,
    )

    # Old path: pandas resample fills months with zeros (speaker: 172 rows).
    # Two endpoints per payment type produce the same monthly index as the full series.
    bounds = duck(
        f"""
        SELECT payment_type,
               min(tpep_pickup_datetime) AS tmin,
               max(tpep_pickup_datetime) AS tmax,
               COUNT(*) AS n
        FROM '{PARQUET}'
        WHERE payment_type IN (2, 4)
        GROUP BY 1
        ORDER BY 1
        """,
        con,
    )
    by_pt: dict[int, int] = {}
    n_resample = 0
    for r in bounds.itertuples(index=False):
        s = pd.Series([0.0, 1.0], index=pd.DatetimeIndex([r.tmin, r.tmax]))
        n_bins = int(len(s.resample("ME").sum()))
        by_pt[int(r.payment_type)] = n_bins
        n_resample += n_bins
    n_nonzero = int(len(monthly))
    n_zero_fill = n_resample - n_nonzero

    first = monthly.iloc[0]
    assert int(first["period"].year) == 2008, first
    years_in_monthly = sorted({int(p.year) for p in monthly["period"]})
    assert 2008 in years_in_monthly and 2022 in years_in_monthly

    monthly_rows = []
    for r in monthly.itertuples(index=False):
        monthly_rows.append(
            {
                "period": r.period.strftime("%Y-%m"),
                "payment_type": int(r.payment_type),
                "n": int(r.n),
                "fare": float(r.fare),
            }
        )

    return {
        "question": WALKTHROUGH_Q,
        "analyzer": analyzer,
        "raw_fill_missing_filter_column": True,
        "clarifying_question": "Filter values [2, 4] have no column. Use payment_type?",
        "user_confirmed_filter_column": "payment_type",
        "chart_type_by_code": chart,
        "n_trip_level": n_trip,
        "too_many_for_line_chart": gran["ask_user"],
        "n_daily_day_x_pt": int(len(daily)),
        "n_monthly_duckdb": int(len(monthly)),
        "n_monthly_pandas_resample": n_resample,
        "n_monthly_zero_filled": n_zero_fill,
        "n_monthly_nonzero": n_nonzero,
        "pandas_resample_rows_by_payment_type": by_pt,
        "first_monthly_period": monthly_rows[0]["period"],
        "years_in_monthly": years_in_monthly,
        "dirty_dates_left_in_output": True,
        "monthly": monthly_rows,
        "speaker_reported_monthly_rows": 172,
        "speaker_reported_trip_level": "more than half a million",
    }


def analyzer_suite(con: duckdb.DuckDBPyConnection) -> dict:
    """Six real DuckDB queries + the three recorded failure/fix demos."""
    columns = list(pq.read_schema(PARQUET).names)

    recorded = {
        COUNT_Q: (
            "summary",
            {"group_by": "PULocationID", "measure": "count", "aggregation": None, "top_n": 15},
        ),
        WALKTHROUGH_Q: (
            "trend",
            {
                "measure": "fare_amount",
                "time_column": "tpep_pickup_datetime",
                "group_by": "payment_type",
                "aggregation": "sum",
                "filter_column": "payment_type",
                "filter_values": [2, 4],
                "granularity": "month",
            },
        ),
        TWO_FILTER_Q: (
            "filter",
            {"column": "fare_amount", "op": ">", "value": 50},
        ),
        "compare mean fare_amount by VendorID": (
            "compare",
            {"group_by": "VendorID", "measure": "fare_amount", "aggregation": "mean"},
        ),
        "distribution of trip_distance": (
            "distribution",
            {"measure": "trip_distance", "bins": 8},
        ),
        "correlation between trip_distance and fare_amount": (
            "correlation",
            {"column_a": "trip_distance", "column_b": "fare_amount"},
        ),
        AGE_SALARY_Q: (
            "correlation",
            {"column_a": "trip_distance", "column_b": "fare_amount"},
        ),
    }

    results = []
    for question, (expected, raw) in recorded.items():
        analyzer = route_analyzer(question)
        assert analyzer == expected, (question, analyzer, expected)
        spec = default_aggregation(normalize_count(dict(raw)), analyzer)
        guard = substitution_guard(question, spec, columns)
        n_pred = count_numeric_predicates(question)
        dropped = analyzer == "filter" and n_pred >= 2
        t0 = time.perf_counter()
        status = "ok"
        payload: dict = {}
        if question == AGE_SALARY_Q:
            assert guard.ok is False and guard.substituted is True
            sql_u = build_sql(analyzer, spec, PARQUET)
            unguarded = duck(sql_u, con)
            payload = {
                "unguarded_r": float(unguarded["r"].iloc[0]),
                "unguarded_n": int(unguarded["n"].iloc[0]),
                "substituted_columns": guard.filled_columns,
                "requested_missing": guard.requested_missing,
            }
            status = "guard_rejected"
        else:
            gran = spec.get("granularity")
            sql = build_sql(analyzer, spec, PARQUET, granularity=gran)
            df = duck(sql, con)
            payload = {"n_result": int(len(df))}
            if analyzer == "correlation":
                payload["r"] = float(df["r"].iloc[0])
                payload["n"] = int(df["n"].iloc[0])
            if analyzer == "filter":
                payload["n_matching"] = int(df["n"].iloc[0])
            if dropped:
                status = "executed_dropped_clause"
                payload["numeric_predicates_in_question"] = n_pred
                payload["kept"] = f"{spec['column']} {spec['op']} {spec['value']}"
                payload["dropped"] = "trip_distance < 1"
        elapsed = round(time.perf_counter() - t0, 4)
        results.append(
            {
                "question": question,
                "analyzer": analyzer,
                "status": status,
                "guard_ok": guard.ok,
                "chart_type_by_code": choose_chart(analyzer),
                "elapsed_s": elapsed,
                **payload,
                "normalizer": spec.get("_normalizer"),
            }
        )

    covered = sorted({r["analyzer"] for r in results})
    assert set(covered) == set(ANALYZERS), covered
    count_row = next(r for r in results if r["question"] == COUNT_Q)
    assert count_row["normalizer"] == "moved_count_from_measure_to_aggregation"
    return {"n": len(results), "analyzers_covered": covered, "queries": results}


def _isolated_agg(kind: str) -> dict:
    """Run the monthly PT 2/4 aggregation in a fresh process so RSS is comparable."""
    script = r"""
import json, os, resource, time
os.environ.setdefault("OMP_NUM_THREADS", "3")
parquet = os.environ["ROW29_PARQUET"]
kind = os.environ["ROW29_KIND"]

def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

rss0 = rss_mb()
t0 = time.perf_counter()
if kind == "duckdb":
    import duckdb
    df = duckdb.connect().execute(f'''
        SELECT date_trunc('month', tpep_pickup_datetime) AS period,
               payment_type, SUM(fare_amount) AS fare, COUNT(*) AS n
        FROM '{parquet}'
        WHERE payment_type IN (2, 4)
        GROUP BY 1, 2
        ORDER BY 1, 2
    ''').fetchdf()
    out = {
        "kind": kind,
        "s": time.perf_counter() - t0,
        "load_s": None,
        "groupby_s": None,
        "n_result": int(len(df)),
        "n_loaded": None,
        "fare_sum": float(df["fare"].sum()),
        "rss0_mb": rss0,
        "rss_peak_mb": rss_mb(),
    }
elif kind == "pandas":
    import pandas as pd
    pdf = pd.read_parquet(parquet)
    load_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    sub = pdf.loc[pdf["payment_type"].isin([2, 4]),
                  ["tpep_pickup_datetime", "payment_type", "fare_amount"]].copy()
    sub["period"] = sub["tpep_pickup_datetime"].dt.to_period("M").dt.to_timestamp()
    g = (sub.groupby(["period", "payment_type"], observed=True)
           .agg(fare=("fare_amount", "sum"), n=("fare_amount", "size"))
           .reset_index())
    out = {
        "kind": kind,
        "s": time.perf_counter() - t0,
        "load_s": load_s,
        "groupby_s": time.perf_counter() - t1,
        "n_result": int(len(g)),
        "n_loaded": int(len(pdf)),
        "fare_sum": float(g["fare"].sum()),
        "rss0_mb": rss0,
        "rss_peak_mb": rss_mb(),
    }
else:
    raise SystemExit("bad kind")
print(json.dumps(out))
"""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "3"
    env["ROW29_PARQUET"] = PARQUET
    env["ROW29_KIND"] = kind
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=90,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"isolated {kind} failed: {proc.stderr[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def pandas_vs_duckdb() -> dict:
    """Same monthly PT 2/4 aggregation: pandas full load vs DuckDB on disk.

    Each path runs in a fresh subprocess so ru_maxrss is not contaminated by
    earlier queries in this process.
    """
    ddb = _isolated_agg("duckdb")
    pdf = _isolated_agg("pandas")
    assert ddb["n_result"] == pdf["n_result"], (ddb, pdf)
    assert abs(ddb["fare_sum"] - pdf["fare_sum"]) / max(abs(ddb["fare_sum"]), 1.0) < 1e-8
    duck_s = float(ddb["s"])
    pandas_s = float(pdf["s"])
    return {
        "n_rows_pandas_loaded": pdf["n_loaded"],
        "duckdb_query_s": round(duck_s, 4),
        "pandas_load_s": round(float(pdf["load_s"]), 4),
        "pandas_groupby_s": round(float(pdf["groupby_s"]), 4),
        "pandas_total_s": round(pandas_s, 4),
        "speedup_total_vs_duckdb": round(pandas_s / duck_s, 3) if duck_s > 0 else None,
        "duckdb_rss_peak_mb": round(float(ddb["rss_peak_mb"]), 1),
        "pandas_rss_peak_mb": round(float(pdf["rss_peak_mb"]), 1),
        "rss_ratio_pandas_over_duckdb": round(
            float(pdf["rss_peak_mb"]) / max(float(ddb["rss_peak_mb"]), 0.1), 2
        ),
        "fare_sum_check": ddb["fare_sum"],
        "n_monthly_rows": ddb["n_result"],
        "note": (
            "Fresh subprocess per path. pandas materialises all 3.07M rows; "
            "DuckDB keeps the scan on disk and returns 6 rows."
        ),
    }


def render_chart(metrics: dict) -> Path:
    """Four-panel publication figure for the community deck."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.usetex": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 11.2), dpi=160)
    fig.suptitle(
        "From messy CSV to NL insights — NYC TLC Yellow Taxi, January 2023",
        fontweight="bold",
        y=0.985,
    )

    wt = metrics["walkthrough"]
    dq = metrics["data_quality"]
    bench = metrics["pandas_vs_duckdb"]

    # ── A. Walkthrough row-count funnel ──────────────────────────────────
    ax = axes[0, 0]
    steps = [
        f"Full Parquet\n({dq['n_columns']} cols)",
        "Filter payment\ntype 2 or 4\n(trip-level)",
        "Monthly pandas\nresample\n(zero-fill)",
        "Monthly DuckDB\n(no empty months)",
    ]
    values = [
        dq["n_rows"],
        wt["n_trip_level"],
        wt["n_monthly_pandas_resample"],
        wt["n_monthly_duckdb"],
    ]
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
    y = np.arange(len(steps))[::-1]
    ax.barh(y, values, color=colors, height=0.62, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(steps)
    ax.set_xscale("log")
    ax.set_xlabel("rows returned (log scale)")
    ax.set_title("A.  Walkthrough: code chooses granularity, not the model")
    ax.set_xlim(1, max(values) * 8)
    ax.grid(axis="x", linestyle=":", alpha=0.5, which="both", zorder=0)
    labels = [
        f"{dq['n_rows']:,}",
        f"{wt['n_trip_level']:,}  (too many for a line)",
        f"{wt['n_monthly_pandas_resample']:,}  ({wt['n_monthly_zero_filled']} zeros)",
        f"{wt['n_monthly_duckdb']:,}  (2008-12 is row 1)",
    ]
    for yi, val, lab in zip(y, values, labels):
        ax.text(val * 1.12, yi, lab, va="center", ha="left", fontsize=9)

    # ── B. Monthly observed counts, dirty dates visible ──────────────────
    ax = axes[0, 1]
    months = sorted({r["period"] for r in wt["monthly"]})
    pt2 = {r["period"]: r["n"] for r in wt["monthly"] if r["payment_type"] == 2}
    pt4 = {r["period"]: r["n"] for r in wt["monthly"] if r["payment_type"] == 4}
    x = np.arange(len(months))
    w = 0.36
    dirty = [m.startswith("2008") or m.startswith("2022") for m in months]
    c2 = ["#E45756" if d else "#4C78A8" for d in dirty]
    c4 = ["#E45756" if d else "#F58518" for d in dirty]
    v2 = [pt2.get(m) if pt2.get(m) else np.nan for m in months]
    v4 = [pt4.get(m) if pt4.get(m) else np.nan for m in months]
    ax.bar(x - w / 2, v2, w, color=c2, zorder=2)
    ax.bar(x + w / 2, v4, w, color=c4, zorder=2)
    # Overlay zero-height PT4 as absent (already 0).
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(months)
    ax.set_ylabel("trips (log scale)")
    ax.set_xlabel("pickup month  ·  red = year is not 2023")
    ax.set_title("B.  Dirty dates stay in the monthly result")
    ax.set_ylim(1, 2.0e6)
    ax.grid(axis="y", linestyle=":", alpha=0.5, which="both", zorder=0)
    ax.bar(0, 0, color="#4C78A8", label="type 2 cash (2023)")
    ax.bar(0, 0, color="#F58518", label="type 4 dispute (2023)")
    ax.bar(0, 0, color="#E45756", label="pickup year 2008 / 2022")
    ax.legend(
        loc="upper left",
        frameon=True,
        fancybox=False,
        edgecolor="#dddddd",
        framealpha=0.95,
        fontsize=8.5,
    )
    for i, m in enumerate(months):
        n2 = pt2.get(m, 0)
        n4 = pt4.get(m, 0)
        if n2:
            ax.text(i - w / 2, n2 * 1.25, f"{n2:,}", ha="center", va="bottom", fontsize=8)
        if n4:
            ax.text(i + w / 2, n4 * 1.25, f"{n4:,}", ha="center", va="bottom", fontsize=8)

    # ── C. Data-quality inventory ────────────────────────────────────────
    ax = axes[1, 0]
    dq_items = [
        ("pickup year 2008", dq["pickup_y2008"], "#E45756"),
        ("pickup year 2022", dq["pickup_y2022"], "#E45756"),
        ("pickup 2023 not January", dq["pickup_2023_not_jan"], "#E45756"),
        ("dropoff year 2009", dq["dropoff_y2009"], "#E45756"),
        ("dropoff before pickup", dq["dropoff_before_pickup"], "#F58518"),
        ("negative fare_amount", dq["neg_fare"], "#4C78A8"),
        ("zero fare_amount", dq["zero_fare"], "#4C78A8"),
        ("zero trip_distance", dq["zero_distance"], "#4C78A8"),
        ("null passenger_count", dq["null_passenger"], "#54A24B"),
        ("passenger_count = 0", dq["zero_passenger"], "#54A24B"),
        ("negative total_amount", dq["neg_total"], "#4C78A8"),
        ("payment_type = 0", dq["payment_type_0"], "#9D755D"),
    ]
    labels_c = [k for k, _, _ in dq_items]
    vals_c = [v for _, v, _ in dq_items]
    cols_c = [c for _, _, c in dq_items]
    y = np.arange(len(dq_items))[::-1]
    ax.barh(y, vals_c, color=cols_c, height=0.7, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels_c)
    ax.set_xscale("log")
    ax.set_xlabel("row count (log scale)")
    ax.set_title("C.  Quality issues kept as data, not conversion errors")
    ax.set_xlim(0.8, max(vals_c) * 10)
    ax.grid(axis="x", linestyle=":", alpha=0.5, which="both", zorder=0)
    for yi, v in zip(y, vals_c):
        ax.text(v * 1.15, yi, f"{v:,}", va="center", ha="left", fontsize=8.5)

    # ── D. pandas full load vs DuckDB on disk ────────────────────────────
    ax = axes[1, 1]
    # Two clusters: wall time (s) and peak RSS (MB) from isolated subprocesses.
    time_vals = [bench["duckdb_query_s"], bench["pandas_total_s"]]
    rss_vals = [bench["duckdb_rss_peak_mb"], bench["pandas_rss_peak_mb"]]
    x_time = np.array([0.0, 1.0])
    x_rss = np.array([3.0, 4.0])
    c_pair = ["#54A24B", "#F58518"]
    bars_t = ax.bar(x_time, time_vals, color=c_pair, width=0.7, zorder=2)
    ax.set_ylabel("seconds")
    ax.set_ylim(0, max(time_vals) * 1.45)
    ax2 = ax.twinx()
    bars_r = ax2.bar(x_rss, rss_vals, color=c_pair, width=0.7, zorder=2)
    ax2.set_ylabel("peak RSS (MB)")
    ax2.set_ylim(0, max(rss_vals) * 1.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax.set_xticks([0, 1, 3, 4])
    ax.set_xticklabels(
        ["DuckDB\ntime", "pandas\ntime", "DuckDB\npeak RSS", "pandas\npeak RSS"]
    )
    ax.set_title(
        f"D.  pandas vs DuckDB on disk  "
        f"({bench['speedup_total_vs_duckdb']:.1f}× time, "
        f"{bench['rss_ratio_pandas_over_duckdb']:.1f}× peak RSS)"
    )
    ax.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    for b, t in zip(bars_t, time_vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(time_vals) * 0.04,
            f"{t:.2f} s",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for b, m in zip(bars_r, rss_vals):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(rss_vals) * 0.04,
            f"{m:.0f} MB",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.subplots_adjust(left=0.15, right=0.92, top=0.91, bottom=0.09, hspace=0.40, wspace=0.40)
    n_dirty = dq["pickup_y2008"] + dq["pickup_y2022"]
    fig.text(
        0.015,
        0.012,
        "Q: trend of fare amount over time grouped by payment type 2 and 4.  "
        "Keyword → trend.  Filter values with no column → ASK payment_type.  No LLM executed.\n"
        f"File labelled January 2023; {n_dirty} pickups are 2008/2022 (leave them).  "
        "Panel D: fresh subprocess per path — pandas holding the whole file is the wrong compute path.",
        fontsize=8.5,
        va="bottom",
        ha="left",
        color="#222222",
    )

    path = ART / "row29_messy_csv_nl_insights.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def extra_failure_panel(metrics: dict) -> Path:
    """Compact extra figure: the three deterministic layers the model does not own."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "text.usetex": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(12.4, 4.6), dpi=150)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.set_title(
        "Deterministic layers around a schema-filling model (no LLM executed here)",
        fontweight="bold",
        loc="left",
        pad=8,
    )
    boxes = [
        (0.2, 1.3, 3.6, 2.4, "#E8F1FA", "1. Keyword router", "Six analyzers, fixed phrases.\nUnknown input (a receipt) is\nrejected before any schema fill."),
        (4.2, 1.3, 3.6, 2.4, "#FDEBD0", "2. Normalizers", "measure='count' is moved to\naggregation. Chart type and\ntime grain are filled in code."),
        (8.2, 1.3, 3.6, 2.4, "#F8D7DA", "3. Guards / clarify", "age vs salary on taxi data →\nrefuse substitution.\nFilter values, no column → ASK."),
    ]
    for x, y, w, h, color, title, body in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                facecolor=color,
                edgecolor="#333333",
                linewidth=1.0,
            )
        )
        ax.text(x + 0.18, y + h - 0.38, title, fontsize=11, fontweight="bold", va="top")
        ax.text(x + 0.18, y + h - 0.85, body, fontsize=9, va="top")
    suite = metrics["analyzer_suite"]
    age = next(q for q in suite["queries"] if q["question"] == AGE_SALARY_Q)
    ax.text(
        0.2,
        0.85,
        f"Unguarded age/salary would have returned corr(trip_distance, fare_amount) = "
        f"{age['unguarded_r']:.3f} on n = {age['unguarded_n']:,} with no error. "
        "Multi-condition numeric filters can still drop a clause with no warning.",
        fontsize=9,
        va="top",
    )
    path = ART / "row29_guards_and_normalizers.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    t0 = time.perf_counter()
    assert DATA.exists(), DATA
    con = duckdb.connect()

    dq = data_quality(con)
    assert dq["n_rows"] == 3_066_766, dq["n_rows"]
    assert dq["n_columns"] == 19
    assert dq["pickup_y2008"] == 2
    assert dq["pickup_y2022"] == 36

    pays = payment_breakdown(con)
    wt = walkthrough(con)
    assert wt["n_monthly_pandas_resample"] == 172, wt["n_monthly_pandas_resample"]
    assert wt["n_trip_level"] == 565_538, wt["n_trip_level"]

    suite = analyzer_suite(con)
    con.close()

    bench = pandas_vs_duckdb()

    metrics = {
        "talk": "Zulfian — From Messy CSV to Natural-Language Insights — PyData Global 2026",
        "dataset": {
            "name": "NYC TLC Yellow Taxi trip records, January 2023",
            "path": PARQUET,
            "source": "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page",
        },
        "llm_executed": False,
        "speaker_model_comparison_not_reproduced": {
            "claim": (
                "IBM Granite 4.1 3B via Ollama beat a 20B cloud model on structured "
                "output and beat Mistral 7B free-form prompts that collapsed when the "
                "dataset changed"
            ),
            "status": "reported-by-speaker only; no LLM ran on this box",
        },
        "data_quality": dq,
        "payment_type": pays,
        "walkthrough": wt,
        "analyzer_suite": suite,
        "pandas_vs_duckdb": bench,
        "privacy_boundary": "only column names would reach an LLM; rows stay on disk",
        "runtime_s": None,
    }

    chart = render_chart(metrics)
    extra = extra_failure_panel(metrics)
    metrics["chart_png"] = chart.name
    metrics["extra_png"] = extra.name
    metrics["runtime_s"] = round(time.perf_counter() - t0, 4)

    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    print("=== Level 2 deep dive: NYC TLC Yellow Taxi 2023-01 ===")
    print(f"rows={dq['n_rows']:,} cols={dq['n_columns']} file_mb={dq['file_mb']}")
    print(
        f"dirty pickup years: 2008={dq['pickup_y2008']} 2022={dq['pickup_y2022']} "
        f"2023={dq['pickup_y2023']}"
    )
    print(
        f"walkthrough '{WALKTHROUGH_Q}' → {wt['n_trip_level']:,} trip-level rows; "
        f"pandas monthly resample={wt['n_monthly_pandas_resample']} "
        f"({wt['n_monthly_zero_filled']} zeros); "
        f"DuckDB monthly={wt['n_monthly_duckdb']}; first={wt['first_monthly_period']}"
    )
    print(
        f"pandas vs duckdb: duck={bench['duckdb_query_s']}s  "
        f"pandas_total={bench['pandas_total_s']}s  "
        f"speedup={bench['speedup_total_vs_duckdb']}×  "
        f"rss_peak_mb duck={bench['duckdb_rss_peak_mb']} pandas={bench['pandas_rss_peak_mb']}"
    )
    age = next(q for q in suite["queries"] if q["question"] == AGE_SALARY_Q)
    print(
        f"age vs salary GUARD rejected; unguarded r="
        f"{age['unguarded_r']:.4f} on substituted {age['substituted_columns']}"
    )
    print(f"wrote {out}")
    print(f"wrote {chart}")
    print(f"wrote {extra}")
    print(f"runtime_s={metrics['runtime_s']}")


if __name__ == "__main__":
    main()
