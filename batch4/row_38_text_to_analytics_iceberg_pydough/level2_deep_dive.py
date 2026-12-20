#!/usr/bin/env python3
"""Level 2 — NYC TLC Yellow Taxi + zones in a local PyIceberg warehouse + PyDough.

Real open-source data: 500,000 stride-sampled trips from yellow_tripdata_2023-01
(3,066,766 rows) and 265 TLC taxi zones. PyDough knowledge graph with named
relationships pickup_zone / dropoff_zone. Compile-time rejection of undefined
relationships vs raw SQL that silently runs. Real PyIceberg file min/max and
partition pruning. Join-order cost via materialised DuckDB intermediates.

BodoSQL / aisuite are not installed: DuckDB executes SQL; the LLM step is a
deterministic text→PyDough stand-in; Calcite runtime join filters are demonstrated
by pushing discovered LocationIDs into a PyIceberg scan.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pydough
from pyiceberg.expressions import GreaterThan, In, LessThanOrEqual
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.transforms import IdentityTransform
from pyiceberg.types import DoubleType, LongType, NestedField, StringType

from local_iceberg_catalog import LocalSqliteCatalog

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

DATA_TRIPS = Path("/workspace/pydata-hackathon/data/row29_nyc_taxi/yellow_tripdata_2023-01.parquet")
DATA_ZONES = Path("/workspace/pydata-hackathon/data/taxi_zone_lookup.csv")
N_TAKE = 500_000
AIRPORT_SERVICE = ("Airports", "EWR")
FARE_CUT = 25.0
DAY_CUT = 10
LOC_BUCKET_WIDTH = 50

TAXI_GRAPH = [
    {
        "name": "Taxi",
        "version": "V2",
        "collections": [
            {
                "name": "trips",
                "type": "simple table",
                "table path": "trips",
                "unique properties": ["key"],
                "description": "NYC TLC Yellow Taxi trips, January 2023 sample.",
                "properties": [
                    {"name": "key", "type": "table column", "column name": "trip_id", "data type": "numeric"},
                    {"name": "vendor_id", "type": "table column", "column name": "vendor_id", "data type": "numeric"},
                    {"name": "pickup_day", "type": "table column", "column name": "pickup_day", "data type": "numeric"},
                    {"name": "passenger_count", "type": "table column", "column name": "passenger_count", "data type": "numeric"},
                    {"name": "trip_distance", "type": "table column", "column name": "trip_distance", "data type": "numeric"},
                    {"name": "pulocation_id", "type": "table column", "column name": "pulocation_id", "data type": "numeric"},
                    {"name": "dolocation_id", "type": "table column", "column name": "dolocation_id", "data type": "numeric"},
                    {"name": "payment_type", "type": "table column", "column name": "payment_type", "data type": "numeric"},
                    {"name": "fare_amount", "type": "table column", "column name": "fare_amount", "data type": "numeric"},
                    {"name": "tip_amount", "type": "table column", "column name": "tip_amount", "data type": "numeric"},
                    {"name": "total_amount", "type": "table column", "column name": "total_amount", "data type": "numeric"},
                ],
            },
            {
                "name": "zones",
                "type": "simple table",
                "table path": "zones",
                "unique properties": ["key"],
                "description": "TLC taxi zone lookup (LocationID, Borough, Zone, service_zone).",
                "properties": [
                    {"name": "key", "type": "table column", "column name": "location_id", "data type": "numeric"},
                    {"name": "name", "type": "table column", "column name": "name", "data type": "string",
                     "sample values": ["JFK Airport", "LaGuardia Airport", "Newark Airport", "East Village"]},
                    {"name": "borough", "type": "table column", "column name": "borough", "data type": "string",
                     "sample values": ["Manhattan", "Queens", "Brooklyn", "Bronx", "EWR"]},
                    {"name": "service_zone", "type": "table column", "column name": "service_zone", "data type": "string",
                     "sample values": ["Yellow Zone", "Boro Zone", "Airports", "EWR"]},
                ],
            },
        ],
        "relationships": [
            {
                "name": "pickup_zone",
                "type": "simple join",
                "parent collection": "trips",
                "child collection": "zones",
                "singular": True,
                "keys": {"pulocation_id": ["key"]},
                "description": "Taxi zone where the trip was picked up.",
            },
            {
                "name": "pickup_trips",
                "type": "reverse",
                "original parent": "trips",
                "original property": "pickup_zone",
                "singular": False,
                "description": "Trips picked up in this zone.",
            },
            {
                "name": "dropoff_zone",
                "type": "simple join",
                "parent collection": "trips",
                "child collection": "zones",
                "singular": True,
                "keys": {"dolocation_id": ["key"]},
                "description": "Taxi zone where the trip was dropped off.",
            },
            {
                "name": "dropoff_trips",
                "type": "reverse",
                "original parent": "trips",
                "original property": "dropoff_zone",
                "singular": False,
                "description": "Trips dropped off in this zone.",
            },
        ],
        "additional definitions": [
            "A high_tip trip has tip_amount > 0.2 * fare_amount and fare_amount > 0.",
            "An airport_trip is a trip whose pickup_zone.service_zone is Airports or EWR (JFK, LaGuardia, Newark).",
        ],
    }
]


# Deterministic stand-in for aisuite / pydough-analytics.
VALID_QUERIES: dict[str, str] = {
    "Q1_top_pickup_zones": """
result = zones.CALCULATE(
    zone_name=name,
    borough=borough,
    n_trips=COUNT(pickup_trips),
    avg_tip=AVG(pickup_trips.tip_amount),
).TOP_K(5, by=n_trips.DESC())
""",
    "Q2_airport_pickups": """
result = zones.WHERE(ISIN(service_zone, ["Airports", "EWR"])).CALCULATE(
    zone_name=name,
    n_pickups=COUNT(pickup_trips),
    avg_fare=AVG(pickup_trips.fare_amount),
)
""",
    "Q3_high_tip_manhattan": """
result = zones.WHERE(borough == "Manhattan").CALCULATE(
    zone_name=name,
    n_high_tip=COUNT(pickup_trips.WHERE((fare_amount > 0) & (tip_amount > 0.2 * fare_amount))),
    avg_high_tip=AVG(pickup_trips.WHERE((fare_amount > 0) & (tip_amount > 0.2 * fare_amount)).tip_amount),
).TOP_K(5, by=n_high_tip.DESC())
""",
    "Q4_queens_to_manhattan": """
result = zones.WHERE(borough == "Queens").CALCULATE(
    zone_name=name,
    n_to_manhattan=COUNT(pickup_trips.WHERE(dropoff_zone.borough == "Manhattan")),
    total_fare=SUM(pickup_trips.WHERE(dropoff_zone.borough == "Manhattan").fare_amount),
).TOP_K(5, by=n_to_manhattan.DESC())
""",
    "Q5_credit_dropoffs": """
result = zones.CALCULATE(
    zone_name=name,
    borough=borough,
    n_credit=COUNT(dropoff_trips.WHERE(payment_type == 1)),
    avg_dist=AVG(dropoff_trips.WHERE(payment_type == 1).trip_distance),
).TOP_K(5, by=n_credit.DESC())
""",
    "Q6_group_passengers": """
result = zones.CALCULATE(
    zone_name=name,
    borough=borough,
    n_group=COUNT(pickup_trips.WHERE(passenger_count >= 4)),
).TOP_K(5, by=n_group.DESC())
""",
    "Q7_long_queens_manhattan": """
result = trips.WHERE(
    (pickup_zone.borough == "Queens") & (dropoff_zone.borough == "Manhattan")
).CALCULATE(
    fare=fare_amount,
    dist=trip_distance,
    pickup=pickup_zone.name,
    dropoff=dropoff_zone.name,
).TOP_K(5, by=fare.DESC())
""",
}

INVALID_QUERIES: dict[str, str] = {
    "X1_zones.vendors": "result = zones.CALCULATE(x=COUNT(vendors))",
    "X2_trips.driver": "result = trips.driver",
    "X3_trips.customers": "result = trips.CALCULATE(name=customers.name)",
}

# Raw SQL that is valid and silently wrong (Cartesian / wrong join key).
RAW_SQL_SILENT = {
    "X1_zones.vendors": "SELECT COUNT(*) FROM zones z CROSS JOIN trips t",
    "X2_trips.driver": "SELECT COUNT(*) FROM trips t JOIN zones z ON t.vendor_id = z.location_id",
    "X3_trips.customers": "SELECT COUNT(*) FROM zones a CROSS JOIN zones b",
}


def count_joins(sql: str) -> int:
    return len(re.findall(r"\bJOIN\b", sql, flags=re.IGNORECASE))


def compile_pydough(source: str) -> tuple[bool, str, str]:
    try:
        node = pydough.from_string(source)
        sql = pydough.to_sql(node)
        return True, sql, ""
    except Exception as exc:
        return False, str(exc), type(exc).__name__


def median_time(fn, n: int = 3) -> float:
    xs = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        xs.append(time.perf_counter() - t0)
    return float(np.median(xs))


def load_sample() -> tuple[pa.Table, pd.DataFrame, int]:
    src = pq.read_table(
        DATA_TRIPS,
        columns=[
            "VendorID",
            "tpep_pickup_datetime",
            "passenger_count",
            "trip_distance",
            "PULocationID",
            "DOLocationID",
            "payment_type",
            "fare_amount",
            "tip_amount",
            "total_amount",
        ],
    )
    n_src = int(src.num_rows)
    idx = np.linspace(0, n_src - 1, N_TAKE, dtype=np.int64)
    s = src.take(idx)
    pickup_day = pc.day(s["tpep_pickup_datetime"]).cast(pa.int64())
    pulocation = s["PULocationID"].cast(pa.int64())
    loc_bucket = pc.divide(pulocation, LOC_BUCKET_WIDTH).cast(pa.int64())
    fare_bucket = pc.if_else(pc.greater(s["fare_amount"], FARE_CUT), 1, 0).cast(pa.int64())
    period = pc.if_else(pc.less_equal(pickup_day, DAY_CUT), 0, 1).cast(pa.int64())
    passenger = pc.fill_null(s["passenger_count"], 0).cast(pa.int64())
    trips = pa.table(
        {
            "trip_id": pa.array(np.arange(N_TAKE, dtype=np.int64), pa.int64()),
            "vendor_id": s["VendorID"].cast(pa.int64()),
            "pickup_day": pickup_day,
            "passenger_count": passenger,
            "trip_distance": s["trip_distance"],
            "pulocation_id": pulocation,
            "dolocation_id": s["DOLocationID"].cast(pa.int64()),
            "payment_type": s["payment_type"].cast(pa.int64()),
            "fare_amount": s["fare_amount"],
            "tip_amount": s["tip_amount"],
            "total_amount": s["total_amount"],
            "location_bucket": loc_bucket,
            "fare_bucket": fare_bucket,
            "period": period,
        }
    )
    zones = pd.read_csv(DATA_ZONES)
    zones.columns = ["location_id", "borough", "name", "service_zone"]
    zones["location_id"] = zones["location_id"].astype(np.int64)
    for col in ("borough", "name", "service_zone"):
        zones[col] = zones[col].fillna("Unknown").astype(str)
    return trips, zones, n_src


def write_iceberg(warehouse: Path, trips: pa.Table, zones: pd.DataFrame) -> LocalSqliteCatalog:
    cat = LocalSqliteCatalog("nyc", warehouse=str(warehouse))
    cat.create_namespace("nyc")
    trip_schema = Schema(
        NestedField(1, "trip_id", LongType(), required=False),
        NestedField(2, "vendor_id", LongType(), required=False),
        NestedField(3, "pickup_day", LongType(), required=False),
        NestedField(4, "passenger_count", LongType(), required=False),
        NestedField(5, "trip_distance", DoubleType(), required=False),
        NestedField(6, "pulocation_id", LongType(), required=False),
        NestedField(7, "dolocation_id", LongType(), required=False),
        NestedField(8, "payment_type", LongType(), required=False),
        NestedField(9, "fare_amount", DoubleType(), required=False),
        NestedField(10, "tip_amount", DoubleType(), required=False),
        NestedField(11, "total_amount", DoubleType(), required=False),
        NestedField(12, "location_bucket", LongType(), required=False),
        NestedField(13, "fare_bucket", LongType(), required=False),
        NestedField(14, "period", LongType(), required=False),
    )
    spec = PartitionSpec(
        PartitionField(source_id=12, field_id=1000, transform=IdentityTransform(), name="location_bucket"),
    )
    t_trips = cat.create_table("nyc.trips", schema=trip_schema, partition_spec=spec)
    # Four appends → files with distinct fare min/max and pickup_day min/max envelopes.
    for fb in (0, 1):
        for per in (0, 1):
            sl = trips.filter(
                pc.and_(pc.equal(trips["fare_bucket"], fb), pc.equal(trips["period"], per))
            )
            if sl.num_rows:
                t_trips.append(sl)

    zone_schema = Schema(
        NestedField(1, "location_id", LongType(), required=False),
        NestedField(2, "borough", StringType(), required=False),
        NestedField(3, "name", StringType(), required=False),
        NestedField(4, "service_zone", StringType(), required=False),
    )
    t_zones = cat.create_table("nyc.zones", schema=zone_schema)
    ztab = pa.table(
        {
            "location_id": pa.array(zones["location_id"].to_numpy(), pa.int64()),
            "borough": pa.array(zones["borough"].astype(str).to_numpy(), pa.string()),
            "name": pa.array(zones["name"].astype(str).to_numpy(), pa.string()),
            "service_zone": pa.array(zones["service_zone"].astype(str).to_numpy(), pa.string()),
        }
    )
    t_zones.append(ztab)
    return cat


def plan_stats(table, row_filter=None) -> dict:
    scan = table.scan() if row_filter is None else table.scan(row_filter=row_filter)
    tasks = list(scan.plan_files())
    n_files = len(tasks)
    n_rows_in_files = int(sum(t.file.record_count for t in tasks))
    return {"n_files": n_files, "n_rows_in_files": n_rows_in_files, "tasks": tasks, "scan": scan}


def _annotate_nonzero(ax, bars) -> None:
    for rec in bars:
        h = rec.get_height()
        if h <= 0:
            continue
        ax.annotate(
            f"{int(h)}",
            (rec.get_x() + rec.get_width() / 2, h),
            ha="center",
            va="bottom",
            fontsize=9,
        )


def make_chart(m: dict, path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.titlesize": 13,
            "axes.titleweight": "bold",
        }
    )
    fig = plt.figure(figsize=(14.6, 11.4), dpi=160)
    gs = fig.add_gridspec(
        2, 2, hspace=0.44, wspace=0.38, left=0.07, right=0.985, top=0.90, bottom=0.07
    )
    axes = np.array(
        [
            [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
            [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])],
        ]
    )
    fig.suptitle(
        "Text-to-analytics guardrails: PyDough compile-time KG + Iceberg pruning  (NYC TLC Jan 2023)",
        fontweight="bold",
        fontsize=13,
        y=0.965,
    )

    # ---- A: compile-time guardrails ----
    ax = axes[0, 0]
    labels = ["Valid multi-join\nanalytics (n=7)", "Nonsensical\nrelationships (n=3)"]
    x = np.arange(len(labels))
    w = 0.24
    pydough_ok = [m["n_valid_compiled"], 0]
    pydough_rej = [0, m["n_invalid_caught"]]
    sql_ran = [m["n_valid_compiled"], m["n_invalid_sql_ran"]]
    b1 = ax.bar(x - w, pydough_ok, w, label="PyDough compiled", color="#2A9D8F")
    b2 = ax.bar(x, pydough_rej, w, label="PyDough rejected", color="#E76F51")
    b3 = ax.bar(x + w, sql_ran, w, label="Raw SQL executed", color="#9CA3AF")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Queries")
    ax.set_ylim(0, 9.5)
    ax.set_title("A. PyDough compile-time guardrails vs raw SQL")
    _annotate_nonzero(ax, b1)
    _annotate_nonzero(ax, b2)
    _annotate_nonzero(ax, b3)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        borderaxespad=0.0,
    )
    ax.text(
        0.5,
        0.97,
        f"Invalid-relationship catch rate:  PyDough {m['pydough_invalid_catch_rate']*100:.0f}%   |   raw SQL 0%\n"
        f"Color Shop toy: suppliers.customers rejected; SQL cartesian = {m['l1_cartesian']} rows",
        transform=ax.transAxes,
        fontsize=8.5,
        va="top",
        ha="center",
        color="#374151",
    )

    # ---- B: file pruning ----
    ax = axes[0, 1]
    strat = [
        "Full scan",
        f"Fare > {int(FARE_CUT)} USD",
        f"Day <= {DAY_CUT}",
        "Airport LocationIDs",
        "Buckets 0 and 2",
    ]
    scanned = [
        m["files_total"],
        m["files_fare_scanned"],
        m["files_day_scanned"],
        m["files_airport_loc_scanned"],
        m["files_bucket_scanned"],
    ]
    pruned = [
        0,
        m["files_total"] - m["files_fare_scanned"],
        m["files_total"] - m["files_day_scanned"],
        m["files_total"] - m["files_airport_loc_scanned"],
        m["files_total"] - m["files_bucket_scanned"],
    ]
    y = np.arange(len(strat))
    ax.barh(y, scanned, color="#264653", label="Files scanned", height=0.62)
    ax.barh(y, pruned, left=scanned, color="#E9C46A", label="Files pruned", height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(strat)
    ax.set_xlabel("Iceberg data files")
    ax.set_title("B. Real PyIceberg file / partition pruning")
    ax.set_xlim(0, m["files_total"])
    for i, (s, p) in enumerate(zip(scanned, pruned)):
        if s > 0:
            ax.text(s / 2, i, str(s), va="center", ha="center", fontsize=9, color="white", fontweight="bold")
        if p > 0:
            ax.text(s + p / 2, i, str(p), va="center", ha="center", fontsize=9, color="#1F2937", fontweight="bold")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False,
        borderaxespad=0.0,
    )
    ax.invert_yaxis()

    # ---- C: latency ----
    ax = axes[1, 0]
    lat_labels = [
        "Iceberg\nfull scan",
        "Iceberg\nfare pushdown",
        "Iceberg\npartition + RJF",
        "DuckDB join\nunfiltered first",
        "DuckDB join\nselective first",
    ]
    lat_vals = [
        m["latency_full_ms"],
        m["latency_fare_ms"],
        m["latency_bucket_ms"],
        m["join_unfiltered_ms"],
        m["join_selective_ms"],
    ]
    colors = ["#264653", "#2A9D8F", "#43AA8B", "#E76F51", "#F4A261"]
    bars = ax.bar(np.arange(len(lat_labels)), lat_vals, color=colors, width=0.72)
    ax.set_xticks(np.arange(len(lat_labels)))
    ax.set_xticklabels(lat_labels)
    ax.set_ylabel("Wall-clock (ms)")
    ax.set_title("C. Scan and query latency  (median of 3)")
    ax.set_ylim(0, max(lat_vals) * 1.28)
    for rec, v in zip(bars, lat_vals):
        ax.annotate(
            f"{v:.1f}",
            (rec.get_x() + rec.get_width() / 2, rec.get_height()),
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.text(
        0.5,
        0.97,
        f"Rows in files scanned:  full {m['rows_full_files']:,}   |   "
        f"fare {m['rows_fare_files']:,}   |   buckets 0+2 {m['rows_bucket_files']:,}",
        transform=ax.transAxes,
        fontsize=8,
        va="top",
        ha="center",
        color="#374151",
    )

    # ---- D: join order ----
    ax = axes[1, 1]
    j_labels = [
        "Unfiltered join first\n(trips JOIN all 265 zones)",
        "Selective filter first\n(3 airport zones JOIN trips)",
    ]
    j_rows = [m["join_unfiltered_rows"], m["join_selective_rows"]]
    bars = ax.bar(np.arange(2), j_rows, color=["#E76F51", "#2A9D8F"], width=0.52)
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(j_labels)
    ax.set_ylabel("Intermediate rows materialised")
    ax.set_title("D. Cost-based join ordering  (Iceberg row counts / NDVs)")
    ax.set_ylim(0, max(j_rows) * 1.22)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{int(v):,}"))
    for rec, v in zip(bars, j_rows):
        ax.annotate(
            f"{v:,}",
            (rec.get_x() + rec.get_width() / 2, rec.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.text(
        0.98,
        0.62,
        f"Reduction {m['join_row_reduction']:,} rows\n({m['join_row_reduction_pct']:.1f}%)\n\n"
        f"NDV pulocation_id = {m['ndv_pulocation_id']}\n"
        f"zones = {m['n_zones']}\n"
        f"Iceberg files = {m['files_total']}\n"
        f"records = {m['n_trips']:,}",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=8.5,
        color="#374151",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F3F4F6", edgecolor="#D1D5DB"),
    )

    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    trips, zones, n_src = load_sample()
    n_trips = int(trips.num_rows)
    n_zones = int(len(zones))
    assert n_trips == N_TAKE
    assert n_zones == 265
    ndv_pu = int(pc.count_distinct(trips["pulocation_id"]).as_py())
    ndv_pay = int(pc.count_distinct(trips["payment_type"]).as_py())
    ndv_day = int(pc.count_distinct(trips["pickup_day"]).as_py())
    n_loc_buckets = int(pc.count_distinct(trips["location_bucket"]).as_py())

    airport_ids = set(
        int(x)
        for x in zones.loc[zones["service_zone"].isin(AIRPORT_SERVICE), "location_id"]
    )
    assert airport_ids == {1, 132, 138}
    airport_buckets = {i // LOC_BUCKET_WIDTH for i in airport_ids}

    graph_path = ART / "taxi_graph.json"
    graph_path.write_text(json.dumps(TAXI_GRAPH, indent=2))
    graph = pydough.parse_json_metadata_from_file(str(graph_path), "Taxi")
    assert "pickup_zone" in graph.collections["trips"].properties
    assert "dropoff_zone" in graph.collections["trips"].properties
    assert "pickup_trips" in graph.collections["zones"].properties
    assert "vendors" not in graph.collections["zones"].properties

    con = duckdb.connect(":memory:")
    con.register("trips_arrow", trips)
    con.register("zones_df", zones)
    con.execute("CREATE TABLE trips AS SELECT * FROM trips_arrow")
    con.execute("CREATE TABLE zones AS SELECT * FROM zones_df")
    n_db_trips = con.execute("SELECT COUNT(*) FROM trips").fetchone()[0]
    assert n_db_trips == n_trips

    pydough.active_session.metadata = graph
    pydough.active_session.connect_database("duckdb", connection=con)

    valid_results = {}
    n_valid_compiled = 0
    join_counts = {}
    for qid, src in VALID_QUERIES.items():
        ok, sql, err = compile_pydough(src)
        assert ok, f"{qid} failed to compile: {err} {sql}"
        n_valid_compiled += 1
        node = pydough.from_string(src)
        df = pydough.to_df(node)
        join_counts[qid] = count_joins(sql)
        valid_results[qid] = {
            "n_rows": int(len(df)),
            "n_joins": join_counts[qid],
            "columns": list(df.columns),
            "head": json.loads(df.head(3).to_json(orient="records")),
        }
        assert len(df) > 0, qid
    assert n_valid_compiled == len(VALID_QUERIES)
    assert valid_results["Q2_airport_pickups"]["n_rows"] == 3
    assert valid_results["Q1_top_pickup_zones"]["n_rows"] == 5
    assert all(j >= 1 for j in join_counts.values())

    n_invalid_caught = 0
    invalid_errors = {}
    for qid, src in INVALID_QUERIES.items():
        ok, msg, etype = compile_pydough(src)
        assert not ok, f"{qid} should not compile"
        n_invalid_caught += 1
        invalid_errors[qid] = {"type": etype, "message": msg[:240]}
    assert n_invalid_caught == len(INVALID_QUERIES)

    n_invalid_sql_ran = 0
    sql_silent_counts = {}
    for qid, sql in RAW_SQL_SILENT.items():
        n = int(con.execute(sql).fetchone()[0])
        sql_silent_counts[qid] = n
        n_invalid_sql_ran += 1
        assert n > 0
    # Cartesian zones ⨝ trips has no join key
    assert sql_silent_counts["X1_zones.vendors"] == n_trips * n_zones
    assert sql_silent_counts["X3_trips.customers"] == n_zones * n_zones

    # ---- Iceberg warehouse (temp, cleaned up) ----
    warehouse = Path(tempfile.mkdtemp(prefix="nyc_iceberg_"))
    try:
        cat = write_iceberg(warehouse, trips, zones)
        t_trips = cat.load_table("nyc.trips")
        t_zones = cat.load_table("nyc.zones")
        assert t_zones.scan().to_arrow().num_rows == n_zones

        full = plan_stats(t_trips)
        fare = plan_stats(t_trips, GreaterThan("fare_amount", FARE_CUT))
        day = plan_stats(t_trips, LessThanOrEqual("pickup_day", DAY_CUT))
        air_loc = plan_stats(t_trips, In("pulocation_id", airport_ids))
        bucket = plan_stats(t_trips, In("location_bucket", airport_buckets))
        files_total = full["n_files"]
        assert files_total >= 8
        assert fare["n_files"] < files_total, "fare min/max must prune low-fare files"
        assert day["n_files"] < files_total, "pickup_day min/max must prune late-month files"
        assert bucket["n_files"] < files_total, "location_bucket partition prune"
        assert air_loc["n_files"] <= bucket["n_files"]

        def _scan_rows(scan):
            return scan.to_arrow().num_rows

        lat_full = median_time(lambda: _scan_rows(full["scan"])) * 1000
        lat_fare = median_time(lambda: _scan_rows(fare["scan"])) * 1000
        lat_bucket = median_time(lambda: _scan_rows(bucket["scan"])) * 1000
        n_fare_rows = int(fare["scan"].to_arrow().num_rows)
        n_bucket_rows = int(bucket["scan"].to_arrow().num_rows)
        n_day_rows = int(day["scan"].to_arrow().num_rows)
        n_air_rows = int(air_loc["scan"].to_arrow().num_rows)
        assert n_fare_rows < n_trips
        assert n_bucket_rows < n_trips

        # Join-order cost: force materialisation so the optimizer cannot erase the point.
        t_unf = time.perf_counter()
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE j_unfiltered AS
            SELECT t.trip_id, t.pulocation_id, z.borough, z.service_zone, z.name AS zone_name
            FROM trips t JOIN zones z ON t.pulocation_id = z.location_id
            """
        )
        n_unfiltered = int(con.execute("SELECT COUNT(*) FROM j_unfiltered").fetchone()[0])
        con.execute(
            "CREATE OR REPLACE TEMP TABLE j_unf_air AS SELECT * FROM j_unfiltered WHERE service_zone IN ('Airports', 'EWR')"
        )
        n_unf_air = int(con.execute("SELECT COUNT(*) FROM j_unf_air").fetchone()[0])
        ms_unf = (time.perf_counter() - t_unf) * 1000

        t_sel = time.perf_counter()
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE z_air AS
            SELECT * FROM zones WHERE service_zone IN ('Airports', 'EWR')
            """
        )
        n_z_air = int(con.execute("SELECT COUNT(*) FROM z_air").fetchone()[0])
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE j_selective AS
            SELECT t.trip_id, t.pulocation_id, z.borough, z.service_zone, z.name AS zone_name
            FROM trips t JOIN z_air z ON t.pulocation_id = z.location_id
            """
        )
        n_selective = int(con.execute("SELECT COUNT(*) FROM j_selective").fetchone()[0])
        ms_sel = (time.perf_counter() - t_sel) * 1000
        assert n_z_air == 3
        assert n_selective == n_unf_air
        assert n_unfiltered >= n_trips - 5000  # almost 1:1 on PULocationID
        assert n_selective < n_unfiltered

        # Iceberg NDV / row-count metadata (no full data scan): file record_counts + partition values
        files_df = t_trips.inspect.files().to_pandas()
        iceberg_records = int(files_df["record_count"].sum())
        assert iceberg_records == n_trips
        n_partitions = int(files_df["partition"].astype(str).nunique())
        cat.close()
    finally:
        shutil.rmtree(warehouse, ignore_errors=True)

    # Level 1 cartesian (from JSON if present, else known 12)
    l1_path = ART / "level1_summary.json"
    l1_cartesian = 12
    if l1_path.exists():
        l1 = json.loads(l1_path.read_text())
        l1_cartesian = int(l1["raw_sql_cartesian_suppliers_x_customers"])

    q1_top = valid_results["Q1_top_pickup_zones"]["head"]
    q2_air = valid_results["Q2_airport_pickups"]["head"]
    q4 = valid_results["Q4_queens_to_manhattan"]["head"]

    elapsed = time.perf_counter() - t0
    metrics = {
        "dataset": "NYC TLC Yellow Taxi yellow_tripdata_2023-01.parquet + taxi_zone_lookup.csv",
        "n_source_trips": n_src,
        "n_trips": n_trips,
        "sample": f"stride linspace 0..{n_src-1} take {n_trips}",
        "n_zones": n_zones,
        "n_boroughs": int(zones["borough"].nunique()),
        "ndv_pulocation_id": ndv_pu,
        "ndv_payment_type": ndv_pay,
        "ndv_pickup_day": ndv_day,
        "n_location_buckets": n_loc_buckets,
        "airport_location_ids": sorted(airport_ids),
        "airport_location_buckets": sorted(airport_buckets),
        "airport_zone_names": zones.loc[zones["location_id"].isin(airport_ids), "name"].tolist(),
        "n_valid_queries": len(VALID_QUERIES),
        "n_valid_compiled": n_valid_compiled,
        "n_invalid_queries": len(INVALID_QUERIES),
        "n_invalid_caught": n_invalid_caught,
        "n_invalid_sql_ran": n_invalid_sql_ran,
        "pydough_invalid_catch_rate": n_invalid_caught / len(INVALID_QUERIES),
        "raw_sql_invalid_catch_rate": 0.0,
        "valid_query_join_counts": join_counts,
        "valid_results": valid_results,
        "invalid_errors": invalid_errors,
        "sql_silent_counts": sql_silent_counts,
        "files_total": files_total,
        "files_fare_scanned": fare["n_files"],
        "files_day_scanned": day["n_files"],
        "files_airport_loc_scanned": air_loc["n_files"],
        "files_bucket_scanned": bucket["n_files"],
        "files_fare_pruned": files_total - fare["n_files"],
        "files_day_pruned": files_total - day["n_files"],
        "files_airport_loc_pruned": files_total - air_loc["n_files"],
        "files_bucket_pruned": files_total - bucket["n_files"],
        "rows_full_files": full["n_rows_in_files"],
        "rows_fare_files": fare["n_rows_in_files"],
        "rows_day_files": day["n_rows_in_files"],
        "rows_airport_loc_files": air_loc["n_rows_in_files"],
        "rows_bucket_files": bucket["n_rows_in_files"],
        "rows_fare_after_filter": n_fare_rows,
        "rows_day_after_filter": n_day_rows,
        "rows_airport_after_filter": n_air_rows,
        "rows_bucket_after_filter": n_bucket_rows,
        "latency_full_ms": round(lat_full, 3),
        "latency_fare_ms": round(lat_fare, 3),
        "latency_bucket_ms": round(lat_bucket, 3),
        "join_unfiltered_rows": n_unfiltered,
        "join_unfiltered_then_filter_rows": n_unf_air,
        "join_selective_rows": n_selective,
        "join_selective_zones": n_z_air,
        "join_row_reduction": int(n_unfiltered - n_selective),
        "join_row_reduction_pct": round(100.0 * (n_unfiltered - n_selective) / n_unfiltered, 2),
        "join_unfiltered_ms": round(ms_unf, 3),
        "join_selective_ms": round(ms_sel, 3),
        "iceberg_manifest_records": iceberg_records,
        "iceberg_n_partitions": n_partitions,
        "q1_top_zone": q1_top[0]["zone_name"] if q1_top else None,
        "q1_top_zone_trips": q1_top[0]["n_trips"] if q1_top else None,
        "q2_jfk_pickups": next((r["n_pickups"] for r in q2_air if r["zone_name"] == "JFK Airport"), None),
        "q2_lg_pickups": next((r["n_pickups"] for r in q2_air if r["zone_name"] == "LaGuardia Airport"), None),
        "q2_ewr_pickups": next((r["n_pickups"] for r in q2_air if r["zone_name"] == "Newark Airport"), None),
        "q4_top_queens_zone": q4[0]["zone_name"] if q4 else None,
        "q4_top_queens_n": q4[0]["n_to_manhattan"] if q4 else None,
        "l1_cartesian": l1_cartesian,
        "llm_standin": "deterministic NL→PyDough map (aisuite / pydough-analytics not installed)",
        "execution_engine": "DuckDB 2.0 (BodoSQL/Calcite not installed; runtime join filter simulated via PyIceberg scan)",
        "iceberg_catalog": "stdlib sqlite3 LocalSqliteCatalog + real Iceberg manifests / file min-max",
        "chart": "artifacts/row38_text_to_analytics_iceberg_pydough.png",
        "runtime_seconds": round(elapsed, 3),
    }

    chart_path = ART / "row38_text_to_analytics_iceberg_pydough.png"
    make_chart(metrics, chart_path)
    metrics["chart_bytes"] = chart_path.stat().st_size
    (ART / "level2_metrics.json").write_text(json.dumps(metrics, indent=2))

    print("=== Level 2 NYC TLC + PyDough + Iceberg ===")
    print(f"source trips: {n_src:,}  sample: {n_trips:,}  zones: {n_zones}")
    print(f"PyDough valid compiled: {n_valid_compiled}/{len(VALID_QUERIES)}  invalid caught: {n_invalid_caught}/{len(INVALID_QUERIES)}")
    print(f"raw SQL silent execution on invalid: {n_invalid_sql_ran}/{len(INVALID_QUERIES)}  cartesian zones×trips={sql_silent_counts['X1_zones.vendors']:,}")
    print(f"Iceberg files: {files_total}  fare prune {files_total - fare['n_files']}  day prune {files_total - day['n_files']}  "
          f"airport loc prune {files_total - air_loc['n_files']}  bucket prune {files_total - bucket['n_files']}")
    print(f"latency ms full={lat_full:.2f} fare={lat_fare:.2f} bucket={lat_bucket:.2f}")
    print(f"join rows unfiltered={n_unfiltered:,} selective={n_selective:,}  reduction={n_unfiltered - n_selective:,} ({metrics['join_row_reduction_pct']}%)")
    print(f"Q1 top zone: {metrics['q1_top_zone']} n={metrics['q1_top_zone_trips']}")
    print(f"Q2 JFK pickups={metrics['q2_jfk_pickups']} LGA={metrics['q2_lg_pickups']} EWR={metrics['q2_ewr_pickups']}")
    print(f"wrote {ART / 'level2_metrics.json'} and {chart_path}")
    print(f"runtime_seconds={elapsed:.3f}")
    assert elapsed < 45.0, f"level2 runtime {elapsed:.1f}s exceeded 45s budget"


if __name__ == "__main__":
    main()
