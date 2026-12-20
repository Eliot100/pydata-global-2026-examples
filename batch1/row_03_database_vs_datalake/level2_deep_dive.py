#!/usr/bin/env python3
"""Level 2 — SQLite vs DuckDB vs Parquet vs pandas on real NYC TLC Yellow Taxi data.

Talk: Sooraj TS, "The Database Is Not Your Data Lake" (PyData Global 2026).
Run: python level2_deep_dive.py
"""
from __future__ import annotations

import json
import sqlite3
import time
import tracemalloc
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
import requests

DATA = Path("/workspace/pydata-hackathon/data")
ART = Path(__file__).resolve().parent / "artifacts"
TRIPS_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet"
ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
SQLITE_N = 800_000
CSV_N = 800_000
SCALE_SQLITE = [50_000, 150_000, 400_000, 800_000]
SCALE_DUCK = [50_000, 150_000, 400_000, 800_000, 1_500_000, 2_964_624]
LOOKUP_ID = 123_456
RANGE_LO, RANGE_HI = "2024-01-02", "2024-01-04"
COLS = (
    "trip_id, VendorID, tpep_pickup_datetime, PULocationID, DOLocationID, "
    "trip_distance, fare_amount, tip_amount, total_amount, passenger_count, payment_type"
)

SQL = {
    "point_lookup": "SELECT * FROM trips WHERE trip_id = {id}",
    "range_agg": (
        "SELECT COUNT(*) n, SUM(total_amount) revenue, AVG(trip_distance) d "
        "FROM trips WHERE tpep_pickup_datetime >= '{lo}' AND tpep_pickup_datetime < '{hi}'"
    ),
    "groupby": (
        "SELECT PULocationID, COUNT(*) n, SUM(total_amount) revenue, AVG(trip_distance) d "
        "FROM trips GROUP BY PULocationID"
    ),
    "join": (
        "SELECT z.Borough, COUNT(*) n, SUM(t.total_amount) revenue "
        "FROM trips t JOIN zones z ON t.PULocationID = z.LocationID GROUP BY z.Borough"
    ),
    "window": (
        "SELECT Borough, n, revenue, revenue * 1.0 / SUM(revenue) OVER () AS share FROM ("
        "  SELECT z.Borough AS Borough, COUNT(*) AS n, SUM(t.total_amount) AS revenue "
        "  FROM trips t JOIN zones z ON t.PULocationID = z.LocationID "
        "  GROUP BY z.Borough) s"
    ),
    "scale": (
        "SELECT Borough, n, revenue, revenue * 1.0 / SUM(revenue) OVER () AS share FROM ("
        "  SELECT z.Borough AS Borough, COUNT(*) AS n, SUM(t.total_amount) AS revenue "
        "  FROM trips t JOIN zones z ON t.PULocationID = z.LocationID "
        "  WHERE t.trip_id <= {n} GROUP BY z.Borough) s"
    ),
}


def rss_mb() -> float:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def download(url: str, dest: Path) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"cache hit {dest} ({dest.stat().st_size} bytes)", flush=True)
        return dest
    print(f"downloading {url}", flush=True)
    r = requests.get(url, stream=True, timeout=60,
                     headers={"User-Agent": "pydata-hackathon-row03/1.0"})
    r.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with tmp.open("wb") as fh:
        for chunk in r.iter_content(1 << 20):
            if chunk:
                fh.write(chunk)
    tmp.replace(dest)
    print(f"wrote {dest} ({dest.stat().st_size} bytes)", flush=True)
    return dest


def timed(fn, n=3, warmup=True) -> dict:
    if warmup:
        fn()
    xs = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        xs.append(time.perf_counter() - t0)
    return {"mean_s": float(np.mean(xs)), "min_s": float(np.min(xs)), "runs": n}


def qpath(p: Path) -> str:
    return str(p.resolve()).replace("'", "''")


def fmt_sql(key: str, **kw) -> str:
    return SQL[key].format(id=LOOKUP_ID, lo=RANGE_LO, hi=RANGE_HI, n=kw.get("n", SQLITE_N))


def sq_fetch(con: sqlite3.Connection, sql: str):
    def _():
        con.execute(sql).fetchall()
    return _


def dk_fetch(con: duckdb.DuckDBPyConnection, sql: str):
    def _():
        con.execute(sql).fetchall()
    return _


def pandas_workloads(trips: pd.DataFrame, zones: pd.DataFrame) -> dict:
    dt = pd.to_datetime(trips["tpep_pickup_datetime"])
    lo, hi = pd.Timestamp(RANGE_LO), pd.Timestamp(RANGE_HI)

    def point():
        trips.loc[trips["trip_id"] == LOOKUP_ID]

    def range_agg():
        m = (dt >= lo) & (dt < hi)
        _ = (int(m.sum()), float(trips.loc[m, "total_amount"].sum()),
             float(trips.loc[m, "trip_distance"].mean()))

    def groupby():
        trips.groupby("PULocationID", sort=False).agg(
            n=("trip_id", "size"), revenue=("total_amount", "sum"), d=("trip_distance", "mean"))

    def join():
        trips.merge(zones, left_on="PULocationID", right_on="LocationID", how="inner").groupby(
            "Borough", sort=False).agg(n=("trip_id", "size"), revenue=("total_amount", "sum"))

    def window():
        g = trips.merge(zones, left_on="PULocationID", right_on="LocationID", how="inner").groupby(
            "Borough", sort=False)["total_amount"].sum()
        _ = g / g.sum()

    return {
        "point_lookup": timed(point), "range_agg": timed(range_agg),
        "groupby": timed(groupby), "join": timed(join), "window": timed(window),
    }


def build_slice(full_pq: Path, slice_pq: Path, n: int) -> None:
    if slice_pq.exists() and slice_pq.stat().st_size > 1_000_000:
        return
    d = duckdb.connect()
    d.execute(f"""
        COPY (
            SELECT row_number() OVER () AS trip_id, VendorID, tpep_pickup_datetime,
                   PULocationID, DOLocationID, trip_distance, fare_amount, tip_amount,
                   total_amount, passenger_count, payment_type
            FROM read_parquet('{qpath(full_pq)}')
            LIMIT {n}
        ) TO '{qpath(slice_pq)}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    d.close()


def build_csv(slice_pq: Path, csv_path: Path, n: int) -> None:
    if csv_path.exists() and csv_path.stat().st_size > 1_000_000:
        return
    d = duckdb.connect()
    d.execute(f"""
        COPY (SELECT * FROM read_parquet('{qpath(slice_pq)}') LIMIT {n})
        TO '{qpath(csv_path)}' (FORMAT CSV, HEADER true)
    """)
    d.close()


def build_sqlite(slice_pq: Path, zones_csv: Path, db_path: Path) -> sqlite3.Connection:
    reuse = db_path.exists() and db_path.stat().st_size > 20_000_000
    if not reuse:
        if db_path.exists():
            db_path.unlink()
        d = duckdb.connect()
        trips = d.execute(f"SELECT {COLS} FROM read_parquet('{qpath(slice_pq)}')").fetchdf()
        d.close()
        trips["tpep_pickup_datetime"] = pd.to_datetime(
            trips["tpep_pickup_datetime"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        trips["passenger_count"] = trips["passenger_count"].fillna(0)
        zones = pd.read_csv(zones_csv)
        con = sqlite3.connect(db_path)
        con.execute("PRAGMA journal_mode=OFF")
        con.execute("PRAGMA synchronous=OFF")
        con.execute("PRAGMA temp_store=MEMORY")
        con.execute("PRAGMA cache_size=-400000")
        con.executescript("""
            CREATE TABLE trips (
                trip_id INTEGER PRIMARY KEY,
                VendorID INTEGER,
                tpep_pickup_datetime TEXT,
                PULocationID INTEGER,
                DOLocationID INTEGER,
                trip_distance DOUBLE,
                fare_amount DOUBLE,
                tip_amount DOUBLE,
                total_amount DOUBLE,
                passenger_count DOUBLE,
                payment_type INTEGER
            );
            CREATE TABLE zones (
                LocationID INTEGER PRIMARY KEY,
                Borough TEXT,
                Zone TEXT,
                service_zone TEXT
            );
        """)
        con.executemany(
            "INSERT INTO trips VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            trips.itertuples(index=False, name=None),
        )
        con.executemany(
            "INSERT OR REPLACE INTO zones VALUES (?,?,?,?)",
            zones[["LocationID", "Borough", "Zone", "service_zone"]].itertuples(
                index=False, name=None),
        )
        con.execute("CREATE INDEX ix_trips_pu ON trips(PULocationID)")
        con.execute("CREATE INDEX ix_trips_dt ON trips(tpep_pickup_datetime)")
        con.commit()
        con.close()
        print(f"sqlite built {len(trips):,} rows  {db_path.stat().st_size} bytes", flush=True)
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA cache_size=-400000")
    return con


def draw_figure(metrics: dict, out: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.labelsize": 9, "axes.labelweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e2e8f0", "grid.linewidth": 0.55, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white",
        "text.color": "#1b1f24", "axes.labelcolor": "#1b1f24",
        "xtick.color": "#1b1f24", "ytick.color": "#1b1f24",
    })
    c_sql, c_nat, c_view, c_pd = "#c44e52", "#2a9d8f", "#1f4e79", "#e9c46a"
    fig, axes = plt.subplots(2, 3, figsize=(16.4, 9.6))
    fig.suptitle("The database is not your data lake   ·   NYC TLC Yellow Taxi, January 2024",
                 fontsize=14, fontweight="bold", y=0.98, color="#1b1f24")

    st = metrics["storage"]
    ax = axes[0, 0]
    labels = ["Parquet", "DuckDB native", "SQLite"]
    vals = [st["parquet_bytes"] / 1e6, st["duckdb_native_bytes"] / 1e6, st["sqlite_bytes"] / 1e6]
    bars = ax.bar(labels, vals, color=[c_view, c_nat, c_sql], width=0.62, edgecolor="white")
    ax.set_ylabel("Size (MB)")
    ax.set_title("A   Storage, same 800k rows", fontweight="bold", pad=8)
    ymax = max(vals) * 1.18
    ax.set_ylim(0, ymax)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.02, f"{v:.1f} MB",
                ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.text(0.5, 0.90, f"SQLite / Parquet = {st['ratio_sqlite_over_parquet']:.1f}×",
            transform=ax.transAxes, ha="center", fontsize=8, color="#4a5560")

    ing = metrics["ingestion"]
    ax = axes[0, 1]
    x = np.arange(2)
    w = 0.36
    csv_t = [ing["csv_load_s"], ing["csv_scan_s"]]
    pq_t = [ing["parquet_load_s"], ing["parquet_scan_s"]]
    b1 = ax.bar(x - w / 2, csv_t, w, label="CSV", color=c_sql, edgecolor="white")
    b2 = ax.bar(x + w / 2, pq_t, w, label="Parquet", color=c_nat, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(["CREATE TABLE\nload", "GROUP BY\nscan from file"])
    ax.set_yscale("log")
    ax.set_ylabel("Time (s, log)")
    ax.set_title(
        f"B   CSV vs Parquet into DuckDB  ({ing['n_rows']:,} rows, scan {ing['scan_speedup']:.0f}×)",
        fontweight="bold", pad=8)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="none",
              fontsize=8, loc="upper right")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.3f}s",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_ylim(min(pq_t) / 8, max(csv_t) * 14)

    wl = metrics["workloads"]
    names = ["point_lookup", "range_agg", "groupby", "join", "window"]
    tick = ["Point\nlookup", "Range\nagg", "GROUP BY", "JOIN\nzones", "Window"]
    engines = ["sqlite", "duckdb_native", "duckdb_parquet_view", "pandas"]
    elabels = ["SQLite B-tree", "DuckDB native", "DuckDB Parquet view", "pandas copy"]
    ecolors = [c_sql, c_nat, c_view, c_pd]
    ax = axes[0, 2]
    x = np.arange(len(names))
    width = 0.18
    for i, (eng, lab, col) in enumerate(zip(engines, elabels, ecolors)):
        ys = [wl[k][eng]["mean_s"] for k in names]
        ax.bar(x + (i - 1.5) * width, ys, width, label=lab, color=col, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(tick)
    ax.set_yscale("log")
    ax.set_ylabel("Mean latency (s, log)")
    ax.set_title("C   Five workloads on 800k rows", fontweight="bold", pad=8)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
              fontsize=7, loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2)
    ax.set_xlim(-0.5, len(names) - 0.5)

    ax = axes[1, 0]
    sc = metrics["scaling"]
    ns_sql = [r["n"] / 1e3 for r in sc if r.get("sqlite_s") is not None]
    ts_sql = [r["sqlite_s"] for r in sc if r.get("sqlite_s") is not None]
    ns_dk = [r["n"] / 1e3 for r in sc if r.get("duckdb_s") is not None]
    ts_dk = [r["duckdb_s"] for r in sc if r.get("duckdb_s") is not None]
    ax.plot(ns_sql, ts_sql, "o-", color=c_sql, lw=2.2, ms=7, label="SQLite")
    ax.plot(ns_dk, ts_dk, "s-", color=c_nat, lw=2.2, ms=7, label="DuckDB")
    ax.set_xlabel("Rows (thousands)")
    ax.set_ylabel("JOIN + GROUP BY + Window (s)")
    ax.set_title("D   Analytics latency vs scale", fontweight="bold", pad=8)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="none",
              fontsize=8, loc="upper left")
    ax.set_xlim(0, max(ns_dk) * 1.08)
    ax.annotate(f"SQLite {ts_sql[-1]*1e3:.0f} ms @ 800k",
                xy=(ns_sql[-1], ts_sql[-1]),
                xytext=(ns_sql[-1] + 280, ts_sql[-1] * 0.90),
                fontsize=8, fontweight="bold", color=c_sql,
                arrowprops=dict(arrowstyle="->", color=c_sql, lw=1.0))
    ax.annotate(f"DuckDB {ts_dk[-1]*1e3:.1f} ms @ 2.96M",
                xy=(ns_dk[-1], ts_dk[-1]),
                xytext=(ns_dk[-1] * 0.52, max(ts_sql) * 0.28),
                fontsize=8, fontweight="bold", color=c_nat,
                arrowprops=dict(arrowstyle="->", color=c_nat, lw=1.0))

    ax = axes[1, 1]
    mat = np.array([[wl[k][e]["mean_s"] for k in names] for e in engines], dtype=float)
    rel = mat / np.maximum(mat.min(axis=0), 1e-12)
    im = ax.imshow(rel, cmap="YlOrRd", aspect="auto",
                   norm=LogNorm(vmin=1.0, vmax=max(float(rel.max()), 2.0)))
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(["Point", "Range", "GROUP BY", "JOIN", "Window"], fontsize=8)
    ax.set_yticks(np.arange(len(engines)))
    ax.set_yticklabels(["SQLite", "DuckDB native", "DuckDB Parquet", "pandas"], fontsize=8)
    ax.set_title("E   Relative latency (× fastest)", fontweight="bold", pad=8)
    ax.grid(False)
    for i in range(rel.shape[0]):
        for j in range(rel.shape[1]):
            val = rel[i, j]
            ax.text(j, i, f"{val:.1f}×", ha="center", va="center", fontsize=8, fontweight="bold",
                    color="white" if np.log10(val) > 0.55 * np.log10(max(float(rel.max()), 2.0))
                    else "#1b1f24")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label("× fastest", fontsize=8)

    ax = axes[1, 2]
    zc = metrics["zero_copy"]
    zlabels = ["DuckDB\nnative", "DuckDB\nParquet view", "pandas\nread_parquet"]
    ztimes = [zc["duckdb_native_join_s"], zc["duckdb_parquet_join_s"], zc["pandas_join_s"]]
    bars = ax.bar(zlabels, ztimes, color=[c_nat, c_view, c_pd], width=0.6, edgecolor="white")
    ax.set_ylabel("JOIN latency (s)")
    ax.set_title("F   Zero-copy view vs full DataFrame copy", fontweight="bold", pad=8)
    ymax = max(ztimes) * 1.28
    ax.set_ylim(0, ymax)
    for b, v in zip(bars, ztimes):
        ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.02, f"{v:.3f}s",
                ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.text(0.50, 0.92,
            f"pandas peak RSS +{zc['pandas_peak_rss_delta_mb']:.0f} MB\n"
            f"DuckDB full {metrics['full_parquet_duckdb']['n_rows']/1e6:.2f}M JOIN "
            f"{metrics['full_parquet_duckdb']['join_s']:.3f}s",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color="#4a5560")

    src = metrics["sources"]
    fig.text(
        0.5, 0.034,
        f"Trips  {src['trips']['url']}   {src['trips']['bytes']/1e6:.1f} MB   "
        f"{src['trips']['rows']:,} rows     Zones  {src['zones']['url']}   "
        f"{src['zones']['rows']} rows",
        ha="center", va="bottom", fontsize=7, color="#4a5560",
    )
    fig.text(
        0.5, 0.012,
        f"SQLite slice {metrics['sqlite_slice_rows']:,} rows with INTEGER PRIMARY KEY + "
        f"secondary indexes on PULocationID and pickup time     "
        f"Sooraj TS, PyData Global 2026",
        ha="center", va="bottom", fontsize=7, color="#4a5560",
    )
    fig.subplots_adjust(left=0.055, right=0.975, top=0.90, bottom=0.10, wspace=0.32, hspace=0.55)
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    ART.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    full_pq = download(TRIPS_URL, DATA / "yellow_tripdata_2024-01.parquet")
    zones_csv = download(ZONES_URL, DATA / "taxi_zone_lookup.csv")
    slice_pq = DATA / "yellow_tripdata_2024-01_slice_800k.parquet"
    slice_csv = DATA / "yellow_tripdata_2024-01_slice_800k.csv"
    sqlite_path = DATA / "yellow_taxi_800k.sqlite"
    duck_path = DATA / "yellow_taxi_800k.duckdb"

    probe = duckdb.connect()
    full_rows = int(probe.execute(f"SELECT COUNT(*) FROM read_parquet('{qpath(full_pq)}')").fetchone()[0])
    zone_rows = int(probe.execute(
        f"SELECT COUNT(*) FROM read_csv_auto('{qpath(zones_csv)}', header=true)").fetchone()[0])
    probe.close()
    print(f"full parquet rows={full_rows:,}  zones={zone_rows}", flush=True)

    build_slice(full_pq, slice_pq, SQLITE_N)
    build_csv(slice_pq, slice_csv, CSV_N)
    sq = build_sqlite(slice_pq, zones_csv, sqlite_path)
    sqlite_n = int(sq.execute("SELECT COUNT(*) FROM trips").fetchone()[0])
    print(f"sqlite rows={sqlite_n:,}  bytes={sqlite_path.stat().st_size}", flush=True)

    if duck_path.exists():
        duck_path.unlink()
    dk = duckdb.connect(str(duck_path))
    dk.execute(f"CREATE TABLE trips AS SELECT {COLS} FROM read_parquet('{qpath(slice_pq)}')")
    dk.execute(f"CREATE TABLE zones AS SELECT * FROM read_csv_auto('{qpath(zones_csv)}', header=true)")
    dk.execute("CHECKPOINT")
    duck_bytes = duck_path.stat().st_size

    dv = duckdb.connect()
    dv.execute(f"CREATE VIEW trips AS SELECT {COLS} FROM read_parquet('{qpath(slice_pq)}')")
    dv.execute(f"CREATE VIEW zones AS SELECT * FROM read_csv_auto('{qpath(zones_csv)}', header=true)")

    rss0 = rss_mb()
    tracemalloc.start()
    t0 = time.perf_counter()
    trips_df = pd.read_parquet(slice_pq)
    pandas_read_s = time.perf_counter() - t0
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss1 = rss_mb()
    zones_df = pd.read_csv(zones_csv)
    pandas_rss_delta = rss1 - rss0
    print(f"pandas read {len(trips_df):,} rows in {pandas_read_s:.3f}s  RSS +{pandas_rss_delta:.0f} MB", flush=True)

    cing = duckdb.connect()
    cscan = duckdb.connect()

    def ingest(kind: str):
        cing.execute("DROP TABLE IF EXISTS t")
        if kind == "csv":
            cing.execute(f"CREATE TABLE t AS SELECT * FROM read_csv_auto('{qpath(slice_csv)}', header=true)")
        else:
            cing.execute(f"CREATE TABLE t AS SELECT * FROM read_parquet('{qpath(slice_pq)}')")

    csv_src = f"read_csv_auto('{qpath(slice_csv)}', header=true)"
    pq_src = f"read_parquet('{qpath(slice_pq)}')"

    def scan_file(src: str):
        cscan.execute(
            f"SELECT PULocationID, COUNT(*), SUM(total_amount) FROM {src} GROUP BY 1"
        ).fetchall()

    csv_load = timed(lambda: ingest("csv"), n=2)
    pq_load = timed(lambda: ingest("parquet"), n=2)
    csv_scan = timed(lambda: scan_file(csv_src), n=3)
    pq_scan = timed(lambda: scan_file(pq_src), n=3)
    cing.close()
    cscan.close()

    keys = ["point_lookup", "range_agg", "groupby", "join", "window"]
    workloads = {k: {} for k in keys}
    for k in keys:
        sql = fmt_sql(k)
        nrun = 2 if k in {"join", "window"} else 3
        workloads[k]["sqlite"] = timed(sq_fetch(sq, sql), n=nrun)
        workloads[k]["duckdb_native"] = timed(dk_fetch(dk, sql), n=3)
        workloads[k]["duckdb_parquet_view"] = timed(dk_fetch(dv, sql), n=3)
        print(f"  {k:12s}  sqlite={workloads[k]['sqlite']['mean_s']:.4f}s  "
              f"duck={workloads[k]['duckdb_native']['mean_s']:.4f}s", flush=True)
    pd_wl = pandas_workloads(trips_df, zones_df)
    for k in keys:
        workloads[k]["pandas"] = pd_wl[k]

    dk_full = duckdb.connect()
    dk_full.execute(
        f"CREATE TABLE trips AS SELECT row_number() OVER () AS trip_id, PULocationID, total_amount "
        f"FROM read_parquet('{qpath(full_pq)}')"
    )
    dk_full.execute(
        f"CREATE TABLE zones AS SELECT * FROM read_csv_auto('{qpath(zones_csv)}', header=true)"
    )
    scaling = []
    sq_fetch(sq, fmt_sql("scale", n=SCALE_SQLITE[0]))()
    dk_fetch(dk, fmt_sql("scale", n=SCALE_SQLITE[0]))()
    dk_fetch(dk_full, fmt_sql("scale", n=SCALE_SQLITE[0]))()
    for n in SCALE_DUCK:
        row = {"n": n, "sqlite_s": None, "duckdb_s": None}
        sql = fmt_sql("scale", n=n)
        if n <= SQLITE_N:
            row["sqlite_s"] = timed(sq_fetch(sq, sql), n=1, warmup=False)["mean_s"]
        row["duckdb_s"] = timed(dk_fetch(dk_full, sql), n=2, warmup=False)["mean_s"]
        scaling.append(row)
        print(f"  scale n={n:,}  sqlite={row['sqlite_s']}  duck={row['duckdb_s']:.4f}s", flush=True)

    dfull = duckdb.connect()
    dfull.execute(f"CREATE VIEW trips AS SELECT * FROM read_parquet('{qpath(full_pq)}')")
    dfull.execute(f"CREATE VIEW zones AS SELECT * FROM read_csv_auto('{qpath(zones_csv)}', header=true)")
    full_point = (
        "SELECT * FROM trips WHERE PULocationID = 161 AND VendorID = 1 "
        "AND trip_distance BETWEEN 1.40 AND 1.50 LIMIT 1"
    )
    full_metrics = {
        "n_rows": full_rows,
        "point_lookup_s": timed(dk_fetch(dfull, full_point), n=2)["mean_s"],
        "range_agg_s": timed(dk_fetch(dfull, fmt_sql("range_agg")), n=2)["mean_s"],
        "groupby_s": timed(dk_fetch(dfull, fmt_sql("groupby")), n=2)["mean_s"],
        "join_s": timed(dk_fetch(dfull, fmt_sql("join")), n=2)["mean_s"],
        "window_s": timed(dk_fetch(dfull, fmt_sql("window")), n=2)["mean_s"],
    }
    dfull.close()
    print(f"full duckdb parquet view JOIN {full_metrics['join_s']:.4f}s on {full_rows:,} rows", flush=True)

    metrics = {
        "talk": "Sooraj TS - The Database Is Not Your Data Lake",
        "sources": {
            "trips": {"url": TRIPS_URL, "path": str(full_pq), "bytes": full_pq.stat().st_size,
                      "rows": full_rows},
            "zones": {"url": ZONES_URL, "path": str(zones_csv), "bytes": zones_csv.stat().st_size,
                      "rows": zone_rows},
        },
        "sqlite_slice_rows": sqlite_n,
        "storage": {
            "n_rows": sqlite_n,
            "parquet_bytes": slice_pq.stat().st_size,
            "duckdb_native_bytes": duck_bytes,
            "sqlite_bytes": sqlite_path.stat().st_size,
            "ratio_sqlite_over_parquet": round(
                sqlite_path.stat().st_size / max(slice_pq.stat().st_size, 1), 3),
            "full_parquet_bytes": full_pq.stat().st_size,
        },
        "ingestion": {
            "n_rows": CSV_N,
            "csv_bytes": slice_csv.stat().st_size,
            "parquet_bytes": slice_pq.stat().st_size,
            "csv_load_s": csv_load["mean_s"],
            "parquet_load_s": pq_load["mean_s"],
            "csv_scan_s": csv_scan["mean_s"],
            "parquet_scan_s": pq_scan["mean_s"],
            "load_speedup": round(csv_load["mean_s"] / max(pq_load["mean_s"], 1e-9), 1),
            "scan_speedup": round(csv_scan["mean_s"] / max(pq_scan["mean_s"], 1e-9), 1),
            "speedup": round(csv_scan["mean_s"] / max(pq_scan["mean_s"], 1e-9), 1),
        },
        "workloads": workloads,
        "scaling": scaling,
        "full_parquet_duckdb": full_metrics,
        "pandas_read_parquet": {
            "seconds": pandas_read_s, "n_rows": int(len(trips_df)),
            "peak_tracemalloc_mb": py_peak / 1e6, "rss_delta_mb": pandas_rss_delta,
        },
        "zero_copy": {
            "duckdb_native_join_s": workloads["join"]["duckdb_native"]["mean_s"],
            "duckdb_parquet_join_s": workloads["join"]["duckdb_parquet_view"]["mean_s"],
            "pandas_join_s": workloads["join"]["pandas"]["mean_s"],
            "pandas_peak_rss_delta_mb": pandas_rss_delta,
        },
        "elapsed_s": time.perf_counter() - t_start,
    }
    (ART / "level2_metrics.json").write_text(json.dumps(metrics, indent=2))
    png = ART / "row03_db_vs_datalake_benchmark.png"
    draw_figure(metrics, png)
    sq.close()
    dk.close()
    dv.close()
    dk_full.close()
    print(json.dumps({
        "elapsed_s": round(metrics["elapsed_s"], 2),
        "full_rows": full_rows, "sqlite_rows": sqlite_n,
        "storage_ratio": metrics["storage"]["ratio_sqlite_over_parquet"],
        "csv_speedup": metrics["ingestion"]["speedup"],
        "png": str(png),
    }, indent=2))
    print(f"Wrote {ART / 'level2_metrics.json'} and {png}")


if __name__ == "__main__":
    main()
