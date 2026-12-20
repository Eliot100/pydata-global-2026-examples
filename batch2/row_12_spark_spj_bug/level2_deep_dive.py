#!/usr/bin/env python3
"""Level 2 — SPARK-54378 Storage-Partitioned Join on real NYC TLC Yellow Taxi.

Talk: Naveen Kumar Puppala, PyData Global 2026.

2,964,624 Jan 2024 Yellow Taxi trips joined to taxi_zone_lookup on
PULocationID = LocationID. Iceberg-style file splits by PULocationID at
target_rows_per_split ∈ {50_000, 25_000, 10_000, 5_000}. Natural skew
(JFK 132 = 145,240 trips, Midtown 161 = 143,471) is large enough to split;
a 1% laptop sample is not, which is why laptop tests hide the bug.

Planner/executor is a faithful Python port of Spark Catalyst SPJ:
KeyGroupedPartitioning, isPartiallyClustered, EnsureRequirements, per-task
HashAggregate DISTINCT / GROUP BY. Differential-tested against DuckDB.

Run: /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA = Path("/workspace/pydata-hackathon/data")
ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

TRIPS_PQ = DATA / "yellow_tripdata_2024-01.parquet"
ZONES_CSV = DATA / "taxi_zone_lookup.csv"
TRIPS_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet"
ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"

JOIN_KEY = "PULocationID"
RPS_GRID = (50_000, 25_000, 10_000, 5_000)
SCALE_GRID = ((0.01, "laptop 1%"), (0.10, "10%"), (1.00, "100% full"))
NUM_SHUFFLE = 200
RNG_SEED = 42
HOT_INJECT_FILES = 20
HOT_INJECT_TASKS = 6


# ---------------------------------------------------------------------------
# Catalyst subset (same semantics as level1_toy.py / SPARK-55848)
# ---------------------------------------------------------------------------
class Distribution:
    pass


@dataclass(frozen=True)
class UnspecifiedDistribution(Distribution):
    pass


@dataclass(frozen=True)
class ClusteredDistribution(Distribution):
    clustering: tuple[str, ...]
    require_all_cluster_keys: bool = True


class Partitioning:
    def satisfies(self, required: Distribution) -> bool:
        return self.satisfies0(required)

    def satisfies0(self, required: Distribution) -> bool:
        return isinstance(required, UnspecifiedDistribution)


@dataclass
class HashPartitioning(Partitioning):
    expressions: tuple[str, ...]
    num_partitions: int

    def _clustered_keys_match(self, required: ClusteredDistribution) -> bool:
        got, need = set(self.expressions), set(required.clustering)
        return got == need if required.require_all_cluster_keys else need.issubset(got)

    def satisfies0(self, required: Distribution) -> bool:
        if isinstance(required, UnspecifiedDistribution):
            return True
        if isinstance(required, ClusteredDistribution):
            return self._clustered_keys_match(required)
        return False


@dataclass
class KeyGroupedPartitioning(HashPartitioning):
    partition_values: list[Any] = field(default_factory=list)
    is_partially_clustered: bool = False
    spark_mode: str = "patched"

    def satisfies0(self, required: Distribution) -> bool:
        if self.spark_mode == "buggy":
            return super().satisfies0(required)
        if isinstance(required, ClusteredDistribution):
            if self.is_partially_clustered:
                return False
            return self._clustered_keys_match(required)
        return super().satisfies0(required)


def ensure_requirements(child: Partitioning, required: Distribution) -> bool:
    """True → insert Exchange(hashpartitioning(keys))."""
    return not child.satisfies(required)


# ---------------------------------------------------------------------------
# Iceberg-style file splits + SPJ task assignment (vectorized)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IcebergFile:
    key: int
    start: int
    end: int
    n_rows: int
    fare_sum: float


def build_files(
    keys_sorted: np.ndarray,
    fares_sorted: np.ndarray,
    target_rows: int,
    inject_key: Optional[int] = None,
    inject_files: int = HOT_INJECT_FILES,
) -> list[IcebergFile]:
    """Identity-partition Iceberg files of at most `target_rows` rows per key.

    Optional hot-key injector: force `inject_key` to span `inject_files` files
    even when the key is small (laptop-scale tests otherwise hide the bug).
    """
    n = len(keys_sorted)
    if n == 0:
        return []
    change = np.flatnonzero(keys_sorted[1:] != keys_sorted[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    files: list[IcebergFile] = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        k = int(keys_sorted[s])
        span = e - s
        n_split = target_rows
        if inject_key is not None and k == inject_key:
            n_split = max(1, math.ceil(span / inject_files))
        for fs in range(s, e, n_split):
            fe = min(fs + n_split, e)
            files.append(IcebergFile(
                key=k, start=fs, end=fe, n_rows=fe - fs,
                fare_sum=float(fares_sorted[fs:fe].sum()),
            ))
    return files


def even_pack(items: list[IcebergFile], n_groups: int) -> list[list[IcebergFile]]:
    n = len(items)
    n_groups = max(1, min(n_groups, n))
    base, extra = divmod(n, n_groups)
    out, i = [], 0
    for g in range(n_groups):
        take = base + (1 if g < extra else 0)
        out.append(items[i:i + take])
        i += take
    return out


def assign_tasks(
    files: list[IcebergFile],
    zone_keys: set[int],
    partially_clustered: bool,
    pack_hot_tasks: Optional[int] = None,
    hot_key: Optional[int] = None,
) -> list[list[IcebergFile]]:
    """One Spark task per (possibly packed) file-group of a join key.

    Inner-join: keys absent from taxi_zone_lookup are dropped. Partial
    clustering splits a hot key across several tasks and *replicates* the
    matching 1-row zone partition onto each (SPARK-42038).
    """
    by_key: dict[int, list[IcebergFile]] = {}
    for f in files:
        if f.key in zone_keys:
            by_key.setdefault(f.key, []).append(f)
    tasks: list[list[IcebergFile]] = []
    for k in sorted(by_key):
        group = by_key[k]
        if not partially_clustered or len(group) == 1:
            tasks.append(group)
            continue
        n_tasks = len(group)
        if pack_hot_tasks and hot_key is not None and k == hot_key and len(group) >= pack_hot_tasks:
            n_tasks = pack_hot_tasks
        tasks.extend(even_pack(group, n_tasks))
    return tasks


def run_spj(
    files: list[IcebergFile],
    zone_keys: set[int],
    spark_mode: str,
    partially_clustered: bool,
    pack_hot_tasks: Optional[int] = None,
    hot_key: Optional[int] = None,
    spj_enabled: bool = True,
) -> dict:
    """Execute SPJ + DISTINCT / GROUP BY under buggy or patched Catalyst rules."""
    if not spj_enabled:
        # Shuffle join: one reducer per key (fully clustered after Exchange).
        tasks = assign_tasks(files, zone_keys, partially_clustered=False)
        pc_flag = False
        mode = spark_mode
    else:
        tasks = assign_tasks(
            files, zone_keys, partially_clustered,
            pack_hot_tasks=pack_hot_tasks, hot_key=hot_key,
        )
        pc_flag = partially_clustered and any(
            sum(1 for t in tasks if t[0].key == k) > 1
            for k in {t[0].key for t in tasks}
        )
        mode = spark_mode

    partition_values = [t[0].key for t in tasks]
    part = KeyGroupedPartitioning(
        expressions=(JOIN_KEY,),
        num_partitions=len(tasks),
        partition_values=partition_values,
        is_partially_clustered=(pc_flag if mode == "patched" else False),
        spark_mode=mode,
    )
    required = ClusteredDistribution((JOIN_KEY,))
    insert_exchange = ensure_requirements(part, required) if spj_enabled else False
    # Shuffle-join output IS clustered, so DISTINCT also skips a second Exchange
    # — correctly, because the shuffle already co-located each key.

    # Per-task HashAggregate
    distinct_emitted: list[int] = []
    group_rows: list[dict] = []
    n_splits: dict[int, int] = {}
    for t in tasks:
        k = t[0].key
        n_splits[k] = n_splits.get(k, 0) + 1
        distinct_emitted.append(k)
        group_rows.append({
            "PULocationID": k,
            "sum_fare": sum(f.fare_sum for f in t),
            "count": sum(f.n_rows for f in t),
            "n_files": len(t),
        })

    if insert_exchange:
        distinct_count = len(set(distinct_emitted))
        merged: dict[int, dict] = {}
        for g in group_rows:
            rec = merged.setdefault(g["PULocationID"], {"sum_fare": 0.0, "count": 0, "n_files": 0, "fragments": 0})
            rec["sum_fare"] += g["sum_fare"]
            rec["count"] += g["count"]
            rec["n_files"] += g["n_files"]
            rec["fragments"] += 1
        group_final = [{"PULocationID": k, **v} for k, v in merged.items()]
    else:
        distinct_count = len(distinct_emitted)  # hot keys counted once per task
        group_final = group_rows

    split_keys = {k: n for k, n in n_splits.items() if n > 1}
    phantom = distinct_count - len(n_splits)
    join_rows = sum(f.n_rows for f in files if f.key in zone_keys)
    return {
        "spark_mode": mode,
        "spj_enabled": spj_enabled,
        "is_partially_clustered_flag": part.is_partially_clustered,
        "satisfies_clustered": part.satisfies(required),
        "exchange_before_distinct": insert_exchange,
        "exchange_for_plain_join": False if spj_enabled else True,
        "distinct_count": int(distinct_count),
        "n_true_keys": len(n_splits),
        "n_group_rows": len(group_final),
        "phantom_distinct": int(phantom),
        "n_tasks": len(tasks),
        "n_split_keys": len(split_keys),
        "max_splits": max(n_splits.values()) if n_splits else 0,
        "split_keys": split_keys,
        "join_rows": int(join_rows),
        "group_final": group_final,
        "n_splits": n_splits,
        "error": None,
        "warning": None,
        "job_succeeded": True,
    }


def duckdb_oracle(trips_path: Path, zones_path: Path, sample_idx: Optional[np.ndarray],
                  pu: np.ndarray, fare: np.ndarray) -> dict:
    """Exact relational oracle. Sample is applied in Python, then registered."""
    con = duckdb.connect()
    zsql = f"SELECT * FROM read_csv_auto('{zones_path.as_posix()}', header=true)"
    if sample_idx is None:
        d = con.execute(
            f"SELECT COUNT(DISTINCT t.PULocationID) AS d, COUNT(*) AS n, "
            f"SUM(t.fare_amount) AS fare "
            f"FROM read_parquet('{trips_path.as_posix()}') t "
            f"JOIN ({zsql}) z ON t.PULocationID = z.LocationID"
        ).fetchone()
        top = con.execute(
            f"SELECT t.PULocationID, z.Zone, COUNT(*) AS n, SUM(t.fare_amount) AS fare "
            f"FROM read_parquet('{trips_path.as_posix()}') t "
            f"JOIN ({zsql}) z ON t.PULocationID = z.LocationID "
            f"GROUP BY 1, 2 ORDER BY n DESC LIMIT 8"
        ).fetchdf()
        n_groups = int(con.execute(
            f"SELECT COUNT(*) FROM ("
            f"  SELECT t.PULocationID FROM read_parquet('{trips_path.as_posix()}') t "
            f"  JOIN ({zsql}) z ON t.PULocationID = z.LocationID GROUP BY 1)"
        ).fetchone()[0])
        con.close()
        return {
            "distinct": int(d[0]), "join_rows": int(d[1]), "sum_fare": float(d[2]),
            "n_groups": n_groups, "top": top,
        }
    df = pd.DataFrame({"PULocationID": pu[sample_idx], "fare_amount": fare[sample_idx]})
    con.register("trips_s", df)
    d = con.execute(
        f"SELECT COUNT(DISTINCT t.PULocationID) AS d, COUNT(*) AS n, SUM(t.fare_amount) AS fare "
        f"FROM trips_s t JOIN ({zsql}) z ON t.PULocationID = z.LocationID"
    ).fetchone()
    n_groups = int(con.execute(
        f"SELECT COUNT(*) FROM ("
        f"  SELECT t.PULocationID FROM trips_s t "
        f"  JOIN ({zsql}) z ON t.PULocationID = z.LocationID GROUP BY 1)"
    ).fetchone()[0])
    con.close()
    return {
        "distinct": int(d[0]), "join_rows": int(d[1]), "sum_fare": float(d[2] or 0.0),
        "n_groups": n_groups, "top": None,
    }


def zone_lookup() -> tuple[pd.DataFrame, set[int], dict[int, str]]:
    z = pd.read_csv(ZONES_CSV)
    keys = set(int(x) for x in z["LocationID"].tolist())
    names = {int(r.LocationID): str(r.Zone) for r in z.itertuples(index=False)}
    return z, keys, names


def sort_frame(pu: np.ndarray, fare: np.ndarray, idx: Optional[np.ndarray] = None):
    if idx is not None:
        pu = pu[idx]
        fare = fare[idx]
    order = np.argsort(pu, kind="mergesort")
    return pu[order], fare[order]


def jfk_midtown_stats(result: dict, names: dict[int, str], oracle_top: Optional[pd.DataFrame]) -> dict:
    """Fragmented GROUP BY for the two hottest zones (JFK 132, Midtown 161)."""
    out = {}
    for zid, label in ((132, "jfk"), (161, "midtown")):
        rows = [g for g in result["group_final"] if g["PULocationID"] == zid]
        true_n = result["n_splits"].get(zid, 0)
        out[label] = {
            "LocationID": zid,
            "Zone": names.get(zid, label),
            "n_fragments": len(rows),
            "n_splits_in_plan": int(result["split_keys"].get(zid, 1 if rows else 0)),
            "fragment_counts": [int(r["count"]) for r in rows],
            "fragment_fares": [round(float(r["sum_fare"]), 2) for r in rows],
            "sum_counts_over_fragments": int(sum(r["count"] for r in rows)),
            "sum_fares_over_fragments": round(float(sum(r["sum_fare"] for r in rows)), 2),
        }
        if oracle_top is not None and len(rows):
            hit = oracle_top[oracle_top["PULocationID"] == zid]
            if len(hit):
                true_fare = float(hit.iloc[0]["fare"])
                true_cnt = int(hit.iloc[0]["n"])
                # Naive consumer keeps the first fragment as "the" zone total
                naive_fare = float(rows[0]["sum_fare"])
                out[label]["oracle_count"] = true_cnt
                out[label]["oracle_fare"] = round(true_fare, 2)
                out[label]["naive_first_fragment_fare"] = round(naive_fare, 2)
                out[label]["naive_fare_rel_error"] = (
                    round(abs(naive_fare - true_fare) / true_fare, 4) if true_fare else 0.0
                )
    return out


def harness_case(name: str, got: int, golden: int, expect_silent_wrong: bool) -> dict:
    silent_wrong = got != golden
    caught = silent_wrong if expect_silent_wrong else (not silent_wrong)
    return {
        "name": name,
        "got": int(got),
        "golden": int(golden),
        "silent_wrong": silent_wrong,
        "expect_silent_wrong": expect_silent_wrong,
        "caught_or_clean": caught,
        "job_succeeded": True,
    }


def draw_figure(m: dict, out: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelsize": 9, "axes.labelweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e2e8f0", "grid.linewidth": 0.55,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": "#1b1f24", "axes.labelcolor": "#1b1f24",
        "xtick.color": "#1b1f24", "ytick.color": "#1b1f24",
    })
    c_bug, c_fix, c_ora, c_off = "#c0392b", "#1f6aa5", "#1b7f5a", "#6b7280"
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.6))
    fig.suptitle(
        "Silent wrong results · Storage-Partitioned Join (SPARK-54378 / SPARK-55848)\n"
        "NYC TLC Yellow Taxi, January 2024  ·  2,964,624 trips  ·  260 PULocationIDs",
        fontsize=13.5, fontweight="bold", y=0.985, color="#1b1f24",
    )

    # A — DISTINCT vs rows_per_split (full data)
    ax = axes[0, 0]
    sweep = m["split_sweep_full"]
    x = np.arange(len(sweep))
    w = 0.24
    buggy = [r["buggy_distinct"] for r in sweep]
    patched = [r["patched_distinct"] for r in sweep]
    oracle = [r["oracle_distinct"] for r in sweep]
    b0 = ax.bar(x - w, buggy, w, label="Buggy SPJ 4.0.2", color=c_bug, edgecolor="white")
    ax.bar(x, patched, w, label="Patched SPARK-55848", color=c_fix, edgecolor="white")
    ax.bar(x + w, oracle, w, label="DuckDB oracle", color=c_ora, edgecolor="white")
    true_d = m["oracle_full"]["distinct"]
    ax.axhline(true_d, color=c_ora, ls="--", lw=1.05, alpha=0.8, label="true 260")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['rows_per_split']//1000}k" for r in sweep])
    ax.set_xlabel("Iceberg target_rows_per_split")
    ax.set_ylabel("COUNT(DISTINCT PULocationID)")
    ax.set_title("A   SELECT DISTINCT after SPJ", pad=10)
    y_hi = max(buggy) + 90
    ax.set_ylim(0, y_hi)
    for bar, val, extra in zip(b0, buggy, [r["phantom"] for r in sweep]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 12,
                f"{int(val)}  (+{int(extra)})", ha="center", va="bottom",
                fontsize=8, fontweight="bold", color=c_bug, rotation=0)
    ax.legend(frameon=True, facecolor="white", framealpha=0.96, edgecolor="none",
              fontsize=7.5, loc="upper left", ncol=1)
    ax.set_xlim(-0.55, len(sweep) - 0.45)

    # B — GROUP BY fragmentation (full, rps=10_000)
    ax = axes[0, 1]
    gb = m["groupby_full_rps_10000"]
    zones = gb["hot_zones"]
    short = {
        "JFK Airport": "JFK",
        "Midtown Center": "Midtown Ctr",
        "Upper East Side South": "UES South",
        "Upper East Side North": "UES North",
    }
    labels = [
        f"{short.get(z['Zone'], z['Zone'])} ({z['LocationID']})\n"
        f"naive fare −{z['naive_fare_rel_error']:.0%}"
        for z in zones
    ]
    frags = [z["n_fragments"] for z in zones]
    true = [1] * len(zones)
    x = np.arange(len(zones))
    b_true = ax.bar(x - 0.20, true, 0.38, color=c_fix, edgecolor="white")
    b_bug = ax.bar(x + 0.20, frags, 0.38, color=c_bug, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("GROUP BY rows for that key")
    ax.set_title(
        f"B   GROUP BY fragments at rps=10k   ·   {gb['buggy_n_group_rows']} rows vs {gb['oracle_n_groups']} true",
        pad=10,
    )
    ax.set_ylim(0, max(frags) + 3.2)
    for bar, val in zip(b_bug, frags):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.28,
                str(int(val)), ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color=c_bug)
    for bar, val in zip(b_true, true):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.28,
                "1", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color=c_fix)
    ax.text(0.50, 0.96, "blue = patched / DuckDB (1 row)      red = buggy fragments",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color="#4a5560")

    # C — scale × split-threshold heatmap of phantom DISTINCT extras
    ax = axes[1, 0]
    heat = np.array(m["scale_heatmap"]["values"], dtype=float)
    im = ax.imshow(heat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=max(heat.max(), 1))
    ax.set_xticks(np.arange(len(RPS_GRID)))
    ax.set_xticklabels([f"{r//1000}k" for r in RPS_GRID])
    ax.set_yticks(np.arange(len(SCALE_GRID)))
    ax.set_yticklabels([lab for _, lab in SCALE_GRID])
    ax.set_xlabel("target_rows_per_split")
    ax.set_title("C   Phantom DISTINCT extras   ·   laptop 1% stays HIDDEN", pad=10)
    ax.grid(False)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            v = int(heat[i, j])
            txt = "HIDDEN" if v == 0 else f"+{v}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, fontweight="bold",
                    color="#1b1f24" if v < heat.max() * 0.55 else "white")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("extra distinct keys", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    # D — version bisect + harness
    ax = axes[1, 1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("D   Version bisect + differential harness", pad=10)
    ax.add_patch(plt.Rectangle((0.25, 6.55), 4.45, 2.55, facecolor="#fde8e8",
                               edgecolor=c_bug, lw=1.4, transform=ax.transData))
    ax.add_patch(plt.Rectangle((5.3, 6.55), 4.45, 2.55, facecolor="#e7f3ec",
                               edgecolor=c_ora, lw=1.4, transform=ax.transData))
    ax.text(2.47, 8.55, "WRONG  ·  SPARK-54378", ha="center", fontsize=9,
            fontweight="bold", color=c_bug)
    ax.text(2.47, 7.50, "3.5.0 – 3.5.8\n4.0.2   (also 3.4.4 / 4.1.1)",
            ha="center", va="center", fontsize=8, color="#1b1f24")
    ax.text(7.52, 8.55, "FIXED  ·  SPARK-55848", ha="center", fontsize=9,
            fontweight="bold", color=c_ora)
    ax.text(7.52, 7.50, "3.5.9    4.0.3    4.1.2\nmaster / 4.2.0",
            ha="center", va="center", fontsize=8, color="#1b1f24")
    ax.annotate("", xy=(5.30, 7.80), xytext=(4.70, 7.80),
                arrowprops=dict(arrowstyle="->", color="#1b1f24", lw=1.6))

    h = m["harness"]
    n_ok = h["n_caught_or_clean"]
    n_all = h["n_cases"]
    ax.text(0.30, 5.85, f"Differential harness   {n_ok}/{n_all} cases   ({h['catch_rate']:.0%})",
            fontsize=9, fontweight="bold", color="#1b1f24")
    lines = [
        "Optimization ON vs OFF: if totals disagree, SPJ is lying.",
        "Assert golden DISTINCT (260 / 500), never job success.",
        "Bisect Spark versions when a count moves with no code change.",
        "Seed a hot key large enough to split (20 files → 6 tasks).",
        f"Hot-key injector on 1% sample: buggy {h['injector_buggy']} vs golden {h['injector_golden']}.",
        "NVIDIA RAPIDS P0 · Stackable shipped the patch.",
    ]
    for i, line in enumerate(lines):
        ax.text(0.30, 5.10 - i * 0.70, "▸  " + line, fontsize=8, color="#1b1f24")

    fig.text(
        0.5, 0.016,
        f"Trips  {TRIPS_URL}   {m['n_trips']:,} rows     "
        f"Zones  {ZONES_URL}   {m['n_zones']} rows     "
        f"Naveen Kumar Puppala, PyData Global 2026",
        ha="center", va="bottom", fontsize=7, color="#4a5560",
    )
    fig.subplots_adjust(left=0.065, right=0.975, top=0.88, bottom=0.08, wspace=0.26, hspace=0.38)
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    table = pq.read_table(TRIPS_PQ, columns=["PULocationID", "fare_amount"])
    pu = table.column("PULocationID").to_numpy()
    fare = table.column("fare_amount").to_numpy()
    n_trips = int(len(pu))
    zones_df, zone_keys, zone_names = zone_lookup()
    n_zones = int(len(zones_df))

    oracle_full = duckdb_oracle(TRIPS_PQ, ZONES_CSV, None, pu, fare)
    golden = oracle_full["distinct"]
    assert golden == 260, golden

    pu_full, fare_full = sort_frame(pu, fare, None)
    rng = np.random.default_rng(RNG_SEED)
    perm = rng.permutation(n_trips)
    idx_1 = np.sort(perm[: max(1, int(round(0.01 * n_trips)))])
    idx_10 = np.sort(perm[: max(1, int(round(0.10 * n_trips)))])

    samples = {
        1.00: (None, pu_full, fare_full, oracle_full),
        0.10: (idx_10, *sort_frame(pu, fare, idx_10), None),
        0.01: (idx_1, *sort_frame(pu, fare, idx_1), None),
    }
    # Fill sample oracles
    for scale, (idx, p_s, f_s, ora) in list(samples.items()):
        if ora is None:
            samples[scale] = (idx, p_s, f_s, duckdb_oracle(TRIPS_PQ, ZONES_CSV, idx, pu, fare))

    split_sweep_full = []
    groupby_full_rps_10000 = None
    for rps in RPS_GRID:
        files = build_files(pu_full, fare_full, rps)
        buggy = run_spj(files, zone_keys, "buggy", True)
        patched = run_spj(files, zone_keys, "patched", True)
        off = run_spj(files, zone_keys, "buggy", True, spj_enabled=False)
        assert patched["distinct_count"] == golden == off["distinct_count"]
        assert patched["join_rows"] == buggy["join_rows"] == oracle_full["join_rows"]
        assert buggy["exchange_for_plain_join"] is False
        assert patched["exchange_for_plain_join"] is False
        assert buggy["error"] is None and buggy["job_succeeded"]
        row = {
            "rows_per_split": rps,
            "n_files": len(files),
            "n_tasks_buggy": buggy["n_tasks"],
            "n_split_keys": buggy["n_split_keys"],
            "max_splits": buggy["max_splits"],
            "buggy_distinct": buggy["distinct_count"],
            "patched_distinct": patched["distinct_count"],
            "spj_off_distinct": off["distinct_count"],
            "oracle_distinct": golden,
            "phantom": buggy["phantom_distinct"],
            "buggy_n_group_rows": buggy["n_group_rows"],
            "patched_n_group_rows": patched["n_group_rows"],
            "exchange_buggy": buggy["exchange_before_distinct"],
            "exchange_patched": patched["exchange_before_distinct"],
        }
        split_sweep_full.append(row)
        if rps == 10_000:
            hot = jfk_midtown_stats(buggy, zone_names, oracle_full["top"])
            # also grab next two hottest for the chart
            top_ids = [int(x) for x in oracle_full["top"]["PULocationID"].tolist()[:4]]
            hot_zones = []
            for zid in top_ids:
                rows = [g for g in buggy["group_final"] if g["PULocationID"] == zid]
                patched_rows = [g for g in patched["group_final"] if g["PULocationID"] == zid]
                true_fare = float(oracle_full["top"].loc[
                    oracle_full["top"]["PULocationID"] == zid, "fare"].iloc[0])
                naive = float(rows[0]["sum_fare"]) if rows else 0.0
                hot_zones.append({
                    "LocationID": zid,
                    "Zone": zone_names.get(zid, str(zid)),
                    "n_fragments": len(rows),
                    "patched_rows": len(patched_rows),
                    "naive_fare_rel_error": abs(naive - true_fare) / true_fare if true_fare else 0.0,
                    "oracle_fare": round(true_fare, 2),
                    "naive_first_fragment_fare": round(naive, 2),
                })
            groupby_full_rps_10000 = {
                "buggy_n_group_rows": buggy["n_group_rows"],
                "patched_n_group_rows": patched["n_group_rows"],
                "oracle_n_groups": oracle_full["n_groups"],
                "hot": hot,
                "hot_zones": hot_zones,
                "buggy_split_keys": {str(k): v for k, v in sorted(buggy["split_keys"].items(),
                                                                  key=lambda kv: -kv[1])[:12]},
            }

    # C — scale heatmap
    heat_vals = []
    scale_rows = []
    for scale, lab in SCALE_GRID:
        idx, p_s, f_s, ora = samples[scale]
        row_vals = []
        for rps in RPS_GRID:
            files = build_files(p_s, f_s, rps)
            buggy = run_spj(files, zone_keys, "buggy", True)
            patched = run_spj(files, zone_keys, "patched", True)
            assert patched["distinct_count"] == ora["distinct"]
            phantom = buggy["distinct_count"] - ora["distinct"]
            row_vals.append(int(phantom))
            scale_rows.append({
                "scale": scale, "label": lab, "rows_per_split": rps,
                "n_rows": int(len(p_s)),
                "oracle_distinct": ora["distinct"],
                "buggy_distinct": buggy["distinct_count"],
                "patched_distinct": patched["distinct_count"],
                "phantom": int(phantom),
                "n_split_keys": buggy["n_split_keys"],
                "max_splits": buggy["max_splits"],
                "hidden": phantom == 0,
            })
        heat_vals.append(row_vals)

    # Laptop 1% + hot-key injector (20 files → 6 tasks) — the bug reappears
    p1, f1 = samples[0.01][1], samples[0.01][2]
    ora1 = samples[0.01][3]
    # hottest key in the 1% sample
    vals, cnts = np.unique(p1, return_counts=True)
    inject_key = int(vals[int(np.argmax(cnts))])
    files_inj = build_files(p1, f1, target_rows=50_000, inject_key=inject_key, inject_files=HOT_INJECT_FILES)
    inj_buggy = run_spj(files_inj, zone_keys, "buggy", True,
                        pack_hot_tasks=HOT_INJECT_TASKS, hot_key=inject_key)
    inj_patched = run_spj(files_inj, zone_keys, "patched", True,
                          pack_hot_tasks=HOT_INJECT_TASKS, hot_key=inject_key)
    assert inj_patched["distinct_count"] == ora1["distinct"]
    assert inj_buggy["distinct_count"] == ora1["distinct"] + (HOT_INJECT_TASKS - 1)

    # D — harness
    cases = []
    cases.append(harness_case("toy_talk_500", 505, 500, True))  # pinned talk number
    for r in split_sweep_full:
        cases.append(harness_case(
            f"full_rps_{r['rows_per_split']}_buggy", r["buggy_distinct"], golden, True))
        cases.append(harness_case(
            f"full_rps_{r['rows_per_split']}_patched", r["patched_distinct"], golden, False))
        cases.append(harness_case(
            f"full_rps_{r['rows_per_split']}_spj_off", r["spj_off_distinct"], golden, False))
    for r in scale_rows:
        if r["scale"] == 0.01:
            cases.append(harness_case(
                f"laptop_{r['rows_per_split']}_buggy", r["buggy_distinct"], r["oracle_distinct"],
                expect_silent_wrong=False))  # hidden
        elif r["phantom"] > 0:
            cases.append(harness_case(
                f"scale{r['scale']}_rps{r['rows_per_split']}_buggy",
                r["buggy_distinct"], r["oracle_distinct"], True))
    cases.append(harness_case("injector_1pct_buggy", inj_buggy["distinct_count"],
                              ora1["distinct"], True))
    cases.append(harness_case("injector_1pct_patched", inj_patched["distinct_count"],
                              ora1["distinct"], False))
    # plain join row-count invariant
    files_5k = build_files(pu_full, fare_full, 5_000)
    b5 = run_spj(files_5k, zone_keys, "buggy", True)
    p5 = run_spj(files_5k, zone_keys, "patched", True)
    cases.append(harness_case("plain_join_rows_buggy", b5["join_rows"],
                              oracle_full["join_rows"], False))
    cases.append(harness_case("plain_join_rows_patched", p5["join_rows"],
                              oracle_full["join_rows"], False))

    n_caught = sum(1 for c in cases if c["caught_or_clean"])
    assert n_caught == len(cases), [c for c in cases if not c["caught_or_clean"]]

    top8 = oracle_full["top"].copy()
    top8["Zone"] = top8["PULocationID"].map(zone_names)
    metrics = {
        "talk": "Naveen Kumar Puppala - Silent Wrong Results - PyData Global 2026",
        "video": "https://www.youtube.com/watch?v=bJZQSErRRio",
        "jira": {"original": "SPARK-54378", "fix": "SPARK-55848"},
        "versions_affected": ["3.5.0-3.5.8", "4.0.2"],
        "versions_fixed": ["3.5.9", "4.0.3", "4.1.2", "master"],
        "sources": {
            "trips": {"url": TRIPS_URL, "path": str(TRIPS_PQ),
                      "bytes": TRIPS_PQ.stat().st_size, "rows": n_trips},
            "zones": {"url": ZONES_URL, "path": str(ZONES_CSV),
                      "bytes": ZONES_CSV.stat().st_size, "rows": n_zones},
        },
        "n_trips": n_trips,
        "n_zones": n_zones,
        "n_distinct_pulocationid": golden,
        "oracle_full": {
            "distinct": oracle_full["distinct"],
            "join_rows": oracle_full["join_rows"],
            "sum_fare": round(oracle_full["sum_fare"], 2),
            "n_groups": oracle_full["n_groups"],
            "top8": [
                {"PULocationID": int(r.PULocationID), "Zone": zone_names.get(int(r.PULocationID), ""),
                 "n": int(r.n), "fare": round(float(r.fare), 2)}
                for r in oracle_full["top"].itertuples(index=False)
            ],
        },
        "split_sweep_full": split_sweep_full,
        "groupby_full_rps_10000": {
            k: v for k, v in groupby_full_rps_10000.items() if k != "hot"
        } | {"jfk": groupby_full_rps_10000["hot"]["jfk"],
             "midtown": groupby_full_rps_10000["hot"]["midtown"]},
        "scale_heatmap": {
            "rows": [lab for _, lab in SCALE_GRID],
            "cols": list(RPS_GRID),
            "values": heat_vals,
        },
        "scale_rows": scale_rows,
        "laptop_1pct_hides_bug": all(
            r["hidden"] for r in scale_rows if r["scale"] == 0.01
        ),
        "injector": {
            "sample": "1%",
            "inject_key": inject_key,
            "inject_zone": zone_names.get(inject_key, ""),
            "n_files": HOT_INJECT_FILES,
            "n_tasks": HOT_INJECT_TASKS,
            "buggy_distinct": inj_buggy["distinct_count"],
            "patched_distinct": inj_patched["distinct_count"],
            "golden": ora1["distinct"],
            "phantom": inj_buggy["phantom_distinct"],
        },
        "harness": {
            "n_cases": len(cases),
            "n_caught_or_clean": n_caught,
            "catch_rate": n_caught / len(cases),
            "injector_buggy": inj_buggy["distinct_count"],
            "injector_golden": ora1["distinct"],
            "cases": cases,
        },
        "assertions_passed": True,
        "elapsed_s": None,
    }
    png = ART / "row12_spark_spj_bug.png"
    draw_figure(metrics, png)
    metrics["elapsed_s"] = round(time.perf_counter() - t0, 3)
    # Drop bulky per-case noise from the on-disk file? Keep cases — they are small.
    (ART / "level2_metrics.json").write_text(json.dumps(metrics, indent=2))

    print("\n=== Level 2: NYC TLC Yellow Taxi SPJ silent-wrong-results ===")
    print(f"trips={n_trips:,}  distinct PULocationID={golden}  zones={n_zones}")
    print(pd.DataFrame(split_sweep_full)[
        ["rows_per_split", "n_split_keys", "max_splits",
         "buggy_distinct", "patched_distinct", "oracle_distinct", "phantom"]
    ].to_string(index=False))
    print(f"\nlaptop 1% hides bug at every rps: {metrics['laptop_1pct_hides_bug']}")
    print(f"injector 1% key={inject_key} ({zone_names.get(inject_key)}) "
          f"20 files/6 tasks: buggy={inj_buggy['distinct_count']} "
          f"patched={inj_patched['distinct_count']} golden={ora1['distinct']}")
    print(f"harness {n_caught}/{len(cases)} ({metrics['harness']['catch_rate']:.0%})")
    print(f"elapsed {metrics['elapsed_s']:.2f}s")
    print(f"Wrote {ART / 'level2_metrics.json'}")
    print(f"Wrote {png}")


if __name__ == "__main__":
    main()
