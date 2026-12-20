#!/usr/bin/env python3
"""Level 2 — Apache DataSketches on 3.07M real NYC TLC Yellow Taxi trips (Jan 2023).

Talk analog: US property/transaction extracts sketched into a hierarchical KV of
serialized blobs (Bigtable in production). Here the event stream is the public
NYC TLC January 2023 yellow-trip parquet (3,066,766 rows) plus the TLC taxi
zone lookup. Same mechanics: HLL distinct keys, Theta set ops, KLL quantiles,
daily×borough leaves, weekly/monthly & borough→citywide rollups, SQLite KV of
sketch blobs, dirty-partition ledger rebuilds on late corrections.

Not reproduced: BigQuery, Beam/Dataflow, Postgres, Debezium, Kafka, Flink, Bigtable.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from datasketches import (
    compact_theta_sketch,
    hll_sketch,
    hll_union,
    kll_floats_sketch,
    theta_a_not_b,
    theta_intersection,
    theta_union,
    update_theta_sketch,
)

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

DATA_PARQUET = Path(
    "/workspace/pydata-hackathon/data/row29_nyc_taxi/yellow_tripdata_2023-01.parquet"
)
ZONE_CSV = Path("/workspace/pydata-hackathon/data/taxi_zone_lookup.csv")

N_EXPECTED = 3_066_766
HLL_LG_K = (8, 10, 12, 14)
THETA_LG_K = (10, 12, 14)
KLL_K = (100, 200, 400)
HLL_STORE_LGK = 12
THETA_STORE_LGK = 12
KLL_STORE_K = 200
AIRPORT_LOCS = (1, 132, 138)  # EWR, JFK, LGA
AIRPORT_RATECODES = (2.0, 3.0)  # JFK, Newark
HIGH_TIP = 5.0
BOROUGHS = (
    "Bronx",
    "Brooklyn",
    "EWR",
    "Manhattan",
    "Queens",
    "Staten Island",
    "Unknown",
)
N_BOR = len(BOROUGHS)
N_DAYS = 31
N_LEAVES = N_DAYS * N_BOR  # 217
PHANTOM_N = 8_000
PHANTOM_FARE = 999.0
DIRTY = ((14, 3), (21, 4))  # 0-index day 15 Jan Manhattan, 22 Jan Queens
QUERY_DAYS = 21  # 3 weeks: Jan 1–21
WEEKS_FOR_QUERY = (0, 1, 2)


def rel_err(est: float, exact: float) -> float:
    if exact == 0:
        return 0.0 if est == 0 else float("inf")
    return float(abs(float(est) - float(exact)) / float(exact))


def py(x):
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def pack_od_hour(pu, do, hour) -> np.ndarray:
    return (
        pu.astype(np.int64) * 10_000
        + do.astype(np.int64) * 100
        + hour.astype(np.int64)
    )


def pack_od(pu, do) -> np.ndarray:
    return pu.astype(np.int64) * 1_000 + do.astype(np.int64)


def hll_update_ints(ids: np.ndarray, lg_k: int) -> hll_sketch:
    sk = hll_sketch(lg_k)
    for x in ids:
        sk.update(int(x))
    return sk


def theta_update_ints(ids: np.ndarray, lg_k: int) -> update_theta_sketch:
    sk = update_theta_sketch(lg_k=lg_k)
    for x in ids:
        sk.update(int(x))
    return sk


def kll_update_floats(vals: np.ndarray, k: int) -> kll_floats_sketch:
    sk = kll_floats_sketch(k)
    for v in vals:
        sk.update(float(v))
    return sk


def hll_union_many(sketches, lg_k: int = HLL_STORE_LGK) -> hll_sketch:
    u = hll_union(lg_k)
    for s in sketches:
        u.update(s)
    return u.get_result()


def kll_merge_many(sketches, k: int = KLL_STORE_K) -> kll_floats_sketch:
    acc = kll_floats_sketch(k)
    for s in sketches:
        acc.merge(s)
    return acc


def week_of(day0: int) -> int:
    return int(day0) // 7  # 0..4  (Jan 1–7, 8–14, 15–21, 22–28, 29–31)


def load_arrays():
    t_load = time.perf_counter()
    table = pq.read_table(
        DATA_PARQUET,
        columns=[
            "tpep_pickup_datetime",
            "PULocationID",
            "DOLocationID",
            "payment_type",
            "RatecodeID",
            "fare_amount",
            "tip_amount",
        ],
    )
    assert table.num_rows == N_EXPECTED, table.num_rows
    df = table.to_pandas()
    zones = pd.read_csv(ZONE_CSV)
    pu = df["PULocationID"].to_numpy(dtype=np.int64, copy=False)
    do = df["DOLocationID"].to_numpy(dtype=np.int64, copy=False)
    pt = df["payment_type"].to_numpy(dtype=np.int64, copy=False)
    rc = df["RatecodeID"].to_numpy(dtype=np.float64, copy=False)
    fare = df["fare_amount"].to_numpy(dtype=np.float32, copy=True)
    tip = df["tip_amount"].to_numpy(dtype=np.float32, copy=True)
    ts = df["tpep_pickup_datetime"]
    hour = ts.dt.hour.to_numpy(dtype=np.int16)
    year = ts.dt.year.to_numpy(dtype=np.int16)
    month = ts.dt.month.to_numpy(dtype=np.int8)
    day = ts.dt.day.to_numpy(dtype=np.int8)
    jan = (year == 2023) & (month == 1)
    bor_by_loc = np.full(266, "Unknown", dtype=object)
    for lid, b in zip(zones["LocationID"].to_numpy(), zones["Borough"].to_numpy()):
        lid = int(lid)
        if 0 <= lid < 266:
            bor_by_loc[lid] = str(b)
    borough = bor_by_loc[np.clip(pu, 0, 265)]
    bor_id = np.empty(len(pu), dtype=np.int8)
    for i, name in enumerate(BOROUGHS):
        bor_id[borough == name] = i
    airport = (
        np.isin(pu, AIRPORT_LOCS)
        | np.isin(do, AIRPORT_LOCS)
        | np.isin(rc, AIRPORT_RATECODES)
    )
    credit = pt == 1
    high_tip = tip >= HIGH_TIP
    od_hour = pack_od_hour(pu, do, hour)
    od = pack_od(pu, do)
    trip_id = np.arange(len(pu), dtype=np.int64)
    meta = {
        "n_rows": int(len(pu)),
        "n_january": int(jan.sum()),
        "n_out_of_range": int((~jan).sum()),
        "load_s": time.perf_counter() - t_load,
        "parquet_bytes": int(DATA_PARQUET.stat().st_size),
        "in_memory_col_bytes": int(
            pu.nbytes
            + do.nbytes
            + pt.nbytes
            + rc.nbytes
            + fare.nbytes
            + tip.nbytes
            + hour.nbytes
            + od_hour.nbytes
        ),
    }
    arrays = {
        "pu": pu,
        "do": do,
        "fare": fare,
        "tip": tip,
        "hour": hour,
        "day": day,
        "jan": jan,
        "bor_id": bor_id,
        "airport": airport,
        "credit": credit,
        "high_tip": high_tip,
        "od_hour": od_hour,
        "od": od,
        "trip_id": trip_id,
    }
    return arrays, meta


def sweep_hll(od_hour: np.ndarray) -> tuple[list, int]:
    exact = int(np.unique(od_hour).size)
    rows = []
    for lg_k in HLL_LG_K:
        sk = hll_update_ints(od_hour, lg_k)
        blob = bytes(sk.serialize_compact())
        est = float(sk.get_estimate())
        theo = float(1.04 / np.sqrt(2**lg_k))
        row = {
            "lg_k": lg_k,
            "exact": exact,
            "estimate": est,
            "rel_error": rel_err(est, exact),
            "serialized_bytes": len(blob),
            "serialized_kb": len(blob) / 1024.0,
            "theoretical_rse": theo,
            "lower_bound_2sd": float(sk.get_lower_bound(2)),
            "upper_bound_2sd": float(sk.get_upper_bound(2)),
            "covers_exact": bool(
                sk.get_lower_bound(2) <= exact <= sk.get_upper_bound(2)
            ),
        }
        rows.append(row)
        assert row["rel_error"] < 3.5 * theo + 0.01, row
        assert row["covers_exact"], row
    return rows, exact


def sweep_theta(trip_id, credit, high_tip, airport) -> dict:
    id_cc = trip_id[credit]
    id_ht = trip_id[high_tip]
    id_air = trip_id[airport]
    exact_cc_ht = int((credit & high_tip).sum())
    exact_air_ht = int((airport & high_tip).sum())
    exact_cc_air_ht = int((credit & airport & high_tip).sum())
    exact_cc_not_air = int((credit & ~airport).sum())
    rows = []
    for lg_k in THETA_LG_K:
        th_cc = theta_update_ints(id_cc, lg_k)
        th_ht = theta_update_ints(id_ht, lg_k)
        th_air = theta_update_ints(id_air, lg_k)
        inter_cc_ht = theta_intersection()
        inter_cc_ht.update(th_cc.compact())
        inter_cc_ht.update(th_ht.compact())
        est_cc_ht = float(inter_cc_ht.get_result().get_estimate())
        inter_air_ht = theta_intersection()
        inter_air_ht.update(th_air.compact())
        inter_air_ht.update(th_ht.compact())
        est_air_ht = float(inter_air_ht.get_result().get_estimate())
        inter_both = theta_intersection()
        inter_both.update(inter_cc_ht.get_result())
        inter_both.update(inter_air_ht.get_result())
        est_both = float(inter_both.get_result().get_estimate())
        anb = theta_a_not_b()
        est_anb = float(
            anb.compute(th_cc.compact(), th_air.compact()).get_estimate()
        )
        blob_cc = bytes(th_cc.compact().serialize())
        blob_ht = bytes(th_ht.compact().serialize())
        blob_air = bytes(th_air.compact().serialize())
        row = {
            "lg_k": lg_k,
            "exact_credit_n_high_tip": exact_cc_ht,
            "est_credit_n_high_tip": est_cc_ht,
            "rel_error_credit_n_high_tip": rel_err(est_cc_ht, exact_cc_ht),
            "exact_airport_n_high_tip": exact_air_ht,
            "est_airport_n_high_tip": est_air_ht,
            "rel_error_airport_n_high_tip": rel_err(est_air_ht, exact_air_ht),
            "exact_credit_n_airport_n_high_tip": exact_cc_air_ht,
            "est_credit_n_airport_n_high_tip": est_both,
            "rel_error_triple": rel_err(est_both, exact_cc_air_ht),
            "exact_credit_not_airport": exact_cc_not_air,
            "est_credit_not_airport": est_anb,
            "rel_error_a_not_b": rel_err(est_anb, exact_cc_not_air),
            "serialized_bytes_credit": len(blob_cc),
            "serialized_bytes_high_tip": len(blob_ht),
            "serialized_bytes_airport": len(blob_air),
            "serialized_kb_three": (len(blob_cc) + len(blob_ht) + len(blob_air))
            / 1024.0,
        }
        rows.append(row)
        # Estimation-mode theta: allow ~few-percent error at lg_k=10.
        bound = 0.12 if lg_k == 10 else (0.06 if lg_k == 12 else 0.04)
        assert row["rel_error_credit_n_high_tip"] < bound, row
        assert row["rel_error_airport_n_high_tip"] < bound, row
        assert row["rel_error_triple"] < bound + 0.02, row
        rt = compact_theta_sketch.deserialize(blob_cc)
        assert abs(float(rt.get_estimate()) - float(th_cc.get_estimate())) < 1e-6
    return {
        "n_credit": int(credit.sum()),
        "n_high_tip": int(high_tip.sum()),
        "n_airport": int(airport.sum()),
        "sweep": rows,
    }


def sweep_kll(fare: np.ndarray, tip: np.ndarray) -> dict:
    exact_fare = {p: float(np.quantile(fare, p)) for p in (0.50, 0.90, 0.99)}
    exact_tip = {p: float(np.quantile(tip, p)) for p in (0.50, 0.90, 0.99)}
    out = {"fare": [], "tip": []}
    for name, vals, exact in (
        ("fare", fare, exact_fare),
        ("tip", tip, exact_tip),
    ):
        for k in KLL_K:
            sk = kll_update_floats(vals, k)
            blob = bytes(sk.serialize())
            nre = float(kll_floats_sketch.get_normalized_rank_error(k, False))
            sketch_q = {
                f"p{int(p*100)}": float(sk.get_quantile(p)) for p in (0.50, 0.90, 0.99)
            }
            rank_err = {
                f"p{int(p*100)}_rank_error": abs(
                    float(sk.get_rank(exact[p])) - p
                )
                for p in (0.50, 0.90, 0.99)
            }
            val_err = {
                f"p{int(p*100)}_rel_error": rel_err(sketch_q[f"p{int(p*100)}"], exact[p])
                for p in (0.50, 0.90, 0.99)
            }
            row = {
                "k": k,
                "n": int(sk.n),
                "serialized_bytes": len(blob),
                "serialized_kb": len(blob) / 1024.0,
                "normalized_rank_error": nre,
                "exact": {f"p{int(p*100)}": exact[p] for p in (0.50, 0.90, 0.99)},
                "sketch": sketch_q,
                **rank_err,
                **val_err,
            }
            out[name].append(row)
            assert int(sk.n) == len(vals)
            assert row["p50_rank_error"] < 4.0 * nre + 0.01, row
            assert row["p90_rank_error"] < 4.0 * nre + 0.01, row
            assert row["p99_rank_error"] < 4.0 * nre + 0.02, row
    return out


def build_leaf_store(arrays) -> dict:
    """One (HLL, KLL-fare, KLL-tip) blob per (day, borough) January leaf."""
    jan = arrays["jan"]
    day0 = arrays["day"][jan].astype(np.int16) - 1  # 0..30
    bor = arrays["bor_id"][jan]
    od_hour = arrays["od_hour"][jan]
    fare = arrays["fare"][jan]
    tip = arrays["tip"][jan]
    assert day0.min() >= 0 and day0.max() <= 30
    part = day0.astype(np.int32) * N_BOR + bor.astype(np.int32)
    order = np.argsort(part, kind="mergesort")
    part_s = part[order]
    od_s = od_hour[order]
    fare_s = fare[order]
    tip_s = tip[order]
    n = len(part_s)
    # Group boundaries.
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = part_s[1:] != part_s[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n)

    leaves = {
        "hll": [[None] * N_BOR for _ in range(N_DAYS)],
        "kll_fare": [[None] * N_BOR for _ in range(N_DAYS)],
        "kll_tip": [[None] * N_BOR for _ in range(N_DAYS)],
        "n_rows": np.zeros((N_DAYS, N_BOR), dtype=np.int32),
    }
    for s, e in zip(starts, ends):
        p = int(part_s[s])
        d, b = divmod(p, N_BOR)
        leaves["hll"][d][b] = hll_update_ints(od_s[s:e], HLL_STORE_LGK)
        leaves["kll_fare"][d][b] = kll_update_floats(fare_s[s:e], KLL_STORE_K)
        leaves["kll_tip"][d][b] = kll_update_floats(tip_s[s:e], KLL_STORE_K)
        leaves["n_rows"][d, b] = e - s
    # Empty partitions still get empty sketches (217 blobs).
    empty_hll = 0
    for d in range(N_DAYS):
        for b in range(N_BOR):
            if leaves["hll"][d][b] is None:
                leaves["hll"][d][b] = hll_sketch(HLL_STORE_LGK)
                leaves["kll_fare"][d][b] = kll_floats_sketch(KLL_STORE_K)
                leaves["kll_tip"][d][b] = kll_floats_sketch(KLL_STORE_K)
                empty_hll += 1
    leaves["n_empty"] = empty_hll
    leaves["n_populated"] = N_LEAVES - empty_hll
    return leaves


def persist_hierarchy(leaves, db_path: Path) -> dict:
    """SQLite KV of leaf + weekly/monthly × borough/citywide rollup blobs."""
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """CREATE TABLE sketch_kv (
            sketch_type TEXT NOT NULL,
            grain TEXT NOT NULL,
            period TEXT NOT NULL,
            borough TEXT NOT NULL,
            n_rows INTEGER NOT NULL,
            blob BLOB NOT NULL,
            PRIMARY KEY (sketch_type, grain, period, borough)
        )"""
    )

    def put(stype, grain, period, borough, n_rows, blob):
        conn.execute(
            "INSERT INTO sketch_kv VALUES (?,?,?,?,?,?)",
            (stype, grain, period, borough, int(n_rows), blob),
        )

    def ser_hll(sk) -> bytes:
        return bytes(sk.serialize_compact())

    def ser_kll(sk) -> bytes:
        return bytes(sk.serialize())

    # Leaves.
    for d in range(N_DAYS):
        period = f"2023-01-{d+1:02d}"
        for b, bname in enumerate(BOROUGHS):
            n = int(leaves["n_rows"][d, b])
            put("hll", "leaf_day", period, bname, n, ser_hll(leaves["hll"][d][b]))
            put(
                "kll_fare",
                "leaf_day",
                period,
                bname,
                n,
                ser_kll(leaves["kll_fare"][d][b]),
            )
            put(
                "kll_tip",
                "leaf_day",
                period,
                bname,
                n,
                ser_kll(leaves["kll_tip"][d][b]),
            )

    # Weekly borough + weekly citywide.
    n_weeks = 5
    week_hll_city = []
    week_kll_city = []
    for w in range(n_weeks):
        d0, d1 = w * 7, min((w + 1) * 7, N_DAYS)
        period = f"2023-W{w+1}"
        city_h = []
        city_kf = []
        city_n = 0
        for b, bname in enumerate(BOROUGHS):
            hs = [leaves["hll"][d][b] for d in range(d0, d1)]
            kfs = [leaves["kll_fare"][d][b] for d in range(d0, d1)]
            kts = [leaves["kll_tip"][d][b] for d in range(d0, d1)]
            mh, mkf, mkt = hll_union_many(hs), kll_merge_many(kfs), kll_merge_many(kts)
            n = int(leaves["n_rows"][d0:d1, b].sum())
            put("hll", "week", period, bname, n, ser_hll(mh))
            put("kll_fare", "week", period, bname, n, ser_kll(mkf))
            put("kll_tip", "week", period, bname, n, ser_kll(mkt))
            city_h.append(mh)
            city_kf.append(mkf)
            city_n += n
        mch, mck = hll_union_many(city_h), kll_merge_many(city_kf)
        put("hll", "week", period, "CITYWIDE", city_n, ser_hll(mch))
        put("kll_fare", "week", period, "CITYWIDE", city_n, ser_kll(mck))
        week_hll_city.append(mch)
        week_kll_city.append(mck)

    # Monthly borough + monthly citywide.
    month_city_h = []
    month_city_k = []
    month_n = 0
    for b, bname in enumerate(BOROUGHS):
        hs = [leaves["hll"][d][b] for d in range(N_DAYS)]
        kfs = [leaves["kll_fare"][d][b] for d in range(N_DAYS)]
        mh, mkf = hll_union_many(hs), kll_merge_many(kfs)
        n = int(leaves["n_rows"][:, b].sum())
        put("hll", "month", "2023-01", bname, n, ser_hll(mh))
        put("kll_fare", "month", "2023-01", bname, n, ser_kll(mkf))
        month_city_h.append(mh)
        month_city_k.append(mkf)
        month_n += n
    put(
        "hll",
        "month",
        "2023-01",
        "CITYWIDE",
        month_n,
        ser_hll(hll_union_many(month_city_h)),
    )
    put(
        "kll_fare",
        "month",
        "2023-01",
        "CITYWIDE",
        month_n,
        ser_kll(kll_merge_many(month_city_k)),
    )
    conn.commit()
    n_blobs = conn.execute("SELECT COUNT(*) FROM sketch_kv").fetchone()[0]
    blob_bytes = conn.execute(
        "SELECT SUM(LENGTH(blob)) FROM sketch_kv"
    ).fetchone()[0]
    conn.close()
    return {"n_blobs": int(n_blobs), "blob_bytes": int(blob_bytes)}


def query_three_week(db_path: Path, arrays) -> dict:
    """3-week citywide HLL: 147 leaf blobs vs 3 weekly citywide rollups."""
    conn = sqlite3.connect(str(db_path))

    def fetch(grain, periods, borough, stype="hll"):
        q = (
            "SELECT period, blob FROM sketch_kv WHERE sketch_type=? AND grain=? "
            "AND borough=? AND period IN ({})".format(
                ",".join("?" * len(periods))
            )
        )
        rows = conn.execute(q, (stype, grain, borough, *periods)).fetchall()
        return rows

    leaf_periods = [f"2023-01-{d+1:02d}" for d in range(QUERY_DAYS)]
    # Warm-up deserialize path once so timings reflect merge work.
    _ = fetch("leaf_day", leaf_periods[:1], "Manhattan")

    def merge_hll_blobs(rows):
        u = hll_union(HLL_STORE_LGK)
        for _, blob in rows:
            u.update(hll_sketch.deserialize(blob))
        return u.get_result(), len(rows)

    n_rep = 7
    leaf_rows = []
    for bname in BOROUGHS:
        leaf_rows.extend(fetch("leaf_day", leaf_periods, bname))
    t_leaf = []
    for _ in range(n_rep):
        t1 = time.perf_counter()
        leaf_sk, n_leaf = merge_hll_blobs(leaf_rows)
        t_leaf.append(time.perf_counter() - t1)
    week_periods = [f"2023-W{w+1}" for w in WEEKS_FOR_QUERY]
    week_rows = fetch("week", week_periods, "CITYWIDE")
    t_week = []
    for _ in range(n_rep):
        t1 = time.perf_counter()
        week_sk, n_week = merge_hll_blobs(week_rows)
        t_week.append(time.perf_counter() - t1)

    # Ground truth: unique OD-hour over Jan 1–21 (january only).
    jan = arrays["jan"]
    day0 = arrays["day"][jan] - 1
    mask3 = day0 < QUERY_DAYS
    exact = int(np.unique(arrays["od_hour"][jan][mask3]).size)
    leaf_est = float(leaf_sk.get_estimate())
    week_est = float(week_sk.get_estimate())
    conn.close()

    leaf_ms = 1000.0 * float(np.median(t_leaf))
    week_ms = 1000.0 * float(np.median(t_week))
    out = {
        "query": "citywide distinct (PU,DO,hour) for 2023-01-01..2023-01-21 (3 weeks)",
        "exact_distinct": exact,
        "leaf_only": {
            "n_blobs": n_leaf,
            "expected_blobs": QUERY_DAYS * N_BOR,
            "median_merge_ms": leaf_ms,
            "estimate": leaf_est,
            "rel_error": rel_err(leaf_est, exact),
        },
        "weekly_citywide_rollups": {
            "n_blobs": n_week,
            "expected_blobs": len(WEEKS_FOR_QUERY),
            "median_merge_ms": week_ms,
            "estimate": week_est,
            "rel_error": rel_err(week_est, exact),
        },
        "blob_read_reduction": n_leaf / max(n_week, 1),
        "merge_speedup": leaf_ms / week_ms if week_ms > 0 else float("inf"),
        "talk_analog": "18-month query as 1 year + 2 quarters (3 files, not 18)",
    }
    assert n_leaf == QUERY_DAYS * N_BOR, n_leaf
    assert n_week == 3, n_week
    assert out["blob_read_reduction"] > 20
    assert out["leaf_only"]["rel_error"] < 0.05
    assert out["weekly_citywide_rollups"]["rel_error"] < 0.05
    # Merged weekly and leaf-only estimates should agree closely.
    assert rel_err(week_est, leaf_est) < 0.02
    return out


def late_correction(leaves, arrays) -> dict:
    """Insert-only sketches cannot retract; rebuild 2 dirty leaves + parents."""
    jan = arrays["jan"]
    day0 = (arrays["day"][jan] - 1).astype(np.int16)
    bor = arrays["bor_id"][jan]
    od_hour = arrays["od_hour"][jan]
    fare = arrays["fare"][jan]
    exact_before = int(np.unique(od_hour).size)
    p90_before = float(np.quantile(fare, 0.90))
    p99_before = float(np.quantile(fare, 0.99))

    # Corrected raw: drop negative/zero fares in the two dirty partitions
    # (real voided trips) AND do not include the phantom batch.
    keep = np.ones(len(od_hour), dtype=bool)
    dirty_n_voided = 0
    dirty_n_rows = {}
    for d, b in DIRTY:
        part = (day0 == d) & (bor == b)
        voided = part & (fare <= 0)
        keep[voided] = False
        dirty_n_voided += int(voided.sum())
        dirty_n_rows[f"2023-01-{d+1:02d}|{BOROUGHS[b]}"] = {
            "n_part": int(part.sum()),
            "n_voided": int(voided.sum()),
        }
    od_corr = od_hour[keep]
    fare_corr = fare[keep]
    exact_corr = int(np.unique(od_corr).size)
    p90_corr = float(np.quantile(fare_corr, 0.90))
    p99_corr = float(np.quantile(fare_corr, 0.99))

    # Naive: copy current leaves, then insert a phantom erroneous batch into
    # the two dirty leaves (CDC replay of a bad file). Voids cannot be removed.
    phantom_keys = np.arange(900_000_000, 900_000_000 + PHANTOM_N, dtype=np.int64)
    naive_hll = [[None] * N_BOR for _ in range(N_DAYS)]
    naive_kll = [[None] * N_BOR for _ in range(N_DAYS)]
    for d in range(N_DAYS):
        for b in range(N_BOR):
            naive_hll[d][b] = hll_sketch.deserialize(
                bytes(leaves["hll"][d][b].serialize_compact())
            )
            naive_kll[d][b] = kll_floats_sketch.deserialize(
                bytes(leaves["kll_fare"][d][b].serialize())
            )
    for d, b in DIRTY:
        for k in phantom_keys:
            naive_hll[d][b].update(int(k))
            naive_kll[d][b].update(float(PHANTOM_FARE))
    naive_city_h = hll_union_many(
        naive_hll[d][b] for d in range(N_DAYS) for b in range(N_BOR)
    )
    naive_city_k = kll_merge_many(
        naive_kll[d][b] for d in range(N_DAYS) for b in range(N_BOR)
    )
    naive_est = float(naive_city_h.get_estimate())
    naive_p90 = float(naive_city_k.get_quantile(0.90))
    naive_p99 = float(naive_city_k.get_quantile(0.99))

    # Rebuild: flag 2 dirty leaves, rebuild those leaves from corrected raw,
    # then rebuild parent week/month/citywide from (rebuilt leaves + clean leaves).
    rebuilt_hll = [[None] * N_BOR for _ in range(N_DAYS)]
    rebuilt_kll = [[None] * N_BOR for _ in range(N_DAYS)]
    for d in range(N_DAYS):
        for b in range(N_BOR):
            rebuilt_hll[d][b] = hll_sketch.deserialize(
                bytes(leaves["hll"][d][b].serialize_compact())
            )
            rebuilt_kll[d][b] = kll_floats_sketch.deserialize(
                bytes(leaves["kll_fare"][d][b].serialize())
            )
    for d, b in DIRTY:
        part = (day0 == d) & (bor == b) & keep
        rebuilt_hll[d][b] = hll_update_ints(od_hour[part], HLL_STORE_LGK)
        rebuilt_kll[d][b] = kll_update_floats(fare[part], KLL_STORE_K)

    dirty_weeks = sorted({week_of(d) for d, _ in DIRTY})
    parents_rebuilt = []
    for w in dirty_weeks:
        parents_rebuilt.append(f"week|2023-W{w+1}|CITYWIDE")
        for _, b in DIRTY:
            if week_of(_) == w:
                parents_rebuilt.append(f"week|2023-W{w+1}|{BOROUGHS[b]}")
    parents_rebuilt.append("month|2023-01|CITYWIDE")
    for _, b in DIRTY:
        parents_rebuilt.append(f"month|2023-01|{BOROUGHS[b]}")
    parents_rebuilt = sorted(set(parents_rebuilt))

    rebuilt_city_h = hll_union_many(
        rebuilt_hll[d][b] for d in range(N_DAYS) for b in range(N_BOR)
    )
    rebuilt_city_k = kll_merge_many(
        rebuilt_kll[d][b] for d in range(N_DAYS) for b in range(N_BOR)
    )
    rebuilt_est = float(rebuilt_city_h.get_estimate())
    rebuilt_p90 = float(rebuilt_city_k.get_quantile(0.90))
    rebuilt_p99 = float(rebuilt_city_k.get_quantile(0.99))

    # From-scratch sketches on corrected raw (oracle).
    scratch_h = hll_update_ints(od_corr, HLL_STORE_LGK)
    scratch_k = kll_update_floats(fare_corr, KLL_STORE_K)
    scratch_est = float(scratch_h.get_estimate())
    scratch_p99 = float(scratch_k.get_quantile(0.99))

    n_dirty = len(DIRTY)
    dirty_pct = 100.0 * n_dirty / N_LEAVES
    out = {
        "n_leaves": N_LEAVES,
        "n_dirty_leaves": n_dirty,
        "dirty_leaf_pct": dirty_pct,
        "dirty_partitions": [
            f"2023-01-{d+1:02d}|{BOROUGHS[b]}" for d, b in DIRTY
        ],
        "dirty_partition_stats": dirty_n_rows,
        "n_voided_in_dirty": dirty_n_voided,
        "n_phantom_keys": PHANTOM_N,
        "phantom_fare_usd": PHANTOM_FARE,
        "n_parents_rebuilt": len(parents_rebuilt),
        "parents_rebuilt": parents_rebuilt,
        "exact_distinct_before": exact_before,
        "exact_distinct_corrected": exact_corr,
        "exact_p90_fare_corrected": p90_corr,
        "exact_p99_fare_corrected": p99_corr,
        "exact_p90_fare_before": p90_before,
        "exact_p99_fare_before": p99_before,
        "naive_hll_est": naive_est,
        "rebuilt_hll_est": rebuilt_est,
        "scratch_hll_est": scratch_est,
        "naive_hll_rel_error_vs_corrected": rel_err(naive_est, exact_corr),
        "rebuilt_hll_rel_error_vs_corrected": rel_err(rebuilt_est, exact_corr),
        "scratch_hll_rel_error_vs_corrected": rel_err(scratch_est, exact_corr),
        "naive_p90": naive_p90,
        "rebuilt_p90": rebuilt_p90,
        "naive_p99": naive_p99,
        "rebuilt_p99": rebuilt_p99,
        "scratch_p99": scratch_p99,
        "naive_p90_rel_error_vs_corrected": rel_err(naive_p90, p90_corr),
        "rebuilt_p90_rel_error_vs_corrected": rel_err(rebuilt_p90, p90_corr),
        "naive_p99_rel_error_vs_corrected": rel_err(naive_p99, p99_corr),
        "rebuilt_p99_rel_error_vs_corrected": rel_err(rebuilt_p99, p99_corr),
        "insert_only": True,
        "cannot_subtract": True,
    }
    assert dirty_pct < 1.0, dirty_pct
    assert out["naive_hll_rel_error_vs_corrected"] > 0.03
    assert (
        out["rebuilt_hll_rel_error_vs_corrected"]
        < out["naive_hll_rel_error_vs_corrected"] / 2
    )
    assert out["naive_p99_rel_error_vs_corrected"] > out[
        "rebuilt_p99_rel_error_vs_corrected"
    ]
    assert rel_err(rebuilt_est, scratch_est) < 0.02
    return out


def _fmt_bytes(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1e6:.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


def make_chart(metrics: dict, path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "axes.grid": True,
            "grid.alpha": 0.30,
            "grid.linestyle": "--",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.4))
    fig.suptitle(
        "Apache DataSketches at scale on 3,066,766 NYC TLC Yellow Taxi trips (Jan 2023)",
        fontsize=13,
        fontweight="bold",
    )

    c_hll, c_kll, c_th = "#0072B2", "#009E73", "#E69F00"
    c_naive, c_reb = "#D55E00", "#0072B2"

    # A — accuracy vs serialized size (log-x so HLL/KLL KB and Theta tens-of-KB separate)
    ax = axes[0, 0]
    hll = metrics["hll_sweep"]
    hx = [r["serialized_kb"] for r in hll]
    hy = [100.0 * r["rel_error"] for r in hll]
    ax.plot(
        hx, hy, "o-", color=c_hll, ms=8, lw=1.8, label="HLL distinct (PU, DO, hour)"
    )
    # Point labels live in a side table so log-x markers do not collide.
    fare_kll = metrics["kll_sweep"]["fare"]
    kx = [r["serialized_kb"] for r in fare_kll]
    ky = [100.0 * r["p99_rel_error"] for r in fare_kll]
    ax.plot(
        kx, ky, "s-", color=c_kll, ms=8, lw=1.8, label="KLL fare P99 (value rel. err.)"
    )
    th = metrics["theta"]["sweep"]
    tx = [r["serialized_kb_three"] for r in th]
    ty = [100.0 * r["rel_error_credit_n_high_tip"] for r in th]
    ax.plot(
        tx,
        ty,
        "D-",
        color=c_th,
        ms=7,
        lw=1.8,
        label="Theta credit AND high-tip (3 sketches)",
    )
    ax.set_xscale("log")
    ax.set_xlim(0.18, 1400)
    ax.set_xlabel("Serialized sketch size (KB, log scale)")
    ax.set_ylabel("Relative error vs exact (%)")
    ax.set_title("A. Accuracy vs serialized size (K / lg_k)")
    ax.legend(loc="center right", framealpha=0.95, borderpad=0.35)
    ymax_a = max(hy + ky + ty)
    ax.set_ylim(0.0, ymax_a * 1.22)
    # Three carefully placed labels; remaining K / lg_k values are in the slide.
    ax.annotate(
        f"HLL lg_k=12\n{hx[2]:.2f} KB, {hy[2]:.2f}%",
        xy=(hx[2], hy[2]),
        xytext=(6.5, 0.95),
        textcoords="data",
        fontsize=9,
        color=c_hll,
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="-", color=c_hll, lw=0.8),
    )
    ax.annotate(
        f"KLL k=100\n{kx[0]:.2f} KB, {ky[0]:.1f}%",
        xy=(kx[0], ky[0]),
        xytext=(14, -6),
        textcoords="offset points",
        fontsize=9,
        color=c_kll,
        ha="left",
        va="top",
        arrowprops=dict(arrowstyle="-", color=c_kll, lw=0.8),
    )
    ax.annotate(
        f"Theta lg_k=10\n{tx[0]:.0f} KB, {ty[0]:.2f}%",
        xy=(tx[0], ty[0]),
        xytext=(12, 14),
        textcoords="offset points",
        fontsize=9,
        color=c_th,
        ha="left",
        arrowprops=dict(arrowstyle="-", color=c_th, lw=0.8),
    )

    # B — sublinear compression
    ax = axes[0, 1]
    nbytes = [
        metrics["parquet_bytes"],
        metrics["in_memory_col_bytes"],
        metrics["exact_unique_od_hour_bytes"],
        metrics["exact_python_set_bytes"],
        metrics["working_sketches_bytes"],
    ]
    vals_mb = [n / 1e6 for n in nbytes]
    labels = [
        "Raw parquet",
        "In-memory\ncolumns",
        "Exact unique\nint64 array",
        "Exact Python\nset of keys",
        "HLL+Theta+KLL\nsketches",
    ]
    colors = ["#6c6c6c", "#9e9e9e", "#56B4E9", "#CC79A7", c_hll]
    bars = ax.bar(np.arange(5), vals_mb, color=colors, width=0.72, log=True)
    ax.set_xticks(np.arange(5), labels, fontsize=9)
    ax.set_ylabel("Size (MB, log scale)")
    ax.set_title("B. Sublinear compression: raw vs exact set vs sketches")
    for bar, n in zip(bars, nbytes):
        ax.annotate(
            _fmt_bytes(n),
            xy=(bar.get_x() + bar.get_width() / 2, n / 1e6),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ratio = metrics["compression_parquet_vs_working_sketches"]
    ax.text(
        0.03,
        0.96,
        f"parquet / sketches = {ratio:,.0f}x",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc"),
    )
    ax.set_ylim(min(vals_mb) / 10, max(vals_mb) * 8)

    # C — hierarchical rollups (blob reads are the talk metric; merge ms annotated)
    ax = axes[1, 0]
    q = metrics["three_week_query"]
    n_leaf = q["leaf_only"]["n_blobs"]
    n_week = q["weekly_citywide_rollups"]["n_blobs"]
    ms_leaf = q["leaf_only"]["median_merge_ms"]
    ms_week = q["weekly_citywide_rollups"]["median_merge_ms"]
    x = np.arange(2)
    bars = ax.bar(
        x,
        [n_leaf, n_week],
        width=0.55,
        color=["#56B4E9", "#E69F00"],
    )
    ax.set_xticks(
        x,
        [
            "Leaf-only merge\n21 days x 7 boroughs",
            "Weekly citywide\nrollups (3 weeks)",
        ],
    )
    ax.set_ylabel("Sketch blobs read")
    ax.set_title("C. 3-week citywide query: leaf-only vs hierarchical rollups")
    ax.set_ylim(0, n_leaf * 1.38)
    ax.annotate(
        f"{n_leaf} blobs\n{ms_leaf:.2f} ms merge",
        xy=(0, n_leaf),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9,
    )
    ax.annotate(
        f"{n_week} blobs\n{ms_week:.2f} ms merge",
        xy=(1, n_week),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9,
    )
    ax.text(
        0.98,
        0.96,
        f"{q['blob_read_reduction']:.0f}x fewer blob reads\n"
        f"{q['merge_speedup']:.2f}x faster merge",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc"),
    )

    # D — dirty partition rebuild
    ax = axes[1, 1]
    lc = metrics["late_correction"]
    cats = ["HLL distinct\n(PU, DO, hour)", "KLL fare P90", "KLL fare P99"]
    naive = [
        100 * lc["naive_hll_rel_error_vs_corrected"],
        100 * lc["naive_p90_rel_error_vs_corrected"],
        100 * lc["naive_p99_rel_error_vs_corrected"],
    ]
    reb = [
        100 * lc["rebuilt_hll_rel_error_vs_corrected"],
        100 * lc["rebuilt_p90_rel_error_vs_corrected"],
        100 * lc["rebuilt_p99_rel_error_vs_corrected"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    ax.bar(x - w / 2, naive, w, color=c_naive, label="Naive insert-only (phantoms stay)")
    ax.bar(x + w / 2, reb, w, color=c_reb, label="Rebuild 2 dirty leaves + parents")
    ax.set_xticks(x, cats)
    ax.set_ylabel("Relative error vs corrected exact (%)")
    ax.set_title("D. Late correction: insert-only drift vs 2-leaf rebuild")
    ymax = max(naive + reb) * 1.55 + 0.8
    ax.set_ylim(0, ymax)
    ax.legend(loc="upper left", framealpha=0.95, borderpad=0.35)
    for xi, nv, rv in zip(x, naive, reb):
        ax.annotate(
            f"{nv:.2f}%",
            (xi - w / 2, nv),
            ha="center",
            va="bottom",
            fontsize=9,
            xytext=(0, 3),
            textcoords="offset points",
        )
        ax.annotate(
            f"{rv:.2f}%",
            (xi + w / 2, rv),
            ha="center",
            va="bottom",
            fontsize=9,
            xytext=(0, 3),
            textcoords="offset points",
        )
    ax.text(
        0.98,
        0.97,
        f"{lc['n_dirty_leaves']}/{lc['n_leaves']} leaves dirty "
        f"({lc['dirty_leaf_pct']:.2f}%)\n"
        f"{lc['n_phantom_keys']:,} phantom keys + "
        f"{lc['n_voided_in_dirty']} voided fares\n"
        f"{lc['n_parents_rebuilt']} parent rollups rebuilt",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"),
    )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    arrays, meta = load_arrays()
    print(f"loaded {meta['n_rows']:,} trips in {meta['load_s']:.2f}s "
          f"(january={meta['n_january']:,}, out_of_range={meta['n_out_of_range']})")

    hll_rows, exact_od_hour = sweep_hll(arrays["od_hour"])
    print(f"HLL sweep done  exact OD-hour={exact_od_hour:,}")
    theta = sweep_theta(
        arrays["trip_id"], arrays["credit"], arrays["high_tip"], arrays["airport"]
    )
    print("Theta sweep done")
    kll = sweep_kll(arrays["fare"], arrays["tip"])
    print("KLL sweep done")

    unique_keys = np.unique(arrays["od_hour"])
    exact_set = set(map(int, unique_keys))
    exact_set_bytes = sys.getsizeof(exact_set)

    hll12 = next(r for r in hll_rows if r["lg_k"] == 12)
    th12 = next(r for r in theta["sweep"] if r["lg_k"] == 12)
    kll_fare200 = next(r for r in kll["fare"] if r["k"] == 200)
    kll_tip200 = next(r for r in kll["tip"] if r["k"] == 200)
    working_bytes = (
        hll12["serialized_bytes"]
        + th12["serialized_bytes_credit"]
        + th12["serialized_bytes_high_tip"]
        + th12["serialized_bytes_airport"]
        + kll_fare200["serialized_bytes"]
        + kll_tip200["serialized_bytes"]
    )

    tmp = tempfile.mkdtemp(prefix="datasketches_kv_")
    db_path = Path(tmp) / "sketches.sqlite"
    try:
        t_leaf = time.perf_counter()
        leaves = build_leaf_store(arrays)
        leaf_s = time.perf_counter() - t_leaf
        print(
            f"leaves built in {leaf_s:.2f}s  "
            f"populated={leaves['n_populated']}/{N_LEAVES}  empty={leaves['n_empty']}"
        )
        store = persist_hierarchy(leaves, db_path)
        print(f"SQLite KV {store['n_blobs']} blobs, {store['blob_bytes']/1024:.1f} KB")
        assert store["n_blobs"] > N_LEAVES
        q = query_three_week(db_path, arrays)
        print(
            f"3-week query  leaf blobs={q['leaf_only']['n_blobs']} "
            f"({q['leaf_only']['median_merge_ms']:.1f} ms)  "
            f"weekly blobs={q['weekly_citywide_rollups']['n_blobs']} "
            f"({q['weekly_citywide_rollups']['median_merge_ms']:.1f} ms)  "
            f"reduction={q['blob_read_reduction']:.1f}×"
        )
        lc = late_correction(leaves, arrays)
        print(
            f"late correction  dirty={lc['n_dirty_leaves']}/{lc['n_leaves']} "
            f"({lc['dirty_leaf_pct']:.2f}%)  "
            f"naive HLL err={100*lc['naive_hll_rel_error_vs_corrected']:.2f}%  "
            f"rebuilt HLL err={100*lc['rebuilt_hll_rel_error_vs_corrected']:.3f}%"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    elapsed = time.perf_counter() - t0
    metrics = {
        "talk": "Pushkar Devanahalli Gopalakrishna — Sketching at Scale with Apache DataSketches",
        "dataset": {
            "name": "NYC TLC Yellow Taxi trip records, January 2023",
            "path": str(DATA_PARQUET),
            "n_rows": meta["n_rows"],
            "n_january": meta["n_january"],
            "n_out_of_range_timestamps": meta["n_out_of_range"],
            "n_zones": 265,
            "n_boroughs": N_BOR,
            "boroughs": list(BOROUGHS),
        },
        "parquet_bytes": meta["parquet_bytes"],
        "parquet_mb": meta["parquet_bytes"] / 1e6,
        "in_memory_col_bytes": meta["in_memory_col_bytes"],
        "in_memory_col_mb": meta["in_memory_col_bytes"] / 1e6,
        "exact_unique_od_hour": exact_od_hour,
        "exact_unique_od_hour_bytes": int(unique_keys.nbytes),
        "exact_python_set_bytes": int(exact_set_bytes),
        "working_sketches_bytes": int(working_bytes),
        "working_sketches_kb": working_bytes / 1024.0,
        "compression_parquet_vs_working_sketches": meta["parquet_bytes"]
        / working_bytes,
        "hll_sweep": hll_rows,
        "theta": theta,
        "kll_sweep": kll,
        "store": {
            **store,
            "n_leaves": N_LEAVES,
            "n_populated_leaves": int(leaves["n_populated"]),
            "n_empty_leaves": int(leaves["n_empty"]),
            "leaf_build_s": leaf_s,
            "hll_lg_k": HLL_STORE_LGK,
            "kll_k": KLL_STORE_K,
        },
        "three_week_query": q,
        "late_correction": lc,
        "definitions": {
            "od_hour_key": "PULocationID * 10000 + DOLocationID * 100 + pickup_hour",
            "credit_card": "payment_type == 1 (TLC dictionary)",
            "high_tip": "tip_amount >= 5.0 USD",
            "airport": "RatecodeID in {2,3} (JFK, Newark) OR PU/DO in {1,132,138} (EWR, JFK, LGA)",
            "theta_entities": "trip row index (estimation-mode set ops on 0.2–2.4M ids)",
            "leaf_grain": "(pickup calendar day, pickup borough) for January 2023",
        },
        "not_reproduced": [
            "US property/transaction extracts (talk domain)",
            "BigQuery historical ingestion",
            "Apache Beam / Dataflow fan-out",
            "Postgres + Debezium CDC + Kafka + Flink streaming path",
            "Bigtable hierarchical sketch store (SQLite KV used instead)",
        ],
        "runtime_s": elapsed,
    }
    out_json = ART / "level2_metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2, default=py))
    out_png = ART / "row40_apache_datasketches_at_scale.png"
    make_chart(metrics, out_png)

    print("=" * 72)
    print("LEVEL 2 — 3,066,766 real NYC TLC Yellow Taxi trips")
    print(f"  parquet={metrics['parquet_mb']:.2f} MB  "
          f"working sketches={metrics['working_sketches_kb']:.1f} KB  "
          f"ratio={metrics['compression_parquet_vs_working_sketches']:.0f}×")
    print(f"  exact distinct (PU,DO,hour)={exact_od_hour:,}")
    for r in hll_rows:
        print(
            f"  HLL lg_k={r['lg_k']:>2}  est={r['estimate']:.0f}  "
            f"rel_err={100*r['rel_error']:.3f}%  {r['serialized_kb']:.2f} KB"
        )
    for r in theta["sweep"]:
        print(
            f"  Theta lg_k={r['lg_k']:>2}  credit∩high-tip "
            f"est={r['est_credit_n_high_tip']:.0f}/exact={r['exact_credit_n_high_tip']}  "
            f"rel_err={100*r['rel_error_credit_n_high_tip']:.2f}%  "
            f"3-sketches={r['serialized_kb_three']:.1f} KB"
        )
    for r in kll["fare"]:
        print(
            f"  KLL fare k={r['k']:>3}  P50={r['sketch']['p50']:.2f} "
            f"P90={r['sketch']['p90']:.2f} P99={r['sketch']['p99']:.2f}  "
            f"P90_rel={100*r['p90_rel_error']:.2f}%  {r['serialized_kb']:.2f} KB"
        )
    print(
        f"  3-week citywide: {q['leaf_only']['n_blobs']} leaf blobs vs "
        f"{q['weekly_citywide_rollups']['n_blobs']} weekly  "
        f"read {q['blob_read_reduction']:.1f}×  merge {q['merge_speedup']:.1f}×"
    )
    print(
        f"  dirty {lc['n_dirty_leaves']}/{N_LEAVES} = {lc['dirty_leaf_pct']:.2f}%  "
        f"naive HLL {100*lc['naive_hll_rel_error_vs_corrected']:.2f}% → "
        f"rebuilt {100*lc['rebuilt_hll_rel_error_vs_corrected']:.3f}%"
    )
    print(f"  wrote {out_json}")
    print(f"  wrote {out_png}")
    print(f"  runtime_s={elapsed:.3f}")
    print("=" * 72)
    assert elapsed < 120.0, elapsed
    assert out_png.exists() and out_png.stat().st_size > 20_000


if __name__ == "__main__":
    main()
