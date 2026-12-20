#!/usr/bin/env python3
"""Level 1 toy — Apache DataSketches on a 50k-event property/rent stream.

Illustrative simulation matching Pushkar Gopalakrishna's PyData Global talk
(Sketching at Scale with Apache DataSketches): HLL distinct sold properties,
Theta set ops (investor-owned ∩ high-rent), KLL P50/P90/P99 rent, mergeability,
K-tuned accuracy vs RAM, and the insert-only dirty-partition failure mode.

This stream is simulated. Level 2 uses 3.07M real NYC TLC taxi trips.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")

import numpy as np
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

N_EVENTS = 50_000
N_PROPERTIES = 12_000
LG_K_SWEEP = (8, 10, 12, 14)
KLL_K_SWEEP = (100, 200, 400)
HIGH_RENT_USD = 3000.0
CITIES = ("Seattle", "Bellevue", "New York", "Austin", "Chicago")
N_DAYS = 14
SEED = 40


def rel_err(est: float, exact: float) -> float:
    if exact == 0:
        return 0.0 if est == 0 else float("inf")
    return float(abs(est - exact) / exact)


def py(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def simulate_stream(rng: np.random.Generator):
    """50k listing/sale events over 12k properties, 5 cities, 14 days."""
    investor = rng.random(N_PROPERTIES) < 0.28
    # Zipf-like demand: a few properties list/sell often.
    raw = rng.zipf(1.35, size=N_EVENTS)
    prop_idx = np.clip(raw - 1, 0, N_PROPERTIES - 1).astype(np.int32)
    rents = rng.lognormal(mean=np.log(2200.0), sigma=0.55, size=N_EVENTS).astype(
        np.float32
    )
    city_id = rng.integers(0, len(CITIES), size=N_EVENTS, dtype=np.int8)
    day = rng.integers(0, N_DAYS, size=N_EVENTS, dtype=np.int8)
    return prop_idx, rents, investor, city_id, day


def hll_from_ids(ids: np.ndarray, lg_k: int) -> hll_sketch:
    sk = hll_sketch(lg_k)
    for pid in ids:
        sk.update(int(pid))
    return sk


def theta_from_ids(ids: np.ndarray, lg_k: int) -> update_theta_sketch:
    sk = update_theta_sketch(lg_k=lg_k)
    for pid in ids:
        sk.update(int(pid))
    return sk


def kll_from_values(vals: np.ndarray, k: int) -> kll_floats_sketch:
    sk = kll_floats_sketch(k)
    for v in vals:
        sk.update(float(v))
    return sk


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    prop_idx, rents, investor, city_id, day = simulate_stream(rng)

    sold_ids = np.unique(prop_idx)
    exact_distinct = int(sold_ids.size)
    investor_props = np.flatnonzero(investor).astype(np.int32)
    high_rent_props = np.unique(prop_idx[rents >= HIGH_RENT_USD])
    exact_investor = set(map(int, investor_props))
    exact_high = set(map(int, high_rent_props))
    exact_inter = exact_investor & exact_high
    exact_a_not_b = exact_investor - exact_high
    exact_p = {
        p: float(np.quantile(rents, p)) for p in (0.50, 0.90, 0.99)
    }

    # --- HLL: accuracy vs size + mergeability ---
    hll_rows = []
    mid = N_EVENTS // 2
    for lg_k in LG_K_SWEEP:
        sk = hll_from_ids(prop_idx, lg_k)
        blob = bytes(sk.serialize_compact())
        est = float(sk.get_estimate())
        lb = float(sk.get_lower_bound(2))
        ub = float(sk.get_upper_bound(2))
        # Two monthly shards, then union (talk: mergeable months).
        a = hll_from_ids(prop_idx[:mid], lg_k)
        b = hll_from_ids(prop_idx[mid:], lg_k)
        u = hll_union(lg_k)
        u.update(a)
        u.update(b)
        merged_est = float(u.get_result().get_estimate())
        # Direct sketch of the concatenated stream.
        direct = float(sk.get_estimate())
        row = {
            "lg_k": lg_k,
            "estimate": est,
            "exact": exact_distinct,
            "rel_error": rel_err(est, exact_distinct),
            "lower_bound_2sd": lb,
            "upper_bound_2sd": ub,
            "covers_exact": bool(lb <= exact_distinct <= ub),
            "serialized_bytes": len(blob),
            "merged_two_halves_estimate": merged_est,
            "merge_vs_direct_rel_error": rel_err(merged_est, direct),
            "theoretical_rse": float(1.04 / np.sqrt(2**lg_k)),
        }
        hll_rows.append(row)
        assert row["covers_exact"], f"HLL lg_k={lg_k} 2sd interval missed exact"
        assert row["rel_error"] < 3.0 * row["theoretical_rse"] + 0.01
        assert row["merge_vs_direct_rel_error"] < 0.02
        assert row["serialized_bytes"] < 40_000

    # Talk-scale compression on this toy stream (raw events vs lg_k=12 HLL).
    raw_bytes = int(
        prop_idx.nbytes + rents.nbytes + city_id.nbytes + day.nbytes
    )
    hll12_bytes = int(hll_rows[LG_K_SWEEP.index(12)]["serialized_bytes"])

    # --- Theta: investor-owned ∩ high-rent, A\\B ---
    theta_lg_k = 12
    th_inv = theta_from_ids(investor_props, theta_lg_k)
    th_high = theta_from_ids(high_rent_props, theta_lg_k)
    inter = theta_intersection()
    inter.update(th_inv.compact())
    inter.update(th_high.compact())
    inter_est = float(inter.get_result().get_estimate())
    diff = theta_a_not_b()
    anb_est = float(diff.compute(th_inv.compact(), th_high.compact()).get_estimate())
    uni = theta_union(lg_k=theta_lg_k)
    uni.update(th_inv.compact())
    uni.update(th_high.compact())
    union_est = float(uni.get_result().get_estimate())
    exact_union = exact_investor | exact_high
    theta = {
        "lg_k": theta_lg_k,
        "exact_investor": len(exact_investor),
        "exact_high_rent": len(exact_high),
        "exact_intersection": len(exact_inter),
        "exact_investor_not_high": len(exact_a_not_b),
        "exact_union": len(exact_union),
        "theta_intersection_est": inter_est,
        "theta_a_not_b_est": anb_est,
        "theta_union_est": union_est,
        "intersection_rel_error": rel_err(inter_est, len(exact_inter)),
        "a_not_b_rel_error": rel_err(anb_est, len(exact_a_not_b)),
        "union_rel_error": rel_err(union_est, len(exact_union)),
        "investor_serialized_bytes": len(bytes(th_inv.compact().serialize())),
        "high_rent_serialized_bytes": len(bytes(th_high.compact().serialize())),
        "roundtrip_ok": True,
    }
    # Round-trip compact blob.
    blob_inv = bytes(th_inv.compact().serialize())
    rt = compact_theta_sketch.deserialize(blob_inv)
    assert abs(float(rt.get_estimate()) - float(th_inv.get_estimate())) < 1e-9
    assert theta["intersection_rel_error"] < 0.03
    assert theta["a_not_b_rel_error"] < 0.03
    assert theta["union_rel_error"] < 0.03

    # --- KLL: P50/P90/P99 vs np.quantile ---
    kll_rows = []
    for k in KLL_K_SWEEP:
        sk = kll_from_values(rents, k)
        blob = bytes(sk.serialize())
        qs = {f"p{int(p*100)}": float(sk.get_quantile(p)) for p in (0.50, 0.90, 0.99)}
        rank_err = {
            f"p{int(p*100)}_rank_error": abs(float(sk.get_rank(exact_p[p])) - p)
            for p in (0.50, 0.90, 0.99)
        }
        val_err = {
            f"p{int(p*100)}_rel_error": rel_err(qs[f"p{int(p*100)}"], exact_p[p])
            for p in (0.50, 0.90, 0.99)
        }
        nre = float(kll_floats_sketch.get_normalized_rank_error(k, False))
        row = {
            "k": k,
            "n": int(sk.n),
            "serialized_bytes": len(blob),
            "normalized_rank_error": nre,
            "exact": {f"p{int(p*100)}": exact_p[p] for p in (0.50, 0.90, 0.99)},
            "sketch": qs,
            **rank_err,
            **val_err,
        }
        kll_rows.append(row)
        assert int(sk.n) == N_EVENTS
        assert row["p50_rank_error"] < 3.0 * nre + 0.005
        assert row["p90_rank_error"] < 3.0 * nre + 0.005
        assert row["serialized_bytes"] < 20_000
        rt = kll_floats_sketch.deserialize(blob)
        assert abs(float(rt.get_quantile(0.5)) - qs["p50"]) < 1e-4

    # --- Insert-only failure: dirty-partition ledger + leaf/parent rebuild ---
    # Shard by (day, city) — talk: you cannot filter inside a sketch, so the
    # leaf grain must match the query grain.
    n_cities = len(CITIES)
    n_leaves = N_DAYS * n_cities
    leaf_hll = [[hll_sketch(12) for _ in range(n_cities)] for _ in range(N_DAYS)]
    leaf_kll = [
        [kll_floats_sketch(200) for _ in range(n_cities)] for _ in range(N_DAYS)
    ]
    for pid, rent, cid, d in zip(prop_idx, rents, city_id, day):
        leaf_hll[int(d)][int(cid)].update(int(pid))
        leaf_kll[int(d)][int(cid)].update(float(rent))

    def merge_hll(sketches) -> hll_sketch:
        u = hll_union(12)
        for s in sketches:
            u.update(s)
        return u.get_result()

    parent_before = merge_hll(s for row in leaf_hll for s in row)
    est_before = float(parent_before.get_estimate())

    # Late correction: 400 property IDs in two leaves were listed in error
    # and must be deleted. Sketches cannot retract.
    dirty = ((3, 0), (10, 2))  # (day, city) = (day 3 Seattle, day 10 New York)
    phantom = np.arange(N_PROPERTIES, N_PROPERTIES + 400, dtype=np.int32)
    naive_hll = [[hll_sketch(12) for _ in range(n_cities)] for _ in range(N_DAYS)]
    for d in range(N_DAYS):
        for c in range(n_cities):
            naive_hll[d][c] = hll_sketch.deserialize(
                bytes(leaf_hll[d][c].serialize_compact())
            )
    for d, c in dirty:
        for pid in phantom:
            naive_hll[d][c].update(int(pid))
    naive_parent = merge_hll(s for row in naive_hll for s in row)
    naive_est = float(naive_parent.get_estimate())

    # Corrected raw = original stream (phantoms never belonged). Rebuild only
    # the 2 dirty leaves; parents re-merged from leaves.
    rebuilt_hll = [[hll_sketch(12) for _ in range(n_cities)] for _ in range(N_DAYS)]
    for d in range(N_DAYS):
        for c in range(n_cities):
            rebuilt_hll[d][c] = hll_sketch.deserialize(
                bytes(leaf_hll[d][c].serialize_compact())
            )
    # Leaves were originally built from raw without phantoms — "rebuild from
    # raw rows" is a no-op here; we simply do not keep the naive phantom
    # updates. Rebuild the two dirty leaves from the original events:
    for d, c in dirty:
        sk = hll_sketch(12)
        mask = (day == d) & (city_id == c)
        for pid in prop_idx[mask]:
            sk.update(int(pid))
        rebuilt_hll[d][c] = sk
    rebuilt_parent = merge_hll(s for row in rebuilt_hll for s in row)
    rebuilt_est = float(rebuilt_parent.get_estimate())

    dirty_frac = 100.0 * len(dirty) / n_leaves
    failure = {
        "n_leaves": n_leaves,
        "n_dirty_leaves": len(dirty),
        "dirty_leaf_pct": dirty_frac,
        "phantom_keys_injected": int(phantom.size),
        "exact_distinct": exact_distinct,
        "parent_estimate_before": est_before,
        "naive_parent_estimate": naive_est,
        "rebuilt_parent_estimate": rebuilt_est,
        "naive_rel_error_vs_exact": rel_err(naive_est, exact_distinct),
        "rebuilt_rel_error_vs_exact": rel_err(rebuilt_est, exact_distinct),
        "naive_drift_vs_before": rel_err(naive_est, est_before),
        "rebuild_matches_before_rel_error": rel_err(rebuilt_est, est_before),
        "cannot_subtract_from_sketch": True,
    }
    assert naive_est > est_before + 200, "naive insert-only should retain phantoms"
    assert failure["naive_rel_error_vs_exact"] > failure["rebuilt_rel_error_vs_exact"]
    assert failure["rebuild_matches_before_rel_error"] < 0.005
    assert dirty_frac < 5.0

    # Cannot filter inside a sketch: a citywide HLL cannot answer Seattle.
    seattle_exact = int(np.unique(prop_idx[city_id == 0]).size)
    citywide = hll_from_ids(prop_idx, 12)
    seattle_leaf = merge_hll(leaf_hll[d][0] for d in range(N_DAYS))
    filter_demo = {
        "seattle_exact": seattle_exact,
        "citywide_hll_estimate": float(citywide.get_estimate()),
        "seattle_sharded_hll_estimate": float(seattle_leaf.get_estimate()),
        "citywide_cannot_filter_to_seattle": True,
        "seattle_shard_rel_error": rel_err(
            float(seattle_leaf.get_estimate()), seattle_exact
        ),
    }
    assert filter_demo["seattle_shard_rel_error"] < 0.05
    assert abs(filter_demo["citywide_hll_estimate"] - seattle_exact) > 100

    elapsed = time.perf_counter() - t0
    summary = {
        "talk": "Pushkar Devanahalli Gopalakrishna — Sketching at Scale with Apache DataSketches",
        "level": 1,
        "domain": "simulated US property listing/sale stream (illustrative)",
        "n_events": N_EVENTS,
        "n_properties_universe": N_PROPERTIES,
        "exact_distinct_sold_properties": exact_distinct,
        "raw_event_bytes": raw_bytes,
        "raw_event_kb": raw_bytes / 1024.0,
        "hll_lg_k12_bytes": hll12_bytes,
        "hll_lg_k12_kb": hll12_bytes / 1024.0,
        "compression_ratio_raw_vs_hll12": raw_bytes / hll12_bytes,
        "hll_sweep": hll_rows,
        "theta": theta,
        "kll_sweep": kll_rows,
        "insert_only_failure": failure,
        "filter_requires_shard": filter_demo,
        "high_rent_threshold_usd": HIGH_RENT_USD,
        "runtime_s": elapsed,
        "notes": {
            "simulated": True,
            "talk_claim_100mb_to_2kb": "reproduced as a size ratio on this toy stream, not on 100 MB of listings",
            "mergeability": "hll_union of two 25k halves matches a single-pass HLL",
            "k_tunes_accuracy_vs_ram": True,
        },
    }
    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=py))

    print("=" * 72)
    print("LEVEL 1 TOY — Apache DataSketches (simulated property/rent stream)")
    print(f"  events={N_EVENTS:,}  exact distinct sold properties={exact_distinct:,}")
    print(f"  raw={raw_bytes/1024:.1f} KB  HLL lg_k=12={hll12_bytes} B  "
          f"ratio={raw_bytes/hll12_bytes:.0f}x")
    for row in hll_rows:
        print(
            f"  HLL lg_k={row['lg_k']:>2}  est={row['estimate']:.1f}  "
            f"rel_err={100*row['rel_error']:.3f}%  bytes={row['serialized_bytes']}  "
            f"merge_rel_err={100*row['merge_vs_direct_rel_error']:.4f}%"
        )
    print(
        f"  Theta ∩ investor∩high-rent  exact={theta['exact_intersection']}  "
        f"est={theta['theta_intersection_est']:.1f}  "
        f"rel_err={100*theta['intersection_rel_error']:.3f}%"
    )
    print(
        f"  Theta A\\B investor-not-high exact={theta['exact_investor_not_high']}  "
        f"est={theta['theta_a_not_b_est']:.1f}"
    )
    for row in kll_rows:
        print(
            f"  KLL k={row['k']:>3}  P50={row['sketch']['p50']:.1f} "
            f"(exact {row['exact']['p50']:.1f}, rank_err={row['p50_rank_error']:.4f})  "
            f"P90={row['sketch']['p90']:.1f}  bytes={row['serialized_bytes']}"
        )
    print(
        f"  Dirty ledger: {len(dirty)}/{n_leaves} leaves ({dirty_frac:.2f}%)  "
        f"naive rel_err={100*failure['naive_rel_error_vs_exact']:.2f}%  "
        f"rebuilt rel_err={100*failure['rebuilt_rel_error_vs_exact']:.3f}%"
    )
    print(f"  wrote {out}")
    print(f"  runtime_s={elapsed:.3f}")
    print("=" * 72)
    assert elapsed < 60.0, f"level1 too slow: {elapsed:.1f}s"


if __name__ == "__main__":
    main()
