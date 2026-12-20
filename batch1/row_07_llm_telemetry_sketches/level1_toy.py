#!/usr/bin/env python3
"""Level-1 toy: HMAC-SHA256 + HLL++ + weighted Misra-Gries LLM telemetry.

High-cardinality labels (user_id, session_id, run_id as agents spawn) blow up
Prometheus; raw IDs in notebooks leak PII; missing usage coerced to 0 corrupts
totals. Hash first, sketch second. ~750 users, ~1.8k sessions, ~28k runs.
"""
from __future__ import annotations
import hashlib, hmac, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from datasketch import HyperLogLogPlusPlus

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
SECRET = b"pydata-global-2026-llm-telemetry-demo-key"
P, K, TOPN = 14, 64, 10


def keyed_hash(value) -> str:
    return hmac.new(SECRET, str(value).encode(), hashlib.sha256).hexdigest()


class WeightedMG:
    """Weighted Misra-Gries: when full, decrement all counters by incoming weight."""

    def __init__(self, k: int):
        self.k, self.c, self.W = k, {}, 0.0

    def add(self, item, w: float) -> None:
        self.W += w
        if item in self.c:
            self.c[item] += w
        elif len(self.c) < self.k:
            self.c[item] = float(w)
        else:
            self.c = {i: v - w for i, v in self.c.items() if v > w}

    def bounds(self, item) -> tuple[float, float]:
        est = float(self.c.get(item, 0.0))
        return est, est + self.W / self.k  # [lower, upper]; slack W/k


def new_hll():
    return HyperLogLogPlusPlus(p=P)


def relerr(est, exact) -> float:
    return float(abs(est - exact) / exact) if exact else 0.0


def snap(h, s) -> dict:
    e, c = len(s), float(h.count())
    return {"exact": e, "hll": c, "rel_error": relerr(c, e)}


rng = np.random.default_rng(2026)
# Overlapping day cohorts so merged HLL must not double-count returners.
day_users = {"2026-04-01": np.arange(0, 450), "2026-04-02": np.arange(200, 600),
             "2026-04-03": np.arange(350, 750)}
traces, sid = [], 0
for day, uids in day_users.items():
    for u in uids:
        for _ in range(int(rng.integers(1, 3))):
            sid += 1
            whale = 8.0 if int(u) < 12 else 1.0
            for rid in range(int(rng.integers(11, 20))):
                tok = float(max(1.0, rng.lognormal(3.2, 0.65) * whale))
                traces.append((day, int(u), sid, f"{sid}-{rid}", tok))
hashed = [(d, keyed_hash(f"u{u}"), keyed_hash(f"s{s}"), keyed_hash(f"r{r}"), t)
          for d, u, s, r, t in traces]  # never keep raw IDs after this line
days = sorted({row[0] for row in hashed})
hll_u, hll_s, hll_r, ex_u, ex_s, ex_r = {}, {}, {}, {}, {}, {}
for d in days:
    hu, hs, hr, eu, es, er = new_hll(), new_hll(), new_hll(), set(), set(), set()
    for day, u, s, r, _ in hashed:
        if day != d:
            continue
        hu.update(u.encode()); hs.update(s.encode()); hr.update(r.encode())
        eu.add(u); es.add(s); er.add(r)
    hll_u[d], hll_s[d], hll_r[d], ex_u[d], ex_s[d], ex_r[d] = hu, hs, hr, eu, es, er
mu, ms, mr = new_hll(), new_hll(), new_hll()
for d in days:
    mu.merge(hll_u[d]); ms.merge(hll_s[d]); mr.merge(hll_r[d])
all_u, all_s, all_r = set().union(*ex_u.values()), set().union(*ex_s.values()), set().union(*ex_r.values())
daily = {d: {"users": snap(hll_u[d], ex_u[d]), "sessions": snap(hll_s[d], ex_s[d]),
             "runs": snap(hll_r[d], ex_r[d])} for d in days}
mg, spend = WeightedMG(K), defaultdict(float)
for _, u, _, _, t in hashed:
    mg.add(u, t); spend[u] += t
hitters = []
for rank, (u, exact) in enumerate(sorted(spend.items(), key=lambda kv: -kv[1])[:TOPN], 1):
    lo, hi = mg.bounds(u)
    hitters.append({"rank": rank, "user_hash": u[:16], "exact_tokens": float(exact),
                    "lower_bound": float(lo), "upper_bound": float(hi),
                    "interval_covers_truth": bool(lo <= exact <= hi)})
summary = {
    "talk": "Vijay Erramilli — Counting What You Can't Keep: LLM Telemetry",
    "privacy": {"method": "HMAC-SHA256", "raw_ids_retained": False},
    "scale": {"n_days": 3, "n_users": len(all_u), "n_sessions": len(all_s),
              "n_runs": len(all_r), "n_traces": len(hashed),
              "returning_users_d1_d2": len(ex_u[days[0]] & ex_u[days[1]]),
              "returning_users_d2_d3": len(ex_u[days[1]] & ex_u[days[2]]),
              "returning_users_d1_d3": len(ex_u[days[0]] & ex_u[days[2]])},
    "hllpp": {"p": P, "fixed_size_bytes_approx": 2 ** P, "daily": daily,
              "merged": {"users": snap(mu, all_u), "sessions": snap(ms, all_s),
                         "runs": snap(mr, all_r),
                         "note": "Day1+Day2+Day3 merge does not double-count returning users"}},
    "frequent_items": {"algorithm": "weighted Misra-Gries (decrement-all when full)",
                       "k": K, "top_n": TOPN,
                       "coverage": all(h["interval_covers_truth"] for h in hitters),
                       "heavy_hitters": hitters},
}
(ART / "level1_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({"scale": summary["scale"], "merged": summary["hllpp"]["merged"],
                  "fi_coverage": summary["frequent_items"]["coverage"]}, indent=2))
