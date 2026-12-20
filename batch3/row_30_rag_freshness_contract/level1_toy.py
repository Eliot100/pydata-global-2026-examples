#!/usr/bin/env python3
"""Level 1 toy — a weekend USD 19 promo expires at midnight; the RAG index does not.

Talk: Nitish Agarwal, "Your RAG Pipeline Is a Data Pipeline — Freshness as a Contract"
(PyData Global 2026). Illustrative toy (SQLite CDC, published vs searchable bookmarks).

The dashboards stay green (latency, nightly job exit 0, golden-set retrieval 96%)
because they never ask "is this still true?". A vector index is a lagging copy:
lag = now - oldest change that is not yet searchable.

Three signals: late (SLA), dead (tombstones / orphan-chunk ratio), mismatch
(two embedding models of the same dimension coexisting in one index).
Permission revokes are the same class as deletes: live-check each citation.

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import numpy as np

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

# Weekend of 6–8 Mar 2026 (Fri–Sun). Promo expires Sunday 00:00 UTC.
TZ = timezone.utc
FRI_PROMO = datetime(2026, 3, 6, 18, 0, tzinfo=TZ)       # publish USD 19
FRI_NIGHTLY = datetime(2026, 3, 6, 23, 0, tzinfo=TZ)      # nightly rebuild, exit 0
SAT_QUERY = datetime(2026, 3, 7, 10, 0, tzinfo=TZ)        # customer, still valid
SUN_EXPIRE = datetime(2026, 3, 8, 0, 0, tzinfo=TZ)        # published = USD 99
SUN_12MIN = datetime(2026, 3, 8, 0, 12, tzinfo=TZ)        # talk: 12 min vs 10 min SLA
SUN_MORNING = datetime(2026, 3, 8, 10, 0, tzinfo=TZ)      # frustrated customer
PRICING_SLA_MIN = 10
CONTENT_SLA_MIN = 60
GOLDEN_RETRIEVAL = 0.96
LATENCY_MS = 42.0
PROMO_PRICE = 19
REGULAR_PRICE = 99

# Eight parent documents / chunks (talk: "one in eight" orphans = 12.5%).
PARENTS = [
    "pricing_pro",
    "pricing_starter",
    "help_getting_started",
    "help_billing",
    "addon_backup",
    "refund_policy",
    "known_issue_login",
    "internal_friday_plan",
]


def iso(dt: datetime) -> str:
    return dt.astimezone(TZ).strftime("%Y-%m-%dT%H:%M:%SZ")


def hashed_bow_embed(texts: list[str], seed: int, dim: int = 16) -> np.ndarray:
    """Deterministic hashed bag-of-words projected into `dim` dims (toy 'model')."""
    rng = np.random.default_rng(seed)
    proj = rng.normal(size=(4096, dim)).astype(np.float32)
    proj /= np.linalg.norm(proj, axis=1, keepdims=True) + 1e-9
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        vec = np.zeros(dim, dtype=np.float32)
        for tok in text.lower().replace("/", " ").replace("_", " ").split():
            vec += proj[fnv1a(tok) % 4096]
        n = float(np.linalg.norm(vec))
        out[i] = vec / n if n > 0 else vec
    return out


def fnv1a(s: str) -> int:
    h = 2166136261
    for b in s.encode():
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


class SqliteCDC:
    """Published vs searchable bookmarks: git commit vs git push."""

    def __init__(self) -> None:
        self.con = sqlite3.connect(":memory:")
        self.con.execute(
            "CREATE TABLE cdc ("
            "id INTEGER PRIMARY KEY, ts TEXT, op TEXT, key TEXT, body TEXT)"
        )
        self.con.execute(
            "CREATE TABLE bookmarks (name TEXT PRIMARY KEY, event_id INTEGER, ts TEXT)"
        )
        self.con.execute(
            "INSERT INTO bookmarks VALUES ('published', 0, NULL), ('searchable', 0, NULL)"
        )
        self.con.commit()

    def write(self, ts: datetime, op: str, key: str, body: str | None) -> int:
        cur = self.con.execute(
            "INSERT INTO cdc (ts, op, key, body) VALUES (?, ?, ?, ?)",
            (iso(ts), op, key, body),
        )
        eid = int(cur.lastrowid)
        self.con.execute(
            "UPDATE bookmarks SET event_id=?, ts=? WHERE name='published'",
            (eid, iso(ts)),
        )
        self.con.commit()
        return eid

    def catch_up_searchable(self, ts: datetime) -> None:
        pub = self.con.execute(
            "SELECT event_id, ts FROM bookmarks WHERE name='published'"
        ).fetchone()
        self.con.execute(
            "UPDATE bookmarks SET event_id=?, ts=? WHERE name='searchable'",
            (pub[0], iso(ts)),
        )
        self.con.commit()

    def lag_minutes(self, now: datetime) -> float:
        """now minus oldest change that is not yet searchable (0 if caught up)."""
        sea = self._marks()[1]
        now_s = iso(now)
        row = self.con.execute(
            "SELECT ts FROM cdc WHERE id > ? AND ts <= ? ORDER BY id ASC LIMIT 1",
            (sea, now_s),
        ).fetchone()
        if row is None:
            return 0.0
        oldest = datetime.strptime(row[0], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=TZ)
        return max(0.0, (now - oldest).total_seconds() / 60.0)

    def searchable_body(self, key: str, now: datetime | None = None) -> str | None:
        sea = self._marks()[1]
        if now is None:
            row = self.con.execute(
                "SELECT body, op FROM cdc WHERE key=? AND id<=? ORDER BY id DESC LIMIT 1",
                (key, sea),
            ).fetchone()
        else:
            row = self.con.execute(
                "SELECT body, op FROM cdc WHERE key=? AND id<=? AND ts<=? "
                "ORDER BY id DESC LIMIT 1",
                (key, sea, iso(now)),
            ).fetchone()
        if row is None or row[1] == "delete":
            return None
        return row[0]

    def published_body(self, key: str, now: datetime | None = None) -> str | None:
        pub = self._marks()[0]
        if now is None:
            row = self.con.execute(
                "SELECT body, op FROM cdc WHERE key=? AND id<=? ORDER BY id DESC LIMIT 1",
                (key, pub),
            ).fetchone()
        else:
            row = self.con.execute(
                "SELECT body, op FROM cdc WHERE key=? AND id<=? AND ts<=? "
                "ORDER BY id DESC LIMIT 1",
                (key, pub, iso(now)),
            ).fetchone()
        if row is None or row[1] == "delete":
            return None
        return row[0]

    def _marks(self) -> tuple[int, int]:
        rows = dict(
            self.con.execute("SELECT name, event_id FROM bookmarks").fetchall()
        )
        return int(rows["published"]), int(rows["searchable"])


def retrieve(query: str, keys: list[str], texts: list[str], seed: int, k: int = 1):
    q = hashed_bow_embed([query], seed=seed)
    d = hashed_bow_embed(texts, seed=seed)
    sim = (q @ d.T).ravel()
    order = np.argsort(-sim)
    return [(keys[i], texts[i], float(sim[i])) for i in order[:k]]


def main() -> None:
    t0 = time.perf_counter()
    cdc = SqliteCDC()

    # --- Friday afternoon: corpus + weekend promo ---
    bodies = {
        "pricing_pro": (
            f"Pro plan is USD {PROMO_PRICE}/month this weekend only. "
            "Promo expires Sunday at midnight."
        ),
        "pricing_starter": "Starter plan is USD 0/month.",
        "help_getting_started": "Create an API key and run your first validation.",
        "help_billing": "Billing is monthly. Invoices go to the workspace owner.",
        "addon_backup": "Backup add-on: extra point-in-time restore for USD 9/month.",
        "refund_policy": (
            "Pro plan refunds are issued within 5 days of cancellation. "
            "Weekend promo purchases follow the same refund window."
        ),
        "known_issue_login": "SSO login can retry once after a 401 from the IdP.",
        "internal_friday_plan": (
            "Friday plan: Team Atlas is in the blast radius of the schema cutover."
        ),
    }
    for key, body in bodies.items():
        cdc.write(FRI_PROMO, "add", key, body)

    # Nightly job Friday 23:00 — exit 0, golden set 96%, searchable catches up.
    cdc.catch_up_searchable(FRI_NIGHTLY)
    nightly_exit = 0
    lag_after_nightly = cdc.lag_minutes(FRI_NIGHTLY)
    sat_hit = cdc.searchable_body("pricing_pro")
    sat_price_ok = f"USD {PROMO_PRICE}" in (sat_hit or "")

    # --- Sunday 00:00: promo expires (published bookmark moves; index does not) ---
    cdc.write(
        SUN_EXPIRE,
        "update",
        "pricing_pro",
        f"Pro plan is USD {REGULAR_PRICE}/month. The weekend promo has expired.",
    )
    lag_12 = cdc.lag_minutes(SUN_12MIN)
    lag_morning = cdc.lag_minutes(SUN_MORNING)
    stale_chunk = cdc.searchable_body("pricing_pro")
    live_source = cdc.published_body("pricing_pro")
    index_still_promo = f"USD {PROMO_PRICE}" in (stale_chunk or "")
    source_is_regular = f"USD {REGULAR_PRICE}" in (live_source or "")
    pricing_breached_12 = lag_12 > PRICING_SLA_MIN
    pricing_breached_morning = lag_morning > PRICING_SLA_MIN

    # Traditional dashboards stay green.
    dashboard_green = {
        "vector_search_latency_ms": LATENCY_MS,
        "latency_ok": LATENCY_MS < 100,
        "nightly_job_exit": nightly_exit,
        "golden_set_retrieval": GOLDEN_RETRIEVAL,
        "golden_set_ok": GOLDEN_RETRIEVAL >= 0.96,
        "asks_is_this_still_true": False,
    }

    # Fail over to a live call when the pricing SLA is red (talk's backup path).
    def answer_pricing(now: datetime) -> dict:
        lag = cdc.lag_minutes(now)
        sla_red = lag > PRICING_SLA_MIN
        if sla_red:
            body = cdc.published_body("pricing_pro", now=now)  # live call
            path = "live_call"
        else:
            body = cdc.searchable_body("pricing_pro", now=now)
            path = "vector_index"
        price = PROMO_PRICE if (body and f"USD {PROMO_PRICE}" in body) else REGULAR_PRICE
        return {
            "path": path,
            "sla_red": sla_red,
            "lag_minutes": round(lag, 4),
            "cited_body": body,
            "quoted_price_usd": price,
        }

    sat_answer = answer_pricing(SAT_QUERY)
    sun12_answer = answer_pricing(SUN_12MIN)
    sun_morning_index_only = {
        "path": "vector_index",
        "quoted_price_usd": PROMO_PRICE if index_still_promo else REGULAR_PRICE,
        "cited_body": stale_chunk,
    }
    sun_morning_with_failover = answer_pricing(SUN_MORNING)

    # --- Dead: retire the backup add-on; orphans until a tombstone ---
    # Index still holds the Friday snapshot of all 8 parents.
    cdc.write(SUN_EXPIRE + timedelta(minutes=1), "delete", "addon_backup", None)
    index_keys_no_tombstone = set(PARENTS)  # delete never applied to the index
    live_parents = {k for k in PARENTS if cdc.published_body(k) is not None}
    orphans = sorted(index_keys_no_tombstone - live_parents)
    orphan_ratio_no_tombstone = len(orphans) / len(index_keys_no_tombstone)

    # Apply tombstone: drop chunks whose parent is gone.
    cdc.catch_up_searchable(SUN_EXPIRE + timedelta(minutes=2))
    index_keys_tombstone = {k for k in PARENTS if cdc.searchable_body(k) is not None}
    live_after = {k for k in PARENTS if cdc.published_body(k) is not None}
    orphan_ratio_tombstone = (
        len(index_keys_tombstone - live_after) / max(len(index_keys_tombstone), 1)
    )

    # --- Mismatch: same dimension, two models coexist; refund overlay is invisible ---
    # After tombstone catch-up the index has 7 live docs. Rebuild a demo corpus of 8
    # texts (re-include a refund overlay written with model B).
    demo_keys = [
        "pricing_pro",
        "pricing_starter",
        "help_getting_started",
        "help_billing",
        "known_issue_login",
        "internal_friday_plan",
        "addon_restore",
        "refund_overlay",
    ]
    demo_texts = [
        f"Pro plan is USD {REGULAR_PRICE}/month after the weekend promo.",
        "Starter plan is USD 0/month.",
        "Create an API key and run your first validation.",
        "Billing is monthly. Invoices go to the workspace owner.",
        "SSO login can retry once after a 401 from the IdP.",
        "Friday plan: Team Atlas is in the blast radius of the schema cutover.",
        "Point-in-time restore is bundled with the workspace.",
        "Customers receive a five-day refund after they cancel. The cancellation window is five days.",
    ]
    seed_a, seed_b, dim = 19, 99, 16
    emb_a = hashed_bow_embed(demo_texts, seed=seed_a, dim=dim)
    emb_b = hashed_bow_embed(demo_texts, seed=seed_b, dim=dim)
    dims_match = emb_a.shape[1] == emb_b.shape[1] == dim
    overlay_i = demo_keys.index("refund_overlay")
    mixed = emb_a.copy()
    mixed[overlay_i] = emb_b[overlay_i]  # rolling upgrade left one chunk on model B
    q_refund = hashed_bow_embed(
        ["five-day refund after they cancel cancellation window"], seed=seed_a, dim=dim
    )

    def top1(mat: np.ndarray) -> tuple[str, float]:
        sim = (q_refund @ mat.T).ravel()
        j = int(np.argmax(sim))
        return demo_keys[j], float(sim[j])

    clean_key, clean_sim = top1(emb_a)
    mixed_key, mixed_sim = top1(mixed)
    b_index_key, b_index_sim = top1(emb_b)
    q_refund_b = hashed_bow_embed(
        ["five-day refund after they cancel cancellation window"], seed=seed_b, dim=dim
    )
    sim_b = (q_refund_b @ emb_b.T).ravel()
    swap_key = demo_keys[int(np.argmax(sim_b))]
    clean_finds_refund = clean_key == "refund_overlay"
    mixed_finds_refund = mixed_key == "refund_overlay"
    swap_finds_refund = swap_key == "refund_overlay"

    # --- Permission revoke: live-check the citation, refuse rather than answer-then-deny ---
    acl = {k: True for k in PARENTS}
    acl["internal_friday_plan"] = False  # revoke
    citation = "internal_friday_plan"
    leaked_answer = cdc.searchable_body(citation)  # index still has it after catch-up? deleted? no
    # After tombstone catch-up, friday plan is still live in source and index.
    assert cdc.searchable_body("internal_friday_plan") is not None

    def answer_with_policy(live_check: bool) -> dict:
        body = cdc.searchable_body(citation)
        permitted = acl.get(citation, False)
        if live_check and not permitted:
            return {
                "action": "refuse",
                "answered": False,
                "leaked": False,
                "later_access_denied": False,
            }
        # answer-then-deny: fluent answer, then the open-page call 403s — still a leak
        return {
            "action": "answer_then_deny",
            "answered": True,
            "leaked": True,
            "later_access_denied": True,
            "cited_body": body,
        }

    no_check = answer_with_policy(False)
    with_check = answer_with_policy(True)

    # --- YAML-shaped contract evaluation (toy dashboard) ---
    contract = {
        "version": 1,
        "signals": {
            "late": {
                "pricing_sla_minutes": PRICING_SLA_MIN,
                "content_sla_minutes": CONTENT_SLA_MIN,
                "on_breach": "live_call",
            },
            "dead": {"orphan_chunk_ratio_sla": 0.0, "on_breach": "page_human"},
            "mismatch": {
                "version_mismatch_ratio_sla": 0.0,
                "on_breach": "page_human",
                "require_clean_alias_swap": True,
            },
            "permission": {"live_check_each_citation": True, "on_revoke": "refuse"},
        },
    }
    mismatch_ratio = 1.0 / len(demo_keys)  # one overlay chunk on model B
    tiles = {
        "late_pricing_sun_00_12": {
            "lag_minutes": round(lag_12, 4),
            "sla_minutes": PRICING_SLA_MIN,
            "status": "RED" if pricing_breached_12 else "GREEN",
            "action": "live_call" if pricing_breached_12 else "serve_index",
        },
        "dead_orphans_before_tombstone": {
            "orphan_ratio": round(orphan_ratio_no_tombstone, 6),
            "sla": 0.0,
            "status": "RED" if orphan_ratio_no_tombstone > 0 else "GREEN",
            "action": "page_human",
        },
        "dead_orphans_after_tombstone": {
            "orphan_ratio": round(orphan_ratio_tombstone, 6),
            "sla": 0.0,
            "status": "GREEN" if orphan_ratio_tombstone == 0 else "RED",
        },
        "mismatch_rolling_two_models": {
            "dim_a": dim,
            "dim_b": dim,
            "dims_match_so_check_is_silent": dims_match,
            "mismatch_ratio": round(mismatch_ratio, 6),
            "status": "RED",
            "action": "page_human_then_clean_alias_swap",
            "refund_found_clean": clean_finds_refund,
            "refund_found_mixed": mixed_finds_refund,
            "refund_found_clean_swap": swap_finds_refund,
        },
        "permission_revoke": {
            "without_live_check": no_check["action"],
            "with_live_check": with_check["action"],
            "status": "GREEN" if with_check["action"] == "refuse" else "RED",
        },
    }

    # Assertions — the talk's numbers must actually fall out of the toy.
    assert nightly_exit == 0
    assert GOLDEN_RETRIEVAL == 0.96
    assert abs(lag_after_nightly) < 1e-9
    assert sat_price_ok and sat_answer["quoted_price_usd"] == PROMO_PRICE
    assert sat_answer["path"] == "vector_index"
    assert abs(sat_answer["lag_minutes"]) < 1e-9
    assert abs(lag_12 - 12.0) < 1e-9, lag_12
    assert abs(lag_morning - 10.0 * 60) < 1e-9, lag_morning
    assert pricing_breached_12 and pricing_breached_morning
    assert index_still_promo and source_is_regular
    assert sun_morning_index_only["quoted_price_usd"] == PROMO_PRICE
    assert sun12_answer["path"] == "live_call"
    assert sun12_answer["quoted_price_usd"] == REGULAR_PRICE
    assert sun_morning_with_failover["quoted_price_usd"] == REGULAR_PRICE
    assert abs(orphan_ratio_no_tombstone - 0.125) < 1e-9, orphan_ratio_no_tombstone
    assert orphan_ratio_tombstone == 0.0
    assert dims_match
    assert clean_finds_refund, (clean_key, clean_sim)
    assert not mixed_finds_refund, (mixed_key, mixed_sim)
    assert swap_finds_refund, swap_key
    assert no_check["leaked"] and with_check["action"] == "refuse"
    assert leaked_answer is not None

    elapsed = time.perf_counter() - t0
    summary = {
        "talk": {
            "title": "Your RAG Pipeline Is a Data Pipeline — Freshness as a Contract",
            "speaker": "Nitish Agarwal",
            "venue": "PyData Global 2026",
            "video": "https://www.youtube.com/watch?v=4hAPWJBr1FM",
        },
        "kind": "illustrative_toy",
        "clock": {
            "promo_published": iso(FRI_PROMO),
            "nightly_rebuild": iso(FRI_NIGHTLY),
            "saturday_query": iso(SAT_QUERY),
            "promo_expired": iso(SUN_EXPIRE),
            "status_at_12_min": iso(SUN_12MIN),
            "sunday_morning_customer": iso(SUN_MORNING),
        },
        "prices_usd": {"promo": PROMO_PRICE, "regular": REGULAR_PRICE},
        "sla_minutes": {"pricing": PRICING_SLA_MIN, "content": CONTENT_SLA_MIN},
        "dashboard_still_green": dashboard_green,
        "lag_minutes": {
            "after_friday_nightly": round(lag_after_nightly, 4),
            "sunday_00_12": round(lag_12, 4),
            "sunday_morning": round(lag_morning, 4),
        },
        "answers": {
            "saturday_index": sat_answer,
            "sunday_00_12_failover": sun12_answer,
            "sunday_morning_index_only_stale_usd": sun_morning_index_only["quoted_price_usd"],
            "sunday_morning_failover_usd": sun_morning_with_failover["quoted_price_usd"],
        },
        "orphans": {
            "n_parents": len(PARENTS),
            "orphan_keys_before_tombstone": orphans,
            "ratio_before_tombstone": round(orphan_ratio_no_tombstone, 6),
            "ratio_after_tombstone": round(orphan_ratio_tombstone, 6),
        },
        "mismatch": {
            "dim": dim,
            "dims_match": dims_match,
            "mismatch_ratio": round(mismatch_ratio, 6),
            "clean_top1": clean_key,
            "mixed_top1": mixed_key,
            "clean_swap_top1": swap_key,
            "refund_found_clean": clean_finds_refund,
            "refund_found_mixed": mixed_finds_refund,
            "refund_found_clean_swap": swap_finds_refund,
            "clean_sim": round(clean_sim, 4),
            "mixed_sim": round(mixed_sim, 4),
        },
        "permission": {
            "citation": citation,
            "without_live_check": no_check,
            "with_live_check": with_check,
        },
        "contract_tiles": tiles,
        "contract": contract,
        "runtime_s": round(elapsed, 4),
    }

    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n")
    print("=== Level 1 toy — freshness as a contract ===")
    print(f"Friday nightly: exit {nightly_exit}, lag {lag_after_nightly:.1f} min, golden {GOLDEN_RETRIEVAL:.0%}")
    print(f"Sunday 00:12 lag {lag_12:.1f} min vs pricing SLA {PRICING_SLA_MIN} min -> {tiles['late_pricing_sun_00_12']['status']}")
    print(f"Index still cites USD {PROMO_PRICE}; live call returns USD {sun12_answer['quoted_price_usd']}")
    print(f"Orphans {orphan_ratio_no_tombstone:.1%} -> tombstone {orphan_ratio_tombstone:.1%}")
    print(
        f"Refund overlay: clean={clean_key} mixed={mixed_key} swap={swap_key} "
        f"(dims={dim}=={dim}, check silent)"
    )
    print(f"Permission: {no_check['action']} vs live-check {with_check['action']}")
    print(f"Wrote {out}  runtime {elapsed:.3f}s")
    print(f"ELAPSED {elapsed:.3f}s")


if __name__ == "__main__":
    main()
