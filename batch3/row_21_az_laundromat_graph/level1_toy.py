#!/usr/bin/env python3
"""Level 1 toy — OCCRP-style wires, SWIFT/INN decode, flow, ER failure modes.

Talk: Paco Nathan, "How to get started in money laundering" (PyData Global 2026).
Illustrative ledger only (not the real 16,940-row leak). Polars + NetworkX + rapidfuzz.

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import networkx as nx
import polars as pl
from rapidfuzz import fuzz

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

CORES = (
    "HILUX SERVICES LP",
    "POLUX MANAGEMENT LP",
    "LCM ALLIANCE LLP",
    "METASTAR INVEST LLP",
)

ISO2 = {
    "EE": "Estonia",
    "GB": "United Kingdom",
    "DE": "Germany",
    "TR": "Turkey",
    "AZ": "Azerbaijan",
    "US": "United States",
    "RU": "Russian Federation",
}

BIC_RE_LEN = {8, 11}


def decode_bic(code: str) -> dict:
    """SWIFT/BIC: chars 1-4 bank, 5-6 ISO country, 7-8 location, 9-11 branch."""
    s = code.replace(" ", "").upper()
    if len(s) not in BIC_RE_LEN:
        raise ValueError(f"not a BIC: {code}")
    cc = s[4:6]
    return {
        "bic": s,
        "bank_code": s[:4],
        "country_iso2": cc,
        "country_name": ISO2.get(cc, "unknown"),
        "location": s[6:8],
        "branch": s[8:] if len(s) == 11 else "",
    }


def decode_inn(raw: str) -> dict:
    """Russian tax ID (INN): 10 digits legal entity, 12 digits natural person."""
    up = raw.upper()
    inn_m = re.search(r"INN\s*(\d{10,12})", up)
    kpp_m = re.search(r"KPP\s*(\d{4,9})", up)
    inn = inn_m.group(1) if inn_m else "".join(ch for ch in raw if ch.isdigit())[:10]
    kpp = kpp_m.group(1) if kpp_m else None
    kind = (
        "legal_entity_10"
        if len(inn) == 10
        else "natural_person_12"
        if len(inn) == 12
        else "unknown"
    )
    return {"raw": raw, "inn": inn, "kpp": kpp, "kind": kind}


def toy_ledger() -> pl.DataFrame:
    """Small placement -> layering -> integration ledger spanning 14 days.

    Days 1-10: many modest wires (layering). Days 11-12: few large payoffs.
    Opaque identifiers (BIC / INN) sit in the payer column the way they do
    in the real Danske Estonia extracts.
    """
    rows: list[dict] = []

    def add(date, payer, beneficiary, amount, payer_id="name"):
        rows.append(
            {
                "date": date,
                "payer": payer,
                "beneficiary": beneficiary,
                "amount_usd": amount,
                "payer_id_kind": payer_id,
            }
        )

    # Placement: opaque IDs pay into UK shells (integration hubs).
    add("2013-11-04", "FOREEE2X", "HILUX SERVICES LP", 80_000, "swift")
    add("2013-11-04", "INN7707083893", "METASTAR INVEST LLP", 70_000, "inn")
    add("2013-11-05", "BARCGB22", "LCM ALLIANCE LLP", 60_000, "swift")
    add("2013-11-05", "INN5240004417.KPP524001001", "POLUX MANAGEMENT LP", 50_000, "inn")
    add("2013-11-06", "DEUTDEFFXXX", "HILUX SERVICES LP", 40_000, "swift")
    add("2013-11-06", "PAHAAZ22", "LCM ALLIANCE LLP", 45_000, "swift")

    # Layering among shells + dummy vendors (high count, modest size).
    layer = [
        ("2013-11-07", "HILUX SERVICES LP", "SHELL_A LTD", 12_000),
        ("2013-11-07", "SHELL_A LTD", "METASTAR INVEST LLP", 11_500),
        ("2013-11-07", "METASTAR INVEST LLP", "SHELL_B LLP", 10_000),
        ("2013-11-08", "SHELL_B LLP", "POLUX MANAGEMENT LP", 9_500),
        ("2013-11-08", "POLUX MANAGEMENT LP", "SHELL_C LP", 9_000),
        ("2013-11-08", "SHELL_C LP", "LCM ALLIANCE LLP", 8_500),
        ("2013-11-08", "LCM ALLIANCE LLP", "HILUX SERVICES LP", 8_000),
        ("2013-11-09", "HILUX SERVICES LP", "FLORIST WHOLESALE LTD", 7_500),
        ("2013-11-09", "METASTAR INVEST LLP", "PET SUPPLIES LTD", 7_000),
        ("2013-11-09", "LCM ALLIANCE LLP", "SHELL_A LTD", 6_500),
        ("2013-11-10", "POLUX MANAGEMENT LP", "SHELL_B LLP", 6_000),
        ("2013-11-10", "SHELL_A LTD", "SHELL_C LP", 5_500),
        ("2013-11-10", "HILUX SERVICES LP", "METASTAR INVEST LLP", 5_000),
        ("2013-11-10", "LCM ALLIANCE LLP", "POLUX MANAGEMENT LP", 4_500),
        ("2013-11-11", "SHELL_B LLP", "HILUX SERVICES LP", 4_000),
        ("2013-11-11", "SHELL_C LP", "METASTAR INVEST LLP", 3_500),
        ("2013-11-11", "FLORIST WHOLESALE LTD", "HILUX SERVICES LP", 2_000),
        ("2013-11-11", "PET SUPPLIES LTD", "POLUX MANAGEMENT LP", 1_500),
    ]
    for date, p, b, a in layer:
        add(date, p, b, a, "name")

    # Payoff spike: few large integrations out of the four cores.
    add("2013-11-12", "HILUX SERVICES LP", "MEP CONSULTING BV", 95_000)
    add("2013-11-12", "METASTAR INVEST LLP", "MEDIA ADVISORY SA", 85_000)
    add("2013-11-13", "LCM ALLIANCE LLP", "UNESCO SPOUSE GMBH", 75_000)
    add("2013-11-13", "POLUX MANAGEMENT LP", "ELECTION OBSERVER LTD", 65_000)

    return pl.DataFrame(rows).with_columns(pl.col("date").str.to_date())


def daily_regimes(df: pl.DataFrame) -> dict:
    daily = (
        df.group_by("date")
        .agg(
            n=pl.len(),
            volume_usd=pl.col("amount_usd").sum(),
        )
        .sort("date")
        .with_columns(
            avg_usd=pl.col("volume_usd") / pl.col("n"),
        )
    )
    layering = daily.filter(
        (pl.col("date") >= pl.date(2013, 11, 7))
        & (pl.col("date") <= pl.date(2013, 11, 11))
    )
    payoff = daily.filter(
        (pl.col("date") >= pl.date(2013, 11, 12))
        & (pl.col("date") <= pl.date(2013, 11, 13))
    )
    return {
        "n_days": daily.height,
        "layering": {
            "n_days": layering.height,
            "n_txns": int(layering["n"].sum()),
            "volume_usd": float(layering["volume_usd"].sum()),
            "avg_usd": float(layering["volume_usd"].sum() / layering["n"].sum()),
            "mean_daily_count": float(layering["n"].mean()),
        },
        "payoff": {
            "n_days": payoff.height,
            "n_txns": int(payoff["n"].sum()),
            "volume_usd": float(payoff["volume_usd"].sum()),
            "avg_usd": float(payoff["volume_usd"].sum() / payoff["n"].sum()),
            "mean_daily_count": float(payoff["n"].mean()),
        },
        "daily": [
            {
                "date": str(r["date"]),
                "n": int(r["n"]),
                "volume_usd": float(r["volume_usd"]),
                "avg_usd": float(r["avg_usd"]),
            }
            for r in daily.to_dicts()
        ],
    }


def flow_analysis(df: pl.DataFrame) -> dict:
    G = nx.DiGraph()
    for r in df.to_dicts():
        u, v, w = r["payer"], r["beneficiary"], float(r["amount_usd"])
        if G.has_edge(u, v):
            G[u][v]["weight"] += w
        else:
            G.add_edge(u, v, weight=w)

    in_w = {n: 0.0 for n in G}
    out_w = {n: 0.0 for n in G}
    for u, v, d in G.edges(data=True):
        out_w[u] += d["weight"]
        in_w[v] += d["weight"]
    net = {n: in_w[n] - out_w[n] for n in G}

    src, snk = "_SRC_", "_SNK_"
    F = G.copy()
    F.add_node(src)
    F.add_node(snk)
    for n in G:
        if in_w[n] == 0.0 and out_w[n] > 0.0:
            F.add_edge(src, n, weight=out_w[n])
        if out_w[n] == 0.0 and in_w[n] > 0.0:
            F.add_edge(n, snk, weight=in_w[n])
    flow_val, flow_dict = nx.maximum_flow(F, src, snk, capacity="weight")

    core_through = {}
    for c in CORES:
        into = sum(flow_dict.get(u, {}).get(c, 0.0) for u in F.predecessors(c) if u != src)
        outof = sum(flow_dict.get(c, {}).get(v, 0.0) for v in F.successors(c) if v != snk)
        core_through[c] = {
            "in_usd": float(in_w[c]),
            "out_usd": float(out_w[c]),
            "net_usd": float(net[c]),
            "maxflow_in": float(into),
            "maxflow_out": float(outof),
        }

    sinks = sorted(
        [n for n in G if out_w[n] == 0.0 and in_w[n] > 0.0],
        key=lambda n: -in_w[n],
    )
    sources = sorted(
        [n for n in G if in_w[n] == 0.0 and out_w[n] > 0.0],
        key=lambda n: -out_w[n],
    )
    return {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "max_flow_usd": float(flow_val),
        "core_through": core_through,
        "sources": [{"name": n, "out_usd": float(out_w[n])} for n in sources],
        "sinks": [{"name": n, "in_usd": float(in_w[n])} for n in sinks],
        "integration_share_of_outflow": float(
            sum(out_w[c] for c in CORES) / sum(out_w.values())
        ),
    }


# Labelled toy identity records. true_entity is the gold cluster.
# E1 = one person with nickname / honorific / patronymic / transliteration.
# E2 vs E3 = John R. Smith vs Johnny Smith (talk's false-merge pair).
# E4 vs E5 = same display name + same birthday, different people.
ER_RECORDS = [
    {"id": "r1", "name": "Abdul Qaddash", "dob": "1971-03-12", "city": "Mosul", "true_entity": "E1"},
    {"id": "r2", "name": "Abu Qaddash", "dob": "1971-03-12", "city": "Mosul", "true_entity": "E1"},
    {"id": "r3", "name": "Al-Hajj Abdul Qaddash", "dob": "1971-03-12", "city": "Mosul", "true_entity": "E1"},
    {"id": "r4", "name": "Abdul Qaddash Bin Amir", "dob": "1971-03-12", "city": "Mosul", "true_entity": "E1"},
    {"id": "r5", "name": "Abd al-Qaddash", "dob": "1971-03-12", "city": "Mosul", "true_entity": "E1"},
    {"id": "r6", "name": "Sergey Ivanov", "dob": "1964-01-31", "city": "Moscow", "true_entity": "E1b"},
    {"id": "r7", "name": "Sergei Ivanov", "dob": "1964-01-31", "city": "Moscow", "true_entity": "E1b"},
    {"id": "r8", "name": "John R. Smith", "dob": "1985-06-01", "city": "Boston", "true_entity": "E2"},
    {"id": "r9", "name": "Johnny Smith", "dob": "1990-11-20", "city": "Dallas", "true_entity": "E3"},
    {"id": "r10", "name": "Maria Garcia", "dob": "1980-05-12", "city": "New York", "true_entity": "E4"},
    {"id": "r11", "name": "Maria Garcia", "dob": "1980-05-12", "city": "Los Angeles", "true_entity": "E5"},
]
FUZZY_THRESHOLD = 80.0  # naive token-set cutoff; talk pair scores exactly 80


def entity_resolution_demo() -> dict:
    recs = ER_RECORDS
    n = len(recs)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = recs[i], recs[j]
            score = float(fuzz.token_set_ratio(a["name"], b["name"]))
            same_str = a["name"] == b["name"]
            same_gold = a["true_entity"] == b["true_entity"]
            pairs.append(
                {
                    "a": a["id"],
                    "b": b["id"],
                    "name_a": a["name"],
                    "name_b": b["name"],
                    "token_set_ratio": round(score, 1),
                    "gold_same": same_gold,
                    "string_equal": same_str,
                    "fuzzy_merge": score >= FUZZY_THRESHOLD,
                }
            )

    def cluster(pred_key: str) -> list[set[str]]:
        parent = {r["id"]: r["id"] for r in recs}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx

        for p in pairs:
            if p[pred_key]:
                union(p["a"], p["b"])
        buckets: dict[str, set[str]] = {}
        for r in recs:
            buckets.setdefault(find(r["id"]), set()).add(r["id"])
        return list(buckets.values())

    gold_ids = {}
    for r in recs:
        gold_ids.setdefault(r["true_entity"], set()).add(r["id"])
    gold_clusters = list(gold_ids.values())
    str_clusters = cluster("string_equal")
    fuzz_clusters = cluster("fuzzy_merge")

    missed_same = [
        p
        for p in pairs
        if p["gold_same"] and not p["string_equal"]
    ]
    fuzzy_fn = [p for p in pairs if p["gold_same"] and not p["fuzzy_merge"]]
    fuzzy_fp = [p for p in pairs if (not p["gold_same"]) and p["fuzzy_merge"]]
    john = next(
        p
        for p in pairs
        if {p["name_a"], p["name_b"]} == {"John R. Smith", "Johnny Smith"}
    )
    maria = next(
        p
        for p in pairs
        if p["name_a"] == "Maria Garcia" and p["name_b"] == "Maria Garcia"
    )
    return {
        "n_records": n,
        "n_true_entities": len(gold_clusters),
        "fuzzy_threshold_token_set": FUZZY_THRESHOLD,
        "n_string_equality_clusters": len(str_clusters),
        "n_fuzzy_clusters": len(fuzz_clusters),
        "n_gold_same_pairs_missed_by_string_equality": len(missed_same),
        "missed_by_string_equality": [
            {"a": p["name_a"], "b": p["name_b"], "token_set_ratio": p["token_set_ratio"]}
            for p in missed_same
        ],
        "fuzzy_false_negatives": [
            {"a": p["name_a"], "b": p["name_b"], "token_set_ratio": p["token_set_ratio"]}
            for p in fuzzy_fn
        ],
        "fuzzy_false_positives": [
            {
                "a": p["name_a"],
                "b": p["name_b"],
                "token_set_ratio": p["token_set_ratio"],
                "note": "different people; naive fuzzy merge",
            }
            for p in fuzzy_fp
        ],
        "talk_pair_john_r_smith_vs_johnny_smith": {
            "token_set_ratio": john["token_set_ratio"],
            "gold_same": john["gold_same"],
            "fuzzy_merge_at_80": john["fuzzy_merge"],
        },
        "same_name_same_dob_collision": {
            "name": "Maria Garcia",
            "dob": "1980-05-12",
            "cities": ["New York", "Los Angeles"],
            "string_equal": maria["string_equal"],
            "fuzzy_merge": maria["fuzzy_merge"],
            "gold_same": maria["gold_same"],
        },
        "llm_note": (
            "Talk (Claire Sullivan analysis, not reproduced here): throwing "
            "this ER problem at an LLM fails expensively. Cultural norms "
            "(kunya Abu, honorific Al-Hajj, patronymic Bin, transliteration) "
            "are not string equality and are not a generic LLM match."
        ),
    }


def main() -> None:
    df = toy_ledger()
    assert df.height >= 20, df.height
    assert set(CORES).issubset(set(df["payer"].to_list()) | set(df["beneficiary"].to_list()))

    swift_ids = (
        df.filter(pl.col("payer_id_kind") == "swift")["payer"].unique().to_list()
    )
    inn_ids = df.filter(pl.col("payer_id_kind") == "inn")["payer"].unique().to_list()
    swift_decoded = [decode_bic(s) for s in sorted(swift_ids)]
    inn_decoded = [decode_inn(s) for s in inn_ids]
    ee = decode_bic("FOREEE2X")
    assert ee["country_iso2"] == "EE" and ee["country_name"] == "Estonia"
    gb = decode_bic("BARCGB22")
    assert gb["country_iso2"] == "GB"
    inn = decode_inn("INN5240004417.KPP524001001")
    assert inn["inn"] == "5240004417" and inn["kpp"] == "524001001"
    assert inn["kind"] == "legal_entity_10"

    regimes = daily_regimes(df)
    assert regimes["layering"]["n_txns"] > regimes["payoff"]["n_txns"]
    assert regimes["layering"]["avg_usd"] < regimes["payoff"]["avg_usd"]

    flow = flow_analysis(df)
    assert flow["max_flow_usd"] > 0
    assert flow["integration_share_of_outflow"] > 0.4
    for c in CORES:
        assert c in flow["core_through"]
        assert flow["core_through"][c]["in_usd"] + flow["core_through"][c]["out_usd"] > 0

    er = entity_resolution_demo()
    assert er["n_gold_same_pairs_missed_by_string_equality"] >= 5
    assert er["talk_pair_john_r_smith_vs_johnny_smith"]["gold_same"] is False
    assert er["talk_pair_john_r_smith_vs_johnny_smith"]["fuzzy_merge_at_80"] is True
    assert er["same_name_same_dob_collision"]["gold_same"] is False
    assert er["same_name_same_dob_collision"]["string_equal"] is True
    assert len(er["fuzzy_false_positives"]) >= 1

    summary = {
        "level": 1,
        "kind": "toy_illustrative",
        "n_wires": df.height,
        "n_entities": int(
            pl.concat([df["payer"], df["beneficiary"]]).n_unique()
        ),
        "total_usd": float(df["amount_usd"].sum()),
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "integration_nodes": list(CORES),
        "swift_decoded": swift_decoded,
        "inn_decoded": inn_decoded,
        "foreee2x_country": ee,
        "flow": flow,
        "regimes": {
            "layering": regimes["layering"],
            "payoff": regimes["payoff"],
            "n_days": regimes["n_days"],
        },
        "daily": regimes["daily"],
        "entity_resolution": er,
        "notes": (
            "Toy ledger. Core names match the talk's four UK shells; amounts "
            "and counterparties are illustrative. Real leak is Level 2."
        ),
    }
    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n")

    print("=== Level 1 toy summary ===")
    print(f"wires={summary['n_wires']} entities={summary['n_entities']} "
          f"total_usd={summary['total_usd']:.0f}")
    print(f"SWIFT FOREEE2X -> {ee['country_iso2']} ({ee['country_name']})")
    print(f"INN example -> {inn['inn']} ({inn['kind']}), KPP={inn['kpp']}")
    print(f"max_flow_usd={flow['max_flow_usd']:.0f}  "
          f"core_outflow_share={flow['integration_share_of_outflow']:.3f}")
    print(f"layering n={regimes['layering']['n_txns']} "
          f"avg=${regimes['layering']['avg_usd']:.0f}  |  "
          f"payoff n={regimes['payoff']['n_txns']} "
          f"avg=${regimes['payoff']['avg_usd']:.0f}")
    print(f"ER string-eq missed {er['n_gold_same_pairs_missed_by_string_equality']} "
          f"same-person pairs; fuzzy@{FUZZY_THRESHOLD:.0f} false-merges "
          f"{len(er['fuzzy_false_positives'])} incl. John R. Smith vs Johnny Smith "
          f"(score={er['talk_pair_john_r_smith_vs_johnny_smith']['token_set_ratio']})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
