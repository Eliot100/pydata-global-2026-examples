#!/usr/bin/env python3
"""Level 2 — OCCRP Azerbaijani Laundromat, 16,940 Danske Estonia wires.

Talk: Paco Nathan, "How to get started in money laundering" (PyData Global 2026).
Public OCCRP leak (Jun 2012 – Dec 2014) plus ikwattro bank-account enrichment.

Presence in this dataset does not imply wrongdoing (OCCRP disclaimer).

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import networkx as nx
import numpy as np
import pandas as pd
import polars as pl
from rapidfuzz import fuzz
from scipy.stats import spearmanr

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/row21_az_laundromat")
JSON_PATH = DATA / "dkdata.json"
BANK_PATH = DATA / "bank-accounts.csv"
CO_PATH = DATA / "companies.csv"
PE_PATH = DATA / "persons.csv"

CORE_NAMES = (
    "HILUX SERVICES LP",
    "POLUX MANAGEMENT LP",
    "LCM ALLIANCE LLP",
    "METASTAR INVEST LLP",
)
CORE_SET = set(CORE_NAMES)

# Talk's late-2013 payoff window vs spring-2013 layering (high count).
LAYERING_LO, LAYERING_HI = "2013-04-01", "2013-06-30"
PAYOFF_LO, PAYOFF_HI = "2013-11-01", "2013-11-30"

BIC_RE = re.compile(r"^[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?$")
INN_RE = re.compile(r"INN\s*(\d{10,12})", re.I)

ISO2_NAME = {
    "GB": "United Kingdom",
    "TR": "Turkey",
    "CN": "China",
    "IT": "Italy",
    "DE": "Germany",
    "HK": "Hong Kong",
    "RU": "Russia",
    "US": "United States",
    "AE": "UAE",
    "ES": "Spain",
    "CH": "Switzerland",
    "AZ": "Azerbaijan",
    "PL": "Poland",
    "NL": "Netherlands",
    "FR": "France",
    "VG": "BVI",
    "CY": "Cyprus",
    "PA": "Panama",
    "GE": "Georgia",
    "KZ": "Kazakhstan",
    "NZ": "New Zealand",
    "CA": "Canada",
    "EE": "Estonia",
    "LV": "Latvia",
    "UA": "Ukraine",
    "SG": "Singapore",
    "MT": "Malta",
    "LU": "Luxembourg",
    "LI": "Liechtenstein",
    "SC": "Seychelles",
    "CA": "Canada",
    "IL": "Israel",
    "NZ": "New Zealand",
    "KZ": "Kazakhstan",
    "GE": "Georgia",
    "UNKNOWN": "Unknown",
}
HAVEN_ISO = {
    "VG", "CY", "SC", "PA", "HK", "AE", "MT", "LU", "LI", "SG",
    "IM", "JE", "GG", "KY", "BZ", "MH", "WS", "VU", "NR", "KN", "AG", "LC",
}

PAL = {
    "hilux": "#0072B2",
    "polux": "#56B4E9",
    "lcm": "#009E73",
    "meta": "#E69F00",
    "in": "#0072B2",
    "out": "#D55E00",
    "count": "#0072B2",
    "vol": "#D55E00",
    "core": "#D55E00",
    "other": "#4D4D4D",
    "haven": "#CC79A7",
    "plain": "#0072B2",
    "layer": "#F0E442",
    "payoff": "#E69F00",
    "ink": "#111111",
    "muted": "#5B6168",
    "grid": "#D9E2EC",
    "fill": "#F7F9FC",
}

DISCLAIMER = (
    "OCCRP: presence of a person or company in the Azerbaijani Laundromat "
    "data does not mean they were involved in wrongdoing. Many counterparties "
    "are ordinary vendors paid from the four UK shells' Danske Estonia accounts."
)


def _py(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def load_payments() -> pl.DataFrame:
    raw = json.loads(JSON_PATH.read_text())["data"]
    assert isinstance(raw, list) and len(raw) == 16940
    rows = []
    for r in raw:
        rows.append(
            {
                "payer_name": r.get("payer_name") or "",
                "payer_name_norm": r.get("payer_name_norm") or r.get("payer_name") or "",
                "payer_jurisdiction": r.get("payer_jurisdiction") or "UNKNOWN",
                "payer_account": r.get("payer_account") or "",
                "payer_type": r.get("payer_type") or "",
                "payer_core": bool(r.get("payer_core")),
                "payer_bank_country": str(r.get("payer_bank_country") or "UNKNOWN"),
                "beneficiary_name": r.get("beneficiary_name") or "",
                "beneficiary_name_norm": r.get("beneficiary_name_norm")
                or r.get("beneficiary_name")
                or "",
                "beneficiary_jurisdiction": r.get("beneficiary_jurisdiction") or "UNKNOWN",
                "beneficiary_account": r.get("beneficiary_account") or "",
                "beneficiary_type": r.get("beneficiary_type") or "",
                "beneficiary_core": bool(r.get("beneficiary_core")),
                "beneficiary_bank_country": str(r.get("beneficiary_bank_country") or "UNKNOWN"),
                "amount_usd": float(r["amount_usd"]),
                "amount_orig": float(r["amount_orig"]) if r.get("amount_orig") is not None else None,
                "amount_orig_currency": r.get("amount_orig_currency") or "",
                "date": r["date"],
                "purpose": r.get("purpose") or "",
                "source_file": r.get("source_file") or "",
            }
        )
    df = pl.DataFrame(rows)
    df = df.with_columns(pl.col("date").str.to_date())
    return df


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def core_flows(df: pl.DataFrame) -> dict:
    stats = {}
    for name in CORE_NAMES:
        inn = df.filter(pl.col("beneficiary_name_norm") == name)
        out = df.filter(pl.col("payer_name_norm") == name)
        in_usd = float(inn["amount_usd"].sum())
        out_usd = float(out["amount_usd"].sum())
        stats[name] = {
            "in_n": inn.height,
            "in_usd": in_usd,
            "out_n": out.height,
            "out_usd": out_usd,
            "net_usd": in_usd - out_usd,
            "through_usd": in_usd + out_usd,
        }
    both = df.filter(
        pl.col("payer_name_norm").is_in(list(CORE_SET))
        & pl.col("beneficiary_name_norm").is_in(list(CORE_SET))
    ).height
    either = df.filter(
        pl.col("payer_name_norm").is_in(list(CORE_SET))
        | pl.col("beneficiary_name_norm").is_in(list(CORE_SET))
    ).height
    in_usd = sum(s["in_usd"] for s in stats.values())
    out_usd = sum(s["out_usd"] for s in stats.values())
    return {
        "companies": stats,
        "both_core_n": both,
        "either_core_n": either,
        "payer_core_true_n": int(df["payer_core"].sum()),
        "beneficiary_core_true_n": int(df["beneficiary_core"].sum()),
        "core_inflow_usd": in_usd,
        "core_outflow_usd": out_usd,
        "gross_sum_usd": float(df["amount_usd"].sum()),
        "note": (
            "Every row touches at least one of the four UK shells because OCCRP "
            "published those four Danske Estonia account statements. Gross sum "
            "counts each movement; OCCRP's ~$2.9B investigative total is the "
            "one-sided flow (inflows ~$3.17B / outflows ~$3.22B here)."
        ),
    }


def money_graph(df: pl.DataFrame) -> tuple[nx.DiGraph, dict]:
    agg = (
        df.group_by(["payer_name_norm", "beneficiary_name_norm"])
        .agg(n=pl.len(), usd=pl.col("amount_usd").sum())
        .filter(pl.col("payer_name_norm") != pl.col("beneficiary_name_norm"))
    )
    G = nx.DiGraph()
    for r in agg.to_dicts():
        G.add_edge(
            r["payer_name_norm"],
            r["beneficiary_name_norm"],
            weight=float(r["usd"]),
            n=int(r["n"]),
        )
    in_w = dict.fromkeys(G.nodes, 0.0)
    out_w = dict.fromkeys(G.nodes, 0.0)
    for u, v, d in G.edges(data=True):
        out_w[u] += d["weight"]
        in_w[v] += d["weight"]
    net = {n: in_w[n] - out_w[n] for n in G}
    through = {n: in_w[n] + out_w[n] for n in G}

    t0 = time.perf_counter()
    pr = nx.pagerank(G, weight="weight")
    pr_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    # hops, not USD (USD-as-distance would invert 'busy corridor' semantics)
    btw = nx.betweenness_centrality(G, normalized=True, weight=None)
    btw_s = time.perf_counter() - t1

    wcc = list(nx.weakly_connected_components(G))
    sources = [n for n in G if G.in_degree(n) == 0 and G.out_degree(n) > 0]
    sinks = [n for n in G if G.out_degree(n) == 0 and G.in_degree(n) > 0]

    core_rank = {}
    pr_order = sorted(pr, key=lambda n: -pr[n])
    pr_rank = {n: i + 1 for i, n in enumerate(pr_order)}
    for c in CORE_NAMES:
        core_rank[c] = {
            "pagerank": float(pr[c]),
            "pagerank_rank": int(pr_rank[c]),
            "betweenness": float(btw[c]),
            "in_degree": int(G.in_degree(c)),
            "out_degree": int(G.out_degree(c)),
            "in_usd": float(in_w[c]),
            "out_usd": float(out_w[c]),
            "net_usd": float(net[c]),
            "through_usd": float(through[c]),
        }

    nodes_arr = list(G.nodes)
    pr_v = np.array([pr[n] for n in nodes_arr], dtype=float)
    th_v = np.array([through[n] for n in nodes_arr], dtype=float)
    net_v = np.array([net[n] for n in nodes_arr], dtype=float)
    rho_through, p_through = spearmanr(pr_v, th_v)
    rho_absnet, p_absnet = spearmanr(pr_v, np.abs(net_v))

    top_pr = [
        {
            "name": n,
            "pagerank": float(pr[n]),
            "through_usd": float(through[n]),
            "net_usd": float(net[n]),
            "is_core": n in CORE_SET,
        }
        for n in pr_order[:8]
    ]
    top_sources = sorted(sources, key=lambda n: -out_w[n])[:8]
    top_sinks = sorted(sinks, key=lambda n: -in_w[n])[:8]

    metrics = {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "n_weakly_connected_components": len(wcc),
        "largest_wcc_nodes": max(len(c) for c in wcc),
        "n_sources": len(sources),
        "n_sinks": len(sinks),
        "pagerank_seconds": round(pr_s, 4),
        "betweenness_seconds": round(btw_s, 4),
        "spearman_pagerank_vs_through": {
            "rho": float(rho_through),
            "p": float(p_through),
        },
        "spearman_pagerank_vs_abs_net": {
            "rho": float(rho_absnet),
            "p": float(p_absnet),
        },
        "core": core_rank,
        "top_pagerank": top_pr,
        "top_sources_by_outflow": [
            {"name": n, "out_usd": float(out_w[n]), "jurisdiction_hint": None}
            for n in top_sources
        ],
        "top_sinks_by_inflow": [
            {"name": n, "in_usd": float(in_w[n])} for n in top_sinks
        ],
        "talk_ledger_vs_centrality": (
            "Period-aggregated net ledger (in USD minus out USD) vs PageRank. "
            "The four cores sit at high PageRank with near-zero net (pass-through "
            "hubs). The talk's figure used daily balances; this leak has no "
            "per-node opening balance, so we report period net, not daily."
        ),
    }
    node_table = {
        n: {
            "pr": pr[n],
            "btw": btw[n],
            "net": net[n],
            "through": through[n],
            "in_w": in_w[n],
            "out_w": out_w[n],
        }
        for n in G
    }
    return G, metrics, node_table


def time_series(df: pl.DataFrame) -> dict:
    monthly = (
        df.with_columns(month=pl.col("date").dt.strftime("%Y-%m"))
        .group_by("month")
        .agg(n=pl.len(), usd=pl.col("amount_usd").sum())
        .sort("month")
    )
    daily = (
        df.group_by("date")
        .agg(n=pl.len(), usd=pl.col("amount_usd").sum())
        .sort("date")
        .with_columns(avg=pl.col("usd") / pl.col("n"))
    )

    def window(lo, hi):
        w = df.filter((pl.col("date") >= pl.lit(lo).str.to_date()) & (pl.col("date") <= pl.lit(hi).str.to_date()))
        n = w.height
        usd = float(w["amount_usd"].sum()) if n else 0.0
        return {
            "n": n,
            "usd": usd,
            "avg_usd": (usd / n) if n else 0.0,
        }

    layering = window(LAYERING_LO, LAYERING_HI)
    payoff = window(PAYOFF_LO, PAYOFF_HI)
    later = window("2014-09-01", "2014-10-31")

    top_vol_days = daily.sort("usd", descending=True).head(5).to_dicts()
    top_n_days = daily.sort("n", descending=True).head(5).to_dicts()
    y2013 = monthly.filter(pl.col("month").str.starts_with("2013")).with_columns(
        avg=pl.col("usd") / pl.col("n")
    )
    peak_2013_vol = y2013.sort("usd", descending=True).head(1).to_dicts()[0]
    peak_2013_avg = y2013.sort("avg", descending=True).head(1).to_dicts()[0]
    return {
        "monthly": [
            {
                "month": r["month"],
                "n": int(r["n"]),
                "usd": float(r["usd"]),
                "avg_usd": float(r["usd"] / r["n"]),
            }
            for r in monthly.to_dicts()
        ],
        "layering_2013_apr_jun": layering,
        "payoff_2013_nov": payoff,
        "later_volume_peak_2014_sep_oct": later,
        "peak_2013_month_by_volume": {
            "month": peak_2013_vol["month"],
            "n": int(peak_2013_vol["n"]),
            "usd": float(peak_2013_vol["usd"]),
            "avg_usd": float(peak_2013_vol["usd"] / peak_2013_vol["n"]),
        },
        "peak_2013_month_by_avg_size": {
            "month": peak_2013_avg["month"],
            "n": int(peak_2013_avg["n"]),
            "usd": float(peak_2013_avg["usd"]),
            "avg_usd": float(peak_2013_avg["avg"]),
        },
        "top_volume_days": [
            {"date": str(r["date"]), "n": int(r["n"]), "usd": float(r["usd"])}
            for r in top_vol_days
        ],
        "top_count_days": [
            {"date": str(r["date"]), "n": int(r["n"]), "usd": float(r["usd"])}
            for r in top_n_days
        ],
        "regime_note": (
            "Apr–Jun 2013: high transaction count, lower average size (layering). "
            "Nov 2013: talk's payoff window — fewer txs, higher average and the "
            "single largest day (2013-11-28). Sep–Oct 2014 is a later volume peak "
            "not highlighted in the talk; we report it for honesty."
        ),
    }


def decode_swift_and_banks() -> dict:
    ba = load_csv(BANK_PATH)
    ba["swiftBic"] = ba["swiftBic"].where(ba["swiftBic"].notna(), None)
    n = len(ba)
    with_swift = ba["swiftBic"].notna().sum()
    unique_bic = ba.loc[ba["swiftBic"].notna(), "swiftBic"].nunique()
    with_country = ba["bankCountry"].notna().sum()

    def bic_cc(s):
        if not isinstance(s, str) or len(s) < 6:
            return None
        return s.replace(" ", "")[4:6]

    ba["swift_cc"] = ba["swiftBic"].map(bic_cc)
    both = ba["swiftBic"].notna() & ba["bankCountry"].notna()
    agree = int((ba.loc[both, "swift_cc"] == ba.loc[both, "bankCountry"]).sum())
    cc_counts = (
        ba.loc[ba["swift_cc"].notna(), "swift_cc"]
        .value_counts()
        .head(12)
        .to_dict()
    )
    top_banks = (
        ba.loc[ba["bankName"].notna(), "bankName"]
        .value_counts()
        .head(8)
        .to_dict()
    )
    danske = int((ba["swiftBic"] == "FOREEE2X").sum())
    return {
        "n_accounts": int(n),
        "n_with_swift": int(with_swift),
        "n_unique_bic": int(unique_bic),
        "n_with_bank_country": int(with_country),
        "swift_cc_equals_bank_country": agree,
        "swift_cc_compared": int(both.sum()),
        "swift_country_agreement_rate": float(agree / both.sum()) if both.sum() else 0.0,
        "danske_estonia_foreee2x_accounts": danske,
        "top_swift_countries": {str(k): int(v) for k, v in cc_counts.items()},
        "top_bank_names": {str(k): int(v) for k, v in top_banks.items()},
        "bic_decode": "chars 5-6 of SWIFT/BIC are the ISO 3166-1 alpha-2 country code",
    }


def jurisdictions(df: pl.DataFrame) -> dict:
    noncore_pay = df.filter(~pl.col("payer_name_norm").is_in(list(CORE_SET)))
    noncore_ben = df.filter(~pl.col("beneficiary_name_norm").is_in(list(CORE_SET)))
    place = (
        noncore_pay.filter(pl.col("beneficiary_name_norm").is_in(list(CORE_SET)))
        .group_by("payer_jurisdiction")
        .agg(n=pl.len(), usd=pl.col("amount_usd").sum())
        .sort("usd", descending=True)
    )
    integ = (
        noncore_ben.filter(pl.col("payer_name_norm").is_in(list(CORE_SET)))
        .group_by("beneficiary_jurisdiction")
        .agg(n=pl.len(), usd=pl.col("amount_usd").sum())
        .sort("usd", descending=True)
    )
    # unique non-core entities by jurisdiction (last-seen jur on the name)
    ent: dict[str, str] = {}
    for r in df.select(
        ["payer_name_norm", "payer_jurisdiction", "beneficiary_name_norm", "beneficiary_jurisdiction"]
    ).to_dicts():
        if r["payer_name_norm"] not in CORE_SET:
            ent[r["payer_name_norm"]] = r["payer_jurisdiction"]
        if r["beneficiary_name_norm"] not in CORE_SET:
            ent[r["beneficiary_name_norm"]] = r["beneficiary_jurisdiction"]
    from collections import Counter

    ej = Counter(ent.values())
    haven_entities = sum(1 for j in ent.values() if j in HAVEN_ISO)
    haven_place_usd = float(
        place.filter(pl.col("payer_jurisdiction").is_in(list(HAVEN_ISO)))["usd"].sum()
    ) if place.height else 0.0
    haven_integ_usd = float(
        integ.filter(pl.col("beneficiary_jurisdiction").is_in(list(HAVEN_ISO)))["usd"].sum()
    ) if integ.height else 0.0
    return {
        "n_unique_noncore_entities": len(ent),
        "unique_entities_by_jurisdiction": [
            {"iso2": k, "name": ISO2_NAME.get(k, k), "n": int(v), "haven": k in HAVEN_ISO}
            for k, v in ej.most_common(15)
        ],
        "placement_into_cores_by_payer_jur": [
            {
                "iso2": r["payer_jurisdiction"],
                "name": ISO2_NAME.get(r["payer_jurisdiction"], r["payer_jurisdiction"]),
                "n": int(r["n"]),
                "usd": float(r["usd"]),
            }
            for r in place.head(12).to_dicts()
        ],
        "integration_from_cores_by_ben_jur": [
            {
                "iso2": r["beneficiary_jurisdiction"],
                "name": ISO2_NAME.get(r["beneficiary_jurisdiction"], r["beneficiary_jurisdiction"]),
                "n": int(r["n"]),
                "usd": float(r["usd"]),
            }
            for r in integ.head(12).to_dicts()
        ],
        "n_haven_tagged_noncore_entities": haven_entities,
        "haven_iso2_set": sorted(HAVEN_ISO),
        "haven_placement_usd": haven_place_usd,
        "haven_integration_usd": haven_integ_usd,
        "haven_note": (
            "Haven tags are ISO jurisdictions often cited as offshore/financial "
            "centers (BVI, Cyprus, Seychelles, Panama, HK, UAE, …). Tagging a "
            "jurisdiction is not an allegation about any named entity."
        ),
    }


def entity_resolution(df: pl.DataFrame) -> dict:
    def collect(side_raw, side_norm):
        pairs = (
            df.select([side_raw, side_norm])
            .unique()
            .rename({side_raw: "raw", side_norm: "norm"})
        )
        return pairs

    p = collect("payer_name", "payer_name_norm")
    b = collect("beneficiary_name", "beneficiary_name_norm")
    all_pairs = pl.concat([p, b]).unique()
    raw_n = all_pairs["raw"].n_unique()
    norm_n = all_pairs["norm"].n_unique()
    collapsed = (
        all_pairs.group_by("norm")
        .agg(n_raw=pl.col("raw").n_unique(), raws=pl.col("raw"))
        .filter(pl.col("n_raw") > 1)
        .sort("n_raw", descending=True)
    )
    top_collapse = []
    for r in collapsed.head(8).to_dicts():
        top_collapse.append(
            {
                "norm": r["norm"],
                "n_raw": int(r["n_raw"]),
                "raw_examples": list(r["raws"])[:6],
            }
        )

    names = sorted(set(df["payer_name_norm"].to_list()) | set(df["beneficiary_name_norm"].to_list()))
    # blocked near-dups: first 8 alnum chars, then token_sort_ratio
    blocks: dict[str, list[str]] = defaultdict(list)
    for n in names:
        key = re.sub(r"[^A-Z0-9]", "", n.upper())[:8] or n[:4]
        blocks[key].append(n)
    near = []
    for group in blocks.values():
        if len(group) < 2:
            continue
        for i, a in enumerate(group):
            for c in group[i + 1 :]:
                s = float(fuzz.token_sort_ratio(a, c))
                if 88.0 <= s < 100.0:
                    near.append({"a": a, "b": c, "token_sort_ratio": round(s, 1)})
    near.sort(key=lambda x: -x["token_sort_ratio"])
    # Always include a known different-company high-score pair if present.
    extra_pairs = [
        ("ZHEJIANG MENGNA KNITTING CO LTD", "ZHEJIANG MENGRUN KNITTING CO., LTD"),
        ("JOHN R. SMITH", "JOHNNY SMITH"),  # will not be in data; ignored
        ("MARIA ANCA MUNTEANU", "MARIA ANCUTA MUNTEANU"),
        ("SAMIR RAJABOV", "SAMIR RAJADOV"),
    ]
    have = {(p["a"], p["b"]) for p in near}
    name_set = set(names)
    for a, bnm in extra_pairs:
        if a in name_set and bnm in name_set:
            key = tuple(sorted((a, bnm)))
            if key not in have and (a, bnm) not in have and (bnm, a) not in have:
                s = float(fuzz.token_sort_ratio(a, bnm))
                near.append({"a": a, "b": bnm, "token_sort_ratio": round(s, 1)})
    near = sorted(near, key=lambda x: -x["token_sort_ratio"])[:18]

    opaque_swift = []
    opaque_inn = []
    for r in df.select(["payer_name", "payer_type", "beneficiary_name", "beneficiary_type"]).to_dicts():
        for name, typ in (
            (r["payer_name"], r["payer_type"]),
            (r["beneficiary_name"], r["beneficiary_type"]),
        ):
            if BIC_RE.match(name):
                opaque_swift.append(name)
            if INN_RE.search(name):
                opaque_inn.append(name)
    swift_unique = sorted(
        {
            n
            for n in opaque_swift
            if n[4:6] in ISO2_NAME
        }
    )
    inn_unique = sorted(set(opaque_inn))
    invalid_payers = (
        df.filter(pl.col("payer_type") == "Invalid")
        .select("payer_name")
        .unique()["payer_name"]
        .to_list()
    )
    return {
        "n_raw_names": int(raw_n),
        "n_norm_names": int(norm_n),
        "n_raw_minus_norm": int(raw_n - norm_n),
        "n_norms_collapsing_gt1_raw": collapsed.height,
        "n_raw_involved_in_collapse": int(collapsed["n_raw"].sum()),
        "top_collapses": top_collapse,
        "near_duplicate_norm_pairs_for_manual_review": near,
        "near_dup_note": (
            "High rapidfuzz scores are an inspection queue, not identity. "
            "Some pairs are spelling/OCR variants of one name; some are "
            "distinct companies (e.g. Zhejiang Mengna vs Zhejiang Mengrun)."
        ),
        "opaque_swift_like_names": swift_unique,
        "n_opaque_swift_like_names": len(swift_unique),
        "opaque_inn_names_n": len(inn_unique),
        "opaque_inn_examples": inn_unique[:12],
        "invalid_payer_names": sorted(invalid_payers),
        "n_invalid_payer_names": len(invalid_payers),
        "string_equality_insufficient": (
            "payer_name vs payer_name_norm already collapses transliteration, "
            "truncation, and punctuation. Residual near-dups remain after "
            "normalization; naive fuzzy matching still collides distinct names."
        ),
    }


def counterparties_enrichment() -> dict:
    co = load_csv(CO_PATH)
    pe = load_csv(PE_PATH)
    return {
        "n_companies": int(len(co)),
        "n_persons": int(len(pe)),
        "company_columns": list(co.columns),
        "person_columns": list(pe.columns),
        "has_registered_office": "address" in {c.lower() for c in co.columns},
        "has_directors": "director" in {c.lower() for c in co.columns},
        "company_jurisdiction_top": {
            str(k): int(v) for k, v in co["jurisdiction"].value_counts().head(10).items()
        },
        "person_jurisdiction_top": {
            str(k): int(v) for k, v in pe["jurisdiction"].value_counts().head(8).items()
        },
    }


def make_chart(cores: dict, ts: dict, node_table: dict, jur: dict, out_path: Path) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": PAL["fill"],
            "axes.edgecolor": "#8A99A8",
            "axes.grid": True,
            "grid.color": PAL["grid"],
            "grid.linewidth": 0.6,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
        }
    )
    fig = plt.figure(figsize=(15.6, 12.0), dpi=160)
    gs = fig.add_gridspec(
        2, 2, left=0.07, right=0.97, top=0.88, bottom=0.10, wspace=0.30, hspace=0.42
    )
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])
    fig.suptitle(
        "Azerbaijani Laundromat — 16,940 OCCRP wires through four UK shells (2012–2014)",
        fontsize=13,
        fontweight="bold",
        color=PAL["ink"],
        y=0.97,
    )

    # --- A: core in/out bars ---
    labels = ["HILUX\nSERVICES LP", "POLUX\nMANAGEMENT LP", "LCM\nALLIANCE LLP", "METASTAR\nINVEST LLP"]
    keys = list(CORE_NAMES)
    x = np.arange(len(keys))
    width = 0.36
    inn = np.array([cores["companies"][k]["in_usd"] / 1e6 for k in keys])
    out = np.array([cores["companies"][k]["out_usd"] / 1e6 for k in keys])
    b1 = axA.bar(x - width / 2, inn, width, label="Inflow", color=PAL["in"], zorder=3)
    b2 = axA.bar(x + width / 2, out, width, label="Outflow", color=PAL["out"], zorder=3)
    axA.bar_label(b1, labels=[f"{v:.0f}" for v in inn], padding=3, fontsize=9)
    axA.bar_label(b2, labels=[f"{v:.0f}" for v in out], padding=3, fontsize=9)
    axA.set_xticks(x)
    axA.set_xticklabels(labels, fontsize=9)
    axA.set_ylabel("USD millions")
    axA.set_title(
        "A. Four integration hubs — inflow vs outflow\n"
        f"One-sided in USD {cores['core_inflow_usd']/1e9:.2f}B   ·   "
        f"out USD {cores['core_outflow_usd']/1e9:.2f}B   (net ~ 0 vs through-flow)",
        loc="left",
    )
    axA.legend(loc="upper right", frameon=True, fancybox=False, edgecolor="#CCCCCC")
    ymax = max(float(inn.max()), float(out.max()))
    axA.set_ylim(0, ymax * 1.20)
    axA.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f"))

    # --- B: monthly count vs volume ---
    months = [m["month"] for m in ts["monthly"]]
    ns = np.array([m["n"] for m in ts["monthly"]], dtype=float)
    vols = np.array([m["usd"] / 1e6 for m in ts["monthly"]], dtype=float)
    idx = np.arange(len(months))
    axB.bar(idx, ns, color=PAL["count"], alpha=0.88, width=0.72, zorder=3)
    axB.set_ylabel("Transaction count", color=PAL["count"])
    axB.tick_params(axis="y", labelcolor=PAL["count"])
    axB2 = axB.twinx()
    axB2.plot(idx, vols, color=PAL["vol"], marker="o", markersize=3.4, lw=1.8, zorder=4)
    axB2.set_ylabel("Volume (USD millions)", color=PAL["vol"])
    axB2.tick_params(axis="y", labelcolor=PAL["vol"])
    axB2.grid(False)
    month_index = {m: i for i, m in enumerate(months)}
    if "2013-04" in month_index and "2013-06" in month_index:
        axB.axvspan(month_index["2013-04"] - 0.5, month_index["2013-06"] + 0.5,
                    color=PAL["layer"], alpha=0.32, zorder=0)
    if "2013-11" in month_index:
        axB.axvspan(month_index["2013-11"] - 0.5, month_index["2013-11"] + 0.5,
                    color=PAL["payoff"], alpha=0.38, zorder=0)
    tick_at = list(range(0, len(months), 2))
    axB.set_xticks(tick_at)
    axB.set_xticklabels([months[i][2:] for i in tick_at], rotation=50, ha="right", fontsize=9)
    nov = ts["payoff_2013_nov"]
    lay = ts["layering_2013_apr_jun"]
    peak = ts["top_volume_days"][0]
    axB.set_title(
        "B. Monthly count vs volume — layering vs payoff\n"
        f"Apr–Jun 2013: {lay['n']:,} txs, avg USD {lay['avg_usd']/1e3:.0f}k    "
        f"Nov 2013: {nov['n']:,} txs, avg USD {nov['avg_usd']/1e3:.0f}k    "
        f"peak {peak['date']} USD {peak['usd']/1e6:.1f}M",
        loc="left",
    )
    axB.set_xlabel("Month (YY-MM)")
    axB.set_axisbelow(True)
    axB.set_ylim(0, ns.max() * 1.18)
    axB2.set_ylim(0, vols.max() * 1.18)
    axB.legend(
        handles=[
            Patch(facecolor=PAL["layer"], alpha=0.7, label="Layering Apr–Jun 2013"),
            Patch(facecolor=PAL["payoff"], alpha=0.7, label="Payoff Nov 2013"),
            Patch(facecolor=PAL["count"], label="Txn count"),
            Line2D([0], [0], color=PAL["vol"], marker="o", lw=1.8, label="Volume"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=4,
        frameon=True,
        fancybox=False,
        edgecolor="#CCCCCC",
        fontsize=9,
    )

    # --- C: PageRank vs net ledger ---
    names = list(node_table)
    net_m = np.array([node_table[n]["net"] / 1e6 for n in names])
    pr = np.array([node_table[n]["pr"] for n in names])
    through = np.array([node_table[n]["through"] for n in names])
    is_core = np.array([n in CORE_SET for n in names])
    axC.scatter(
        net_m[~is_core], pr[~is_core],
        s=np.clip(np.sqrt(through[~is_core] / 1e6) * 6, 6, 80),
        c=PAL["other"], alpha=0.28, linewidths=0, zorder=2, label="Counterparty",
    )
    axC.scatter(
        net_m[is_core], pr[is_core],
        s=150, c=PAL["core"], edgecolors="white", linewidths=0.8, zorder=5,
        label="Core UK shell",
    )
    offsets = {
        "HILUX SERVICES LP": (18, 16),
        "POLUX MANAGEMENT LP": (42, 10),
        "LCM ALLIANCE LLP": (-128, -18),
        "METASTAR INVEST LLP": (-120, 12),
    }
    short = {
        "HILUX SERVICES LP": "HILUX",
        "POLUX MANAGEMENT LP": "POLUX",
        "LCM ALLIANCE LLP": "LCM ALLIANCE",
        "METASTAR INVEST LLP": "METASTAR",
    }
    for n in CORE_NAMES:
        axC.annotate(
            short[n],
            (node_table[n]["net"] / 1e6, node_table[n]["pr"]),
            xytext=offsets[n],
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            color=PAL["core"],
            arrowprops=dict(arrowstyle="-", color=PAL["core"], lw=0.7),
        )
    if "BAKTELEKOM MMC" in node_table:
        axC.annotate(
            "BAKTELEKOM MMC\n(placement source)",
            (node_table["BAKTELEKOM MMC"]["net"] / 1e6, node_table["BAKTELEKOM MMC"]["pr"]),
            xytext=(10, 16),
            textcoords="offset points",
            fontsize=9,
            color=PAL["muted"],
            arrowprops=dict(arrowstyle="-", color=PAL["muted"], lw=0.6),
        )
    axC.axvline(0, color="#8899AA", lw=0.8, ls="--", zorder=1)
    axC.set_xlabel("Net ledger (in − out), USD millions   ·   left = payers, right = receivers")
    axC.set_ylabel("PageRank (edge weight = USD)")
    axC.set_title(
        "C. Centrality vs net ledger — cores are pass-through hubs\n"
        "High PageRank, near-zero net; volume leader (HILUX) is not PageRank #1 (LCM is)",
        loc="left",
    )
    axC.legend(loc="upper left", frameon=True, fancybox=False, edgecolor="#CCCCCC")
    axC.set_ylim(-0.004, max(pr) * 1.16)
    axC.margins(x=0.06)

    # --- D: unique counterparties by jurisdiction ---
    rows = list(reversed(jur["unique_entities_by_jurisdiction"][:12]))
    ys = np.arange(len(rows))
    vals = [r["n"] for r in rows]
    colors = [PAL["haven"] if r["haven"] else PAL["plain"] for r in rows]
    axD.barh(ys, vals, color=colors, zorder=3, height=0.72)
    labels_y = [
        r["name"] if r["iso2"] == "UNKNOWN" else f"{r['iso2']}  {r['name']}"
        for r in rows
    ]
    axD.set_yticks(ys)
    axD.set_yticklabels(labels_y, fontsize=9)
    xmax = max(vals)
    axD.set_xlim(0, xmax * 1.28)
    for y, v, r in zip(ys, vals, rows):
        axD.text(v + xmax * 0.02, y, f"{v:,}", va="center", ha="left", fontsize=9, color=PAL["ink"])
    axD.set_xlabel("Unique non-core counterparties")
    axD.set_title(
        "D. Counterparty jurisdictions   ·   magenta = often-cited offshore / IFC\n"
        f"Haven-tagged: {jur['n_haven_tagged_noncore_entities']:,} of "
        f"{jur['n_unique_noncore_entities']:,}  ·  no registered-office or director fields in this dump",
        loc="left",
    )
    axD.legend(
        handles=[
            Patch(facecolor=PAL["plain"], label="Other ISO"),
            Patch(facecolor=PAL["haven"], label="Often-cited offshore / IFC"),
        ],
        loc="lower right",
        frameon=True,
        fancybox=False,
        edgecolor="#CCCCCC",
    )

    fig.text(
        0.50,
        0.018,
        "OCCRP disclaimer: presence of a person or company in this dataset does not imply wrongdoing.  "
        "Source: OCCRP Azerbaijani Laundromat raw data + ikwattro bank-account enrichment.",
        fontsize=9,
        color=PAL["muted"],
        ha="center",
        va="bottom",
    )
    fig.savefig(out_path, dpi=160, bbox_inches="tight", pad_inches=0.30, facecolor="white")
    plt.close(fig)


def main() -> None:
    t_all = time.perf_counter()
    df = load_payments()
    assert df.height == 16940
    assert df["date"].min() is not None
    cores = core_flows(df)
    assert cores["either_core_n"] == 16940
    for name in CORE_NAMES:
        assert name in cores["companies"]
        assert cores["companies"][name]["through_usd"] > 0

    G, gmetrics, node_table = money_graph(df)
    assert gmetrics["n_nodes"] > 1000
    assert gmetrics["core"]["HILUX SERVICES LP"]["pagerank_rank"] <= 5
    assert gmetrics["n_weakly_connected_components"] >= 1

    ts = time_series(df)
    assert ts["peak_2013_month_by_avg_size"]["month"] == "2013-11"
    assert ts["peak_2013_month_by_volume"]["month"] == "2013-04"
    assert ts["layering_2013_apr_jun"]["n"] > ts["payoff_2013_nov"]["n"]
    assert ts["layering_2013_apr_jun"]["avg_usd"] < ts["payoff_2013_nov"]["avg_usd"]
    assert ts["top_volume_days"][0]["date"] == "2013-11-28"

    swift = decode_swift_and_banks()
    assert swift["swift_country_agreement_rate"] == 1.0
    assert swift["danske_estonia_foreee2x_accounts"] >= 1

    jur = jurisdictions(df)
    assert jur["n_unique_noncore_entities"] > 1000

    er = entity_resolution(df)
    assert er["n_raw_names"] > er["n_norm_names"]
    assert er["n_opaque_swift_like_names"] >= 8
    assert er["opaque_inn_names_n"] >= 10

    enrich = counterparties_enrichment()
    assert enrich["n_companies"] > 1000
    assert enrich["has_registered_office"] is False
    assert enrich["has_directors"] is False

    chart_path = ART / "row21_az_laundromat_graph.png"
    make_chart(cores, ts, node_table, jur, chart_path)
    assert chart_path.is_file() and chart_path.stat().st_size > 20_000

    bak = df.filter(pl.col("payer_name_norm") == "BAKTELEKOM MMC")
    bak_usd = float(bak["amount_usd"].sum()) if bak.height else 0.0

    not_reproduced = [
        {
            "item": "Shared Hertfordshire mailbox (~50 shells at one registered office)",
            "reason": "companies.csv has only id, name, jurisdiction — no address field",
        },
        {
            "item": "Overlapping island-haven directors (Seychelles / BVI nominees)",
            "reason": "no director / officer / BODS records in this dump",
        },
        {
            "item": "OpenCheck + BODS beneficial-ownership graph",
            "reason": "OpenCheck not installed; BODS filings not in the leak",
        },
        {
            "item": "Senzing (talk said Sensing) identity-resolution SDK",
            "reason": "commercial SDK; we demonstrate string-equality vs rapidfuzz error directions only",
        },
        {
            "item": "Garfield / Garfia / PyVis interactive visualisation",
            "reason": "talk captions render the viz tool as Garfia/Garfield (unconfirmed); PyVis named in the abstract but not run here",
        },
        {
            "item": "Claire Sullivan LLM-on-ER failure analysis",
            "reason": "cited in the talk; not reproduced. We do not call an LLM for ER.",
        },
        {
            "item": "Danske Estonia branch-wide $234B / up-to-$800B estimates",
            "reason": "those figures are the wider non-resident portfolio, not this 4-shell leak (~$3B one-sided)",
        },
        {
            "item": "Daily general-ledger balance vs centrality (talk figure)",
            "reason": "no opening balances; we report period net ledger vs PageRank",
        },
    ]

    metrics = {
        "dataset": "OCCRP Azerbaijani Laundromat (Danske Bank Estonia branch statements)",
        "source_url": "https://www.occrp.org/en/project/the-azerbaijani-laundromat/the-raw-data",
        "enrichment": "github.com/ikwattro/occrp-azerbaijani-laundromat-dataset",
        "disclaimer": DISCLAIMER,
        "n_payments": df.height,
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "n_unique_dates": int(df["date"].n_unique()),
        "gross_sum_usd": cores["gross_sum_usd"],
        "core_inflow_usd": cores["core_inflow_usd"],
        "core_outflow_usd": cores["core_outflow_usd"],
        "mean_usd": float(df["amount_usd"].mean()),
        "currencies": (
            df.group_by("amount_orig_currency")
            .agg(n=pl.len())
            .sort("n", descending=True)
            .to_dicts()
        ),
        "payer_types": (
            df.group_by("payer_type").agg(n=pl.len()).sort("n", descending=True).to_dicts()
        ),
        "beneficiary_types": (
            df.group_by("beneficiary_type").agg(n=pl.len()).sort("n", descending=True).to_dicts()
        ),
        "core_companies": cores,
        "largest_named_placement_counterparty": {
            "name_norm": "BAKTELEKOM MMC",
            "n": bak.height,
            "usd": bak_usd,
            "payer_jurisdiction": "AZ",
            "note": "Largest named payer into the four cores in this public ledger. Not an allegation.",
        },
        "graph": gmetrics,
        "time_series": {
            k: v
            for k, v in ts.items()
            if k != "monthly"
        },
        "time_series_monthly": ts["monthly"],
        "swift_banks": swift,
        "jurisdictions": jur,
        "entity_resolution": er,
        "enrichment_tables": enrich,
        "chart_png": str(chart_path),
        "not_reproduced_from_talk": not_reproduced,
        "runtime_seconds": None,
    }
    metrics["runtime_seconds"] = round(time.perf_counter() - t_all, 2)
    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(metrics, indent=2, default=_py) + "\n")

    print("=== Level 2 OCCRP Azerbaijani Laundromat ===")
    print(f"n={df.height}  {metrics['date_min']} → {metrics['date_max']}")
    print(f"gross_sum=${cores['gross_sum_usd']/1e9:.3f}B  "
          f"core_in=${cores['core_inflow_usd']/1e9:.3f}B  "
          f"core_out=${cores['core_outflow_usd']/1e9:.3f}B")
    print("cores:", ", ".join(CORE_NAMES))
    print(f"graph nodes={gmetrics['n_nodes']} edges={gmetrics['n_edges']} "
          f"WCC={gmetrics['n_weakly_connected_components']} "
          f"sources={gmetrics['n_sources']} sinks={gmetrics['n_sinks']}")
    print(f"HILUX PageRank rank={gmetrics['core']['HILUX SERVICES LP']['pagerank_rank']}  "
          f"rho(PR, through)={gmetrics['spearman_pagerank_vs_through']['rho']:.3f}")
    print(f"layering Apr-Jun 2013 n={ts['layering_2013_apr_jun']['n']} "
          f"avg=${ts['layering_2013_apr_jun']['avg_usd']:.0f}")
    print(f"payoff Nov 2013 n={ts['payoff_2013_nov']['n']} "
          f"avg=${ts['payoff_2013_nov']['avg_usd']:.0f}  "
          f"peak_day={ts['top_volume_days'][0]['date']} "
          f"${ts['top_volume_days'][0]['usd']/1e6:.1f}M")
    print(f"SWIFT country agreement {swift['swift_cc_equals_bank_country']}/"
          f"{swift['swift_cc_compared']}  "
          f"ER raw={er['n_raw_names']} norm={er['n_norm_names']}")
    print(f"BAKTELEKOM MMC placement ${bak_usd/1e9:.2f}B in {bak.height} txs")
    print(f"chart {chart_path} ({chart_path.stat().st_size} bytes)")
    print(f"wrote {out} in {metrics['runtime_seconds']}s")
    print(DISCLAIMER)


if __name__ == "__main__":
    main()
