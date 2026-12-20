#!/usr/bin/env python3
"""Level 1 toy — GraphFrames-style exact CCs vs Splink-style golden records.

Talk: Ángel Álvarez Pascua, "The Graph Is Guilty: Fraud Investigation in Python"
(PyData Global 2026). Illustrative case file only (not a real investigation).

The talk emulated Spark GraphFrames connected-components and Splink ("sync" in
the transcript) because Spark was too heavy for the game. Here we run the ideas
on a 9-record case file: NetworkX union-find for exact shared attributes, and
real Splink 5 (DuckDB backend) plus rapidfuzz for fuzzy / golden-record links.

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import io
import json
import logging
import os
import sys
from pathlib import Path

logging.getLogger("splink").setLevel(logging.ERROR)

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import networkx as nx
import pandas as pd
from rapidfuzz import fuzz
from splink import DuckDBAPI, Linker, SettingsCreator
import splink.comparison_library as cl

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

# Prompt-cost biscuits from the talk (plain / GraphFrames / Splink / Genie).
BISCUITS = {"plain": 1, "graphframes": 2, "splink": 3, "genie": 4}


def case_file() -> pd.DataFrame:
    """Nine records, five gold people, one shared burner, one coworking hub."""
    rows = [
        # Alex Rivera — three records. R2 shares no exact attribute with R1.
        dict(
            record_id="R1",
            name="Alex Rivera",
            phone="555-0100",
            address="14 Birch Lane",
            device="IMEI-111",
            account="ACC-ALEX-1",
            gold_person="Alex Rivera",
            role="orchestrator",
        ),
        dict(
            record_id="R2",
            name="Alex Riviera",
            phone="555-0199",
            address="14 Birch Ln",
            device="IMEI-222",
            account="ACC-ALEX-2",
            gold_person="Alex Rivera",
            role="orchestrator",
        ),
        dict(
            record_id="R3",
            name="Alejandro Rivera",
            phone="555-0100",
            address="9 Walnut St",
            device="IMEI-333",
            account="ACC-ALEX-1",
            gold_person="Alex Rivera",
            role="orchestrator",
        ),
        # Jordan Lee — mule. Shares the burner IMEI with Alex. R8 sits at the hub.
        dict(
            record_id="R4",
            name="Jordan Lee",
            phone="555-0200",
            address="3 Harbor Way",
            device="IMEI-111",
            account="ACC-JORDAN",
            gold_person="Jordan Lee",
            role="mule",
        ),
        dict(
            record_id="R5",
            name="J. Lee",
            phone="555-0200",
            address="3 Harbor Way",
            device="IMEI-444",
            account="ACC-JORDAN",
            gold_person="Jordan Lee",
            role="mule",
        ),
        dict(
            record_id="R8",
            name="Jordan Leigh",
            phone="555-0299",
            address="100 Market Plaza",
            device="IMEI-888",
            account="ACC-JORDAN-2",
            gold_person="Jordan Lee",
            role="mule",
        ),
        # Innocents who share the coworking address with the mule drop.
        dict(
            record_id="R6",
            name="Sam Okonkwo",
            phone="555-0300",
            address="100 Market Plaza",
            device="IMEI-555",
            account="ACC-SAM",
            gold_person="Sam Okonkwo",
            role="innocent",
        ),
        dict(
            record_id="R7",
            name="Priya Shah",
            phone="555-0400",
            address="100 Market Plaza",
            device="IMEI-666",
            account="ACC-PRIYA",
            gold_person="Priya Shah",
            role="innocent",
        ),
        dict(
            record_id="R9",
            name="Chris Bell",
            phone="555-0500",
            address="100 Market Plaza",
            device="IMEI-777",
            account="ACC-CHRIS",
            gold_person="Chris Bell",
            role="innocent",
        ),
    ]
    return pd.DataFrame(rows)


def transactions() -> pd.DataFrame:
    """Illustrative wires: Alex drains two accounts through Jordan, then cash-out."""
    rows = [
        dict(txn_id="T1", src="ACC-ALEX-1", dst="ACC-JORDAN", amount=18100.0, type="TRANSFER", is_fraud=1),
        dict(txn_id="T2", src="ACC-ALEX-2", dst="ACC-JORDAN", amount=12400.0, type="TRANSFER", is_fraud=1),
        dict(txn_id="T3", src="ACC-JORDAN", dst="ACC-QUICKCASH", amount=18100.0, type="CASH_OUT", is_fraud=1),
        dict(txn_id="T4", src="ACC-JORDAN", dst="ACC-QUICKCASH", amount=12400.0, type="CASH_OUT", is_fraud=1),
        dict(txn_id="T5", src="ACC-JORDAN-2", dst="ACC-QUICKCASH", amount=5200.0, type="CASH_OUT", is_fraud=1),
        dict(txn_id="T6", src="ACC-SAM", dst="ACC-QUICKCASH", amount=45.0, type="PAYMENT", is_fraud=0),
        dict(txn_id="T7", src="ACC-PRIYA", dst="ACC-QUICKCASH", amount=32.0, type="PAYMENT", is_fraud=0),
        dict(txn_id="T8", src="ACC-CHRIS", dst="ACC-QUICKCASH", amount=28.0, type="PAYMENT", is_fraud=0),
        dict(txn_id="T9", src="ACC-SAM", dst="ACC-COFFEE", amount=19.0, type="PAYMENT", is_fraud=0),
    ]
    return pd.DataFrame(rows)


def connected_components(nodes: list[str], edges: list[tuple[str, str]]) -> dict:
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    comps = [sorted(c) for c in nx.connected_components(G)]
    comps.sort(key=lambda c: (-len(c), c[0]))
    size_of = {}
    cid_of = {}
    for i, c in enumerate(comps):
        for n in c:
            size_of[n] = len(c)
            cid_of[n] = i
    degrees = dict(G.degree())
    return {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "n_components": len(comps),
        "components": comps,
        "largest_size": len(comps[0]) if comps else 0,
        "largest": comps[0] if comps else [],
        "sizes": [len(c) for c in comps],
        "size_of": size_of,
        "cid_of": cid_of,
        "degree": degrees,
        "n_isolates": sum(1 for c in comps if len(c) == 1),
    }


def pair_scores(df: pd.DataFrame) -> pd.DataFrame:
    recs = df.to_dict("records")
    rows = []
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            a, b = recs[i], recs[j]
            rows.append(
                {
                    "left": a["record_id"],
                    "right": b["record_id"],
                    "name_l": a["name"],
                    "name_r": b["name"],
                    "name_score": float(fuzz.token_set_ratio(a["name"], b["name"])),
                    "addr_score": float(fuzz.token_set_ratio(a["address"], b["address"])),
                    "exact_phone": a["phone"] == b["phone"],
                    "exact_device": a["device"] == b["device"],
                    "exact_address": a["address"] == b["address"],
                    "same_gold": a["gold_person"] == b["gold_person"],
                }
            )
    return pd.DataFrame(rows)


def run_splink(df: pd.DataFrame) -> pd.DataFrame:
    """Real Splink 5 DuckDB pairwise comparison vectors (untrained m/u defaults)."""
    work = df[["record_id", "name", "phone", "address", "device"]].copy()
    settings = SettingsCreator(
        link_type="dedupe_only",
        unique_id_column_name="record_id",
        probability_two_random_records_match=0.15,
        comparisons=[
            cl.NameComparison("name"),
            cl.ExactMatch("phone"),
            cl.LevenshteinAtThresholds("address", [1, 2, 4]),
            cl.ExactMatch("device"),
        ],
        blocking_rules_to_generate_predictions=["1=1"],
    )
    db = DuckDBAPI()
    sdf = db.register(work, table_name="case_records")
    linker = Linker(sdf, settings)
    pred = linker.inference.predict()
    pdf = pred.as_pandas_dataframe()
    keep = [
        "record_id_l",
        "record_id_r",
        "match_probability",
        "gamma_name",
        "gamma_phone",
        "gamma_address",
        "gamma_device",
    ]
    return pdf[keep].sort_values("match_probability", ascending=False).reset_index(drop=True)


def identity_edge(row: pd.Series) -> bool:
    """Splink-style golden-record link: identity, not investigative association.

    Phone + a mid name score, a high name score (spelling variant, even with a
    second address), or high name AND high address. A shared device or a shared
    popular address is a *link* for the investigation graph, not a merge of two
    people.
    """
    if row.exact_phone and row.name_score >= 60:
        return True
    if row.name_score >= 80:
        return True
    if row.name_score >= 85 and row.addr_score >= 80:
        return True
    if row.exact_phone and row.exact_address:
        return True
    return False


def account_person_map(df: pd.DataFrame, cluster_of: dict[str, str]) -> dict[str, str]:
    """Map each account to its (collapsed) person cluster; merchant stays a hub."""
    out: dict[str, str] = {}
    for r in df.to_dict("records"):
        out[r["account"]] = cluster_of[r["record_id"]]
    out["ACC-QUICKCASH"] = "QuickCash Pawn"
    out["ACC-COFFEE"] = "Corner Coffee"
    return out


def main() -> None:
    people = case_file()
    tx = transactions()
    ids = people["record_id"].tolist()
    assert len(ids) == 9
    assert people["gold_person"].nunique() == 5

    pairs = pair_scores(people)

    # --- GraphFrames-style exact attributes (phone / device / address) ---
    edges_phone_device = [
        (r.left, r.right)
        for r in pairs.itertuples()
        if r.exact_phone or r.exact_device
    ]
    edges_all_exact = [
        (r.left, r.right)
        for r in pairs.itertuples()
        if r.exact_phone or r.exact_device or r.exact_address
    ]
    cc_pd = connected_components(ids, edges_phone_device)
    cc_all = connected_components(ids, edges_all_exact)

    # --- Splink comparison vectors (DuckDB) + rapidfuzz identity edges ---
    _stdout, _stderr = sys.stdout, sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    try:
        splink_pred = run_splink(people)
    finally:
        sys.stdout, sys.stderr = _stdout, _stderr
    assert len(splink_pred) == 36  # C(9,2)

    ident_edges = [(r.left, r.right) for r in pairs.itertuples() if identity_edge(r)]
    cc_ident = connected_components(ids, ident_edges)

    # Name the golden record after the shortest full name in the cluster.
    name_of = dict(zip(people.record_id, people.name))
    gold_of = dict(zip(people.record_id, people.gold_person))
    cluster_label = {}
    golden_records = []
    for comp in cc_ident["components"]:
        label = gold_of[comp[0]]
        for n in comp:
            cluster_label[n] = label
        golden_records.append(
            {
                "label": label,
                "records": comp,
                "names": [name_of[n] for n in comp],
                "size": len(comp),
            }
        )

    # Over-merge: treat exact address as identity *and* keep Splink identity.
    over_edges = ident_edges + [
        (r.left, r.right) for r in pairs.itertuples() if r.exact_address
    ]
    cc_over = connected_components(ids, over_edges)

    # Pairs that identity-merge but exact phone/device does not.
    missed_by_exact = [
        {
            "left": r.left,
            "right": r.right,
            "name_l": r.name_l,
            "name_r": r.name_r,
            "name_score": r.name_score,
            "addr_score": r.addr_score,
        }
        for r in pairs.itertuples()
        if identity_edge(r) and not (r.exact_phone or r.exact_device)
    ]

    # Shared-device investigative edge (Alex burner <-> Jordan) is NOT identity.
    device_only = [
        {"left": r.left, "right": r.right, "device": True}
        for r in pairs.itertuples()
        if r.exact_device and not identity_edge(r)
    ]

    # --- Person-level investigation graph after golden-record collapse ---
    acct_person = account_person_map(people, cluster_label)
    PG = nx.Graph()
    people_nodes = sorted(set(cluster_label.values()))
    PG.add_nodes_from(people_nodes)
    PG.add_node("QuickCash Pawn")
    PG.add_node("Corner Coffee")
    # Investigative association: shared burner device between different people.
    for e in device_only:
        PG.add_edge(cluster_label[e["left"]], cluster_label[e["right"]], kind="shared_device")
    for r in tx.itertuples():
        u, v = acct_person[r.src], acct_person[r.dst]
        if u == v:
            continue
        if PG.has_edge(u, v):
            PG[u][v]["amount"] = PG[u][v].get("amount", 0.0) + float(r.amount)
            PG[u][v]["n"] = PG[u][v].get("n", 0) + 1
        else:
            PG.add_edge(u, v, kind="txn", amount=float(r.amount), n=1)

    person_degree = dict(PG.degree())
    merchants = {"QuickCash Pawn", "Corner Coffee"}
    # Strength = txn count on incident edges + 1 for a shared-device link.
    # Unweighted degree ties Sam (coffee + pawn) with Jordan (Alex + pawn);
    # the investigation ranks the mule by fraud-path strength.
    strength: dict[str, float] = {n: 0.0 for n in PG}
    for u, v, d in PG.edges(data=True):
        w = float(d.get("n", 0))
        if d.get("kind") == "shared_device":
            w += 1.0
        if w == 0.0:
            w = 1.0
        strength[u] += w
        strength[v] += w
    suspect_degree = {k: v for k, v in person_degree.items() if k not in merchants}
    suspect_strength = {k: strength[k] for k in suspect_degree}
    most_person = max(suspect_strength, key=lambda k: (suspect_strength[k], suspect_degree[k], k))

    # Account graph: mule fan-in / fan-out vs merchant hub.
    AG = nx.DiGraph()
    for r in tx.itertuples():
        if AG.has_edge(r.src, r.dst):
            AG[r.src][r.dst]["amount"] += float(r.amount)
            AG[r.src][r.dst]["n"] += 1
        else:
            AG.add_edge(r.src, r.dst, amount=float(r.amount), n=1, is_fraud=int(r.is_fraud))
    in_deg = dict(AG.in_degree())
    out_deg = dict(AG.out_degree())
    total_deg = {n: in_deg.get(n, 0) + out_deg.get(n, 0) for n in AG}
    in_n = {n: sum(d["n"] for _, _, d in AG.in_edges(n, data=True)) for n in AG}
    out_n = {n: sum(d["n"] for _, _, d in AG.out_edges(n, data=True)) for n in AG}
    most_account = max(total_deg, key=lambda k: (in_n.get(k, 0) + out_n.get(k, 0), total_deg[k], k))

    # Record-level exact degree (phone/device graph).
    most_record = max(cc_pd["degree"], key=lambda k: (cc_pd["degree"][k], -ord(k[1])))

    # Rapidfuzz examples quoted on the slide.
    rf_examples = []
    wanted = [
        ("Alex Rivera", "Alex Riviera"),
        ("Alex Rivera", "Alejandro Rivera"),
        ("Alex Rivera", "Jordan Lee"),
        ("Jordan Lee", "J. Lee"),
        ("Jordan Lee", "Jordan Leigh"),
        ("14 Birch Lane", "14 Birch Ln"),
        ("Sam Okonkwo", "Priya Shah"),
    ]
    for a, b in wanted:
        rf_examples.append(
            {
                "a": a,
                "b": b,
                "token_set_ratio": float(fuzz.token_set_ratio(a, b)),
            }
        )

    # Hub component under exact-address GraphFrames.
    hub_comp = next(c for c in cc_all["components"] if "R6" in c)
    over_comp = next(c for c in cc_over["components"] if "R4" in c)
    innocents_in_over = [
        n for n in over_comp if gold_of[n] not in {"Alex Rivera", "Jordan Lee"}
    ]

    alex_cluster = next(g for g in golden_records if g["label"] == "Alex Rivera")
    jordan_cluster = next(g for g in golden_records if g["label"] == "Jordan Lee")

    # Splink gammas for the two teaching pairs.
    def splink_pair(a: str, b: str) -> dict:
        hit = splink_pred[
            ((splink_pred.record_id_l == a) & (splink_pred.record_id_r == b))
            | ((splink_pred.record_id_l == b) & (splink_pred.record_id_r == a))
        ]
        assert len(hit) == 1, (a, b, len(hit))
        r = hit.iloc[0]
        return {
            "left": a,
            "right": b,
            "match_probability": float(r.match_probability),
            "gamma_name": int(r.gamma_name),
            "gamma_phone": int(r.gamma_phone),
            "gamma_address": int(r.gamma_address),
            "gamma_device": int(r.gamma_device),
        }

    summary = {
        "illustrative": True,
        "talk": "Angel Alvarez Pascua — The Graph Is Guilty (PyData Global 2026)",
        "note": (
            "Toy case file. Speaker did not run Spark GraphFrames or Splink in the "
            "game (emulated both). We emulate GraphFrames CCs in NetworkX and run "
            "real Splink 5 on DuckDB for comparison vectors; identity clustering "
            "uses those vectors plus rapidfuzz, not untrained Splink probabilities."
        ),
        "n_records": int(len(people)),
        "n_gold_people": int(people["gold_person"].nunique()),
        "n_transactions": int(len(tx)),
        "n_fraud_transactions": int(tx["is_fraud"].sum()),
        "biscuit_costs": BISCUITS,
        "exact_phone_device": {
            "n_edges": cc_pd["n_edges"],
            "n_components": cc_pd["n_components"],
            "n_isolates": cc_pd["n_isolates"],
            "largest_size": cc_pd["largest_size"],
            "largest": cc_pd["largest"],
            "sizes": cc_pd["sizes"],
            "most_connected_record": most_record,
            "most_connected_name": name_of[most_record],
            "most_connected_degree": int(cc_pd["degree"][most_record]),
            "degrees": {k: int(v) for k, v in cc_pd["degree"].items()},
            "r2_isolated": cc_pd["size_of"]["R2"] == 1,
        },
        "exact_including_address": {
            "n_edges": cc_all["n_edges"],
            "n_components": cc_all["n_components"],
            "largest_size": cc_all["largest_size"],
            "hub_address": "100 Market Plaza",
            "hub_component": hub_comp,
            "hub_component_size": len(hub_comp),
            "hub_includes_mule_drop": "R8" in hub_comp,
            "hub_includes_innocents": all(x in hub_comp for x in ("R6", "R7", "R9")),
        },
        "splink_identity": {
            "n_golden_records": cc_ident["n_components"],
            "clusters": golden_records,
            "alex_cluster_size": alex_cluster["size"],
            "jordan_cluster_size": jordan_cluster["size"],
            "pairs_merged_that_exact_phone_device_missed": missed_by_exact,
            "n_pairs_exact_missed": len(missed_by_exact),
            "shared_device_not_merged": device_only,
        },
        "overmerge_address_as_identity": {
            "largest_size": cc_over["largest_size"],
            "jordan_component": over_comp,
            "n_innocents_pulled_into_jordan": len(innocents_in_over),
            "innocents_pulled": innocents_in_over,
        },
        "most_connected_suspect": {
            "person": most_person,
            "person_degree": int(suspect_degree[most_person]),
            "person_strength": float(suspect_strength[most_person]),
            "role": "mule",
            "account_hub": most_account,
            "account_hub_unique_degree": int(total_deg[most_account]),
            "jordan_in_neighbors": int(in_deg.get("ACC-JORDAN", 0)),
            "jordan_out_neighbors": int(out_deg.get("ACC-JORDAN", 0)),
            "jordan_in_txs": int(in_n.get("ACC-JORDAN", 0)),
            "jordan_out_txs": int(out_n.get("ACC-JORDAN", 0)),
            "quickcash_in_neighbors": int(in_deg.get("ACC-QUICKCASH", 0)),
            "quickcash_in_txs": int(in_n.get("ACC-QUICKCASH", 0)),
            "reason": (
                "After Splink golden-record collapse, Jordan Lee is the mule: "
                "fan-in from Alex's two accounts, fan-out cash-out to QuickCash, "
                "and a shared-device investigative edge to Alex. QuickCash is the "
                "highest-degree account (merchant hub) and is not a suspect."
            ),
        },
        "rapidfuzz_examples": rf_examples,
        "splink": {
            "ran": True,
            "backend": "DuckDB",
            "version": "5.0",
            "n_pairs": int(len(splink_pred)),
            "m_u_trained": False,
            "teaching_pairs": {
                "alex_typo": splink_pair("R1", "R2"),
                "alex_legal_name": splink_pair("R1", "R3"),
                "jordan_initial": splink_pair("R4", "R5"),
                "jordan_leigh": splink_pair("R4", "R8"),
                "shared_burner": splink_pair("R1", "R4"),
                "plaza_innocents": splink_pair("R6", "R7"),
            },
        },
        "component_size_by_rule": {
            "exact_phone_device_largest": cc_pd["largest_size"],
            "exact_plus_address_hub": len(hub_comp),
            "splink_alex": alex_cluster["size"],
            "splink_jordan": jordan_cluster["size"],
            "overmerge_jordan_plus_plaza": cc_over["largest_size"],
        },
    }

    # --- Assertions: the talk's two failure modes on a tiny board ---
    assert cc_pd["size_of"]["R2"] == 1, "R2 must be missed by exact phone/device"
    assert set(cc_pd["largest"]) == {"R1", "R3", "R4", "R5"}
    assert alex_cluster["size"] == 3
    assert jordan_cluster["size"] == 3
    assert any(p["left"] == "R1" and p["right"] == "R2" for p in missed_by_exact) or any(
        p["left"] == "R2" and p["right"] == "R1" for p in missed_by_exact
    )
    assert "R8" in jordan_cluster["records"]
    assert len(innocents_in_over) == 3
    assert most_person == "Jordan Lee"
    assert most_account == "ACC-QUICKCASH"
    # Unique counterparties vs txn counts: QuickCash has 5 in-neighbors, 6 inbound txs.
    assert int(in_deg["ACC-QUICKCASH"]) == 5
    assert int(in_n["ACC-QUICKCASH"]) == 6
    assert int(in_deg["ACC-JORDAN"]) == 2
    assert int(in_n["ACC-JORDAN"]) == 2
    assert int(out_n["ACC-JORDAN"]) == 2
    assert suspect_strength[most_person] >= 5
    r1r2 = next(r for r in rf_examples if r["a"] == "Alex Rivera" and r["b"] == "Alex Riviera")
    assert r1r2["token_set_ratio"] >= 85
    plaza = next(r for r in rf_examples if r["a"] == "Sam Okonkwo")
    assert plaza["token_set_ratio"] < 70

    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2))

    print("=== Level 1 toy (illustrative case file) ===")
    print(f"records={summary['n_records']} gold_people={summary['n_gold_people']} txs={summary['n_transactions']}")
    print(
        f"exact phone/device: {cc_pd['n_components']} CCs, largest {cc_pd['largest']} "
        f"(R2 isolated={summary['exact_phone_device']['r2_isolated']})"
    )
    print(
        f"exact + address hub: plaza component {hub_comp} "
        f"size={len(hub_comp)} (mule drop R8 mixed with 3 innocents)"
    )
    print(
        f"Splink identity: Alex cluster {alex_cluster['records']} / "
        f"Jordan cluster {jordan_cluster['records']}; "
        f"exact-missed pairs={len(missed_by_exact)}"
    )
    print(
        f"over-merge via plaza address: Jordan component size "
        f"{cc_over['largest_size']}, innocents pulled={innocents_in_over}"
    )
    print(
        f"most connected suspect={most_person} (degree {suspect_degree[most_person]}, "
        f"strength {suspect_strength[most_person]:.0f}); "
        f"account hub={most_account} in-neighbors {in_deg['ACC-QUICKCASH']} in-txs {in_n['ACC-QUICKCASH']}"
    )
    print(f"Splink DuckDB pairs={len(splink_pred)}; biscuits={BISCUITS}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
