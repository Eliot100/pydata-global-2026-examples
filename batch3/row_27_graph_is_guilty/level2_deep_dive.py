#!/usr/bin/env python3
"""Level 2 — PaySim account graph + Elliptic illicit clustering.

Talk: Ángel Álvarez Pascua, "The Graph Is Guilty" (PyData Global 2026).
Real data: Lopez-Rojas et al. PaySim (Kaggle dump) and the Elliptic Bitcoin
transaction graph. GraphFrames-style connected components via
scipy.sparse.csgraph (undirected). PaySim IDs are synthetic and almost unique,
so Splink entity resolution is not run on PaySim — that is stated in the JSON.

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
PAYSIM = Path("/workspace/pydata-hackathon/data/row27_paysim/paysim.csv")
ELLIPTIC = Path("/workspace/pydata-hackathon/data/row27_elliptic")
L1_JSON = ART / "level1_summary.json"

PAL = {
    "ink": "#1B242C",
    "muted": "#5B6B78",
    "grid": "#E3E8ED",
    "fill": "#F7F9FB",
    "exact": "#2F5D8A",
    "hub": "#C44B3C",
    "splink": "#2A9D8F",
    "over": "#9B5DE5",
    "flag": "#C44B3C",
    "paper": "#E09F3E",
    "fraud": "#2F5D8A",
    "cc": "#4C6A82",
    "cc_f": "#C44B3C",
    "ill": "#C44B3C",
    "lic": "#2A9D8F",
    "unk": "#8A99A8",
    "base": "#1B242C",
}


def py(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [py(v) for v in x]
    return x


def paysim_sql_stats(con: duckdb.DuckDBPyConnection) -> dict:
    s = con.execute(
        """
        SELECT
          COUNT(*) AS n,
          SUM(isFraud) AS n_fraud,
          SUM(isFlaggedFraud) AS n_flagged,
          SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 1 THEN 1 ELSE 0 END) AS n_flagged_tp,
          SUM(amount) AS amount_total,
          SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END) AS amount_fraud,
          SUM(CASE WHEN isFlaggedFraud = 1 THEN amount ELSE 0 END) AS amount_flagged,
          COUNT(DISTINCT nameOrig) AS n_orig,
          COUNT(DISTINCT nameDest) AS n_dest,
          SUM(CASE WHEN type IN ('TRANSFER', 'CASH_OUT') THEN 1 ELSE 0 END) AS n_tc,
          SUM(CASE WHEN isFraud = 1 AND type = 'TRANSFER' THEN 1 ELSE 0 END) AS n_fraud_transfer,
          SUM(CASE WHEN isFraud = 1 AND type = 'CASH_OUT' THEN 1 ELSE 0 END) AS n_fraud_cashout,
          SUM(CASE WHEN type = 'TRANSFER' AND amount > 200000 THEN 1 ELSE 0 END) AS n_xfer_gt200k,
          SUM(CASE WHEN type = 'TRANSFER' AND amount > 200000 AND isFraud = 1 THEN 1 ELSE 0 END)
            AS n_xfer_gt200k_fraud,
          SUM(CASE WHEN isFraud = 1 AND amount > 200000 THEN 1 ELSE 0 END) AS n_fraud_gt200k
        FROM paysim
        """
    ).fetchone()
    keys = [
        "n", "n_fraud", "n_flagged", "n_flagged_tp", "amount_total", "amount_fraud",
        "amount_flagged", "n_orig", "n_dest", "n_tc", "n_fraud_transfer",
        "n_fraud_cashout", "n_xfer_gt200k", "n_xfer_gt200k_fraud", "n_fraud_gt200k",
    ]
    out = {k: py(v) for k, v in zip(keys, s)}

    types = con.execute(
        """
        SELECT type, COUNT(*) AS n, SUM(isFraud) AS n_fraud, SUM(isFlaggedFraud) AS n_flagged
        FROM paysim GROUP BY 1 ORDER BY 2 DESC
        """
    ).fetchdf()
    out["by_type"] = [
        {"type": r.type, "n": int(r.n), "n_fraud": int(r.n_fraud), "n_flagged": int(r.n_flagged)}
        for r in types.itertuples()
    ]

    orig_reuse = con.execute(
        """
        SELECT COUNT(*) AS n_orig,
               SUM(CASE WHEN c > 1 THEN 1 ELSE 0 END) AS n_reused,
               MAX(c) AS max_c
        FROM (SELECT nameOrig, COUNT(*) AS c FROM paysim GROUP BY 1)
        """
    ).fetchone()
    dest_reuse = con.execute(
        """
        SELECT COUNT(*) AS n_dest,
               SUM(CASE WHEN c > 1 THEN 1 ELSE 0 END) AS n_reused,
               MAX(c) AS max_c
        FROM (SELECT nameDest, COUNT(*) AS c FROM paysim GROUP BY 1)
        """
    ).fetchone()
    out["orig_reuse"] = {"n": int(orig_reuse[0]), "n_reused": int(orig_reuse[1]), "max_c": int(orig_reuse[2])}
    out["dest_reuse"] = {"n": int(dest_reuse[0]), "n_reused": int(dest_reuse[1]), "max_c": int(dest_reuse[2])}

    overlap = con.execute(
        """
        SELECT COUNT(*) FROM (
          SELECT DISTINCT nameOrig AS id FROM paysim
          INTERSECT
          SELECT DISTINCT nameDest FROM paysim
        )
        """
    ).fetchone()[0]
    out["n_orig_also_dest"] = int(overlap)

    dest_prefix = con.execute(
        """
        SELECT substr(nameDest, 1, 1) AS p, COUNT(DISTINCT nameDest) AS n_ids, COUNT(*) AS n_tx,
               SUM(isFraud) AS n_fraud
        FROM paysim GROUP BY 1 ORDER BY 1
        """
    ).fetchdf()
    out["dest_prefix"] = [
        {"prefix": r.p, "n_ids": int(r.n_ids), "n_tx": int(r.n_tx), "n_fraud": int(r.n_fraud)}
        for r in dest_prefix.itertuples()
    ]

    # Labeled-fraud mule chain: TRANSFER dest == later CASH_OUT orig, same amount.
    chain = con.execute(
        """
        WITH t AS (
          SELECT step, amount, nameOrig, nameDest FROM paysim
          WHERE isFraud = 1 AND type = 'TRANSFER'
        ),
        c AS (
          SELECT step, amount, nameOrig, nameDest FROM paysim
          WHERE isFraud = 1 AND type = 'CASH_OUT'
        )
        SELECT COUNT(*) FROM t JOIN c
          ON t.nameDest = c.nameOrig AND abs(t.amount - c.amount) < 0.01
        """
    ).fetchone()[0]
    out["n_fraud_transfer_cashout_id_chain"] = int(chain)

    fraud_as_orig_dest = con.execute(
        """
        SELECT
          (SELECT COUNT(*) FROM
            (SELECT DISTINCT nameOrig FROM paysim WHERE isFraud = 1) fo
            JOIN (SELECT DISTINCT nameDest d FROM paysim) x ON fo.nameOrig = x.d) AS fraud_orig_as_dest,
          (SELECT COUNT(*) FROM
            (SELECT DISTINCT nameDest FROM paysim WHERE isFraud = 1) fd
            JOIN (SELECT DISTINCT nameOrig o FROM paysim) x ON fd.nameDest = x.o) AS fraud_dest_as_orig,
          (SELECT COUNT(DISTINCT nameOrig) FROM paysim WHERE isFraud = 1) AS n_fraud_orig,
          (SELECT COUNT(DISTINCT nameDest) FROM paysim WHERE isFraud = 1) AS n_fraud_dest
        """
    ).fetchone()
    out["fraud_orig_as_dest"] = int(fraud_as_orig_dest[0])
    out["fraud_dest_as_orig"] = int(fraud_as_orig_dest[1])
    out["n_fraud_orig"] = int(fraud_as_orig_dest[2])
    out["n_fraud_dest"] = int(fraud_as_orig_dest[3])

    mules = con.execute(
        """
        WITH inn AS (
          SELECT nameDest AS id, COUNT(*) AS in_n, SUM(isFraud) AS in_fraud
          FROM paysim WHERE type = 'TRANSFER' GROUP BY 1
        ),
        outt AS (
          SELECT nameOrig AS id, COUNT(*) AS out_n, SUM(isFraud) AS out_fraud
          FROM paysim WHERE type = 'CASH_OUT' GROUP BY 1
        )
        SELECT COUNT(*) AS n_mules,
               SUM(CASE WHEN in_fraud > 0 OR out_fraud > 0 THEN 1 ELSE 0 END) AS with_fraud,
               SUM(CASE WHEN in_fraud > 0 AND out_fraud > 0 THEN 1 ELSE 0 END) AS both_fraud,
               AVG(in_n) AS avg_in, AVG(out_n) AS avg_out
        FROM inn JOIN outt USING (id)
        """
    ).fetchone()
    out["mule_like"] = {
        "n": int(mules[0]),
        "n_with_any_fraud": int(mules[1]),
        "n_with_fraud_both_sides": int(mules[2]),
        "avg_in_transfer": float(mules[3]),
        "avg_out_cashout": float(mules[4]),
    }

    top_dest = con.execute(
        """
        SELECT nameDest, COUNT(*) AS c, SUM(isFraud) AS n_fraud
        FROM paysim GROUP BY 1 ORDER BY 2 DESC LIMIT 5
        """
    ).fetchdf()
    out["top_dest_by_degree"] = [
        {"nameDest": r.nameDest, "degree": int(r.c), "n_fraud": int(r.n_fraud)}
        for r in top_dest.itertuples()
    ]
    return out


def paysim_transfer_cashout_cc(con: duckdb.DuckDBPyConnection) -> dict:
    """Undirected connected components on TRANSFER + CASH_OUT (GraphFrames idea)."""
    df = con.execute(
        """
        SELECT nameOrig, nameDest, isFraud, type
        FROM paysim WHERE type IN ('TRANSFER', 'CASH_OUT')
        """
    ).fetchdf()
    n_edges = len(df)
    ids = pd.Index(pd.concat([df.nameOrig, df.nameDest], ignore_index=True).unique())
    src = ids.get_indexer(df.nameOrig)
    dst = ids.get_indexer(df.nameDest)
    n_nodes = len(ids)
    fraud_mask = df.isFraud.to_numpy() == 1
    A = coo_matrix(
        (np.ones(n_edges, dtype=np.uint8), (src, dst)),
        shape=(n_nodes, n_nodes),
    )
    n_cc, labels = connected_components(A, directed=False)
    _, cc_sizes = np.unique(labels, return_counts=True)
    size_of_label = cc_sizes  # index = component id because csgraph labels 0..n_cc-1
    assert len(size_of_label) == n_cc

    size_hist = np.bincount(cc_sizes)
    fraud_nodes = np.unique(np.concatenate([src[fraud_mask], dst[fraud_mask]]))
    fraud_cc = np.unique(labels[fraud_nodes])
    fraud_cc_sizes = size_of_label[fraud_cc]
    giant_id = int(np.argmax(cc_sizes))
    giant_size = int(cc_sizes[giant_id])
    src_in_giant = labels[src] == giant_id
    n_tx_giant = int(src_in_giant.sum())
    n_fraud_giant = int((src_in_giant & fraud_mask).sum())

    # How many fraud txs sit in CCs of each size.
    tx_cc_size = size_of_label[labels[src]]
    fraud_tx_cc_size = tx_cc_size[fraud_mask]

    return {
        "n_nodes": int(n_nodes),
        "n_edges": int(n_edges),
        "n_components": int(n_cc),
        "size_min": int(cc_sizes.min()),
        "size_median": int(np.median(cc_sizes)),
        "size_max": int(cc_sizes.max()),
        "n_cc_size_ge10": int((cc_sizes >= 10).sum()),
        "n_cc_size_ge50": int((cc_sizes >= 50).sum()),
        "giant_size": giant_size,
        "giant_frac_nodes": float(giant_size / n_nodes),
        "n_tx_in_giant": n_tx_giant,
        "n_fraud_tx_in_giant": n_fraud_giant,
        "n_fraud_touched_cc": int(len(fraud_cc)),
        "fraud_cc_size_min": int(fraud_cc_sizes.min()),
        "fraud_cc_size_max": int(fraud_cc_sizes.max()),
        "fraud_cc_size_mean": float(fraud_cc_sizes.mean()),
        "n_fraud_cc_size_ge10": int((fraud_cc_sizes >= 10).sum()),
        "n_fraud_tx_in_cc_size_ge10": int((fraud_tx_cc_size >= 10).sum()),
        "n_fraud_tx": int(fraud_mask.sum()),
        "size_hist": {str(i): int(c) for i, c in enumerate(size_hist) if c > 0},
        "fraud_tx_cc_size_hist": {
            str(i): int(c) for i, c in enumerate(np.bincount(fraud_tx_cc_size)) if c > 0
        },
        "max_fraud_nodes_in_one_cc": int(np.bincount(labels[fraud_nodes]).max()),
    }


def elliptic_graph() -> dict:
    cls = pd.read_csv(ELLIPTIC / "elliptic_txs_classes.csv")
    edg = pd.read_csv(ELLIPTIC / "elliptic_txs_edgelist.csv")
    assert list(cls.columns) == ["txId", "class"]
    assert list(edg.columns) == ["txId1", "txId2"]
    n = len(cls)
    ids = pd.Index(cls.txId)
    src = ids.get_indexer(edg.txId1)
    dst = ids.get_indexer(edg.txId2)
    assert (src >= 0).all() and (dst >= 0).all()
    cl = cls["class"].to_numpy()
    illicit = cl == "1"
    licit = cl == "2"
    unk = cl == "unknown"
    n_illicit = int(illicit.sum())
    n_licit = int(licit.sum())
    n_unk = int(unk.sum())
    labeled = n_illicit + n_licit
    labeled_rate = n_illicit / labeled

    A_dir = coo_matrix(
        (np.ones(len(edg), dtype=np.uint8), (src, dst)), shape=(n, n)
    )
    n_cc, labels = connected_components(A_dir, directed=False)
    _, cc_sizes = np.unique(labels, return_counts=True)

    d = pd.DataFrame(
        {
            "cc": labels,
            "illicit": illicit.astype(np.int32),
            "licit": licit.astype(np.int32),
            "unk": unk.astype(np.int32),
        }
    )
    g = d.groupby("cc", sort=False).sum()
    g["n"] = g.illicit + g.licit + g.unk
    g["labeled"] = g.illicit + g.licit
    g["ill_rate_all"] = g.illicit / g.n
    g["ill_rate_labeled"] = np.where(g.labeled > 0, g.illicit / g.labeled, np.nan)
    g = g.sort_values("illicit", ascending=False)
    top = g.head(8)
    top_rows = [
        {
            "cc": int(idx),
            "n": int(r.n),
            "illicit": int(r.illicit),
            "licit": int(r.licit),
            "unk": int(r.unk),
            "ill_rate_labeled": float(r.ill_rate_labeled),
        }
        for idx, r in top.iterrows()
    ]
    giant = g.loc[g.n.idxmax()]
    top5_share = float(g.illicit.iloc[:5].sum() / n_illicit)

    # Undirected adj for homophily (max 1).
    A = coo_matrix(
        (
            np.ones(len(edg) * 2, dtype=np.uint8),
            (np.concatenate([src, dst]), np.concatenate([dst, src])),
        ),
        shape=(n, n),
    ).tocsr()
    A.data = np.minimum(A.data, 1)
    nbr_ill = np.asarray(A.dot(illicit.astype(np.float64))).ravel()
    deg = np.asarray(A.sum(axis=1)).ravel()
    def mean_nbr(mask: np.ndarray) -> float:
        m = mask & (deg > 0)
        return float((nbr_ill[m] / deg[m]).mean()) if m.any() else float("nan")

    ill_ill_edges = int((illicit[src] & illicit[dst]).sum())
    ill_idx = np.where(illicit)[0]
    sub_mask = illicit[src] & illicit[dst]
    n_ill_cc = n_ill_ge2 = max_ill_cc = n_in_ge2 = 0
    if sub_mask.sum() > 0:
        idmap = np.full(n, -1, dtype=np.int32)
        idmap[ill_idx] = np.arange(len(ill_idx))
        Ai = coo_matrix(
            (
                np.ones(int(sub_mask.sum()), dtype=np.uint8),
                (idmap[src[sub_mask]], idmap[dst[sub_mask]]),
            ),
            shape=(len(ill_idx), len(ill_idx)),
        )
        n_ill_cc, lab = connected_components(Ai, directed=False)
        _, cnt = np.unique(lab, return_counts=True)
        n_ill_ge2 = int((cnt >= 2).sum())
        max_ill_cc = int(cnt.max())
        n_in_ge2 = int(cnt[cnt >= 2].sum())

    wcc_points = [
        {
            "n": int(r.n),
            "illicit": int(r.illicit),
            "licit": int(r.licit),
            "unk": int(r.unk),
            "ill_rate_labeled": float(r.ill_rate_labeled) if r.labeled else None,
        }
        for _, r in g.iterrows()
    ]

    return {
        "n_nodes": int(n),
        "n_edges": int(len(edg)),
        "n_illicit": n_illicit,
        "n_licit": n_licit,
        "n_unknown": n_unk,
        "labeled_illicit_rate": float(labeled_rate),
        "n_wcc": int(n_cc),
        "wcc_size_min": int(cc_sizes.min()),
        "wcc_size_max": int(cc_sizes.max()),
        "wcc_size_median": int(np.median(cc_sizes)),
        "giant_n": int(giant.n),
        "giant_illicit": int(giant.illicit),
        "giant_licit": int(giant.licit),
        "giant_unk": int(giant.unk),
        "giant_ill_rate_labeled": float(giant.ill_rate_labeled),
        "n_wcc_with_illicit": int((g.illicit > 0).sum()),
        "top5_illicit_share": top5_share,
        "top_wcc_by_illicit": top_rows,
        "mean_degree_illicit": float(deg[illicit].mean()),
        "mean_degree_licit": float(deg[licit].mean()),
        "mean_degree_unknown": float(deg[unk].mean()),
        "mean_nbr_illicit_frac_illicit": mean_nbr(illicit),
        "mean_nbr_illicit_frac_licit": mean_nbr(licit),
        "mean_nbr_illicit_frac_unknown": mean_nbr(unk),
        "mean_nbr_illicit_frac_all": mean_nbr(np.ones(n, dtype=bool)),
        "n_illicit_with_illicit_neighbor": int(((nbr_ill >= 1) & illicit).sum()),
        "illicit_illicit_edges": ill_ill_edges,
        "illicit_subgraph_n_cc": int(n_ill_cc),
        "illicit_subgraph_n_cc_size_ge2": n_ill_ge2,
        "illicit_subgraph_size_max": max_ill_cc,
        "n_illicit_in_cc_size_ge2": n_in_ge2,
        "frac_illicit_in_cc_size_ge2": float(n_in_ge2 / n_illicit),
        "wcc_points": wcc_points,
        "timestep_note": (
            "49 weakly connected components, matching Elliptic's published 49 "
            "time steps. The cached dump has no timestep column, so a 1-1 mapping "
            "is inferred from the CC count, not proven."
        ),
    }


def detectors(ps: dict, cc: dict) -> dict:
    n_fraud = ps["n_fraud"]
    flagged = ps["n_flagged"]
    flagged_tp = ps["n_flagged_tp"]
    paper_tp = ps["n_xfer_gt200k_fraud"]
    paper_n = ps["n_xfer_gt200k"]
    cc_tp = n_fraud - cc["n_fraud_tx_in_cc_size_ge10"]  # fraud in small CCs is almost all
    # Detector "flag the giant / large CC": catches fraud in CC size >= 10.
    large_cc_tp = cc["n_fraud_tx_in_cc_size_ge10"]
    return {
        "isFlaggedFraud": {
            "n_flags": flagged,
            "tp": flagged_tp,
            "recall": flagged_tp / n_fraud,
            "precision": flagged_tp / flagged if flagged else 0.0,
        },
        "paper_transfer_gt_200000": {
            "n_flags": paper_n,
            "tp": paper_tp,
            "fp": paper_n - paper_tp,
            "recall": paper_tp / n_fraud,
            "precision": paper_tp / paper_n if paper_n else 0.0,
            "note": (
                "Lopez-Rojas paper describes isFlaggedFraud as attempts to transfer "
                "more than 200000. The column in this dump flags only 16 rows; the "
                "literal amount rule on TRANSFER flags 409110 rows."
            ),
        },
        "graphframes_cc_size_ge10": {
            "tp": large_cc_tp,
            "recall": large_cc_tp / n_fraud,
            "note": "Fraud txs whose undirected TRANSFER/CASH_OUT component has size >= 10.",
        },
        "n_fraud": n_fraud,
        "flagged_amount_share_of_fraud_amount": ps["amount_flagged"] / ps["amount_fraud"],
        "fraud_amount_share_of_total": ps["amount_fraud"] / ps["amount_total"],
    }


def make_chart(l1: dict, ps: dict, cc: dict, ell: dict, det: dict, out_path: Path) -> None:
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
    fig = plt.figure(figsize=(16.4, 13.4), dpi=160)
    gs = fig.add_gridspec(
        2, 2, left=0.07, right=0.97, top=0.90, bottom=0.08, wspace=0.34, hspace=0.42
    )
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])
    fig.suptitle(
        "The graph is guilty when identities reuse (toy, Elliptic) and silent when they do not (PaySim)",
        fontsize=13,
        fontweight="bold",
        color=PAL["ink"],
        y=0.975,
    )

    def skip0(vals):
        return [f"{int(v)}" if v else "" for v in vals]

    # ----- A: toy linking rules -----
    rules = [
        "Exact\nphone+device",
        "Exact +\nplaza address",
        "Splink\nidentity (max)",
        "Identity +\naddress hub",
    ]
    largest = [
        l1["exact_phone_device"]["largest_size"],
        l1["exact_including_address"]["hub_component_size"],
        max(
            l1["splink_identity"]["alex_cluster_size"],
            l1["splink_identity"]["jordan_cluster_size"],
        ),
        l1["overmerge_address_as_identity"]["largest_size"],
    ]
    innocents = [
        0,
        3,
        0,
        l1["overmerge_address_as_identity"]["n_innocents_pulled_into_jordan"],
    ]
    x = np.arange(len(rules))
    w = 0.36
    b1 = axA.bar(x - w / 2, largest, w, label="Largest component", color=PAL["exact"], zorder=3)
    b2 = axA.bar(x + w / 2, innocents, w, label="Innocents swept in", color=PAL["hub"], zorder=3)
    axA.bar_label(b1, padding=3, fontsize=9)
    axA.bar_label(b2, labels=skip0(innocents), padding=3, fontsize=9)
    axA.set_xticks(x)
    axA.set_xticklabels(rules, fontsize=9)
    axA.set_ylabel("Records")
    axA.set_ylim(0, max(largest) + 1.8)
    axA.set_title(
        "A. Toy case file (illustrative, 9 records) — mule is Jordan Lee\n"
        "Exact match isolates typo R2; Splink merges Alex and Jordan; plaza over-merges 3 innocents",
        loc="left",
    )
    axA.legend(
        loc="upper left",
        frameon=True,
        fancybox=False,
        edgecolor="#CCCCCC",
        fontsize=9,
    )

    # ----- B: PaySim detectors -----
    names = ["isFlaggedFraud\ncolumn", "TRANSFER\n> 200k USD", "CC size >= 10\n(GraphFrames)"]
    rec = np.array(
        [
            det["isFlaggedFraud"]["recall"] * 100,
            det["paper_transfer_gt_200000"]["recall"] * 100,
            det["graphframes_cc_size_ge10"]["recall"] * 100,
        ]
    )
    prec = np.array(
        [
            det["isFlaggedFraud"]["precision"] * 100,
            det["paper_transfer_gt_200000"]["precision"] * 100,
            0.0,
        ]
    )
    xb = np.arange(len(names))
    b3 = axB.bar(xb - w / 2, rec, w, label="Recall (% of 8,213 fraud)", color=PAL["fraud"], zorder=3)
    b4 = axB.bar(xb + w / 2, prec, w, label="Precision (% of flags)", color=PAL["paper"], zorder=3)
    b4.patches[2].set_facecolor("#D0D5DA")
    b4.patches[2].set_hatch("//")
    b4.patches[2].set_edgecolor("#8A99A8")
    # Tiny recall bar: place the label above the neighboring precision bar.
    axB.text(
        xb[0] - w / 2,
        8,
        f"{rec[0]:.2f}%\n({det['isFlaggedFraud']['tp']:,})",
        ha="center",
        va="bottom",
        fontsize=8,
        color=PAL["fraud"],
        fontweight="bold",
    )
    axB.text(
        xb[1] - w / 2,
        rec[1] + 2,
        f"{rec[1]:.1f}%\n({det['paper_transfer_gt_200000']['tp']:,})",
        ha="center",
        va="bottom",
        fontsize=8,
        color=PAL["ink"],
    )
    axB.text(
        xb[2] - w / 2,
        rec[2] + 2,
        f"{rec[2]:.1f}%\n({det['graphframes_cc_size_ge10']['tp']:,})",
        ha="center",
        va="bottom",
        fontsize=8,
        color=PAL["ink"],
    )
    axB.text(xb[0] + w / 2, prec[0] + 2, f"{prec[0]:.0f}%", ha="center", va="bottom", fontsize=9)
    axB.text(
        xb[1] + w / 2,
        8,
        f"{prec[1]:.2f}%",
        ha="center",
        va="bottom",
        fontsize=8,
        color=PAL["paper"],
        fontweight="bold",
    )
    axB.text(xb[2] + w / 2, 4, "n/a", ha="center", va="bottom", fontsize=8, color=PAL["muted"])
    axB.set_xticks(xb)
    axB.set_xticklabels(names, fontsize=9)
    axB.set_ylabel("Percent")
    axB.set_ylim(0, 118)
    axB.set_title(
        "B. PaySim 6,362,620 txs: naive flags vs GraphFrames CCs\n"
        f"isFlaggedFraud = {det['isFlaggedFraud']['tp']} txs  ·  "
        f"TRANSFER > 200k flags {det['paper_transfer_gt_200000']['n_flags']:,} "
        f"(FP {det['paper_transfer_gt_200000']['fp']:,})",
        loc="left",
    )
    axB.legend(loc="upper right", frameon=True, fancybox=False, edgecolor="#CCCCCC")

    # ----- C: PaySim CC size histogram -----
    hist = {int(k): v for k, v in cc["size_hist"].items()}
    sizes = np.array(sorted(hist))
    counts = np.array([hist[s] for s in sizes], dtype=float)
    axC.bar(sizes, counts, color=PAL["cc"], width=0.9, zorder=3, label="All TRANSFER/CASH_OUT CCs")
    fh = {int(k): v for k, v in cc["fraud_tx_cc_size_hist"].items()}
    fsizes = np.array(sorted(fh))
    fcounts = np.array([fh[s] for s in fsizes], dtype=float)
    axC2 = axC.twinx()
    axC2.plot(
        fsizes,
        fcounts,
        color=PAL["cc_f"],
        marker="o",
        markersize=4.5,
        lw=1.7,
        zorder=4,
        label="Fraud txs in CCs of this size",
    )
    axC2.set_ylabel("Fraud transactions (log)", color=PAL["cc_f"])
    axC2.tick_params(axis="y", labelcolor=PAL["cc_f"])
    axC2.set_yscale("log")
    axC2.grid(False)
    axC.set_yscale("log")
    axC.set_xlabel("Connected-component size (accounts)")
    axC.set_ylabel("Number of components (log)")
    axC.axvline(cc["giant_size"], color=PAL["muted"], ls="--", lw=1.0, zorder=2)
    axC.text(
        63,
        40,
        f"largest CC = {cc['giant_size']}\n0 fraud txs",
        ha="left",
        va="bottom",
        fontsize=9,
        color=PAL["muted"],
    )
    axC.set_title(
        "C. PaySim TRANSFER+CASH_OUT graph: 3.28M nodes, 507k CCs, no giant\n"
        f"Fraud-CC size max {cc['fraud_cc_size_max']}  ·  mule ID chain = "
        f"{ps['n_fraud_transfer_cashout_id_chain']}  ·  "
        f"{ps['mule_like']['n']} mule-like accounts (both-sides fraud "
        f"{ps['mule_like']['n_with_fraud_both_sides']})",
        loc="left",
    )
    h1 = Patch(facecolor=PAL["cc"], label="All CCs")
    h2 = Line2D([0], [0], color=PAL["cc_f"], marker="o", lw=1.7, label="Fraud txs by CC size")
    axC.legend(
        handles=[h1, h2],
        loc="upper right",
        frameon=True,
        fancybox=False,
        edgecolor="#CCCCCC",
    )
    axC.set_xlim(-1, cc["giant_size"] + 5)
    axC2.set_ylim(0.8, max(fcounts) * 2.2)

    # ----- D: Elliptic WCC illicit rate vs size -----
    pts = ell["wcc_points"]
    xs = np.array([p["n"] for p in pts], dtype=float)
    ys = np.array(
        [p["ill_rate_labeled"] if p["ill_rate_labeled"] is not None else 0.0 for p in pts],
        dtype=float,
    )
    ill = np.array([p["illicit"] for p in pts], dtype=float)
    sizes_pt = np.clip(np.sqrt(ill) * 8.0, 18, 160)
    axD.scatter(
        xs,
        ys * 100,
        s=sizes_pt,
        c=PAL["ill"],
        alpha=0.75,
        edgecolors="white",
        linewidths=0.6,
        zorder=4,
        label="WCC (area ~ illicit count)",
    )
    axD.axhline(
        ell["labeled_illicit_rate"] * 100,
        color=PAL["base"],
        ls="--",
        lw=1.1,
        zorder=2,
        label=f"Labeled base rate {ell['labeled_illicit_rate']*100:.1f}%",
    )
    giant_x, giant_y = ell["giant_n"], ell["giant_ill_rate_labeled"] * 100
    axD.annotate(
        f"largest WCC\n{ell['giant_n']:,} nodes, {ell['giant_illicit']} illicit",
        xy=(giant_x, giant_y),
        xytext=(-90, 36),
        textcoords="offset points",
        fontsize=9,
        color=PAL["muted"],
        arrowprops=dict(arrowstyle="-", color=PAL["muted"], lw=0.7),
        ha="left",
    )
    rich = max(ell["top_wcc_by_illicit"], key=lambda r: r["ill_rate_labeled"])
    axD.annotate(
        f"high-illicit WCC\n{rich['illicit']} illicit, "
        f"{rich['ill_rate_labeled']*100:.0f}% of labeled",
        xy=(rich["n"], rich["ill_rate_labeled"] * 100),
        xytext=(-130, -28),
        textcoords="offset points",
        fontsize=9,
        color=PAL["ill"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=PAL["ill"], lw=0.7),
        ha="left",
    )
    axD.set_xlabel("Weakly connected component size (transactions)")
    axD.set_ylabel("Labeled illicit rate (%)")
    axD.set_title(
        "D. Elliptic Bitcoin graph: illicit concentrates in some of 49 WCCs\n"
        f"Neighbor illicit rate {ell['mean_nbr_illicit_frac_illicit']*100:.1f}% (illicit) vs "
        f"{ell['mean_nbr_illicit_frac_licit']*100:.1f}% (licit) vs "
        f"{ell['mean_nbr_illicit_frac_all']*100:.1f}% (all)",
        loc="left",
    )
    axD.legend(
        loc="upper left",
        frameon=True,
        fancybox=False,
        edgecolor="#CCCCCC",
        fontsize=9,
    )
    axD.set_ylim(-2, max(ys) * 100 * 1.18)
    axD.set_xlim(800, 8600)

    fig.text(
        0.50,
        0.012,
        "PaySim: Lopez-Rojas et al. mobile-money simulation (6,362,620 txs).  "
        "Elliptic: public Bitcoin graph (203,769 nodes, class 1 = illicit).  "
        "Toy panel is illustrative.  Spark GraphFrames/Splink were not run "
        "(talk emulated them; scipy CCs + Splink DuckDB on the toy).",
        fontsize=9,
        color=PAL["muted"],
        ha="center",
        va="bottom",
    )
    fig.savefig(out_path, dpi=160, bbox_inches="tight", pad_inches=0.30, facecolor="white")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    assert PAYSIM.is_file(), PAYSIM
    assert (ELLIPTIC / "elliptic_txs_classes.csv").is_file()
    assert L1_JSON.is_file(), "Run level1_toy.py first"

    con = duckdb.connect()
    con.execute("SET threads=3")
    con.execute(f"CREATE TABLE paysim AS SELECT * FROM read_csv_auto('{PAYSIM.as_posix()}')")
    t_load = time.perf_counter() - t0

    ps = paysim_sql_stats(con)
    t_sql = time.perf_counter() - t0
    cc = paysim_transfer_cashout_cc(con)
    t_cc = time.perf_counter() - t0
    ell = elliptic_graph()
    t_ell = time.perf_counter() - t0
    det = detectors(ps, cc)

    # ----- Assertions on real data -----
    assert ps["n"] == 6_362_620
    assert ps["n_fraud"] == 8213
    assert ps["n_flagged"] == 16
    assert ps["n_flagged_tp"] == 16
    assert ps["n_fraud_transfer"] + ps["n_fraud_cashout"] == 8213
    assert ps["n_fraud_transfer_cashout_id_chain"] == 0
    assert ps["orig_reuse"]["n"] == ps["n_orig"]
    assert cc["n_edges"] == ps["n_tc"]
    assert cc["n_fraud_tx"] == 8213
    assert cc["n_fraud_tx_in_giant"] == 0
    assert ell["n_nodes"] == 203_769
    assert ell["n_illicit"] == 4545
    assert ell["n_licit"] == 42019
    assert ell["n_wcc"] == 49
    assert ell["mean_nbr_illicit_frac_illicit"] > 5 * ell["mean_nbr_illicit_frac_all"]
    assert det["isFlaggedFraud"]["recall"] < 0.01
    assert det["paper_transfer_gt_200000"]["precision"] < 0.02

    l1 = json.loads(L1_JSON.read_text())
    metrics = {
        "dataset_paysim": {
            "path": str(PAYSIM),
            "citation": "Lopez-Rojas, Elmir, Axelsson — PaySim (2016); Kaggle dump",
            **ps,
        },
        "paysim_connected_components": cc,
        "paysim_detectors": det,
        "paysim_splink": {
            "ran": False,
            "reason": (
                "PaySim nameOrig/nameDest are synthetic unique IDs, not people. "
                f"{ps['n_orig']:,} unique origs in {ps['n']:,} txs "
                f"({ps['orig_reuse']['n_reused']:,} origs reused). "
                "Fraud origs never appear as dests; labeled TRANSFER dest never equals "
                "CASH_OUT orig. There is no duplicate-identity table for Splink to resolve."
            ),
        },
        "dataset_elliptic": {
            "path": str(ELLIPTIC),
            "citation": "Elliptic Bitcoin dataset (kaggle/elliptic); class 1=illicit, 2=licit, unknown",
            **{k: v for k, v in ell.items() if k != "wcc_points"},
            "n_wcc_points": len(ell["wcc_points"]),
        },
        "timings_s": {
            "load_paysim": round(t_load, 3),
            "sql": round(t_sql, 3),
            "paysim_cc": round(t_cc, 3),
            "elliptic": round(t_ell, 3),
        },
        "chart": "artifacts/row27_graph_is_guilty.png",
    }
    # Keep WCC points only in a slim form for the chart; metrics JSON stores top rows.
    out_json = ART / "level2_metrics.json"
    out_json.write_text(json.dumps(py(metrics), indent=2))

    chart_path = ART / "row27_graph_is_guilty.png"
    make_chart(l1, ps, cc, ell, det, chart_path)
    t_all = time.perf_counter() - t0
    metrics["timings_s"]["total"] = round(t_all, 3)
    out_json.write_text(json.dumps(py(metrics), indent=2))

    print("=== Level 2 deep dive (PaySim + Elliptic) ===")
    print(
        f"PaySim n={ps['n']:,} fraud={ps['n_fraud']:,} flagged={ps['n_flagged']:,} "
        f"origs={ps['n_orig']:,} dests={ps['n_dest']:,}"
    )
    print(
        f"detectors: isFlaggedFraud recall={det['isFlaggedFraud']['recall']:.4f} "
        f"prec={det['isFlaggedFraud']['precision']:.3f}; "
        f"TRANSFER>200k recall={det['paper_transfer_gt_200000']['recall']:.3f} "
        f"prec={det['paper_transfer_gt_200000']['precision']:.4f} "
        f"flags={det['paper_transfer_gt_200000']['n_flags']:,}; "
        f"CC>=10 recall={det['graphframes_cc_size_ge10']['recall']:.4f}"
    )
    print(
        f"PaySim TC graph: nodes={cc['n_nodes']:,} edges={cc['n_edges']:,} CCs={cc['n_components']:,} "
        f"max={cc['size_max']} fraud-CC-max={cc['fraud_cc_size_max']} "
        f"fraud-in-giant={cc['n_fraud_tx_in_giant']} mule-chain={ps['n_fraud_transfer_cashout_id_chain']}"
    )
    print(
        f"Elliptic: nodes={ell['n_nodes']:,} edges={ell['n_edges']:,} WCC={ell['n_wcc']} "
        f"illicit={ell['n_illicit']:,} nbr-illicit {ell['mean_nbr_illicit_frac_illicit']:.3f} vs "
        f"licit {ell['mean_nbr_illicit_frac_licit']:.3f}; "
        f"illicit-subgraph clustered {ell['n_illicit_in_cc_size_ge2']}/{ell['n_illicit']}"
    )
    print(f"wrote {out_json} and {chart_path} in {t_all:.1f}s")


if __name__ == "__main__":
    main()
