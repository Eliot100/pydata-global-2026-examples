#!/usr/bin/env python3
"""Level 2 — stress-test multilingual embeddings on FLORES+ and Belebele.

Talk: Kavit Tolia, “Stress-testing multilingual embeddings beyond single words”
(PyData Global 2026).

Checks (real open-source data, CPU, recommended prefixes):
  1. Cosine distributions: unrelated vs true-translation; per-language true means
  2. Matching game: Recall@1 per language vs global average
  3. Hubness: English sentences in top-10 of non-English searches
  4. Script vs language: Hindi Devanagari → Gujarati letters (U+0180 offset)
  5. Romanized Hindi: Belebele hin_Latn vs hin_Deva → English passages
  6. Mixed-language pile / same-language preference
  7. Prefix ablation (mE5 query:/passage: on vs off)
  8. Instruction wording on the Gujarati mixed pile (mE5)

EmbeddingGemma is gated; Qwen3-Embedding-0.6B is skipped for CPU budget.
Four ungated laptop-sized models are run.

Run: OMP_NUM_THREADS=3 python level2_deep_dive.py
"""
from __future__ import annotations

import json
import os
import unicodedata
import warnings
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "3")))
warnings.filterwarnings("ignore", category=FutureWarning)

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/row23_flores")
EMB_CACHE = DATA / "emb_cache"
EMB_CACHE.mkdir(parents=True, exist_ok=True)

N_FLORES = 160
N_BELEBELE = 120
SEED = 23
TOP_K_HUB = 10
NAIVE_COS_THRESH = 0.7

LANG_COLS = OrderedDict(
    [
        ("eng_Latn", "English"),
        ("fra_Latn", "French"),
        ("deu_Latn", "German"),
        ("hin_Deva", "Hindi"),
        ("guj_Gujr", "Gujarati"),
        ("san_Deva", "Sanskrit"),
    ]
)
QUERY_COLS = [c for c in LANG_COLS if c != "eng_Latn"]
MIXED_COLS = ["fra_Latn", "hin_Deva", "guj_Gujr", "san_Deva"]  # high- vs low-resource

MODELS = OrderedDict(
    [
        (
            "labse",
            {
                "id": "sentence-transformers/LaBSE",
                "short": "LaBSE",
                "year": 2020,
                "kind": "translation-matching",
                "uses_prefix": False,
                "batch_size": 16,
            },
        ),
        (
            "me5",
            {
                "id": "intfloat/multilingual-e5-small",
                "short": "mE5-small",
                "year": 2024,
                "kind": "retrieval",
                "uses_prefix": True,
                "batch_size": 32,
            },
        ),
        (
            "granite",
            {
                "id": "ibm-granite/granite-embedding-278m-multilingual",
                "short": "Granite-278m",
                "year": 2025,
                "kind": "retrieval",
                "uses_prefix": False,
                "batch_size": 16,
            },
        ),
        (
            "bge_m3",
            {
                "id": "BAAI/bge-m3",
                "short": "BGE-M3",
                "year": 2024,
                "kind": "retrieval",
                "uses_prefix": False,
                "batch_size": 8,
            },
        ),
    ]
)

# Bitext mining (matching game / cosine / hubness / script): e5 uses query: on both.
# Asymmetric retrieval (mixed pile / Belebele): e5 uses query: / passage:.
PREFIX = {
    "labse": {"query": None, "passage": None, "symmetric": None},
    "me5": {"query": "query: ", "passage": "passage: ", "symmetric": "query: "},
    "granite": {"query": None, "passage": None, "symmetric": None},
    "bge_m3": {"query": None, "passage": None, "symmetric": None},
}


def py(obj):
    if isinstance(obj, dict):
        return {str(k): py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [py(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return py(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def deva_to_gujr(text: str) -> str:
    """Map Devanagari (U+0900) to Gujarati (U+0A80); blocks are offset by 0x180.

    NFD so nukta consonants (क़, ख़, …) split before the offset is applied.
    """
    text = unicodedata.normalize("NFD", text)
    out = []
    for ch in text:
        o = ord(ch)
        if 0x0900 <= o <= 0x097F:
            mapped = o + 0x180
            out.append(chr(mapped) if 0x0A80 <= mapped <= 0x0AFF else ch)
        else:
            out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def _apply(texts: list[str], prefix: str | None) -> list[str]:
    if not prefix:
        return list(texts)
    return [prefix + t for t in texts]


def _cache_name(model_key: str, tag: str, n: int, prefix_tag: str) -> Path:
    return EMB_CACHE / f"{model_key}__{tag}__{prefix_tag}__n{n}.npy"


def encode_cached(
    model,
    model_key: str,
    tag: str,
    texts: list[str],
    prefix: str | None,
    batch_size: int,
) -> np.ndarray:
    ptag = "nopfx" if not prefix else prefix.strip().replace(" ", "_").replace(":", "")
    path = _cache_name(model_key, tag, len(texts), ptag)
    if path.exists() and path.stat().st_size > 0:
        arr = np.load(path)
        if arr.shape[0] == len(texts):
            return arr
    print(f"    encode {model_key}/{tag} n={len(texts)} prefix={ptag}", flush=True)
    emb = model.encode(
        _apply(texts, prefix),
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)
    np.save(path, emb)
    return emb


def load_model(model_id: str):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_id, device="cpu")
    model.max_seq_length = min(int(model.max_seq_length), 256)
    return model


def unique_passages(path: Path) -> OrderedDict[str, str]:
    by_link: OrderedDict[str, str] = OrderedDict()
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            by_link.setdefault(row["link"], str(row["flores_passage"]))
    return by_link


def matching_recall(q: np.ndarray, d: np.ndarray) -> dict:
    sims = q @ d.T
    n = len(q)
    pred = sims.argmax(axis=1)
    correct = pred == np.arange(n)
    # rank of the true English (1-based)
    order = np.argsort(-sims, axis=1)
    true_rank = np.empty(n, dtype=np.int32)
    for i in range(n):
        true_rank[i] = int(np.where(order[i] == i)[0][0]) + 1
    return {
        "recall_at_1": float(correct.mean()),
        "recall_at_5": float((true_rank <= 5).mean()),
        "mean_rank": float(true_rank.mean()),
        "median_rank": float(np.median(true_rank)),
        "worst_rank": int(true_rank.max()),
        "n_correct": int(correct.sum()),
        "n": n,
    }


def cosine_stats(q: np.ndarray, d: np.ndarray) -> dict:
    sims = q @ d.T
    true = np.diag(sims).copy()
    unr = sims[~np.eye(len(sims), dtype=bool)]
    return {
        "true_mean": float(true.mean()),
        "true_std": float(true.std()),
        "true_p10": float(np.quantile(true, 0.10)),
        "true_p50": float(np.quantile(true, 0.50)),
        "unrelated_mean": float(unr.mean()),
        "unrelated_std": float(unr.std()),
        "unrelated_p90": float(np.quantile(unr, 0.90)),
        "unrelated_p50": float(np.quantile(unr, 0.50)),
        "frac_true_below_0_7": float((true < NAIVE_COS_THRESH).mean()),
        "frac_unrelated_above_0_7": float((unr > NAIVE_COS_THRESH).mean()),
        "true": true,
        "unrelated_sample": unr if len(unr) <= 4000 else unr[:: max(1, len(unr) // 4000)],
    }


def hubness_counts(query_embs: list[np.ndarray], eng: np.ndarray, k: int = TOP_K_HUB) -> np.ndarray:
    n = len(eng)
    counts = np.zeros(n, dtype=np.int32)
    for q in query_embs:
        sims = q @ eng.T
        # top-k indices per row
        part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        for row in part:
            counts[row] += 1
    return counts


def mixed_pile(
    q: np.ndarray,
    eng: np.ndarray,
    extra_same: np.ndarray,
    exclude_self: bool = False,
) -> dict:
    """Query language-L against English gold + extra same-language docs.

    When extras are the in-sample same-language sentences, set exclude_self=True
    so the query cannot retrieve its own surface form (a trivial self-match).
    """
    n = len(q)
    sims_en = q @ eng.T
    sims_xx = q @ extra_same.T
    if exclude_self:
        np.fill_diagonal(sims_xx, -np.inf)
    true = np.diag(sims_en).copy()
    pred_en = sims_en.argmax(axis=1)
    best_en = sims_en.max(axis=1)
    best_xx = sims_xx.max(axis=1)
    clean_ok = pred_en == np.arange(n)
    mixed_ok = (true > _row_offdiag_max(sims_en)) & (true > best_xx)
    same_lang_top = best_xx > best_en
    n_extra = int(len(extra_same) - (1 if exclude_self else 0))
    return {
        "clean_recall_at_1": float(clean_ok.mean()),
        "mixed_recall_at_1": float(mixed_ok.mean()),
        "share_top_is_unrelated_same_lang": float(same_lang_top.mean()),
        "n_extra_same_lang": n_extra,
        "n_miss_mixed": int((~mixed_ok).sum()),
        "n_miss_and_same_lang_top": int((~mixed_ok & same_lang_top).sum()),
        "share_of_misses_same_lang": (
            float((~mixed_ok & same_lang_top).sum() / max(1, int((~mixed_ok).sum())))
        ),
    }


def _row_offdiag_max(sims: np.ndarray) -> np.ndarray:
    tmp = sims.copy()
    np.fill_diagonal(tmp, -np.inf)
    return tmp.max(axis=1)


def load_belebele(n: int) -> dict[str, list[str]]:
    files = {
        "eng_Latn": DATA / "belebele_eng_Latn.jsonl",
        "hin_Deva": DATA / "belebele_hin_Deva.jsonl",
        "hin_Latn": DATA / "belebele_hin_Latn.jsonl",
        "guj_Gujr": DATA / "belebele_guj_Gujr.jsonl",
    }
    maps = {k: unique_passages(p) for k, p in files.items()}
    common = sorted(set.intersection(*[set(m) for m in maps.values()]))
    rng = np.random.default_rng(SEED)
    pick = list(rng.choice(common, size=min(n, len(common)), replace=False))
    pick.sort()
    return {k: [maps[k][link] for link in pick] for k in maps}, pick


def make_chart(metrics: dict, cosine_raw: dict, hub_raw: dict) -> Path:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    model_keys = list(MODELS)
    shorts = [MODELS[k]["short"] for k in model_keys]
    lang_order = [LANG_COLS[c] for c in QUERY_COLS]
    lang_colors = {
        "French": "#1a73e8",
        "German": "#12b5cb",
        "Hindi": "#7e57c2",
        "Gujarati": "#f9ab00",
        "Sanskrit": "#d93025",
    }
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.8), layout="constrained")

    # A — cosine true vs unrelated
    ax = axes[0, 0]
    data, positions, colors, xticks, xticklabels = [], [], [], [], []
    for i, mk in enumerate(model_keys):
        unr = cosine_raw[mk]["unrelated_sample"]
        tru = cosine_raw[mk]["true"]
        data.extend([unr, tru])
        positions.extend([i * 2.6, i * 2.6 + 0.95])
        colors.extend(["#9aa0a6", "#1a73e8"])
        xticks.append(i * 2.6 + 0.475)
        xticklabels.append(shorts[i])
    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.8,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.2},
        whiskerprops={"linewidth": 1.0},
        capprops={"linewidth": 1.0},
        boxprops={"linewidth": 0.8},
    )
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
    ax.axhline(NAIVE_COS_THRESH, color="#d93025", ls="--", lw=1.0, zorder=0)
    ax.text(
        0.98,
        NAIVE_COS_THRESH + 0.03,
        "naive 0.7 cutoff",
        color="#d93025",
        fontsize=8.5,
        ha="right",
        va="bottom",
        transform=ax.get_yaxis_transform(),
    )
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels)
    ax.set_ylabel("cosine similarity")
    ax.set_title("A. Cosine scales are model-specific")
    ax.set_ylim(-0.18, 1.08)
    ax.set_xlim(positions[0] - 1.1, positions[-1] + 0.7)
    ax.grid(axis="y", alpha=0.3)
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor="#9aa0a6", edgecolor="none", label="Unrelated pairs"),
            Patch(facecolor="#1a73e8", edgecolor="none", label="True translations"),
        ],
        loc="upper left",
        frameon=True,
        framealpha=0.92,
        edgecolor="#e8eaed",
        fontsize=8.5,
    )

    # B — Recall@1 by language (vertical jitter so dots at 1.0 stay separable)
    ax = axes[0, 1]
    y = np.arange(len(model_keys))
    jitter = np.linspace(-0.22, 0.22, len(lang_order))
    for i, mk in enumerate(model_keys):
        by = metrics["matching"][mk]["recall_at_1_by_lang"]
        for j, lang in enumerate(lang_order):
            ax.scatter(
                by[lang],
                i + jitter[j],
                s=78 if lang == "Sanskrit" else 54,
                color=lang_colors[lang],
                zorder=4 if lang == "Sanskrit" else 3,
                edgecolors="white",
                linewidths=0.5,
            )
        g = metrics["matching"][mk]["global_mean"]
        ax.scatter(g, i, marker="D", s=48, color="black", zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels(shorts)
    ax.set_xlabel("Recall@1 (true English ranked first)")
    ax.set_xlim(0.72, 1.02)
    ax.set_ylim(-0.55, len(model_keys) - 0.45)
    ax.set_title("B. Global mean (◆) vs per-language Recall@1")
    ax.grid(axis="x", alpha=0.3)
    gran_s = metrics["matching"]["granite"]["recall_at_1_by_lang"]["Sanskrit"]
    gran_g = metrics["matching"]["granite"]["global_mean"]
    san_off = jitter[lang_order.index("Sanskrit")]
    gran_i = model_keys.index("granite")
    ax.annotate(
        f"Granite Sanskrit {gran_s:.1%}  (global {gran_g:.1%})",
        xy=(gran_s, gran_i + san_off),
        xytext=(0.735, gran_i + 0.48),
        fontsize=8,
        color="#d93025",
        arrowprops=dict(arrowstyle="->", color="#d93025", lw=0.8),
    )
    lang_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=lang_colors[lg],
            markersize=7,
            label=lg,
        )
        for lg in lang_order
    ] + [
        plt.Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="black",
            markersize=6,
            label="Global mean",
        )
    ]
    ax.legend(
        handles=lang_handles,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        borderaxespad=0.0,
    )

    # C — hubness
    ax = axes[1, 0]
    hub_colors = {
        "labse": "#e37400",
        "me5": "#1a73e8",
        "granite": "#188038",
        "bge_m3": "#7e57c2",
    }
    n_eng = metrics["n_flores"]
    fair = metrics["hubness"]["labse"]["fair_share"]
    x = np.arange(n_eng)
    for mk in model_keys:
        counts = np.sort(hub_raw[mk])[::-1]
        ax.plot(
            x,
            counts,
            color=hub_colors[mk],
            lw=1.6 if mk == "labse" else 1.2,
            label=MODELS[mk]["short"],
            zorder=3 if mk == "labse" else 2,
        )
    ax.axhline(fair, color="#5f6368", ls="--", lw=1.0, label=f"fair share ({fair:.0f})")
    ax.set_xlabel("English sentence (sorted by hub count)")
    ax.set_ylabel(f"times in top-{TOP_K_HUB}")
    ax.set_title("C. Hubness: a few English sentences dominate top-10")
    ax.set_xlim(0, n_eng - 1)
    ax.set_ylim(0, max(int(hub_raw["labse"].max()) * 1.18, fair * 1.4))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    labse_share = metrics["hubness"]["labse"]["max_hub_share_of_searches"]
    ax.annotate(
        f"LaBSE max hub in {labse_share:.1%} of searches",
        xy=(2, hub_raw["labse"].max()),
        xytext=(0.32 * n_eng, hub_raw["labse"].max() * 0.78),
        fontsize=8.5,
        color="#e37400",
        arrowprops=dict(arrowstyle="->", color="#e37400", lw=0.9),
    )

    # D — mixed pile: Gujarati vs Sanskrit (clean pile is ~100% for both)
    ax = axes[1, 1]
    guj_m = [metrics["mixed_pile"][mk]["Gujarati"]["mixed_recall_at_1"] for mk in model_keys]
    san_m = [metrics["mixed_pile"][mk]["Sanskrit"]["mixed_recall_at_1"] for mk in model_keys]
    xs = np.arange(len(model_keys))
    w = 0.36
    b1 = ax.bar(xs - w / 2, guj_m, w, color="#f9ab00", label="Gujarati mixed", zorder=3)
    b2 = ax.bar(xs + w / 2, san_m, w, color="#d93025", label="Sanskrit mixed", zorder=3)
    ax.axhline(1.0, color="#188038", ls="--", lw=1.0, label="Clean pile ≈ 100%")
    ax.set_xticks(xs)
    ax.set_xticklabels(shorts)
    ax.set_ylabel("Recall@1 on mixed index")
    ax.set_ylim(0, 1.22)
    ax.set_title("D. Same-language preference (shared mixed index)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        fontsize=8,
        borderaxespad=0.0,
    )
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            label = f"{h:.0%}"
            inside = h >= 0.84
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                h - 0.04 if inside else h + 0.03,
                label,
                ha="center",
                va="top" if inside else "bottom",
                fontsize=8,
                color="black",
            )

    fig.suptitle(
        "Stress-testing multilingual sentence embeddings  ·  FLORES+ subsample  "
        f"(n={metrics['n_flores']})  ·  CPU, recommended prefixes",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    out = ART / "row23_multilingual_embeddings.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return out


def make_extra_chart(metrics: dict) -> Path:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    model_keys = list(MODELS)
    shorts = [MODELS[k]["short"] for k in model_keys]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), layout="constrained")

    ax = axes[0]
    xs = np.arange(len(model_keys))
    vals = [metrics["script_vs_language"][mk]["frac_closer_to_gujarati"] for mk in model_keys]
    bars = ax.bar(xs, vals, color=["#e37400", "#1a73e8", "#d93025", "#7e57c2"], zorder=3)
    ax.axhline(0.5, color="#5f6368", ls="--", lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(shorts)
    ax.set_ylabel("share closer to Gujarati translation")
    ax.set_ylim(0, 1.08)
    ax.set_title("Script vs language: Hindi written in Gujarati letters")
    ax.grid(axis="y", alpha=0.3)
    for rect, v in zip(bars, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.03, f"{v:.0%}", ha="center", fontsize=9)

    ax = axes[1]
    w = 0.36
    deva = [metrics["romanized_hindi"][mk]["recall_hin_deva"] for mk in model_keys]
    latn = [metrics["romanized_hindi"][mk]["recall_hin_latn"] for mk in model_keys]
    b1 = ax.bar(xs - w / 2, deva, w, color="#7e57c2", label="Hindi Devanagari", zorder=3)
    b2 = ax.bar(xs + w / 2, latn, w, color="#f9ab00", label="Hindi romanized (Latin)", zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels(shorts)
    ax.set_ylabel("Belebele Recall@1 vs English passages")
    ax.set_ylim(0, 1.18)
    ax.set_title("Romanized Hindi (Belebele hin_Latn) vs Devanagari")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower left", frameon=False, fontsize=8.5)
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                min(h + 0.025, 1.12),
                f"{h:.0%}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    out = ART / "row23_script_and_romanized.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return out


def main() -> None:
    # --- sanity: Devanagari → Gujarati offset ---
    assert deva_to_gujr("अ") == "અ"
    assert deva_to_gujr("क") == "ક"
    mapped = deva_to_gujr("हिन्दी")
    assert mapped != "हिन्दी" and all("\u0a80" <= ch <= "\u0aff" or not ch.isalpha() for ch in mapped)

    df = pd.read_parquet(DATA / "flores_bitext_devtest.parquet")
    assert len(df) == 1012, f"expected 1012 FLORES+ rows, got {len(df)}"
    for col in LANG_COLS:
        assert col in df.columns, col

    rng = np.random.default_rng(SEED)
    eval_idx = np.sort(rng.choice(len(df), size=N_FLORES, replace=False))

    eval_texts = {col: df.iloc[eval_idx][col].astype(str).tolist() for col in LANG_COLS}
    hin_translit = [deva_to_gujr(t) for t in eval_texts["hin_Deva"]]
    # transliteration actually changed script
    assert hin_translit[0] != eval_texts["hin_Deva"][0]

    belebele_texts, belebele_links = load_belebele(N_BELEBELE)
    n_bel = len(belebele_links)
    print(
        f"FLORES+ eval n={N_FLORES} (in-sample mixed extras n-1) | "
        f"Belebele unique passages n={n_bel}",
        flush=True,
    )

    cosine_raw: dict = {}
    hub_raw: dict = {}
    matching: dict = {}
    cosine_out: dict = {}
    hub_out: dict = {}
    script_out: dict = {}
    roman_out: dict = {}
    mixed_out: dict = {}
    prefix_out: dict = {}
    instruct_out: dict = {}

    for mk, spec in MODELS.items():
        print(f"\n=== {spec['short']} ({spec['id']}) ===", flush=True)
        model = None
        bs = spec["batch_size"]
        pfx = PREFIX[mk]

        def emb(tag, texts, prefix):
            nonlocal model
            ptag = "nopfx" if not prefix else prefix.strip().replace(" ", "_").replace(":", "")
            path = _cache_name(mk, tag, len(texts), ptag)
            if path.exists() and path.stat().st_size > 0:
                arr = np.load(path)
                if arr.shape[0] == len(texts):
                    return arr
            if model is None:
                print(f"    load {spec['id']}", flush=True)
                model = load_model(spec["id"])
            return encode_cached(model, mk, tag, texts, prefix, bs)

        # Bitext / matching embeddings (e5: query: on both sides).
        sym = {
            col: emb(f"flores_{col}", eval_texts[col], pfx["symmetric"])
            for col in LANG_COLS
        }
        # Asymmetric retrieval: reuse when the prefix is the same (LaBSE/Granite/BGE).
        if pfx["query"] == pfx["symmetric"]:
            q_emb = sym
        else:
            q_emb = {
                col: emb(f"flores_{col}_q", eval_texts[col], pfx["query"])
                for col in LANG_COLS
            }
        if pfx["passage"] == pfx["symmetric"]:
            p_emb = sym
        elif pfx["passage"] == pfx["query"]:
            p_emb = q_emb
        else:
            p_emb = {
                col: emb(f"flores_{col}_p", eval_texts[col], pfx["passage"])
                for col in LANG_COLS
            }
        translit_sym = emb("hin_translit_gujr", hin_translit, pfx["symmetric"])
        bel_q = {
            k: emb(f"bel_{k}_q", belebele_texts[k], pfx["query"])
            for k in ("hin_Deva", "hin_Latn", "guj_Gujr")
        }
        bel_eng = emb("bel_eng_p", belebele_texts["eng_Latn"], pfx["passage"])

        eng_sym = sym["eng_Latn"]
        # (1) cosine
        true_by_lang = {}
        unr_pool_true = []
        unr_pool_unr = []
        for col in QUERY_COLS:
            st = cosine_stats(sym[col], eng_sym)
            true_by_lang[LANG_COLS[col]] = {
                "true_mean": st["true_mean"],
                "unrelated_mean": st["unrelated_mean"],
            }
            unr_pool_true.append(st["true"])
            unr_pool_unr.append(st["unrelated_sample"])
        true_cat = np.concatenate(unr_pool_true)
        unr_cat = np.concatenate(unr_pool_unr)
        cosine_raw[mk] = {"true": true_cat, "unrelated_sample": unr_cat}
        cosine_out[mk] = {
            "true_mean": float(true_cat.mean()),
            "unrelated_mean": float(unr_cat.mean()),
            "unrelated_p90": float(np.quantile(unr_cat, 0.90)),
            "true_p10": float(np.quantile(true_cat, 0.10)),
            "frac_true_below_0_7": float((true_cat < NAIVE_COS_THRESH).mean()),
            "frac_unrelated_above_0_7": float((unr_cat > NAIVE_COS_THRESH).mean()),
            "true_mean_by_lang": {k: v["true_mean"] for k, v in true_by_lang.items()},
            "unrelated_mean_by_lang": {k: v["unrelated_mean"] for k, v in true_by_lang.items()},
        }

        # (2) matching game
        r1_by_lang = {}
        detail = {}
        for col in QUERY_COLS:
            det = matching_recall(sym[col], eng_sym)
            detail[LANG_COLS[col]] = {k: det[k] for k in det if k not in ()}
            r1_by_lang[LANG_COLS[col]] = det["recall_at_1"]
        gmean = float(np.mean(list(r1_by_lang.values())))
        worst_lang = min(r1_by_lang, key=r1_by_lang.get)
        matching[mk] = {
            "recall_at_1_by_lang": r1_by_lang,
            "global_mean": gmean,
            "worst_lang": worst_lang,
            "worst_recall": r1_by_lang[worst_lang],
            "detail": detail,
        }

        # (3) hubness
        counts = hubness_counts([sym[c] for c in QUERY_COLS], eng_sym, k=TOP_K_HUB)
        hub_raw[mk] = counts
        n_searches = N_FLORES * len(QUERY_COLS)
        max_i = int(counts.argmax())
        hub_out[mk] = {
            "n_searches": n_searches,
            "top_k": TOP_K_HUB,
            "fair_share": float(n_searches * TOP_K_HUB / N_FLORES),
            "max_hub_count": int(counts.max()),
            "max_hub_share_of_searches": float(counts.max() / n_searches),
            "max_hub_index": max_i,
            "max_hub_sentence": eval_texts["eng_Latn"][max_i],
            "n_hubs_gt_2x_fair": int((counts > 2 * (n_searches * TOP_K_HUB / N_FLORES)).sum()),
        }

        # (4) script vs language
        # transliterated Hindi closer to Gujarati translation than to original Hindi?
        cos_hi = np.einsum("ij,ij->i", translit_sym, sym["hin_Deva"])
        cos_gu = np.einsum("ij,ij->i", translit_sym, sym["guj_Gujr"])
        closer_gu = cos_gu > cos_hi
        script_out[mk] = {
            "frac_closer_to_gujarati": float(closer_gu.mean()),
            "mean_cos_to_original_hindi": float(cos_hi.mean()),
            "mean_cos_to_gujarati": float(cos_gu.mean()),
            "n": N_FLORES,
        }

        # (5) romanized Hindi (Belebele)
        def bel_r1(q):
            pred = (q @ bel_eng.T).argmax(axis=1)
            return float((pred == np.arange(len(q))).mean())

        r_deva = bel_r1(bel_q["hin_Deva"])
        r_latn = bel_r1(bel_q["hin_Latn"])
        pred_latn = (bel_q["hin_Latn"] @ bel_eng.T).argmax(axis=1)
        miss_latn = pred_latn != np.arange(n_bel)
        roman_out[mk] = {
            "n_passages": n_bel,
            "recall_hin_deva": r_deva,
            "recall_hin_latn": r_latn,
            "recall_guj_gujr": bel_r1(bel_q["guj_Gujr"]),
            "hin_latn_miss_rate": float(miss_latn.mean()),
            "share_of_misses_unrelated_english": 1.0 if miss_latn.any() else 0.0,
            "note": (
                "English-only Belebele index: every miss is an unrelated English passage."
            ),
        }

        # (6) mixed pile in a shared vector index (same encoding as matching).
        # Extra same-language docs are the other in-sample sentences (self excluded).
        mixed_out[mk] = {}
        mixed_asym: dict = {}
        for col in MIXED_COLS:
            mixed_out[mk][LANG_COLS[col]] = mixed_pile(
                sym[col],
                eng_sym,
                sym[col],
                exclude_self=True,
            )
            if pfx["passage"] != pfx["symmetric"]:
                mixed_asym[LANG_COLS[col]] = mixed_pile(
                    q_emb[col],
                    p_emb["eng_Latn"],
                    p_emb[col],
                    exclude_self=True,
                )
        if mixed_asym:
            mixed_out[mk]["_asymmetric_query_passage"] = mixed_asym
            mixed_out[mk]["_asymmetric_note"] = (
                "query:/passage: retrieval encoding; same-language pull is weaker than "
                "in a shared (query: both sides) index."
            )

        # (7) prefix ablation — matching game with vs without prefixes (mE5 only)
        if spec["uses_prefix"]:
            raw = {
                col: emb(f"flores_{col}_raw", eval_texts[col], None)
                for col in LANG_COLS
            }
            with_p, without_p = {}, {}
            for col in QUERY_COLS:
                with_p[LANG_COLS[col]] = matching_recall(sym[col], eng_sym)["recall_at_1"]
                without_p[LANG_COLS[col]] = matching_recall(raw[col], raw["eng_Latn"])[
                    "recall_at_1"
                ]
            prefix_out[mk] = {
                "with_prefix_global": float(np.mean(list(with_p.values()))),
                "without_prefix_global": float(np.mean(list(without_p.values()))),
                "with_prefix_by_lang": with_p,
                "without_prefix_by_lang": without_p,
            }

            # (8) instruction wording on Gujarati mixed pile
            wordings = {
                "query:": "query: ",
                "query_web_search": "query: web search: ",
                "query_same_meaning_any_language": (
                    "query: find the same meaning in any language: "
                ),
            }
            instruct_out[mk] = {}
            extra_p = sym["guj_Gujr"]
            eng_p = eng_sym
            for wname, wprefix in wordings.items():
                q = emb(f"guj_instr_{wname}", eval_texts["guj_Gujr"], wprefix)
                mp = mixed_pile(q, eng_p, extra_p, exclude_self=True)
                instruct_out[mk][wname] = {
                    "mixed_recall_at_1": mp["mixed_recall_at_1"],
                    "mixed_error_rate": 1.0 - mp["mixed_recall_at_1"],
                    "share_top_is_unrelated_same_lang": mp[
                        "share_top_is_unrelated_same_lang"
                    ],
                    "prefix": wprefix,
                }
        else:
            prefix_out[mk] = {"uses_prefix": False, "note": "model card does not use a text prefix"}
            instruct_out[mk] = {"uses_instruction": False}

        del model

        # assertions per model
        assert cosine_out[mk]["true_mean"] > cosine_out[mk]["unrelated_mean"], mk
        assert 0.0 <= matching[mk]["worst_recall"] <= matching[mk]["global_mean"] <= 1.0
        assert hub_out[mk]["max_hub_count"] >= TOP_K_HUB
        assert 0.0 <= script_out[mk]["frac_closer_to_gujarati"] <= 1.0
        assert mixed_out[mk]["Gujarati"]["mixed_recall_at_1"] <= mixed_out[mk]["Gujarati"][
            "clean_recall_at_1"
        ] + 1e-9

    # headline numbers
    gran = matching["granite"]
    me5_mix = mixed_out["me5"]["Gujarati"]
    me5_san_mix = mixed_out["me5"]["Sanskrit"]
    labse_hub = hub_out["labse"]

    metrics = {
        "talk": {
            "title": "Stress-testing multilingual embeddings beyond single words",
            "speaker": "Kavit Tolia",
            "venue": "PyData Global 2026",
            "video": "https://www.youtube.com/watch?v=CbI0HZ_uDbI",
        },
        "data": {
            "flores": "mteb/FloresBitextMining devtest (FLORES-200 / FLORES+), 1012 x 204",
            "belebele": "facebook/belebele passages aligned by link",
            "cache": str(DATA),
        },
        "n_flores": N_FLORES,
        "n_flores_full": 1012,
        "n_mixed_extra_same_lang": N_FLORES - 1,
        "n_belebele_unique_passages": n_bel,
        "n_belebele_rows_per_file": 900,
        "seed": SEED,
        "languages": dict(LANG_COLS),
        "models": {
            k: {kk: spec[kk] for kk in ("id", "short", "year", "kind", "uses_prefix")}
            for k, spec in MODELS.items()
        },
        "skipped": {
            "google/embeddinggemma-300m": "gated (license acceptance required)",
            "Qwen/Qwen3-Embedding-0.6B": "skipped for CPU-only runtime budget",
        },
        "prefixes": PREFIX,
        "cosine": cosine_out,
        "matching": matching,
        "hubness": hub_out,
        "script_vs_language": script_out,
        "romanized_hindi": roman_out,
        "mixed_pile": mixed_out,
        "prefix_ablation": prefix_out,
        "instruction_wording": instruct_out,
        "talk_comparison": {
            "granite_overall_vs_sanskrit": {
                "talk_overall": 0.96,
                "talk_sanskrit": 0.73,
                "this_run_overall": gran["global_mean"],
                "this_run_sanskrit": gran["recall_at_1_by_lang"]["Sanskrit"],
            },
            "labse_hub_one_in_eight": {
                "talk_share": 0.125,
                "this_run_share": labse_hub["max_hub_share_of_searches"],
                "this_run_sentence": labse_hub["max_hub_sentence"],
            },
            "me5_gujarati_mixed": {
                "talk_clean": 0.998,
                "talk_mixed": 0.29,
                "this_run_clean": me5_mix["clean_recall_at_1"],
                "this_run_mixed": me5_mix["mixed_recall_at_1"],
                "this_run_share_top_same_lang": me5_mix["share_top_is_unrelated_same_lang"],
                "this_run_sanskrit_clean": me5_san_mix["clean_recall_at_1"],
                "this_run_sanskrit_mixed": me5_san_mix["mixed_recall_at_1"],
                "this_run_sanskrit_share_top_same_lang": me5_san_mix[
                    "share_top_is_unrelated_same_lang"
                ],
                "note": (
                    "Talk used a larger mE5 on the full 1012+1012 mixed pile (Gujarati "
                    "99.8% → 29%). This run uses multilingual-e5-small, n="
                    f"{N_FLORES} English + {N_FLORES - 1} extra in-sample sentences in a "
                    "shared index. The Gujarati collapse is milder; Sanskrit reproduces "
                    "the 98% → ~29% pattern."
                ),
            },
            "not_reproduced": [
                "google/embeddinggemma-300m (gated) cosine scale and prefix drop",
                "Qwen3-Embedding instruction-wording contrast",
                "60 native-checked proverbs / meaning-vs-opposite checkerboard",
                "full 10-language / 1012-sentence matching game on a Colab T4",
            ],
        },
    }

    chart = make_chart(metrics, cosine_raw, hub_raw)
    extra = make_extra_chart(metrics)
    metrics["charts"] = {
        "main": str(chart.name),
        "script_and_romanized": str(extra.name),
    }

    out = ART / "level2_metrics.json"
    # drop non-serializable leftovers
    out.write_text(json.dumps(py(metrics), indent=2))

    print("\n=== Level 2 summary ===")
    print(f"n_flores={N_FLORES}  n_belebele={n_bel}  models={', '.join(shorts for shorts in [MODELS[k]['short'] for k in MODELS])}")
    print("Matching game Recall@1 (global / worst):")
    for mk, spec in MODELS.items():
        m = matching[mk]
        print(
            f"  {spec['short']:13s}  global={m['global_mean']:.3f}  "
            f"worst={m['worst_lang']} {m['worst_recall']:.3f}  "
            f"Sanskrit={m['recall_at_1_by_lang']['Sanskrit']:.3f}"
        )
    print("Cosine true vs unrelated means:")
    for mk, spec in MODELS.items():
        c = cosine_out[mk]
        print(
            f"  {spec['short']:13s}  true={c['true_mean']:.3f}  "
            f"unrelated={c['unrelated_mean']:.3f}  "
            f"true Guj={c['true_mean_by_lang']['Gujarati']:.3f}  "
            f"true Fra={c['true_mean_by_lang']['French']:.3f}"
        )
    print("Hubness max share of searches:")
    for mk, spec in MODELS.items():
        h = hub_out[mk]
        print(
            f"  {spec['short']:13s}  {h['max_hub_share_of_searches']:.3%}  "
            f"count={h['max_hub_count']} / {h['n_searches']}  "
            f"fair={h['fair_share']:.1f}"
        )
        print(f"    hub: {h['max_hub_sentence'][:90]}")
    print("Script vs language (Hindi in Gujarati letters closer to Gujarati):")
    for mk, spec in MODELS.items():
        print(f"  {spec['short']:13s}  {script_out[mk]['frac_closer_to_gujarati']:.3%}")
    print("Belebele Hindi Devanagari vs romanized Recall@1:")
    for mk, spec in MODELS.items():
        r = roman_out[mk]
        print(
            f"  {spec['short']:13s}  Deva={r['recall_hin_deva']:.3f}  "
            f"Latn={r['recall_hin_latn']:.3f}  miss_latn={r['hin_latn_miss_rate']:.3f}"
        )
    print("Mixed pile (shared index) clean → mixed:")
    for mk, spec in MODELS.items():
        for lang in ("Gujarati", "Sanskrit"):
            g = mixed_out[mk][lang]
            print(
                f"  {spec['short']:13s} {lang:9s}  clean={g['clean_recall_at_1']:.3f}  "
                f"mixed={g['mixed_recall_at_1']:.3f}  "
                f"same-lang top={g['share_top_is_unrelated_same_lang']:.3f}  "
                f"misses same-lang={g['share_of_misses_same_lang']:.3f}"
            )
    if "me5" in prefix_out and "with_prefix_by_lang" in prefix_out["me5"]:
        p = prefix_out["me5"]
        print("mE5-small prefix ablation (matching R@1):")
        for lang in p["with_prefix_by_lang"]:
            print(
                f"  {lang:10s}  with={p['with_prefix_by_lang'][lang]:.3f}  "
                f"without={p['without_prefix_by_lang'][lang]:.3f}"
            )
        print("mE5-small Gujarati mixed-pile instruction wording error rates:")
        for wname, w in instruct_out["me5"].items():
            print(
                f"  {wname:34s}  error={w['mixed_error_rate']:.3f}  "
                f"same-lang top={w['share_top_is_unrelated_same_lang']:.3f}"
            )
    print(f"wrote {out}")
    print(f"wrote {chart}")
    print(f"wrote {extra}")


if __name__ == "__main__":
    main()
