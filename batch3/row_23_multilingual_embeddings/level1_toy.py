#!/usr/bin/env python3
"""Level 1 — cosine scales and per-language Recall@1 for multilingual embeddings.

Talk: Kavit Tolia, “Stress-testing multilingual embeddings beyond single words”
(PyData Global 2026). Toy on a small FLORES+ slice with three laptop-sized models.

Run: OMP_NUM_THREADS=3 python level1_toy.py
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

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

N = 24
SEED = 23
LANGS = {
    "eng_Latn": "English",
    "fra_Latn": "French",
    "hin_Deva": "Hindi",
    "guj_Gujr": "Gujarati",
    "san_Deva": "Sanskrit",
}
QUERY_LANGS = [c for c in LANGS if c != "eng_Latn"]
MODELS = {
    "labse": {
        "id": "sentence-transformers/LaBSE",
        "short": "LaBSE",
        "prefix": None,
        "year": 2020,
    },
    "me5": {
        "id": "intfloat/multilingual-e5-small",
        "short": "mE5-small",
        "prefix": "query: ",
        "year": 2024,
    },
    "granite": {
        "id": "ibm-granite/granite-embedding-278m-multilingual",
        "short": "Granite-278m",
        "prefix": None,
        "year": 2025,
    },
}


def _apply_prefix(texts: list[str], prefix: str | None) -> list[str]:
    if not prefix:
        return texts
    return [prefix + t for t in texts]


def encode_cached(model, key: str, texts: list[str], prefix: str | None) -> np.ndarray:
    path = EMB_CACHE / f"level1_{key}.npy"
    if path.exists() and path.stat().st_size > 0:
        arr = np.load(path)
        if arr.shape[0] == len(texts):
            return arr
    print(f"  encoding {key} ({len(texts)} texts)", flush=True)
    emb = model.encode(
        _apply_prefix(texts, prefix),
        batch_size=16,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)
    np.save(path, emb)
    return emb


def cosine_true_unrelated(q: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sims = q @ d.T
    true = np.diag(sims).copy()
    off = sims[~np.eye(len(sims), dtype=bool)]
    return true, off


def recall_at_1(q: np.ndarray, d: np.ndarray) -> float:
    pred = (q @ d.T).argmax(axis=1)
    return float((pred == np.arange(len(q))).mean())


def main() -> None:
    df = pd.read_parquet(DATA / "flores_bitext_devtest.parquet")
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(df), size=N, replace=False))
    slice_df = df.iloc[idx]
    texts = {col: slice_df[col].astype(str).tolist() for col in LANGS}

    cosine: dict = {}
    recall: dict = {}
    from sentence_transformers import SentenceTransformer

    for mk, spec in MODELS.items():
        print(f"model {spec['short']}", flush=True)
        model = None
        need = False
        for col in LANGS:
            path = EMB_CACHE / f"level1_{mk}_{col}_n{N}.npy"
            if not (path.exists() and path.stat().st_size > 0):
                need = True
                break
        if need:
            model = SentenceTransformer(spec["id"], device="cpu")
            model.max_seq_length = min(int(model.max_seq_length), 256)
        embs = {
            col: encode_cached(model, f"{mk}_{col}_n{N}", texts[col], spec["prefix"])
            for col in LANGS
        }
        if model is not None:
            del model
        eng = embs["eng_Latn"]
        true_all = []
        unr_all = []
        r1_by_lang = {}
        true_by_lang = {}
        unr_by_lang = {}
        for col in QUERY_LANGS:
            true, unr = cosine_true_unrelated(embs[col], eng)
            true_all.append(true)
            unr_all.append(unr)
            true_by_lang[LANGS[col]] = float(true.mean())
            unr_by_lang[LANGS[col]] = float(unr.mean())
            r1_by_lang[LANGS[col]] = recall_at_1(embs[col], eng)
        true_cat = np.concatenate(true_all)
        unr_cat = np.concatenate(unr_all)
        cosine[mk] = {
            "true_mean": float(true_cat.mean()),
            "true_std": float(true_cat.std()),
            "unrelated_mean": float(unr_cat.mean()),
            "unrelated_std": float(unr_cat.std()),
            "unrelated_p90": float(np.quantile(unr_cat, 0.90)),
            "true_p10": float(np.quantile(true_cat, 0.10)),
            "true_mean_by_lang": true_by_lang,
            "unrelated_mean_by_lang": unr_by_lang,
            "naive_0_7_true_below": float((true_cat < 0.7).mean()),
            "naive_0_7_unrelated_above": float((unr_cat > 0.7).mean()),
        }
        vals = list(r1_by_lang.values())
        recall[mk] = {
            "by_lang": r1_by_lang,
            "global_mean": float(np.mean(vals)),
            "worst_lang": min(r1_by_lang, key=r1_by_lang.get),
            "worst_recall": float(min(vals)),
        }

    # Didactic hiding arithmetic (same pattern the talk reports for Granite).
    hide_demo = {
        "description": (
            "A global average can hide a weak language: five languages at "
            "1.00, 0.99, 0.98, 0.97, 0.73 average to 0.934."
        ),
        "per_language": {
            "French": 1.00,
            "German": 0.99,
            "Spanish": 0.98,
            "Hindi": 0.97,
            "Sanskrit": 0.73,
        },
        "global_mean": float(np.mean([1.00, 0.99, 0.98, 0.97, 0.73])),
        "talk_granite_overall": 0.96,
        "talk_granite_sanskrit": 0.73,
    }

    me5_u = cosine["me5"]["unrelated_mean"]
    me5_t = cosine["me5"]["true_mean"]
    lab_u = cosine["labse"]["unrelated_mean"]
    lab_t = cosine["labse"]["true_mean"]
    gran_t_guj = cosine["granite"]["true_mean_by_lang"]["Gujarati"]
    gran_t_fra = cosine["granite"]["true_mean_by_lang"]["French"]

    assert me5_t > me5_u, "mE5 true translations should outrank unrelated pairs"
    assert lab_t > lab_u, "LaBSE true translations should outrank unrelated pairs"
    assert cosine["granite"]["true_mean"] > cosine["granite"]["unrelated_mean"]
    for mk, rec in recall.items():
        assert 0.0 <= rec["worst_recall"] <= rec["global_mean"] <= 1.0
        assert rec["global_mean"] > 0.5, f"{mk} toy Recall@1 collapsed"

    # A fixed 0.7 rule is model-dependent: mE5 unrelated mass sits far above LaBSE true mass.
    gap_models = me5_u - lab_t
    summary = {
        "n_sentences": N,
        "n_flores_full": int(len(df)),
        "seed": SEED,
        "sample_indices": idx.tolist(),
        "languages": LANGS,
        "models": {k: {kk: spec[kk] for kk in ("id", "short", "prefix", "year")} for k, spec in MODELS.items()},
        "compounding": "not applicable — this is a ranking / retrieval diagnostic, not a sequential pipeline",
        "cosine": cosine,
        "recall_at_1": recall,
        "hiding_average_demo": hide_demo,
        "threshold_trap": {
            "naive_threshold": 0.7,
            "me5_unrelated_mean": me5_u,
            "labse_true_mean": lab_t,
            "me5_unrelated_minus_labse_true": float(gap_models),
            "note": (
                "Unrelated mE5-small pairs sit near the same cosine band as true "
                "LaBSE translations; a universal 0.7 cutoff is meaningless."
            ),
        },
        "talk_numbers_not_from_this_toy": {
            "embeddinggemma_unrelated_near_0": "gated model, not run",
            "me5_unrelated_near_0_77": "talk used a larger mE5; this toy uses multilingual-e5-small",
            "gemma_true_mean_french_0_88_gujarati_0_67": "gated model, not run",
        },
    }
    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2))

    print("\n=== Level 1 summary ===")
    print(f"n={N} FLORES+ sentences | models: " + ", ".join(s["short"] for s in MODELS.values()))
    for mk, spec in MODELS.items():
        c, r = cosine[mk], recall[mk]
        print(
            f"  {spec['short']:13s}  true μ={c['true_mean']:.3f}  "
            f"unrelated μ={c['unrelated_mean']:.3f}  "
            f"R@1 global={r['global_mean']:.3f}  "
            f"worst={r['worst_lang']} {r['worst_recall']:.3f}"
        )
        print("    true means by lang:", {k: round(v, 3) for k, v in c["true_mean_by_lang"].items()})
    print(
        f"Threshold trap: mE5-small unrelated mean {me5_u:.3f} vs LaBSE true mean {lab_t:.3f}"
    )
    print(
        f"Granite true-translation mean French={gran_t_fra:.3f} Gujarati={gran_t_guj:.3f}"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
