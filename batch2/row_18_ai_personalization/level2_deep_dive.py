#!/usr/bin/env python3
"""Level 2 — MovieLens leave-one-out next-item ranking across the talk's eras.

Talk: Sheetal Borar & Niharika Krishnan, "Personalization in the Era of AI"
(PyData Global 2026). https://www.youtube.com/watch?v=ZFWtUqzZagc

Real data: MovieLens Latest Small (GroupLens), cached at
  /workspace/pydata-hackathon/data/row18_movielens_small/
  100,836 ratings · 9,742 movies · 3,683 tags · 610 users
  https://files.grouplens.org/datasets/movielens/ml-latest-small.zip

Protocol
--------
Time-ordered per-user sessions from ratings timestamps. Leave-one-out: the
last rating is the target; everything strictly before it is history
(point-in-time, no leakage). Rank the target against 99 user-unseen
negatives (He et al. / SASRec sampled protocol). Metrics: Recall@K,
NDCG@K, MRR, intra-list diversity.

Models (eras 1–3, plus offline structured attributes from tags.csv)
  * Popularity baseline (train-set counts)
  * Bag-of-history genre/tag profile (cosine)
  * LightGBM ranker on hand-built proxy features
  * Two-tower user/item embeddings, score = dot product
  * GRU4Rec sequential model (last N events, CPU torch)

Ablations: base (ID two-tower) → +persona (genre/tag profile from
tags.csv + rating history) → +session (GRU last-N).
Leakage audit: target-in-profile bag vs point-in-time bag.
Diversity: MMR re-rank trade-off on full-catalog top-40.

No LLM API: tags.csv + genre/year parse stand in for the talk's
offline-generated structured item attributes / long-term personas.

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
os.environ.setdefault("NUMEXPR_NUM_THREADS", "3")
os.environ.setdefault("LGB_NUM_THREADS", "3")

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/row18_movielens_small")
SOURCE_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
SEED = 2026
N_NEG = 99
K_LIST = (5, 10)
SEQ_LEN = 20
DIM = 32
TOP_TAGS = 40
PAL = {
    "pop": "#6b7280",
    "bag": "#E69F00",
    "lgb": "#0072B2",
    "tt": "#009E73",
    "gru": "#D55E00",
    "base": "#56B4E9",
    "persona": "#009E73",
    "session": "#D55E00",
    "leak": "#C44E52",
    "clean": "#1f6aa5",
    "ild": "#7B2D8E",
}

torch.set_num_threads(3)
torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_movielens() -> dict:
    ratings = pd.read_csv(DATA / "ratings.csv")
    movies = pd.read_csv(DATA / "movies.csv")
    tags = pd.read_csv(DATA / "tags.csv")
    assert len(ratings) == 100_836, len(ratings)
    assert ratings["userId"].nunique() == 610
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)", expand=False)
    movies["year"] = pd.to_numeric(movies["year"], errors="coerce")
    year_med = float(movies["year"].median())
    movies["year"] = movies["year"].fillna(year_med)
    genre_set: list[str] = []
    for gs in movies["genres"]:
        for g in str(gs).split("|"):
            if g and g != "(no genres listed)" and g not in genre_set:
                genre_set.append(g)
    genre_set = sorted(genre_set)
    g2i = {g: i for i, g in enumerate(genre_set)}
    n_g = len(genre_set)

    item_ids = sorted(movies["movieId"].unique())
    mid2ix = {int(m): i + 1 for i, m in enumerate(item_ids)}  # 0 = pad
    n_items = len(item_ids)
    n_users = int(ratings["userId"].nunique())
    uid2ix = {int(u): i for i, u in enumerate(sorted(ratings["userId"].unique()))}

    item_genre = np.zeros((n_items + 1, n_g), dtype=np.float32)
    item_year = np.zeros(n_items + 1, dtype=np.float32)
    item_year[1:] = 1995.0
    genre_sets: list[set[str]] = [set() for _ in range(n_items + 1)]
    for row in movies.itertuples(index=False):
        ix = mid2ix[int(row.movieId)]
        item_year[ix] = float(row.year)
        gs = [g for g in str(row.genres).split("|") if g and g != "(no genres listed)"]
        genre_sets[ix] = set(gs)
        for g in gs:
            item_genre[ix, g2i[g]] = 1.0

    # Offline structured attributes: top tags as a sparse item matrix
    # (stand-in for the talk's LLM-emitted item attributes; real tags.csv).
    tag_counts = tags["tag"].astype(str).str.lower().str.strip().value_counts()
    top_tag_list = list(tag_counts.head(TOP_TAGS).index)
    t2i = {t: i for i, t in enumerate(top_tag_list)}
    item_tags = np.zeros((n_items + 1, TOP_TAGS), dtype=np.float32)
    n_tag_applied = 0
    for row in tags.itertuples(index=False):
        mid = int(row.movieId)
        if mid not in mid2ix:
            continue
        key = str(row.tag).lower().strip()
        if key in t2i:
            item_tags[mid2ix[mid], t2i[key]] = 1.0
            n_tag_applied += 1

    ratings = ratings.sort_values(["userId", "timestamp", "movieId"])
    user_seq: list[list[int]] = [[] for _ in range(n_users)]
    user_ts: list[list[int]] = [[] for _ in range(n_users)]
    user_rat: list[list[float]] = [[] for _ in range(n_users)]
    for row in ratings.itertuples(index=False):
        u = uid2ix[int(row.userId)]
        ix = mid2ix[int(row.movieId)]
        user_seq[u].append(ix)
        user_ts[u].append(int(row.timestamp))
        user_rat[u].append(float(row.rating))

    return {
        "n_users": n_users,
        "n_items": n_items,
        "n_genres": n_g,
        "genres": genre_set,
        "item_genre": item_genre,
        "item_year": item_year,
        "item_tags": item_tags,
        "genre_sets": genre_sets,
        "top_tags": top_tag_list,
        "n_tag_rows": int(len(tags)),
        "n_tag_applied_top": int(n_tag_applied),
        "n_tagged_movies": int((item_tags.sum(1) > 0).sum()),
        "user_seq": user_seq,
        "user_ts": user_ts,
        "user_rat": user_rat,
        "n_ratings": int(len(ratings)),
        "n_movies_file": int(len(movies)),
        "year_med": year_med,
    }


def loo_split(D: dict, rng: np.random.Generator) -> dict:
    """Leave-one-out last item; 99 negatives the user has never rated."""
    n_u, n_i = D["n_users"], D["n_items"]
    hist, target = [], []
    hist_rat = []
    cand = np.zeros((n_u, 1 + N_NEG), dtype=np.int32)
    seen_sets = []
    for u in range(n_u):
        seq = D["user_seq"][u]
        assert len(seq) >= 20, len(seq)
        h, t = seq[:-1], seq[-1]
        hist.append(np.asarray(h, dtype=np.int32))
        hist_rat.append(np.asarray(D["user_rat"][u][:-1], dtype=np.float32))
        target.append(t)
        seen = set(seq)
        seen_sets.append(seen)
        negs = []
        while len(negs) < N_NEG:
            draw = rng.integers(1, n_i + 1, size=N_NEG * 2)
            for x in draw:
                xi = int(x)
                if xi not in seen and xi not in negs:
                    negs.append(xi)
                if len(negs) == N_NEG:
                    break
        cand[u, 0] = t
        cand[u, 1:] = np.asarray(negs, dtype=np.int32)
    return {
        "hist": hist,
        "hist_rat": hist_rat,
        "target": np.asarray(target, dtype=np.int32),
        "cand": cand,
        "seen": seen_sets,
    }


def user_profiles(D: dict, split: dict) -> dict:
    """Point-in-time user genre/tag profiles from history only (no target)."""
    n_u, n_g = D["n_users"], D["n_genres"]
    ug = np.zeros((n_u, n_g), dtype=np.float32)
    ut = np.zeros((n_u, TOP_TAGS), dtype=np.float32)
    leak_g = np.zeros((n_u, n_g), dtype=np.float32)
    n_hist = np.zeros(n_u, dtype=np.float32)
    mean_r = np.zeros(n_u, dtype=np.float32)
    last5_g = np.zeros((n_u, n_g), dtype=np.float32)
    ig, itg = D["item_genre"], D["item_tags"]
    for u in range(n_u):
        h = split["hist"][u]
        w = split["hist_rat"][u]
        n_hist[u] = len(h)
        mean_r[u] = float(w.mean())
        ug[u] = (ig[h] * w[:, None]).sum(0) / (w.sum() + 1e-6)
        ut[u] = itg[h].mean(0)
        last5_g[u] = ig[h[-5:]].mean(0)
        leak_g[u] = (ug[u] * len(h) + ig[split["target"][u]]) / (len(h) + 1)
    # Train-set item stats (exclude the 610 held-out last ratings).
    pop = np.zeros(D["n_items"] + 1, dtype=np.float32)
    sum_r = np.zeros(D["n_items"] + 1, dtype=np.float32)
    cnt_r = np.zeros(D["n_items"] + 1, dtype=np.float32)
    for u in range(n_u):
        for ix, r in zip(split["hist"][u], split["hist_rat"][u]):
            pop[ix] += 1.0
            sum_r[ix] += r
            cnt_r[ix] += 1.0
    item_mean = np.divide(sum_r, np.maximum(cnt_r, 1.0))
    global_mean = float(sum_r.sum() / max(cnt_r.sum(), 1.0))
    leak_pop = pop.copy()
    for t in split["target"]:
        leak_pop[t] += 1.0
    return {
        "user_genre": ug,
        "user_tags": ut,
        "leak_genre": leak_g,
        "last5_genre": last5_g,
        "n_hist": n_hist,
        "mean_r": mean_r,
        "pop": pop,
        "leak_pop": leak_pop,
        "item_mean": item_mean,
        "global_mean": global_mean,
        "log_pop": np.log1p(pop),
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def rank_of_positive(scores: np.ndarray) -> np.ndarray:
    """scores [U, 1+N_NEG], column 0 is the held-out positive. 1-based rank."""
    order = np.argsort(-scores, axis=1, kind="mergesort")
    return (order == 0).argmax(axis=1) + 1


def metrics_from_ranks(ranks: np.ndarray) -> dict:
    out = {"mrr": float(np.mean(1.0 / ranks))}
    for k in K_LIST:
        hit = ranks <= k
        out[f"recall@{k}"] = float(np.mean(hit))
        ndcg = np.zeros(len(ranks), dtype=np.float64)
        ndcg[hit] = 1.0 / np.log2(ranks[hit] + 1.0)
        out[f"ndcg@{k}"] = float(ndcg.mean())
    return out


def ild_of_lists(lists: np.ndarray, genre_sets: list[set[str]]) -> float:
    """Mean pairwise 1 - Jaccard(genres) over each row's item ids."""
    vals = []
    for row in lists:
        ids = [int(x) for x in row]
        acc, n = 0.0, 0
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = genre_sets[ids[i]], genre_sets[ids[j]]
                union = a | b
                sim = 1.0 if not union else len(a & b) / len(union)
                acc += 1.0 - sim
                n += 1
        if n:
            vals.append(acc / n)
    return float(np.mean(vals)) if vals else 0.0


def eval_method(name: str, scores: np.ndarray, cand: np.ndarray,
                genre_sets: list[set[str]]) -> dict:
    ranks = rank_of_positive(scores)
    m = metrics_from_ranks(ranks)
    top_idx = np.argsort(-scores, axis=1)[:, :10]
    top_items = np.take_along_axis(cand, top_idx, axis=1)
    m["ild@10"] = ild_of_lists(top_items, genre_sets)
    m["mean_rank"] = float(ranks.mean())
    m["name"] = name
    return m


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def score_popularity(P: dict, cand: np.ndarray, leak: bool = False) -> np.ndarray:
    pop = P["leak_pop"] if leak else P["pop"]
    return pop[cand]


def score_bag(profiles: np.ndarray, item_genre: np.ndarray, cand: np.ndarray,
              tag_prof: np.ndarray | None = None,
              item_tags: np.ndarray | None = None) -> np.ndarray:
    cg = item_genre[cand]  # [U, C, G]
    un = profiles / (np.linalg.norm(profiles, axis=1, keepdims=True) + 1e-6)
    cn = cg / (np.linalg.norm(cg, axis=2, keepdims=True) + 1e-6)
    cos = (un[:, None, :] * cn).sum(-1)
    if tag_prof is not None and item_tags is not None:
        ct = item_tags[cand]
        tn = tag_prof / (np.linalg.norm(tag_prof, axis=1, keepdims=True) + 1e-6)
        tt = ct / (np.linalg.norm(ct, axis=2, keepdims=True) + 1e-6)
        cos = 0.75 * cos + 0.25 * (tn[:, None, :] * tt).sum(-1)
    return cos.astype(np.float64)


def lgb_ranker(D: dict, split: dict, P: dict, rng: np.random.Generator) -> np.ndarray:
    """Era-1 hand-built features + LightGBM. Point-in-time history only."""
    n_u = D["n_users"]
    ig, itg, iy = D["item_genre"], D["item_tags"], D["item_year"]
    rows, labels, groups = [], [], []
    for u in range(n_u):
        h = split["hist"][u]
        if len(h) < 6:
            continue
        # Last 5 history items as positives; 3 negs each. Features from prefix.
        pos = h[-5:]
        prefix = h[:-5] if len(h) > 5 else h[:1]
        pg = ig[prefix].mean(0)
        pt = itg[prefix].mean(0)
        p5 = ig[prefix[-5:]].mean(0) if len(prefix) else pg
        seen = split["seen"][u]
        negs = []
        while len(negs) < 15:
            draw = rng.integers(1, D["n_items"] + 1, size=32)
            for x in draw:
                xi = int(x)
                if xi not in seen:
                    negs.append(xi)
                if len(negs) == 15:
                    break
        items = list(pos) + negs
        ys = [1] * len(pos) + [0] * len(negs)
        last = int(h[-1])
        for it, y in zip(items, ys):
            g = ig[it]
            t = itg[it]
            g_n = np.linalg.norm(pg) * np.linalg.norm(g) + 1e-6
            t_n = np.linalg.norm(pt) * np.linalg.norm(t) + 1e-6
            l5_n = np.linalg.norm(p5) * np.linalg.norm(g) + 1e-6
            rows.append([
                P["log_pop"][it],
                P["item_mean"][it],
                P["mean_r"][u],
                np.log1p(P["n_hist"][u]),
                float(pg @ g) / g_n,
                float(p5 @ g) / l5_n,
                float(pt @ t) / t_n,
                (iy[it] - 1990.0) / 30.0,
                float(ig[last] @ g),
                float(it == last),
            ])
            labels.append(y)
        groups.append(len(items))
    X = np.asarray(rows, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    dtrain = lgb.Dataset(X, label=y, group=groups)
    params = dict(
        objective="lambdarank", metric="ndcg", ndcg_eval_at=[10],
        learning_rate=0.08, num_leaves=16, min_child_samples=12,
        verbosity=-1, seed=SEED, num_threads=3,
        force_row_wise=True,
    )
    booster = lgb.train(params, dtrain, num_boost_round=50)
    # Eval features for the 100-candidate lists (history = full train hist).
    cand = split["cand"]
    U, C = cand.shape
    cg = ig[cand]
    ct = itg[cand]
    cy = iy[cand]
    last_ids = np.array([int(split["hist"][u][-1]) for u in range(U)])
    last_g = ig[last_ids]
    pg = P["user_genre"]
    p5 = P["last5_genre"]
    pt = P["user_tags"]
    g_n = (np.linalg.norm(pg, axis=1, keepdims=True) *
           np.linalg.norm(cg, axis=2) + 1e-6)
    l5_n = (np.linalg.norm(p5, axis=1, keepdims=True) *
            np.linalg.norm(cg, axis=2) + 1e-6)
    t_n = (np.linalg.norm(pt, axis=1, keepdims=True) *
           np.linalg.norm(ct, axis=2) + 1e-6)
    feat = np.stack([
        P["log_pop"][cand],
        P["item_mean"][cand],
        np.broadcast_to(P["mean_r"][:, None], (U, C)),
        np.broadcast_to(np.log1p(P["n_hist"])[:, None], (U, C)),
        (pg[:, None, :] * cg).sum(-1) / g_n,
        (p5[:, None, :] * cg).sum(-1) / l5_n,
        (pt[:, None, :] * ct).sum(-1) / t_n,
        (cy - 1990.0) / 30.0,
        (last_g[:, None, :] * cg).sum(-1),
        (cand == last_ids[:, None]).astype(np.float32),
    ], axis=-1).astype(np.float32)
    pred = booster.predict(feat.reshape(-1, feat.shape[-1]))
    return pred.reshape(U, C)


class TwoTower(nn.Module):
    def __init__(self, n_users: int, n_items: int, n_genres: int, n_tags: int,
                 dim: int = DIM, use_persona: bool = True):
        super().__init__()
        self.use_persona = use_persona
        self.user = nn.Embedding(n_users, dim)
        self.item = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.item_bias = nn.Embedding(n_items + 1, 1, padding_idx=0)
        self.ug = nn.Linear(n_genres, dim, bias=False)
        self.ut = nn.Linear(n_tags, dim, bias=False)
        self.ig = nn.Linear(n_genres, dim, bias=False)
        nn.init.normal_(self.user.weight, std=0.05)
        nn.init.normal_(self.item.weight, std=0.05)
        nn.init.zeros_(self.item.weight[0])
        nn.init.zeros_(self.item_bias.weight)

    def user_vec(self, uid, persona_g, persona_t):
        h = self.user(uid)
        if self.use_persona:
            h = h + 0.5 * self.ug(persona_g) + 0.25 * self.ut(persona_t)
        return h

    def item_vec(self, iid, igenre):
        return self.item(iid) + 0.5 * self.ig(igenre)

    def score(self, uv, iv, iid):
        return (uv * iv).sum(-1) + self.item_bias(iid).squeeze(-1)


def train_two_tower(D: dict, split: dict, P: dict, use_persona: bool,
                    epochs: int, rng: np.random.Generator) -> TwoTower:
    n_u, n_i = D["n_users"], D["n_items"]
    pairs_u, pairs_i = [], []
    for u in range(n_u):
        h = split["hist"][u]
        # Subsample long histories so CF still sees recency without 100k pairs.
        take = h[-80:] if len(h) > 80 else h
        for it in take:
            pairs_u.append(u)
            pairs_i.append(int(it))
    pairs_u = np.asarray(pairs_u, dtype=np.int64)
    pairs_i = np.asarray(pairs_i, dtype=np.int64)
    model = TwoTower(n_u, n_i, D["n_genres"], TOP_TAGS, DIM, use_persona)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    model.train()
    persona_g = torch.from_numpy(P["user_genre"])
    persona_t = torch.from_numpy(P["user_tags"])
    igenre = torch.from_numpy(D["item_genre"])
    n = len(pairs_u)
    bs = 2048
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            uid = torch.from_numpy(pairs_u[idx])
            pos = torch.from_numpy(pairs_i[idx])
            neg = torch.randint(1, n_i + 1, (len(idx),))
            uv = model.user_vec(uid, persona_g[uid], persona_t[uid])
            ip = model.item_vec(pos, igenre[pos])
            inn = model.item_vec(neg, igenre[neg])
            loss = -F.logsigmoid(
                model.score(uv, ip, pos) - model.score(uv, inn, neg)
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def score_two_tower(model: TwoTower, D: dict, split: dict, P: dict) -> np.ndarray:
    cand = split["cand"]
    U, C = cand.shape
    uid = torch.arange(U)
    uv = model.user_vec(uid, torch.from_numpy(P["user_genre"]),
                        torch.from_numpy(P["user_tags"]))
    iid = torch.from_numpy(cand.astype(np.int64))
    iv = model.item_vec(iid, torch.from_numpy(D["item_genre"][cand]))
    dots = (uv[:, None, :] * iv).sum(-1)
    bias = model.item_bias(iid).squeeze(-1)
    return (dots + bias).cpu().numpy()


class GRU4Rec(nn.Module):
    def __init__(self, n_items: int, dim: int = DIM, hidden: int = 32):
        super().__init__()
        self.item = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.item_bias = nn.Embedding(n_items + 1, 1, padding_idx=0)
        self.gru = nn.GRU(dim, hidden, batch_first=True)
        self.proj = nn.Linear(hidden, dim)
        nn.init.normal_(self.item.weight, std=0.05)
        nn.init.zeros_(self.item.weight[0])
        nn.init.zeros_(self.item_bias.weight)

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        x = self.item(seq)
        out, h = self.gru(x)
        return self.proj(h.squeeze(0))

    def score_items(self, h: torch.Tensor, iid: torch.Tensor) -> torch.Tensor:
        return (h * self.item(iid)).sum(-1) + self.item_bias(iid).squeeze(-1)


def pack_hist(hist: list[np.ndarray], max_len: int = SEQ_LEN) -> np.ndarray:
    U = len(hist)
    seq = np.zeros((U, max_len), dtype=np.int64)
    for u, h in enumerate(hist):
        take = h[-max_len:]
        seq[u, max_len - len(take):] = take
    return seq


def train_gru(D: dict, split: dict, epochs: int, rng: np.random.Generator) -> GRU4Rec:
    n_i = D["n_items"]
    seqs, pos = [], []
    for h in split["hist"]:
        if len(h) < 3:
            continue
        # Last 24 next-item steps — sequential signal without 100k padded rows.
        start = max(1, len(h) - 24)
        for t in range(start, len(h)):
            prefix = h[max(0, t - SEQ_LEN):t]
            pad = np.zeros(SEQ_LEN, dtype=np.int64)
            pad[SEQ_LEN - len(prefix):] = prefix
            seqs.append(pad)
            pos.append(int(h[t]))
    seqs = np.asarray(seqs, dtype=np.int64)
    pos = np.asarray(pos, dtype=np.int64)
    model = GRU4Rec(n_i, DIM, 32)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    model.train()
    n = len(pos)
    bs = 512
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            seq = torch.from_numpy(seqs[idx])
            p = torch.from_numpy(pos[idx])
            neg = torch.randint(1, n_i + 1, (len(idx),))
            h = model.encode(seq)
            loss = -F.logsigmoid(
                model.score_items(h, p) - model.score_items(h, neg)
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def score_gru(model: GRU4Rec, split: dict) -> np.ndarray:
    seq = torch.from_numpy(pack_hist(split["hist"]))
    h = model.encode(seq)
    cand = torch.from_numpy(split["cand"].astype(np.int64))
    iv = model.item(cand)
    dots = (h[:, None, :] * iv).sum(-1)
    bias = model.item_bias(cand).squeeze(-1)
    return (dots + bias).cpu().numpy()


@torch.no_grad()
def score_gru_ablate_session(model: GRU4Rec, split: dict, last_n: int) -> np.ndarray:
    """Ablate session length: last_n=1 is 'base-ish'; last_n=SEQ_LEN is full."""
    trimmed = [h[-last_n:] for h in split["hist"]]
    seq = torch.from_numpy(pack_hist(trimmed, max_len=SEQ_LEN))
    h = model.encode(seq)
    cand = torch.from_numpy(split["cand"].astype(np.int64))
    iv = model.item(cand)
    dots = (h[:, None, :] * iv).sum(-1)
    bias = model.item_bias(cand).squeeze(-1)
    return (dots + bias).cpu().numpy()


# ---------------------------------------------------------------------------
# MMR diversity re-rank on the sampled 100-candidate lists
# ---------------------------------------------------------------------------
def _jaccard_matrix(ids: np.ndarray, item_genre: np.ndarray) -> np.ndarray:
    g = item_genre[ids]
    inter = g @ g.T
    card = g.sum(1)
    union = card[:, None] + card[None, :] - inter
    return np.divide(inter, np.maximum(union, 1.0))


def mmr_select(rel: np.ndarray, jacc: np.ndarray, lam: float, k: int) -> np.ndarray:
    """Return k indices under MMR. rel and jacc are same-length."""
    n = len(rel)
    rest = np.ones(n, dtype=bool)
    selected: list[int] = []
    for _ in range(k):
        if not selected:
            scores = np.where(rest, rel, -1e9)
        else:
            max_sim = jacc[:, selected].max(axis=1)
            scores = lam * rel - (1.0 - lam) * max_sim
            scores = np.where(rest, scores, -1e9)
        i = int(np.argmax(scores))
        selected.append(i)
        rest[i] = False
    return np.asarray(selected, dtype=np.int64)


def mmr_sweep(scores: np.ndarray, cand: np.ndarray, D: dict,
              lams: list[float], k: int = 10) -> dict:
    """MMR re-rank of the 100-candidate lists (same protocol as panel A)."""
    ig = D["item_genre"]
    gs = D["genre_sets"]
    U = scores.shape[0]
    out = {"lam": lams, "ndcg@10": [], "recall@10": [], "ild@10": [],
           "protocol": "sampled_100_mmr_top10"}
    z = (scores - scores.mean(1, keepdims=True)) / (scores.std(1, keepdims=True) + 1e-6)
    for lam in lams:
        ndcgs = np.zeros(U)
        recs = np.zeros(U)
        ilds = np.zeros(U)
        for u in range(U):
            ids = cand[u]
            jacc = _jaccard_matrix(ids, ig)
            pick_idx = mmr_select(z[u], jacc, lam, k)
            picked = ids[pick_idx]
            ilds[u] = ild_of_lists(picked.reshape(1, -1), gs)
            # column 0 is the held-out positive
            if ids[0] in picked:
                rank = int(np.where(picked == ids[0])[0][0]) + 1
                recs[u] = 1.0
                ndcgs[u] = 1.0 / np.log2(rank + 1.0)
        out["ndcg@10"].append(float(ndcgs.mean()))
        out["recall@10"].append(float(recs.mean()))
        out["ild@10"].append(float(ilds.mean()))
    return out


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def draw_figure(M: dict, out: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.titlesize": 11.2, "axes.titleweight": "bold",
        "axes.labelsize": 9, "axes.labelweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.55,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": "#1b1f24", "axes.labelcolor": "#1b1f24",
        "xtick.color": "#1b1f24", "ytick.color": "#1b1f24",
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.7), dpi=170,
                             layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.12, h_pad=0.16, wspace=0.08, hspace=0.10)
    fig.suptitle(
        "Personalization eras on MovieLens Latest Small   ·   "
        "610 users  ·  100,836 ratings  ·  leave-one-out + 99 negatives",
        fontsize=13.4, fontweight="bold", color="#1b1f24",
    )

    methods = M["methods"]
    names = [m["label"] for m in methods]
    colors = [m["color"] for m in methods]
    x = np.arange(len(names))
    w = 0.24

    # A — ranking quality
    ax = axes[0, 0]
    rec = [m["recall@10"] for m in methods]
    ndc = [m["ndcg@10"] for m in methods]
    mrr = [m["mrr"] for m in methods]
    b1 = ax.bar(x - w, rec, w, label="Recall@10", color="#0072B2", edgecolor="white")
    b2 = ax.bar(x, ndc, w, label="NDCG@10", color="#009E73", edgecolor="white")
    b3 = ax.bar(x + w, mrr, w, label="MRR", color="#E69F00", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.4)
    ax.set_ylabel("Score")
    ax.set_ylim(0, max(rec + ndc + mrr) * 1.34)
    ax.set_title("A   Next-item ranking  ·  sampled protocol", pad=8)
    ax.legend(frameon=True, framealpha=0.95, edgecolor="#e5e7eb",
              fontsize=8, loc="upper left", ncol=3, borderpad=0.4)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=6.3,
                    color="#1b1f24")
    ax.set_axisbelow(True)

    # B — context ablation
    ax = axes[0, 1]
    abl = M["ablation"]
    alabels = [a["label"] for a in abl]
    ax_x = np.arange(len(alabels))
    w2 = 0.34
    r10 = [a["recall@10"] for a in abl]
    n10 = [a["ndcg@10"] for a in abl]
    c_r, c_n = "#56B4E9", "#D55E00"
    br = ax.bar(ax_x - w2 / 2, r10, w2, label="Recall@10", color=c_r, edgecolor="white")
    bn = ax.bar(ax_x + w2 / 2, n10, w2, label="NDCG@10", color=c_n, edgecolor="white")
    ax.set_xticks(ax_x)
    ax.set_xticklabels(alabels, fontsize=8.6)
    ax.set_ylabel("Score")
    ax.set_ylim(0, max(r10 + n10) * 1.28)
    ax.set_title("B   Context ablation  ·  base → +persona → +session", pad=8)
    ax.legend(frameon=True, framealpha=0.95, edgecolor="#e5e7eb",
              fontsize=8, loc="upper left")
    for bars in (br, bn):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=7.4,
                    fontweight="bold")
    ax.set_axisbelow(True)

    # C — MMR trade-off
    ax = axes[1, 0]
    sw = M["mmr"]
    lam = np.asarray(sw["lam"], dtype=float)
    ax.plot(lam, sw["ndcg@10"], color="#0072B2", marker="o", lw=2.1,
            markersize=7, label="NDCG@10")
    ax.set_xlabel("MMR  λ   (1 = pure relevance,  0 = pure diversity)")
    ax.set_ylabel("NDCG@10", color="#0072B2")
    ax.tick_params(axis="y", labelcolor="#0072B2")
    y0, y1 = min(sw["ndcg@10"]), max(sw["ndcg@10"])
    ax.set_ylim(y0 - 0.02, y1 + 0.08)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(lam, sw["ild@10"], color="#7B2D8E", marker="s", lw=2.1,
             markersize=7, label="Intra-list diversity @10")
    ax2.set_ylabel("Intra-list diversity  (1 − Jaccard genres)", color="#7B2D8E")
    ax2.tick_params(axis="y", labelcolor="#7B2D8E")
    i0, i1 = min(sw["ild@10"]), max(sw["ild@10"])
    ax2.set_ylim(i0 - 0.08, i1 + 0.02)
    ax.set_title("C   Diversity re-rank  ·  GRU4Rec 100-cand. → MMR@10", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, framealpha=0.95,
              edgecolor="#e5e7eb", fontsize=8, loc="upper right")
    ax.set_xlim(lam.min() - 0.05, lam.max() + 0.05)
    ax.set_axisbelow(True)

    # D — leakage / point-in-time
    ax = axes[1, 1]
    leak = M["leakage"]
    labs = ["Popularity\nNDCG@10", "Bag-of-history\nNDCG@10",
            "Bag-of-history\nRecall@10"]
    clean_v = [leak["pop_clean"]["ndcg@10"], leak["bag_clean"]["ndcg@10"],
               leak["bag_clean"]["recall@10"]]
    leak_v = [leak["pop_leak"]["ndcg@10"], leak["bag_leak"]["ndcg@10"],
              leak["bag_leak"]["recall@10"]]
    xx = np.arange(len(labs))
    w3 = 0.34
    bc = ax.bar(xx - w3 / 2, clean_v, w3, label="Point-in-time (history < target)",
                color="#1f6aa5", edgecolor="white")
    bl = ax.bar(xx + w3 / 2, leak_v, w3, label="Leaky (target in profile / counts)",
                color="#C44E52", edgecolor="white")
    ax.set_xticks(xx)
    ax.set_xticklabels(labs, fontsize=8.3)
    ax.set_ylabel("Score")
    infl = leak["bag_leak"]["ndcg@10"] - leak["bag_clean"]["ndcg@10"]
    ax.set_ylim(0, max(clean_v + leak_v) * 1.32)
    ax.set_title(
        f"D   Point-in-time joins  ·  bag NDCG@10 leakage {infl:+.3f}",
        pad=8,
    )
    ax.legend(frameon=True, framealpha=0.95, edgecolor="#e5e7eb",
              fontsize=7.8, loc="upper left")
    for bar in list(bc) + list(bl):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                f"{h:.3f}", ha="center", va="bottom", fontsize=7.4,
                fontweight="bold")
    ax.set_axisbelow(True)

    fig.text(
        0.5, 0.004,
        "MovieLens Latest Small (GroupLens, Harper & Konstan 2015)  ·  "
        f"{SOURCE_URL}  ·  tags.csv = offline structured attributes (no LLM API)  ·  "
        "Borar & Krishnan, PyData Global 2026",
        ha="center", va="bottom", fontsize=7.2, color="#4b5563",
    )
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    print("loading MovieLens Latest Small …")
    D = load_movielens()
    split = loo_split(D, rng)
    P = user_profiles(D, split)
    gs = D["genre_sets"]
    cand = split["cand"]

    # Sanity: target never in history; candidate[0] is the target.
    for u in range(D["n_users"]):
        assert split["target"][u] not in set(split["hist"][u].tolist())
        assert cand[u, 0] == split["target"][u]
        assert split["target"][u] not in cand[u, 1:]

    print("scoring popularity + bag-of-history …")
    s_pop = score_popularity(P, cand, leak=False)
    s_pop_leak = score_popularity(P, cand, leak=True)
    s_bag = score_bag(P["user_genre"], D["item_genre"], cand,
                      P["user_tags"], D["item_tags"])
    s_bag_noleak_check = score_bag(P["user_genre"], D["item_genre"], cand)
    s_bag_leak = score_bag(P["leak_genre"], D["item_genre"], cand)

    print("training LightGBM ranker …")
    s_lgb = lgb_ranker(D, split, P, rng)

    print("training two-tower (base, no persona) …")
    tt_base = train_two_tower(D, split, P, use_persona=False, epochs=6, rng=rng)
    s_tt_base = score_two_tower(tt_base, D, split, P)

    print("training two-tower + persona (genres/tags) …")
    tt_per = train_two_tower(D, split, P, use_persona=True, epochs=6, rng=rng)
    s_tt = score_two_tower(tt_per, D, split, P)

    print("training GRU4Rec sequential …")
    gru = train_gru(D, split, epochs=7, rng=rng)
    s_gru = score_gru(gru, split)
    s_gru_last1 = score_gru_ablate_session(gru, split, last_n=1)

    m_pop = eval_method("popularity", s_pop, cand, gs)
    m_bag = eval_method("bag", s_bag, cand, gs)
    m_lgb = eval_method("lightgbm", s_lgb, cand, gs)
    m_tt = eval_method("two_tower", s_tt, cand, gs)
    m_gru = eval_method("gru4rec", s_gru, cand, gs)
    m_tt_base = eval_method("two_tower_base", s_tt_base, cand, gs)
    m_gru_last1 = eval_method("gru_last1", s_gru_last1, cand, gs)
    m_pop_leak = eval_method("pop_leak", s_pop_leak, cand, gs)
    m_bag_leak = eval_method("bag_leak", s_bag_leak, cand, gs)
    m_bag_genre_only = eval_method("bag_genre", s_bag_noleak_check, cand, gs)

    print("MMR sweep on sampled 100-candidate GRU lists …")
    lams = [0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
    mmr = mmr_sweep(s_gru, cand, D, lams, k=10)

    # Persona-only score: bag of long-term profile (for ablation table).
    m_persona = m_tt  # two-tower + persona
    # +session is GRU4Rec (order-aware last-N).
    # base is ID two-tower.

    methods = [
        {"key": "popularity", "label": "Popularity", "color": PAL["pop"], **m_pop},
        {"key": "bag", "label": "Bag-of-history", "color": PAL["bag"], **m_bag},
        {"key": "lightgbm", "label": "LightGBM", "color": PAL["lgb"], **m_lgb},
        {"key": "two_tower", "label": "Two-tower", "color": PAL["tt"], **m_tt},
        {"key": "gru4rec", "label": "GRU4Rec", "color": PAL["gru"], **m_gru},
    ]
    ablation = [
        {"key": "base", "label": "Base\n(ID two-tower)", **m_tt_base},
        {"key": "persona", "label": "+ persona\n(genres + tags.csv)", **m_persona},
        {"key": "session", "label": "+ session\n(GRU last-20)", **m_gru},
    ]

    # Head / tail of the held-out item (train popularity). Popularity is a
    # blockbuster contest; bag-of-history (persona) is what helps the tail —
    # the talk's "semantic similarity / popularity is not user value".
    pop_tgt = P["pop"][split["target"]]
    head = pop_tgt >= np.quantile(P["pop"][P["pop"] > 0], 0.90)
    tail = ~head
    def _r10(scores, mask):
        return float(np.mean(rank_of_positive(scores[mask]) <= 10))
    head_tail = {
        "n_head": int(head.sum()),
        "n_tail": int(tail.sum()),
        "pop_threshold": float(np.quantile(P["pop"][P["pop"] > 0], 0.90)),
        "recall@10_head": {k: _r10(s, head) for k, s in {
            "popularity": s_pop, "bag": s_bag, "lightgbm": s_lgb,
            "two_tower": s_tt, "gru4rec": s_gru,
        }.items()},
        "recall@10_tail": {k: _r10(s, tail) for k, s in {
            "popularity": s_pop, "bag": s_bag, "lightgbm": s_lgb,
            "two_tower": s_tt, "gru4rec": s_gru,
        }.items()},
    }

    # Assertions — real ranking, point-in-time, and the talk's leakage point.
    print("\n=== leave-one-out sampled metrics ===")
    for m in methods:
        print(f"  {m['label']:16s}  R@10={m['recall@10']:.3f}  "
              f"NDCG@10={m['ndcg@10']:.3f}  MRR={m['mrr']:.3f}  "
              f"ILD@10={m['ild@10']:.3f}")
    print("ablation R@10:", {a["key"]: round(a["recall@10"], 3) for a in ablation})
    print("head/tail R@10", head_tail["recall@10_head"], head_tail["recall@10_tail"])

    assert 0.0 <= m_pop["recall@10"] <= 1.0
    assert m_lgb["recall@10"] >= m_pop["recall@10"] - 0.005, (
        m_lgb["recall@10"], m_pop["recall@10"]
    )
    assert m_tt["recall@10"] > m_tt_base["recall@10"] + 0.02, (
        m_tt["recall@10"], m_tt_base["recall@10"]
    )
    assert m_gru["recall@10"] > 0.20  # well above random 0.10 on 100 candidates
    assert m_bag_leak["ndcg@10"] > m_bag_genre_only["ndcg@10"] + 0.01, (
        m_bag_leak["ndcg@10"], m_bag_genre_only["ndcg@10"]
    )
    assert head_tail["recall@10_tail"]["bag"] > head_tail["recall@10_tail"]["popularity"]
    assert mmr["ild@10"][0] >= mmr["ild@10"][-1] - 1e-9  # more diversity at low λ
    runtime = time.perf_counter() - t0
    assert runtime < 85.0, runtime

    png = ART / "row18_ai_personalization.png"
    payload = {
        "methods": methods,
        "ablation": ablation,
        "mmr": mmr,
        "leakage": {
            "pop_clean": m_pop,
            "pop_leak": m_pop_leak,
            "bag_clean": m_bag_genre_only,
            "bag_leak": m_bag_leak,
        },
    }
    draw_figure(payload, png)
    assert png.exists() and png.stat().st_size > 20_000, png.stat().st_size

    metrics = {
        "talk": {
            "speakers": ["Sheetal Borar", "Niharika Krishnan"],
            "title": "Personalization in the Era of AI — What happens to feature engineering?",
            "event": "PyData Global 2026",
            "video": "https://www.youtube.com/watch?v=ZFWtUqzZagc",
        },
        "dataset": {
            "name": "MovieLens Latest Small",
            "source": SOURCE_URL,
            "citation": "Harper & Konstan, ACM TiiS 2015",
            "path": str(DATA),
            "n_ratings": D["n_ratings"],
            "n_users": D["n_users"],
            "n_movies_file": D["n_movies_file"],
            "n_items_indexed": D["n_items"],
            "n_tag_rows": D["n_tag_rows"],
            "n_tagged_movies_top40": D["n_tagged_movies"],
            "n_genres": D["n_genres"],
            "genres": D["genres"],
            "top_tags_used": D["top_tags"],
            "real_not_synthetic": True,
        },
        "protocol": {
            "split": "leave-one-out last rating per user (time-ordered)",
            "negatives": N_NEG,
            "k": list(K_LIST),
            "point_in_time": "user history and train-set item stats exclude the target",
            "llm_item_tags": (
                "tags.csv top-40 tags + genre/year parse used as offline "
                "structured attributes; no LLM API in this environment"
            ),
        },
        "methods": {
            m["key"]: {k: v for k, v in m.items() if k not in {"color", "label"}}
            for m in methods
        },
        "ablation": {
            a["key"]: {k: v for k, v in a.items() if k != "label"}
            for a in ablation
        },
        "ablation_session_length": {
            "gru_last_1": m_gru_last1,
            "gru_last_20": m_gru,
        },
        "leakage": {
            "popularity_train_only": {k: m_pop[k] for k in
                                      ("recall@10", "ndcg@10", "mrr")},
            "popularity_including_test": {k: m_pop_leak[k] for k in
                                          ("recall@10", "ndcg@10", "mrr")},
            "bag_point_in_time": {k: m_bag_genre_only[k] for k in
                                  ("recall@10", "ndcg@10", "mrr")},
            "bag_target_in_profile": {k: m_bag_leak[k] for k in
                                      ("recall@10", "ndcg@10", "mrr")},
            "bag_ndcg10_inflation": float(
                m_bag_leak["ndcg@10"] - m_bag_genre_only["ndcg@10"]
            ),
        },
        "mmr": mmr,
        "head_tail": head_tail,
        "hybrid_note": (
            "Fresh numeric signals (popularity, mean rating) in LightGBM; "
            "sequences learned by GRU4Rec; sparse tags.csv as offline labels; "
            "stock/delivery are toy-level explicit rules in level1_toy.py."
        ),
        "runtime_s": round(runtime, 3),
        "artifacts": {
            "metrics": str(ART / "level2_metrics.json"),
            "png": str(png),
        },
        "assertions": {
            "lightgbm_matches_or_beats_popularity": (
                m_lgb["recall@10"] >= m_pop["recall@10"] - 0.005
            ),
            "persona_lifts_two_tower": m_tt["recall@10"] > m_tt_base["recall@10"],
            "gru_beats_random": m_gru["recall@10"] > 0.20,
            "leaky_bag_inflates_ndcg": m_bag_leak["ndcg@10"] > m_bag_genre_only["ndcg@10"],
            "bag_beats_pop_on_tail": (
                head_tail["recall@10_tail"]["bag"]
                > head_tail["recall@10_tail"]["popularity"]
            ),
            "mmr_low_lambda_more_diverse": mmr["ild@10"][0] >= mmr["ild@10"][-1],
            "n_users_610": D["n_users"] == 610,
            "n_ratings_100836": D["n_ratings"] == 100_836,
        },
    }
    (ART / "level2_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\n=== leave-one-out sampled metrics ===")
    for m in methods:
        print(f"  {m['label']:16s}  R@10={m['recall@10']:.3f}  "
              f"NDCG@10={m['ndcg@10']:.3f}  MRR={m['mrr']:.3f}  "
              f"ILD@10={m['ild@10']:.3f}")
    print("ablation:",
          {a["key"]: round(a["recall@10"], 3) for a in ablation})
    print("leakage bag NDCG", m_bag_genre_only["ndcg@10"], "→",
          m_bag_leak["ndcg@10"])
    print(f"wrote {png}  runtime={runtime:.2f}s")


if __name__ == "__main__":
    main()
