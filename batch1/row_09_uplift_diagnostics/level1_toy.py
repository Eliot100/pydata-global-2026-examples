#!/usr/bin/env python3
"""Level 1 — four customer quadrants vs multi-arm LightGBM T-learner.

Talk: Avik Basu & Beata Luczywek, "What Your Uplift Curve Isn't Telling You"
(PyData Global 2026). 20k-row 4-arm synthetic RCT. Propensity targeting wastes
budget on sure-things; the T-learner targets persuadables and spares sleeping dogs.

Run: python level1_toy.py
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import train_test_split

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
N, SEED, COST = 20_000, 42, 1.50
ARMS = ("control", "discount", "shipping", "loyalty")
OFFER = ARMS[1:]
TYPES = ("persuadable", "sure_thing", "lost_cause", "sleeping_dog")
ARM_IX = {a: i for i, a in enumerate(ARMS)}
LGB = dict(n_estimators=40, num_leaves=8, min_child_samples=40,
           learning_rate=0.1, verbosity=-1, n_jobs=1, random_state=SEED)


def simulate(n=N, seed=SEED):
    rng = np.random.default_rng(seed)
    t = rng.choice(np.array(TYPES), n, p=[0.30, 0.25, 0.28, 0.17])
    pref = rng.integers(0, 3, n)
    recency, history = rng.integers(1, 13, n).astype(float), np.clip(rng.lognormal(3.4, 0.55, n), 10, 400)
    noise = rng.normal(0, 0.12, (n, 4))
    X = np.column_stack([
        recency, history,
        (t == "persuadable") + noise[:, 0], (t == "sure_thing") + noise[:, 1],
        (t == "lost_cause") + noise[:, 2], (t == "sleeping_dog") + noise[:, 3],
        pref.astype(float),
    ])
    price = np.clip(34.0 + 0.09 * history + rng.normal(0, 3.5, n), 16.0, 110.0)
    p = np.zeros((n, 4))
    p[:, 0] = np.where(t == "sure_thing", 0.92, np.where(t == "sleeping_dog", 0.82,
               np.where(t == "persuadable", 0.05, 0.03)))
    for j, _ in enumerate(OFFER):
        base = np.where(t == "sure_thing", 0.92, np.where(t == "sleeping_dog", 0.10,
               np.where(t == "persuadable", 0.42, 0.03)))
        p[:, j + 1] = np.clip(base + 0.38 * ((t == "persuadable") & (pref == j)), 0.0, 0.97)
    buy = rng.random((n, 4)) < p
    disc = np.array([0.0, 0.20, 0.0, 0.05])
    ship = np.array([0.0, 0.0, 5.0, 0.0])
    Y = buy * price[:, None] * (1.0 - disc) - ship * buy
    assigned = rng.choice(np.array(ARMS), n)
    y_obs = Y[np.arange(n), np.fromiter((ARM_IX[a] for a in assigned), np.int8, n)]
    return X, t, assigned, y_obs, Y


def fit_t(X, y, a):
    models = []
    for arm in ARMS:
        m = lgb.LGBMRegressor(**LGB)
        m.fit(X[a == arm], y[a == arm])
        models.append(m)
    return models


def recommend(models, X, cost=COST):
    mu = np.column_stack([m.predict(X) for m in models])
    tau = mu[:, 1:] - mu[:, [0]]
    rec = np.array(OFFER)[tau.argmax(1)]
    best = tau.max(1)
    rec = np.where(best > cost, rec, "control")
    return rec, best


def eval_policy(Y, rec, types, idx):
    cols = np.fromiter((ARM_IX[a] for a in rec), np.int8, len(rec))
    incr = Y[idx, cols] - Y[idx, 0] - COST * (rec != "control")
    tgt = rec != "control"
    mix = {k: float(np.mean(types[idx][tgt] == k)) if tgt.any() else 0.0 for k in TYPES}
    return float(incr.mean()), int(tgt.sum()), mix


def pack(incr, n_tgt, mix, extra=None):
    d = {"n_targeted": n_tgt, "net_incremental_usd_per_customer": incr, **{f"share_{k}": mix[k] for k in TYPES}}
    if extra:
        d.update(extra)
    return d


def main():
    X, types, assigned, y_obs, Y = simulate()
    idx = np.arange(N)
    tr, ho = train_test_split(idx, test_size=0.4, random_state=SEED, stratify=assigned)
    models = fit_t(X[tr], y_obs[tr], assigned[tr])
    rec_u, tau = recommend(models, X[ho])
    prop = lgb.LGBMRegressor(**LGB)
    prop.fit(X[tr], y_obs[tr])
    rec_p = np.where(prop.predict(X[ho]) >= np.quantile(prop.predict(X[ho]), 0.60), "discount", "control")
    u_incr, u_n, u_mix = eval_policy(Y, rec_u, types, ho)
    p_incr, p_n, p_mix = eval_policy(Y, rec_p, types, ho)
    always = {a: eval_policy(Y, np.full(len(ho), a), types, ho)[0] for a in OFFER}
    summary = {
        "talk": "Avik Basu & Beata Luczywek — What Your Uplift Curve Isn't Telling You",
        "n_customers": N, "n_holdout": int(len(ho)), "seed": SEED,
        "arms": list(ARMS), "contact_cost_usd": COST,
        "offer_costs": {"discount": "20% of order", "shipping": "$5 per order", "loyalty": "5% of order"},
        "quadrants": {
            "persuadable": "buy only with the offer — the only group worth contacting",
            "sure_thing": "buy anyway — propensity models waste budget targeting them",
            "lost_cause": "never buy — contact cost is pure waste",
            "sleeping_dog": "buy unless contacted — outreach destroys revenue",
        },
        "holdout_type_share": {k: float(np.mean(types[ho] == k)) for k in TYPES},
        "propensity_top40_discount": pack(p_incr, p_n, p_mix),
        "tlearner": pack(u_incr, u_n, u_mix, {"mean_predicted_tau_targeted": float(tau[rec_u != "control"].mean()) if u_n else 0.0}),
        "always_offer_net_incremental_usd_per_customer": always,
        "tlearner_beats_propensity": bool(u_incr > p_incr),
        "propensity_sure_thing_share_gt_tlearner": bool(p_mix["sure_thing"] > u_mix["sure_thing"]),
        "lesson": ("Propensity ranks high-baseline sure-things and some sleeping dogs; "
                   "the T-learner takes argmax_a tau_a(x) only if max tau > $1.50, else no_offer."),
    }
    (ART / "level1_summary.json").write_text(json.dumps(summary, indent=2))
    print("=== Level 1: propensity wastes spend on sure-things; T-learner targets persuadables ===")
    print(f"propensity  n={p_n:5d}  sure={p_mix['sure_thing']:.2%}  persuadable={p_mix['persuadable']:.2%}  "
          f"sleeping={p_mix['sleeping_dog']:.2%}  net=${p_incr:+.3f}/cust")
    print(f"T-learner   n={u_n:5d}  sure={u_mix['sure_thing']:.2%}  persuadable={u_mix['persuadable']:.2%}  "
          f"sleeping={u_mix['sleeping_dog']:.2%}  net=${u_incr:+.3f}/cust")
    print(f"always      discount=${always['discount']:+.3f}  shipping=${always['shipping']:+.3f}  "
          f"loyalty=${always['loyalty']:+.3f}")
    print(f"Wrote {ART / 'level1_summary.json'}")


if __name__ == "__main__":
    main()
