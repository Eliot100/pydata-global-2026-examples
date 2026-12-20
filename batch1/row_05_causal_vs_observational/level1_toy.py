#!/usr/bin/env python3
"""Level 1 — high predictive R², wrong price decision (Vincent, PyData Global 2026).

156-week retail DGP: seasonality → demand → discount policy → price;
price & demand → cart additions → sales. True total effect of +$1 price is
-3.0 sales. Observational Model 1 is Veblen-like; Model 2 blocks the mediator.
An SCM do(price) contrast recovers the true ATE. Run: python level1_toy.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
N, HOLD, SEED = 156, 52, 42
TRUE_ATE = -3.0  # 1.5 sales/cart * (-2.0 cart/$) + 0 direct


def ols(X, y):
    X = np.column_stack([np.ones(len(y)), np.asarray(X, dtype=float)])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def fitted(b, X):
    return np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)]) @ b


def r2(y, yhat):
    return float(1.0 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))


def holdout(X, y, n=HOLD):
    b = ols(X[:-n], y[:-n])
    return r2(y[-n:], fitted(b, X[-n:])), b, float(np.std(y[-n:] - fitted(b, X[-n:])))


def simulate(n=N, seed=SEED):
    rng = np.random.default_rng(seed)
    season = np.sin(2 * np.pi * np.arange(n) / 52.0)
    demand = 50.0 + 22.0 * season + rng.normal(0, 2.0, n)
    discount = np.clip(np.where(demand < 50.0, 5.0, 0.0) + rng.normal(0, 0.2, n), 0, None)
    price = 22.0 + rng.normal(0, 0.3, n) - discount + rng.normal(0, 1.2, n)
    cart = 45.0 - 2.0 * price + 1.10 * demand + rng.normal(0, 2.0, n)
    sales = 10.0 + 1.5 * cart + 0.0 * price + 1.0 * demand + rng.normal(0, 1.5, n)
    return season, demand, discount, price, cart, sales


def main():
    season, demand, discount, price, cart, sales = simulate()
    r2_1, b1, rmse_1 = holdout(price[:, None], sales)
    r2_2, b2, rmse_2 = holdout(np.column_stack([price, demand, cart]), sales)
    b2f = ols(np.column_stack([price, demand, cart]), sales)
    md, mg = ols(season[:, None], demand), ols(demand[:, None], discount)
    mp = ols(discount[:, None], price)
    mc = ols(np.column_stack([price, demand]), cart)
    ms = ols(np.column_stack([cart, price, demand]), sales)
    dem = fitted(md, season[:, None])

    def do_sales(p):
        c = mc[0] + mc[1] * p + mc[2] * dem
        return ms[0] + ms[1] * c + ms[2] * p + ms[3] * dem

    ate = float(np.mean(do_sales(21.0) - do_sales(20.0)))
    summary = {
        "n_weeks": N, "holdout_weeks": HOLD, "seed": SEED,
        "true_ate_sales_per_dollar": TRUE_ATE,
        "model1": {
            "formula": "sales ~ price", "holdout_r2": r2_1,
            "price_slope": float(b1[1]), "holdout_rmse": rmse_1,
            "decision": "raise prices (Veblen-like, WRONG)",
        },
        "model2": {
            "formula": "sales ~ price + demand + cart_adds",
            "holdout_r2": r2_2, "price_coef": float(b2f[1]),
            "holdout_price_coef": float(b2[1]), "holdout_rmse": rmse_2,
            "decision": "price barely matters (WRONG; mediator cart_adds blocks the indirect path)",
        },
        "scm": {
            "equations": [
                "demand ~ seasonality", "discount ~ demand",
                "price ~ base - discount", "cart ~ price + demand",
                "sales ~ cart + price + demand",
            ],
            "do_price_21_minus_20": ate,
            "analytic_ate": float(ms[1] * mc[1] + ms[2]),
            "recovered": bool(abs(ate - TRUE_ATE) < 0.25),
        },
        "structural_coefs": {
            "demand_on_season": float(md[1]), "discount_on_demand": float(mg[1]),
            "price_on_discount": float(mp[1]), "cart_on_price": float(mc[1]),
            "sales_on_cart": float(ms[1]), "sales_on_price_direct": float(ms[2]),
        },
    }
    (ART / "level1_summary.json").write_text(json.dumps(summary, indent=2))
    print("=== Level 1: accurate predictions, wrong decisions ===")
    print(f"Model 1  sales~price                 R²={r2_1:.3f}  slope={b1[1]:+.2f}  → RAISE PRICE")
    print(f"Model 2  sales~price+demand+cart     R²={r2_2:.3f}  price={b2f[1]:+.2f}  → PRICE IRRELEVANT")
    print(f"SCM      E[sales|do($21)]-E[sales|do($20)] = {ate:.3f}  (true {TRUE_ATE:.1f})")
    print(f"Wrote {ART / 'level1_summary.json'}")


if __name__ == "__main__":
    main()
