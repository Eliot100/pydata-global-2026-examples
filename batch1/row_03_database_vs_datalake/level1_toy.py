#!/usr/bin/env python3
"""Level 1 — SQLite vs DuckDB vs Parquet on a 50k-row e-commerce schema.

Talk: Sooraj TS, "The Database Is Not Your Data Lake" (PyData Global 2026).
Run: python level1_toy.py
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
N, N_CUST, N_PROD = 50_000, 2_000, 200
rng = np.random.default_rng(42)

cust = pd.DataFrame({
    "customer_id": np.arange(1, N_CUST + 1),
    "city": rng.choice(["NYC", "SF", "CHI", "AUS", "SEA"], N_CUST),
    "segment": rng.choice(["A", "B", "C"], N_CUST),
})
prod = pd.DataFrame({
    "product_id": np.arange(1, N_PROD + 1),
    "category": rng.choice(["electronics", "home", "apparel", "grocery"], N_PROD),
    "price": rng.uniform(5, 400, N_PROD).round(2),
})
cid = rng.integers(1, N_CUST + 1, N)
pid = rng.integers(1, N_PROD + 1, N)
qty = rng.integers(1, 5, N)
orders = pd.DataFrame({
    "order_id": np.arange(1, N + 1), "customer_id": cid, "product_id": pid, "qty": qty,
    "amount": (qty * prod.set_index("product_id")["price"].to_numpy()[pid - 1]).round(2),
})


def timed(fn, n=5):
    fn()
    xs = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        xs.append(time.perf_counter() - t0)
    return float(np.mean(xs))


pq_o, pq_c, pq_p = ART / "_orders.parquet", ART / "_customers.parquet", ART / "_products.parquet"
orders.to_parquet(pq_o, index=False)
cust.to_parquet(pq_c, index=False)
prod.to_parquet(pq_p, index=False)
pq_bytes = pq_o.stat().st_size + pq_c.stat().st_size + pq_p.stat().st_size

sqlite_path = ART / "_ecom.sqlite"
if sqlite_path.exists():
    sqlite_path.unlink()
sq = sqlite3.connect(sqlite_path)
sq.execute("PRAGMA journal_mode=OFF")
sq.execute("PRAGMA synchronous=OFF")
cust.to_sql("customers", sq, index=False, if_exists="replace")
prod.to_sql("products", sq, index=False, if_exists="replace")
orders.to_sql("orders", sq, index=False, if_exists="replace")
sq.execute("CREATE UNIQUE INDEX pk_orders ON orders(order_id)")
sq.execute("CREATE INDEX ix_orders_cust ON orders(customer_id)")
sq.execute("CREATE UNIQUE INDEX pk_cust ON customers(customer_id)")
sq.commit()
sqlite_bytes = sqlite_path.stat().st_size

duck_path = ART / "_ecom.duckdb"
if duck_path.exists():
    duck_path.unlink()
dk = duckdb.connect(str(duck_path))
for name, path in (("customers", pq_c), ("products", pq_p), ("orders", pq_o)):
    dk.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet('{path.as_posix()}')")
dk.execute("CHECKPOINT")
dk_bytes = duck_path.stat().st_size

dv = duckdb.connect()
for name, path in (("customers", pq_c), ("products", pq_p), ("orders", pq_o)):
    dv.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path.as_posix()}')")

IDS = [int(x) for x in rng.choice(np.arange(1, N + 1), 250, replace=False)]
LOOKUP, GROUP = "SELECT * FROM orders WHERE order_id = ?", (
    "SELECT customer_id, SUM(amount) s, COUNT(*) n FROM orders GROUP BY customer_id")
JOINQ = ("SELECT c.city, SUM(o.amount) revenue, COUNT(*) n FROM orders o "
         "JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.city")


def sq_look():
    cur = sq.cursor()
    for i in IDS:
        cur.execute(LOOKUP, (i,)).fetchone()


def dk_look(con):
    def _():
        for i in IDS:
            con.execute(LOOKUP, [i]).fetchone()
    return _


def fetch_all(con, sql):
    def _():
        if isinstance(con, sqlite3.Connection):
            con.execute(sql).fetchall()
        else:
            con.execute(sql).fetchall()
    return _


summary = {
    "n_orders": N, "n_customers": N_CUST, "n_products": N_PROD, "n_point_lookups": len(IDS),
    "storage_bytes": {"sqlite": sqlite_bytes, "duckdb_native": dk_bytes, "parquet": pq_bytes},
    "storage_ratio_sqlite_over_parquet": round(sqlite_bytes / max(pq_bytes, 1), 3),
    "point_lookup_s": {"sqlite": timed(sq_look), "duckdb_native": timed(dk_look(dk)),
                       "duckdb_parquet_view": timed(dk_look(dv))},
    "groupby_s": {"sqlite": timed(fetch_all(sq, GROUP)), "duckdb_native": timed(fetch_all(dk, GROUP)),
                  "duckdb_parquet_view": timed(fetch_all(dv, GROUP))},
    "join_s": {"sqlite": timed(fetch_all(sq, JOINQ)), "duckdb_native": timed(fetch_all(dk, JOINQ)),
               "duckdb_parquet_view": timed(fetch_all(dv, JOINQ))},
}
(ART / "level1_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print(f"Wrote {ART / 'level1_summary.json'}")
sq.close()
dk.close()
dv.close()
