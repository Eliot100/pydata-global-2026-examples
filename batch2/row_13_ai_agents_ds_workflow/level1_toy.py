#!/usr/bin/env python3
"""Level 1 — three silent AI-agent failure modes on a simulated SaaS schema.

Talk: Maksym Bilychenko, "How AI Agents Work in a Data Scientist's Workflow"
(PyData Global 2026). https://www.youtube.com/watch?v=h9dCOvHOv8A

Trap 1  Text-to-SQL semantic ambiguity: three legal SQL definitions of
        "Q1 2026 churn rate" on the SAME DuckDB tables → three incompatible
        numbers, zero SQL errors. A Wren-AI-style YAML MDL pins one.
Trap 2  Notebook-agent reverse causation: contacted-support looks 3.5× more
        likely to churn because the cancel flow routes through support.
Trap 3  AutoML target leakage: LightGBM + a post-churn column → AUC ≈ 0.99;
        a deterministic temporal/leakage validator catches it.

Run: /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
SEED = 2026
# Talk: ICL text-to-SQL errors are ~82% schema/semantics (wrong column/join/meaning).
ICL_SCHEMA_SEMANTIC_ERROR_SHARE = 0.82

# Exact Q1 2026 logo arithmetic (agent's silent 6.3% lives here).
N_PAID, N_TRIAL = 8000, 2000
N_PAID_CANCEL = 504          # 504 / 8000 = 0.0630
N_PAID_REACTIVATE_90D = 144  # leftover 360 / 8000 = 0.0450
N_TRIAL_CANCEL = 380         # (504+380) / 10000 = 0.0884

MDL_YAML = """\
# Wren AI–compatible Modeling Definition Language (MDL) contract.
# Transcript said "Rain AI"; the open-source project is Wren AI
# (https://github.com/Canner/WrenAI) — text-to-SQL over a semantic layer.
name: saas_q1_2026_churn
engine: wren_ai
catalog: memory
schema: main
version: "1.0"
models:
  - name: accounts
    table_reference: {catalog: memory, schema: main, table: accounts}
    primary_key: account_id
    columns:
      - {name: account_id, type: INTEGER, is_primary_key: true}
      - {name: is_paid, type: BOOLEAN}
      - {name: active_on_2026_01_01, type: BOOLEAN}
      - {name: plan, type: VARCHAR}
  - name: churn_events
    table_reference: {catalog: memory, schema: main, table: churn_events}
    primary_key: account_id
    columns:
      - {name: account_id, type: INTEGER, is_primary_key: true}
      - {name: cancelled_at, type: DATE}
      - {name: reactivated_at, type: DATE}
      - {name: was_trial, type: BOOLEAN}
relationships:
  - name: accounts_churn_events
    models: [accounts, churn_events]
    join_type: LEFT
    condition: accounts.account_id = churn_events.account_id
metrics:
  - name: q1_2026_logo_churn_rate
    pinned: true
    unit: logo
    grain: account
    window: Q1-2026
    base_object: accounts
    description: >
      Paid logo churn for Q1 2026. A paid account active on 2026-01-01 that
      cancelled in [2026-01-01, 2026-04-01) AND did not reactivate within 90
      days, divided by paid accounts active on 2026-01-01. Trials excluded.
      Reactivation within 90 days is NOT counted as churn.
    assumptions:
      include_trials: false
      count_90d_reactivation_as_churn: false
      revenue_weighted: false
    sql: |
      SELECT
        COUNT(*) FILTER (
          WHERE a.is_paid
            AND a.active_on_2026_01_01
            AND c.cancelled_at >= DATE '2026-01-01'
            AND c.cancelled_at <  DATE '2026-04-01'
            AND (c.reactivated_at IS NULL
                 OR c.reactivated_at > c.cancelled_at + INTERVAL 90 DAY)
        )::DOUBLE
        / NULLIF(COUNT(*) FILTER (
            WHERE a.is_paid AND a.active_on_2026_01_01
          ), 0)
        AS churn_rate
      FROM accounts a
      LEFT JOIN churn_events c USING (account_id)
"""

# Three plausible agent-generated queries. All parse. All "look right".
AGENT_SQL = {
    "strict_logo_counting_reactivations": """\
        SELECT
          COUNT(*) FILTER (
            WHERE a.is_paid AND a.active_on_2026_01_01
              AND c.cancelled_at >= DATE '2026-01-01'
              AND c.cancelled_at <  DATE '2026-04-01'
          )::DOUBLE
          / NULLIF(COUNT(*) FILTER (
              WHERE a.is_paid AND a.active_on_2026_01_01
            ), 0) AS churn_rate
        FROM accounts a
        LEFT JOIN churn_events c USING (account_id)
    """,
    "reactivation_90d_excluded": """\
        SELECT
          COUNT(*) FILTER (
            WHERE a.is_paid AND a.active_on_2026_01_01
              AND c.cancelled_at >= DATE '2026-01-01'
              AND c.cancelled_at <  DATE '2026-04-01'
              AND (c.reactivated_at IS NULL
                   OR c.reactivated_at > c.cancelled_at + INTERVAL 90 DAY)
          )::DOUBLE
          / NULLIF(COUNT(*) FILTER (
              WHERE a.is_paid AND a.active_on_2026_01_01
            ), 0) AS churn_rate
        FROM accounts a
        LEFT JOIN churn_events c USING (account_id)
    """,
    "trial_included": """\
        SELECT
          COUNT(*) FILTER (
            WHERE a.active_on_2026_01_01
              AND c.cancelled_at >= DATE '2026-01-01'
              AND c.cancelled_at <  DATE '2026-04-01'
          )::DOUBLE
          / NULLIF(COUNT(*) FILTER (
              WHERE a.active_on_2026_01_01
            ), 0) AS churn_rate
        FROM accounts a
        LEFT JOIN churn_events c USING (account_id)
    """,
}


def build_saas(rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    """Exact-count SaaS tables so Q1 rates are 6.30 / 4.50 / 8.84 percent."""
    n = N_PAID + N_TRIAL
    account_id = np.arange(1, n + 1)
    is_paid = np.array([True] * N_PAID + [False] * N_TRIAL)
    plan = np.array(
        ["growth"] * 3000 + ["starter"] * 3500 + ["enterprise"] * 1500
        + ["trial"] * N_TRIAL
    )
    created = pd.to_datetime("2024-01-01") + pd.to_timedelta(
        rng.integers(0, 700, n), unit="D"
    )
    accounts = pd.DataFrame({
        "account_id": account_id,
        "is_paid": is_paid,
        "active_on_2026_01_01": True,
        "plan": plan,
        "created_at": created.strftime("%Y-%m-%d"),
        "mrr": np.round(np.where(is_paid, rng.uniform(29, 249, n), 0.0), 2),
    })

    cancelled_at = np.array([None] * n, dtype=object)
    reactivated_at = np.array([None] * n, dtype=object)
    q1 = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 90, n), unit="D")
    # Paid cancels: ids 1..504; of those, 1..144 reactivate within 90 days.
    for i in range(N_PAID_CANCEL):
        cancelled_at[i] = q1[i].strftime("%Y-%m-%d")
    for i in range(N_PAID_REACTIVATE_90D):
        lag = int(rng.integers(5, 90))
        reactivated_at[i] = (q1[i] + pd.Timedelta(days=lag)).strftime("%Y-%m-%d")
    # Trial cancels: first N_TRIAL_CANCEL trial rows (ids 8001...).
    for j in range(N_TRIAL_CANCEL):
        i = N_PAID + j
        cancelled_at[i] = q1[i].strftime("%Y-%m-%d")

    churn_events = pd.DataFrame({
        "account_id": account_id,
        "cancelled_at": cancelled_at,
        "reactivated_at": reactivated_at,
        "was_trial": ~is_paid,
    })
    return {"accounts": accounts, "churn_events": churn_events}


def trap1_text_to_sql(con: duckdb.DuckDBPyConnection) -> dict:
    rates = {}
    for name, sql in AGENT_SQL.items():
        rates[name] = float(con.execute(sql).fetchone()[0])

    mdl_path = ART / "saas_churn.mdl.yaml"
    mdl_path.write_text(MDL_YAML)
    mdl = yaml.safe_load(MDL_YAML)
    pinned = next(m for m in mdl["metrics"] if m.get("pinned"))
    pinned_rate = float(con.execute(pinned["sql"]).fetchone()[0])
    agent_rate = rates["strict_logo_counting_reactivations"]  # silent 6.3%
    return {
        "question": "Show me the churn rate for first quarter 2026.",
        "icl_schema_semantic_error_share": ICL_SCHEMA_SEMANTIC_ERROR_SHARE,
        "sql_errors": 0,
        "agent_returned": {
            "definition": "strict_logo_counting_reactivations",
            "churn_rate": agent_rate,
            "churn_rate_pct": round(100 * agent_rate, 2),
            "talk_example_pct": 6.3,
            "assumptions_stated": False,
        },
        "three_legal_definitions": {
            k: {"churn_rate": v, "churn_rate_pct": round(100 * v, 2)}
            for k, v in rates.items()
        },
        "spread_pp": round(100 * (max(rates.values()) - min(rates.values())), 2),
        "mdl_contract": {
            "path": str(mdl_path),
            "engine": "wren_ai",
            "pinned_metric": pinned["name"],
            "assumptions": pinned["assumptions"],
            "pinned_churn_rate": pinned_rate,
            "pinned_churn_rate_pct": round(100 * pinned_rate, 2),
            "agent_matches_pin": bool(abs(agent_rate - pinned_rate) < 1e-12),
        },
    }


def trap2_reverse_causation(rng: np.random.Generator) -> dict:
    """Cancel-path tickets make support look 3.5× causal. It is not.

    4,000 customers. 1,000 contacted support:
      280 cancel-path tickets (churn by construction — the only cancel flow),
      720 genuine product/billing tickets at the same 10% base rate as
          customers who never wrote in.
    Crude RR ≈ 3.5×. After dropping cancel-path tickets, RR ≈ 1.0×.
    """
    n, n_support, n_cancel_path = 4000, 1000, 280
    n_genuine = n_support - n_cancel_path
    n_none = n - n_support
    n_genuine_churn, n_none_churn = 72, 300  # 10% base rate on non-cancel-path
    ticket_type = (
        ["cancel_request"] * n_cancel_path
        + ["product_help"] * (n_genuine // 2)
        + ["billing"] * (n_genuine - n_genuine // 2)
        + ["none"] * n_none
    )
    genuine_churn = np.zeros(n_genuine, dtype=bool)
    genuine_churn[:n_genuine_churn] = True
    rng.shuffle(genuine_churn)
    none_churn = np.zeros(n_none, dtype=bool)
    none_churn[:n_none_churn] = True
    rng.shuffle(none_churn)
    churn = np.concatenate([
        np.ones(n_cancel_path, dtype=bool),  # cancel path ⇒ churn
        genuine_churn,
        none_churn,
    ])
    contacted = np.array([t != "none" for t in ticket_type])
    is_cancel_path = np.array([t == "cancel_request" for t in ticket_type])

    def rate(mask: np.ndarray) -> float:
        return float(churn[mask].mean()) if mask.any() else float("nan")

    r_yes, r_no = rate(contacted), rate(~contacted)
    crude_rr = r_yes / r_no
    # Recode exposure: product/billing tickets only (drop cancel-path).
    product = contacted & ~is_cancel_path
    rest = ~contacted
    r_prod, r_rest = rate(product), rate(rest)
    stratified_rr = r_prod / r_rest
    return {
        "n_customers": n,
        "n_contacted_support": int(contacted.sum()),
        "n_cancel_path_tickets": int(is_cancel_path.sum()),
        "notebook_agent": {
            "finding": (
                "Customers who contacted support are "
                f"{crude_rr:.1f}× more likely to churn. "
                "Recommend investing in support quality and response time."
            ),
            "churn_rate_contacted": r_yes,
            "churn_rate_not_contacted": r_no,
            "risk_ratio": crude_rr,
            "talk_example_rr": 3.5,
        },
        "causal_audit": {
            "mechanism": (
                "The only way to cancel is to contact support; cancel-path "
                "tickets are reverse causation, not a support-quality effect."
            ),
            "churn_rate_product_tickets": r_prod,
            "churn_rate_no_ticket": r_rest,
            "risk_ratio_excluding_cancel_path": stratified_rr,
            "spurious_effect_removed": bool(abs(stratified_rr - 1.0) < 0.25),
        },
    }


def _lgb():
    return lgb.LGBMClassifier(
        n_estimators=80,
        num_leaves=16,
        learning_rate=0.08,
        min_child_samples=20,
        subsample=0.9,
        colsample_bytree=0.8,
        random_state=SEED,
        verbose=-1,
        n_jobs=1,
        force_col_wise=True,
    )


def leakage_validator(frame: pd.DataFrame, y: np.ndarray, snapshot: str) -> dict:
    """Deterministic temporal + univariate-AUC screen (not an LLM)."""
    flags = []
    as_of = {
        "tenure_months": "2026-01-01",
        "mrr": "2026-01-01",
        "n_product_tickets": "2026-01-01",
        "usage_drop": "2026-01-01",
        "plan_monthly": "2026-01-01",
        "post_churn_winback_flag": "2026-04-15",
        "exit_survey_nps": "2026-04-20",
    }
    snap = pd.Timestamp(snapshot)
    for col in frame.columns:
        x = pd.to_numeric(frame[col], errors="coerce")
        if x.nunique(dropna=True) < 2:
            continue
        filled = x.fillna(x.median())
        auc = float(roc_auc_score(y, filled))
        auc = max(auc, 1.0 - auc)
        fa = as_of.get(col)
        temporal = bool(fa is not None and pd.Timestamp(fa) > snap)
        high_auc = bool(auc >= 0.90)
        if temporal or high_auc:
            flags.append({
                "feature": col,
                "univariate_auc": round(auc, 4),
                "feature_as_of": fa,
                "snapshot": snapshot,
                "temporal_leak": temporal,
                "single_feature_auc_ge_0.90": high_auc,
            })
    return {
        "snapshot": snapshot,
        "n_flags": len(flags),
        "caught": bool(flags),
        "flags": flags,
        "rule": (
            "Flag a column if feature_as_of > snapshot (temporal leak) "
            "OR univariate ROC-AUC >= 0.90 (single-feature leakage screen)."
        ),
    }


def trap3_automl_leakage(rng: np.random.Generator) -> dict:
    """LightGBM with a post-churn column vs leakage-free features."""
    n = 3500
    tenure = rng.integers(1, 73, n)
    mrr = np.round(rng.uniform(19, 180, n), 2)
    n_tickets = rng.poisson(1.1, n)
    usage_drop = (rng.random(n) < 0.22).astype(int)
    plan_monthly = (rng.random(n) < 0.58).astype(int)
    logit = (
        -0.55
        + 1.65 * plan_monthly
        - 0.055 * tenure
        + 0.32 * np.clip(n_tickets, 0, 8)
        + 1.55 * usage_drop
        + 0.012 * (mrr - 70)
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n) < p).astype(int)

    # Post-outcome columns, filled AFTER the customer has left — noisy enough
    # that holdout AUC is ~0.99, not a perfect 1.00.
    winback = y.copy()
    ch, st = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    winback[rng.choice(ch, size=max(1, int(0.10 * ch.size)), replace=False)] = 0
    winback[rng.choice(st, size=max(1, int(0.04 * st.size)), replace=False)] = 1
    exit_nps = np.full(n, np.nan)
    exit_nps[ch] = np.clip(rng.normal(1.9, 1.0, ch.size), 0, 10)
    exit_nps[rng.choice(ch, size=max(1, int(0.18 * ch.size)), replace=False)] = np.nan
    exit_nps[rng.choice(st, size=max(1, int(0.06 * st.size)), replace=False)] = (
        np.clip(rng.normal(4.2, 1.4, max(1, int(0.06 * st.size))), 0, 10)
    )

    clean = pd.DataFrame({
        "tenure_months": tenure,
        "mrr": mrr,
        "n_product_tickets": n_tickets,
        "usage_drop": usage_drop,
        "plan_monthly": plan_monthly,
    })
    leaky = clean.copy()
    leaky["post_churn_winback_flag"] = winback
    leaky["exit_survey_nps"] = pd.Series(exit_nps).fillna(-1.0)

    idx = np.arange(n)
    tr, te = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)

    def fit_auc(X: pd.DataFrame) -> float:
        m = _lgb()
        m.fit(X.iloc[tr], y[tr])
        return float(roc_auc_score(y[te], m.predict_proba(X.iloc[te])[:, 1]))

    auc_leak = fit_auc(leaky)
    auc_clean = fit_auc(clean)
    report = leakage_validator(leaky, y, snapshot="2026-01-01")
    return {
        "n": n,
        "churn_rate": float(y.mean()),
        "holdout": 0.30,
        "unsupervised_agent_automl": {
            "features": list(leaky.columns),
            "holdout_roc_auc": auc_leak,
            "prompt": "Optimize churn prediction. Maximize AUC.",
            "minutes_claimed": 5,
        },
        "human_plus_ai_leakage_free": {
            "features": list(clean.columns),
            "holdout_roc_auc": auc_clean,
        },
        "leakage_validator": report,
        "production_safe": bool(auc_clean < 0.90 and auc_leak >= 0.97),
    }


def js(x):
    if isinstance(x, dict):
        return {str(k): js(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [js(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def main() -> None:
    rng = np.random.default_rng(SEED)
    tables = build_saas(rng)
    con = duckdb.connect()
    con.register("_accounts", tables["accounts"])
    con.execute("CREATE TABLE accounts AS SELECT * FROM _accounts")
    con.register("_churn_events", tables["churn_events"])
    con.execute(
        """
        CREATE TABLE churn_events AS
        SELECT account_id,
               TRY_CAST(cancelled_at AS DATE)   AS cancelled_at,
               TRY_CAST(reactivated_at AS DATE) AS reactivated_at,
               was_trial
        FROM _churn_events
        """
    )

    t1 = trap1_text_to_sql(con)
    t2 = trap2_reverse_causation(rng)
    t3 = trap3_automl_leakage(rng)
    summary = {
        "talk": "Maksym Bilychenko — How AI Agents Work in a Data Scientist's Workflow",
        "video": "https://www.youtube.com/watch?v=h9dCOvHOv8A",
        "seed": SEED,
        "why_ds_is_harder_for_agents": [
            "ambiguous — one question, several correct answers",
            "hard to verify — the query runs, the number is clean, the meaning is wrong",
            "messy — three definitions of the same word in three tables",
        ],
        "verification_tax": {
            "before_ai": {"analysis": 0.70, "verification": 0.30},
            "with_agents": {"analysis": 0.20, "verification": 0.80},
        },
        "trap1_semantic_ambiguity_text_to_sql": t1,
        "trap2_reverse_causation_notebook_agent": t2,
        "trap3_target_leakage_automl": t3,
        "mitigations": [
            "Wren AI MDL semantic layer in front of the LLM",
            "plan mode + forced assumption lists",
            "deterministic validators beside the LLM",
            "separate verifier agent",
            "golden-set checks",
            "pull-based knowledge index (unwritten Slack rules)",
            "versioned skills re-evaluated when the frontier model changes",
        ],
        "speaker_token_cost_usd": 20,
    }
    out = ART / "level1_summary.json"
    out.write_text(json.dumps(js(summary), indent=2))

    a = t1["agent_returned"]["churn_rate_pct"]
    pin = t1["mdl_contract"]["pinned_churn_rate_pct"]
    defs = t1["three_legal_definitions"]
    print("=== Level 1: AI agents in a data scientist's workflow (simulated SaaS) ===")
    print(f"Trap 1  agent Q1 2026 churn = {a:.2f}%  "
          f"(logo {100*defs['strict_logo_counting_reactivations']['churn_rate']:.2f}% / "
          f"90d-excl {100*defs['reactivation_90d_excluded']['churn_rate']:.2f}% / "
          f"trial-in {100*defs['trial_included']['churn_rate']:.2f}%)  "
          f"SQL errors = 0")
    print(f"        MDL pin ({t1['mdl_contract']['pinned_metric']}) = {pin:.2f}%  "
          f"agent_matches_pin = {t1['mdl_contract']['agent_matches_pin']}")
    print(f"Trap 2  notebook agent RR = {t2['notebook_agent']['risk_ratio']:.2f}×  "
          f"(talk 3.5×); after dropping cancel-path "
          f"RR = {t2['causal_audit']['risk_ratio_excluding_cancel_path']:.2f}×")
    print(f"Trap 3  leaky AutoML AUC = {t3['unsupervised_agent_automl']['holdout_roc_auc']:.3f}  "
          f"vs leakage-free AUC = {t3['human_plus_ai_leakage_free']['holdout_roc_auc']:.3f}  "
          f"validator_caught = {t3['leakage_validator']['caught']}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
