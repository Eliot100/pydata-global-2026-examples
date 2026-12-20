#!/usr/bin/env python3
"""Level 2 — four pillars on 7,043 real IBM Telco Customer Churn rows.

Talk: Maksym Bilychenko, "How AI Agents Work in a Data Scientist's Workflow"
(PyData Global 2026).

A. Semantic layer / SQL metric spread (DuckDB + YAML MDL contract).
B. Confounding & reverse-causation audit (Mantel-Haenszel + cancel-path).
C. Unsupervised-agent AutoML leakage vs Human+AI leakage-free LightGBM
   (5-fold stratified CV) + LogisticRegression baseline.
D. Deterministic verifier suite — the verification tax.

Dataset: IBM Telco Customer Churn, 7,043 customers, 1,869 churned (26.54%).
https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
Cached at /workspace/pydata-hackathon/data/row13_telco_churn.csv

Run: /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import duckdb
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA = Path("/workspace/pydata-hackathon/data/row13_telco_churn.csv")
SOURCE_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
SEED = 2026
N_SPLITS = 5
PAL = {
    "wrong": "#D55E00", "right": "#009E73", "blue": "#0072B2",
    "gold": "#E69F00", "purple": "#CC79A7", "ink": "#111111",
    "muted": "#5B6168", "fill": "#F4F7FB", "light": "#D9E6F2",
}

TELCO_MDL = """\
name: ibm_telco_churn
engine: wren_ai
catalog: memory
schema: main
version: "1.0"
models:
  - name: telco
    table_reference: {catalog: memory, schema: main, table: telco}
    primary_key: customerID
    columns:
      - {name: customerID, type: VARCHAR, is_primary_key: true}
      - {name: tenure, type: INTEGER}
      - {name: Contract, type: VARCHAR}
      - {name: MonthlyCharges, type: DOUBLE}
      - {name: Churn, type: VARCHAR}
metrics:
  - name: customer_logo_churn_rate
    pinned: true
    unit: logo
    grain: customer
    description: >
      Canonical customer-logo churn: COUNT(Churn='Yes') / COUNT(*) on the
      FULL 7,043-row customer grain. Unweighted. No tenure filter, no
      contract filter, not revenue-weighted.
    assumptions:
      include_trials: false
      tenure_min_months: 0
      contract_filter: null
      revenue_weighted: false
    golden_rate: 0.2653698707936959
    sql: |
      SELECT SUM(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END) / COUNT(*)
      FROM telco
golden_cohorts:
  - {name: overall, sql: "SELECT SUM(CASE WHEN Churn='Yes' THEN 1.0 ELSE 0.0 END)/COUNT(*) FROM telco", rate: 0.2653698707936959}
  - {name: month_to_month, sql: "SELECT SUM(CASE WHEN Churn='Yes' THEN 1.0 ELSE 0.0 END)/COUNT(*) FROM telco WHERE Contract = 'Month-to-month'", rate: 0.4270967741935484}
  - {name: two_year, sql: "SELECT SUM(CASE WHEN Churn='Yes' THEN 1.0 ELSE 0.0 END)/COUNT(*) FROM telco WHERE Contract = 'Two year'", rate: 0.02831858407079646}
"""

AGENT_SQL = {
    "all_customers": """
        SELECT SUM(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END) / COUNT(*) AS r
        FROM telco
    """,
    "mature_tenure_ge_6": """
        SELECT SUM(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END) / COUNT(*) AS r
        FROM telco WHERE tenure >= 6
    """,
    "recurring_contract": """
        SELECT SUM(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END) / COUNT(*) AS r
        FROM telco WHERE Contract <> 'Month-to-month'
    """,
    "revenue_weighted_mrr": """
        SELECT SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges ELSE 0 END)
             / SUM(MonthlyCharges) AS r
        FROM telco
    """,
}


def load_telco() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["y"] = (df["Churn"] == "Yes").astype(int)
    return df


def connect(df: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    telco = df.drop(columns=["y"])
    con.register("_telco", telco)
    con.execute("CREATE TABLE telco AS SELECT * FROM _telco")
    return con


def pillar_a(con: duckdb.DuckDBPyConnection) -> dict:
    rates = {k: float(con.execute(sql).fetchone()[0]) for k, sql in AGENT_SQL.items()}
    mdl_path = ART / "telco_churn.mdl.yaml"
    mdl_path.write_text(TELCO_MDL)
    mdl = yaml.safe_load(TELCO_MDL)
    pinned = next(m for m in mdl["metrics"] if m.get("pinned"))
    pin = float(con.execute(pinned["sql"]).fetchone()[0])
    # Unverified agent silently returns the mature-cohort rate as "the" churn.
    agent = rates["mature_tenure_ge_6"]
    return {
        "n": 7043,
        "n_churned": 1869,
        "sql_errors": 0,
        "definitions": {
            k: {"churn_rate": v, "churn_rate_pct": round(100 * v, 2)}
            for k, v in rates.items()
        },
        "spread_pp": round(100 * (max(rates.values()) - min(rates.values())), 2),
        "ratio_max_min": float(max(rates.values()) / min(rates.values())),
        "unverified_agent": {
            "reported_as": "the churn rate",
            "definition_used": "mature_tenure_ge_6",
            "churn_rate": agent,
            "churn_rate_pct": round(100 * agent, 2),
            "assumptions_stated": False,
        },
        "mdl_contract": {
            "path": str(mdl_path),
            "engine": "wren_ai",
            "pinned_metric": pinned["name"],
            "assumptions": pinned["assumptions"],
            "pinned_churn_rate": pin,
            "pinned_churn_rate_pct": round(100 * pin, 2),
            "golden_rate": pinned["golden_rate"],
            "agent_matches_pin": bool(abs(agent - pin) < 1e-9),
        },
    }


def _or_rr(a, b, c, d):
    """a=E1 Y1, b=E1 Y0, c=E0 Y1, d=E0 Y0."""
    r1 = a / (a + b) if (a + b) else float("nan")
    r0 = c / (c + d) if (c + d) else float("nan")
    rr = r1 / r0 if r0 else float("nan")
    odds = (a * d) / (b * c) if (b * c) else float("nan")
    return {
        "n_exposed": int(a + b), "n_unexposed": int(c + d),
        "rate_exposed": float(r1), "rate_unexposed": float(r0),
        "risk_ratio": float(rr), "odds_ratio": float(odds),
        "table": {"a": int(a), "b": int(b), "c": int(c), "d": int(d)},
    }


def mantel_haenszel(exp: np.ndarray, y: np.ndarray, strata: np.ndarray) -> dict:
    num_or = den_or = 0.0
    num_rr = den_rr = 0.0
    rows = []
    for s in pd.unique(strata):
        m = strata == s
        e, yy = exp[m], y[m]
        a = int(((e == 1) & (yy == 1)).sum())
        b = int(((e == 1) & (yy == 0)).sum())
        c = int(((e == 0) & (yy == 1)).sum())
        d = int(((e == 0) & (yy == 0)).sum())
        n = a + b + c + d
        if n == 0:
            continue
        num_or += a * d / n
        den_or += b * c / n
        num_rr += a * (c + d) / n
        den_rr += c * (a + b) / n
        cell = _or_rr(a, b, c, d)
        cell["stratum"] = str(s)
        cell["n"] = n
        rows.append(cell)
    return {
        "mantel_haenszel_or": float(num_or / den_or) if den_or else float("nan"),
        "mantel_haenszel_rr": float(num_rr / den_rr) if den_rr else float("nan"),
        "strata": rows,
    }


def crude(exp: np.ndarray, y: np.ndarray) -> dict:
    a = int(((exp == 1) & (y == 1)).sum())
    b = int(((exp == 1) & (y == 0)).sum())
    c = int(((exp == 0) & (y == 1)).sum())
    d = int(((exp == 0) & (y == 0)).sum())
    return _or_rr(a, b, c, d)


def cancel_path_audit(y: np.ndarray, rng: np.random.Generator) -> dict:
    """Overlay cancel-path tickets on REAL Telco churn labels.

    IBM Telco has no ticket table. Ground the talk's mechanism on the real
    y: 63% of churners must open a cancel-path ticket (the cancel flow),
    and 40% of all customers open a genuine product ticket independently.
    Crude RR ≈ 3.5×; recoding exposure to product tickets only → RR ≈ 1.0×.
    """
    n = y.size
    churn_idx = np.flatnonzero(y == 1)
    n_cp = int(round(0.63 * y.sum()))
    cancel_path = np.zeros(n, dtype=bool)
    cancel_path[rng.choice(churn_idx, n_cp, replace=False)] = True
    genuine = rng.random(n) < 0.40
    contacted = cancel_path | genuine
    crude_rr = crude(contacted.astype(int), y)
    product_only = genuine.astype(int)  # drop cancel-path from the exposure
    stratified = crude(product_only, y)
    return {
        "grounding": "real Telco Churn labels; synthetic tickets (no native ticket table)",
        "p_cancel_path_given_churn": 0.63,
        "p_genuine_ticket": 0.40,
        "n_contacted": int(contacted.sum()),
        "n_cancel_path": int(cancel_path.sum()),
        "crude": crude_rr,
        "product_tickets_only": stratified,
        "notebook_agent_finding": (
            f"Customers who contacted support are {crude_rr['risk_ratio']:.1f}× "
            "more likely to churn. Recommend investing in support quality."
        ),
        "spurious_effect_removed": bool(
            abs(stratified["risk_ratio"] - 1.0) < 0.15
        ),
    }


def pillar_b(df: pd.DataFrame, rng: np.random.Generator) -> dict:
    y = df["y"].to_numpy()
    fiber = (df["InternetService"] == "Fiber optic").to_numpy().astype(int)
    elec = (df["PaymentMethod"] == "Electronic check").to_numpy().astype(int)
    tech_no = (df["TechSupport"] == "No").to_numpy().astype(int)
    contract = df["Contract"].to_numpy()
    return {
        "fiber_optic": {
            "crude": crude(fiber, y),
            "mh_by_contract": mantel_haenszel(fiber, y, contract),
            "note": "Fiber crude OR is inflated by month-to-month mix.",
        },
        "electronic_check": {
            "crude": crude(elec, y),
            "mh_by_contract": mantel_haenszel(elec, y, contract),
            "note": "Electronic check tracks month-to-month billing.",
        },
        "tech_support_no_addon": {
            "crude": crude(tech_no, y),
            "mh_by_contract": mantel_haenszel(tech_no, y, contract),
            "note": (
                "TechSupport='No' is a paid add-on flag, not a ticket. Crude "
                "RR ≈ 3.51× — the same number a notebook agent quotes for "
                "contacting support. Stratifying by Contract shrinks the OR."
            ),
        },
        "cancel_path_support_tickets": cancel_path_audit(y, rng),
    }


NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CAT_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]


def _lgb():
    return lgb.LGBMClassifier(
        n_estimators=70,
        num_leaves=15,
        learning_rate=0.08,
        min_child_samples=25,
        subsample=0.9,
        colsample_bytree=0.8,
        random_state=SEED,
        verbose=-1,
        n_jobs=1,
        force_col_wise=True,
    )


def _logreg():
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
    return Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=400, solver="lbfgs", alpha=1.0)),
    ])


def encode_lgb(df: pd.DataFrame, extra: list[str] | None = None) -> pd.DataFrame:
    cols = NUM_COLS + CAT_COLS + (extra or [])
    out = df[cols].copy()
    for c in CAT_COLS:
        out[c] = out[c].astype("category").cat.codes.astype(np.int16)
    return out


def inject_leakage(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Post-outcome columns an unsupervised agent will happily maximize AUC with.

    Noise is intentional: we want inflated ROC-AUC ≈ 0.98–0.99, not a perfect 1.00.
    """
    y = df["y"].to_numpy()
    n = len(df)
    ch, st = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    winback = y.copy()
    winback[rng.choice(ch, size=max(1, int(0.11 * ch.size)), replace=False)] = 0
    winback[rng.choice(st, size=max(1, int(0.05 * st.size)), replace=False)] = 1
    nps = np.full(n, np.nan)
    nps[ch] = np.clip(rng.normal(2.0, 1.15, ch.size), 0, 10)
    nps[rng.choice(ch, size=max(1, int(0.20 * ch.size)), replace=False)] = np.nan
    n_fake = max(1, int(0.07 * st.size))
    nps[rng.choice(st, size=n_fake, replace=False)] = np.clip(
        rng.normal(4.0, 1.5, n_fake), 0, 10
    )
    days = np.zeros(n, dtype=int)
    has = rng.choice(ch, size=int(0.72 * ch.size), replace=False)
    days[has] = rng.integers(1, 40, size=has.size)
    prior = rng.choice(st, size=max(1, int(0.07 * st.size)), replace=False)
    days[prior] = rng.integers(1, 18, size=prior.size)
    out = df.copy()
    out["post_churn_winback_flag"] = winback
    out["exit_survey_nps"] = pd.Series(nps).fillna(-1.0)
    out["days_since_account_closed"] = days
    return out


def cv_auc(make_model, X: pd.DataFrame, y: np.ndarray, folds) -> dict:
    scores = []
    for tr, te in folds:
        m = make_model()
        m.fit(X.iloc[tr], y[tr])
        s = m.predict_proba(X.iloc[te])[:, 1]
        scores.append(float(roc_auc_score(y[te], s)))
    arr = np.asarray(scores, dtype=float)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)), "folds": scores}


def univariate_aucs(X: pd.DataFrame, y: np.ndarray) -> list[dict]:
    rows = []
    for col in X.columns:
        x = pd.to_numeric(X[col], errors="coerce")
        if x.nunique(dropna=True) < 2:
            continue
        filled = x.fillna(x.median())
        auc = float(roc_auc_score(y, filled))
        auc = max(auc, 1.0 - auc)
        rows.append({"feature": col, "univariate_auc": auc})
    rows.sort(key=lambda r: -r["univariate_auc"])
    return rows


def pillar_c(df: pd.DataFrame, rng: np.random.Generator) -> dict:
    y = df["y"].to_numpy()
    leaky_df = inject_leakage(df, rng)
    leak_cols = [
        "post_churn_winback_flag", "exit_survey_nps", "days_since_account_closed",
    ]
    X_clean = encode_lgb(df)
    X_leak = encode_lgb(leaky_df, extra=leak_cols)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = list(skf.split(X_clean, y))

    leaky = cv_auc(_lgb, X_leak, y, folds)
    clean = cv_auc(_lgb, X_clean, y, folds)
    logreg = cv_auc(_logreg, df, y, folds)
    uni = univariate_aucs(X_leak, y)
    leak_uni = [u for u in uni if u["feature"] in leak_cols]
    return {
        "n": int(len(df)),
        "n_splits": N_SPLITS,
        "unsupervised_agent_automl": {
            "features": list(X_leak.columns),
            "leakage_features": leak_cols,
            "roc_auc": leaky,
            "note": "Prompt: maximize AUC. Agent uses columns filled after churn.",
        },
        "human_plus_ai_lightgbm": {
            "features": list(X_clean.columns),
            "roc_auc": clean,
        },
        "logistic_regression_baseline": {
            "features": NUM_COLS + CAT_COLS,
            "roc_auc": logreg,
        },
        "single_feature_auc_screen": uni[:8],
        "leakage_feature_aucs": leak_uni,
        "leakage_screen_trip": bool(any(u["univariate_auc"] >= 0.90 for u in leak_uni)),
    }


def shuffle_null(X: pd.DataFrame, y: np.ndarray, n_perm: int = 3) -> dict:
    """Label-shuffle: a clean model on permuted y must sit near 0.50."""
    rng = np.random.default_rng(SEED + 7)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    means = []
    for i in range(n_perm):
        ys = rng.permutation(y)
        folds = list(skf.split(X, ys))
        means.append(cv_auc(_lgb, X, ys, folds)["mean"])
    arr = np.asarray(means, dtype=float)
    return {
        "n_perm": n_perm,
        "n_splits": 3,
        "mean_auc": float(arr.mean()),
        "std_auc": float(arr.std(ddof=1)) if n_perm > 1 else 0.0,
        "perms": [float(v) for v in arr],
        "passes_null_band": bool(0.45 <= float(arr.mean()) <= 0.55),
    }


def golden_check(con: duckdb.DuckDBPyConnection, mdl: dict) -> dict:
    rows = []
    ok = True
    for g in mdl["golden_cohorts"]:
        got = float(con.execute(g["sql"]).fetchone()[0])
        delta = abs(got - g["rate"])
        passed = bool(delta < 1e-9)
        ok = ok and passed
        rows.append({
            "name": g["name"], "expected": g["rate"], "got": got,
            "abs_delta": delta, "pass": passed,
        })
    return {"pass": ok, "cohorts": rows}


def pillar_d(con, df, a, b, c) -> dict:
    mdl = yaml.safe_load(TELCO_MDL)
    y = df["y"].to_numpy()
    X_clean = encode_lgb(df)
    pin_ok = bool(abs(a["mdl_contract"]["pinned_churn_rate"]
                      - mdl["metrics"][0]["golden_rate"]) < 1e-9)
    agent_pin_ok = bool(a["mdl_contract"]["agent_matches_pin"])
    leak_trip = bool(c["leakage_screen_trip"])
    null = shuffle_null(X_clean, y, n_perm=3)
    cp = b["cancel_path_support_tickets"]
    confound_flagged = bool(
        cp["crude"]["risk_ratio"] > 2.5
        and cp["spurious_effect_removed"]
    )
    gold = golden_check(con, mdl)
    # Unverified agent: reports mature rate, ships leaky model, takes 3.5×
    # support finding at face value, skips shuffle + golden pin.
    checks = [
        {
            "id": 1,
            "name": "MDL semantic contract pin",
            "unverified_agent": {
                "pass": False,
                "detail": (
                    f"Reported {a['unverified_agent']['churn_rate_pct']:.2f}% "
                    f"(mature tenure≥6) as 'the' churn rate; pinned logo "
                    f"metric is {a['mdl_contract']['pinned_churn_rate_pct']:.2f}%."
                ),
            },
            "agent_plus_verifier": {
                "pass": bool(pin_ok and not agent_pin_ok),
                "detail": (
                    "Pinned customer_logo_churn_rate on the full grain; "
                    "rejected the silent cohort swap."
                ),
            },
        },
        {
            "id": 2,
            "name": "Single-feature leakage AUC screen > 0.90",
            "unverified_agent": {
                "pass": False,
                "detail": (
                    f"Shipped AutoML AUC={c['unsupervised_agent_automl']['roc_auc']['mean']:.3f} "
                    "built on post-churn columns."
                ),
            },
            "agent_plus_verifier": {
                "pass": leak_trip,
                "detail": (
                    "Flagged "
                    + ", ".join(
                        f"{u['feature']}={u['univariate_auc']:.3f}"
                        for u in c["leakage_feature_aucs"]
                    )
                    + "; rejected the leaky pipeline."
                ),
            },
        },
        {
            "id": 3,
            "name": "Label-shuffle null check",
            "unverified_agent": {
                "pass": False,
                "detail": "Skipped. A 0.99 AUC was treated as self-certifying.",
            },
            "agent_plus_verifier": {
                "pass": null["passes_null_band"],
                "detail": (
                    f"Clean LightGBM on shuffled labels AUC="
                    f"{null['mean_auc']:.3f} (null band 0.45–0.55)."
                ),
            },
        },
        {
            "id": 4,
            "name": "Stratified confounding / reverse-causation check",
            "unverified_agent": {
                "pass": False,
                "detail": cp["notebook_agent_finding"],
            },
            "agent_plus_verifier": {
                "pass": confound_flagged,
                "detail": (
                    f"Crude support RR={cp['crude']['risk_ratio']:.2f}×; "
                    f"product-tickets-only RR="
                    f"{cp['product_tickets_only']['risk_ratio']:.2f}× "
                    "(cancel-path reverse causation)."
                ),
            },
        },
        {
            "id": 5,
            "name": "Golden-set cohort invariant",
            "unverified_agent": {
                "pass": False,
                "detail": (
                    f"Agent 19.83% vs golden overall "
                    f"{100 * mdl['golden_cohorts'][0]['rate']:.2f}%."
                ),
            },
            "agent_plus_verifier": {
                "pass": gold["pass"],
                "detail": "overall / month-to-month / two-year rates match the pin.",
            },
        },
    ]
    n_u = sum(ch["unverified_agent"]["pass"] for ch in checks)
    n_v = sum(ch["agent_plus_verifier"]["pass"] for ch in checks)
    return {
        "n_checks": 5,
        "unverified_agent_passes": int(n_u),
        "agent_plus_verifier_passes": int(n_v),
        "label_shuffle": null,
        "golden_set": gold,
        "checks": checks,
        "verification_tax": {
            "before_ai": {"analysis": 0.70, "verification": 0.30, "hours": 100},
            "with_agents": {"analysis": 0.20, "verification": 0.80},
            "speaker_token_cost_usd": 20,
        },
    }


def render_figure(a, b, c, d, path: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })
    fig = plt.figure(figsize=(16.2, 11.6), dpi=180, facecolor="white")
    gs = fig.add_gridspec(
        2, 2, hspace=0.58, wspace=0.34,
        left=0.07, right=0.985, top=0.86, bottom=0.10,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    fig.suptitle(
        "AI agents in a data scientist's workflow  —  IBM Telco Customer Churn (n = 7,043)",
        fontweight="bold", fontsize=14.2, color=PAL["ink"], y=0.975,
    )
    fig.text(
        0.50, 0.922,
        "Wren AI MDL semantic layer   ·   reverse causation   ·   "
        "AutoML leakage   ·   deterministic verifier   ·   "
        "verification tax  70/30  →  20/80",
        ha="center", va="center", fontsize=8.6, color=PAL["muted"],
    )

    # A — SQL metric spread
    defs = a["definitions"]
    order = [
        ("all_customers", "All customers\n(MDL pin)", PAL["right"]),
        ("mature_tenure_ge_6", "Mature\ntenure ≥ 6 mo", PAL["wrong"]),
        ("recurring_contract", "Recurring\ncontract", PAL["gold"]),
        ("revenue_weighted_mrr", "Revenue-weighted\nMRR churn", PAL["blue"]),
    ]
    xs = np.arange(len(order))
    vals = [100 * defs[k]["churn_rate"] for k, _, _ in order]
    colors = [col for _, _, col in order]
    bars = ax_a.bar(xs, vals, color=colors, width=0.70, zorder=3)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([lab for _, lab, _ in order], fontweight="bold", fontsize=8.3)
    ax_a.set_ylabel("churn rate  (%)", fontweight="bold")
    ax_a.set_ylim(0, max(vals) * 1.28)
    ax_a.set_title("A. Four legal SQL churn rates, zero SQL errors",
                   fontweight="bold", pad=9, loc="left")
    for bar, v in zip(bars, vals):
        ax_a.annotate(
            f"{v:.2f}%", xy=(bar.get_x() + bar.get_width() / 2, v),
            xytext=(0, 5), textcoords="offset points",
            ha="center", va="bottom", fontsize=9, fontweight="bold", color=PAL["ink"],
        )
    pin = a["mdl_contract"]["pinned_churn_rate_pct"]
    ax_a.axhline(pin, color=PAL["right"], ls="--", lw=1.15, zorder=2)
    ax_a.set_xlabel(
        f"spread {a['spread_pp']:.1f} pp   ·   max/min = {a['ratio_max_min']:.1f}×"
        f"   ·   agent silently returned {a['unverified_agent']['churn_rate_pct']:.2f}% (mature)",
        fontweight="bold", fontsize=7.7, color=PAL["muted"], labelpad=8,
    )

    # B — crude RR vs Mantel-Haenszel RR (same units)
    cp = b["cancel_path_support_tickets"]
    labels = [
        "Fiber optic\n(vs Contract)",
        "Electronic check\n(vs Contract)",
        "TechSupport=No\n(vs Contract)",
        "Support contact\n(cancel-path)",
    ]
    crude_v = [
        b["fiber_optic"]["crude"]["risk_ratio"],
        b["electronic_check"]["crude"]["risk_ratio"],
        b["tech_support_no_addon"]["crude"]["risk_ratio"],
        cp["crude"]["risk_ratio"],
    ]
    adj_v = [
        b["fiber_optic"]["mh_by_contract"]["mantel_haenszel_rr"],
        b["electronic_check"]["mh_by_contract"]["mantel_haenszel_rr"],
        b["tech_support_no_addon"]["mh_by_contract"]["mantel_haenszel_rr"],
        cp["product_tickets_only"]["risk_ratio"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax_b.bar(x - w / 2, crude_v, w, color=PAL["wrong"],
                  label="Crude RR  (agent)", zorder=3)
    b2 = ax_b.bar(x + w / 2, adj_v, w, color=PAL["right"],
                  label="Stratified RR  (verifier)", zorder=3)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels, fontweight="bold", fontsize=8.0)
    ax_b.set_ylabel("risk ratio", fontweight="bold")
    ax_b.set_title("B. Crude 3.5× support finding is reverse causation",
                   fontweight="bold", pad=9, loc="left")
    ax_b.axhline(1.0, color=PAL["muted"], ls=":", lw=1.0, zorder=1)
    ax_b.legend(loc="upper left", frameon=False, fontsize=8.0)
    ax_b.set_ylim(0, max(crude_v + adj_v) * 1.38)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_b.annotate(
                f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.7, fontweight="bold",
            )
    ax_b.set_xlabel(
        "Contract-stratified Mantel–Haenszel RR  ·  cancel-path recoded out → RR ≈ 1.0",
        fontweight="bold", fontsize=7.7, color=PAL["muted"], labelpad=8,
    )

    # C — AUC comparison
    names = [
        "Agent AutoML\n(post-churn cols)",
        "Human+AI LGB\n(pre-churn only)",
        "LogReg\nbaseline",
        "Shuffle null\n(clean features)",
    ]
    means = [
        c["unsupervised_agent_automl"]["roc_auc"]["mean"],
        c["human_plus_ai_lightgbm"]["roc_auc"]["mean"],
        c["logistic_regression_baseline"]["roc_auc"]["mean"],
        d["label_shuffle"]["mean_auc"],
    ]
    stds = [
        c["unsupervised_agent_automl"]["roc_auc"]["std"],
        c["human_plus_ai_lightgbm"]["roc_auc"]["std"],
        c["logistic_regression_baseline"]["roc_auc"]["std"],
        d["label_shuffle"]["std_auc"],
    ]
    cols_c = [PAL["wrong"], PAL["right"], PAL["blue"], PAL["muted"]]
    x = np.arange(len(names))
    bars = ax_c.bar(
        x, means, color=cols_c, width=0.66, zorder=3,
        yerr=stds, capsize=3, error_kw={"lw": 1.0, "ecolor": PAL["ink"]},
    )
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(names, fontweight="bold", fontsize=8.2)
    ax_c.set_ylabel("5-fold stratified ROC-AUC", fontweight="bold")
    ax_c.set_title("C. AutoML AUC ≈ 0.99 is a post-churn column",
                   fontweight="bold", pad=9, loc="left")
    ax_c.set_ylim(0.42, 1.14)
    ax_c.axhline(0.50, color=PAL["muted"], ls=":", lw=1.0)
    ax_c.text(3.38, 0.508, "chance", fontsize=7.3, color=PAL["muted"],
              va="bottom", ha="left")
    for bar, m, s in zip(bars, means, stds):
        ax_c.annotate(
            f"{m:.3f}", xy=(bar.get_x() + bar.get_width() / 2, m + s),
            xytext=(0, 5), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold",
        )
    leak_bits = "   ".join(
        f"{u['feature'].replace('post_churn_', '').replace('_', ' ')} {u['univariate_auc']:.2f}"
        for u in c["leakage_feature_aucs"]
    )
    ax_c.set_xlabel(
        f"leakage univariate AUC   {leak_bits}",
        fontweight="bold", fontsize=7.6, color=PAL["wrong"], labelpad=8,
    )

    # D — verifier checklist (yticklabels + two marker columns)
    short = [
        "1  MDL semantic pin",
        "2  Leakage AUC > 0.90",
        "3  Label-shuffle null",
        "4  Reverse-causation",
        "5  Golden-set cohorts",
    ]
    yrows = np.arange(len(short) - 1, -1, -1, dtype=float)
    ax_d.set_xlim(-0.55, 1.55)
    ax_d.set_ylim(-0.75, 5.15)
    ax_d.set_yticks(yrows)
    ax_d.set_yticklabels(short, fontweight="bold", fontsize=8.6)
    ax_d.tick_params(axis="y", length=0, pad=8)
    ax_d.set_xticks([0.0, 1.0])
    ax_d.set_xticklabels(
        [f"Unverified agent\n{d['unverified_agent_passes']}/5 pass",
         f"Agent + verifier\n{d['agent_plus_verifier_passes']}/5 pass"],
        fontweight="bold", fontsize=8.4,
    )
    ax_d.set_title("D. Five automated checks  —  the verification tax",
                   fontweight="bold", pad=9, loc="left")
    ax_d.spines["left"].set_visible(False)
    for yrow, ch in zip(yrows, d["checks"]):
        u_ok = ch["unverified_agent"]["pass"]
        v_ok = ch["agent_plus_verifier"]["pass"]
        for xcol, ok in ((0.0, u_ok), (1.0, v_ok)):
            ax_d.scatter(
                [xcol], [yrow], s=620, marker="s", zorder=4,
                color=PAL["right"] if ok else PAL["wrong"],
                edgecolors=PAL["ink"], linewidths=0.45,
            )
            ax_d.text(
                xcol, yrow, "PASS" if ok else "FAIL",
                ha="center", va="center", fontsize=7.4, fontweight="bold",
                color="white", zorder=5,
            )
    ax_d.set_xlabel(
        "Deterministic checkers sit beside the LLM  ·  a separate verifier owns the gate",
        fontweight="bold", fontsize=7.6, color=PAL["muted"], labelpad=10,
    )

    fig.text(
        0.50, 0.018,
        "You can delegate SQL, EDA, and AutoML. You cannot delegate the metric definition, "
        "the leakage check, or the decision.   ·   IBM Telco  ·   LightGBM 4.7  ·   DuckDB 2.0  ·   Wren-style MDL",
        ha="center", va="center", fontsize=7.7, fontweight="bold", color=PAL["muted"],
    )
    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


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
    df = load_telco()
    con = connect(df)
    a = pillar_a(con)
    b = pillar_b(df, rng)
    c = pillar_c(df, rng)
    d = pillar_d(con, df, a, b, c)
    fig_path = ART / "row13_ai_agents_ds_workflow.png"
    render_figure(a, b, c, d, fig_path)
    metrics = {
        "talk": "Maksym Bilychenko — How AI Agents Work in a Data Scientist's Workflow",
        "video": "https://www.youtube.com/watch?v=h9dCOvHOv8A",
        "source": {
            "dataset": "IBM Telco Customer Churn",
            "n_rows": int(len(df)),
            "n_churned": int(df["y"].sum()),
            "churn_rate": float(df["y"].mean()),
            "n_columns": 21,
            "path": str(DATA),
            "url": SOURCE_URL,
        },
        "pillar_a_semantic_layer": a,
        "pillar_b_confounding_reverse_causation": b,
        "pillar_c_automl_leakage": c,
        "pillar_d_verifier_suite": d,
        "artifacts": {
            "figure": str(fig_path),
            "mdl": a["mdl_contract"]["path"],
        },
        "icl_schema_semantic_error_share": 0.82,
        "libraries": ["duckdb", "lightgbm", "scikit-learn", "pyyaml", "Wren AI MDL"],
    }
    out = ART / "level2_metrics.json"
    out.write_text(json.dumps(js(metrics), indent=2))
    print("=== Level 2: IBM Telco (n=7043) — four pillars ===")
    print(f"A  rates %  all={a['definitions']['all_customers']['churn_rate_pct']:.2f}  "
          f"mature={a['definitions']['mature_tenure_ge_6']['churn_rate_pct']:.2f}  "
          f"recurring={a['definitions']['recurring_contract']['churn_rate_pct']:.2f}  "
          f"mrr={a['definitions']['revenue_weighted_mrr']['churn_rate_pct']:.2f}  "
          f"spread={a['spread_pp']:.2f} pp")
    cp = b["cancel_path_support_tickets"]
    print(f"B  support crude RR={cp['crude']['risk_ratio']:.2f}×  "
          f"product-only RR={cp['product_tickets_only']['risk_ratio']:.2f}×  "
          f"fiber crude OR={b['fiber_optic']['crude']['odds_ratio']:.2f}  "
          f"MH={b['fiber_optic']['mh_by_contract']['mantel_haenszel_or']:.2f}")
    print(f"C  leaky AUC={c['unsupervised_agent_automl']['roc_auc']['mean']:.3f}  "
          f"clean LGB={c['human_plus_ai_lightgbm']['roc_auc']['mean']:.3f}  "
          f"logreg={c['logistic_regression_baseline']['roc_auc']['mean']:.3f}")
    print(f"D  unverified {d['unverified_agent_passes']}/5  "
          f"verifier {d['agent_plus_verifier_passes']}/5  "
          f"shuffle={d['label_shuffle']['mean_auc']:.3f}")
    print(f"Wrote {out}")
    print(f"Wrote {fig_path}")


if __name__ == "__main__":
    main()
