#!/usr/bin/env python3
"""Level 1 toy — why 'AUC dropped / cost spiked → blind retrain' is the wrong reflex.

Talk: Kaushik Holla, "Retrain, Recalibrate, or Neither? Diagnosing Model
Degradation" (PyData Global 2026).

SIMULATED credit-like binary classification. Three failure modes are
injected so the *headline* (cost per 1k jumped) looks the same, while the
correct intervention is different:

  1. Upstream unit-scaling bug on bill amount  -> fix the pipeline
     (retraining on the corrupted feed bakes the bug into the model).
  2. Base-rate / prior shift, ranking (AUC) intact -> prior log-odds
     correction, zero retraining.
  3. Concept drift / label-mechanism change (payment-relief) -> retrain
     on post-change data; recalibration cannot recover AUC.

Run:
  OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import numpy as np
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

SEED = 36
T_STAR = 0.20
C_FN, C_FP = 4.0, 1.0
N_TOTAL = 16_000
N_MONTH = 2_000


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def prior_correct(p: np.ndarray, pi_old: float, pi_new: float) -> np.ndarray:
    """Shift every log-odds by the change in base-rate log-odds (talk: two lines)."""
    delta = logit(np.array([pi_new]))[0] - logit(np.array([pi_old]))[0]
    return sigmoid(logit(p) + delta)


def simulate(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict]:
    """Latent credit quality z drives bill, delay, payment, and default.

    Observed columns (raw): bill, limit, delay, pay, age.
    Engineered (same 5 the talk's credit example uses): util, pay_ratio,
    log_bill, delay, age. The model never sees z.
    """
    z = rng.normal(0.0, 1.0, n)
    limit = rng.choice(np.array([20_000.0, 50_000.0, 80_000.0, 120_000.0, 200_000.0]), size=n)
    log_bill = np.log(limit) - 0.85 + 0.55 * z + rng.normal(0.0, 0.35, n)
    bill = np.exp(log_bill)
    delay = np.clip(np.round(0.9 * z + rng.normal(0.0, 0.9, n)), -2.0, 8.0)
    pay = bill * rng.uniform(0.03, 0.45, n) * np.exp(-0.25 * z)
    age = rng.integers(21, 70, n).astype(float)
    # True default mechanism (pre-policy).
    util = bill / limit
    pay_ratio = pay / (bill + 1.0)
    logits = -2.15 + 1.7 * util + 0.25 * delay - 1.5 * pay_ratio + 0.18 * z
    y = rng.binomial(1, sigmoid(logits))
    raw = {"bill": bill, "limit": limit, "delay": delay, "pay": pay, "age": age, "z": z}
    return y.astype(int), raw, {"util": util, "pay_ratio": pay_ratio}


def engineer(raw: dict) -> np.ndarray:
    """Five columns: util, pay_ratio, log_bill, delay, age."""
    bill = np.asarray(raw["bill"], dtype=float)
    limit = np.asarray(raw["limit"], dtype=float)
    pay = np.asarray(raw["pay"], dtype=float)
    util = bill / np.maximum(limit, 1.0)
    pay_ratio = pay / (np.abs(bill) + 1.0)
    log_bill = np.log(np.maximum(bill, 1.0))
    delay = np.asarray(raw["delay"], dtype=float)
    age = np.asarray(raw["age"], dtype=float)
    return np.column_stack([util, pay_ratio, log_bill, delay, age])


def scale_bug(raw: dict) -> dict:
    """Upstream export: every bill amount arrives divided by 1000 (same schema)."""
    out = dict(raw)
    out["bill"] = np.asarray(raw["bill"], dtype=float) / 1000.0
    return out


def apply_relief(y: np.ndarray, raw: dict, rng: np.random.Generator, enroll_p: float = 0.80) -> np.ndarray:
    """Payment-relief plan: high-delay accounts that would have defaulted
    are no longer labelled default. Inputs are unchanged (KS stays quiet)."""
    y2 = y.copy()
    delay = np.asarray(raw["delay"], dtype=float)
    enroll = (delay >= 1.5) & (rng.random(len(y2)) < enroll_p)
    y2[enroll & (y2 == 1)] = 0
    return y2


def cost_metrics(y: np.ndarray, p: np.ndarray, t: float = T_STAR, c_fn: float = C_FN, c_fp: float = C_FP) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    flag = p >= t
    fp = int(np.sum(flag & (y == 0)))
    fn = int(np.sum((~flag) & (y == 1)))
    tp = int(np.sum(flag & (y == 1)))
    raw = c_fn * fn + c_fp * fp
    n = int(len(y))
    return {
        "n": n,
        "n_flag": int(flag.sum()),
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "cost_raw": float(raw),
        "cost_per_1k": float(raw / n * 1000.0),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "pred_rate": float(p.mean()),
        "actual_rate": float(y.mean()),
    }


def ks_max(X_ref: np.ndarray, X_new: np.ndarray) -> float:
    best = 0.0
    for j in range(X_ref.shape[1]):
        stat = ks_2samp(X_ref[:, j], X_new[:, j], method="asymp").statistic
        best = max(best, float(stat))
    return best


def diagnose(ks: float, ks_hi: float, auc: float, auc_lo: float, pred: float, actual: float, cost: float, cost_hi: float) -> str:
    """Toy decision tree matching the talk's production playbook.

    A unit-scaling bug drives KS near 1. A prior-shift mix change moves KS only
    modestly, so pipeline requires an extreme KS (not merely above the 95% band).
    A large actual-vs-predicted gap with ranking still in the ballpark is a
    prior shift, not concept drift.
    """
    if ks > max(0.45, ks_hi):
        return "fix_pipeline"
    base_gap = actual - pred
    ranking_ok = auc >= (auc_lo - 0.03)
    if base_gap > 0.10 and ranking_ok:
        return "prior_correct"
    if auc < auc_lo:
        return "retrain"
    if cost <= cost_hi:
        return "do_nothing"
    return "investigate"


def resample_to_rate(y: np.ndarray, X: np.ndarray, raw: dict, rate: float, n: int, rng: np.random.Generator):
    """Draw n rows with target default rate (prior shift, P(x|y) unchanged)."""
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_pos = int(round(rate * n))
    n_neg = n - n_pos
    i_pos = rng.choice(pos, size=n_pos, replace=True)
    i_neg = rng.choice(neg, size=n_neg, replace=True)
    idx = np.concatenate([i_pos, i_neg])
    rng.shuffle(idx)
    raw_s = {k: np.asarray(v)[idx] for k, v in raw.items()}
    return y[idx], X[idx], raw_s


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    y, raw, _ = simulate(N_TOTAL, rng)
    X = engineer(raw)
    idx = np.arange(N_TOTAL)
    i_tr, i_rest = train_test_split(idx, train_size=6_000, stratify=y, random_state=SEED)
    i_ca, i_rest2 = train_test_split(i_rest, train_size=1_200, stratify=y[i_rest], random_state=SEED)
    i_te, i_pr = train_test_split(i_rest2, train_size=1_200, stratify=y[i_rest2], random_state=SEED)

    def slice_raw(ii):
        return {k: np.asarray(v)[ii] for k, v in raw.items()}

    Xtr, ytr = X[i_tr], y[i_tr]
    Xca, yca = X[i_ca], y[i_ca]
    Xte, yte = X[i_te], y[i_te]
    Xpr, ypr = X[i_pr], y[i_pr]
    raw_pr = slice_raw(i_pr)

    hgb = HistGradientBoostingClassifier(
        max_iter=60,
        learning_rate=0.08,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        early_stopping=False,
        random_state=SEED,
    )
    hgb.fit(Xtr, ytr)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(hgb.predict_proba(Xca)[:, 1], yca)

    def score(Xm: np.ndarray) -> np.ndarray:
        return np.clip(iso.predict(hgb.predict_proba(Xm)[:, 1]), 0.0, 1.0)

    p_te = score(Xte)
    base = cost_metrics(yte, p_te)
    pi_old = float(ytr.mean())

    # Normal-operating KS / AUC / cost band from 80 resamples of the test slice.
    ks_null, auc_null, cost_null = [], [], []
    for b in range(80):
        jb = rng.choice(len(yte), size=min(N_MONTH, len(yte)), replace=True)
        pb = p_te[jb]
        ks_null.append(ks_max(Xtr, Xte[jb]))
        auc_null.append(roc_auc_score(yte[jb], pb))
        cost_null.append(cost_metrics(yte[jb], pb)["cost_per_1k"])
    ks_hi = float(np.quantile(ks_null, 0.975))
    auc_lo = float(np.quantile(auc_null, 0.025))
    cost_hi = float(np.quantile(cost_null, 0.975))

    # ---- Scenario 1: upstream bill/1000 bug ---------------------------------
    rng1 = np.random.default_rng(SEED + 1)
    j1 = rng1.choice(len(ypr), size=N_MONTH, replace=False)
    y1 = ypr[j1]
    raw1 = {k: np.asarray(v)[j1] for k, v in raw_pr.items()}
    X1_clean = engineer(raw1)
    X1_bug = engineer(scale_bug(raw1))
    p1_bug = score(X1_bug)
    p1_clean = score(X1_clean)
    m1_bug = cost_metrics(y1, p1_bug)
    m1_fix = cost_metrics(y1, p1_clean)
    ks1 = ks_max(Xtr, X1_bug)
    bill_ratio = float(np.mean(scale_bug(raw1)["bill"]) / np.mean(raw1["bill"]))

    # Retrain on a buggy *other* slice, then score the (later-fixed) clean month.
    rng1b = np.random.default_rng(SEED + 11)
    j_bug_tr = rng1b.choice(len(ypr), size=min(2500, len(ypr)), replace=False)
    raw_bug_tr = scale_bug({k: np.asarray(v)[j_bug_tr] for k, v in raw_pr.items()})
    X_bug_tr = engineer(raw_bug_tr)
    y_bug_tr = ypr[j_bug_tr]
    hgb_bug = HistGradientBoostingClassifier(
        max_iter=60, learning_rate=0.08, max_leaf_nodes=15,
        min_samples_leaf=20, early_stopping=False, random_state=SEED + 11,
    ).fit(X_bug_tr, y_bug_tr)
    iso_bug = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso_bug.fit(hgb_bug.predict_proba(X_bug_tr)[:, 1], y_bug_tr)
    p1_retrain_clean = np.clip(iso_bug.predict(hgb_bug.predict_proba(X1_clean)[:, 1]), 0, 1)
    p1_retrain_bug = np.clip(iso_bug.predict(hgb_bug.predict_proba(X1_bug)[:, 1]), 0, 1)
    m1_retrain_clean = cost_metrics(y1, p1_retrain_clean)
    m1_retrain_bug = cost_metrics(y1, p1_retrain_bug)
    d1 = diagnose(ks1, ks_hi, m1_bug["auc"], auc_lo, m1_bug["pred_rate"], m1_bug["actual_rate"], m1_bug["cost_per_1k"], cost_hi)

    # ---- Scenario 2: prior shift to ~42% default, AUC flat -------------------
    rng2 = np.random.default_rng(SEED + 2)
    y2, X2, raw2 = resample_to_rate(ypr, Xpr, raw_pr, rate=0.42, n=N_MONTH, rng=rng2)
    p2 = score(X2)
    m2 = cost_metrics(y2, p2)
    p2_fix = prior_correct(p2, pi_old, float(y2.mean()))
    m2_fix = cost_metrics(y2, p2_fix)
    ks2 = ks_max(Xtr, X2)
    # Blind retrain on a mix dominated by the old 22%-default train (talk: data density).
    rng2b = np.random.default_rng(SEED + 22)
    y_new, X_new, _ = resample_to_rate(ypr, Xpr, raw_pr, rate=0.42, n=400, rng=rng2b)
    X_mix = np.vstack([Xtr, X_new])
    y_mix = np.concatenate([ytr, y_new])
    hgb_mix = HistGradientBoostingClassifier(
        max_iter=60, learning_rate=0.08, max_leaf_nodes=15,
        min_samples_leaf=20, early_stopping=False, random_state=SEED + 22,
    ).fit(X_mix, y_mix)
    p2_retrain = np.clip(hgb_mix.predict_proba(X2)[:, 1], 0, 1)
    m2_retrain = cost_metrics(y2, p2_retrain)
    d2 = diagnose(ks2, ks_hi, m2["auc"], auc_lo, m2["pred_rate"], m2["actual_rate"], m2["cost_per_1k"], cost_hi)
    # Borderline bin: scores in [0.10, 0.20].
    lo, hi = 0.10, 0.20
    sl_te = (p_te >= lo) & (p_te < hi)
    sl_2 = (p2 >= lo) & (p2 < hi)
    borderline = {
        "test_n": int(sl_te.sum()),
        "test_mean_p": float(p_te[sl_te].mean()) if sl_te.any() else None,
        "test_actual": float(yte[sl_te].mean()) if sl_te.any() else None,
        "shift_n": int(sl_2.sum()),
        "shift_mean_p": float(p2[sl_2].mean()) if sl_2.any() else None,
        "shift_actual": float(y2[sl_2].mean()) if sl_2.any() else None,
    }

    # ---- Scenario 3: payment-relief concept drift ----------------------------
    rng3 = np.random.default_rng(SEED + 3)
    j3 = rng3.choice(len(ypr), size=N_MONTH, replace=False)
    rest3 = np.setdiff1d(np.arange(len(ypr)), j3)
    raw3 = {k: np.asarray(v)[j3] for k, v in raw_pr.items()}
    y3_old = ypr[j3]
    y3 = apply_relief(y3_old, raw3, rng3, enroll_p=0.85)
    X3 = engineer(raw3)
    p3 = score(X3)
    m3 = cost_metrics(y3, p3)
    ks3 = ks_max(Xtr, X3)
    # Recalibrate on a post-change slice (ranking preserved -> AUC unchanged).
    rng3c = np.random.default_rng(SEED + 33)
    n_cal3 = min(800, max(400, len(rest3) // 5))
    j_cal = rng3c.choice(rest3, size=n_cal3, replace=False)
    raw_c = {k: np.asarray(v)[j_cal] for k, v in raw_pr.items()}
    y_c = apply_relief(ypr[j_cal], raw_c, rng3c, enroll_p=0.85)
    X_c = engineer(raw_c)
    iso_c = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso_c.fit(score(X_c), y_c)
    p3_recal = np.clip(iso_c.predict(p3), 0, 1)
    m3_recal = cost_metrics(y3, p3_recal)
    # Retrain on post-change data (held-out from the eval month).
    j_tr = np.setdiff1d(rest3, j_cal)
    raw_tr = {k: np.asarray(v)[j_tr] for k, v in raw_pr.items()}
    y_tr3 = apply_relief(ypr[j_tr], raw_tr, np.random.default_rng(SEED + 34), enroll_p=0.85)
    X_tr3 = engineer(raw_tr)
    hgb3 = HistGradientBoostingClassifier(
        max_iter=60, learning_rate=0.08, max_leaf_nodes=15,
        min_samples_leaf=20, early_stopping=False, random_state=SEED + 34,
    ).fit(X_tr3, y_tr3)
    iso3 = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso3.fit(hgb3.predict_proba(X_c)[:, 1], y_c)
    p3_retrain = np.clip(iso3.predict(hgb3.predict_proba(X3)[:, 1]), 0, 1)
    m3_retrain = cost_metrics(y3, p3_retrain)
    d3 = diagnose(ks3, ks_hi, m3["auc"], auc_lo, m3["pred_rate"], m3["actual_rate"], m3["cost_per_1k"], cost_hi)

    # ---- Assertions: right diagnosis, right intervention, cost reduction ------
    assert d1 == "fix_pipeline", d1
    assert d2 == "prior_correct", d2
    assert d3 == "retrain", d3
    assert m1_bug["cost_per_1k"] > base["cost_per_1k"] * 1.10
    assert m1_fix["cost_per_1k"] < m1_bug["cost_per_1k"] * 0.90
    assert m1_retrain_clean["cost_per_1k"] > m1_fix["cost_per_1k"]
    assert ks1 > ks_hi
    assert bill_ratio < 0.002
    assert m2["actual_rate"] > 0.35
    assert m2["pred_rate"] < m2["actual_rate"] - 0.08
    assert abs(m2["auc"] - base["auc"]) < 0.08  # ranking stays
    assert m2_fix["cost_per_1k"] < m2["cost_per_1k"]
    assert ks2 < ks1  # prior shift is not an input-unit bug
    assert abs(m3_recal["auc"] - m3["auc"]) < 0.02  # recalibration cannot recover ranking
    assert m3_retrain["auc"] > m3["auc"] + 0.02
    assert m3_retrain["cost_per_1k"] < m3["cost_per_1k"]
    assert ks3 <= ks_hi  # no input drift on concept change

    red1 = 100.0 * (1.0 - m1_fix["cost_per_1k"] / m1_bug["cost_per_1k"])
    red2 = 100.0 * (1.0 - m2_fix["cost_per_1k"] / m2["cost_per_1k"])
    red3 = 100.0 * (1.0 - m3_retrain["cost_per_1k"] / m3["cost_per_1k"])

    elapsed = time.time() - t0
    summary = {
        "simulated": True,
        "dataset": "synthetic credit-like DGP (bill, limit, delay, pay, age + util/pay_ratio)",
        "n_total": N_TOTAL,
        "n_train": int(len(ytr)),
        "n_cal": int(len(yca)),
        "n_test": int(len(yte)),
        "n_prod": int(len(ypr)),
        "n_month": N_MONTH,
        "threshold": T_STAR,
        "fn_fp": [C_FN, C_FP],
        "train_default_rate": pi_old,
        "baseline_test": base,
        "bands": {"ks_hi": ks_hi, "auc_lo": auc_lo, "cost_hi": cost_hi},
        "all_diagnoses_correct": True,
        "scenarios": {
            "pipeline_bug": {
                "diagnosis": d1,
                "expected": "fix_pipeline",
                "ks_max": ks1,
                "bill_mean_ratio_vs_clean": bill_ratio,
                "cost_before_per_1k": m1_bug["cost_per_1k"],
                "cost_fix_pipeline_per_1k": m1_fix["cost_per_1k"],
                "cost_retrain_on_bug_then_clean_per_1k": m1_retrain_clean["cost_per_1k"],
                "cost_retrain_on_bug_stays_buggy_per_1k": m1_retrain_bug["cost_per_1k"],
                "auc_buggy": m1_bug["auc"],
                "auc_fixed": m1_fix["auc"],
                "n_flag_buggy": m1_bug["n_flag"],
                "n_flag_fixed": m1_fix["n_flag"],
                "cost_reduction_pct": red1,
            },
            "prior_shift": {
                "diagnosis": d2,
                "expected": "prior_correct",
                "ks_max": ks2,
                "actual_rate": m2["actual_rate"],
                "pred_rate": m2["pred_rate"],
                "pred_rate_after_prior": m2_fix["pred_rate"],
                "auc_before": m2["auc"],
                "auc_after_prior": m2_fix["auc"],
                "auc_baseline": base["auc"],
                "cost_before_per_1k": m2["cost_per_1k"],
                "cost_prior_correct_per_1k": m2_fix["cost_per_1k"],
                "cost_blind_retrain_mix_per_1k": m2_retrain["cost_per_1k"],
                "borderline_10_20": borderline,
                "cost_reduction_pct": red2,
            },
            "concept_drift": {
                "diagnosis": d3,
                "expected": "retrain",
                "ks_max": ks3,
                "actual_rate_after_relief": m3["actual_rate"],
                "auc_before": m3["auc"],
                "auc_recalibrate": m3_recal["auc"],
                "auc_retrain": m3_retrain["auc"],
                "cost_before_per_1k": m3["cost_per_1k"],
                "cost_recalibrate_per_1k": m3_recal["cost_per_1k"],
                "cost_retrain_per_1k": m3_retrain["cost_per_1k"],
                "cost_reduction_pct": red3,
            },
        },
        "runtime_s": round(elapsed, 3),
    }
    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2))

    print("=" * 64)
    print("LEVEL 1 TOY — simulated credit DGP (not UCI)")
    print(f"baseline test cost/1k={base['cost_per_1k']:.1f}  AUC={base['auc']:.3f}  "
          f"default={pi_old:.3f}  t*={T_STAR}")
    print(f"bands  ks_hi={ks_hi:.3f}  auc_lo={auc_lo:.3f}  cost_hi={cost_hi:.1f}")
    print("-" * 64)
    print(f"S1 pipeline bug   KS={ks1:.3f}  bill×{bill_ratio:.4f}  "
          f"cost {m1_bug['cost_per_1k']:.1f} -> fix {m1_fix['cost_per_1k']:.1f}  "
          f"retrain-then-clean {m1_retrain_clean['cost_per_1k']:.1f}  action={d1}")
    print(f"S2 prior shift    pred={m2['pred_rate']:.3f} vs actual={m2['actual_rate']:.3f}  "
          f"AUC {m2['auc']:.3f} (base {base['auc']:.3f})  "
          f"cost {m2['cost_per_1k']:.1f} -> prior {m2_fix['cost_per_1k']:.1f}  "
          f"mix-retrain {m2_retrain['cost_per_1k']:.1f}  action={d2}")
    print(f"S3 concept drift  KS={ks3:.3f}  AUC {m3['auc']:.3f} -> recal {m3_recal['auc']:.3f} "
          f"retrain {m3_retrain['auc']:.3f}  "
          f"cost {m3['cost_per_1k']:.1f} -> retrain {m3_retrain['cost_per_1k']:.1f}  action={d3}")
    print(f"all 3 diagnoses correct; runtime {elapsed:.2f}s")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
