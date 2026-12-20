# Slide Plan — Row 36: Retrain, Recalibrate, or Neither?

- **Source Talk**: Kaushik Holla — *Retrain, Recalibrate, or Neither? Diagnosing Model Degradation* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=7iD3zd-Jc28
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_36_retrain_recalibrate_or_neither/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_36_retrain_recalibrate_or_neither/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_36_retrain_recalibrate_or_neither/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_36_retrain_recalibrate_or_neither/artifacts/row36_retrain_recalibrate_or_neither.png`
- **GPU Needed**: No (sklearn HGB + FrozenEstimator/CalibratedClassifierCV on CPU; both scripts exit 0)

---

## Slide 1 — Cost spiked. Blind retrain is the wrong default.

**Headline**: *Three months can post the same “cost jumped” Slack. Only one of them wants a new model.*

**Core Idea (Level 1 Toy — SIMULATED credit DGP, 16,000 rows, seed 36; FN:FP = 4:1, Bayes t* = 0.20)**:
- Shipped HGB + isotonic on a 6k/1.2k/1.2k/7.6k train/cal/test/prod split. Test cost/1k = **479.2**, AUC = **0.761**, train default rate = **20.6%**.
- Each failure mode is a 2,000-account month whose *headline* is a cost spike. A diagnostic engine that looks at KS, AUC, and the predicted-vs-actual base rate routes all three correctly.

| Failure mode | What you see | Wrong reflex | Targeted fix | Cost /1k |
|---|---|---|---|---|
| **Upstream bill/1000** | KS = **1.00**, bill mean × **0.0010**, flags → 0 | Retrain on the buggy feed | **Fix the pipeline** | **812.0 → 494.5** (−39.1%). Retrain-then-score-on-clean: **797.0** (bug baked in). |
| **Prior shift to 42%** | Pred **24.4%** vs actual **42%**, AUC **0.735** (test 0.761) | Retrain on old+new mix | **Prior log-odds correction** (0 retrain) | **706.5 → 574.0** (−18.8%). Mix-retrain (old data dominates): **712.5**. |
| **Payment-relief labels** | KS = **0.024** (quiet), AUC **0.636** | Recalibrate | **Retrain on post-change labels** | AUC recal **0.622** (ranking unchanged). Retrain AUC **0.681**, cost **581.5 → 532.5**. |

- Borderline scores in [0.10, 0.20]: test actual default **11.6%** (mean p **16.3%**); after the prior shift they default at **31.9%** with mean p still **17.0%** — the ranking is fine, the probabilities are from a 21% world.

**Short Code Snippet (Bayes threshold + prior correction + the routing)**:
```python
t_star = 1 / (1 + c_fn / c_fp)   # 0.20 when FN:FP = 4:1

def prior_correct(p, pi_old, pi_new):
    lo = np.log(p / (1 - p))
    lo += np.log((pi_new / (1 - pi_new)) / (pi_old / (1 - pi_old)))
    return 1 / (1 + np.exp(-lo))

# extreme KS (unit bug) → fix pipeline
# actual − pred gap, AUC still in ballpark → prior_correct
# ECE-above-t* spike, ranking intact → recalibrate
# FN:FP memo → retune t* = 1/(1+c_fn)
# AUC collapsed, KS quiet → retrain
# else in-band → do nothing
```

**Bottom Takeaway**: *The metric that moved tells you which tool to reach for. Retraining is for a changed P(y|x), not for a broken export, a new base rate, or a new loss ratio.*

---

## Slide 2 — UCI credit default: six production months, six different fixes

**Headline**: *On 30,000 real UCI accounts we ship HGB+Platt (cost/1k **482.7**, AUC **0.784**, Brier **0.134**, ECE **0.012**). A 200-month band plus six injected prod months recovers Holla’s playbook.*

**Real Open-Source Dataset**:
- UCI Default of Credit Card Clients, cached at `/workspace/pydata-hackathon/data/row36_uci_credit/uci_credit_card_default.csv`. **30,000** accounts, default rate **22.12%**, 23 raw columns (LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE, PAY_0..PAY_6, BILL_AMT1..6, PAY_AMT1..6).
- **14 engineered features** (37 total): `util_1`, `util_mean`, `util_max`, `pay_ratio_1`, `pay_ratio_mean`, `max_delay`, `mean_delay`, `n_delayed`, `n_duly`, `bill_trend`, `pay_trend`, `total_bill`, `total_pay`, `pay_to_bill`.
- Stratified split **15,000 / 3,000 / 3,000 / 9,000** train/cal/test/prod_pool. sklearn 1.10 `FrozenEstimator` + `CalibratedClassifierCV` (`cv=None`) for Platt and isotonic. t* = **0.20**. Cost = (4·FN + 1·FP) per 1,000 accounts.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

Six model variants on test (n=3,000). Cost winner, and the model we ship, is **HGB+Platt**. Talk shipped HGB+isotonic.

| Model | AUC | Brier | ECE | ECE ≥ t* | Cost /1k | Flags /3k |
|---|---|---|---|---|---|---|
| **HGB+Platt (shipped)** | **0.784** | **0.134** | 0.012 | 0.022 | **482.7** | 1,046 |
| HGB+isotonic (talk’s pick) | 0.783 | 0.134 | **0.010** | **0.019** | 491.3 | 772 |
| HGB uncalibrated | 0.784 | 0.133 | 0.015 | 0.026 | 484.7 | 1,057 |
| LR+Platt | 0.746 | 0.142 | 0.013 | 0.027 | 510.0 | 948 |
| LR uncalibrated | 0.746 | 0.142 | 0.012 | 0.026 | 510.3 | 954 |
| LR+isotonic | 0.744 | 0.143 | 0.020 | 0.051 | 515.3 | 799 |

**Normal operating band** (bootstrap 200 months of n=2,000 from test, drop 5 best + 5 worst): cost **437.5–534.5** (talk 471–541); flag ceiling **734** (talk **729**); median flags **696.5**; staff = 1.2× median = **836** (talk **833**).

| Month (talk) | Injected failure | Key signals | Action | Cost /1k before → targeted |
|---|---|---|---|---|
| S1 (M3) | Noise | Cost **461.0** in band, flags **716**, KS **0.029** | **Do nothing** | 461.0 → 461.0 |
| S2 (M4) | BILL_AMT ÷ 1000 | KS **0.958** (`util_max`); bill mean **51,151 → 52.4** (×**0.0010**); flags **1,309** | **Fix pipeline** | **625.0 → 491.0**. Blind retrain, then score on *clean* data: **538.5** (bug baked in). |
| S3 (M5) | 42% default mix | Pred **26.8%** vs actual **42%**, AUC **0.780** (flat), ECE **0.152**. Slice p∈[0.10,0.20]: actual **32.2%** vs mean p **14.5%** (test slice **14.6%** / **14.1%**) | **Prior-correct** | **691.5 → 503.0** (Brier 0.210→0.185, ECE 0.152→0.027), flags **908 → 1,571**. Staff-capped at **836**: cost **703.0** — the model is fixed, the queue is not. Mix-retrain (15k old + 500 new): **617.0**. |
| S4 (M6) | High-p score warp | Flags **517** (floor **652**); overall ECE **0.062** vs ECE≥t* **0.219** | **Recalibrate** | ECE≥t* **0.219 → 0.060**, overall ECE **0.062 → 0.027**. Cost **430.5 → 435.0** (already a quiet month; the win is calibration). |
| S5 (M8) | FN:FP 4:1 → 8:1 | AUC **0.782**, ECE **0.019**, KS quiet, cost **779.5** at t=0.20 | **Retune t*** = 1/(1+8) = **0.111** | **779.5 → 619.0**, flags **710 → 1,244**. Talk’s t=0.10: **627.5**. Blind retrain still at t=0.20: **728.5**. |
| S6 (M9) | Payment-relief labels | KS **0.033** (quiet), actual **15.5%**, AUC **0.629** (test 0.784) | **Retrain** | AUC **0.629 → 0.752**, cost **585.0 → 467.0**. Isotonic-only: AUC **0.644**, cost **578.0** (cannot recover ranking). |

The diagnostic engine routed all **6/6** months to the talk’s action.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_36_retrain_recalibrate_or_neither/artifacts/row36_retrain_recalibrate_or_neither.png` (4-panel: A. 200-month cost band + six prod months; B. row-normalised KS / AUC-drop / ECE / ECE≥t* / base-rate gap; C. reliability before vs after prior-correction and isotonic recalibration; D. cost before vs targeted intervention vs blind retrain).

**What is real vs simulated / not reproduced**:
- Real: UCI 30,000-row CSV, 14 documented domain features, stratified 50/10/10/30 split, sklearn HGB vs LR × {uncal, Platt, isotonic} via `FrozenEstimator`, 200-month bootstrap band, KS two-sample on inputs, Bayes t*=0.20, all six routing decisions.
- Simulated: Level 1 DGP; Level 2 prod *injections* on the held-out 9,000 (bill/1000, 42% resample, monotonic high-p warp, FN=8 memo, PAY_0≥2 relief relabel). The warp and relief policy are ours, not the speaker’s unpublished notebook.
- Not reproduced: talk’s shipped **HGB+isotonic cost 505 / AUC 0.70 / ECE 0.02** — we get AUC **0.78** (standard for this dataset) and ship **HGB+Platt** at **482.7** because it wins on cost; isotonic is **491.3** with ECE **0.010**. Talk M4 flags **770** vs our **1,309** (same /1000 bug, larger flag spike). Talk prior+staff **751→746**; our unconstrained prior **691.5→503**, and a staff cap of **836** leaves cost at **703** (same staffing lesson). Talk ECE **0.046 / 0.14** vs our injected **0.062 / 0.219**. Talk typical bill **22,400→21** (ratio 0.0009, near the UCI median); we report means **51,151→52.4** (ratio 0.0010). Speaker hyperparameters / notebook were not released; we did not tune to force 0.70 AUC.

**Bottom Takeaway**: *Stand up the band before you ship (here cost 437.5–534.5, flag ceiling 734, staff 836). Then let KS, the base-rate gap, ECE-above-t*, the FN:FP memo, and AUC tell you whether to fix the pipe, shift log-odds, recalibrate, retune t*, retrain — or go back to lunch.*
