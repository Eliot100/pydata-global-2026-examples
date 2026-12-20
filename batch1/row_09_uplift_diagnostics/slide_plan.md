# Slide Plan — Row 9: What Your Uplift Curve Isn't Telling You

- **Source Talk**: Avik Basu & Beata Luczywek — *What Your Uplift Curve Isn't Telling You* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=vpVRWkcVLLk
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_09_uplift_diagnostics/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_09_uplift_diagnostics/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_09_uplift_diagnostics/artifacts/row09_uplift_diagnostics.png`
- **GPU Needed**: No (CPU LightGBM + 200-permutation test verified in ~30s, exit code 0)

---

## Slide 1 — Propensity Wastes Budget on Sure Things; Check Deciles & Permutations

**Headline**: *A smooth Cumulative Incremental Gain (CIG) curve can hide a noisy ranking — always run decile mini-experiments and a 200× permutation test.*

**Core Idea (Level 1 Toy Takeaways — 20k 4-Arm Synthetic RCT, $1.50 Contact Cost)**:
- **Four Quadrants**: Target *Persuadables*; skip *Sure Things* (propensity models waste offer cost on them), *Lost Causes*, and *Sleeping Dogs* (contacting them destroys revenue).
- **Multi-Arm T-Learner**: Fit one LightGBM model per arm, compute `τ_a(x) = E[Y|x, a] − E[Y|x, control]`, and pick `argmax_a τ_a(x)` only when `max_a τ_a(x) > contact_cost`.
- **Two Mandatory Diagnostics**:
  1. **Decile Mini-Experiments**: Actual uplift inside each predicted-uplift decile must decrease monotonically from D10 → D1.
  2. **200× Treatment-Label Permutation Test**: Permute arm labels 200 times to build the pure-noise null peak distribution.

**Short Code Snippet (Multi-Arm T-Learner Policy)**:
```python
# One LightGBM regressor per arm: tau_a(x) = E[Y|x, arm=a] - E[Y|x, control]
tau = np.column_stack([models[a].predict(X) - models["control"].predict(X) for a in arms])
best_idx = tau.argmax(axis=1)
best_tau = tau[np.arange(len(X)), best_idx]
recommend = np.where(best_tau > contact_cost, np.array(arms)[best_idx], "no_offer")
```

**Bottom Takeaway**: *You cannot skip the randomized experiment — and you cannot trust an uplift curve without a permutation null.*

---

## Slide 2 — Deep Dive: 64,000-Customer Real Hillstrom 3-Arm E-Mail RCT

**Headline**: *Real Hillstrom data proves the talk's exact warning: statistically significant peak (p̂ = 0.005), yet non-monotone deciles (ρ = 0.33).*

**Real Open-Source Dataset**:
- **Source**: Kevin Hillstrom's MineThatData E-Mail Analytics **64,000-customer 3-arm RCT** (`http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`, cached at `/workspace/pydata-hackathon/data/row09_hillstrom_rct.csv`; 60/40 stratified split: `38,400` train / `25,600` holdout).
- **Arms**: `No E-Mail` (control) vs `Mens E-Mail` (holdout ATE **+7.26 pp visit**, **+$0.92/cust spend**) vs `Womens E-Mail` (**+4.79 pp visit**, **+$0.45/cust spend**).

**Verified Deep-Dive Metrics**:
- **Decile Mini-Experiment Monotonicity**: Top decile D10 achieves **+10.6 pp** actual visit uplift, but middle deciles are noisy (**Spearman ρ = 0.33**, `p = 0.35`, **not monotone**) — a weakness invisible from the smooth CIG curve alone!
- **Cumulative Incremental Gain**: Multi-arm LightGBM T-learner tracks/beats single-arm policies on spend at high coverage (~**+$0.98/cust** peak vs **+$0.92** always-Mens and **+$0.45** always-Womens).
- **200× Treatment-Label Permutation Test**: Observed peak incremental visit gain **+0.0731** exceeds the 95th percentile of the 200-permutation null (**+0.0687**, empirical **p̂ = 0.005**).

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_09_uplift_diagnostics/artifacts/row09_uplift_diagnostics.png` (4-panel figure: A. decile mini-experiments showing non-monotonicity, B. CIG on visit, C. CIG on spend, D. 200× permutation null histogram).

**Bottom Takeaway**: *Pre-register your targeting threshold, keep a holdout control, and audit every uplift model with deciles + 200× permutations.*
