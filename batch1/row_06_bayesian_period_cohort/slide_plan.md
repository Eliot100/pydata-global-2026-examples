# Slide Plan — Row 6: Beyond Trend Lines — Bayesian Period–Cohort Models with PyMC

- **Source Talk**: Allen Downey — *Beyond Trend Lines - Bayesian Period–Cohort Models with PyMC* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=vgaNKgPcYFI
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_06_bayesian_period_cohort/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_06_bayesian_period_cohort/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_06_bayesian_period_cohort/artifacts/row06_bayesian_period_cohort.png`
- **GPU Needed**: No (CPU PyMC NUTS verified in 19s, exit code 0)

---

## Slide 1 — From Logistic Trends to RW2 + Overdispersion in PyMC

**Headline**: *Don't mistake a single noisy survey wave for a trend reversal — add an overdispersion term to your RW2 random walk.*

**Core Idea (Level 1 Toy Takeaways — 25-Year Binomial Series with Final-Year Shock to 0.481)**:
- **Logistic trend**: Rigid linear logit curve ignores curvature (forecasts **0.750**).
- **RW1** (first-order random walk): Connects the dots, then forecasts **completely flat** (**0.488**).
- **RW2** (second-order random walk): Extrapolates the last shock as a permanent crash (slope **−0.903**, 5-year forecast collapses to **0.010**!).
- **RW2 + Overdispersion**: Separates smooth underlying drift (`σ_rw = 0.112`) from unsmoothed year-to-year shocks (`σ_od = 0.606`), damping the last slope (**−0.030**) and forecasting a calm **0.586**.

**Short Code Snippet (Additive Period–Cohort RW2 on Logit Scale in PyMC)**:
```python
# Second-order random walk (RW2): double cumsum + initial slope v0
per_rw = pm.math.cumsum(per_v0 + pm.math.cumsum(per_z * sigma_t))
coh_rw = pm.math.cumsum(coh_v0 + pm.math.cumsum(coh_z * sigma_c))

# Additive logit model -> non-crossing parallel cohort curves + Binomial likelihood
logit_p = alpha + per_rw[year_idx] + coh_rw[cohort_idx]
pm.Binomial("y", n=n_cell, p=pm.math.invlogit(logit_p), observed=k_cell)
```

**Bottom Takeaway**: *Without overdispersion, RW2 treats every noisy last observation as a new trend.*

---

## Slide 2 — Deep Dive: 28,867 Real NORC GSS Respondents (1978–2016)

**Headline**: *Decomposing 38 years of US college attainment (+18.4 pp) in PyMC: 60% period change + 40% generational replacement.*

**Real Open-Source Dataset**:
- **Source**: NORC General Social Survey microdata (`carData/GSSvocab.csv`, **28,867 real US adults**, 20 survey waves 1978–2016, 31 three-year birth cohorts 1900–1990), downloaded from Rdatasets (`https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/carData/GSSvocab.csv`), cached at `/workspace/pydata-hackathon/data/row06_gss_vocab.csv`.

**Verified Deep-Dive Metrics (PyMC NUTS, `draws=500, tune=500, chains=2`)**:
- **Volatile Series Contrast (`vocab >= 8`, `n = 27,519`)**:
  - Plain RW2 2026 forecast 94% interval width: **18.9 pp** (R-hat `1.017`)
  - **RW2 + Overdispersion** (`σ_od = 0.082`): shrinks 94% width to **16.4 pp** and damps the last-wave slope (R-hat `1.010`).
- **Period–Cohort Decomposition (`college: educ >= 16`, age 25+, `n = 25,690`, 428 year×cohort cells)**:
  - Observed rise 1978 → 2016: **15.5% → 33.4%** (**+17.9 pp**; modeled **+18.4 pp**, max R-hat **1.0155**).
  - **Shapley Split**: **+11.1 pp (60%) Period** (within-cohort shift) + **+7.3 pp (40%) Cohort** (generational replacement), with exact parallel non-crossing logit curves (`max_nonparallel = 8.9e-16`).

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_06_bayesian_period_cohort/artifacts/row06_bayesian_period_cohort.png` (6-panel figure: A–B. RW2 vs RW2+OD on volatile vocab, C. national vs fixed-mix college curve, D. parallel cohort trajectories, E. cohort effect 1900–1990, F. Period/Cohort Shapley split).

**Bottom Takeaway**: *The same PyMC RW2 Period–Cohort pattern cleanly separates period shocks from cohort mix in retention, churn, and survey analytics.*
