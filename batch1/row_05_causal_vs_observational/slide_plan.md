# Slide Plan — Row 5: Accurate Predictions, Wrong Decisions

- **Source Talk**: Benjamin Vincent — *Accurate Predictions, Wrong Decisions* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=qJEsS-CY6Qk
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_05_causal_vs_observational/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_05_causal_vs_observational/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_05_causal_vs_observational/artifacts/row05_causal_vs_observational.png`
- **GPU Needed**: No (CPU PyMC NUTS verified in 6s, exit code 0)

---

## Slide 1 — Why High Holdout R² Still Gives the Wrong Decision

**Headline**: *Observing sales when price was high is NOT `do(price)` — even an R² = 0.998 model recommends the wrong action.*

**Core Idea (Level 1 Toy Takeaways — Weekly Retail Shop, True ATE = −3.0 sales / +$1)**:
- **Confounded Policy**: Seasonality drives demand, and the shop discounts whenever demand drops; cart additions mediate part of price's effect on sales.
- **Model 1 (`sales ~ price`)**: Holdout **R² = 0.497**, price slope **+8.99** → Veblen-like wrong advice: *"raise prices!"*
- **Model 2 (`sales ~ price + demand + cart`)**: Holdout **R² = 0.998**, price slope **+0.05** → wrong advice: *"price doesn't matter!"* (conditioning on mediator `cart` blocks the indirect causal path).
- **Structural Causal Model (SCM) + `do(price)`**: Fitting the 5 structural equations and computing `E[sales | do($21)] − E[sales | do($20)]` recovers **−3.02 sales/+$1** (true: **−3.00**).

**Short Code Snippet (Interventional `do` Contrast)**:
```python
def do_price_sales(scm, price_val, demand):
    # Break the incoming arrow demand -> discount -> price by setting price = do(p)
    cart_do  = scm.c0 + scm.c_p * price_val + scm.c_d * demand
    sales_do = scm.s0 + scm.s_c * cart_do + scm.s_p * price_val + scm.s_d * demand
    return sales_do.mean()

ate = do_price_sales(scm, 21.0, demand) - do_price_sales(scm, 20.0, demand)  # -> -3.02
```

**Bottom Takeaway**: *Stop picking decision models by holdout R² — draw the DAG, identify confounders vs mediators, and estimate `do(X)`.*

---

## Slide 2 — Deep Dive: PyMC Bayesian SCM, Sensitivity & Real US Pricing Panel

**Headline**: *PyMC recovers the causal contrast with full uncertainty, quantifies hidden-confounder risk, and transfers to real panel data.*

**Real Open-Source Dataset**:
- **Source**: `Ecdat/Cigarette.csv` (Gruber US state-year cigarette pricing & tax panel, **528 rows**, 48 states × 11 years), downloaded via Rdatasets (`https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/Ecdat/Cigarette.csv`), cached at `/workspace/pydata-hackathon/data/row05_cigarette_panel.csv`.

**Verified Deep-Dive Metrics**:
- **PyMC 5-Equation Retail SCM** (`draws=500, tune=500, chains=2`, max R-hat = **1.0094**):
  - Posterior `do($21) − do($20)` = **−3.017**, 94% HDI **[−3.362, −2.708]** (true **−3.00**).
- **Unobserved-Confounder Sensitivity**: A hidden confounder `U` must reach strength **γ = 2.25** to nullify or flip the sign of the pricing decision.
- **Real US Cigarette Panel Elasticity (`n = 528`, sales-tax instrument `F = 325.6`)**:
  - Naive OLS: **−1.122** (or −1.01 bivariate)
  - State Fixed Effects: **−0.780**
  - 2SLS IV (exogenous sales tax): **−0.959**
  - Bayesian PyMC IV: **−0.963**

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_05_causal_vs_observational/artifacts/row05_causal_vs_observational.png` (6-panel figure: A. retail series, B. same units opposite advice, C. PyMC posterior ATE, D. unobserved-confounder tipping point, E–F. real Cigarette panel OLS vs FE vs IV vs Bayes IV).

**Bottom Takeaway**: *Report posterior interventional contrasts and confounder tipping points — never just R².*
