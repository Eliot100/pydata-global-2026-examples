# Slide Plan — Row 13: How AI Agents Work in a Data Scientist's Workflow

- **Source Talk**: Maksym Bilychenko — *How AI Agents Work in a Data Scientist's Workflow* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=h9dCOvHOv8A
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_13_ai_agents_ds_workflow/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_13_ai_agents_ds_workflow/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `artifacts/row13_ai_agents_ds_workflow.png`
  - MDL contracts: `artifacts/saas_churn.mdl.yaml`, `artifacts/telco_churn.mdl.yaml`
- **GPU Needed**: No (CPU LightGBM + DuckDB, combined runtime 5.0s, exit code 0)

---

## Slide 1 — Three Silent Agent Failures on a Simulated SaaS Schema

**Headline**: *The query runs, the number is clean, and the meaning is still wrong — 82% of text-to-SQL errors are schema and semantics.*

**Core Idea (Level 1 Toy Takeaways — DuckDB SaaS, seed 2026)**:
- **Trap 1 (text-to-SQL)**: “Q1 2026 churn rate” has three legal SQLs and **zero SQL errors**: logo counting reactivations **6.30%** (the talk’s silent number), 90-day-reactivation-excluded **4.50%**, trial-included **8.84%**. A Wren AI–style YAML MDL pins paid logo churn excluding 90-day reactivation at **4.50%**.
- **Trap 2 (notebook agent)**: Customers who contacted support are **3.52×** more likely to churn; the agent recommends investing in support quality. Cancel-path tickets are the only cancel flow — drop them and the risk ratio is **1.00×**.
- **Trap 3 (AutoML leakage)**: Unsupervised-agent LightGBM with a post-churn `winback_flag` / exit NPS hits holdout **ROC-AUC = 0.992**. Human+AI leakage-free LightGBM on pre-churn features is **0.835**. A deterministic temporal + univariate-AUC≥0.90 validator catches the leak.

**Short Code Snippet (MDL pin vs three agent SQLs)**:
```python
# Wren AI MDL: paid logo, trials out, 90-day reactivation is NOT churn
pinned = mdl["metrics"][0]["sql"]          # -> 4.50%
agent  = AGENT_SQL["strict_logo_counting_reactivations"]  # -> 6.30%
assert abs(con.execute(pinned).fetchone()[0] - 0.045) < 1e-12
```

**Bottom Takeaway**: *Put a semantic layer in front of the LLM, force the assumption list, and keep a deterministic validator beside every agent number.*

---

## Slide 2 — Deep Dive: IBM Telco (n = 7,043) and the Verification Tax

**Headline**: *Four legal churn rates span 6.76%–30.50% on the same 7,043 rows; a five-check verifier turns 0/5 into 5/5.*

**Real Open-Source Dataset**:
- **Source**: IBM Telco Customer Churn (`n = 7,043` customers, `1,869` churned = **26.54%**), cached at `/workspace/pydata-hackathon/data/row13_telco_churn.csv` (URL `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`).

**Verified Deep-Dive Metrics**:
- **Pillar A (semantic layer)**: All customers **26.54%** (MDL pin) · mature tenure≥6 **19.83%** (what the unverified agent reported) · recurring contract **6.76%** · revenue-weighted MRR **30.50%**. Spread **23.75 pp**, max/min **4.5×**, SQL errors = 0.
- **Pillar B (confounding & reverse causation)**: Support-contact crude **RR = 3.56×**; product-tickets-only **RR = 1.01×**. Fiber crude RR **2.89** vs Contract-stratified MH RR **2.06**; TechSupport=`No` crude RR **3.51** (same 3.5× headline, a paid add-on, not a ticket).
- **Pillar C (5-fold stratified CV)**: Leaky agent AutoML **ROC-AUC = 0.996** · Human+AI LightGBM **0.846** · LogisticRegression **0.846** · label-shuffle null **0.501**.
- **Pillar D (verifier suite)**: Unverified agent **0/5** · Agent + deterministic verifier **5/5** (MDL pin, leakage AUC screen, shuffle null, reverse-causation, golden-set cohorts). Verification tax: **70/30 → 20/80**. Speaker token cost **~$20**.

**Visual**:
- Embed `artifacts/row13_ai_agents_ds_workflow.png` (4-panel figure: A. SQL metric spread, B. crude vs stratified RR, C. leaky vs clean ROC-AUC, D. five-check verifier gate).

**Bottom Takeaway**: *You can delegate SQL, EDA, and AutoML. Keep the metric definition, the leakage check, and the decision.*
