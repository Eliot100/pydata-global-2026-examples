# Slide Plan — Row 26: Don't Stop 'til You Get Enough — Precision Is the Goal

- **Source Talk**: Eyal Kazin — *Don't Stop 'til You Get Enough — Precision Is the Goal* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=A0Pu9qD6n3o
- **Preprint**: arXiv 2608.05301 (Kazin, 2026)
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch3/row_26_precision_is_the_goal/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch3/row_26_precision_is_the_goal/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch3/row_26_precision_is_the_goal/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch3/row_26_precision_is_the_goal/artifacts/row26_precision_is_the_goal.png`
- **GPU Needed**: No (conjugate Beta + vectorised numpy; Welch HDI surrogate; both scripts exit 0)

---

## Slide 1 — Coupling the stop to the decision is how a fair coin “rejects”

**Headline**: *HDI+ROPE peeks: 5.2% false rejects on a fair coin. Precision-then-decide hits 0% FP; Decisive PitG cuts the leftover “I don’t know” from 61.7% to 2.4%.*

**Core Idea (Level 1 Toy — fair coin, true p = 0.5, ROPE [0.45, 0.55], ω = 0.08, 95% HDI, Nmin = 30, Nmax = 1,500, M = 5,000)**:
- Shared **decision** (all three rules): accept if the HDI is wholly inside the ROPE, reject if wholly outside, inconclusive if it straddles. Posterior is conjugate `Beta(1+heads, 1+tails)`. Planning formula **Ngoal = 599** (`4 z*² θ(1−θ)/ω² − 1`).
- **Illustrative sequence** (RNG seed 596; talk’s hand-picked path was n = 126 / 598 / 804 with the same pattern):
  - **HDI+ROPE** stops at **n = 127**, mean **0.636**, HDI **[0.553, 0.718]** (width **0.165** ≫ 0.08) → **reject** (false positive after a lucky streak).
  - **PitG** waits until width ≤ 0.08: **n = 594**, HDI **[0.498, 0.578]** → **inconclusive** (straddles 0.55).
  - **DPitG** continues until both precision and a verdict: **n = 802**, HDI **[0.480, 0.549]** → **accept**.
- **Monte Carlo** (normal HDI surrogate `mean ± z σ`; paper used exact Beta HDI on the same design):

| Rule | Reject (FP) | Accept | Inconclusive | Median n |
|---|---|---|---|---|
| HDI+ROPE | **5.2%** | 92.9% | 1.9% | 519 |
| PitG | **0%** | 38.3% | **61.7%** | 597 |
| DPitG | **0%** | 97.6% | **2.4%** | 623 (**+4.4%** vs PitG) |
| NHST peek p<0.05 | **37.5%** | (cannot accept) | 62.5% | — |

- Peeking NHST keeps climbing: **35.2%** reject by n = 1,500 and **47.2%** by n = 12,000 (M = 250). Paper/Kruschke: with infinite patience, NHST false alarms → 100% because the p-value ignores effect size.
- Paper calibration (exact HDI, M = 5,000): HDI+ROPE FP **6.3%**, PitG inconc. **62.1%**, DPitG inconc. **2.2%** at **+4.7%** samples. We match the qualitative claims; the 5.2% vs 6.3% gap is the normal-vs-exact HDI.

**Short Code Snippet (one decision rule, three stops)**:
```python
def decide(lo, hi, rope_lo=0.45, rope_hi=0.55):
    if lo >= rope_lo and hi <= rope_hi: return "accept"   # wholly inside
    if hi < rope_lo or lo > rope_hi:    return "reject"   # wholly outside
    return "inconclusive"                                 # straddles

# HDI+ROPE: stop at first decisive look (n >= 30)
# PitG:     stop when (hi - lo) <= omega, *then* decide
# DPitG:    stop when (hi - lo) <= omega AND decide() != "inconclusive"
```

**Bottom Takeaway**: *Separate the clock from the scoreboard — stop on HDI width, decide with HDI vs ROPE. If you still have budget, keep sampling until the interval is inside or outside (DPitG).*

---

## Slide 2 — Hillstrom email RCT: a real two-group sequential replay (Appendix D)

**Headline**: *On visit rate the email effect is real — but HDI+ROPE rejects at n = 310 with a still-wide HDI; PitG/DPitG wait until n = 7,354 and then reject with precision met. Spend’s ROPE is an analyst choice, and 99% zeros make early “precision” fake.*

**Real Open-Source Dataset**:
- **Hillstrom MineThatData email RCT**, 64,000 customers, cached at `/workspace/pydata-hackathon/data/row09_hillstrom_rct.csv`. Arms: Mens E-Mail **21,307**, Womens E-Mail **21,387**, No E-Mail **21,306**. Comparison: **Mens E-Mail vs No E-Mail**.
- **Not reproduced**: the talk’s retrospective RTKR vs CTKR FGS demo (means ~49.2 vs ~50.2, ROPE width 20, goal 18) — raw data are not public; we did not fabricate them. Two-group formulas are Appendix D of arXiv 2608.05301. Sequential HDI uses Welch SE × z* (looks) and Student-t (full-n retrospective).

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

**Visit (Bernoulli two-group; ROPE ±2 pp is an analyst MID; ω = 0.032 = 0.8 × ROPE width)**:
- Full n: Mens **18.28%** vs control **10.62%**, Δ = **7.66 pp**, 95% Welch-t HDI **[7.00, 8.32] pp** (width **1.33 pp**), p ≈ 10⁻¹¹². Verdict: **reject** (HDI wholly above +2 pp). Ngoal ≈ **3,665 / group**.
- Sequential, 10 random arrival orders: NHST median stop **n = 234** (100% reject); **HDI+ROPE n = 334** (100% reject); **PitG = DPitG n = 7,214** (100% reject — the effect is large, so decisiveness is free once precision is met).
- Seed-26 path in the chart: NHST **n = 262** reject, HDI **[0.26, 16.61] pp** (width **16.36 pp**); HDI+ROPE **n = 310** reject, HDI **[2.16, 17.40] pp** (width **15.24 pp**, ω = 3.2 pp **not met**); PitG = DPitG **n = 7,354**, HDI **[5.65, 8.85] pp**, Δ̂ = **7.25 pp** (full-n 7.66 pp).

**Spend (continuous, Appendix D; 99.09% zeros; Mens mean USD 1.423 vs 0.653, Δ = 0.770)**:
- Full-n 95% Welch-t HDI **[0.485, 1.055]** (width **0.569**); 600-rep percentile bootstrap **[0.493, 1.063]** (agrees). p = 1.2×10⁻⁷ vs Δ = 0.
- **ROPE is an analyst decision** (ω = 0.8 × width). At full n, precision is met for all three:

| ROPE (USD / customer) | Ngoal / group | Full-n verdict |
|---|---|---|
| ±0.50 | 10,792 | **inconclusive** (HDI straddles +0.50) |
| ±1.00 | 2,698 | **inconclusive** (HDI straddles +1.00) |
| ±2.00 | 675 | **accept** (HDI inside) |

- Sequential spend (10 orders, primary ROPE ±1): PitG **100% inconclusive** (median n = 3,658). DPitG / HDI+ROPE **80% accept, 20% still inconclusive** at median n = 9,512. NHST **100% reject** Δ = 0 at median n = 1,970 — it tests zero, not the ROPE, so it “finds a significant lift” inside a ±1 practical-equivalence band. Early PitG stops at n ≈ 130–160 happen because almost everyone still has spend = 0, so sample σ collapses and the HDI looks precise; that is **not** the planning σ (17.8 and 11.6).

**Visual**:
- Embed `/workspace/pydata-hackathon/batch3/row_26_precision_is_the_goal/artifacts/row26_precision_is_the_goal.png` (4-panel: A. fair-coin sequence with three stops; B. M = 5,000 decision mix; C. cumulative false-reject vs n, NHST climbing; D. Hillstrom visit sequential, log-x, seed 26).

**What is real vs simulated / not reproduced**:
- Real: Hillstrom RCT, Welch/Appendix D HDI, planning formula N ≈ 4 z*² (σ1²+σ2²)/ω² per group, ROPE labelled as an analyst choice, visit sequential on 10 permutations.
- Simulated: Level 1 fair-coin battery (the talk itself is a simulation study).
- Not reproduced: RTKR/CTKR FGS calculator demo; paper’s exact-HDI 5,000-run figures (we used the normal HDI surrogate; qualitative match); Bayes-factor appendix; infinite-horizon NHST → 100% FP (we stop at n = 12,000 with 47.2%).

**Bottom Takeaway**: *Write Ngoal ∝ V/ω² before you collect, stop on precision, and only then ask whether the HDI sits in the ROPE. On a real email RCT that extra wait is the difference between a 15-pp-wide peek and a 3-pp-wide reject.*
