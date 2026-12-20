# Slide Plan — Row 28: Python, meet Red Alert (and friends)

- **Source Talk**: Vincent D. Warmerdam — *Python, meet Red Alert (and friends)* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=CPHBYUDrSwY
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch3/row_28_red_alert_nash/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch3/row_28_red_alert_nash/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch3/row_28_red_alert_nash/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch3/row_28_red_alert_nash/artifacts/row28_red_alert_nash.png`
- **GPU Needed**: No (NumPy + SciPy `linprog`; both scripts exit 0)
- **Disclaimer**: Level 1 payoffs are *illustrative* (the talk’s 80% surviving-cost example), not OpenRA outcomes. Level 2 uses the speaker’s recorded 1-seed 1v1 duels; the game engine is not re-run. The linear smash model ignores tech-tree timing, rush vs turtle, legal faction constraints, and planning.

---

## Slide 1 — Smash two armies: xᵀMy, and ρ is the whole algorithm

**Headline**: *ρ=1 dances through one-unit RPS armies (exploitability stays 0.60–0.80). ρ=0.01 damps it to 0.026; ρ=0.001 still has exploitability 0.49 at iteration 200.*

**Core Idea (Level 1 Toy — illustrative 3×3 Dune loop, not duel data)**:
- Talk loop: **Devastator > Grenadier** (armour vs grenades, payoff **+0.80**), **Grenadier > Deviator** (gas does not work on infantry, **+0.70**), **Deviator > Devastator** (mind-control vehicles, **+0.60**). Matrix **M** is antisymmetric; army mixes score as **xᵀ M y**.
- LP Nash (analytic mix ∝ (b, c, a)) is **Devastator 33.33% / Grenadier 28.57% / Deviator 38.10%**, game value **0**, exploitability **~0**.
- All-in Devastator vs all-in Grenadier scores **+0.80**. The hard counter dumps the whole budget on Deviator: score **−0.60**. Overweighting Devastators by **+0.20** (renormalised) is punished by Deviator, exploitability **0.100** vs Nash **~0**.
- Damped best response `x ← (1−ρ)x + ρ BR(x)`, 8,000 steps from a pure Devastator army:

| ρ | Exploitability @200 | Final expl. | Cesàro L1 to Nash |
|---|---|---|---|
| 1 | **0.80** (cycle) | **0.80** | 0.096 |
| 0.1 | 0.097 | 0.087 | 0.061 |
| **0.01** (talk) | 0.088 | **0.026** | **0.011** |
| 0.001 | **0.491** (crawls) | 0.009 | 0.004 |

- ρ=1 period-3 cycle of *one-unit* armies: **Devastator → Deviator → Grenadier → …** (first 12 iterates).

**Short Code Snippet (linear smash + damped BR)**:
```python
# antisymmetric surviving-cost payoffs; armies x, y score as x.T @ M @ y
M = np.array([[ 0.0,  0.8, -0.6],
              [-0.8,  0.0,  0.7],
              [ 0.6, -0.7,  0.0]])
br = np.eye(3)[np.argmax(M @ x)]   # all-in on the unit that beats x
x  = (1 - rho) * x + rho * br      # rho=1 oscillates; rho~0.01 converges
```

**Bottom Takeaway**: *The unexploitable army is mixed. Full best-response just plays RPS; a 1% step finds the Nash; a 0.1% step crawls.*

---

## Slide 2 — Real OpenRA duels reproduce the talk at budget 50,000 — and confirm it moves at 100,000

**Headline**: *On 4,510 recorded 1v1s, Dune 50k Nash is Troopers 38.25% + Devastators 31.84% + Sonic Tanks 29.92%. At 100k the mix shifts (L1 = 0.975) and the illegal three-faction army appears.*

**Real Open-Source Dataset**:
- Speaker’s Datasette **Command & Conquer Units** (`https://datasette.exe.xyz/cnc_units`), cached at `/workspace/pydata-hackathon/data/row28_cnc/`: **4,510** OpenRA 1v1 duels (one seed each) × mods **cnc** (18 units), **ra** (17), **d2k** (17) × budgets 2,000 / 10,000 / 20,000 / 50,000 / 100,000; **107** unit rows. Payoff = `(atk_cost_left − def_cost_left) / (atk_cost_max + def_cost_max)`, then antisymmetrised (average both directions, diagonal 0). OpenRA itself is **not** run.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

**Outcomes and mirrors** (record video, said the talk — the table already flags the bugs):
- Winners: Attacker **2,200**, Defender **2,211**, **Timeout 92 (2.04%)**, **Tie 7**. Timeouts concentrate in Dune (**75 / 1,445 = 5.19%**), often Deviator vs vehicles (including Devastator↔Deviator, 4 each way) — the talk’s motivating matchup. RA has **2** timeouts, Tiberian Dawn **15**.
- **260** mirror matches (every unit vs itself): Attacker **139** vs Defender **101** (plus 15 timeouts, 5 ties), mean raw payoff **+0.022** to the attacker spawn side. Diagonal of **M** is forced to 0.

**LP Nash vs the talk** (SciPy `linprog`; exploitability **~0**, value **0** at every (mod, budget)):

| Setting | Support (weight) | Talk? |
|---|---|---|
| Dune 50,000 | Trooper **38.25%**, Devastator **31.84%** (Harkonnen), Sonic Tank **29.92%** (Atreides) | **Yes** — exact 3-unit set |
| Dune 100,000 | Deviator **35.75%** (Ordos), Sonic **20.79%**, Devastator **15.51%**, Trooper **14.93%**, Fremen **13.02%** | **No** — L1 vs 50k = **0.975** (TV **0.488**) |
| RA 50,000 | Heavy Tank **43.67%**, Artillery **37.19%**, Rifle Infantry **19.14%** | **Yes** — exact 3-unit set |
| RA 100,000 | Artillery **45.15%**, Heavy Tank **28.41%**, Tesla Tank **22.06%**, Shock Trooper **3.26%**, Light Tank **1.12%**; rifle infantry **0%** | **No** — L1 vs 50k = **0.688** |

- Medium budgets really do want a broader mix (talk: “medium-range … very balanced army”): RA support size **7** at 10,000 vs **3** at 50,000; Dune **5** at 10,000 vs **3** at 50,000.
- Overweight the Dune 50k Nash by **+0.20** on one unit (then renormalise): extra Troopers are smashed by dumping the whole counter-budget on **Sonic Tanks** (expl. **0.0675**); extra Devastators → **Trooper** (**0.0634**); extra Sonic Tanks → **Devastator** (**0.0811**). Nash expl. **~0**.
- Damped BR on the real 17×17 Dune 50k matrix: ρ=0.01 ends at expl. **0.024** but Cesàro L1 to LP is still **0.215** (mass leaks); ρ=0.001 Cesàro L1 **0.0035**. LP is the tight equilibrium; ρ≈0.01 is “good enough” in the talk’s 3-unit demo.
- Tiberian Dawn (not a talk equilibrium): **Rocket Launcher (MSAM) is a pure Nash** at 50,000 and 100,000 — a dominant unit the smash model *does* allow, and the talk’s reason the real game is more than smashing.

**Faction cheat** (talk): 50k already mixes Harkonnen Devastator + Atreides Sonic Tank + shared Trooper. 100k adds the **Ordos Deviator** — the three-faction army the game does not allow.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch3/row_28_red_alert_nash/artifacts/row28_red_alert_nash.png` (4-panel: A. toy exploitability vs ρ; B. ρ=0.01 last iterate wobbles around the LP Nash while its running average converges to it; C. Dune Nash 50k vs 100k; D. Red Alert Nash 50k vs 100k).

**What is real vs simulated / not reproduced**:
- Real: Datasette duel + unit tables, antisymmetric surviving-cost **M**, LP Nash, damped-BR comparison, budget shift, timeouts/ties/mirrors.
- Simulated / illustrative: Level 1 3×3 payoffs (the talk itself used a toy grid before the 11-unit sweep).
- Not reproduced: OpenRA/Lua engine, battle video, unit-count and surviving-cost curves, Marimo army sliders, XC.dev sandbox, Heroes of Might and Magic / Factorio / FF8 cards / PvZ, multi-seed duels, tech tree, rush vs turtle, legal factions, planning.

**Bottom Takeaway**: *The talk’s Dune and Red Alert “Nash armies” are exactly the LP mixes at budget 50,000 on the public duel table. Change the budget, and the unexploitable mix moves — and at 100k it even asks for three factions the game will not let you field. Treat it as a smash model, and keep the replay.*
