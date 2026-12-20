# Slide Plan — Row 27: The Graph Is Guilty

- **Source Talk**: Ángel Álvarez Pascua — *The Graph Is Guilty: Engineering a Testable Fraud Investigation Game in Python* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=FvmL8stoEvA
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch3/row_27_graph_is_guilty/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch3/row_27_graph_is_guilty/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch3/row_27_graph_is_guilty/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch3/row_27_graph_is_guilty/artifacts/row27_graph_is_guilty.png`
- **GPU Needed**: No (CPU DuckDB + scipy.sparse + Splink 5 DuckDB + NetworkX; both scripts exit 0)
- **Disclaimer**: PaySim is a mobile-money *simulation* based on real aggregates (Lopez-Rojas et al.). Elliptic class 1 = illicit Bitcoin transactions. The Level 1 case file is illustrative, not a real investigation. Presence in Elliptic does not describe any named person.

---

## Slide 1 — Find the Most Connected Suspect: Exact CC vs Golden Record

**Headline**: *GraphFrames-style exact links miss the typo; Splink-style fuzzy merges the mule; a popular address over-merges three innocents.*

**Core Idea (Level 1 Toy — illustrative 9 records, 5 gold people, 9 wires, 5 fraud)**:
- The game’s objective is not a guess: it is the **most connected suspect**. Prompt cost in biscuits: plain **1**, GraphFrames **2**, Splink **3**, Genie **4**.
- **Exact shared attributes** (GraphFrames connected-components idea: phone or device): **6** components, largest **4** (`R1, R3, R4, R5`). Shared burner `IMEI-111` puts Alex and Jordan in one investigative component. The typo record **R2** (`Alex Riviera`, `14 Birch Ln`) is an isolate — no exact phone or device with anyone.
- **Splink 5 DuckDB** comparison vectors on all **36** pairs, plus rapidfuzz identity clustering (untrained Splink `m/u`, so we do **not** threshold `match_probability`):
  - `Alex Rivera` vs `Alex Riviera` token_set_ratio **95.65**; `14 Birch Lane` vs `14 Birch Ln` **91.67** → R2 joins Alex (**3** records).
  - `Jordan Lee` vs `Jordan Leigh` **81.82** → mule drop at the plaza joins Jordan (**3** records).
  - **2** same-person pairs that exact phone/device missed.
  - Shared device is kept as an *investigative* edge, not an identity merge (Alex vs Jordan token_set_ratio **19.05**).
- **Hub failure**: treating exact address `100 Market Plaza` as identity folds **3** innocents (Sam, Priya, Chris) into Jordan’s component (size **6**).
- **Most connected suspect** after golden-record collapse: **Jordan Lee** (mule, strength **6**). Account hub is `ACC-QUICKCASH` (**6** inbound txs, **5** counterparties) — a merchant, not a person.

**Short Code Snippet (identity vs association)**:
```python
# GraphFrames-style exact CC (investigative): R2 stays isolated
if exact_phone or exact_device:
    G.add_edge(left, right)

# Splink-style golden record (rapidfuzz + Splink gammas, DuckDB)
if name_score >= 80 or (exact_phone and name_score >= 60):
    identity.add_edge(left, right)   # pulls in "Alex Riviera", "Jordan Leigh"

# Do not treat a coworking address as identity — 100 Market Plaza
# over-merges 3 innocents into the mule (component 3 → 6)
```

**Bottom Takeaway**: *Connected components on equal attributes find the conspiracy; golden records need fuzzy names; a popular address is a hub, not a person.*

---

## Slide 2 — PaySim IDs Hide the Mule; Elliptic Illicit Clusters

**Headline**: *On 6,362,620 PaySim txs the graph is silent (synthetic unique IDs). On Elliptic, illicit neighbors are 23.4% vs 1.1% for licit.*

**Real Open-Source Datasets**:
- **PaySim** (Lopez-Rojas, Elmir, Axelsson), cached at `/workspace/pydata-hackathon/data/row27_paysim/paysim.csv`: **6,362,620** txs, **8,213** fraud (**4,097** TRANSFER + **4,116** CASH_OUT), **16** `isFlaggedFraud`. **6,353,307** unique `nameOrig` (**9,298** reused, max **3**); **2,722,362** unique dests (max degree **113**, 0 fraud on the top-5 hubs). Fraud amount **USD 12.056B** of **USD 1.144T** total (**1.05%**).
- **Elliptic** Bitcoin graph, `/workspace/pydata-hackathon/data/row27_elliptic/`: **203,769** nodes, **234,355** edges; class **1 = 4,545** illicit, **2 = 42,019** licit, **157,205** unknown. Labeled illicit rate **9.76%**.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):
- **`isFlaggedFraud` is not a detector**: **16 / 8,213** fraud txs (**recall 0.195%**), precision **100%**, **0.65%** of fraud amount. The paper’s stated rule “TRANSFER > 200,000” flags **409,110** txs, **2,740** TP, **406,370** FP (**recall 33.4%**, **precision 0.67%**).
- **GraphFrames-style CCs** on the TRANSFER+CASH_OUT graph (scipy.sparse, undirected): **3,277,509** nodes, **2,770,409** edges, **507,100** components, size min/median/max **2 / 4 / 90**. Largest CC has **89** txs and **0** fraud. Fraud-touched CCs: **8,169**; fraud-CC size max **58** (mean **6.75**); **1,920 / 8,213** fraud txs sit in CCs of size ≥ 10 (**23.4%**). At most **3** fraud-involved *nodes* share a component — the rest of a size-58 CC is licit.
- **No mule chain on IDs**: labeled TRANSFER dest = CASH_OUT orig on **0** fraud pairs. Fraud origs never appear as dests (**0**); **18** fraud dests appear as some orig. **249** accounts both receive a TRANSFER and send a CASH_OUT; **0** have fraud on both sides. PaySim IDs are synthetic; **Splink was not run** on PaySim (no duplicate-identity table).
- **Elliptic — the graph is guilty**: **49** weakly connected components (same count as the public 49 time steps; cached dump has no timestep column, mapping inferred). Neighbor illicit fraction **23.4%** for illicit nodes vs **1.07%** licit vs **2.01%** overall. **1,364 / 4,545** illicit txs (**30.0%**) sit in illicit–illicit components (max size **183**, **998** illicit–illicit edges). Top-5 WCCs hold **32.3%** of illicit. One mid-size WCC is **36.0%** illicit among labeled nodes (**291** illicit / **518** licit); the largest WCC (**7,880** nodes) is **0.79%** labeled-illicit (**17** illicit / **2,130** licit).

**Visual**:
- Embed `/workspace/pydata-hackathon/batch3/row_27_graph_is_guilty/artifacts/row27_graph_is_guilty.png` (4-panel: A. toy exact vs Splink vs hub over-merge; B. PaySim recall/precision of `isFlaggedFraud`, TRANSFER>200k, CC size≥10; C. PaySim CC size histogram with fraud-tx overlay; D. Elliptic WCC labeled-illicit rate vs size).

**Not reproduced from the talk** (tools or data absent):
- Spark GraphFrames and Spark Splink — speaker emulated both in the game; we emulate GraphFrames CCs with scipy/NetworkX and run Splink **5.0 DuckDB** only on the 9-record toy.
- Databricks Apps, Unity Catalog Genie (NL over tables), Lakebase Postgres, the biscuit/time budget as a live game, React/TypeScript board, FastAPI process.
- The Lakebase free-tier table-cap failure (agent-written code exploded a ~20–30 table contract into ~10 tables × 13 cases) — discussed, not re-run.
- Sono-generated radio / song-similarity graph.
- Three harnesses (local, local+Databricks, full Databricks) and the visual “test center.”

**Bottom Takeaway**: *Connected components catch fraud only when node identity persists. PaySim’s unique IDs break the mule chain and leave `isFlaggedFraud` at 16 hits; Elliptic’s payment graph concentrates illicit into a 23.4% neighbor rate and a 36% labeled WCC.*
