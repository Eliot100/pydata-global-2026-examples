# PyData Global 2026 — Batch 3 Consolidated Slide Plan (Rows 21–30)

- **Target Audience**: NLP & Data Science community (up to 2 HTML slides per idea)
- **Verification**: All 9 actionable rows drafted with SuperGrok CLI (`grok-4.6 --reasoning-effort high`), executed on CPU with exit code 0, backed by real open-source datasets, and visually inspected charts.
- **Skipped**: Row 25 — Keynote - Dr. Katrina Riehl - Open Source Community in the Agentic Age - PyData Global 2026 (Low relevance keynote; no example built).
- **Manifest JSON**: `/workspace/pydata-hackathon/batch3/manifest.json`

## Quick Index

| Row | Talk | Real Dataset | Chart PNG | Slide Plan |
|---:|---|---|---|---|
| 21 | Paco Nathan - How to get started in money laundering - PyData Global 2026 | OCCRP Azerbaijani Laundromat (Danske Bank Estonia statements for four UK shells, 16,940 rows) | `/workspace/pydata-hackathon/batch3/row_21_az_laundromat_graph/artifacts/row21_az_laundromat_graph.png` | `/workspace/pydata-hackathon/batch3/row_21_az_laundromat_graph/slide_plan.md` |
| 22 | Nevasini Sasikumar - World Models for Long-Horizon Computer Use - PyData Global 2026 | OSWorld-Verified agent trajectories (xlangai/ubuntu_osworld_verified_trajs; 2,523 scored rollouts) | `/workspace/pydata-hackathon/batch3/row_22_world_models_computer_use/artifacts/row22_world_models_computer_use.png` | `/workspace/pydata-hackathon/batch3/row_22_world_models_computer_use/slide_plan.md` |
| 23 | Kavit Tolia - Stress-testing multilingual embeddings beyond single words - PyData Global 2026 | FLORES+ (mteb/FloresBitextMining) + Belebele passages | `/workspace/pydata-hackathon/batch3/row_23_multilingual_embeddings/artifacts/row23_multilingual_embeddings.png` | `/workspace/pydata-hackathon/batch3/row_23_multilingual_embeddings/slide_plan.md` |
| 24 | Dr. Nisha Arora - Images Are Data - A scikit-image Segmentation Playbook - PyData Global 2026 | BBBC039v1 U2OS nuclei (Broad Bioimage Benchmark Collection; 5,720 held-out nuclei) | `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/artifacts/row24_skimage_segmentation.png` | `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/slide_plan.md` |
| 26 | Eyal Kazin - Don't Stop 'til You Get Enough - Precision Is the Goal - PyData Global 2026 | Hillstrom MineThatData email RCT (64,000 customers) | `/workspace/pydata-hackathon/batch3/row_26_precision_is_the_goal/artifacts/row26_precision_is_the_goal.png` | `/workspace/pydata-hackathon/batch3/row_26_precision_is_the_goal/slide_plan.md` |
| 27 | Ángel Álvarez Pascua - The Graph Is Guilty - Fraud Investigation in Python - PyData Global 2026 | PaySim (6,362,620 txs) + Elliptic Bitcoin graph (203,769 nodes, 234,355 edges) | `/workspace/pydata-hackathon/batch3/row_27_graph_is_guilty/artifacts/row27_graph_is_guilty.png` | `/workspace/pydata-hackathon/batch3/row_27_graph_is_guilty/slide_plan.md` |
| 28 | Vincent D. Warmerdam - Python, meet Red Alert (and friends) - PyData Global 2026 | Speaker's Datasette 'Command & Conquer Units' (datasette.exe.xyz/cnc_units): 4,510 OpenRA 1v1 duels across cnc/ra/d2k x 5 budgets + 107 units | `/workspace/pydata-hackathon/batch3/row_28_red_alert_nash/artifacts/row28_red_alert_nash.png` | `/workspace/pydata-hackathon/batch3/row_28_red_alert_nash/slide_plan.md` |
| 29 | Zulfian - From Messy CSV to Natural-Language Insights - PyData Global 2026 | NYC TLC Yellow Taxi January 2023 (3,066,766 rows x 19 cols) | `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/artifacts/row29_messy_csv_nl_insights.png` | `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/slide_plan.md` |
| 30 | Nitish Agarwal - Your RAG Pipeline Is a Data Pipeline - Freshness as a Contract - PyData Global 2026 | posit-dev/pointblank git-history docstring CDC (4,101 events: 2,079 add, 1,831 update, 191 delete; 592 first-parent commits, 786 days) | `/workspace/pydata-hackathon/batch3/row_30_rag_freshness_contract/artifacts/row30_rag_freshness_contract.png` | `/workspace/pydata-hackathon/batch3/row_30_rag_freshness_contract/slide_plan.md` |

Notes:
- Row 25 skipped (Low-relevance keynote).
- Row 23: CPU embedding budget kept at N_FLORES=160 / N_BELEBELE=120; google/embeddinggemma-300m is gated and was not used.
- Row 28: uses the speaker's recorded OpenRA duel outcomes; the OpenRA engine, battle videos and Marimo notebooks were not re-run. Level 1 payoffs are illustrative.
- Row 29: no local LLM/Ollama on this box — the schema-filling LLM step is a clearly labelled deterministic stand-in; the speaker's Granite 4.1 3B vs 20B vs Mistral 7B comparison is reported-by-speaker only.
- Row 30: the speaker's sample repo was not found publicly; Level 2 replays the real git history of posit-dev/pointblank docstrings as the CDC source. Indexing clocks (1 min rebuild, 30 s CDC apply) are modelled.

---

# Slide Plan — Row 21: How to Get Started in Money Laundering

- **Source Talk**: Paco Nathan — *How to get started in money laundering* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=JOHlSZ1nsaI
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch3/row_21_az_laundromat_graph/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch3/row_21_az_laundromat_graph/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch3/row_21_az_laundromat_graph/artifacts/row21_az_laundromat_graph.png`
- **GPU Needed**: No (CPU Polars + NetworkX + rapidfuzz, both scripts exit 0)
- **Disclaimer**: OCCRP states that presence of a person or company in the Azerbaijani Laundromat data does not mean they were involved in wrongdoing.

---

## Slide 1 — Wires Are a Graph, and Names Are Not Strings

**Headline**: *Placement → layering → integration pops out of a DiGraph; entity resolution cannot be `==` or an LLM.*

**Core Idea (Level 1 Toy — 28 illustrative wires, 19 entities, $786,500)**:
- **Opaque identifiers**: payers arrive as SWIFT/BIC (`FOREEE2X` → country **EE** / Estonia; `BARCGB22` → **GB**) or Russian tax IDs (`INN5240004417.KPP524001001` → INN **5240004417**, KPP **524001001**). String names are not always names.
- **Flow drains to four integration hubs**: NetworkX max-flow = **$314,500**; the talk's four UK shells (HILUX SERVICES LP, POLUX MANAGEMENT LP, LCM ALLIANCE LLP, METASTAR INVEST LLP) carry **50.3%** of outflow.
- **Layering vs payoff**: 5 layering days = **18** txs at avg **$6,750**; 2 payoff days = **4** txs at avg **$80,000**.
- **ER fails in both directions** (11 labelled records, 6 gold entities, rapidfuzz `token_set_ratio`):
  - String equality misses **11** same-person pairs (nickname `Abu`, honorific `Al-Hajj`, patronymic `Bin`, transliteration `Abd al-` / `Sergey`–`Sergei`).
  - Naive fuzzy @ **80** false-merges **2** pairs, including the talk's **John R. Smith vs Johnny Smith** (score **80.0**, different DOB/city).
  - `Maria Garcia` + `1980-05-12` collides two people (NY vs LA) under both string equality and fuzzy match.
- **LLM note (talk, not reproduced)**: colleague analysis (Claire Sullivan) found LLMs fail this ER problem expensively. We did not call an LLM.

**Short Code Snippet (BIC country + the talk's false-merge pair)**:
```python
def decode_bic(code: str) -> str:
    s = code.replace(" ", "").upper()
    return s[4:6]          # FOREEE2X -> EE; BARCGB22 -> GB

from rapidfuzz import fuzz
fuzz.token_set_ratio("John R. Smith", "Johnny Smith")  # 80.0  different people
fuzz.token_set_ratio("Abdul Qaddash", "Al-Hajj Abdul Qaddash")  # 100.0  same person
```

**Bottom Takeaway**: *Decode identifiers, run flow on the graph, and treat ER as a cultural-norms problem — not string equality, not a generic LLM match.*

---

## Slide 2 — Deep Dive: 16,940 Real OCCRP Wires, 2012-06-30 → 2014-12-31

**Headline**: *The four UK shells are pass-through hubs: high PageRank, near-zero net, and a late-2013 payoff spike in average size — not in ticket count.*

**Real Open-Source Dataset**:
- **OCCRP Azerbaijani Laundromat** account statements from Danske Bank Estonia for four UK shells, cached at `/workspace/pydata-hackathon/data/row21_az_laundromat/dkdata.json` (**16,940** rows, 23 fields). Enrichment CSVs: `github.com/ikwattro/occrp-azerbaijani-laundromat-dataset`.
- **Real vs construction**: every row touches at least one core (`either_core_n = 16,940`) because OCCRP published those four statements. Gross sum of `amount_usd` = **$6,099,557,846** (each movement counted twice as it enters and leaves). One-sided core inflow **$3,170,213,789** / outflow **$3,220,601,428** — the scale of OCCRP's published ~$2.9B investigative total.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):
- **Four cores** (in / out, USD millions): HILUX **1,539 / 1,588** (5,178 outbound txs); LCM **861 / 845**; METASTAR **389 / 455**; POLUX **381 / 333**. Largest named placement payer: **BAKTELEKOM MMC** (AZ) **$1,452,918,429** in **530** txs — a fact in the public ledger, not an allegation.
- **Directed graph** on normalized names: **3,440** nodes, **4,022** edges, **1** weakly connected component, **255** sources, **3,045** sinks. Weighted PageRank rank: LCM **#1** (0.0702), METASTAR **#2** (0.0400), HILUX **#3** (0.0146), POLUX **#10** (0.0042). HILUX leads through-flow (**$3.13B**) but not centrality. Spearman ρ(PageRank, through-flow) = **0.617**. Period net ledger, not the talk's daily balances (no opening balances in the leak).
- **Time series**: layering **Apr–Jun 2013** = **3,678** txs, avg **$285,867**; payoff **Nov 2013** = **660** txs, avg **$484,757** (highest 2013 average). Largest single day **2013-11-28** (**39** txs, **$40,870,127**). Highest-count day **2013-06-12** (**114** txs). 2013 monthly *volume* peak is **2013-04** (**$403.8M**, high-count layering). A later volume peak **Sep–Oct 2014** (**1,095** txs, **$749.6M**, avg **$684,560**) is in the data and was not the talk's highlighted window.
- **SWIFT/BIC**: **3,706** accounts, **2,404** with BIC (**496** unique); chars 5–6 match `bankCountry` on **2,404 / 2,404**. **47** accounts are Danske Estonia `FOREEE2X`. **22** `payer_type=Invalid` names are compact BICs (`DEUTDEFFXXX`, `BARCGB22`, `PAHAAZ22`, …); **40** names are Russian INNs.
- **Jurisdictions** (unique non-core counterparties = **3,436**): Turkey **714**, Italy **303**, China **295**, UK **276**, Unknown **270**. Haven-tagged ISO (BVI, Cyprus, Seychelles, Panama, HK, UAE, …): **383 / 3,436**. Placement into cores from AZ **$1.545B**; integration out of cores to GB **$1.785B**. Tagging a jurisdiction is not an allegation.
- **Entity resolution**: **3,880** raw names collapse to **3,440** normalized (**440** fewer; **364** norms join **804** raw strings — e.g. 7 spellings of HUAHE TRADE CO LIMITED). Rapidfuzz near-dups for *manual review* include MARIA ANCA vs MARIA ANCUTA MUNTEANU (**95.0**) and ZHEJIANG MENGNA vs MENGRUN KNITTING (**92.3**, likely distinct companies). High score ≠ identity.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch3/row_21_az_laundromat_graph/artifacts/row21_az_laundromat_graph.png` (4-panel: A. core in/out bars; B. monthly count vs volume with layering/payoff windows; C. PageRank vs net ledger; D. counterparty jurisdictions).

**Not reproduced from the talk** (data or tools absent):
- Shared Hertfordshire mailbox (~50 shells) — `companies.csv` has only `id, name, jurisdiction`.
- Overlapping island-haven directors / BODS via OpenCheck — no director records; OpenCheck not installed.
- Senzing identity SDK (transcript said “Sensing”) — commercial; we show string vs rapidfuzz error directions only.
- Garfield / Garfia / PyVis interactive viz — abstract names PyVis; captions render “Garfia”/“Garfield” (unconfirmed). Static matplotlib used here.
- Claire Sullivan LLM-on-ER study; Danske-wide **$234B / up-to-$800B** estimates (wider non-resident portfolio, not this 4-shell leak).

**Bottom Takeaway**: *After due-diligence decoding and conservative ER, graph metrics beat a transaction-by-transaction read: the four shells sit at high centrality with near-zero net, and count-vs-volume regimes separate layering from payoff.*

---

# Slide Plan — Row 22: World Models for Long-Horizon Computer Use

- **Source Talk**: Nevasini Sasikumar — *World Models for Long-Horizon Computer Use* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=ODP2SoNA6Tc
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch3/row_22_world_models_computer_use/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch3/row_22_world_models_computer_use/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch3/row_22_world_models_computer_use/artifacts/row22_world_models_computer_use.png`
- **GPU Needed**: No (CPU-only toy env + sklearn/torch action-type proxy; combined runtime ~7 s)

---

## Slide 1 — Per-step 90% is the wrong dashboard: 0.90^30 = 4.24%, and cliffs are not slips

**Headline**: *A 90% per-step agent finishes a 30-step report 4.2391% of the time — unless it can imagine the click before it commits.*

**Core Idea (Level 1 Toy — SIMULATED form/report state machine, seed 2026, 250 episodes/cell)**:
- **Compounding math** (exact, asserted): `0.90^30 = 0.04239116` (**4.2391%**); `0.95^30 = 0.21463876` (**21.4639%**); `0.99^30 = 0.73970037` (**73.97%**). The speaker rounded these to ~4% / ~21% / ~75%. By step 10 a 90% agent has already lost **65.1322%** of runs (`0.90^10 = 0.34867844`).
- **Slips vs cliffs**: the `p^n` curve treats every mistake as fatal. In the toy GUI, `SUBMIT` unsaved/incomplete and `CLOSE` without save are irreversible; a wrong `FILL` is a recoverable slip. Naive `0.90^16 = 0.185302`; a reactive 90% policy on the 16-step form actually succeeds **0.68** of the time because most random actions are slips, but it still walks off a cliff in **0.264** of runs.
- **Short-horizon MPC** (talk's plug-in): collect **7179** transitions (scripted + demos + failed rollouts, **383** cliff transitions); a tabular `P(s'|s,a)` plus progress/cliff heads (holdout next-state acc **1.0** on **6901** scored pairs). The policy proposes a handful of actions, the model rolls each **H=3** imagined steps, only the first action of the best branch is executed, then re-encode and replan. On the 16-step form: MPC success **1.0**, cliff rate **0.0**, lift **+32.0 pp** vs reactive. On the short 6-step form reactive is already **0.84** (talk: stay reactive when tasks are short). Ensemble disagreement averaged **3.652** human-fallback blocks per long episode.

**Short Code Snippet (compounding + one MPC step)**:
```python
finish_prob = 0.90 ** 30          # 0.04239116 — per-step 90% is not a 30-step metric

action, fallback = mpc_act(state, world_model, horizon=3, ensemble=models)
# if ensemble disagrees on SUBMIT/CLOSE: do not take the irreversible click
state = env.step(action)          # commit one real action, then replan
assert checkpoint(state)["file_saved"]   # grade application state, not the action sequence
```

**Bottom Takeaway**: *Per-step accuracy hides compounding error; a world model earns its keep on long tasks with irreversible clicks.*

---

## Slide 2 — OSWorld-Verified: success collapses at the step cap, not along p^n

**Headline**: *On 2,523 real scored computer-use rollouts, failed trajectories hit the step limit 61.983% of the time; stretching UI-TARS from 15 to 50 steps does not raise success.*

**Real Open-Source Dataset**:
- **Source**: OSWorld-Verified agent trajectories, `xlangai/ubuntu_osworld_verified_trajs` (Hugging Face), **361** Ubuntu desktop tasks × 10 domains. Cache: `/workspace/pydata-hackathon/data/row22_osworld/`. Screenshots were **not** extracted; each `traj.jsonl` line is one step (`step_num`, `action_timestamp`, `action`, `reward`, `done`).
- **Runs scored**: **7** dumps, **2,551** trajectories, **2,523** with `result.txt`, **48,211** consecutive transitions. Unique task ids in the dump: **369** (8 extra folders have no score). UI-TARS is missing 2 scores at each budget. Qwen2.5-VL-72B is 15-step only. Cached `all_result.json` is a **separate** per-domain snapshot (mean score **0.401546** on 361 tasks) and does not exactly match any of the 7 runs.

**Verified Deep-Dive Metrics** (full success = score ≥ 1):
- **Per run, full-success rate**: Claude Sonnet 4.5 **0.418283** (15-step, n=361, mean score **0.42882**) → **0.562327** (50-step, mean score **0.580819**), lift **+14.404 pp**. UI-TARS-1.5-7B **0.247911** → **0.24234** (**-0.557 pp**). o3 **0.088643** → **0.166205** (**+7.756 pp**). Qwen2.5-VL-72B 15-step **0.041551**. Pooled 15-step **0.199029** (n=1,442); pooled 50-step **0.323774** (n=1,081).
- **Survivorship vs naive p^n**: Claude-15 successes average **10.821** steps, failures **15.748** steps, and **0.861905** of those failures sit at the 15-step cap. Implied i.i.d. `p̂ = 0.418283^(1/10.821) = 0.922613` — this is **not** per-step accuracy (OSWorld scores application state). Pooled length bins: 15-step **1–5** **0.261603** (n=237), **6–10** **0.521951** (n=205), **11–15** **0.112971** (n=956, **0.849372** at cap). 50-step **1–10** **0.645161** (n=248) down to **36–50** **0.08742** (n=469). Real success-by-length follows the cap, not the talk's `0.90^n` curve.
- **Behavioural signals** (637 successes / 1,886 failures): hit step cap **0.149137** vs **0.61983**; action loop **0.160126** vs **0.40456**; repeat×3+ **0.10989** vs **0.297455**; `FAIL` action **0.076923** vs **0.203606**; `DONE` **0.839874** vs **0.232238**. Mean step interval **19.7128 s** (success) vs **26.2716 s** (fail).
- **Per-domain (Claude 4.5, 50-step)**: hardest `multi_apps` **0.430108** (n=93); easiest `os` **0.708333** (n=24).
- **World-model PROXY** (discretised action types, **not** the talk's pixel + accessibility-tree latent): task-holdout next-type logreg acc **0.672686** vs majority **0.63203** (n_test=9,691); tiny CPU MLP **0.68899**. Task-family holdout (`multi_apps`): **0.610448** vs majority **0.550946**. Prefix/behaviour success head AUC **0.829047** vs length-only **0.705259**; family-holdout AUC **0.8728**.
- **Not reproduced**: speaker-reported **~15%** long-horizon gain from SFT on successful trajectories then preference/reward modelling with task-family holdout; pixel+a11y encoder; JEPA as an action-conditioned, time-stepped predictor (Q&A only).

**Visual**:
- Embed `/workspace/pydata-hackathon/batch3/row_22_world_models_computer_use/artifacts/row22_world_models_computer_use.png` (4-panel: A. toy `p^n` compounding; B. real OSWorld success vs length vs `0.90^n`; C. 15 vs 50-step budget by agent; D. repeat / loop / cap / FAIL / DONE rates by outcome).

**Bottom Takeaway**: *Score checkpoints on application state, treat the step cap as right-censoring, and do not read a world model into a reactive agent's extra steps.*

---

# Slide Plan — Row 23: Stress-testing multilingual embeddings beyond single words

- **Source Talk**: Kavit Tolia — *Stress-testing multilingual embeddings beyond single words* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=CbI0HZ_uDbI
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch3/row_23_multilingual_embeddings/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch3/row_23_multilingual_embeddings/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch3/row_23_multilingual_embeddings/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch3/row_23_multilingual_embeddings/artifacts/row23_multilingual_embeddings.png`
  - Extra PNG: `/workspace/pydata-hackathon/batch3/row_23_multilingual_embeddings/artifacts/row23_script_and_romanized.png`
- **GPU Needed**: No (CPU verified, embeddings cached under `/workspace/pydata-hackathon/data/row23_flores/emb_cache/`)

---

## Slide 1 — A 0.7 cosine cutoff is not a match, and an average is not a language

**Headline**: *Unrelated mE5-small pairs sit at cosine 0.755 — the same band as LaBSE’s true translations (0.811). Rank, and split every score by language.*

**Core Idea (Level 1 Toy — 24 FLORES+ sentences, 4 query languages, 3 ungated laptop models)**:
- **Cosine scales are model-specific.** True-translation vs unrelated means: LaBSE **0.811 vs 0.174**; mE5-small **0.899 vs 0.755** (**97.7%** of unrelated mE5 pairs exceed 0.7); Granite-278m **0.827 vs 0.500**. A universal “match if cosine > 0.7” rule is meaningless until you name the model.
- **The scale also moves with language.** LaBSE true-translation mean is **0.888 French vs 0.649 Sanskrit**; Granite is **0.929 French vs 0.820 Gujarati**.
- **Global Recall@1 hides the weak language.** On this tiny slice the matching game is easy (LaBSE / mE5-small R@1 = **1.00**), but Granite already shows the talk’s pattern: global **0.969** vs Sanskrit **0.875**.
- **Compounding is not the failure mode here** — this is ranking / retrieval, not a sequential pipeline. The damage is hubness, script, mixed indexes, and prefixes (Slide 2).

**Short Code Snippet (ranks, not raw cosine)**:
```python
# q: Gujarati (or Hindi, Sanskrit, …); eng: English pile; both L2-normalised
sims = q @ eng.T                         # cosine
recall_at_1 = float((sims.argmax(1) == np.arange(len(q))).mean())

# A 0.7 rule disagrees with itself across models (Level 1 toy):
#   mE5-small unrelated mean = 0.755  →  97.7% of unrelated pairs are “matches”
#   LaBSE true-translation mean = 0.811, and 14.6% of true pairs fall below 0.7
```

**Bottom Takeaway**: *Never threshold raw cosine across models or languages — report Recall@1 split by language.*

---

## Slide 2 — FLORES+ and Belebele: hubs, scripts, romanized Hindi, mixed indexes

**Headline**: *mE5-small Sanskrit matching stays at 98.1% on a clean English pile and falls to 29.4% once extra Sanskrit sentences join the index — every miss is an unrelated Sanskrit doc.*

**Real Open-Source Data (not synthetic)**:
- **FLORES+** `mteb/FloresBitextMining` devtest, **1,012 × 204** professionally translated sentences, cached at `/workspace/pydata-hackathon/data/row23_flores/flores_bitext_devtest.parquet`. Verified subsample: **n = 160**, seed 23, languages English / French / German / Hindi / Gujarati / Sanskrit.
- **Belebele** (`facebook/belebele`) passages aligned by `link`: **900** rows/file, **120** unique passages used (eng_Latn, hin_Deva, hin_Latn, guj_Gujr).
- **Models (CPU, recommended prefixes)**: LaBSE (2020, no prefix), `intfloat/multilingual-e5-small` (`query:` / `passage:`), IBM Granite-embedding-278m-multilingual, BGE-M3. **Skipped**: `google/embeddinggemma-300m` (gated); `Qwen/Qwen3-Embedding-0.6B` (CPU budget).

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

| Check | What we measured | Talk (for calibration) |
|---|---|---|
| Cosine scales | mE5-small unrelated mean **0.752** (p90 **0.789**; **96.2%** of unrelated pairs > 0.7) vs LaBSE true mean **0.826**. mE5 true means **0.929 French vs 0.888 Gujarati**. | Gemma unrelated ~0; mE5 unrelated ~0.77; Gemma true 0.88 FR vs 0.67 GU |
| Matching R@1 | Granite global **0.985** vs Sanskrit **0.925** (worst rank 62/160). BGE-M3 **1.000**; LaBSE **0.999** (Sanskrit **0.994**); mE5-small **0.996** (Sanskrit **0.981**). | Granite ~96% hides Sanskrit ~73% on n=1,012 |
| Hubness (top-10, 800 searches, fair share 50) | LaBSE max hub in **243 / 800 = 30.4%** of searches (“North Shore beaches … Devonport”). All four models hub; mE5-small **32.6%**, Granite **23.3%**, BGE-M3 **22.4%**. | One LaBSE sentence in ~1 in 8 searches; Gemma had none |
| Script vs language | Hindi written in Gujarati letters (U+0900→U+0A80, +0x180) is closer to the Gujarati translation than to the original Hindi **75.6%** (mE5-small), **52.5%** (Granite), **37.5%** (BGE-M3), **26.3%** (LaBSE). | Granite ~3/4; three models > 50% |
| Romanized Hindi (Belebele) | hin_Deva→EN is **100%** R@1 for every model; hin_Latn drops to LaBSE **82.5%**, Granite **75.8%**, mE5-small **73.3%**, BGE-M3 **90.8%**. English-only pile: every miss is an unrelated English passage. | LaBSE 98%→80%; a third of misses “look like English” |
| Mixed pile (shared index, 159 extra same-lang docs) | **mE5-small Sanskrit 98.1% → 29.4%**; **70.6%** of searches top-hit an unrelated Sanskrit sentence; **113/113 misses** are same-language. Gujarati is milder: **100% → 86.9%** (all 21 misses same-lang). Granite Sanskrit **92.5% → 51.9%**. LaBSE / BGE-M3 stay ≥ **88%**. With mE5 `query:`/`passage:` (asymmetric) Gujarati mixed R@1 stays **100%**. | mE5 Gujarati 99.8% → 29% on 1,012+1,012 |
| Prefix / instruction | Dropping mE5 `query:` barely moves matching (global **0.996 → 0.994**; Sanskrit **0.981 → 0.969**). Gujarati mixed-pile error: `query:` **13.1%**, `query: web search:` **26.2%**, `query: find the same meaning in any language:` **7.5%** (wording helped here; talk’s larger mE5 got worse, 71%→98%). | Gemma Hindi/Gujarati ~100%→~80–82% without prompt |

**Visual**:
- Embed `/workspace/pydata-hackathon/batch3/row_23_multilingual_embeddings/artifacts/row23_multilingual_embeddings.png` (4-panel: A. cosine true vs unrelated by model; B. per-language Recall@1 vs global mean; C. hubness curves with fair-share line; D. Gujarati vs Sanskrit mixed-index Recall@1).
- Extra: `/workspace/pydata-hackathon/batch3/row_23_multilingual_embeddings/artifacts/row23_script_and_romanized.png` (script-as-language bars; Belebele Devanagari vs romanized Hindi).

**What is real vs not reproduced**:
- Real: FLORES+ bitext, Belebele passages, four ungated Sentence-Transformers models, Devanagari→Gujarati offset mapping, recommended prefixes.
- Not reproduced (and not claimed): EmbeddingGemma cosine/prefix results (gated); Qwen3 instruction contrast; the talk’s **60 native-checked proverbs** / meaning-vs-opposite checkerboard; full 10-language × 1,012 matching game on a Colab T4. Granite’s Sanskrit matching is **92.5%** here vs the talk’s **~73%** on the full pile; the mE5 Gujarati 29% collapse shows up on **Sanskrit** with `multilingual-e5-small`.

**Bottom Takeaway**: *Split every retrieval score by language, test the scripts your users actually type, and evaluate a mixed-language index — a clean English pile will not show the failure.*

---

# Slide Plan — Row 24: Images Are Data — A scikit-image Segmentation Playbook

- **Source Talk**: Dr. Nisha Arora — *Images Are Data — A scikit-image Segmentation Playbook* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=BecPaA2eh1g
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/artifacts/row24_skimage_segmentation.png`
  - Extra PNG: `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/artifacts/level1_toy_pipeline.png`
- **GPU Needed**: No (CPU verified; Cellpose/SAM not installed)

---

## Slide 1 — A grayscale image is a NumPy array, and Otsu is not a count

**Headline**: *Watershed recovered 38 touching nuclei that connected components merged — 288 vs 250 on `human_mitosis` — and intensities were measured on the RAW image.*

**Core Idea (Level 1 Toy — `skimage.data.human_mitosis()`, 512×512 uint8)**:
- **Images are arrays.** Drop the alpha channel of RGBA; convert to grayscale; do **not** filter RGB channels independently for bio analysis.
- **Talk pipeline (scikit-image 0.26):** Gaussian σ=**1.0** → Otsu threshold **35.9506** → `remove_small_objects(max_size=64)` → SciPy EDT → `peak_local_max(min_distance=7)` → `watershed(-distance)`. API note: 0.26 replaced `min_size` with `max_size` (drops area ≤ max_size) and `selem` with `footprint`.
- **Connected components under-count touching nuclei.** CC = **250**; watershed = **288** (`watershed_minus_cc` = **38**). Talk counted **26** on a private PNG (not bundled); this public sample is denser.
- **Measure on raw, segment on processed.** `regionprops_table` on the RAW field: **288** rows, mean area **104.024** px, median area **90.0**, mean equivalent diameter **11.363**, mean intensity **62.933**.
- **Filters on grayscale.** Salt-and-pepper (amount **0.08**) MAE **10.086** → median-filter MAE **0.903**. Gaussian std falls with σ (**17.92** → **13.527** → **8.045** at σ=1/3/8). Sobel mean magnitude **4.088**; DoG abs-mean **5.856**; large-σ Gaussian subtract abs-mean **9.84**; white top-hat mean **8.536**.

**Short Code Snippet (0.26 names; intensities on RAW)**:
```python
smooth = gaussian(gray, sigma=1.0, preserve_range=True)
mask = remove_small_objects(smooth > threshold_otsu(smooth), max_size=64)
dist = distance_transform_edt(mask)
peaks = peak_local_max(dist, min_distance=7, labels=mask, exclude_border=False)
markers = np.zeros(dist.shape, np.int32); markers[tuple(peaks.T)] = np.arange(1, len(peaks)+1)
labels = watershed(-dist, markers, mask=mask)
props = regionprops_table(labels, intensity_image=raw,  # RAW, not the smoothed image
                          properties=("area", "equivalent_diameter_area", "intensity_mean"))
```

**Bottom Takeaway**: *Otsu gives a binary mask; watershed on the distance transform is what turns that mask into a countable instance table.*

---

## Slide 2 — BBBC039v1 test split: instance F1 is not the same as a count

**Headline**: *On 5,720 held-out U2OS nuclei, watershed cuts count MAE from 27.1 to 8.24 and lifts object F1@0.5 from 0.7849 to 0.8766 — and still under-counts 46 / 50 fields.*

**Real Open-Source Data (not synthetic)**:
- **BBBC039v1** (Broad Bioimage Benchmark Collection, CC0, https://bbbc.broadinstitute.org/BBBC039): **200** Hoechst DNA fields, **520×696** 16-bit TIFF, U2OS nuclei. Official gist: `gt[:,:,0]` then `skimage.morphology.label`. Decoding all 200 masks = **23,615** nuclei.
- **Split:** `metadata/test.txt`, **50** held-out fields, **5,720** GT nuclei (per-image min **7** / median **118.5** / max **202**). Cached at `/workspace/pydata-hackathon/data/row24_bbbc039/`.
- **Variants:** connected components; Gaussian σ=**1.5** + Otsu + `max_size=64` + watershed (`min_distance=8`); white top-hat (`disk(15)`) then the same watershed. Object match = Hungarian assignment at IoU **0.5**.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

| Check | Connected components | Watershed | White top-hat + WS |
|---|---|---|---|
| Count MAE / bias | **27.1** / **−27.1** | **8.24** / **−7.8** | **6.34** / **−4.9** |
| Micro F1 @ IoU 0.5 | **0.7849** (P **0.9068**, R **0.692**) | **0.8766** (P **0.9086**, R **0.8467**) | **0.8395** (P **0.8583**, R **0.8215**) |
| Pixel IoU / Dice | **0.8855** / **0.9391** | **0.8855** / **0.9391** (same binary) | **0.8286** / **0.9056** |
| Predicted / GT nuclei | **4,365** / **5,720** | **5,330** / **5,720** | **5,475** / **5,720** |
| MAE, low- vs high-touch | **16.48** vs **37.72** | **5.8** vs **10.68** | — |

- **Touching nuclei drive the error.** Mean touching fraction **0.3231** (median **0.3087**). Watershed |count error| correlates with touch fraction at Pearson **r = 0.7192**, and only **r = 0.1966** with raw density. CC |error| vs n_GT is **r = 0.8286**.
- **Where it fails.** Watershed over-segments **3** fields, under-segments **46**, exact count on **1**. Worst field `IXMtest_A12_s7_...`: GT **69** vs pred **20** (error **−49**) at touch fraction **0.8986**. Demo field `IXMtest_C23_s2_...`: GT **119**, CC **97**, WS **110**.
- **Count is not match.** White top-hat wins MAE (**6.34**) and loses instance F1 (**0.8395** vs **0.8766**) because the foreground itself drifts (pixel IoU **0.8286** vs **0.8855**).

**Visual**:
- Embed `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/artifacts/row24_skimage_segmentation.png` (4-panel: A. pipeline stages on one test field with GT cyan / WS orange outlines; B. predicted vs GT counts, CC vs watershed; C. object precision / recall / F1 by variant; D. watershed count error vs density, colored by touching fraction).
- Extra toy stages: `/workspace/pydata-hackathon/batch3/row_24_skimage_segmentation/artifacts/level1_toy_pipeline.png`.

**What is real vs not reproduced**:
- Real: BBBC039v1 images + official mask gist, 50-image test split, `human_mitosis` sample, classical scikit-image / SciPy / pandas pipeline, object F1 at IoU 0.5, pixel IoU/Dice.
- Simulated (Level 1 only): salt-and-pepper noise added to `human_mitosis` to quantify the median filter.
- Not reproduced (and not claimed): the talk’s private nuclei PNG count of **26**; Cellpose / SAM GUI or Hugging Face (~**28** vs **26**, speaker-reported); napari / stackview.

**Bottom Takeaway**: *Watershed is the cheap way to split touching nuclei — evaluate instance F1 against GT, not just the count, and expect the classical pipeline to still miss the densest clumps.*

---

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

---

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

---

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

---

# Slide Plan — Row 29: From Messy CSV to Natural-Language Insights

- **Source Talk**: Zulfian — *From Messy CSV to Natural-Language Insights* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=JEr0FG4ZyeY
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/level2_deep_dive.py`
  - Shared pipeline: `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/nl_pipeline.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/artifacts/row29_messy_csv_nl_insights.png`
  - Extra PNG: `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/artifacts/row29_guards_and_normalizers.png`
- **GPU Needed**: No (CPU PyArrow + DuckDB + pandas; both scripts exit 0)
- **LLM**: **No LLM was executed.** Schema fills are recorded stand-ins. The speaker’s IBM Granite 4.1 3B (Ollama) vs a 20B cloud model vs Mistral 7B free-form comparison is **reported-by-speaker only**.

---

## Slide 1 — Only column names cross the privacy line; code owns the rest

**Headline**: *Munquet keeps NaN/Inf and rejects bad headers. Moon AI lets a model fill `group_by`/`measure` — then normalizers, a substitution guard, and DuckDB do the real work.*

**Core Idea (Level 1 Toy — 48-row messy lab CSV → 48 × 6 Parquet via PyArrow 26.0.1)**:
- **Munquet-style conversion** (Flathub; transcript also said Mooncake/Mancate): raw headers `pressure [Pa]#`, *(empty)*, `temp_C`, `temp_C` fail validation — **1 empty** (index 1) and **1 duplicate** `temp_C` (index 3). User edits to unique names `pressure_PA, humidity, temp_C, concentration, batch, reading_time`. **2 Inf** and **2 NaN** values are kept as data, not conversion errors.
- **Keyword router** picks one of six analyzers (`summary`, `trend`, `filter`, `compare`, `distribution`, `correlation`) *before* any schema fill. `"please print a receipt"` is rejected here.
- **TypeChat-shaped JSON** uses meaningful field names (`group_by`, `measure`, `aggregation`) rather than generic `x`/`y`. Chart type and time granularity are **not in the schema** — code chooses them (`summary` → bar, `trend` → line, `correlation` → scatter).
- **Normalizer**: `"top 15 batches by how many records"` filled `measure="count"` with `aggregation` empty. Code moves count into `aggregation` and clears `measure`. DuckDB then returns **5** batch groups.
- **Silent substitution (unguarded failure)**: `"correlation between age and salary"` on a file with neither column. The stand-in filled `pressure_PA` and `concentration` and would have answered **r = 0.0888** with no error. The guard refuses: requested `age`/`salary` are missing.
- **Ambiguity must ask**: `"trend of concentration over time grouped by batch 2 and 4"` has filter *values* and no filter *column* → clarify `"Use batch?"` (do not guess).
- **Known schema limit**: two numeric predicates (`concentration > 10` and `temp_C < 0`) keep one clause and drop the other **with no warning**.

**Short Code Snippet (normalizer + substitution guard)**:
```python
spec = normalize_count({"group_by": "batch", "measure": "count", "aggregation": None})
# → aggregation="count", measure=None

guard = substitution_guard("correlation between age and salary", filled, columns)
# → ok=False; requested_missing=["age","salary"]; refuse to substitute
if needs_filter_column_clarification(spec):
    ask("Filter values [2, 4] have no column. Use batch?")  # do not guess
```

**Bottom Takeaway**: *The model only ever sees column names. Deterministic code fixes `count`, asks when the filter column is missing, and must refuse substituted columns — TypeChat validity is not a semantic guarantee.*

---

## Slide 2 — 3.07M NYC taxi rows: 2008 is row 1 of the monthly result

**Headline**: *Filter PT 2+4 → 565,538 trip-level rows (too many for a line). Pandas monthly resample = 172 (166 zeros). DuckDB monthly = 6, and the first period is 2008-12.*

**Real Open-Source Dataset**:
- **NYC TLC Yellow Taxi trip records, January 2023**, cached at `/workspace/pydata-hackathon/data/row29_nyc_taxi/yellow_tripdata_2023-01.parquet` — **3,066,766** rows × **19** columns, **47.673 MB**. Pickup range **2008-12-31 23:01:42** → **2023-02-01 00:56:53**.
- **Real vs stand-in**: every DuckDB/pandas number below is computed on this file. Schema fills, keyword routing, and the substitution guard are deterministic stand-ins; **no Granite / Mistral / 20B model ran**.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

**Walkthrough** — *“trend of fare amount over time grouped by payment type 2 and 4”*:
- Keyword → **trend**. Stand-in omits `filter_column`, keeps `filter_values=[2,4]` → clarifying question *“Use payment_type?”* (user says yes). Chart type **line** is chosen by code.
- Payment type 2 (cash) **532,241** trips; type 4 (dispute) **33,297**; combined **565,538** trip-level rows — matches the speaker’s “more than half a million,” too many for a line chart.
- Daily (`day` × payment_type) = **67** rows. Monthly DuckDB (no zero-fill) = **6** rows. Pandas `groupby.resample("ME")` = **172** rows (**171** for type 2 + **1** for type 4), of which **166** are zero-filled months — **exact match** to the speaker’s 172.
- First DuckDB monthly period is **2008-12** (2 cash trips, fare **$70.00**). Also present: **2022-10** (4, $154), **2022-12** (5, $84.30), **2023-01** (532,227 cash + 33,297 dispute), **2023-02** (3 cash, $34.20). **Leave them.**

**Dirty dates and other quality issues kept as data**:
- Pickup year **2008 = 2**, **2022 = 36**, **2023 = 3,066,728** (10 of those are February, not January). Dropoff year **2009 = 2**. Dropoff before pickup = **3**.
- Negative `fare_amount` **25,049**; zero fare **1,110**; zero `trip_distance` **45,862**; negative `total_amount` **25,204**; `passenger_count` null **71,743** (equals `payment_type=0`); `passenger_count=0` **51,164**.
- Max `trip_distance` = **258,928.15** miles. Unguarded Pearson **corr(trip_distance, fare_amount) = 0.0163** on all **3,066,766** rows; on the **2,992,417** rows with distance in [0.1, 100] and fare in [0, 500], **r = 0.961**. A quality summary would hide this; the tool must not.

**Six analyzers as real DuckDB SQL** (on-disk Parquet; pandas holds only the result):

| Analyzer | Question (taxi) | Result | Time |
|---|---|---|---|
| summary | top 15 PULocationID by how many records | **15** groups; `count` moved off `measure` | 0.037 s |
| trend | walkthrough, monthly | **6** rows, first = 2008-12 | 0.144 s |
| filter | fare_amount > 50 **and** trip_distance < 1 | kept `fare_amount > 50` → **201,458** rows; second clause dropped, no warning | 0.036 s |
| compare | mean fare_amount by VendorID | **2** vendors | 0.063 s |
| distribution | trip_distance, 8 equal-width bins | **7** occupied bins | 0.112 s |
| correlation | trip_distance vs fare_amount | **r = 0.0163**, n = 3,066,766 | 0.114 s |

**Age vs salary on taxi data** (speaker’s named failure): stand-in substitutes `trip_distance` and `fare_amount` and would return **r = 0.0163** with no error. The guard rejects (`requested_missing = age, salary`).

**Compute path** (fresh subprocess per path, same 6-row monthly PT 2/4 aggregate, fare sum **$9,689,481.63**):
- DuckDB on disk: **0.47 s**, peak RSS **294.1 MB**.
- pandas `read_parquet` + groupby: **0.95 s** (load 0.83 s + groupby 0.12 s), peak RSS **1,152.0 MB**, loads all **3,066,766** rows.
- **2.03×** wall time, **3.92×** peak RSS. pandas holding the whole file is the wrong compute path. Timings vary slightly between runs; the chart shows the values from the latest run.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/artifacts/row29_messy_csv_nl_insights.png` (4-panel: A. walkthrough row-count funnel; B. monthly trips for PT 2/4 with 2008/2022 in red; C. data-quality inventory; D. isolated pandas vs DuckDB time and peak RSS).
- Extra: `/workspace/pydata-hackathon/batch3/row_29_messy_csv_nl_insights/artifacts/row29_guards_and_normalizers.png` (keyword router / normalizers / guards).

**What is real vs not reproduced**:
- Real: TLC Parquet, Munquet-style header rules + PyArrow Parquet, keyword routing, count normalizer, filter-column clarification, DuckDB-on-disk SQL, pandas 172-row zero-filled resample, dirty 2008/2022 dates left in the monthly result, pandas-vs-DuckDB time/RSS, the six analyzer queries.
- Stand-in (labelled): TypeChat schema fills, including the recorded mistakes (count-in-measure, age/salary substitution, dropped second numeric filter).
- Not reproduced (and not claimed): IBM Granite 4.1 3B via Ollama, the 20B cloud model, Mistral 7B free-form collapse across datasets, TypeChat as a library, the Moon AI Linux GUI, Munquet on Flathub as a running app, the speaker’s 7 datasets / 196 test questions, COVID “top 15 countries” (replayed on PULocationID / toy batches).

**Bottom Takeaway**: *Ask when the question is ambiguous, refuse substituted columns, run DuckDB on the file on disk, and leave the 2008-12 trips in the answer — a quality summary that says “January 2023” is how those two rows disappear.*

---

# Slide Plan — Row 30: Your RAG Pipeline Is a Data Pipeline — Freshness as a Contract

- **Source Talk**: Nitish Agarwal — *Your RAG Pipeline Is a Data Pipeline — Freshness as a Contract* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=4hAPWJBr1FM
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch3/row_30_rag_freshness_contract/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch3/row_30_rag_freshness_contract/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch3/row_30_rag_freshness_contract/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - YAML contract: `/workspace/pydata-hackathon/batch3/row_30_rag_freshness_contract/artifacts/freshness_contract.yaml`
  - Chart PNG: `/workspace/pydata-hackathon/batch3/row_30_rag_freshness_contract/artifacts/row30_rag_freshness_contract.png`
- **GPU Needed**: No (SQLite CDC + numpy replay; two CPU sentence-transformers, 80 short texts)

---

## Slide 1 — Latency, exit 0, and 96% retrieval can all be green while the answer is false

**Headline**: *A weekend USD 19 promo expires at midnight; at 00:12 the index still cites it (lag 12 min vs a 10 min pricing SLA). Fail over to a live call and quote USD 99.*

**Core Idea (Level 1 toy — SQLite CDC, published vs searchable bookmarks)**:
- A vector index is a **lagging copy**. `lag = now − oldest change not yet searchable` (git commit vs push). Zero only when the searchable bookmark has caught the published bookmark.
- Friday 18:00 UTC: Pro plan published at **USD 19**. Friday 23:00 nightly job **exit 0**, lag **0 min**, golden-set retrieval **96%**, vector latency **42 ms**. Saturday 10:00 the index correctly quotes **USD 19**.
- Sunday 00:00 the promo expires to **USD 99**. Searchable bookmark does not move. Sunday 00:12: lag **12 min** > pricing SLA **10 min** → tile **RED**. The index still cites USD 19; a live call returns USD 99. Sunday morning the lag is **600 min** and an index-only assistant still quotes **USD 19**.
- **Dead**: delete `addon_backup` without a tombstone → **1 / 8 = 12.5%** orphan chunks (SLA **0%**). After the tombstone: **0%**.
- **Mismatch**: two 16-d toy embedders. Clean index finds `refund_overlay`; a rolling mixed index (overlay written by model B) returns `help_getting_started`. A clean alias swap finds it again. Dimension check stays silent.
- **Permission**: `internal_friday_plan` revoked. Answer-then-deny leaks the citation; a live-check **refuses**.

**Short Code Snippet (bookmarks + failover)**:
```python
lag = now - oldest_change_with(id > searchable, ts <= now)  # 0 if caught up
if lag > sla["pricing"]:          # 10 minutes
    answer = live_call(source)    # do not cite the lagging chunk
else:
    answer = vector_index.search(q)
# deletes: emit a tombstone so orphan_ratio hits 0%
# upgrades: swap the alias; never let two embedding models coexist
```

**Bottom Takeaway**: *Paint the dashboard from a YAML freshness contract. Pricing SLA red → live call. Orphans or model-mismatch red → page a human. Permission revokes → refuse, never answer-then-deny.*

---

## Slide 2 — 4,101 real docstring changes: nightly rebuilds miss the 1 h content SLA; a mixed 768-d index hides the overlay

**Headline**: *On posit-dev/pointblank, 97.6% of docstring changes wait > 1 h under a nightly rebuild (p50 508 min). Incremental CDC with tombstones waits 0.5 min, drops orphans 7.68% → 0%, and a same-dim Granite/LaBSE mix sends overlay Recall@1 from 100% to 0%.*

**Real Open-Source Dataset**:
- Git-history CDC of [posit-dev/pointblank](https://github.com/posit-dev/pointblank) (MIT), cached at `/workspace/pydata-hackathon/data/row30_rag_freshness/pointblank_docstring_cdc.json`. Each docstring (`path::name`) is a RAG chunk; commit timestamps are real.
- **4,101** events (2,079 add, 1,831 update, 191 delete) across **592** first-parent commits, 2024-10-24 → 2026-12-19 (**786** days). **2,045** keys ever, **1,888** live at HEAD, **157** deleted, **672** keys with ≥2 versions. Replayed in SQLite (`artifacts/pointblank_cdc.sqlite`).
- SLAs from `artifacts/freshness_contract.yaml` (talk’s numbers): **pricing 10 min** (live call), **content 1 h** (live call; docstrings scored as content), **learnings 1 day**, **orphan ratio 0%** (page a human), **version-mismatch ratio 0%** (page a human).
- Indexing policies on a simulated clock: nightly full rebuild at 00:00 UTC (**1 min** rebuild), periodic every **6 h**, incremental CDC apply **30 s** after each event with tombstones.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

| Policy | Wait p50 | Events wait > 10 min | Events wait > 1 h | Hours with lag > 1 h | Changed-doc stale | Corpus stale (time-weighted) |
|---|---|---|---|---|---|---|
| Nightly 24 h | **508 min** (8.47 h) | 99.9% | **97.6%** | 14.9% | **100%** of 1,831 updates | 1.28% |
| Every 6 h | **173 min** (2.89 h) | 97.2% | **86.8%** | 4.5% | **100%** | 0.56% |
| Incremental CDC + tombstones | **0.5 min** | **0%** | **0%** | **0%** | **0%** | **0%** |

- At HEAD (2026-12-19 19:23 UTC) nightly lag is **801.8 min** (content SLA **RED** → live call). Incremental lag **0 min** (**GREEN**).
- **Dead**: incremental without tombstones leaves **157 / 2,045 = 7.68%** orphans at HEAD (SLA **RED**, page a human). Tombstones (and nightly rebuilds from source) hit **0%**.
- **Mismatch** (real models, 80 short HEAD docstrings, 16-doc overlay): `ibm-granite/granite-embedding-278m-multilingual` and `sentence-transformers/LaBSE` both emit **768-d** vectors, so a size check is **GREEN**. Mean same-doc cosine **−0.069**. Clean Granite Recall@1 **100%**; mixed index (overlay written by LaBSE) **80%** overall and **0%** on the overlay; Granite queries vs a LaBSE-only index **1.25%**; clean-swap LaBSE overlay Recall@1 **93.8%**. Mismatch ratio **20%** (SLA **RED**, page a human, swap the alias).
- **Permission**: 3 of 10 live citations revoked. Without a live-check, **3/3** answers leak; with a live-check, **3/3** refuse.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch3/row_30_rag_freshness_contract/artifacts/row30_rag_freshness_contract.png` (4-panel: A. lag of the oldest unsearchable change, Oct–Dec 2026, log hours, 10 min / 1 h SLA lines; B. SLA-breach and changed-doc stale % by policy; C. orphan-chunk ratio with vs without tombstones; D. Recall@1 clean vs mixed vs foreign-index vs clean-swap, overlay called out).

**What is real vs simulated / not reproduced**:
- Real: pointblank first-parent git CDC (events, timestamps, docstring versions, deletes); Granite-278m and LaBSE embeddings from the local HF cache (`HF_HUB_OFFLINE=1`); YAML contract evaluation.
- Simulated: indexing clocks (1 min rebuild, 30 s CDC apply); stale-answer = exact key lookup of the indexed vs live docstring (no LLM generator); Level 1 hashed 16-d embedders and the USD 19 weekend-promo narrative; ACL revoke on 3 live keys.
- Not reproduced: the speaker’s sample repository (pro-plan page plus a refund overlay a second embedding cannot find) was not located publicly. Postgres logical decoding is not used; SQLite holds the same bookmark log.

**Bottom Takeaway**: *Ask “how far behind is the index?” from a dashboard. Nightly rebuilds leave 97.6% of real docstring edits stale past a 1 h content SLA; incremental CDC with tombstones and a clean embedding-alias swap are the three fixes the talk named — late, dead, mismatch.*

---
