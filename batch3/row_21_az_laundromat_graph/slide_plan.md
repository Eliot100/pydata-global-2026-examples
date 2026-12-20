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
