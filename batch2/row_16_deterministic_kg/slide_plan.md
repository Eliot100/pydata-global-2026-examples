# Slide Plan — Row 16: Deterministic Knowledge Graphs from Text

- **Source Talk**: Alessandro Pireno — *Deterministic Knowledge Graphs from Text* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=iXruVeOYGOU
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_16_deterministic_kg/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_16_deterministic_kg/level2_deep_dive.py`
  - YAML bundles: `artifacts/films_bundle.yaml`, `artifacts/films_wiki24_bundle.yaml` (kgspin-blueprint schema **6.3.48**)
  - Verified metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `artifacts/row16_deterministic_kg.png`
- **GPU Needed**: No. kgspin 0.3.3 GLiNER/LLM backends need a ~3.4 GB Hugging Face download and an API key; this demo runs the **cue / anchor / threshold path on CPU** using kgspin's real bundle schema, lineage types, `stamp_source_spans`, and `freeze_for_extraction`. Combined runtime **1.1 s**, exit code 0.
- **Note**: Transcript said “Glimmer”; the library is **GLiNER**.

---

## Slide 1 — Same bundle, two runs: Jaccard = 1.00 only when it is deterministic

**Headline**: *A YAML bundle is the contract. Temperature ≠ 0 never yields the same graph twice.*

**Core Idea (Level 1 Toy — 6 Wikipedia-style directors/films passages, seed 2026)**:
- **Bundle (kgspin 0.3.3 / schema 6.3.48)**: entity types `DIRECTOR`, `FILM`, `STUDIO`, `AWARD`; predicates `DIRECTED`, `PRODUCED_BY`, `WON_AWARD`, `STARRED_IN`; spaCy/GLiNER evidence weights, cue tokens, confidence floor — levers live in YAML, not in extractor code.
- **Deterministic × 2**: **17 / 17** triples identical, **Jaccard = 1.00**, **0 diff**. Every triple is attributed to a verbatim source sentence (`kgspin_core.provenance.source_span`); **17 / 17** spans stamp. CPU **0.66 ms**.
- **Stochastic + schema (T = 0.70)**: same 4 predicates, different graphs, **Jaccard = 0.35**, TP/FP horse-trading.
- **Free-form OpenIE**: **12** surface predicates (`directed` / `helmed` / `wrote_and_directed` / `created_by` / `filmmaker_of`, …) vs **4** schema names.
- **DuckDB COUNT/JOIN**: `COUNT(*) WHERE predicate='DIRECTED' GROUP BY director` matches gold under the schema (Nolan **2**, Tarantino **1**, Miyazaki **1**) and returns **empty** on OpenIE. `JOIN directed ∩ won_award` recovers Nolan and Tarantino only on the schema graph.

**Short Code Snippet (bundle lever + identical-graph assert)**:
```python
bundle = yaml.safe_load(Path("artifacts/films_bundle.yaml").read_text())
g1 = extract_deterministic(docs, bundle)   # cue_claim × weight ≥ floor
g2 = extract_deterministic(docs, bundle)
assert jaccard({t.key for t in g1}, {t.key for t in g2}) == 1.00
assert all(t.source_sentence in doc_text[t.source_doc_id] for t in g1)
```

**Bottom Takeaway**: *If you need the same graph twice — audits, regression tests, air-gapped text, CPU/low-latency — the bundle plus a deterministic executor is the product, not the LLM call.*

---

## Slide 2 — 2×2 on 24 real Wikipedia directors-and-films articles

**Headline**: *Schema recovers queryable triples; OpenIE recovers the same pairs and explodes the predicates so COUNT/JOIN die.*

**Real Open-Source Dataset**:
- **Source**: Wikipedia REST API v1, **24** articles (CC BY-SA 4.0) — Christopher Nolan, Quentin Tarantino, Greta Gerwig, Denis Villeneuve, Bong Joon-ho, Hayao Miyazaki + 17 films + Studio Ghibli.
- Cached at `/workspace/pydata-hackathon/data/row16_wiki_films_corpus.json`.
- Curated gold: **61** attested triples over 5 predicates (`DIRECTED`, `RELEASED_IN`, `PRODUCED_BY`, `WON_AWARD`, `COLLABORATED_WITH`).

**Verified Deep-Dive Metrics**:
- **(A) 10-run Jaccard**: Det+schema **1.00** (every run). Stoch+schema mean pairwise **0.46** (min 0.35). OpenIE mean **0.34**.
- **(B) Predicates & queries**: schema **5** predicates, DuckDB `COUNT(*) … predicate='DIRECTED'` **exact rate = 100%**, `JOIN directed ∩ won_award` **F1 = 1.00**. OpenIE **21** predicates; COUNT exact **0%**, JOIN F1 **0%**.
- **(C) P / R / F1 vs gold**: Det+schema **1.00 / 1.00 / 1.00** (61 TP, formulaic “directed by X” extracts). Stoch+schema **0.92 / 0.77 / 0.84**. OpenIE typed-triple F1 **0.00**; **gold-pair recovery = 1.00** — the talk’s point: pairs survive, queryable predicates do not. (SEC 10-Ks in the talk hit only **~30–40%** triple recall at six predicates.)
- **(D) Ablation + latency**: raising the cue floor **0.05 → 0.90** drops TPs **61 → 37** (F1 **1.00 → 0.76**); one `directed by` weight step **1.00 → 1.20** (cue-window off) drops F1 **1.00 → 0.87**. CPU **~4 ms** vs talk-scale agentic estimate **~48 s** (2 s/doc × 24; demo was sped 40×).

**Visual**:
- Embed `artifacts/row16_deterministic_kg.png` (4-panel: A. 10-run Jaccard, B. COUNT/JOIN vs 5 vs 21 predicates, C. P/R/F1 + gold-pair recovery, D. bundle-lever sensitivity + CPU vs LLM-scale latency).

**2×2 (use this, not “LLM vs NLP”)**:
|                    | No schema                         | Schema                                      |
|--------------------|-----------------------------------|---------------------------------------------|
| **Stochastic**     | Discovery / GraphRAG (HippoRAG, KGGen still win retrieval) | Queryable types; graphs still differ across runs |
| **Deterministic**  | Classic OpenIE (few remaining uses) | Audits, regression tests, air-gapped text, CPU |

**Bottom Takeaway**: *LLM self-scores are not calibrated confidence. Put the schema in a bundle you can ablate; keep the executor deterministic when the graph has to be the same graph.*
