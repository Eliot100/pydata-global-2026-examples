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
