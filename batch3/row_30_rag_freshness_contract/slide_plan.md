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
