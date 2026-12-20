# Slide Plan — Row 18: Personalization in the Era of AI

- **Source Talk**: Sheetal Borar & Niharika Krishnan — *Personalization in the Era of AI — What happens to feature engineering?* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=ZFWtUqzZagc
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_18_ai_personalization/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_18_ai_personalization/level2_deep_dive.py`
  - Verified metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch2/row_18_ai_personalization/artifacts/row18_ai_personalization.png`
- **GPU Needed**: No (CPU LightGBM 4.7 + torch 2.15). Combined runtime **~5 s**, exit code 0.
- **Honest scope**: Level 1 is a 24-SKU **simulated** catalog (Priya is the talk’s toy). Level 2 is **real** MovieLens Latest Small. Era 4–5 LLM generation is **templated / tags.csv** — no LLM API in this environment. Transcript said “Pinformer”; the paper is **PinnerFormer**.

---

## Slide 1 — Priya’s Saturday night: bag-of-events reads home-decor, the sequence reads gift

**Headline**: *The same four events are two different users. Feature work is now tokenization, and the 590-token packet is a feature budget.*

**Core Idea (Level 1 Toy — 24-SKU catalog, Priya session, seed 2026)**:
- **Session**: search `ceramic vase` → click planter A → click planter B → view gift wrap. Bag-of-events votes **home-decor**; the order-aware journey is **gift**.
- **Era 1 (proxies + GBDT / logistic)**: 62% minimalist-click share × item tag. The untagged new listing scores **0.002** vs **0.993** for the tagged earthy vase — unlabeled SKUs and unstated gift intent are invisible.
- **Era 2 (two-tower, score = dot, brute-force ANN)**: query-only retrieve of `ceramic vase` returns **7 / 10** slim-vase colourways in the top 10 (talk: ten identical vases). Intra-list diversity **0.34**.
- **Era 3 (DIN-style attention over tokenized events)** + **re-rank**: stock filter drops `planter_c_oos`; MMR (λ = 0.55) serves `[planter A, gift wrap, earthy vase, photo frame, candles]`, ILD **0.85**.
- **Era 4–5 analogue (offline, cached)**: persona *“shops for others in Q4, earthy minimalist ceramics, price-sensitive above $60”* is prefix-cached. **No LLM call.**
- **Context packet**: **584** whitespace tokens (talk cited ~590). Candidates **73%** of the budget (429 / 584). One SKU per family — zero of the ten colourways. Map: feature selection → context window, feature store → memory, feature budget → token budget, drift → prompt versioning.

**Short Code Snippet (intent split + packet budget)**:
```python
assert bag_of_events_intent(session) == "home-decor"
assert sequential_intent(session) == "gift"          # wrap after two planter clicks
packet = assemble(objective, persona, session, cands, rules)
assert 520 <= count_tokens(packet) <= 660            # 584; candidates 73%
assert n_slim_colourways_in_packet <= 1              # do not send ten colours of one vase
served = mmr(stock_filter(retrieved), lam=0.55, k=5) # diversity + in_stock are rules
```

**Bottom Takeaway**: *Retrieval → rank → re-rank (stock, diversity) → log. Semantic neighbours of “ceramic vase” are ten colourways; the gift is a sequence plus a constraint.*

---

## Slide 2 — MovieLens Latest Small: persona lifts two-tower; leakage inflates NDCG; MMR trades NDCG for diversity

**Headline**: *On 610 real users, +persona Δ Recall@10 = +0.144. Putting the target in the profile adds +0.018 NDCG. Popularity wins the head; genre/tag persona wins the tail.*

**Real Open-Source Dataset**:
- **Source**: MovieLens Latest Small (GroupLens, Harper & Konstan 2015) — **100,836** ratings, **610** users, **9,742** movies, **3,683** tags.
- Cached at `/workspace/pydata-hackathon/data/row18_movielens_small/` (zip: `https://files.grouplens.org/datasets/movielens/ml-latest-small.zip`).
- **Protocol (point-in-time)**: time-ordered per-user sequences; leave-one-out **last** rating as target; **99** user-unseen negatives; history and train-set item stats **exclude** the target. `tags.csv` top-40 tags + genre/year parse stand in for the talk’s offline-generated item attributes (no LLM API).

**Verified Deep-Dive Metrics** (CPU torch two-tower / GRU4Rec + LightGBM LambdaRank):

| Method | Recall@10 | NDCG@10 | MRR | Notes |
|---|---:|---:|---:|---|
| Popularity | 0.620 | 0.361 | 0.298 | Last-item LOO is a blockbuster contest |
| Bag-of-history (genres + tags) | 0.241 | 0.138 | 0.131 | Weak overall; **tail R@10 = 0.177** vs pop **0.061** |
| LightGBM (hand-built proxies) | **0.623** | **0.369** | 0.308 | Era-1 GBDT; pop + genre + last-item match |
| Two-tower + persona | 0.603 | 0.367 | **0.309** | User/item embeddings, score = dot + item bias |
| GRU4Rec (last-20 events) | 0.554 | 0.319 | 0.265 | ML-small “sessions” are rating dumps (median last burst = 28 titles) |

- **Ablation (talk: base → +persona → +session)**: ID two-tower **R@10 = 0.459** → +persona (genres + `tags.csv`) **0.603** → GRU last-20 **0.554**. Long-term persona is the lift that sticks on this split.
- **Leakage**: bag NDCG@10 **0.123** (history < target) → **0.141** when the target’s genres are mixed into the profile (**+0.018**). Popularity with test counts included: R@10 **0.620 → 0.631**.
- **MMR** on GRU’s 100-candidate lists: λ = 1.0 → NDCG@10 **0.319**, ILD **0.828**; λ = 0.2 → NDCG@10 **0.286**, ILD **0.917**. Diversity is a re-rank rule, paid for in NDCG.
- **Head vs tail** (held-out item above/below 90th pct train popularity, n = 379 / 231): popularity R@10 **0.960 / 0.061**; LightGBM **0.887 / 0.190**. Hybrid production: numeric popularity for the head, persona/tags for the tail, sequences when the journey is real, stock as an explicit rule.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch2/row_18_ai_personalization/artifacts/row18_ai_personalization.png` (4-panel: A. sampled Recall@10 / NDCG@10 / MRR, B. context ablation, C. MMR λ trade-off, D. point-in-time vs leaky joins).

**Bottom Takeaway**: *Engineer the fresh numeric signals, learn the sequence, generate sparse labels offline (`tags.csv` here), keep hard constraints as rules, and evaluate with Recall / NDCG / MRR plus an ablation — ten identical vases can look like a ranking win.*
