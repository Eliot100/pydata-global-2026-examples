# Slide Plan — Row 7: Counting What You Can't Keep — LLM Telemetry Sketches

- **Source Talk**: Vijay Erramilli — *Counting What You Can't Keep - LLM Telemetry* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=sX1cIsPqKac
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_07_llm_telemetry_sketches/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_07_llm_telemetry_sketches/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_07_llm_telemetry_sketches/artifacts/row07_llm_telemetry_sketches.png`
- **GPU Needed**: No (CPU verified, exit code 0)

---

## Slide 1 — Privacy-First Streaming Sketches for High-Cardinality LLM Traces

**Headline**: *Stop blowing up Prometheus or leaking raw emails in notebooks: HMAC-hash identities and merge fixed-KB sketches.*

**Core Idea (Level 1 Toy Takeaways — 3 Days, 750 Users, 1,854 Sessions, 27,771 Agent Runs)**:
- **Keyed Hashing First**: Hash `user_id` / `session_id` with **HMAC-SHA256** before data ever enters a notebook.
- **HyperLogLog++ (`p = 14`, ~16 KB fixed)**: Per-day sketches merge without double-counting returning users — **0.55%** error on users (`754.1` vs `750`), **0.36%** on sessions, **0.49%** on runs.
- **Weighted Frequent-Items (Misra-Gries)**: Fixed `k` counters track heavy token burners; ALWAYS report **[lower, upper] intervals** (`[est, est + offset]`), never bare point estimates.
- **Missing-Usage Guard**: Treat missing LLM gateway `usage` as `NaN`, never silent `0`.

**Short Code Snippet (Weighted Misra-Gries with Guaranteed Interval Bounds)**:
```python
class WeightedMG:
    def add(self, item: str, w: float) -> None:
        if item in self.c:       self.c[item] += w
        elif len(self.c) < self.k: self.c[item] = w
        else:
            m = min(w, min(self.c.values()))
            self.offset += m                      # exact cumulative decrement
            self.c = {k: v - m for k, v in self.c.items() if v > m}
            if w > m and len(self.c) < self.k: self.c[item] = w - m

    def bounds(self, item: str) -> tuple[float, float]:
        est = self.c.get(item, 0.0)
        return est, est + self.offset             # guaranteed: lower <= exact <= upper
```

**Bottom Takeaway**: *Mergeable sketches keep memory constant at ~50 KB even as agent sub-runs explode to millions.*

---

## Slide 2 — Deep Dive: 2,000 Real `OpenAssistant/oasst1` Multi-Turn LLM Traces

**Headline**: *0.12% distinct-user error across 69 merged days, 100% heavy-hitter interval coverage, and flat sketch memory.*

**Real Open-Source Dataset**:
- **Source**: `OpenAssistant/oasst1` (`train` split, **2,000 real LLM conversation messages** across **69 days**, real `user_id`, `message_tree_id`, `message_id`, and text token counts), fetched via HuggingFace Datasets Server API (`https://datasets-server.huggingface.co/rows?dataset=OpenAssistant/oasst1&config=default&split=train&offset=0&length=100`), cached at `/workspace/pydata-hackathon/data/row07_oasst1_traces.json`.

**Verified Deep-Dive Metrics**:
- **Merged HLL++ Across 69 Days**:
  - Distinct Users: exact **1,168** vs HLL++ **1,166.6** (**0.12% relative error**)
  - Distinct Sessions: exact **234** vs HLL++ **235.7** (**0.72% relative error**)
  - Distinct Runs: exact **2,000** vs HLL++ **1,993.5** (**0.32% relative error**)
- **Heavy-Hitter Token Burners (Top-10 Users)**: **10/10 (100%)** exact-truth coverage inside `[lower, upper]` across ALL sketch sizes `k ∈ {32, 64, 128, 256}`.
- **Memory Scaling**: Exact run-ID sets grow linearly toward **~10 MB** at 100k runs; 3× HLL++ (~48 KB) + Frequent-Items `k=64` (~5 KB) stay **completely flat**.
- **Missing-Usage Trap**: Silent zero-fill on 8.0% missing gateway usage underestimates mean tokens/run by **8.0%** (`99.71` vs true `108.39`).

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_07_llm_telemetry_sketches/artifacts/row07_llm_telemetry_sketches.png` (4-panel figure: A. log-log memory scaling, B. daily + merged HLL++ vs exact, C. top-10 heavy hitters with guaranteed `[lower, upper]` intervals, D. NaN vs silent-0 mean corruption).

**Bottom Takeaway**: *Ship HMAC + HLL++ + interval-bounded Frequent-Items in your LLM gateway — never store raw user sets for telemetry.*
