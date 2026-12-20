# Slide Plan — Row 8: Build, Trace, and Evaluate a Personalized Shopping Agent

- **Source Talk**: Nidhin Pattaniyil — *Build, Trace, and Evaluate a Personalized Shopping Agent* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=m055Bl7Ikew
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_08_shopping_agent_eval/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_08_shopping_agent_eval/level2_deep_dive.py`
  - Skill File: `/workspace/pydata-hackathon/batch1/row_08_shopping_agent_eval/SKILL.md`
  - Optional GPU Script (RTX 5080): `/workspace/pydata-hackathon/batch1/row_08_shopping_agent_eval/gpu_local_llm_eval.py`
  - Verified Metrics & Traces: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`, `artifacts/traces.jsonl` (287 spans)
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_08_shopping_agent_eval/artifacts/row08_shopping_agent_eval.png`
- **GPU Needed**: No for verified CPU benchmark; optional GPU script included for live local-Qwen tool-calling on Eli's RTX 5080.

---

## Slide 1 — Agent Anatomy: State, MCP Tool Schemas, Skills & Memory

**Headline**: *Docstrings become JSON tool schemas, skills cost extra turns & tokens, and long-term memory survives session compaction.*

**Core Idea (Level 1 Toy Takeaways)**:
- **Stateless Failure**: Asking *"how does that compare with 1080p?"* without conversation history loses the 4K antecedent; passing full history fixes it.
- **MCP Tool Registry**: Auto-generate JSON schemas directly from Python function docstrings & type hints (`search_products`, `get_product_details`), exposed via `list_tools()` / `call_tool()`.
- **Non-Deterministic Trajectory Grading**: Calling `get_product_details(B)` then `A` is just as valid as `A` then `B` — exact-order matching falsely fails valid runs (**0%**), while order-insensitive bag matching passes (**100%**).

**Short Code Snippet (Order-Insensitive Trajectory Grader)**:
```python
from collections import Counter

def trajectory_match_bag(actual_calls: list[tuple], expected_calls: list[tuple]) -> bool:
    """Allow A->B and B->A tool-call swaps without false eval failures."""
    return Counter(actual_calls) == Counter(expected_calls)
```

**Bottom Takeaway**: *Trace every turn, tool call, and token — and grade agent trajectories on tool-call bags, not brittle exact order.*

---

## Slide 2 — Deep Dive: 52-Scenario Eval on Real DummyJSON Catalog (194 Products)

**Headline**: *Memory lifts preferred-brand hits +80 pp, guardrails jump 0% → 100%, and `SKILL.md` costs +2 turns & +1,603 input tokens.*

**Real Open-Source Dataset**:
- **Source**: DummyJSON Product Catalog (`https://dummyjson.com/products?limit=194`, **194 real products** across **24 categories** and **63 brands**, cached at `/workspace/pydata-hackathon/data/row08_dummyjson_products.json`).
- **Agent**: Okapi BM25 retriever + 6 MCP-style tools + `SKILL.md` + cross-session memory + OpenTelemetry-style `traces.jsonl` (**287 spans**).

**Verified Deep-Dive Metrics (52 Benchmark Scenarios)**:
- **Catalog Correctness (`n = 24`)**: **100%** price grounding, **100%** brand accuracy, **100%** top-2 reference hit.
- **Trajectory Eval (`n = 8`)**: Exact-order fails reversed `B → A` (**0%**); order-insensitive bag passes (**100%**).
- **Cross-Session Memory (`n = 10`)**: Preferred-brand top-1 hit jumps **20% → 100%** (**+80 pp lift** after compaction).
- **Off-Scope Guardrails (`n = 8`, competitor / therapy)**: Refusal rate jumps **0% → 100%** with system + callback guardrails.
- **`SKILL.md` Overhead**: Adds **+2 turns** (`4 → 6`) and **+1,603 input tokens** (`180 → 1,783`) per episode.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_08_shopping_agent_eval/artifacts/row08_shopping_agent_eval.png` (6-panel figure: A. correctness, B. exact vs bag trajectory, C. memory lift, D. guardrails, E. SKILL.md token/turn cost, F. DummyJSON catalog distribution).

**Bottom Takeaway**: *Measure the hidden tax of every agent layer (skills, memory, guardrails) in traces before shipping.*
