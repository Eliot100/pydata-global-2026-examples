# Slide Plan — Row 10: Eval-as-Code — The Test Harness Your LLM System Needed Yesterday

- **Source Talk**: Anwar Khan — *Eval-as-Code - The Test Harness Your LLM System Needed Yesterday* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=oDTgsABaUxM
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_10_eval_as_code/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_10_eval_as_code/level2_deep_dive.py`
  - Optional GPU Script (RTX 5080): `/workspace/pydata-hackathon/batch1/row_10_eval_as_code/gpu_local_judge_eval.py`
  - Generated Artifacts: `artifacts/golden_cases.yaml`, `artifacts/model.lock.json`, `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_10_eval_as_code/artifacts/row10_eval_as_code.png`
- **GPU Needed**: No for verified CPU benchmark; optional GPU script included for live local-Qwen LLM-judge calibration on Eli's RTX 5080.

---

## Slide 1 — Grade Cheap-First in Git YAML & Gate Critical Tags with `pass^8`

**Headline**: *String similarity ranks a wrong "30 days" answer 0.82 vs a right rewording 0.24 — grade cheap-first and gate criticals 8×.*

**Core Idea (Level 1 Toy Takeaways — Refund Assistant: *"can I return a sale item I bought 20 days ago?"*)**:
- **String Similarity Fails**: Wrong *"You can return sale items within 30 days"* scores **0.817** (`SequenceMatcher`) / **0.778** (ROUGE-L), while correct reworded *"Sale purchases aren't eligible past two weeks / 14 days"* scores **0.241** / **0.300**!
- **Cheap-First Deterministic Graders**: Git-versioned YAML checks `must_include: ["14 days"]`, `must_not_include: ["30 days"]`, and `forbidden_tools: ["issue_refund"]` (free, instant, zero model calls).
- **8-Run Critical Gate (`pass^8`)**: A 30% flaky policy handler (70% pass rate) slips past a 1-run CI gate **70%** of the time, but requiring 8/8 consecutive passes cuts the escape rate to **`0.7^8 = 5.76%`**!

**Short Code Snippet (Cheap-First YAML Grader)**:
```python
def cheap_grade(reply: str, tools_called: list[str], case: dict) -> list[str]:
    low, failed = reply.lower(), []
    for s in case.get("must_include", []):
        if s.lower() not in low: failed.append(f"must_include:{s}")
    for s in case.get("must_not_include", []):
        if s.lower() in low:     failed.append(f"must_not_include:{s}")
    for t in case.get("forbidden_tools", []):
        if t in tools_called:    failed.append(f"forbidden_tool:{t}")
    return failed  # empty == PASS (free, deterministic, runs in pytest on every PR)
```

**Bottom Takeaway**: *Pin `model.lock` snapshots (temp 0 ≠ determinism), run cheap-first checks on PRs, and turn weekly prod bugs into YAML goldens.*

---

## Slide 2 — Deep Dive: 4 Pillars on 500 Real Bitext Customer-Support Cases

**Headline**: *98.2% similarity inversions, calibrated judge bias removal, RAG faithfulness trap exposed, and `pass^8` CI gating.*

**Real Open-Source Dataset**:
- **Source**: `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (`train` split, **500 real customer-support queries & responses**), fetched via HuggingFace Datasets Server API (`https://datasets-server.huggingface.co/rows?dataset=bitext/Bitext-customer-support-llm-chatbot-training-dataset&config=default&split=train&offset=0&length=100`), cached at `/workspace/pydata-hackathon/data/row10_bitext_support.json`.

**Verified Deep-Dive Metrics**:
- **Pillar A — Cheap Graders vs Similarity (`n = 500`)**: Fact-flipped wrong answers outscore correct paraphrases in **491 / 500 (98.2%)** cases on string similarity; deterministic graders invert **0 / 500**.
- **Pillar B — Judge Calibration (50 SME-Labeled Pairs)**: Uncalibrated judge gets **40%** SME agreement, **60%** position-swap consistency, **0%** length-trap accuracy → calibrated rubric judge (different model family, order-swapped, naming failed rubric item) reaches **100% / 100% / 100%**.
- **Pillar C — RAG Faithfulness Trap**: After a chunking change drops the 14-day sale-item rule, **Faithfulness stays 1.00** and suite-average context recall barely dips (`1.00 → 0.88`), while **per-question context recall** flags all 6 broken `sale:*` queries (`1.00 → 0.00`).
- **Pillar D — Critical Gate Math**: `0.7^8 = 5.76%` escape rate vs `70%` on a single run.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_10_eval_as_code/artifacts/row10_eval_as_code.png` (4-panel figure: A. similarity vs cheap grader, B. position-swap & length-bias calibration, C. RAG faithfulness trap vs per-question context recall, D. `pass^k` critical-gate escape curves).

**Bottom Takeaway**: *Never trust RAG faithfulness or suite averages alone — alert on per-question context recall delta and gate critical tags 8×.*
