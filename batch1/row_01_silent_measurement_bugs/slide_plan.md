# Slide Plan — Row 1: Silent Measurement Bugs in LLM Eval & Telemetry

- **Source Talk**: Arthi Arumugam — *The numbers were wrong and nothing crashed* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=mWRg-XWbh_Q
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_01_silent_measurement_bugs/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_01_silent_measurement_bugs/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch1/row_01_silent_measurement_bugs/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_01_silent_measurement_bugs/artifacts/row01_silent_bugs_analysis.png`
- **GPU Needed**: No (CPU verified, exit code 0)

---

## Slide 1 — Four Silent Bugs That Never Throw an Exception

**Headline**: *Your LLM eval & billing pipeline can be 93% wrong without raising a single error.*

**Core Idea (Level 1 Toy Takeaways)**:
1. **Gross vs. Net Token Accounting**: OpenAI/Gemini `prompt_tokens` includes cached tokens (gross); Anthropic/Bedrock `input_tokens` excludes `cache_read_input_tokens` (net). Naive `input + output` reports **150** instead of **2,150** billed tokens (**−2,000 undercount**).
2. **Silent-Zero Metric Fallthrough**: Passing a `float` where a scorer expects a `dict` silently returns its initializer `0.0` (hiding a real **0.333** apologize rate). Fix: return `NaN` or raise.
3. **Truncated Chain-of-Thought (MNAR)**: Missing `</think>` tags cluster on the hardest prompts; scoring the last bold token inflates toy accuracy from **0.333 → 0.667**. Fix: score `0.0` and keep in denominator.
4. **Function-Calling Patch Tradeoff (BFCL)**: Ignoring optional parameters wipes out false negatives (**2 → 0**), but silently flips false positives (**0 → 2**). Always fill declared defaults and check the full confusion matrix.

**Short Code Snippet (Invariant Check)**:
```python
def billed_total(fresh: int, cache_read: int, output: int) -> int:
    """Invariant across OpenAI/Gemini (gross) and Anthropic/Bedrock (net)."""
    return fresh + cache_read + output

# OpenAI gross: prompt_tokens=2050 (includes 2000 cached), completion=100
oa = {"prompt_tokens": 2050, "cached_tokens": 2000, "completion_tokens": 100}
# Anthropic/Bedrock net: input_tokens=50 (fresh only), cache_read=2000, output=100
an = {"input_tokens": 50, "cache_read_input_tokens": 2000, "output_tokens": 100}

assert billed_total(oa["prompt_tokens"] - oa["cached_tokens"],
                    oa["cached_tokens"], oa["completion_tokens"]) == 2150
assert billed_total(an["input_tokens"], an["cache_read_input_tokens"],
                    an["output_tokens"]) == 2150  # naive input+output gives 150!
```

**Bottom Takeaway**: *In LLM systems, `0` is a claim, not a missing value — enforce invariants in code.*

---

## Slide 2 — Deep Dive on Real GSM8K Data + Five Lab Controls

**Headline**: *Replaying 300 real `openai/gsm8k` test prompts exposes every silent failure mode — and 5 cheap controls catch them.*

**Real Open-Source Dataset**:
- **Source**: `openai/gsm8k` (`main`, `test` split, `n = 300` rows) fetched via HuggingFace Datasets Server API (`https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k&config=main&split=test&offset=0&length=100`), cached at `/workspace/pydata-hackathon/data/row01_real_data.json`.

**Verified Deep-Dive Metrics**:
- **Token Undercount @ 90% Cache Hit Rate**: Naive Anthropic/Bedrock misses **1,833 tokens/call** (true mean **2,127.6** vs naive **294.3** tok/call).
- **Loop-Guard Replay Savings**: Stopping stuck traces cuts output tokens by **18,744** (**40,637 → 21,893** across **46** looped traces).
- **Truncated CoT (MNAR)**: **102 / 300** traces truncated (42.4% on long vs 25.5% on short problems); naive scoring inflates accuracy from **0.520 → 0.860**.
- **BFCL Optional-Param Patch**: Ignoring optional params drops FN **55 → 0**, but explodes FP **0 → 49** (precision crashes **1.00 → 0.63**).
- **5/5 Lab Controls Passed**:
  1. Known-answer invoice (`150` naive vs `2,150` billed)
  2. Shuffled gold labels at chance (`0.003` vs chance `0.012`, `p = 0.282`, 200 permutations)
  3. Denominator invariant (`n == scored == denom == 300`)
  4. Sister-plugin parity (Anthropic vs Bedrock `max|Δ| = 0`)
  5. Real-data replay (`openai/gsm8k`, `n = 300`)

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_01_silent_measurement_bugs/artifacts/row01_silent_bugs_analysis.png` (6-panel figure: A. token undercount vs cache hit rate, B. undercount + loop-guard savings, C. shuffled-gold permutation null, D–E. BFCL confusion matrices before/after, F. 5 lab controls checklist).

**Bottom Takeaway**: *Before trusting any LLM benchmark or cost dashboard, run 5 unit-level controls: invoice pin, label shuffle, denominator lock, sister-plugin diff, and confusion-matrix patch audit.*
