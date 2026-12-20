# Slide Plan — Row 37: From Loop to Harness — Reliable LLM Agents in Pure Python

- **Source Talk**: Bruno Gonçalves — *From Loop to Harness — Reliable LLM Agents in Pure Python* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=3WjmJKWnXGg
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_37_llm_agent_harness_pure_python/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_37_llm_agent_harness_pure_python/level2_deep_dive.py`
  - Shared harness: `/workspace/pydata-hackathon/batch4/row_37_llm_agent_harness_pure_python/harness.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_37_llm_agent_harness_pure_python/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_37_llm_agent_harness_pure_python/artifacts/row37_llm_agent_harness_pure_python.png`
- **GPU Needed**: No (pure Python + GeoNames TSV; LLM calls are deterministic offline stand-ins)

---

## Slide 1 — A `while True` LLM+tools loop dies four ways; typed tools and a DAG catch all four before a tool runs

**Headline**: *Markdown-fenced JSON with the wrong field name, a hallucinated `get_weather` tool, an A↔B cycle, and uncapped retries all crash or spin a naive loop. A Pydantic v2 harness returns those failures as data, then halts at budget pressure 1.0.*

**Core Idea (Level 1 toy — Tokyo / Lisbon / Nairobi on real GeoNames)**:
- GeoNames `cities15000` has **34,298** cities in **244** countries. Real lookups: Tokyo **9,733,276** (`Asia/Tokyo`), Lisbon **517,802**, Nairobi **4,397,073**.
- Four naive `while True` outcomes: (1) fenced JSON + `city_name` instead of `name` → **crash**; (2) `get_weather` → **crash** (`hallucinated_tool:get_weather`); (3) cyclic DAG A↔B → **runaway** at 12 steps; (4) timeout retries with no cap → **runaway** at 12 steps.
- Harness: `extract_json` strips fences; `LookupCityArgs.model_validate` returns error-as-data (`name` field required); DAG validator rejects unknown tools and cycles **before** any call; budget pressure **1.0** action is `halt`. Thresholds **0.5** skip-optional, **0.8** skip-LLM, **1.0** halt.
- JSON-fix path (talk: ~95%): **19 / 20 = 95%** of scripted malformed payloads recovered (parser + one retry after the Pydantic error). One garbage string stayed unrecoverable.
- `LookupCity` JSON schema properties exported to the model: `country_code`, `name`. Runtime **0.164 s**.

**Short Code Snippet (error-as-data, then retry)**:
```python
parsed, perr = extract_json(llm_text)          # strips ```json fences
model, verr = LookupCityArgs.model_validate(parsed["args"])
# verr = {'loc': ('name',), 'type': 'missing', ...}  → send back as data
text2 = lm.complete(system="Fix this tool call", user=json.dumps(verr))
ok = LookupCityArgs.model_validate(extract_json(text2)[0]["args"])
# DAG: reject unknown tools / missing deps / cycles before execute_dag()
if budget.pressure() >= 1.0:  # also 0.5 skip optional, 0.8 skip critic
    return halt_with_partial()
```

**Bottom Takeaway**: *Stop before you call anything broken. Typed tools turn parse failures into retry fuel; a DAG check kills hallucinated tools and cycles; a [0, 1] budget is the only thing that stops the loop.*

---

## Slide 2 — 30 real GeoNames tasks: harness 30/30 vs naive 10/30; 4.55× / 3.86× parallel waves; 8.89× billed-token ratio; 50.9% cheaper than all-Opus

**Headline**: *On 34,298 GeoNames cities the naive loop finishes 10/30 tasks (14 crashes, 6 runaway, 3/3 hallucinated-tool escapes). The same 30 tasks through the harness finish 30/30, recover 8/8 malformed JSON plans, and replan 3 missing cities, with ThreadPoolExecutor speedups of 4.55× / 3.86×.*

**Real Open-Source Dataset**:
- [GeoNames cities15000](https://download.geonames.org/export/dump/cities15000.zip) (CC BY 4.0), cached at `/workspace/pydata-hackathon/data/row37_geonames/cities15000.txt`.
- **34,298** cities with population ≥ 15,000, **244** countries, **356** IANA timezones, total population **4,081,885,598**. Largest city: Shanghai **24,874,500**.
- Grounded facts used as tools: Tokyo **9,733,276** vs New York City **8,804,190**; London (GB) **8,961,989**; Sydney **5,638,830**; haversine Tokyo–Sydney **7,826.5 km**; UTC offsets at 2026-06-15 12:00Z — Tokyo **+9.0**, Nairobi **+3.0**, London BST **+1.0**. Japan: **1,300** GeoNames cities, total pop **141,330,654**. India **3,788** cities / **365,084,853**; US **3,413** / **217,282,396**; Brazil **2,379** cities.
- Tools are Pydantic v2 models (`LookupCity`, `GetTimezoneOffset`, `ComputeDistanceKm`, `CountryCityStats`, `FormatReport`) with JSON schema export, `model_validate` before every call, DAG waves on `ThreadPoolExecutor`, 3-tier memory, and a single `LM.complete` wrapper for the waterfall.

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`):

| | Naive `while True` | Pure-Python harness |
|---|---|---|
| Completed / 30 | **10 (33.3%)** | **30 (100%)** |
| Uncaught crashes | **14** | **0** |
| Runaway (cycle / timeout) | **6** | **0** |
| Hallucinated-tool escapes | **3 / 3** | **0 / 3** |
| Malformed JSON recovered | 0 / 8 | **8 / 8 (100%)** |
| Missing-city replan | 0 (crash) | **3 / 3** |

- **Parallel waves** (real 8.00–14.99 ms simulated I/O, GIL released): 1-wave, 6 lookups **68.6 ms → 15.1 ms (4.55×)**; multi-wave, 10 tools in 2 waves of 4 then 6 **120.4 ms → 31.2 ms (3.86×)**.
- **3-tier memory** vs unbounded history over a 30-task session: last-call prompt **15,272** tok unbounded vs **985** tok 3-tier; cumulative billed **249,874** vs **28,097** (**8.89×**). Semantic cache **24 / 98 = 24.5%** hit on repeated city/country lookups (71 cached facts, 30 episodic summaries).
- **Budget pressure** on the Tokyo–Lisbon–Nairobi DAG: p=0.0 full (7 tools, 3 LLM); p=0.5 skip optional `CountryCityStats` (6 tools, 3 LLM, critic still runs); p=0.8 skip critic (6 tools, 1 planner LLM, asserts kept); p=1.0 halt (0 tools, 0 LLM, outcome `halt`).
- **Tiered cost** (scripted tokens × list prices Opus USD 15/75, Sonnet 3/15, Haiku 0.25/1.25 per MTok): all-Opus **USD 1.7570** vs Opus planner **0.7520** + Haiku worker **0.0083** + Sonnet critic **0.1017** = **USD 0.8620** (**50.9%** saved).
- Waterfall of one report from the `LM.complete` wrapper: plan **0.044 ms**, tools **85.6 ms**, deterministic assert **0.016 ms**, critic **0.019 ms** (11 spans). Runtime **1.054 s**.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_37_llm_agent_harness_pure_python/artifacts/row37_llm_agent_harness_pure_python.png` (4-panel: A. naive vs harness completion by fault class; B. unbounded quadratic vs 3-tier linear prompt tokens + semantic cache; C. sequential vs ThreadPoolExecutor waves and the LM.complete waterfall; D. budget pressure 0.5 / 0.8 / 1.0 and Opus/Haiku/Sonnet cost).

**What is real vs simulated / not reproduced**:
- Real: GeoNames `cities15000` index and every population, timezone, country aggregate, and haversine; Pydantic v2 schemas + `model_validate`; DAG cycle/unknown-tool/missing-dep rejection; `ThreadPoolExecutor` wave timings; 3-tier memory retrieval; budget controller; `zoneinfo` UTC offsets at a fixed 2026-06-15 snapshot.
- Simulated: planner / worker / critic **LLM strings** (deterministic adapters injecting fences, wrong fields, `web_search`, cycles, timeouts); **8–15 ms** tool I/O sleep so parallel speedups are measurable; USD cost from `len(text)//4` tokens at public Anthropic-like list prices; unbounded-history token series reconstructed from stored tool traces.
- Missing-info cities are **Xyzzyville / Rlyeh-on-Sea / Gondolin**. Atlantis (ZA, **82,736**), Shangri-La (CN, **186,400**), and El Dorado (US, **18,386**) are real GeoNames rows.
- Not reproduced: live Opus / Haiku / Sonnet API calls; the speaker’s GitHub notebooks against a live client; the travel-booking agent; evals from the Substack follow-up; human-in-the-loop async mentioned in Q&A.

**Bottom Takeaway**: *The product is the harness around the loop. On 34,298 real cities, Pydantic tools, a validated DAG, bounded 3-tier memory, and a [0, 1] budget turn four failure modes into a 30/30 geography agent that degrades cleanly.*
