# Slide Plan — Row 17: How Your Docs Are Already Your API

- **Source Talk**: Rich Iannone — *How Your Docs Are Already Your API* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=_X5dQfEuhPI
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch2/row_17_docs_as_api/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch2/row_17_docs_as_api/level2_deep_dive.py`
  - Verified metrics: `/workspace/pydata-hackathon/batch2/row_17_docs_as_api/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch2/row_17_docs_as_api/artifacts/row17_docs_as_api.png`
- **GPU Needed**: No. No LLM API keys on this box. The coding agent is a **deterministic offline simulator** grounded in the real pointblank 1.5.0 API (live introspect of classes, methods, signatures, docstrings + bundled `api-docs.txt` + MCP tool descriptions). Talk-reported Claude Code (Haiku 4.5 / Opus 5) numbers are **cited**, not reproduced.
- **Combined runtime**: ~4 s (level1 ~1.3 s + level2 ~2.3 s), well under 90 s.

---

## Slide 1 — HTML-only agents invent APIs; `na_pass` never raises

**Headline**: *Your docs are already your API. HTML makes agents scrape menus; `llms.txt` + `.md` twins + `SKILL.md` let them look the answer up.*

**Core Idea (Level 1 Toy — five Pointblank 1.5.0 footguns, two builds of the same site)**:

1. **Who reads the docs first is an agent.** It scrapes rendered HTML, burns tokens on nav/CSS/JS, then guesses. Invented classes (`RangeValidator`) and parameters (`allow_na=`, `values=`, `regex=`) raise and cost an error-fix round trip. **Some misses never raise**: `col_vals_between(..., na_pass=False)` by default fails nulls; the call returns, `all_passed()` is just `False`.
2. **Two builds of one toy Great Docs-style site.** *Before*: HTML only. *After*: HTML + `llms.txt` + per-page `.md` twins + `SKILL.md` with a decision table and YAML gotchas (starter skill generated from docstrings, then the talk’s middle path). Agents already request `/llms.txt` (404 in the before arm).
3. **Verified sizes (this run, real docstrings).** `col_vals_between.md` **14.9 KB** vs HTML **59 KB** (talk production: ~15 KB vs ~200 KB). Homepage markdown **293 tokens** vs HTML **11k** (talk production homepage: ~2k vs ~300k). Skill name + description **181 tokens** (talk ~200).
4. **Simulated Haiku × 5 tasks, 1 rep.** HTML-only: **2/5** correct, **1 silent** `na_pass` miss, invented `RangeValidator` / `allow_na` / `values=` / `regex=`. After arm: **5/5**, **0** inventions, fetches **11.4 → 3.0**. Opus analogue: **5/5 both arms**, tokens **23.0k → 3.8k**.

**Short Code Snippet (the silent footgun + the skill lookup)**:

```python
# Gold (pointblank 1.5.0). Default na_pass=False fails the null; this does not raise.
pb.Validate(df).col_vals_between("score", left=0, right=100, na_pass=True).interrogate()

# SKILL.md decision table (after arm). YAML workflows route here too:
# | Range check; nulls must pass | col_vals_between(..., na_pass=True) |
# | YAML workflow                | yaml_interrogate(yaml, set_tbl=df)  |  # not Validate.from_yaml
```

**Bottom Takeaway**: *Progressive disclosure: skill name+description (~200 tokens) → skill body → one `page.md`. HTML has no small way in. Write the gotcha down, or the agent will fail nulls and never know.*

---

## Slide 2 — 60-run deep dive on the real pointblank 1.5.0 docstring corpus

**Headline**: *Same 60-run design as the talk (2 × 5 × 3 × 2). Correctness holds; fetches and tokens fall. Opus analogue opened a skill in 10/15 after runs.*

**Real Open-Source Corpus**:
- **Library**: pointblank **1.5.0** on PyPI (`https://pypi.org/project/pointblank/`, GitHub `https://github.com/posit-dev/pointblank`), installed at `/workspace/pydata-hackathon/.venv/lib/python3.12/site-packages/pointblank`.
- **Extracted**: **505** live objects (signatures + docstrings), **19** MCP tools (`pointblank.mcp` — tool descriptions are docs too), plus bundled `data/api-docs.txt` (**1.51 MB**). Cached at `/workspace/pydata-hackathon/data/row17_pointblank_docs.json`.
- **Site (after arm)**: `llms-full.txt` **3.50 MB / 876k tokens** (talk production: ~3 MB / ~850k — retrieval, not a single-task load). great-docs **0.18.0** is installed; this run generates `llms.txt` / `.md` / `SKILL.md` deterministically from those docstrings (offline analogue of the Great Docs pipeline). Sphinx and MkDocs have `llms.txt` plugins if you are not on Great Docs.

**Verified Deep-Dive Metrics** (`artifacts/level2_metrics.json`) — **simulated agent**, 60 runs:

| Cell (15 runs) | Correct | Mean fetches | Mean tokens | Silent | Skill opened |
|----------------|---------|--------------|-------------|--------|--------------|
| Haiku before   | 6/15    | 11.3         | 9,515       | 3      | 0            |
| Haiku after    | 15/15   | 2.7          | 3,930       | 0      | 11           |
| Opus before    | 15/15   | 16.2         | 22,995      | 0      | 0            |
| Opus after     | 15/15   | 3.5          | 6,174       | 0      | **10/15**    |

- **Fetch drop**: Haiku **−76%**, Opus **−78%**. Talk live Claude Code: Haiku **−62%**, Opus **−96%**.
- **Token drop**: Haiku **−59%**, Opus **−73%**. Talk live: **30–40%** less tokens/cost.
- **Opus wall-time analogue** (fetch-ms in the simulator): **−97%**. Talk live wall clock: **~20% faster**. Prompts never mention skills; Opus still requests `/llms.txt` (404 in before).
- Invented names in the HTML-only arm: `RangeValidator`, `allow_na`, `omit_na_pass`, `values=`, `regex=`. After arm: **zero** invented APIs. The silent miss is always the null-through-range check.

**Talk live (cited, not this box)**: Opus **15/15** both arms; correctness barely moved; after-arm cost/tokens **−30–40%**; Opus fetches **−96%**, Haiku **−62%**; Opus ~20% faster; Opus opened a skill in **10/15** after runs.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch2/row_17_docs_as_api/artifacts/row17_docs_as_api.png` (4-panel: A. correctness, B. tokens, C. fetches, D. invented APIs + silent misses + round trips).

**Bottom Takeaway**: *Ship `llms.txt` at the site root, a markdown twin of every page, and a `SKILL.md` with a decision table and YAML gotchas. Correctness stays; the agent stops inventing your API.*
