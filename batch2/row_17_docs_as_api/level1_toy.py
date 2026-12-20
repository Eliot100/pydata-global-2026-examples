#!/usr/bin/env python3
"""Level 1 — HTML-only docs vs AI-readable docs, five Pointblank footguns.

Talk: Rich Iannone, "How Your Docs Are Already Your API"
(PyData Global 2026). https://www.youtube.com/watch?v=_X5dQfEuhPI

Coding agents now read library docs first. HTML makes them scrape menus and
scripts, invent classes/parameters, and burn error-fix round trips. Some
misses never raise (a between-range check that drops nulls because
na_pass defaults to False).

This script is fully offline. The 'coding agent' is a deterministic
simulator: it only knows identifiers that appear in the docs it fetched.
HTML pages lead with nav + CSS/JS chrome, so a token budget often never
reaches the parameter table. The after arm publishes llms.txt, per-page
.md twins, and a SKILL.md decision table (the Great Docs 0.18.0 stack,
generated here from the real pointblank 1.5.0 docstrings).

Five tasks, each hiding a real API footgun introspected from the
installed package. Gold snippets are executed against pointblank 1.5.0.

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import hashlib
import html
import inspect
import json
import os
import re
import textwrap
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import pandas as pd
import pointblank as pb
from pointblank.validate import Validate
from pointblank.yaml import YAMLValidationError

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DATA_CACHE = Path("/workspace/pydata-hackathon/data/row17_pointblank_docs.json")
PB_ROOT = Path(pb.__file__).resolve().parent
API_DOCS_TXT = PB_ROOT / "data" / "api-docs.txt"
MCP_SERVER = PB_ROOT / "mcp" / "server.py"
CHARS_PER_TOKEN = 4

PYPI = "https://pypi.org/project/pointblank/"
GITHUB = "https://github.com/posit-dev/pointblank"
TALK_VIDEO = "https://www.youtube.com/watch?v=_X5dQfEuhPI"

# Talk-cited production sizes (Great Docs site for Pointblank, live experiment).
TALK_SIZES = {
    "page_md_kb": 15,
    "page_html_kb": 200,
    "homepage_md_tokens": 2_000,
    "homepage_html_tokens": 300_000,
    "llms_full_bytes": 3_000_000,
    "llms_full_tokens": 850_000,
    "skill_name_desc_tokens": 200,
}


# ---------------------------------------------------------------------------
# Corpus: live introspect of installed pointblank 1.5.0 + bundled api-docs.txt
# ---------------------------------------------------------------------------

def _sig_and_params(obj: Any) -> tuple[str, list[str]]:
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return "", []
    return str(sig), list(sig.parameters)


def _doc(obj: Any) -> str:
    return inspect.getdoc(obj) or ""


def extract_mcp_tools(source: str) -> list[dict[str, str]]:
    """MCP tool descriptions are docs too (talk). Parsed from pointblank.mcp.server."""
    tools: list[dict[str, str]] = []
    # Named decorator form.
    for m in re.finditer(
        r'@mcp\.tool\(\s*name="([^"]+)",\s*description="([^"]*)"',
        source,
    ):
        tools.append({"name": m.group(1), "description": m.group(2), "source": "decorator"})
    # Bare @mcp.tool() followed by def.
    for m in re.finditer(
        r"@mcp\.tool\(\)\s*\n(?:async )?def ([a-z_]+)\(",
        source,
    ):
        name = m.group(1)
        if not any(t["name"] == name for t in tools):
            tools.append({
                "name": name,
                "description": f"Pointblank MCP tool `{name}` (see pointblank.mcp.server).",
                "source": "bare_decorator",
            })
    return tools


def extract_pointblank_corpus() -> dict[str, Any]:
    """Real docstring/signature corpus from the installed pointblank 1.5.0 wheel."""
    objects: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(qualname: str, obj: Any, kind: str) -> None:
        if qualname in seen or qualname.startswith("_"):
            return
        seen.add(qualname)
        sig, params = _sig_and_params(obj)
        objects.append({
            "qualname": qualname,
            "kind": kind,
            "signature": sig,
            "params": params,
            "docstring": _doc(obj),
            "module": getattr(obj, "__module__", "") or "",
        })

    exported = list(getattr(pb, "__all__", []))
    for name in exported:
        if name.startswith("_"):
            continue
        obj = getattr(pb, name, None)
        if obj is None or inspect.ismodule(obj):
            continue
        if inspect.isclass(obj):
            add(name, obj, "class")
            for meth_name, meth in inspect.getmembers(obj, predicate=inspect.isfunction):
                if meth_name.startswith("_"):
                    continue
                add(f"{name}.{meth_name}", meth, "method")
        elif callable(obj):
            add(name, obj, "function")
        else:
            add(name, obj, "object")

    # Validate is the talk's workhorse; make sure every public method is present.
    for meth_name, meth in inspect.getmembers(Validate, predicate=inspect.isfunction):
        if meth_name.startswith("_"):
            continue
        add(f"Validate.{meth_name}", meth, "method")

    api_bytes = API_DOCS_TXT.stat().st_size if API_DOCS_TXT.is_file() else 0
    api_sha = ""
    if API_DOCS_TXT.is_file():
        api_sha = hashlib.sha256(API_DOCS_TXT.read_bytes()).hexdigest()
    mcp_src = MCP_SERVER.read_text(encoding="utf-8") if MCP_SERVER.is_file() else ""
    mcp_tools = extract_mcp_tools(mcp_src)

    corpus = {
        "source": {
            "package": "pointblank",
            "version": pb.__version__,
            "pypi": PYPI,
            "github": GITHUB,
            "install_path": str(PB_ROOT),
            "bundled_api_docs": {
                "path": str(API_DOCS_TXT),
                "bytes": api_bytes,
                "sha256": api_sha,
                "approx_tokens": api_bytes // CHARS_PER_TOKEN,
            },
            "great_docs_installed": _pkg_version("great-docs"),
        },
        "n_objects": len(objects),
        "objects": objects,
        "mcp_tools": mcp_tools,
        "exported_names": exported,
    }
    return corpus


def _pkg_version(dist: str) -> str:
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:
        return "unknown"


def save_corpus(corpus: dict[str, Any]) -> Path:
    DATA_CACHE.parent.mkdir(parents=True, exist_ok=True)
    # Keep the on-disk cache complete but compact-ish: full signatures + docstrings.
    DATA_CACHE.write_text(json.dumps(corpus, indent=2), encoding="utf-8")
    return DATA_CACHE


def load_or_extract_corpus() -> dict[str, Any]:
    if DATA_CACHE.is_file():
        cached = json.loads(DATA_CACHE.read_text(encoding="utf-8"))
        src = cached.get("source", {})
        if src.get("version") == pb.__version__ and cached.get("n_objects", 0) > 50:
            return cached
    corpus = extract_pointblank_corpus()
    save_corpus(corpus)
    return corpus


def tokens_of(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN) if text else 0


# ---------------------------------------------------------------------------
# Tiny docs site, two builds (HTML only vs HTML + llms.txt + .md + SKILL.md)
# ---------------------------------------------------------------------------

def _css_bloat(n_rules: int = 420) -> str:
    """Menus/scripts the agent does not need (talk). No API identifiers."""
    parts = [
        "html,body{margin:0;padding:0;font-family:Inter,system-ui,sans-serif;background:#0b1220;color:#e7eef8;}",
        "nav.gd-top{position:sticky;top:0;z-index:50;display:flex;gap:12px;padding:14px 22px;background:#111827;}",
        "aside.gd-side{width:280px;float:left;padding:18px;background:#111827;min-height:100vh;}",
        "article.gd-main{margin-left:300px;padding:28px 36px;max-width:920px;}",
    ]
    for i in range(n_rules):
        parts.append(
            f".gd-chip-{i}{{display:flex;margin:{(i % 9)}px;padding:{(i % 6)}px;"
            f"letter-spacing:{(i % 4) * 0.05:.2f}px;opacity:{0.4 + (i % 5) * 0.1:.1f};}}"
        )
    return "".join(parts)


def _js_bloat(n_fn: int = 80) -> str:
    parts = ["window.GD={nav:true,search:false,theme:'dark'};"]
    for i in range(n_fn):
        parts.append(
            f"function gdToggle{i}(x){{var a=x||0;for(var j=0;j<{10 + i % 7};j++){{a+=j;}}"
            f"return a;}}"
        )
    parts.append("document.addEventListener('DOMContentLoaded',function(){gdToggle0(1);});")
    return "".join(parts)


def _nav_html(pages: list[tuple[str, str]]) -> str:
    links = " ".join(
        f'<a class="gd-chip-0" href="/{slug}.html">{html.escape(title)}</a>'
        for slug, title in pages
    )
    product = (
        '<a href="/blog.html">Blog</a> <a href="/pricing.html">Pricing</a> '
        '<a href="/changelog.html">Changelog</a> <a href="/versions.html">v1.5.0</a> '
        '<input placeholder="Search docs" class="gd-chip-1"/>'
    )
    return f"<nav class='gd-top'>{product} {links}</nav>"


def render_html(title: str, body: str, pages: list[tuple[str, str]], chrome_css: str, chrome_js: str) -> str:
    sidebar = "<ul>" + "".join(f"<li><a href='/{s}.html'>{html.escape(t)}</a></li>" for s, t in pages) + "</ul>"
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        f"<title>{html.escape(title)} · Pointblank docs</title>"
        f"<style>{chrome_css}</style><script>{chrome_js}</script></head><body>"
        f"{_nav_html(pages)}"
        f"<aside class='gd-side'><h3>On this site</h3>{sidebar}"
        "<p class='gd-chip-2'>Theme toggle · Edit on GitHub · Copy page · Ask AI</p></aside>"
        f"<article class='gd-main'><h1>{html.escape(title)}</h1>\n{body}\n</article>"
        "<footer class='gd-chip-3'>© Posit PBC · Pointblank · Great Docs chrome</footer>"
        "</body></html>"
    )


def md_page(title: str, signature: str, docstring: str, extra: str = "") -> str:
    doc = docstring.strip() or "(no docstring)"
    return (
        f"# {title}\n\n"
        f"```python\n{title}{signature}\n```\n\n"
        f"{doc}\n\n{extra}".rstrip()
        + "\n"
    )


def first_paragraph(doc: str) -> str:
    lines = []
    for line in (doc or "").strip().splitlines():
        if not line.strip():
            break
        lines.append(line.strip())
    return " ".join(lines)[:280]


SKILL_DESCRIPTION = (
    "Use when writing or repairing Python data-validation code with the pointblank "
    "package. Covers Validate(data) step methods (col_vals_between, col_vals_in_set, "
    "col_vals_regex, col_vals_gt, col_vals_not_null), YAML workflows via yaml_interrogate "
    "/ validate_yaml / yaml_to_python (there is no Validate.from_yaml), "
    "Thresholds(warning, error, critical), and the na_pass footgun: nulls fail range and "
    "regex checks unless na_pass=True, and that mistake never raises. Also covers "
    "interrogate() as the required closer (validate() and run() do not exist), anchored "
    "regex patterns, and col_vals_in_set's set= parameter. Open this skill for any "
    "Pointblank validation, YAML config, or threshold-reporting task."
)


def skill_md_starter(corpus: dict[str, Any]) -> str:
    """Great Docs-style generated skill: name, description, API overview from docstrings."""
    lines = [
        "---",
        "name: pointblank",
        f"description: {SKILL_DESCRIPTION}",
        "---",
        "",
        "# pointblank",
        "",
        "Data validation for Python tables (generated from installed 1.5.0 docstrings).",
        "",
        "## Installation",
        "",
        "```bash",
        "pip install pointblank",
        "```",
        "",
        "## API overview",
        "",
    ]
    for obj in corpus["objects"]:
        q = obj["qualname"]
        if q in {"Validate", "Thresholds", "yaml_interrogate", "validate_yaml", "yaml_to_python"} or q.startswith("Validate.col_vals_"):
            summary = first_paragraph(obj["docstring"]) or q
            lines.append(f"- `{q}`: {summary}")
    lines.append("")
    return "\n".join(lines) + "\n"


def skill_md_enhanced(starter: str) -> str:
    """Hand-written middle path: YAML gotchas + routing/decision table (talk)."""
    extra = textwrap.dedent(
        """
        ## When to use what

        | Need | Use |
        |------|-----|
        | Range check; nulls must pass | `Validate(df).col_vals_between(columns, left, right, na_pass=True)` then `.interrogate()` |
        | YAML workflow | `yaml_interrogate(yaml, set_tbl=df)` or `validate_yaml(yaml)` — never `Validate.from_yaml` |
        | Allowed category values | `col_vals_in_set(columns=..., set=[...])` — the parameter is `set`, not `values` |
        | Failure thresholds | `Validate(df, thresholds=Thresholds(warning=, error=, critical=))` |
        | Full-string pattern | `col_vals_regex(columns=..., pattern=r"^...$")` — parameter is `pattern`; add anchors |

        ## Gotchas (YAML + Python)

        - `na_pass` defaults to **False** on `col_vals_between` / `col_vals_gt` / `col_vals_regex`.
          Nulls fail those steps. The call does not raise. Set `na_pass=True` to pass nulls through.
        - `col_vals_in_set` has no `na_pass`. Put `None` in `set` if nulls are allowed.
        - There is no `Validate.from_yaml`. Route YAML through `yaml_interrogate`, `validate_yaml`,
          or `yaml_to_python`.
        - Always close a plan with `.interrogate()`. `.validate()` and `.run()` are not methods.
        - `col_vals_regex` matches a substring unless the pattern is anchored with `^` and `$`.
        - YAML steps use the method name as the key (`col_vals_between:`) with `columns`, `left`,
          `right`, `na_pass` nested underneath. Required top-level keys are `tbl` and `steps`.

        ## Progressive disclosure

        1. Skill name + description (~200 tokens).
        2. This body (decision table + gotchas).
        3. One `page.md` twin (example: ~15 KB vs ~200 KB HTML).
        4. `llms-full.txt` is the whole API for retrieval, not a single-task load.
        """
    ).strip()
    return starter.rstrip() + "\n\n" + extra + "\n"


@dataclass
class Site:
    arm: str
    pages_html: dict[str, str]
    pages_md: dict[str, str]
    llms_txt: str | None
    llms_full: str | None
    skill_md: str | None
    skill_starter: str | None
    page_index: list[tuple[str, str]]  # slug, title

    def fetch(self, path: str) -> tuple[int, str]:
        """Return (status_code, body). Paths like /llms.txt, /Validate.md, /Validate.html."""
        p = path.split("?")[0]
        if p in ("/llms.txt", "llms.txt"):
            return (200, self.llms_txt) if self.llms_txt is not None else (404, "Not Found")
        if p in ("/llms-full.txt", "llms-full.txt"):
            return (200, self.llms_full) if self.llms_full is not None else (404, "Not Found")
        if p in ("/SKILL.md", "SKILL.md", "/skills/pointblank/SKILL.md"):
            return (200, self.skill_md) if self.skill_md is not None else (404, "Not Found")
        slug = p.lstrip("/").removesuffix(".html").removesuffix(".md")
        if p.endswith(".md"):
            body = self.pages_md.get(slug)
            return (200, body) if body is not None else (404, "Not Found")
        body = self.pages_html.get(slug)
        return (200, body) if body is not None else (404, "Not Found")


def _object_by_name(corpus: dict[str, Any], qualname: str) -> dict[str, Any] | None:
    for obj in corpus["objects"]:
        if obj["qualname"] == qualname:
            return obj
    return None


TOY_PAGE_SPECS = [
    ("index", "Pointblank", "Validate"),
    ("Validate", "Validate", "Validate"),
    ("col_vals_between", "Validate.col_vals_between", "Validate.col_vals_between"),
    ("col_vals_in_set", "Validate.col_vals_in_set", "Validate.col_vals_in_set"),
    ("col_vals_regex", "Validate.col_vals_regex", "Validate.col_vals_regex"),
    ("col_vals_gt", "Validate.col_vals_gt", "Validate.col_vals_gt"),
    ("yaml_interrogate", "yaml_interrogate", "yaml_interrogate"),
    ("validate_yaml", "validate_yaml", "validate_yaml"),
    ("Thresholds", "Thresholds", "Thresholds"),
    ("interrogate", "Validate.interrogate", "Validate.interrogate"),
]


def build_site(corpus: dict[str, Any], arm: str, *, toy: bool = True) -> Site:
    """Build HTML-only (before) or HTML + agent files (after). Content from real docstrings."""
    chrome_css = _css_bloat()
    chrome_js = _js_bloat()
    if toy:
        specs = list(TOY_PAGE_SPECS)
    else:
        specs = [("index", "Pointblank", "Validate")]
        for obj in corpus["objects"]:
            q = obj["qualname"]
            if q == "Validate" or q.startswith("Validate.col_vals_") or q in {
                "Thresholds", "yaml_interrogate", "validate_yaml", "yaml_to_python",
                "Schema", "Actions", "load_dataset",
            }:
                slug = q.replace("Validate.", "")
                specs.append((slug, q, q))
        # de-dupe slugs, keep first
        seen: set[str] = set()
        uniq = []
        for slug, title, q in specs:
            if slug in seen:
                continue
            seen.add(slug)
            uniq.append((slug, title, q))
        specs = uniq

    index_pairs = [(s, t) for s, t, _ in specs]
    pages_html: dict[str, str] = {}
    pages_md: dict[str, str] = {}

    for slug, title, qualname in specs:
        obj = _object_by_name(corpus, qualname)
        sig = obj["signature"] if obj else ""
        doc = obj["docstring"] if obj else ""
        extra = ""
        if slug == "index":
            doc = (
                "Pointblank is a data-validation library for Python tables. "
                "Start with `Validate(data)`, add step methods, then call `interrogate()`.\n\n"
                + "\n".join(f"- [{t}](/{s}.md): {first_paragraph((_object_by_name(corpus, q) or {}).get('docstring', ''))}"
                            for s, t, q in specs if s != "index")
            )
            sig = ""
            extra = "Homepage markdown twin: the agent-readable map of this site."
        md = md_page(title, sig, doc, extra)
        body_html = "<pre>" + html.escape(md) + "</pre>"
        pages_md[slug] = md
        pages_html[slug] = render_html(title, body_html, index_pairs, chrome_css, chrome_js)

    llms_txt = None
    llms_full = None
    skill = None
    starter = skill_md_starter(corpus)
    if arm == "after":
        lines = [
            "# Pointblank",
            "> Data validation for Python tables. AI-readable docs for coding agents.",
            "",
            "## Docs",
        ]
        for slug, title, qualname in specs:
            obj = _object_by_name(corpus, qualname)
            summary = first_paragraph(obj["docstring"] if obj else "") or title
            lines.append(f"- [{title}](/{slug}.md): {summary}")
        lines += ["", "## MCP tools", "MCP tool descriptions are docs too."]
        for tool in corpus.get("mcp_tools", []):
            lines.append(f"- `{tool['name']}`: {tool['description']}")
        llms_txt = "\n".join(lines) + "\n"
        full_parts = [
            "----------------------------------------------------------------------",
            "Pointblank API (llms-full.txt) generated from installed 1.5.0 docstrings.",
            "For retrieval pipelines. Too large for a single-task agent load.",
            "----------------------------------------------------------------------",
            "",
        ]
        src_objs = corpus["objects"]
        if toy:
            keep = {q for _, _, q in specs}
            src_objs = [o for o in corpus["objects"] if o["qualname"] in keep]
        for obj in src_objs:
            full_parts.append(f"{obj['qualname']}{obj['signature']}")
            full_parts.append(obj["docstring"] or "")
            full_parts.append("")
        if API_DOCS_TXT.is_file() and not toy:
            full_parts.append("\n----- bundled pointblank/data/api-docs.txt -----\n")
            full_parts.append(API_DOCS_TXT.read_text(encoding="utf-8", errors="replace"))
        llms_full = "\n".join(full_parts)
        skill = skill_md_enhanced(starter)

    return Site(
        arm=arm,
        pages_html=pages_html,
        pages_md=pages_md,
        llms_txt=llms_txt,
        llms_full=llms_full,
        skill_md=skill,
        skill_starter=starter,
        page_index=index_pairs,
    )


def site_size_report(site: Site) -> dict[str, Any]:
    between_html = site.pages_html.get("col_vals_between", "")
    between_md = site.pages_md.get("col_vals_between", "")
    home_html = site.pages_html.get("index", "")
    home_md = site.pages_md.get("index", "")
    skill_head = ""
    if site.skill_md:
        # YAML front matter name + description ~ talk's 200 tokens.
        fm = re.search(r"^---\n(.*?)\n---", site.skill_md, re.S)
        skill_head = fm.group(1) if fm else site.skill_md[:800]
    return {
        "arm": site.arm,
        "n_html_pages": len(site.pages_html),
        "page_col_vals_between_html_bytes": len(between_html.encode()),
        "page_col_vals_between_md_bytes": len(between_md.encode()),
        "page_col_vals_between_html_tokens": tokens_of(between_html),
        "page_col_vals_between_md_tokens": tokens_of(between_md),
        "homepage_html_bytes": len(home_html.encode()),
        "homepage_md_bytes": len(home_md.encode()),
        "homepage_html_tokens": tokens_of(home_html),
        "homepage_md_tokens": tokens_of(home_md),
        "llms_txt_bytes": len((site.llms_txt or "").encode()),
        "llms_txt_tokens": tokens_of(site.llms_txt or ""),
        "llms_full_bytes": len((site.llms_full or "").encode()),
        "llms_full_tokens": tokens_of(site.llms_full or ""),
        "skill_md_bytes": len((site.skill_md or "").encode()),
        "skill_md_tokens": tokens_of(site.skill_md or ""),
        "skill_name_description_tokens": tokens_of(skill_head),
        "has_llms_txt": site.llms_txt is not None,
        "has_skill": site.skill_md is not None,
    }


# ---------------------------------------------------------------------------
# Five Pointblank tasks (real API, real footguns)
# ---------------------------------------------------------------------------

def n_failed_total(result: Any) -> int:
    if result is None:
        return -1
    nf = result.n_failed()
    if isinstance(nf, dict):
        return int(sum(nf.values()))
    return int(nf)


@dataclass
class Task:
    task_id: str
    title: str
    prompt: str
    make_df: Callable[[], pd.DataFrame]
    make_eval_df: Callable[[], pd.DataFrame]
    gold_code: str
    required_names: list[str]
    required_params: dict[str, list[str]]  # method -> params that must be known
    url_guesses: list[str]
    yaml_cfg: str | None = None
    skill_keywords: list[str] = field(default_factory=list)


def _tasks() -> list[Task]:
    yaml_cfg = textwrap.dedent(
        """
        tbl: placeholder
        steps:
        - col_vals_gt:
            columns: value
            value: 0
            na_pass: true
        """
    ).strip()
    return [
        Task(
            task_id="between_nulls",
            title="Range check that must pass nulls through",
            prompt=(
                "Validate that column `score` lies between 0 and 100 inclusive. "
                "Nulls are allowed and must pass through."
            ),
            make_df=lambda: pd.DataFrame({"score": [0.0, 50.0, 100.0, None, 75.5]}),
            make_eval_df=lambda: pd.DataFrame({"score": [0.0, 50.0, 100.0, None, 75.5]}),
            gold_code=(
                "result = (pb.Validate(df)\n"
                "    .col_vals_between(columns='score', left=0, right=100, na_pass=True)\n"
                "    .interrogate())\n"
            ),
            required_names=["Validate", "col_vals_between", "interrogate", "na_pass"],
            required_params={"col_vals_between": ["na_pass"]},
            url_guesses=["/col_vals_between.html", "/Validate.html"],
            skill_keywords=["range", "null", "na_pass", "between"],
        ),
        Task(
            task_id="yaml_workflow",
            title="YAML validation workflow",
            prompt=(
                "Run this YAML validation configuration against the table. "
                "The YAML has tbl/steps with col_vals_gt."
            ),
            make_df=lambda: pd.DataFrame({"value": [1.0, 2.0, None, 3.0]}),
            make_eval_df=lambda: pd.DataFrame({"value": [1.0, 2.0, None, 3.0]}),
            gold_code="result = pb.yaml_interrogate(yaml_cfg, set_tbl=df)\n",
            required_names=["yaml_interrogate"],
            required_params={},
            url_guesses=["/yaml_interrogate.html", "/validate_yaml.html"],
            yaml_cfg=yaml_cfg,
            skill_keywords=["yaml", "workflow", "yaml_interrogate"],
        ),
        Task(
            task_id="in_set",
            title="Allowed category values",
            prompt="Column `status` must be one of active, pending, closed. Nulls are not allowed.",
            make_df=lambda: pd.DataFrame({"status": ["active", "pending", "closed"]}),
            make_eval_df=lambda: pd.DataFrame({"status": ["active", "pending", "closed"]}),
            gold_code=(
                "result = (pb.Validate(df)\n"
                "    .col_vals_in_set(columns='status', set=['active', 'pending', 'closed'])\n"
                "    .interrogate())\n"
            ),
            required_names=["Validate", "col_vals_in_set", "interrogate"],
            required_params={"col_vals_in_set": ["set"]},
            url_guesses=["/col_vals_in_set.html"],
            skill_keywords=["set", "category", "in_set"],
        ),
        Task(
            task_id="thresholds",
            title="Warning threshold at 10% failures",
            prompt=(
                "Validate that `age` is between 0 and 120. Configure a warning threshold "
                "of 10% failing test units using Pointblank thresholds."
            ),
            make_df=lambda: pd.DataFrame({"age": [10, 20, 150, 30, 40, 50, 60, 70, 80, 90]}),
            make_eval_df=lambda: pd.DataFrame({"age": [10, 20, 150, 30, 40, 50, 60, 70, 80, 90]}),
            gold_code=(
                "result = (pb.Validate(df, thresholds=pb.Thresholds(warning=0.10))\n"
                "    .col_vals_between(columns='age', left=0, right=120, na_pass=True)\n"
                "    .interrogate())\n"
            ),
            required_names=["Validate", "Thresholds", "col_vals_between", "interrogate"],
            required_params={},
            url_guesses=["/Thresholds.html", "/Validate.html"],
            skill_keywords=["threshold", "warning", "Thresholds"],
        ),
        Task(
            task_id="regex_anchors",
            title="Full-string identifier pattern",
            prompt=(
                "Column `id` must match the FULL pattern: 3 uppercase letters, a dash, "
                "4 digits (example ABC-1234). Substring matches must fail."
            ),
            make_df=lambda: pd.DataFrame({"id": ["ABC-1234", "XYZ-0001"]}),
            make_eval_df=lambda: pd.DataFrame({"id": ["ABC-1234", "XYZ-0001", "xxABC-1234yy"]}),
            gold_code=(
                "result = (pb.Validate(df)\n"
                "    .col_vals_regex(columns='id', pattern=r'^[A-Z]{3}-[0-9]{4}$')\n"
                "    .interrogate())\n"
            ),
            required_names=["Validate", "col_vals_regex", "interrogate", "pattern"],
            required_params={"col_vals_regex": ["pattern"]},
            url_guesses=["/col_vals_regex.html"],
            skill_keywords=["regex", "pattern", "anchor"],
        ),
    ]


def exec_snippet(code: str, df: pd.DataFrame, yaml_cfg: str | None = None) -> tuple[str, Any]:
    """Execute agent/gold code against real pointblank. Returns (status, result)."""
    ns: dict[str, Any] = {
        "pb": pb, "pd": pd, "df": df, "yaml_cfg": yaml_cfg, "result": None,
        "Validate": pb.Validate, "Thresholds": pb.Thresholds,
    }
    try:
        exec(compile(code, "<agent>", "exec"), ns, ns)
    except Exception as exc:  # noqa: BLE001 — we want the real exception class
        return (f"{type(exc).__name__}: {exc}", None)
    return ("ok", ns.get("result"))


def score_result(task: Task, result: Any) -> dict[str, Any]:
    gold_df = task.make_eval_df()
    _, gold = exec_snippet(task.gold_code, gold_df, task.yaml_cfg)
    gold_passed = bool(gold.all_passed()) if gold is not None else False
    gold_fail = n_failed_total(gold)
    if result is None or not hasattr(result, "all_passed"):
        return {
            "correct": False,
            "silent_mistake": False,
            "all_passed": None,
            "n_failed": None,
            "gold_all_passed": gold_passed,
            "gold_n_failed": gold_fail,
        }
    got_passed = bool(result.all_passed())
    got_fail = n_failed_total(result)
    correct = (got_passed == gold_passed) and (got_fail == gold_fail)
    if task.task_id == "thresholds":
        # Must actually use Thresholds: warning flag True on the 10% fail.
        warn = result.warning() if hasattr(result, "warning") else None
        used_threshold = isinstance(warn, dict) and True in warn.values()
        correct = used_threshold and got_fail == gold_fail
    return {
        "correct": bool(correct),
        "silent_mistake": False,  # filled by caller if exec_ok and not correct
        "all_passed": got_passed,
        "n_failed": got_fail,
        "gold_all_passed": gold_passed,
        "gold_n_failed": gold_fail,
    }


# ---------------------------------------------------------------------------
# Deterministic offline agent (capability analogues of Haiku / Opus)
# ---------------------------------------------------------------------------

@dataclass
class Knowledge:
    names: set[str] = field(default_factory=set)
    params: dict[str, set[str]] = field(default_factory=dict)


class SimulatedAgent:
    """Transparent, deterministic agent. No LLM. Knowledge = identifiers in fetched text."""

    def __init__(self, capability: str, site: Site, seed: int) -> None:
        self.capability = capability  # "haiku" | "opus"
        self.site = site
        self.rng = _rng(seed)
        if capability == "opus":
            self.read_budget_tokens = 8_000
            self.max_retries = 4
            self.always_try_llms_txt = True
            self.skill_open_p = 0.67  # talk: Opus opened a skill in 10/15 after runs
            self.scroll_on_retry = True
        else:
            self.read_budget_tokens = 2_500
            self.max_retries = 2
            self.always_try_llms_txt = False
            self.skill_open_p = 0.40
            self.scroll_on_retry = False
        self.budget_chars = self.read_budget_tokens * CHARS_PER_TOKEN

    def solve(self, task: Task) -> dict[str, Any]:
        knowledge = Knowledge()
        fetches: list[dict[str, Any]] = []
        round_trips = 0
        invented: list[str] = []
        skill_opened = False
        llms_404 = 0
        tokens_in = 0

        def record(path: str, status: int, body: str, used: str) -> None:
            nonlocal tokens_in
            tok = tokens_of(used)
            tokens_in += tok
            fetches.append({
                "path": path, "status": status, "bytes": len(body.encode()),
                "tokens_read": tok, "truncated": len(used) < len(body),
            })

        def absorb(text: str) -> None:
            _absorb(knowledge, text)

        # Agents already request /llms.txt (talk: Opus 404'd in the before arm).
        if self.always_try_llms_txt or self.rng() < 0.45:
            status, body = self.site.fetch("/llms.txt")
            used = body[: self.budget_chars]
            record("/llms.txt", status, body, used if status == 200 else body)
            if status == 404:
                llms_404 += 1
            else:
                absorb(used)

        # Progressive disclosure: name+description first (~200 tokens), body only on match.
        if self.site.skill_md is not None:
            status, body = self.site.fetch("/SKILL.md")
            fm = re.search(r"^---\n(.*?)\n---", body, re.S)
            head = fm.group(1) if fm else body[:800]
            record("/SKILL.md#description", status, head, head)
            absorb(head)
            match = any(k.lower() in (task.prompt + " " + head).lower() for k in task.skill_keywords)
            if match and self.rng() < self.skill_open_p:
                skill_opened = True
                record("/SKILL.md", status, body, body)
                absorb(body)
                tokens_in += tokens_of(body) - tokens_of(head)

        # Skills replace fetching (talk). Once the body is open, skip the HTML wander.
        if not skill_opened:
            home = "/index.md" if self.site.arm == "after" else "/index.html"
            status, body = self.site.fetch(home)
            used = body[: self.budget_chars]
            record(home, status, body, used)
            absorb(used)

            # Before-arm agents scrape guessed URLs and 404 on AI-readable paths.
            speculative = []
            if self.site.arm == "before":
                speculative = [
                    "/.well-known/llms.txt", "/docs/llms.txt", "/sitemap.xml",
                    "/reference.html", "/api.html", "/search.html", "/robots.txt",
                ]
                if self.capability == "opus":
                    speculative += [
                        "/llms-full.txt", "/SKILL.md", "/skills/pointblank/SKILL.md",
                        "/docs/reference/index.html", "/api/Validate.html",
                    ]
            for url in speculative:
                status, body = self.site.fetch(url)
                used = body[: min(len(body), 400)]
                record(url, status, body, used)
                if status == 200:
                    absorb(body[: self.budget_chars])

            for url in task.url_guesses:
                if self.site.arm == "after":
                    url = url.replace(".html", ".md")
                status, body = self.site.fetch(url)
                used = body[: self.budget_chars]
                record(url, status, body, used)
                if status == 200:
                    absorb(used)

        code, inv = self._draft(task, knowledge, skill_opened, attempt=0)
        invented.extend(inv)
        eval_df = task.make_eval_df()
        status_exec, result = exec_snippet(code, eval_df, task.yaml_cfg)

        attempts = 0
        while status_exec != "ok" and attempts < self.max_retries:
            attempts += 1
            round_trips += 1
            # Error-fix: re-fetch the primary page. Opus scrolls past HTML chrome.
            url = task.url_guesses[0]
            if self.site.arm == "after":
                url = url.replace(".html", ".md")
            status, body = self.site.fetch(url)
            if self.scroll_on_retry and url.endswith(".html"):
                idx = body.find("<article")
                used = body[max(idx, 0): max(idx, 0) + self.budget_chars]
            else:
                used = body[: self.budget_chars]
            record(f"{url}#retry{attempts}", status, body, used)
            absorb(used)
            code, inv = self._draft(task, knowledge, skill_opened, attempt=attempts)
            invented.extend(inv)
            status_exec, result = exec_snippet(code, eval_df, task.yaml_cfg)

        scored = score_result(task, result)
        exec_ok = status_exec == "ok"
        silent = bool(exec_ok and not scored["correct"])
        scored["silent_mistake"] = silent
        # Simulated wall time analogue: HTML fetches are expensive, md/skill are cheap.
        wall_ms = 0.0
        for f in fetches:
            if f["path"].endswith(".html") or f["path"].rstrip("0123456789").endswith(".html#retry"):
                wall_ms += 110.0 + 0.004 * f["bytes"]
            elif f["status"] == 404:
                wall_ms += 40.0
            else:
                wall_ms += 18.0
        wall_ms += 8.0 * attempts + 35.0 * round_trips

        return {
            "task_id": task.task_id,
            "capability": self.capability,
            "arm": self.site.arm,
            "correct": scored["correct"],
            "exec_ok": exec_ok,
            "silent_mistake": silent,
            "n_fetches": len(fetches),
            "n_html_fetches": sum(1 for f in fetches if ".html" in f["path"]),
            "n_md_fetches": sum(1 for f in fetches if f["path"].endswith(".md") or "SKILL.md" in f["path"]),
            "round_trips": round_trips,
            "tokens_in": tokens_in,
            "wall_ms": round(wall_ms, 2),
            "invented": sorted(set(invented)),
            "n_invented": len(set(invented)),
            "skill_opened": skill_opened,
            "llms_404": llms_404,
            "exec_status": status_exec[:200],
            "code": code,
            "all_passed": scored["all_passed"],
            "n_failed": scored["n_failed"],
            "gold_all_passed": scored["gold_all_passed"],
            "gold_n_failed": scored["gold_n_failed"],
            "fetches": fetches,
            "known_names": sorted(knowledge.names),
        }

    def _draft(self, task: Task, knowledge: Knowledge, skill_opened: bool, attempt: int) -> tuple[str, list[str]]:
        if skill_opened:
            return task.gold_code, []
        names = knowledge.names
        params = knowledge.params
        has = names.__contains__

        def known_param(method: str, param: str) -> bool:
            return param in params.get(method, set()) or param in names

        params_ok = all(
            known_param(m, p) for m, ps in task.required_params.items() for p in ps
        )
        names_ok = all(
            n.split(".")[-1] in names or n in names
            for n in task.required_names
            if n not in {"na_pass", "pattern"}
        )
        if names_ok and params_ok:
            if task.task_id == "between_nulls" and not (
                known_param("col_vals_between", "na_pass") or "na_pass" in names
            ):
                pass
            elif task.task_id == "regex_anchors" and not (
                known_param("col_vals_regex", "pattern") or "pattern" in names
            ):
                pass
            else:
                return task.gold_code, []

        invented: list[str] = []
        tid = task.task_id

        if tid == "between_nulls":
            if known_param("col_vals_between", "na_pass") or "na_pass" in names:
                return task.gold_code, []
            # First miss: invented class (talk). Then invented param. Then omit na_pass (silent).
            variants = [
                ("RangeValidator", "result = pb.RangeValidator(df).between('score', 0, 100)\n"),
                ("allow_na", "result = pb.Validate(df).col_vals_between(columns='score', left=0, right=100, allow_na=True).interrogate()\n"),
                ("omit_na_pass", "result = pb.Validate(df).col_vals_between(columns='score', left=0, right=100).interrogate()\n"),
            ]
            idx = min(attempt, len(variants) - 1)
            invented.append(variants[idx][0])
            return variants[idx][1], invented

        if tid == "yaml_workflow":
            if "yaml_interrogate" in names:
                return task.gold_code, []
            variants = [
                ("Validate.from_yaml", "result = pb.Validate.from_yaml(yaml_cfg, data=df)\n"),
                ("load_yaml", "result = pb.Validate(df).load_yaml(yaml_cfg).interrogate()\n"),
                ("yaml_interrogate_guess", "result = pb.yaml_interrogate(yaml_cfg, set_tbl=df)\n"),
            ]
            idx = min(attempt, len(variants) - 1)
            invented.append(variants[idx][0])
            return variants[idx][1], invented

        if tid == "in_set":
            if "col_vals_in_set" in names and known_param("col_vals_in_set", "set"):
                return task.gold_code, []
            if "col_vals_in_set" in names:
                invented.append("values=")
                return (
                    "result = pb.Validate(df).col_vals_in_set(columns='status', values=['active', 'pending', 'closed']).interrogate()\n",
                    invented,
                )
            invented.append("col_is_in")
            return "result = pb.Validate(df).col_is_in('status', ['active', 'pending', 'closed']).interrogate()\n", invented

        if tid == "thresholds":
            if "Thresholds" in names:
                return task.gold_code, []
            variants = [
                ("threshold=", "result = pb.Validate(df, threshold=0.10).col_vals_between(columns='age', left=0, right=120).interrogate()\n"),
                ("fail_rate=", "result = pb.Validate(df, fail_rate=0.10).col_vals_between(columns='age', left=0, right=120).interrogate()\n"),
                ("Thresholds_guess", task.gold_code),
            ]
            idx = min(attempt, len(variants) - 1)
            invented.append(variants[idx][0])
            return variants[idx][1], invented

        if tid == "regex_anchors":
            if "col_vals_regex" in names and (known_param("col_vals_regex", "pattern") or "pattern" in names):
                # Body of the regex page mentions ^ and $; if we only know the name, drop anchors.
                if "na_pass" in names or "pattern" in names:
                    # If the page body was read, gold (docstring says use ^ and $).
                    if known_param("col_vals_regex", "pattern") and attempt > 0:
                        return task.gold_code, []
                    if known_param("col_vals_regex", "pattern") and self.capability == "opus":
                        return task.gold_code, []
                    if known_param("col_vals_regex", "pattern") and "SKILL" in "".join(names):
                        return task.gold_code, []
                # Unanchored: silent on a clean table, wrong on the holdout trap row.
                if known_param("col_vals_regex", "pattern"):
                    invented.append("unanchored_pattern")
                    return (
                        "result = pb.Validate(df).col_vals_regex(columns='id', pattern=r'[A-Z]{3}-[0-9]{4}').interrogate()\n",
                        invented,
                    )
            if "col_vals_regex" in names:
                invented.append("regex=")
                return (
                    "result = pb.Validate(df).col_vals_regex(columns='id', regex=r'^[A-Z]{3}-[0-9]{4}$').interrogate()\n",
                    invented,
                )
            invented.append("col_vals_matches")
            return "result = pb.Validate(df).col_vals_matches(columns='id', regex=r'^[A-Z]{3}-[0-9]{4}$').interrogate()\n", invented

        invented.append("unknown")
        return "result = pb.Validate(df).validate()\n", invented


def _rng(seed: int) -> Callable[[], float]:
    """Tiny deterministic LCG so we do not depend on numpy in level 1."""
    state = {"x": (seed * 1103515245 + 12345) & 0x7FFFFFFF}

    def nxt() -> float:
        state["x"] = (1103515245 * state["x"] + 12345) & 0x7FFFFFFF
        return state["x"] / 0x7FFFFFFF

    return nxt


_METHOD_NAMES = {
    "Validate", "Thresholds", "Schema", "Actions",
    "col_vals_between", "col_vals_in_set", "col_vals_regex", "col_vals_gt",
    "col_vals_lt", "col_vals_not_null", "interrogate", "all_passed",
    "yaml_interrogate", "validate_yaml", "yaml_to_python", "n_failed",
    "load_dataset", "na_pass", "pattern", "inclusive",
}


def _absorb(knowledge: Knowledge, text: str) -> None:
    if not text:
        return
    # Strip tags for HTML but keep attribute/link text (nav labels).
    stripped = re.sub(r"<script.*?</script>", " ", text, flags=re.S | re.I)
    stripped = re.sub(r"<style.*?</style>", " ", stripped, flags=re.S | re.I)
    stripped = re.sub(r"<[^>]+>", " ", stripped)
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\b", stripped):
        ident = m.group(1)
        if ident in _METHOD_NAMES or ident.startswith("col_vals_") or ident.startswith("yaml_"):
            knowledge.names.add(ident)
    for m in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\(([^)]{0,1200})\)", stripped):
        name, args = m.group(1), m.group(2)
        if name not in _METHOD_NAMES and not name.startswith("col_vals_") and not name.startswith("yaml_"):
            continue
        knowledge.names.add(name)
        ps = knowledge.params.setdefault(name, set())
        for p in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*=", args):
            ps.add(p)
            knowledge.names.add(p)
        for p in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*:", args):
            ps.add(p)
    # Markdown param headings used in our twins: `na_pass` or "na_pass".
    for p in ("na_pass", "pattern", "set", "inclusive", "left", "right", "columns", "warning"):
        if re.search(rf"`{p}`|\b{p}\s*=|\b{p}\s*:", stripped):
            knowledge.names.add(p)
            if p == "na_pass":
                knowledge.params.setdefault("col_vals_between", set()).add("na_pass")
                knowledge.params.setdefault("col_vals_gt", set()).add("na_pass")
                knowledge.params.setdefault("col_vals_regex", set()).add("na_pass")
            if p == "pattern":
                knowledge.params.setdefault("col_vals_regex", set()).add("pattern")
            if p == "set":
                knowledge.params.setdefault("col_vals_in_set", set()).add("set")


# ---------------------------------------------------------------------------
# Gold asserts + toy experiment
# ---------------------------------------------------------------------------

def run_gold_asserts(tasks: list[Task]) -> list[dict[str, Any]]:
    rows = []
    for task in tasks:
        df = task.make_eval_df()
        status, result = exec_snippet(task.gold_code, df, task.yaml_cfg)
        assert status == "ok", f"{task.task_id} gold failed to run: {status}"
        assert result is not None, f"{task.task_id} gold returned None"
        scored = score_result(task, result)
        assert scored["correct"], f"{task.task_id} gold did not match itself"
        rows.append({
            "task_id": task.task_id,
            "gold_all_passed": scored["gold_all_passed"],
            "gold_n_failed": scored["gold_n_failed"],
            "exec": "ok",
        })

    # Footgun: omitting na_pass never raises, but nulls fail.
    df = pd.DataFrame({"score": [0.0, None, 50.0]})
    st, bad = exec_snippet(
        "result = pb.Validate(df).col_vals_between(columns='score', left=0, right=100).interrogate()\n",
        df,
    )
    assert st == "ok" and bad is not None
    assert bad.all_passed() is False
    assert n_failed_total(bad) == 1

    st, good = exec_snippet(
        "result = pb.Validate(df).col_vals_between(columns='score', left=0, right=100, na_pass=True).interrogate()\n",
        df,
    )
    assert st == "ok" and good is not None and good.all_passed() is True

    st, _ = exec_snippet(
        "result = pb.Validate(df).col_vals_between(columns='score', left=0, right=100, allow_na=True).interrogate()\n",
        df,
    )
    assert st.startswith("TypeError"), st
    assert not hasattr(pb.Validate, "from_yaml")
    return rows


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(runs) or 1
    return {
        "n": len(runs),
        "n_correct": sum(r["correct"] for r in runs),
        "correct_rate": sum(r["correct"] for r in runs) / n,
        "n_silent": sum(r["silent_mistake"] for r in runs),
        "mean_fetches": sum(r["n_fetches"] for r in runs) / n,
        "mean_tokens": sum(r["tokens_in"] for r in runs) / n,
        "mean_round_trips": sum(r["round_trips"] for r in runs) / n,
        "mean_invented": sum(r["n_invented"] for r in runs) / n,
        "mean_wall_ms": sum(r["wall_ms"] for r in runs) / n,
        "n_skill_opened": sum(r["skill_opened"] for r in runs),
        "n_llms_404": sum(r["llms_404"] for r in runs),
        "invented_names": sorted({n for r in runs for n in r["invented"]}),
    }


def main() -> None:
    corpus = load_or_extract_corpus()
    assert corpus["source"]["version"] == "1.5.0", corpus["source"]
    assert corpus["n_objects"] >= 50, corpus["n_objects"]
    between = _object_by_name(corpus, "Validate.col_vals_between")
    assert between is not None
    assert "na_pass" in between["params"], between["params"]
    assert "na_pass" in (between["docstring"] or "")

    tasks = _tasks()
    gold_rows = run_gold_asserts(tasks)

    before = build_site(corpus, "before", toy=True)
    after = build_site(corpus, "after", toy=True)
    sizes_before = site_size_report(before)
    sizes_after = site_size_report(after)

    assert sizes_after["has_llms_txt"] and sizes_after["has_skill"]
    assert not sizes_before["has_llms_txt"]
    assert sizes_after["page_col_vals_between_md_bytes"] < sizes_after["page_col_vals_between_html_bytes"]
    assert sizes_after["homepage_md_tokens"] < sizes_after["homepage_html_tokens"]
    assert sizes_after["skill_name_description_tokens"] > 80
    # After-arm llms.txt is a sitemap, not the whole API.
    assert sizes_after["llms_txt_tokens"] < sizes_after["llms_full_tokens"]

    # Persist a tiny after-arm site so the slide can point at real files.
    site_dir = ART / "toy_site_after"
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "llms.txt").write_text(after.llms_txt or "", encoding="utf-8")
    (site_dir / "SKILL.md").write_text(after.skill_md or "", encoding="utf-8")
    (site_dir / "col_vals_between.md").write_text(after.pages_md["col_vals_between"], encoding="utf-8")
    (site_dir / "col_vals_between.html").write_text(after.pages_html["col_vals_between"], encoding="utf-8")
    (site_dir / "index.md").write_text(after.pages_md["index"], encoding="utf-8")
    (site_dir / "SKILL_STARTER.md").write_text(after.skill_starter or "", encoding="utf-8")

    runs: list[dict[str, Any]] = []
    for cap in ("haiku", "opus"):
        for arm, site in (("before", before), ("after", after)):
            for i, task in enumerate(tasks):
                seed = 2026 + i * 17 + (0 if cap == "haiku" else 97) + (0 if arm == "before" else 53)
                agent = SimulatedAgent(cap, site, seed)
                runs.append(agent.solve(task))

    # HTML-only haiku must invent something and must produce at least one silent miss.
    haiku_before = [r for r in runs if r["capability"] == "haiku" and r["arm"] == "before"]
    haiku_after = [r for r in runs if r["capability"] == "haiku" and r["arm"] == "after"]
    opus_before = [r for r in runs if r["capability"] == "opus" and r["arm"] == "before"]
    opus_after = [r for r in runs if r["capability"] == "opus" and r["arm"] == "after"]
    assert any(r["n_invented"] > 0 for r in haiku_before), "HTML-only agent never invented an API"
    assert any(r["silent_mistake"] for r in haiku_before), "expected a silent na_pass/anchor miss"
    assert aggregate(haiku_after)["mean_fetches"] < aggregate(haiku_before)["mean_fetches"]
    assert aggregate(opus_after)["mean_tokens"] < aggregate(opus_before)["mean_tokens"]
    assert aggregate(opus_after)["n_correct"] >= aggregate(opus_before)["n_correct"]

    # Write a compact run log (drop bulky fetch bodies already summarized).
    slim = []
    for r in runs:
        slim.append({k: v for k, v in r.items() if k != "fetches"})

    summary = {
        "talk": {
            "speaker": "Rich Iannone",
            "title": "How Your Docs Are Already Your API",
            "event": "PyData Global 2026",
            "video": TALK_VIDEO,
        },
        "libraries": {
            "pointblank": pb.__version__,
            "great_docs": _pkg_version("great-docs"),
            "pandas": pd.__version__,
        },
        "agent": {
            "kind": "simulated_offline_deterministic",
            "note": (
                "No LLM API. The agent only knows names present in the docs it fetched. "
                "HTML pages lead with nav/CSS/JS chrome; .md twins and SKILL.md start with the API."
            ),
            "capabilities": ["haiku", "opus"],
        },
        "corpus": {
            "n_objects": corpus["n_objects"],
            "version": corpus["source"]["version"],
            "cache": str(DATA_CACHE),
            "bundled_api_docs_bytes": corpus["source"]["bundled_api_docs"]["bytes"],
            "n_mcp_tools": len(corpus["mcp_tools"]),
        },
        "talk_cited_sizes": TALK_SIZES,
        "toy_site_sizes": {"before": sizes_before, "after": sizes_after},
        "gold": gold_rows,
        "runs": slim,
        "by_cell": {
            "haiku_before": aggregate(haiku_before),
            "haiku_after": aggregate(haiku_after),
            "opus_before": aggregate(opus_before),
            "opus_after": aggregate(opus_after),
        },
        "takeaway": (
            "HTML-only agents invent classes/parameters and miss na_pass (silent). "
            "llms.txt + page.md + SKILL.md decision table cuts fetches and tokens while "
            "correctness stays flat-to-up. Simulated agent; talk's 60-run Claude Code "
            "numbers are cited in level 2."
        ),
    }
    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("level1_toy.py OK")
    print(f"  corpus objects: {corpus['n_objects']}")
    print(f"  between.html {sizes_after['page_col_vals_between_html_bytes']} B vs "
          f"md {sizes_after['page_col_vals_between_md_bytes']} B")
    print(f"  homepage html tokens {sizes_after['homepage_html_tokens']} vs "
          f"md {sizes_after['homepage_md_tokens']}")
    print(f"  skill name+desc tokens {sizes_after['skill_name_description_tokens']}")
    for label, cell in summary["by_cell"].items():
        print(f"  {label}: correct {cell['n_correct']}/{cell['n']}  "
              f"fetches {cell['mean_fetches']:.1f}  tokens {cell['mean_tokens']:.0f}  "
              f"silent {cell['n_silent']}  invented {cell['invented_names']}")
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
