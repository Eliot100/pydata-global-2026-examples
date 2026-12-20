#!/usr/bin/env python3
"""Level 2 — 60-run simulated-agent experiment on real pointblank 1.5.0 docs.

Talk: Rich Iannone, "How Your Docs Are Already Your API"
(PyData Global 2026). https://www.youtube.com/watch?v=_X5dQfEuhPI

Mirrors the talk's design: 2 capability analogues (Haiku / Opus) × 5
Pointblank tasks × 3 replicates × 2 docs arms = 60 runs. Prompts never
mention skills. The after arm publishes llms.txt, per-page .md twins, and
SKILL.md with a decision table, generated from the real installed
docstrings (pointblank 1.5.0 on PyPI) plus bundled api-docs.txt and MCP
tool descriptions.

No LLM API is called. The agent is the deterministic simulator in
level1_toy.py: it only knows identifiers present in the docs it fetched.
Talk-reported Claude Code numbers are stored alongside and labeled.

Corpus cache: /workspace/pydata-hackathon/data/row17_pointblank_docs.json

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level2_deep_dive.py
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pointblank as pb

import level1_toy as L1

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
CHART = ART / "row17_docs_as_api.png"
METRICS = ART / "level2_metrics.json"
DATA_CACHE = Path("/workspace/pydata-hackathon/data/row17_pointblank_docs.json")

# Talk-reported live Claude Code experiment (Haiku 4.5 / Opus 5). Not this run.
TALK_LIVE = {
    "n_runs": 60,
    "design": "2 models × 5 tasks × 3 reps × 2 arms",
    "models": ["Claude Code Haiku 4.5", "Claude Code Opus 5"],
    "prompts_mention_skills": False,
    "opus_correct_before": 15,
    "opus_correct_after": 15,
    "haiku_correctness": "slightly improved after (did worse than Opus both arms)",
    "tokens_cost_drop_after": "30–40%",
    "opus_fetch_drop": 0.96,
    "haiku_fetch_drop": 0.62,
    "opus_wall_faster": 0.20,
    "opus_skill_opened_after": "10/15",
    "opus_llms_txt_before": "requested /llms.txt, 404 each time",
    "source": "Iannone, PyData Global 2026 talk",
}

PAL = {
    "before": "#D55E00",
    "after": "#009E73",
    "haiku": "#E69F00",
    "opus": "#0072B2",
    "silent": "#CC79A7",
    "invent": "#8C510A",
    "ink": "#111111",
    "muted": "#5B6168",
    "fill": "#F4F7FB",
    "grid": "#D9E0EA",
    "talk": "#56B4E9",
}

N_REPS = 3
CAPS = ("haiku", "opus")
ARMS = ("before", "after")


def pct_drop(before: float, after: float) -> float:
    if before == 0:
        return 0.0
    return (before - after) / before


def cell_key(cap: str, arm: str) -> str:
    return f"{cap}_{arm}"


def run_experiment(corpus: dict[str, Any]) -> dict[str, Any]:
    tasks = L1._tasks()
    before = L1.build_site(corpus, "before", toy=False)
    after = L1.build_site(corpus, "after", toy=False)
    sites = {"before": before, "after": after}
    sizes = {arm: L1.site_size_report(sites[arm]) for arm in ARMS}

    # Persist the after-arm AI-readable files (sitemap, skill, one twin).
    after_dir = ART / "docs_after"
    after_dir.mkdir(parents=True, exist_ok=True)
    (after_dir / "llms.txt").write_text(after.llms_txt or "", encoding="utf-8")
    (after_dir / "SKILL.md").write_text(after.skill_md or "", encoding="utf-8")
    (after_dir / "col_vals_between.md").write_text(
        after.pages_md["col_vals_between"], encoding="utf-8"
    )
    (after_dir / "col_vals_between.html").write_text(
        after.pages_html["col_vals_between"], encoding="utf-8"
    )
    (after_dir / "index.md").write_text(after.pages_md["index"], encoding="utf-8")
    # llms-full is the whole API (talk: retrieval, not a single-task load).
    if after.llms_full:
        (after_dir / "llms-full.txt").write_text(after.llms_full, encoding="utf-8")

    runs: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for cap in CAPS:
        for arm in ARMS:
            site = sites[arm]
            for rep in range(N_REPS):
                for t_i, task in enumerate(tasks):
                    seed = 2026 + rep * 1_009 + t_i * 17 + (0 if cap == "haiku" else 97) + (
                        0 if arm == "before" else 53
                    )
                    agent = L1.SimulatedAgent(cap, site, seed)
                    rec = agent.solve(task)
                    rec["rep"] = rep
                    runs.append(rec)
    elapsed = time.perf_counter() - t0

    cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        cells[cell_key(r["capability"], r["arm"])].append(r)

    agg = {k: L1.aggregate(v) for k, v in cells.items()}

    def mean_of(cap: str, arm: str, field: str) -> float:
        rs = cells[cell_key(cap, arm)]
        return sum(r[field] for r in rs) / len(rs)

    fetch_drop = {
        "haiku": pct_drop(mean_of("haiku", "before", "n_fetches"), mean_of("haiku", "after", "n_fetches")),
        "opus": pct_drop(mean_of("opus", "before", "n_fetches"), mean_of("opus", "after", "n_fetches")),
    }
    token_drop = {
        "haiku": pct_drop(mean_of("haiku", "before", "tokens_in"), mean_of("haiku", "after", "tokens_in")),
        "opus": pct_drop(mean_of("opus", "before", "tokens_in"), mean_of("opus", "after", "tokens_in")),
    }
    wall_drop = {
        "haiku": pct_drop(mean_of("haiku", "before", "wall_ms"), mean_of("haiku", "after", "wall_ms")),
        "opus": pct_drop(mean_of("opus", "before", "wall_ms"), mean_of("opus", "after", "wall_ms")),
    }

    by_task: dict[str, dict[str, Any]] = {}
    for task in tasks:
        by_task[task.task_id] = {}
        for cap in CAPS:
            for arm in ARMS:
                rs = [r for r in cells[cell_key(cap, arm)] if r["task_id"] == task.task_id]
                by_task[task.task_id][cell_key(cap, arm)] = L1.aggregate(rs)

    opus_after = cells["opus_after"]
    slim_runs = [{k: v for k, v in r.items() if k != "fetches"} for r in runs]

    return {
        "n_runs": len(runs),
        "elapsed_s": round(elapsed, 3),
        "sizes": sizes,
        "agg": agg,
        "fetch_drop": fetch_drop,
        "token_drop": token_drop,
        "wall_drop": wall_drop,
        "by_task": by_task,
        "runs": slim_runs,
        "opus_skill_opened_after": sum(r["skill_opened"] for r in opus_after),
        "opus_after_n": len(opus_after),
        "n_pages_after": len(after.pages_md),
        "n_objects": corpus["n_objects"],
        "llms_full_bytes": sizes["after"]["llms_full_bytes"],
        "llms_full_tokens": sizes["after"]["llms_full_tokens"],
        "bundled_api_docs_bytes": corpus["source"]["bundled_api_docs"]["bytes"],
        "n_mcp_tools": len(corpus["mcp_tools"]),
    }


def draw_chart(exp: dict[str, Any]) -> None:
    agg = exp["agg"]
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": PAL["ink"],
        "axes.labelcolor": PAL["ink"],
        "text.color": PAL["ink"],
        "figure.facecolor": "white",
        "axes.facecolor": PAL["fill"],
        "savefig.facecolor": "white",
        "axes.grid": True,
        "grid.color": PAL["grid"],
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 11.4))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.84, bottom=0.18, hspace=0.48, wspace=0.30)
    fig.suptitle(
        "Docs as API — simulated coding agent on real pointblank 1.5.0",
        fontsize=14, fontweight="bold", color=PAL["ink"], y=0.975,
    )
    fig.text(
        0.5, 0.932,
        "60 runs: 2 capability analogues  ×  5 Pointblank tasks  ×  3 reps  ×  2 arms"
        "   ·   offline deterministic agent (no LLM API)",
        ha="center", va="top", fontsize=9.5, color=PAL["muted"],
    )

    models = ["Haiku analogue", "Opus analogue"]
    x = np.arange(len(models))
    width = 0.34
    order = [("haiku_before", "haiku_after"), ("opus_before", "opus_after")]

    def pair(field: str) -> tuple[list[float], list[float]]:
        before = [agg[a][field] for a, _ in order]
        after = [agg[b][field] for _, b in order]
        return before, after

    note = dict(fontsize=8, color=PAL["muted"],
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=PAL["grid"]))

    # ----- A. correctness -----
    ax = axes[0, 0]
    b_corr = [agg[a]["n_correct"] for a, _ in order]
    a_corr = [agg[b]["n_correct"] for _, b in order]
    bars_b = ax.bar(x - width / 2, b_corr, width, label="Before  HTML only",
                    color=PAL["before"], edgecolor="white", linewidth=0.6, zorder=3)
    bars_a = ax.bar(x + width / 2, a_corr, width, label="After  llms.txt + .md + SKILL.md",
                    color=PAL["after"], edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_ylim(0, 20.5)
    ax.set_ylabel("Correct runs out of 15")
    ax.set_xticks(x, models)
    ax.set_title("A. Correctness  (retries catch TypeErrors)", pad=10)
    ax.axhline(15, color=PAL["talk"], ls="--", lw=1.15, zorder=2)
    ax.bar_label(bars_b, fmt="%.0f", padding=5, fontsize=9)
    ax.bar_label(bars_a, fmt="%.0f", padding=5, fontsize=9)
    ax.text(0.02, 0.96, "Dashed line = talk Opus 15/15 both arms",
            transform=ax.transAxes, va="top", **note)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ----- B. tokens -----
    ax = axes[0, 1]
    b_tok, a_tok = pair("mean_tokens")
    bars_b = ax.bar(x - width / 2, b_tok, width, color=PAL["before"],
                    edgecolor="white", linewidth=0.6, zorder=3)
    bars_a = ax.bar(x + width / 2, a_tok, width, color=PAL["after"],
                    edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_ylabel("Mean input tokens / run")
    ax.set_xticks(x, models)
    drop_h = exp["token_drop"]["haiku"] * 100
    drop_o = exp["token_drop"]["opus"] * 100
    ax.set_title("B. Input tokens", pad=10)
    ax.bar_label(bars_b, fmt="%.0f", padding=4, fontsize=8)
    ax.bar_label(bars_a, fmt="%.0f", padding=4, fontsize=8)
    ax.set_ylim(0, max(b_tok + a_tok) * 1.28)
    ax.text(0.02, 0.96,
            f"Sim drop  Haiku −{drop_h:.0f}%  ·  Opus −{drop_o:.0f}%\n"
            "Talk live: 30–40% less tokens/cost",
            transform=ax.transAxes, va="top", **note)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ----- C. fetches -----
    ax = axes[1, 0]
    b_f, a_f = pair("mean_fetches")
    bars_b = ax.bar(x - width / 2, b_f, width, color=PAL["before"],
                    edgecolor="white", linewidth=0.6, zorder=3)
    bars_a = ax.bar(x + width / 2, a_f, width, color=PAL["after"],
                    edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_ylabel("Mean doc fetches / run")
    ax.set_xticks(x, models)
    fd_h = exp["fetch_drop"]["haiku"] * 100
    fd_o = exp["fetch_drop"]["opus"] * 100
    ax.set_title("C. Doc fetches", pad=10)
    ax.bar_label(bars_b, fmt="%.1f", padding=4, fontsize=8)
    ax.bar_label(bars_a, fmt="%.1f", padding=4, fontsize=8)
    ax.set_ylim(0, max(b_f + a_f) * 1.32)
    ax.text(0.02, 0.96,
            f"Sim drop  Haiku −{fd_h:.0f}%  ·  Opus −{fd_o:.0f}%\n"
            "Talk live: Opus −96%  ·  Haiku −62%",
            transform=ax.transAxes, va="top", **note)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ----- D. invented APIs + silent mistakes + round trips -----
    ax = axes[1, 1]
    labels = ["Haiku\nbefore", "Haiku\nafter", "Opus\nbefore", "Opus\nafter"]
    keys = ["haiku_before", "haiku_after", "opus_before", "opus_after"]
    colors_d = [PAL["before"], PAL["after"], PAL["before"], PAL["after"]]
    invented = [agg[k]["mean_invented"] for k in keys]
    silent = [agg[k]["n_silent"] for k in keys]
    trips = [agg[k]["mean_round_trips"] for k in keys]
    x4 = np.arange(len(labels))
    w = 0.26
    b1 = ax.bar(x4 - w, invented, w, label="Invented names / run",
                color=PAL["invent"], edgecolor="white", linewidth=0.6, zorder=3)
    b2 = ax.bar(x4, silent, w, label="Silent mistakes (of 15)",
                color=PAL["silent"], edgecolor="white", linewidth=0.6, zorder=3)
    b3 = ax.bar(x4 + w, trips, w, label="Error-fix round trips / run",
                color=PAL["opus"], edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xticks(x4, labels)
    ax.set_ylabel("Count")
    ax.set_title("D. Invented APIs, silent misses, round trips", pad=10)
    def _lbl(bars, values, fmt):
        ax.bar_label(bars, labels=[fmt % v if v else "" for v in values], padding=3, fontsize=8)

    _lbl(b1, invented, "%.1f")
    _lbl(b2, silent, "%.0f")
    _lbl(b3, trips, "%.1f")
    ax.set_ylim(0, max(invented + silent + trips) * 1.42 + 0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for i, c in enumerate(colors_d):
        ax.get_xticklabels()[i].set_color(c)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=PAL["before"], label="Before  HTML only"),
        plt.Rectangle((0, 0), 1, 1, color=PAL["after"], label="After  llms.txt + .md twins + SKILL.md"),
        plt.Line2D([0], [0], color=PAL["talk"], ls="--", lw=1.2, label="Talk: Opus 15/15"),
        b1, b2, b3,
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.045),
        ncol=6, frameon=False, fontsize=8.5, columnspacing=1.2,
    )
    fig.text(
        0.5, 0.012,
        "Real corpus: pointblank 1.5.0 docstrings + bundled api-docs.txt + MCP tool descriptions.  "
        "Agent is simulated (names only from fetched docs; HTML leads with chrome).\n"
        "Talk numbers (Claude Code Haiku 4.5 / Opus 5) are cited, not reproduced — no LLM keys on this box.",
        fontsize=8, color=PAL["muted"], ha="center", va="bottom",
    )
    fig.savefig(CHART, dpi=160)
    plt.close(fig)


def main() -> None:
    t_all = time.perf_counter()
    corpus = L1.load_or_extract_corpus()
    L1.save_corpus(corpus)
    assert DATA_CACHE.is_file()
    assert corpus["source"]["version"] == pb.__version__ == "1.5.0"
    assert corpus["n_objects"] >= 80
    between = L1._object_by_name(corpus, "Validate.col_vals_between")
    assert between is not None and "na_pass" in between["params"]
    assert any(t["name"] == "load_dataframe" for t in corpus["mcp_tools"])

    gold = L1.run_gold_asserts(L1._tasks())
    exp = run_experiment(corpus)
    assert exp["n_runs"] == 60, exp["n_runs"]

    agg = exp["agg"]
    assert agg["opus_after"]["mean_fetches"] < agg["opus_before"]["mean_fetches"]
    assert agg["haiku_after"]["mean_fetches"] < agg["haiku_before"]["mean_fetches"]
    assert agg["opus_after"]["mean_tokens"] < agg["opus_before"]["mean_tokens"]
    assert agg["haiku_after"]["n_correct"] >= agg["haiku_before"]["n_correct"]
    assert agg["opus_after"]["n_correct"] >= agg["opus_before"]["n_correct"]
    assert agg["haiku_before"]["n_silent"] >= 1
    assert agg["haiku_before"]["mean_invented"] > 0
    assert exp["sizes"]["after"]["page_col_vals_between_md_bytes"] < exp["sizes"]["after"]["page_col_vals_between_html_bytes"]
    assert exp["sizes"]["after"]["llms_full_tokens"] > exp["sizes"]["after"]["llms_txt_tokens"]
    assert exp["llms_full_bytes"] > 50_000
    assert exp["fetch_drop"]["opus"] > 0.3
    assert exp["fetch_drop"]["haiku"] > 0.2

    draw_chart(exp)
    assert CHART.is_file() and CHART.stat().st_size > 20_000

    metrics = {
        "talk": {
            "speaker": "Rich Iannone",
            "title": "How Your Docs Are Already Your API",
            "event": "PyData Global 2026",
            "video": L1.TALK_VIDEO,
        },
        "honesty": {
            "agent": "simulated_offline_deterministic",
            "llm_api_called": False,
            "corpus": "real pointblank 1.5.0 (PyPI wheel, live introspect + bundled api-docs.txt)",
            "talk_live_experiment": TALK_LIVE,
            "note": (
                "Correctness / fetches / tokens below are from the simulator grounded in the "
                "real API surface. Talk-reported 30–40% cost drop, 96%/62% fetch drops, and "
                "Opus 15/15 are from live Claude Code and are cited, not claimed as this run."
            ),
        },
        "libraries": {
            "pointblank": pb.__version__,
            "great_docs": L1._pkg_version("great-docs"),
        },
        "corpus": {
            "cache": str(DATA_CACHE),
            "n_objects": corpus["n_objects"],
            "n_mcp_tools": len(corpus["mcp_tools"]),
            "pypi": L1.PYPI,
            "github": L1.GITHUB,
            "install_path": corpus["source"]["install_path"],
            "bundled_api_docs": corpus["source"]["bundled_api_docs"],
        },
        "design": {
            "n_runs": 60,
            "capabilities": list(CAPS),
            "n_tasks": 5,
            "n_reps": N_REPS,
            "arms": list(ARMS),
            "prompts_mention_skills": False,
            "n_pages_after": exp["n_pages_after"],
        },
        "gold_verified": gold,
        "site_sizes": exp["sizes"],
        "talk_cited_production_sizes": L1.TALK_SIZES,
        "progressive_disclosure_tokens": {
            "skill_name_description": exp["sizes"]["after"]["skill_name_description_tokens"],
            "skill_body": exp["sizes"]["after"]["skill_md_tokens"],
            "page_md": exp["sizes"]["after"]["page_col_vals_between_md_tokens"],
            "page_html": exp["sizes"]["after"]["page_col_vals_between_html_tokens"],
            "homepage_md": exp["sizes"]["after"]["homepage_md_tokens"],
            "homepage_html": exp["sizes"]["after"]["homepage_html_tokens"],
            "llms_txt": exp["sizes"]["after"]["llms_txt_tokens"],
            "llms_full": exp["sizes"]["after"]["llms_full_tokens"],
        },
        "results": {
            "by_cell": exp["agg"],
            "by_task": exp["by_task"],
            "fetch_drop": exp["fetch_drop"],
            "token_drop": exp["token_drop"],
            "wall_ms_drop": exp["wall_drop"],
            "opus_skill_opened_after": f"{exp['opus_skill_opened_after']}/{exp['opus_after_n']}",
        },
        "chart": str(CHART),
        "elapsed_s": exp["elapsed_s"],
        "runs": exp["runs"],
    }
    METRICS.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    total = time.perf_counter() - t_all
    print("level2_deep_dive.py OK")
    print(f"  60 runs in {exp['elapsed_s']:.2f}s  (script {total:.2f}s)")
    print(f"  corpus {corpus['n_objects']} objects, "
          f"llms-full {exp['llms_full_bytes']:,} B / {exp['llms_full_tokens']:,} tok")
    print(f"  page.md {exp['sizes']['after']['page_col_vals_between_md_bytes']} B vs "
          f"html {exp['sizes']['after']['page_col_vals_between_html_bytes']} B")
    for k in ["haiku_before", "haiku_after", "opus_before", "opus_after"]:
        c = agg[k]
        print(f"  {k}: {c['n_correct']}/15  fetches {c['mean_fetches']:.2f}  "
              f"tokens {c['mean_tokens']:.0f}  silent {c['n_silent']}  "
              f"skill {c['n_skill_opened']}  invented {c['invented_names']}")
    print(f"  fetch drop haiku {exp['fetch_drop']['haiku']:.0%}  opus {exp['fetch_drop']['opus']:.0%}")
    print(f"  token drop haiku {exp['token_drop']['haiku']:.0%}  opus {exp['token_drop']['opus']:.0%}")
    print(f"  opus skill opened {exp['opus_skill_opened_after']}/{exp['opus_after_n']}")
    print(f"  wrote {METRICS}")
    print(f"  wrote {CHART}")


if __name__ == "__main__":
    main()
