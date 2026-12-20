"""Level 2 — real NLP strings, four-mode Levenshtein benchmark, GIL-detach threads."""
from __future__ import annotations

import csv
import io
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from level1_toy import levenshtein, rust_lev  # Python spec + ImportError fallback

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
CACHE = Path("/workspace/pydata-hackathon/data/row02_real_entities.json")

UA = {"User-Agent": "pydata-hackathon-row02/1.0"}
CONLL = "https://datasets-server.huggingface.co/rows?dataset=eriktks/conll2003&config=conll2003&split=test&offset={offset}&length=100"
AGNEWS = "https://datasets-server.huggingface.co/rows?dataset=ag_news&config=default&split=test&offset={offset}&length=100"
SP500 = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
WORDS = "https://raw.githubusercontent.com/first20hours/google-10000-english/master/google-10000-english-usa.txt"
TAG_B, TAG_I = {1, 3, 5, 7}, {2, 4, 6, 8}
N_THREADS = 4
SHADOW_FRAC = 0.01
MIN_N = 900


def _http(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _ok(s: str) -> bool:
    s = " ".join(s.split())
    if not (4 <= len(s) <= 22):
        return False
    return all(ch.isalpha() or ch in " -.'`" for ch in s)


def _uniq(seq):
    seen, out = set(), []
    for raw in seq:
        s = " ".join(str(raw).split())
        if not _ok(s) or s.lower() in seen:
            continue
        seen.add(s.lower())
        out.append(s)
    return out


def _clip(s: str, n: int = 22) -> str:
    s = " ".join(s.split())
    if len(s) <= n:
        return s
    cut = s[:n].rsplit(" ", 1)[0]
    return cut or s[:n]


def _conll_entities(row: dict) -> list[str]:
    tokens, tags = row.get("tokens") or [], row.get("ner_tags") or []
    ents, buf = [], []
    for tok, tag in zip(tokens, tags):
        if tag in TAG_B:
            if buf:
                ents.append(" ".join(buf))
            buf = [str(tok)]
        elif tag in TAG_I and buf:
            buf.append(str(tok))
        else:
            if buf:
                ents.append(" ".join(buf))
                buf = []
            if isinstance(tok, str) and tok.isalpha() and len(tok) >= 4:
                ents.append(tok)
    if buf:
        ents.append(" ".join(buf))
    return ents


def fetch_entities() -> dict:
    if CACHE.exists():
        blob = json.loads(CACHE.read_text())
        if len(blob.get("entities") or []) >= MIN_N and blob.get("urls"):
            return blob
    entities, urls, sources = [], [], []

    def add(url: str, chunk: list[str], kind: str) -> None:
        fresh = _uniq(chunk)
        if not fresh:
            return
        n_before = len(_uniq(entities))
        entities.extend(fresh)
        urls.append(url)
        sources.append({"url": url, "kind": kind, "n_added": len(_uniq(entities)) - n_before})

    try:
        for off in range(0, 1500, 100):
            url = CONLL.format(offset=off)
            payload = json.loads(_http(url).decode("utf-8"))
            chunk = []
            for rec in payload.get("rows") or []:
                chunk.extend(_conll_entities(rec.get("row") or {}))
            add(url, chunk, "conll2003-ner")
            if len(_uniq(entities)) >= MIN_N:
                break
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        sources.append({"url": CONLL.format(offset=0), "kind": "conll2003-ner", "error": str(exc)})

    try:
        for off in range(0, 800, 100):
            url = AGNEWS.format(offset=off)
            payload = json.loads(_http(url).decode("utf-8"))
            titles = [_clip((rec.get("row") or {}).get("text") or "") for rec in payload.get("rows") or []]
            add(url, titles, "ag_news-title")
            if len(_uniq(entities)) >= MIN_N + 200:
                break
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        sources.append({"url": AGNEWS.format(offset=0), "kind": "ag_news-title", "error": str(exc)})

    try:
        raw = _http(SP500).decode("utf-8", errors="replace")
        reader = csv.DictReader(io.StringIO(raw))
        names = [(row.get("Name") or row.get("name") or "") for row in reader]
        add(SP500, [_clip(n) for n in names], "sp500-company")
    except (urllib.error.URLError, TimeoutError, OSError, csv.Error) as exc:
        sources.append({"url": SP500, "kind": "sp500-company", "error": str(exc)})

    if len(_uniq(entities)) < MIN_N:
        try:
            words = _http(WORDS).decode("utf-8", errors="replace").splitlines()
            add(WORDS, [w.strip() for w in words], "google-10000-english")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            sources.append({"url": WORDS, "kind": "google-10000-english", "error": str(exc)})

    entities = _uniq(entities)
    if len(entities) < MIN_N:
        raise RuntimeError(f"only {len(entities)} strings after HTTP fetch; need {MIN_N}")
    blob = {
        "urls": urls,
        "count": len(entities),
        "entities": entities,
        "sources": sources,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(blob) + "\n")
    return blob


def split_even(xs: list, n: int) -> list[list]:
    k, m = divmod(len(xs), n)
    out, i = [], 0
    for t in range(n):
        take = k + (1 if t < m else 0)
        out.append(xs[i : i + take])
        i += take
    return out


def py_matrix(qs: list[str], cs: list[str]) -> list[list[int]]:
    return [[levenshtein(q, c) for c in cs] for q in qs]


def timed(fn, repeats: int = 1, warmup: int = 0):
    for _ in range(warmup):
        fn()
    times, result = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    times.sort()
    return result, times[len(times) // 2]


def threaded(dist_fn, qs: list[str], cs: list[str], n_threads: int):
    chunks = split_even(qs, n_threads)

    def _run(part):
        return dist_fn(part, cs)

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        parts = list(pool.map(_run, chunks))
    return [row for part in parts for row in part]


def pick_shape(pool: list[str]) -> tuple[int, int]:
    probe_q, probe_c = pool[:25], pool[-25:]
    t0 = time.perf_counter()
    py_matrix(probe_q, probe_c)
    cell = (time.perf_counter() - t0) / 625.0
    if cell * 400_000 < 10.0 and len(pool) >= 1300:
        return 500, 800
    return 300, 500


def _fmt_s(v: float) -> str:
    if v >= 1.0:
        return f"{v:.2f} s"
    if v >= 0.001:
        return f"{v * 1e3:.1f} ms"
    return f"{v * 1e6:.0f} µs"


def save_figure(m: dict, path: Path) -> None:
    import textwrap

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 180,
            "savefig.facecolor": "white",
        }
    )
    colors = {
        "python_two_row": "#0072B2",
        "rust_pair_ffi": "#E69F00",
        "rust_batch_gil_detached": "#009E73",
        "rust_batch_rayon": "#D55E00",
    }
    labels = {
        "python_two_row": "Pure Python two-row DP",
        "rust_pair_ffi": "Rust per-pair FFI",
        "rust_batch_gil_detached": "Rust batch (GIL detached)",
        "rust_batch_rayon": "Rust + Rayon parallel",
    }
    order = [k for k in colors if k in m["timings_s"]]
    vals = [m["timings_s"][k] for k in order]
    labs = [labels[k] for k in order]
    cols = [colors[k] for k in order]
    speed = [m["timings_s"]["python_two_row"] / max(v, 1e-12) for v in vals]
    thr = [m["n_pairs"] / max(v, 1e-12) for v in vals]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.0), dpi=180, layout="constrained", facecolor="white")
    fig.set_constrained_layout_pads(w_pad=0.14, h_pad=0.16, wspace=0.10, hspace=0.12)
    fig.suptitle(
        "Python vs Rust Levenshtein  ·  two-row DP for entity resolution",
        fontweight="bold",
        fontsize=14,
    )

    def hbar(ax, names, values, c, xlabel, title, fmt):
        y = list(range(len(names)))
        ax.barh(y, values, color=c, height=0.62, edgecolor="white", linewidth=0.5, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontweight="bold")
        ax.invert_yaxis()
        ax.set_xlabel(xlabel, fontweight="bold")
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xscale("log")
        lo = min(values) / 4.0
        hi = max(values) * 8.0
        ax.set_xlim(lo, hi)
        for yi, v in zip(y, values):
            ax.text(v * 1.18, yi, fmt(v), va="center", ha="left", fontsize=8, fontweight="bold", clip_on=False)
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
        ax.set_axisbelow(True)

    hbar(axes[0, 0], labs, vals, cols, "Wall-clock time (seconds, log)", "A  Wall time by implementation", _fmt_s)
    hbar(
        axes[0, 1],
        labs,
        speed,
        cols,
        "Speedup vs pure Python (log)",
        "B  Speedup vs Python spec",
        lambda v: f"{v:.0f}×" if v >= 10 else f"{v:.1f}×",
    )

    ax = axes[1, 0]
    py1 = m["timings_s"]["python_two_row"]
    py4 = m["timings_s"]["python_4threads"]
    xs = (0.0, 1.0)
    w = 0.34
    left = [x - w / 2 for x in xs]
    right = [x + w / 2 for x in xs]
    ax.bar(left, [py1, py4], w, color="#0072B2", label="Pure Python", zorder=3)
    rs1 = m["timings_s"].get("rust_batch_gil_detached")
    rs4 = m["timings_s"].get("rust_batch_4threads")
    if rs1 is not None and rs4 is not None:
        ax.bar(right, [rs1, rs4], w, color="#009E73", label="Rust batch (GIL detached)", zorder=3)
        for x, v in zip(right, [rs1, rs4]):
            ax.text(x, v * 1.28, _fmt_s(v), ha="center", va="bottom", fontsize=8, fontweight="bold")
    for x, v in zip(left, [py1, py4]):
        ax.text(x, v * 1.28, _fmt_s(v), ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(["1 thread", f"{N_THREADS} threads"], fontweight="bold")
    ax.set_ylabel("Wall time (s)", fontweight="bold")
    ax.set_title("C  Thread scaling (GIL vs detached)", fontweight="bold", pad=10)
    ax.set_yscale("log")
    ax.legend(frameon=False, loc="upper right", fontsize=8, prop={"weight": "bold"})
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    py_scale = py1 / max(py4, 1e-12)
    note = f"Python {N_THREADS}T/1T = {py_scale:.2f}× (GIL-bound)"
    if rs1 is not None and rs4 is not None:
        note += f"   ·   Rust {N_THREADS}T/1T = {rs1 / max(rs4, 1e-12):.2f}× (GIL released)"
    ax.set_xlabel(note, fontweight="bold", labelpad=6)
    present = [v for v in (py1, py4, rs1, rs4) if v]
    ax.set_ylim(min(present) / 5.0, max(present) * 12.0)

    hbar(
        axes[1, 1],
        labs,
        thr,
        cols,
        "Pairs / second (log)",
        "D  Throughput",
        lambda v: f"{v:,.0f}/s",
    )
    nq, nc = m["n_queries"], m["n_candidates"]
    parity = m["parity"]
    url0 = (m["data"].get("urls") or ["(local cache)"])[0]
    footer = (
        f"{nq} queries × {nc} candidates = {m['n_pairs']:,} pairs  ·  "
        f"mean length {m['mean_len']:.1f} chars  ·  "
        f"parity mismatches {parity['full_mismatches']} / {parity['full_checked']}  ·  "
        f"shadow {SHADOW_FRAC:.0%} mismatches {parity['shadow_mismatches']} / {parity['shadow_checked']}  ·  "
        f"source {url0}"
    )
    fig.supxlabel(textwrap.fill(footer, width=150), fontsize=8, color="#333333")
    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)


def main() -> None:
    blob = fetch_entities()
    pool = blob["entities"]
    rng = random.Random(2026)
    shuffled = pool[:]
    rng.shuffle(shuffled)
    n_q, n_c = pick_shape(shuffled)
    queries, candidates = shuffled[:n_q], shuffled[-n_c:]
    n_pairs = n_q * n_c
    mean_len = (sum(map(len, queries)) + sum(map(len, candidates))) / float(n_q + n_c)

    timings: dict[str, float] = {}
    matrices: dict[str, list] = {}

    py_mat, t_py = timed(lambda: py_matrix(queries, candidates), repeats=1)
    timings["python_two_row"] = t_py
    matrices["python_two_row"] = py_mat

    rust_ok = rust_lev is not None
    if rust_ok:
        rust_lev.levenshtein_pair("flow", "loan")  # warmup
        pair_mat, t_pair = timed(
            lambda: [[int(rust_lev.levenshtein_pair(q, c)) for c in candidates] for q in queries],
            repeats=1,
        )
        timings["rust_pair_ffi"] = t_pair
        matrices["rust_pair_ffi"] = pair_mat
        batch_mat, t_batch = timed(
            lambda: [list(map(int, row)) for row in rust_lev.levenshtein_batch(queries, candidates)],
            repeats=5,
            warmup=1,
        )
        timings["rust_batch_gil_detached"] = t_batch
        matrices["rust_batch_gil_detached"] = batch_mat
        par_mat, t_par = timed(
            lambda: [list(map(int, row)) for row in rust_lev.levenshtein_batch_par(queries, candidates)],
            repeats=5,
            warmup=1,
        )
        timings["rust_batch_rayon"] = t_par
        matrices["rust_batch_rayon"] = par_mat

    _, t_py4 = timed(lambda: threaded(py_matrix, queries, candidates, N_THREADS), repeats=1)
    timings["python_4threads"] = t_py4
    if rust_ok:
        def rust_batch(qs, cs):
            return [list(map(int, row)) for row in rust_lev.levenshtein_batch(qs, cs)]

        rs4_mat, t_rs4 = timed(lambda: threaded(rust_batch, queries, candidates, N_THREADS), repeats=3, warmup=1)
        timings["rust_batch_4threads"] = t_rs4
        matrices["rust_batch_4threads"] = rs4_mat

    full_checked, full_mismatches = 0, 0
    shadow_checked, shadow_mismatches = 0, 0
    ref = matrices["python_two_row"]
    if rust_ok:
        for key in ("rust_pair_ffi", "rust_batch_gil_detached", "rust_batch_rayon"):
            mat = matrices[key]
            for i in range(n_q):
                for j in range(n_c):
                    full_checked += 1
                    if int(mat[i][j]) != int(ref[i][j]):
                        full_mismatches += 1
        assert full_mismatches == 0, f"parity failed: {full_mismatches} mismatches"
        rng_s = random.Random(2026)
        k = max(1, int(n_pairs * SHADOW_FRAC))
        rust_ref = matrices["rust_batch_gil_detached"]
        for _ in range(k):
            i, j = rng_s.randrange(n_q), rng_s.randrange(n_c)
            shadow_checked += 1
            if levenshtein(queries[i], candidates[j]) != int(rust_ref[i][j]):
                shadow_mismatches += 1
        assert shadow_mismatches == 0

    speedup = {k: timings["python_two_row"] / max(t, 1e-12) for k, t in timings.items()}
    metrics = {
        "talk": "Dmitry Orlyakov — Turning a Python Bottleneck into a Rust Module",
        "n_queries": n_q,
        "n_candidates": n_c,
        "n_pairs": n_pairs,
        "mean_len": mean_len,
        "n_threads": N_THREADS,
        "n_cpus": os.cpu_count(),
        "rust_available": rust_ok,
        "data": {
            "cache_path": str(CACHE),
            "urls": blob.get("urls") or [],
            "count": blob.get("count"),
            "n_used": n_q + n_c - len(set(queries) & set(candidates)),
            "sources": blob.get("sources") or [],
        },
        "timings_s": timings,
        "speedup_vs_python": speedup,
        "pairs_per_s": {k: n_pairs / max(t, 1e-12) for k, t in timings.items()},
        "parity": {
            "full_checked": full_checked,
            "full_mismatches": full_mismatches,
            "shadow_frac": SHADOW_FRAC,
            "shadow_checked": shadow_checked,
            "shadow_mismatches": shadow_mismatches,
        },
        "flow_vs_loan": levenshtein("flow", "loan"),
        "import_fallback": None if rust_ok else "ImportError",
    }
    (ART / "level2_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    save_figure(metrics, ART / "row02_python_vs_rust_levenshtein.png")
    print(json.dumps({k: metrics[k] for k in ("n_pairs", "timings_s", "speedup_vs_python", "parity", "rust_available")}, indent=2))


if __name__ == "__main__":
    main()
