"""Level 1 — two-row Levenshtein Python spec vs optional rust_lev wheel."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

try:
    import rust_lev
except ImportError:
    rust_lev = None  # graceful fallback when the wheel is absent


def levenshtein(a: str, b: str) -> int:
    """Two-row Wagner–Fischer (insert / delete / replace). Each cell is a Python int."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def main() -> None:
    # Talk pair "flow" vs "loan": 3 edits (e.g. flow→low→loa→loan). "flow"/"fowl" is 2.
    cases = [
        ("flow", "loan", 3), ("flow", "fowl", 2), ("", "", 0), ("abc", "", 3),
        ("", "xy", 2), ("kitten", "sitting", 3), ("same", "same", 0), ("a", "b", 1),
    ]
    rust_ok = rust_lev is not None
    for a, b, d in cases:
        assert levenshtein(a, b) == d, (a, b, levenshtein(a, b), d)
        if rust_ok:
            assert int(rust_lev.levenshtein_pair(a, b)) == d

    queries = ["flow", "loan", "kitten", "flaw", "PyData"]
    cands = ["loan", "sitting", "lawn", "pydata", "glow"]
    py_mat = [[levenshtein(q, c) for c in cands] for q in queries]
    shadow_mismatches = None
    if rust_ok:
        rust_mat = [list(map(int, row)) for row in rust_lev.levenshtein_batch(queries, cands)]
        rust_par = [list(map(int, row)) for row in rust_lev.levenshtein_batch_par(queries, cands)]
        assert rust_mat == py_mat and rust_par == py_mat
        flat = [(q, c, py_mat[i][j]) for i, q in enumerate(queries) for j, c in enumerate(cands)]
        k = max(1, int(len(flat) * 0.01))
        sample = random.Random(0).sample(flat, k)
        shadow_mismatches = sum(levenshtein(a, b) != d for a, b, d in sample)
        assert shadow_mismatches == 0

    nrep = 2000
    t0 = time.perf_counter()
    for _ in range(nrep):
        levenshtein("flow", "loan")
    py_s = (time.perf_counter() - t0) / nrep
    rust_s = None
    if rust_ok:
        t0 = time.perf_counter()
        for _ in range(nrep):
            rust_lev.levenshtein_pair("flow", "loan")
        rust_s = (time.perf_counter() - t0) / nrep

    summary = {
        "talk": "Dmitry Orlyakov — Turning a Python Bottleneck into a Rust Module",
        "flow_vs_loan": levenshtein("flow", "loan"),
        "edge_cases_passed": True,
        "rust_available": rust_ok,
        "parity_ok": True if rust_ok else None,
        "shadow_frac": 0.01,
        "shadow_mismatches": shadow_mismatches,
        "import_fallback": None if rust_ok else "ImportError",
        "python_s_per_call": py_s,
        "rust_pair_s_per_call": rust_s,
        "python_matrix": py_mat,
        "note": "Every Python DP cell boxes an int and runs through the interpreter.",
    }
    (ART / "level1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
