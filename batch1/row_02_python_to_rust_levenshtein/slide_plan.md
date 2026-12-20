# Slide Plan — Row 2: Turning a Python Bottleneck into a Rust Module

- **Source Talk**: Dmitry Orlyakov — *Turning a Python Bottleneck into a Rust Module* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=mpdayREe0r4
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Rust PyO3 + Rayon Crate: `/workspace/pydata-hackathon/batch1/row_02_python_to_rust_levenshtein/rust_lev/`
  - Level 1 Toy: `/workspace/pydata-hackathon/batch1/row_02_python_to_rust_levenshtein/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch1/row_02_python_to_rust_levenshtein/level2_deep_dive.py`
  - Verified Metrics: `artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch1/row_02_python_to_rust_levenshtein/artifacts/row02_python_vs_rust_levenshtein.png`
- **GPU Needed**: No (CPU + compiled Rust PyO3/Rayon verified, exit code 0)

---

## Slide 1 — When Pure Python Hits a Wall (and How to Cross Into Rust Safely)

**Headline**: *Profile first, move only the hot loop to Rust via PyO3, and keep Python as your spec.*

**Core Idea (Level 1 Toy Takeaways)**:
- **Why Python stalls**: Two-row Levenshtein DP (core of NLP entity resolution, typo search, and fuzzy name matching) boxes a Python `int` on every DP cell, and left-neighbor dependencies prevent clean NumPy vectorization.
- **Boundary matters more than C ABI**: Calling Rust once per string pair pays string-conversion overhead on every call; passing whole lists in one batch call + releasing the GIL (`py.detach`) unlocks real concurrency.
- **Safe Rollout Pattern**: Keep pure Python as the reference spec, verify exact integer-distance parity, provide a graceful `ImportError` fallback when no wheel exists, and run 1% shadow-mode checks (`0/4,000` mismatches).

**Short Code Snippet (PyO3 + GIL Detach + Rayon)**:
```rust
#[pyfunction]
fn levenshtein_batch_par(
    py: Python<'_>, queries: Vec<String>, candidates: Vec<String>
) -> Vec<Vec<usize>> {
    py.detach(|| {
        queries.par_iter()
            .map(|q| candidates.iter().map(|c| lev(q, c)).collect())
            .collect()
    })
}
```

**Bottom Takeaway**: *Skip Rust for I/O or NumPy/Polars-friendly ops; use it when one small, stable CPU loop dominates your profile.*

---

## Slide 2 — Deep Dive: 133× Speedup on 400,000 Real English Word Pairs

**Headline**: *From 3.17 s in pure Python to 23.9 ms in Rust + Rayon — with 0 mismatches across 1.2M checked pairs.*

**Real Open-Source Dataset**:
- **Source**: `google-10000-english-usa.txt` (`https://raw.githubusercontent.com/first20hours/google-10000-english/master/google-10000-english-usa.txt`, 8,895 real English words, cached at `/workspace/pydata-hackathon/data/row02_real_entities.json`).
- **Workload**: `500 queries × 800 candidates = 400,000 pairs` (mean length 7.2 chars), compiled with `maturin develop --release` on 8 CPU cores.

**Verified Deep-Dive Metrics**:
| Implementation | Wall Time | Speedup | Throughput |
|---|---:|---:|---:|
| Pure Python two-row DP | 3.17 s | 1.0× | 126,110 pairs/s |
| Rust per-pair FFI | 102.9 ms | **30.8×** | 3.89M pairs/s |
| Rust batch (GIL detached) | 85.5 ms | **37.1×** | 4.68M pairs/s |
| Rust + Rayon parallel | **23.9 ms** | **132.7×** | **16.73M pairs/s** |

- **4-Thread Scaling (GIL vs Detached)**: Pure Python 4T/1T = **0.98×** (GIL-bound) vs Rust batch 4T/1T = **2.50×** (34.2 ms).
- **Exact Parity**: **0 / 1,200,000** full mismatches; **0 / 4,000** 1% shadow-mode mismatches.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch1/row_02_python_to_rust_levenshtein/artifacts/row02_python_vs_rust_levenshtein.png` (4-panel figure: wall time, speedup vs Python, 4-thread GIL scaling, throughput).

**Bottom Takeaway**: *Batch your FFI boundary, detach the GIL for web threads, and reserve Rayon for batch jobs.*
