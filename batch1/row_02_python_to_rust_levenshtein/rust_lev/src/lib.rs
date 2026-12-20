//! Two-row Levenshtein DP (insert / delete / replace) exposed via PyO3.
//!
//! Build: `maturin develop --release`
//!
//! GIL release: PyO3 0.23/0.24 uses `Python::allow_threads`. PyO3 0.26+ renamed
//! that method to `Python::detach`. Both detach this thread from the interpreter
//! so other Python threads can run (and so Rayon workers cannot deadlock on the GIL).

use pyo3::prelude::*;
use rayon::prelude::*;

/// Two-row Wagner–Fischer over Unicode scalar values (same as iterating a Python `str`).
fn levenshtein(a: &str, b: &str) -> usize {
    if a == b {
        return 0;
    }
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let (n, m) = (a.len(), b.len());
    if n == 0 {
        return m;
    }
    if m == 0 {
        return n;
    }
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut curr = vec![0usize; m + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            let insert = curr[j] + 1;
            let delete = prev[j + 1] + 1;
            let replace = prev[j] + cost;
            curr[j + 1] = insert.min(delete).min(replace);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}

fn batch_serial(queries: &[String], candidates: &[String]) -> Vec<Vec<usize>> {
    queries
        .iter()
        .map(|q| candidates.iter().map(|c| levenshtein(q, c)).collect())
        .collect()
}

fn batch_parallel(queries: &[String], candidates: &[String]) -> Vec<Vec<usize>> {
    queries
        .par_iter()
        .map(|q| candidates.iter().map(|c| levenshtein(q, c)).collect())
        .collect()
}

/// Release the GIL / detach from the interpreter for CPU-only work.
/// `allow_threads` (0.23/0.24) is the same operation as `detach` (0.26+).
#[inline]
fn gil_detach<F, R>(py: Python<'_>, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    py.allow_threads(f)
}

/// One pair, one FFI call — pays Python↔Rust overhead on every invocation.
#[pyfunction]
fn levenshtein_pair(a: &str, b: &str) -> usize {
    levenshtein(a, b)
}

/// Full query×candidate matrix in a single FFI crossing; GIL released.
#[pyfunction]
fn levenshtein_batch(
    py: Python<'_>,
    queries: Vec<String>,
    candidates: Vec<String>,
) -> Vec<Vec<usize>> {
    gil_detach(py, || batch_serial(&queries, &candidates))
}

/// Same matrix, queries parallelised with Rayon; GIL released to avoid deadlock.
#[pyfunction]
fn levenshtein_batch_par(
    py: Python<'_>,
    queries: Vec<String>,
    candidates: Vec<String>,
) -> Vec<Vec<usize>> {
    gil_detach(py, || batch_parallel(&queries, &candidates))
}

#[pymodule]
fn rust_lev(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(levenshtein_pair, m)?)?;
    m.add_function(wrap_pyfunction!(levenshtein_batch, m)?)?;
    m.add_function(wrap_pyfunction!(levenshtein_batch_par, m)?)?;
    Ok(())
}
