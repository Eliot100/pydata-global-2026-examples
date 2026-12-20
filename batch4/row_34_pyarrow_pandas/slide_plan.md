# Slide Plan — Row 34: The PyArrow Revolution in Pandas

- **Source Talk**: Reuven M. Lerner — *The PyArrow revolution in pandas* (PyData Global 2026)
- **Video**: https://www.youtube.com/watch?v=1bfcYvhFFG8
- **Audience**: NLP / Data Science community
- **Code & Artifacts**:
  - Level 1 Toy: `/workspace/pydata-hackathon/batch4/row_34_pyarrow_pandas/level1_toy.py`
  - Level 2 Deep Dive: `/workspace/pydata-hackathon/batch4/row_34_pyarrow_pandas/level2_deep_dive.py`
  - Verified Metrics: `/workspace/pydata-hackathon/batch4/row_34_pyarrow_pandas/artifacts/level1_summary.json`, `artifacts/level2_metrics.json`
  - Chart PNG: `/workspace/pydata-hackathon/batch4/row_34_pyarrow_pandas/artifacts/row34_pyarrow_pandas.png`
- **GPU Needed**: No (CPU pandas 3.1.2 + pyarrow 26.0.1; both scripts exit 0)
- **What is real**: Level 1 type/CSV demos are live pandas 3.1.2 behaviour. Level 2 uses the real NYC TLC Yellow Taxi January 2023 extract (`3,066,766` rows × `19` columns, `321.957` MB CSV).
- **What is not reproduced**: Speaker timings `8.47 s → 1.5 s` (pre-3.1 `~100 s`), on-disk sizes CSV `>2 GB` / Feather `1.5 GB` / Parquet `380 MB`, and object-string RAM `15 GB → ~1/3` come from a different ~2 GB parking-tickets file on different hardware.

---

## Slide 1 — Nullable types, no wraparound, and a parser you can fall back from

**Headline**: *Pandas 3 already stores strings in PyArrow (`dtype str`). The remaining win is types: `pd.NA` integers, overflow that upcasts, and `engine="pyarrow"` for ISO datetimes.*

**Core Idea (Level 1 Toy — verified in `artifacts/level1_summary.json`)**:
- **Nullable ints**: NumPy `int64` plus `NaN` upcasts the column to `float64` (`[10.0, null, 30.0]`). `int64[pyarrow]` stays integer and stores `pd.NA` (`[10, null, 30]`).
- **Overflow**: NumPy `int8` of `[10, 70, 100]` plus `100` wraps to `[110, -86, -56]`; plus `1000` raises `OverflowError` (`Python integer 1000 out of bounds for int8`). The same values as `int8[pyarrow]` upcast to `int64[pyarrow]`: `[110, 170, 200]` and `[1010, 1070, 1100]`.
- **Strings are already Arrow**: pandas `3.1.2` default dtype is `str` (`storage=pyarrow`, `ArrowStringArray`). On `200,000` medium zone labels, object strings use `17.5994` MB vs `str` `9.3994` MB (`1.8724×`). Short `Y/N` flags are `5.5552×` smaller as `str`.
- **Weird CSV fallback**: `sep="||"` makes `engine="pyarrow"` raise `ValueError` (*does not support separators > 1 char*); `engine="python"` with `sep=r'\|\|'` returns shape `(2, 3)`. Ragged rows raise Arrow `ParserError` (*Expected 3 columns, got 2*); pandas fills `NA`. Odd dates `31-Jan-2023 14:05` stay `str` on both engines (no crash). ISO `2023-01-31 14:05:00` becomes `datetime64[s]` with PyArrow and stays `str` with the C engine — no `parse_dates`. Tiny 20-row file: pandas `0.00045 s`, PyArrow `0.000891 s` — skip Arrow on tiny files.

**Short Code Snippet**:
```python
s = pd.Series([10, 70, 100], dtype="int8")
s + 100                          # [110, -86, -56]  wraps
pd.Series([10, 70, 100], dtype="int8[pyarrow]") + 100
                                 # [110, 170, 200]  int64[pyarrow]

pd.read_csv(path, engine="pyarrow")          # ISO datetimes inferred
pd.read_csv(path, sep=r"\|\|", engine="python")  # fallback: two-char sep
```

**Bottom Takeaway**: *Upgrade to pandas 3 + install PyArrow. Use `engine="pyarrow"` for CSV, and fall back to the pandas parser when the file is weird or tiny. Speed is no longer the whole story — nullable types are.*

---

## Slide 2 — 3.07M NYC taxi rows: PyArrow CSV is 2.62× faster; Parquet is 5.54× smaller

**Headline**: *On real TLC January 2023 trips, `engine="pyarrow"` loads CSV in `0.7077 s` vs C-engine `1.8537 s`, infers `datetime64[s]` without `parse_dates`, and Parquet shrinks `321.957` MB to `58.143` MB.*

**Real Open-Source Dataset**:
- **NYC TLC Yellow Taxi trip records, January 2023** — cached CSV `/workspace/pydata-hackathon/data/row34_pyarrow/yellow_tripdata_2023-01.csv` (`321.957` MB) and original Parquet `/workspace/pydata-hackathon/data/row29_nyc_taxi/yellow_tripdata_2023-01.parquet` (`47.673` MB). **`3,066,766` rows × `19` columns**. C-engine and PyArrow engines match on values (asserted).

**Verified Deep-Dive Metrics** (from `artifacts/level2_metrics.json`; median of 3 runs, page cache warm, `OMP_NUM_THREADS=3`):

| What | This box (taxi CSV) | Speaker (other ~2 GB file) |
|---|---|---|
| pandas CSV load | `1.8537 s` (C, `low_memory=False`) | `8.47 s` (pandas 3.1 threads) |
| `engine="pyarrow"` | `0.7077 s` (`2.6192×`) | `1.5 s` (~5×) |
| `engine` + `dtype_backend="pyarrow"` | `0.5990 s` | (not quoted) |
| pre-pandas 3.1 CSV | not re-run | `~100 s` |
| On-disk CSV / Feather / Parquet | `321.957` / `114.849` / `58.143` MB (`5.537×` CSV/Parquet) | `>2 GB` / `1.5 GB` / `380 MB` |
| Load Feather / written Parquet / TLC Parquet | `0.3313 s` / `0.3450 s` / `0.3593 s` | Feather ~0.5 s, Parquet even less |
| RAM object-str / pandas 3 default / full PyArrow | `961.673` / `586.064` / `456.925` MB | object strings `15 GB` → ~1/3 |

- **Datetime**: C engine pickup dtype `str`; PyArrow engine `datetime64[s]`; `dtype_backend="pyarrow"` `timestamp[s][pyarrow]`. No `parse_dates`.
- **String RAM on this file**: the three `str` columns drop from object `569.127` MB to pandas 3 `str` `193.518` MB (`0.34` — the speaker’s “about one-third”). The full frame only falls to `0.6094` of object-string RAM because most taxi columns are numeric.
- **400k-row persist (same slice)**: CSV `42.131` MB load `0.2419 s` (C) / `0.1050 s` (PyArrow); Feather `15.393` MB / `0.0238 s`; Parquet `7.886` MB / `0.0312 s`.
- **Column vs row (400k slice)**: `str.contains` `1.0180×`, `nlargest` `1.0209×`, `groupby` `1.1482×` (near parity, as the speaker said after pandas 3 strings). `value_counts` on `PULocationID` is `1.4064×` with the PyArrow backend (`2.5466` vs `1.8107` ms). Scalar `df.iloc[i]` row rebuilds are `1.9933×` slower (`25.7023` vs `12.8947` ms for 400 lookups) — columnar Arrow still pays for row assembly (speaker cited ~25–30% on a different workload). Vectorized `iloc[idx]` take of 3,000 rows is `0.8679×` (not the slow path). Timings are medians on a shared 8-core box and vary by ~10–20% between runs; sizes and memory figures are stable.
- **Interop**: `pa.Table.from_pandas` `0.0018 s` / `.to_pandas` `0.0017 s` (400k). DuckDB `count(*)` on the TLC Parquet: `3,066,766` in `0.0342 s`; `avg(fare_amount)` on the pandas frame `19.977713` (matches pandas). Polars `scan_parquet` count `0.0058 s`.

**Visual**:
- Embed `/workspace/pydata-hackathon/batch4/row_34_pyarrow_pandas/artifacts/row34_pyarrow_pandas.png` (4-panel: full-file load time, on-disk size, in-memory footprint, column-vs-row time ratios).

**Bottom Takeaway**: *On this taxi extract, PyArrow is already in pandas 3 — `engine="pyarrow"` is the remaining CSV lever, Parquet/Feather beat CSV on size and load, and `dtype_backend="pyarrow"` is a type/NA choice, not a must for speed. Do not quote the speaker’s 8.47 s / 15 GB numbers as if they were this file.*
