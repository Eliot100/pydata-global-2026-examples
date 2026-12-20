#!/usr/bin/env python3
"""Level 1 — PyArrow vs NumPy type behaviour in pandas 3.1 (toy).

Talk: Reuven M. Lerner, "The PyArrow revolution in pandas" (PyData Global 2026).

Reproduces the speaker's teaching examples:
  * NumPy int64 + NaN upcasts the whole column to float64
  * int64[pyarrow] keeps integers and stores pd.NA
  * NumPy int8 + 100 wraps; +1000 raises OverflowError
  * int8[pyarrow] upcasts to int64[pyarrow]
  * pandas 3 default string dtype is ``str`` (PyArrow-backed), much smaller than object
  * engine="pyarrow" errors on two-character separators; the pandas parser can fall back
  * PyArrow infers ISO datetimes without parse_dates; odd date formats stay strings

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import io
import json
import os
import time
import traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

T0 = time.perf_counter()


def _json_safe(x):
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if x is pd.NA or x is pd.NaT:
        return None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        if np.isnan(x):
            return None
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.str_,)):
        return str(x)
    return x


# ---------------------------------------------------------------------------
# 1. Nullable integers: NumPy NaN upcast vs PyArrow pd.NA
# ---------------------------------------------------------------------------
s_np = pd.Series([10, 20, 30], dtype="int64")
dtype_np_before = str(s_np.dtype)
s_np.iloc[1] = np.nan
dtype_np_after = str(s_np.dtype)
vals_np = [None if pd.isna(v) else float(v) for v in s_np.tolist()]

s_pa = pd.Series([10, 20, 30], dtype="int64[pyarrow]")
dtype_pa_before = str(s_pa.dtype)
s_pa.iloc[1] = np.nan
dtype_pa_after = str(s_pa.dtype)
na_elem = s_pa.iloc[1]
vals_pa = [None if pd.isna(v) else int(v) for v in s_pa.tolist()]

assert dtype_np_before == "int64"
assert dtype_np_after == "float64"
assert dtype_pa_before == "int64[pyarrow]"
assert dtype_pa_after == "int64[pyarrow]"
assert na_elem is pd.NA
assert vals_pa == [10, None, 30]

s_str_pa = pd.Series(["alpha", "beta", "gamma"], dtype="string[pyarrow]")
s_str_pa.iloc[1] = np.nan
assert s_str_pa.dtype.storage == "pyarrow"
assert s_str_pa.iloc[1] is pd.NA

# ---------------------------------------------------------------------------
# 2. Overflow: NumPy int8 wraps / raises; PyArrow upcasts
# ---------------------------------------------------------------------------
s8 = pd.Series([10, 70, 100], dtype="int8")
wrapped = s8 + 100
wrapped_vals = [int(v) for v in wrapped.tolist()]
assert wrapped_vals == [110, -86, -56], wrapped_vals
assert str(wrapped.dtype) == "int8"

overflow_name = None
overflow_msg = None
try:
    _ = s8 + 1000
except OverflowError as exc:
    overflow_name = type(exc).__name__
    overflow_msg = str(exc)
assert overflow_name == "OverflowError"

s8_pa = pd.Series([10, 70, 100], dtype="int8[pyarrow]")
up_100 = s8_pa + 100
up_1000 = s8_pa + 1000
up_100_vals = [int(v) for v in up_100.tolist()]
up_1000_vals = [int(v) for v in up_1000.tolist()]
assert up_100_vals == [110, 170, 200]
assert up_1000_vals == [1010, 1070, 1100]
assert str(up_100.dtype) == "int64[pyarrow]"
assert str(up_1000.dtype) == "int64[pyarrow]"

# ---------------------------------------------------------------------------
# 3. pandas 3 default string dtype "str" (PyArrow-backed) vs object
# ---------------------------------------------------------------------------
n_str = 200_000
vals = [f"PULocation_{i % 265}_manhattan_midtown_zone_{i % 17}" for i in range(n_str)]
s_obj = pd.Series(vals, dtype="object")
s_default = pd.Series(vals)  # pandas 3 → dtype str, ArrowStringArray
s_forced_str = pd.Series(vals, dtype="str")

assert s_default.dtype.name == "str"
assert s_default.dtype.storage == "pyarrow"
assert type(s_default.array).__name__ == "ArrowStringArray"
assert s_forced_str.dtype.name == "str"

obj_bytes = int(s_obj.memory_usage(deep=True))
str_bytes = int(s_default.memory_usage(deep=True))
ratio_obj_over_str = obj_bytes / str_bytes
assert str_bytes < obj_bytes
assert ratio_obj_over_str > 1.2

# Short flags at taxi-like cardinality (Y/N × 3.07M would be even more dramatic)
n_short = 200_000
flags = np.random.default_rng(0).choice(["Y", "N"], n_short)
flag_obj_bytes = int(pd.Series(flags, dtype="object").memory_usage(deep=True))
flag_str_bytes = int(pd.Series(flags).memory_usage(deep=True))

# ---------------------------------------------------------------------------
# 4. Weird CSV: two-character separator — PyArrow errors, pandas parser works
# ---------------------------------------------------------------------------
csv_sep = "a||b||c\n1||2||3\n4||5||6\n"
df_sep_pd = pd.read_csv(io.StringIO(csv_sep), sep=r"\|\|", engine="python")
assert df_sep_pd.shape == (2, 3)
assert list(df_sep_pd.columns) == ["a", "b", "c"]

sep_err_name = None
sep_err_msg = None
try:
    pd.read_csv(io.StringIO(csv_sep), sep="||", engine="pyarrow")
except Exception as exc:
    sep_err_name = type(exc).__name__
    sep_err_msg = str(exc)
assert sep_err_name == "ValueError"
assert "pyarrow" in sep_err_msg.lower()
assert "separat" in sep_err_msg.lower()

# Ragged rows: another "weird CSV" where Arrow is strict and pandas is lenient
csv_ragged = "a,b,c\n1,2,3\n4,5\n"
df_ragged_pd = pd.read_csv(io.StringIO(csv_ragged))
assert df_ragged_pd.shape == (2, 3)
assert pd.isna(df_ragged_pd.iloc[1, 2])
ragged_err_name = None
ragged_err_msg = None
try:
    pd.read_csv(io.StringIO(csv_ragged), engine="pyarrow")
except Exception as exc:
    ragged_err_name = type(exc).__name__
    ragged_err_msg = str(exc)
assert ragged_err_name is not None

# ---------------------------------------------------------------------------
# 5. Datetime inference: ISO without parse_dates vs odd formats
# ---------------------------------------------------------------------------
csv_iso = "id,when\n1,2023-01-31 14:05:00\n2,2023-02-01 09:00:00\n"
df_iso_pa = pd.read_csv(io.StringIO(csv_iso), engine="pyarrow")
df_iso_pd = pd.read_csv(io.StringIO(csv_iso))
iso_pa_dtype = str(df_iso_pa["when"].dtype)
iso_pd_dtype = str(df_iso_pd["when"].dtype)
assert pd.api.types.is_datetime64_any_dtype(df_iso_pa["when"])
assert df_iso_pd["when"].dtype.name == "str"

csv_odd = "id,when\n1,31-Jan-2023 14:05\n2,01-Feb-2023 09:00\n"
df_odd_pa = pd.read_csv(io.StringIO(csv_odd), engine="pyarrow")
df_odd_pd = pd.read_csv(io.StringIO(csv_odd))
odd_pa_dtype = str(df_odd_pa["when"].dtype)
odd_pd_dtype = str(df_odd_pd["when"].dtype)
assert not pd.api.types.is_datetime64_any_dtype(df_odd_pa["when"])
assert df_odd_pa["when"].dtype.name == "str"
assert df_odd_pd["when"].dtype.name == "str"

# Tiny file: both engines succeed; absolute times are noise — skip Arrow (talk).
csv_tiny = "x,y\n" + "\n".join(f"{i},{i*2}" for i in range(20))
t0 = time.perf_counter()
df_tiny_pd = pd.read_csv(io.StringIO(csv_tiny))
tiny_pd_s = time.perf_counter() - t0
t0 = time.perf_counter()
df_tiny_pa = pd.read_csv(io.StringIO(csv_tiny), engine="pyarrow")
tiny_pa_s = time.perf_counter() - t0
assert df_tiny_pd.shape == df_tiny_pa.shape == (20, 2)

runtime_s = time.perf_counter() - T0

summary = {
    "talk": "Reuven M. Lerner — The PyArrow revolution in pandas (PyData Global 2026)",
    "pandas_version": pd.__version__,
    "pyarrow_version": __import__("pyarrow").__version__,
    "numpy_version": np.__version__,
    "nullable_int": {
        "numpy_int64_plus_nan": {
            "before_dtype": dtype_np_before,
            "after_dtype": dtype_np_after,
            "values": vals_np,
            "upcast_to_float64": True,
        },
        "pyarrow_int64_plus_nan": {
            "before_dtype": dtype_pa_before,
            "after_dtype": dtype_pa_after,
            "values": vals_pa,
            "na_is_pd_NA": True,
            "keeps_integer_dtype": True,
        },
        "pyarrow_string_plus_nan_is_pd_NA": True,
    },
    "overflow_int8": {
        "input": [10, 70, 100],
        "numpy_plus_100": {
            "values": wrapped_vals,
            "dtype": str(wrapped.dtype),
            "wrapped": True,
        },
        "numpy_plus_1000": {
            "raised": overflow_name,
            "message": overflow_msg,
        },
        "pyarrow_plus_100": {
            "values": up_100_vals,
            "dtype": str(up_100.dtype),
            "upcast_to_int64": True,
        },
        "pyarrow_plus_1000": {
            "values": up_1000_vals,
            "dtype": str(up_1000.dtype),
            "upcast_to_int64": True,
        },
    },
    "string_memory": {
        "n_medium": n_str,
        "default_dtype": s_default.dtype.name,
        "default_storage": s_default.dtype.storage,
        "array_type": type(s_default.array).__name__,
        "object_bytes": obj_bytes,
        "str_pyarrow_bytes": str_bytes,
        "ratio_object_over_str": round(ratio_obj_over_str, 4),
        "object_mb": round(obj_bytes / 1e6, 4),
        "str_pyarrow_mb": round(str_bytes / 1e6, 4),
        "short_yn_n": n_short,
        "short_object_bytes": flag_obj_bytes,
        "short_str_bytes": flag_str_bytes,
        "short_ratio_object_over_str": round(flag_obj_bytes / flag_str_bytes, 4),
    },
    "csv_fallback": {
        "two_char_separator": {
            "sep": "||",
            "pyarrow_error_type": sep_err_name,
            "pyarrow_error_message": sep_err_msg,
            "pandas_python_engine_ok": True,
            "pandas_shape": [int(df_sep_pd.shape[0]), int(df_sep_pd.shape[1])],
            "pandas_columns": list(df_sep_pd.columns),
        },
        "ragged_rows": {
            "pyarrow_error_type": ragged_err_name,
            "pyarrow_error_message": ragged_err_msg,
            "pandas_ok": True,
            "pandas_shape": [int(df_ragged_pd.shape[0]), int(df_ragged_pd.shape[1])],
        },
        "odd_date_format": {
            "example": "31-Jan-2023 14:05",
            "pyarrow_dtype": odd_pa_dtype,
            "pandas_dtype": odd_pd_dtype,
            "pyarrow_inferred_datetime": False,
            "pandas_inferred_datetime": False,
            "pyarrow_raised": False,
        },
        "iso_datetime_inference": {
            "example": "2023-01-31 14:05:00",
            "pyarrow_dtype": iso_pa_dtype,
            "pandas_dtype": iso_pd_dtype,
            "pyarrow_inferred_datetime_without_parse_dates": True,
            "pandas_inferred_datetime_without_parse_dates": False,
        },
        "tiny_file": {
            "n_rows": 20,
            "pandas_s": round(tiny_pd_s, 6),
            "pyarrow_s": round(tiny_pa_s, 6),
            "note": "Both succeed; absolute times are milliseconds. Speaker: skip Arrow on tiny files.",
        },
    },
    "runtime_s": round(runtime_s, 4),
}

out = ART / "level1_summary.json"
out.write_text(json.dumps(_json_safe(summary), indent=2))

print("=== Level 1 toy: PyArrow types in pandas 3.1 ===")
print(f"pandas {pd.__version__}  pyarrow {summary['pyarrow_version']}")
print(f"NumPy int64 + NaN → {dtype_np_after}; values {vals_np}")
print(f"PyArrow int64 + NaN → {dtype_pa_after}; values {vals_pa}; NA is pd.NA")
print(f"NumPy int8 + 100 wraps {wrapped_vals}; +1000 raises {overflow_name}")
print(f"PyArrow int8 + 100 → {up_100_vals} dtype {up_100.dtype}")
print(f"PyArrow int8 + 1000 → {up_1000_vals} dtype {up_1000.dtype}")
print(
    f"String memory n={n_str}: object {obj_bytes/1e6:.3f} MB vs "
    f"str(pyarrow) {str_bytes/1e6:.3f} MB  ({ratio_obj_over_str:.2f}×)"
)
print(f"Two-char sep '||': pyarrow {sep_err_name}: {sep_err_msg}")
print(f"Ragged CSV: pyarrow {ragged_err_name}; pandas shape {tuple(df_ragged_pd.shape)}")
print(f"ISO datetime: pyarrow {iso_pa_dtype} vs pandas {iso_pd_dtype}")
print(f"Odd date 31-Jan-2023: pyarrow {odd_pa_dtype} (no infer, no error)")
print(f"Wrote {out}")
print(f"Elapsed {runtime_s:.3f}s")
