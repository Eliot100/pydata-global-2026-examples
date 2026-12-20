#!/usr/bin/env python3
"""Level 1 — feeding-log DataFrameSchema across native vs Narwhals backends.

Talk: Deepyaman Datta, "One backend to validate them all — Pandera and Narwhals"
(PyData Global 2026). Video: https://www.youtube.com/watch?v=Z05Up_U4do0

Exact toy from the talk: unique timestamp, amount float > 0, type in
{breast milk, formula} on a three-row feeding log with a −60 ml typo at 5am
and a 'beast milk' typo. validate() returns the frame or a failure-cases
table. The same schema is run on pandas, Polars (DataFrame & LazyFrame),
PyArrow, and Ibis/DuckDB with use_narwhals_backend=False vs True.

Known gaps asserted here (talk + pandera 0.37.1):
  * wrapping pandas is still eager (Narwhals, not unicorns)
  * index / MultiIndex and Series schemas stay on the native pandas backend
  * element-wise Python UDFs raise on SQL/Ibis rather than silently collecting
  * column coerce is a no-op with warning on the Narwhals path (Polars, Ibis)
  * uniqueness failures are not dropped by drop_invalid_rows on Narwhals
  * PySpark IntegerType vs LongType needs a native dtype branch (no JVM here)

Run: /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import ibis
import ibis.expr.datatypes as dt
import narwhals.stable.v1 as nw
import pandas as pd
import polars as pl
import pyarrow as pa
from pandera import set_config
from pandera.config import ValidationDepth
from pandera.errors import SchemaError, SchemaErrors

import pandera.ibis as pai
import pandera.pandas as papd
import pandera.polars as papl
import pandera.pyarrow as papya

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

FEED_TYPES = ["breast milk", "formula"]
TS_2AM = datetime(2026, 1, 1, 2, 0)
TS_5AM = datetime(2026, 1, 1, 5, 0)
TS_8AM = datetime(2026, 1, 1, 8, 0)

# Talk toy: three rows, −60 ml typo at 5am, 'beast milk' typo.
TOY_ROWS = [
    {"timestamp": TS_2AM, "amount": 90.0, "type": "breast milk"},
    {"timestamp": TS_5AM, "amount": -60.0, "type": "formula"},
    {"timestamp": TS_8AM, "amount": 120.0, "type": "beast milk"},
]
# Uniqueness-gap frame: all values otherwise valid, duplicate 2am timestamps.
UNIQUE_ROWS = [
    {"timestamp": TS_2AM, "amount": 90.0, "type": "breast milk"},
    {"timestamp": TS_2AM, "amount": 80.0, "type": "formula"},
    {"timestamp": TS_8AM, "amount": 120.0, "type": "formula"},
]


def type_name(obj: Any) -> str:
    if obj is None:
        return "None"
    mod, name = type(obj).__module__, type(obj).__name__
    if "ibis.expr.types.relations" in mod:
        return "ibis.Table"
    if "polars.lazyframe" in mod:
        return "polars.LazyFrame"
    if "polars.dataframe" in mod:
        return "polars.DataFrame"
    if mod.startswith("pyarrow"):
        return "pyarrow.Table"
    if "pandas" in mod and name == "DataFrame":
        return "pandas.DataFrame"
    if "pandas" in mod and name == "Series":
        return "pandas.Series"
    return f"{mod}.{name}"


def is_pandas_frame(obj: Any) -> bool:
    return type(obj).__name__ == "DataFrame" and "pandas" in type(obj).__module__


def nrows(obj: Any) -> int:
    if obj is None:
        return 0
    if hasattr(obj, "collect") and "polars.lazyframe" in type(obj).__module__:
        return int(obj.collect().height)
    if hasattr(obj, "height"):
        return int(obj.height)
    if hasattr(obj, "num_rows"):
        return int(obj.num_rows)
    if hasattr(obj, "count") and "ibis" in type(obj).__module__:
        return int(obj.count().execute())
    return int(len(obj))


def configure(*, narwhals: bool) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Re-registered pandera backends after use_narwhals_backend changed",
        )
        set_config(
            use_narwhals_backend=narwhals,
            validation_depth=ValidationDepth.SCHEMA_AND_DATA,
        )


def capture_validate(schema, frame, *, lazy: bool = True) -> dict[str, Any]:
    try:
        out = schema.validate(frame, lazy=lazy)
        return {
            "passed": True,
            "output_type": type_name(out),
            "n_rows": nrows(out),
            "error_type": None,
            "failure_cases_type": None,
            "forced_to_pandas": False,
        }
    except SchemaErrors as err:
        fc = err.failure_cases
        return {
            "passed": False,
            "output_type": None,
            "n_rows": None,
            "error_type": "SchemaErrors",
            "failure_cases_type": type_name(fc),
            "forced_to_pandas": is_pandas_frame(fc),
            "n_schema_errors": len(err.schema_errors),
        }
    except SchemaError as err:
        fc = err.failure_cases
        return {
            "passed": False,
            "output_type": None,
            "n_rows": None,
            "error_type": "SchemaError",
            "failure_cases_type": type_name(fc),
            "forced_to_pandas": is_pandas_frame(fc),
            "n_schema_errors": 1,
        }
    except Exception as err:  # noqa: BLE001 — record engine-specific concat gaps
        return {
            "passed": False,
            "output_type": None,
            "n_rows": None,
            "error_type": type(err).__name__,
            "failure_cases_type": None,
            "forced_to_pandas": False,
            "message": str(err).split("\n")[0][:240],
        }


def pandas_schema(*, unique: bool = True, drop: bool = False, coerce: bool = False):
    return papd.DataFrameSchema(
        {
            "timestamp": papd.Column(papd.DateTime, unique=unique),
            "amount": papd.Column(float, papd.Check.gt(0), coerce=coerce),
            "type": papd.Column(str, papd.Check.isin(FEED_TYPES)),
        },
        drop_invalid_rows=drop,
    )


def polars_schema(*, unique: bool = True, drop: bool = False, coerce: bool = False):
    return papl.DataFrameSchema(
        {
            "timestamp": papl.Column(pl.Datetime, unique=unique),
            "amount": papl.Column(pl.Float64, papl.Check.gt(0), coerce=coerce),
            "type": papl.Column(pl.String, papl.Check.isin(FEED_TYPES)),
        },
        drop_invalid_rows=drop,
    )


def pyarrow_schema(*, unique: bool = True, drop: bool = False):
    return papya.DataFrameSchema(
        {
            "timestamp": papya.Column(pa.timestamp("us"), unique=unique),
            "amount": papya.Column(pa.float64(), papya.Check.gt(0)),
            "type": papya.Column(pa.string(), papya.Check.isin(FEED_TYPES)),
        },
        drop_invalid_rows=drop,
    )


def ibis_schema(*, unique: bool = True, drop: bool = False, coerce: bool = False):
    return pai.DataFrameSchema(
        {
            "timestamp": pai.Column(dt.timestamp, unique=unique),
            "amount": pai.Column(dt.float64, pai.Check.gt(0), coerce=coerce),
            "type": pai.Column(dt.string, pai.Check.isin(FEED_TYPES)),
        },
        drop_invalid_rows=drop,
    )


def make_frames(rows: list[dict]) -> dict[str, Any]:
    pdf = pd.DataFrame(rows)
    pldf = pl.DataFrame(rows)
    table = pa.table(
        {
            "timestamp": pa.array([r["timestamp"] for r in rows], type=pa.timestamp("us")),
            "amount": pa.array([r["amount"] for r in rows], type=pa.float64()),
            "type": pa.array([r["type"] for r in rows], type=pa.string()),
        }
    )
    return {
        "pandas": pdf,
        "polars": pldf,
        "polars_lazy": pldf.lazy(),
        "pyarrow": table,
        "ibis": ibis.memtable(pdf),
    }


def run_toy_matrix() -> dict[str, Any]:
    frames = make_frames(TOY_ROWS)
    matrix: dict[str, Any] = {}
    for engine, frame in frames.items():
        matrix[engine] = {}
        for narwhals_on in (False, True):
            configure(narwhals=narwhals_on)
            tag = "narwhals" if narwhals_on else "native"
            if engine == "pandas":
                schema = pandas_schema()
                drop_schema = pandas_schema(drop=True)
            elif engine in ("polars", "polars_lazy"):
                schema = polars_schema()
                drop_schema = polars_schema(drop=True)
            elif engine == "pyarrow":
                schema = pyarrow_schema()
                drop_schema = pyarrow_schema(drop=True)
            else:
                schema = ibis_schema()
                drop_schema = ibis_schema(drop=True)

            failed = capture_validate(schema, frame, lazy=True)
            dropped = drop_schema.validate(frame, lazy=True)
            n_kept = nrows(dropped)
            matrix[engine][tag] = {
                "validate": failed,
                "drop_invalid_rows": {
                    "output_type": type_name(dropped),
                    "n_kept": n_kept,
                    "same_native_type": True,
                },
            }

            # Ibis Narwhals mixed-dtype SchemaErrors concat can raise RelationError.
            # Per-check failure_cases still stay in-engine — that is the talk's point.
            if engine == "ibis":
                amt_schema = pai.DataFrameSchema(
                    {"amount": pai.Column(dt.float64, pai.Check.gt(0))}
                )
                per_check = capture_validate(amt_schema, frame, lazy=True)
                matrix[engine][tag]["amount_failure_cases"] = per_check
    return matrix


def assert_toy_invariants(matrix: dict[str, Any]) -> list[str]:
    """Return a list of passed assertion names (raises on failure)."""
    passed: list[str] = []

    # Every engine drops the two typo rows and keeps the 90 ml breast-milk feed.
    for engine in ("pandas", "polars", "polars_lazy", "pyarrow", "ibis"):
        for tag in ("native", "narwhals"):
            kept = matrix[engine][tag]["drop_invalid_rows"]["n_kept"]
            assert kept == 1, f"{engine}/{tag} drop kept {kept}, expected 1"
        passed.append(f"drop_invalid_rows keeps 1 valid row on {engine}")

    # Native Ibis failure_cases are pulled into pandas; Narwhals keeps an Ibis table.
    native_ibis = matrix["ibis"]["native"]["amount_failure_cases"]
    nw_ibis = matrix["ibis"]["narwhals"]["amount_failure_cases"]
    assert native_ibis["failure_cases_type"] == "pandas.DataFrame", native_ibis
    assert native_ibis["forced_to_pandas"] is True
    assert nw_ibis["failure_cases_type"] == "ibis.Table", nw_ibis
    assert nw_ibis["forced_to_pandas"] is False
    passed.append("Ibis native failure_cases are pandas; Narwhals stays ibis.Table")

    # Polars failure_cases stay Polars frames (not forced to pandas).
    for tag in ("native", "narwhals"):
        fc = matrix["polars"][tag]["validate"]["failure_cases_type"]
        assert fc == "polars.DataFrame", fc
        assert matrix["polars"][tag]["validate"]["forced_to_pandas"] is False
    passed.append("Polars failure_cases stay polars.DataFrame")

    # PyArrow is served exclusively by the Narwhals backend (talk: 51 lines).
    pa_native = matrix["pyarrow"]["native"]["validate"]["failure_cases_type"]
    pa_nw = matrix["pyarrow"]["narwhals"]["validate"]["failure_cases_type"]
    assert pa_native == "pyarrow.Table" and pa_nw == "pyarrow.Table"
    passed.append("PyArrow failure_cases stay pyarrow.Table (Narwhals-only backend)")

    # drop_invalid_rows returns the same native type that was passed in.
    assert matrix["pandas"]["narwhals"]["drop_invalid_rows"]["output_type"] == "pandas.DataFrame"
    assert matrix["polars"]["narwhals"]["drop_invalid_rows"]["output_type"] == "polars.DataFrame"
    assert matrix["polars_lazy"]["narwhals"]["drop_invalid_rows"]["output_type"] == "polars.LazyFrame"
    assert matrix["pyarrow"]["narwhals"]["drop_invalid_rows"]["output_type"] == "pyarrow.Table"
    assert matrix["ibis"]["narwhals"]["drop_invalid_rows"]["output_type"] == "ibis.Table"
    passed.append("drop_invalid_rows unwraps to the native input type")
    return passed


def gap_uniqueness_not_dropped() -> dict[str, Any]:
    frames = make_frames(UNIQUE_ROWS)
    out: dict[str, Any] = {}
    for engine, schema_fn in (("pandas", pandas_schema), ("polars", polars_schema)):
        out[engine] = {}
        frame = frames[engine]
        for narwhals_on in (False, True):
            configure(narwhals=narwhals_on)
            dropped = schema_fn(drop=True).validate(frame, lazy=True)
            out[engine]["narwhals" if narwhals_on else "native"] = nrows(dropped)
    # Native drops uniqueness failures (keeps the single unique 8am row).
    # Narwhals documents the gap: uniqueness failures are not dropped.
    assert out["pandas"]["native"] == 1, out
    assert out["polars"]["native"] == 1, out
    assert out["pandas"]["narwhals"] == 3, out
    assert out["polars"]["narwhals"] == 3, out
    return {
        "input_rows": 3,
        "native_kept": out["pandas"]["native"],
        "narwhals_kept": out["pandas"]["narwhals"],
        "gap": "drop_invalid_rows does not remove uniqueness failures on Narwhals",
        "asserted": True,
        "by_engine": out,
    }


def gap_elementwise_udf_on_sql() -> dict[str, Any]:
    """Native Ibis can run an annotated element-wise UDF; Narwhals raises."""

    def amount_is_positive(value: float) -> bool:
        return value > 0

    tbl = ibis.memtable(pd.DataFrame({"amount": [90.0, -60.0, 120.0]}))
    result: dict[str, Any] = {}
    for narwhals_on in (False, True):
        configure(narwhals=narwhals_on)
        schema = pai.DataFrameSchema(
            {
                "amount": pai.Column(
                    dt.float64,
                    pai.Check(amount_is_positive, element_wise=True),
                )
            }
        )
        try:
            schema.validate(tbl, lazy=True)
            result["narwhals" if narwhals_on else "native"] = {"raised": False}
        except SchemaErrors as err:
            msg = str(err)
            result["narwhals" if narwhals_on else "native"] = {
                "raised": True,
                "error_type": "SchemaErrors",
                "mentions_element_wise_sql": "element_wise checks are not supported on SQL-lazy backends" in msg,
                "native_ran_udf": (not narwhals_on) and "failed element-wise validator" in msg,
            }
    native = result["native"]
    nw_res = result["narwhals"]
    assert native["raised"] and native.get("native_ran_udf"), native
    assert nw_res["raised"] and nw_res["mentions_element_wise_sql"], nw_res
    return {
        "gap": "element-wise Python UDFs raise on SQL engines under Narwhals; native Ibis runs them as UDFs",
        "asserted": True,
        "native": native,
        "narwhals": nw_res,
    }


def gap_coerce_noop_with_warning() -> dict[str, Any]:
    """Talk: column coerce is a no-op with warning on Polars / Ibis / PySpark."""
    str_rows = pd.DataFrame({"amount": ["90", "120", "80"]})
    result: dict[str, Any] = {}

    native_pl_schema = papl.DataFrameSchema(
        {"amount": papl.Column(pl.Float64, coerce=True)}
    )
    nw_pl_schema = papl.DataFrameSchema(
        {"amount": papl.Column(pl.Float64, coerce=True)}
    )
    nw_ib_schema = pai.DataFrameSchema(
        {"amount": pai.Column(dt.float64, coerce=True)}
    )

    configure(narwhals=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        native_pl = native_pl_schema.validate(pl.DataFrame(str_rows))
        result["polars_native"] = {
            "dtype": str(native_pl.schema["amount"]),
            "n_warnings": len(caught),
            "coerced": str(native_pl.schema["amount"]) == "Float64",
        }
    assert result["polars_native"]["coerced"] is True

    configure(narwhals=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            nw_pl_schema.validate(pl.DataFrame(str_rows))
            raised = False
            msg = ""
        except (SchemaError, SchemaErrors) as err:
            raised = True
            msg = str(err)
        warn_txt = " ".join(str(w.message) for w in caught)
        result["polars_narwhals"] = {
            "raised": raised,
            "coerce_warning": "coerce=True is not applied by the narwhals backend" in warn_txt,
            "wrong_datatype": "Float64" in msg and "String" in msg,
            "warning": warn_txt[:240],
        }
    assert result["polars_narwhals"]["coerce_warning"] is True
    assert result["polars_narwhals"]["raised"] is True

    configure(narwhals=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            nw_ib_schema.validate(ibis.memtable(str_rows))
            raised = False
            msg = ""
        except (SchemaError, SchemaErrors) as err:
            raised = True
            msg = str(err)
        warn_txt = " ".join(str(w.message) for w in caught)
        result["ibis_narwhals"] = {
            "raised": raised,
            "coerce_warning": "coerce=True is not applied by the narwhals backend" in warn_txt,
            "warning": warn_txt[:240],
        }
    assert result["ibis_narwhals"]["coerce_warning"] is True
    return {
        "gap": "column coerce is a no-op with warning on the Narwhals backend",
        "asserted": True,
        **result,
    }


def gap_pandas_still_eager() -> dict[str, Any]:
    """Talk: wrapping pandas in Narwhals lazy() does not make pandas lazy."""
    hits = {"pandas": 0, "polars": 0}

    def mark_pandas(series):
        hits["pandas"] += 1
        return series

    def mark_polars(series):
        hits["polars"] += 1
        return series

    pandas_q = (
        nw.from_native(pd.DataFrame({"x": [1, 2, 3]}))
        .lazy()
        .select(nw.col("x").map_batches(mark_pandas, return_dtype=nw.Int64))
    )
    pandas_hits_before_collect = hits["pandas"]
    pandas_q.collect()

    polars_q = nw.from_native(pl.DataFrame({"x": [1, 2, 3]}).lazy()).select(
        nw.col("x").map_batches(mark_polars, return_dtype=nw.Int64)
    )
    polars_hits_before_collect = hits["polars"]
    polars_q.collect()

    assert pandas_hits_before_collect == 1, pandas_hits_before_collect
    assert polars_hits_before_collect == 0, polars_hits_before_collect
    assert hits["polars"] == 1
    return {
        "gap": "wrapping pandas is still eager — Narwhals, not unicorns",
        "asserted": True,
        "pandas_map_batches_ran_before_collect": pandas_hits_before_collect == 1,
        "polars_map_batches_ran_before_collect": polars_hits_before_collect > 0,
        "polars_map_batches_ran_on_collect": hits["polars"] == 1,
    }


def gap_series_and_index_stay_native() -> dict[str, Any]:
    series = pd.Series([1, 2, 3], name="amount")
    frame = pd.DataFrame(
        {"amount": [1, 2, 3]},
        index=pd.MultiIndex.from_tuples(
            [(0, "a"), (1, "b"), (2, "c")], names=["i", "j"]
        ),
    )
    result: dict[str, Any] = {}
    for narwhals_on in (False, True):
        configure(narwhals=narwhals_on)
        ss = papd.SeriesSchema(int)
        series_backend = ss.get_backend(series).__class__
        df_schema = papd.DataFrameSchema(
            {"amount": papd.Column(int)},
            index=papd.MultiIndex(
                [papd.Index(int, name="i"), papd.Index(str, name="j")]
            ),
        )
        df_backend = df_schema.get_backend(frame).__class__
        out_s = ss.validate(series)
        out_df = df_schema.validate(frame)
        result["narwhals" if narwhals_on else "native"] = {
            "series_backend": f"{series_backend.__module__}.{series_backend.__name__}",
            "dataframe_backend": f"{df_backend.__module__}.{df_backend.__name__}",
            "series_ok": list(out_s) == [1, 2, 3],
            "multiindex_ok": list(out_df.index.names) == ["i", "j"],
        }
    native = result["native"]
    nw_res = result["narwhals"]
    assert "pandera.backends.pandas.array" in native["series_backend"]
    assert "pandera.backends.pandas.array" in nw_res["series_backend"]
    assert "pandera.backends.pandas.container" in native["dataframe_backend"]
    assert "pandera.backends.narwhals.container" in nw_res["dataframe_backend"]
    assert nw_res["multiindex_ok"] is True
    return {
        "gap": "Series schemas stay native; index/MultiIndex is handed back to pandas",
        "asserted": True,
        **result,
    }


def gap_pyspark_integer_vs_long_untested() -> dict[str, Any]:
    return {
        "gap": "PySpark IntegerType versus LongType needs a native dtype branch",
        "asserted": False,
        "tested": False,
        "reason": "no JVM / PySpark on this box; documented in the talk and pandera Narwhals dtype check",
    }


def main() -> int:
    print("Pandera feeding-log toy — native vs Narwhals backends")
    print("talk: Deepyaman Datta, PyData Global 2026")
    print(f"pandera set_config(use_narwhals_backend=...) / PANDERA_USE_NARWHALS_BACKEND")
    print()

    configure(narwhals=False)
    matrix = run_toy_matrix()
    toy_asserts = assert_toy_invariants(matrix)

    uniqueness = gap_uniqueness_not_dropped()
    elementwise = gap_elementwise_udf_on_sql()
    coerce = gap_coerce_noop_with_warning()
    eager = gap_pandas_still_eager()
    series_idx = gap_series_and_index_stay_native()
    pyspark_dtype = gap_pyspark_integer_vs_long_untested()

    for line in toy_asserts:
        print(f"  PASS  {line}")
    print(f"  PASS  uniqueness gap native_kept={uniqueness['native_kept']} narwhals_kept={uniqueness['narwhals_kept']}")
    print("  PASS  element-wise UDF raises on Ibis Narwhals, runs on native Ibis")
    print("  PASS  coerce=True warns and is a no-op on Narwhals Polars/Ibis")
    print("  PASS  pandas wrap is eager before collect; Polars stays lazy")
    print("  PASS  SeriesSchema stays pandas.array; DataFrame routes to narwhals")
    print("  SKIP  PySpark IntegerType vs LongType (no JVM on this box)")

    summary = {
        "talk": "Deepyaman Datta — One backend to validate them all — Pandera and Narwhals",
        "video": "https://www.youtube.com/watch?v=Z05Up_U4do0",
        "libraries": {
            "pandera": "0.37.1",
            "narwhals": "2.31.0",
            "polars": "2.2.0",
            "ibis": "12.0.0",
            "pyarrow": "26.0.1",
            "pandas": "3.1.2",
            "duckdb": "2.0.1",
        },
        "config_api": {
            "set_config": "pandera.set_config(use_narwhals_backend=True)",
            "env": "PANDERA_USE_NARWHALS_BACKEND=True",
            "imports": [
                "pandera.pandas",
                "pandera.polars",
                "pandera.ibis",
                "pandera.pyarrow",
            ],
        },
        "schema": {
            "timestamp": "unique",
            "amount": "float > 0",
            "type": "isin(['breast milk', 'formula'])",
        },
        "toy_rows": [
            {"timestamp": "2026-01-01T02:00:00", "amount": 90.0, "type": "breast milk"},
            {"timestamp": "2026-01-01T05:00:00", "amount": -60.0, "type": "formula"},
            {"timestamp": "2026-01-01T08:00:00", "amount": 120.0, "type": "beast milk"},
        ],
        "typos": ["-60 ml at 05:00", "beast milk"],
        "valid_row_kept_by_drop_invalid_rows": 1,
        "matrix": matrix,
        "invariants_passed": toy_asserts,
        "known_gaps": {
            "uniqueness_failures_not_dropped": uniqueness,
            "elementwise_python_udf_on_sql": elementwise,
            "coerce_noop_with_warning": coerce,
            "pandas_wrapping_still_eager": eager,
            "series_and_index_stay_native": series_idx,
            "pyspark_integer_vs_long": pyspark_dtype,
        },
        "talk_code_footprint": {
            "polars_native_lines": 2700,
            "ibis_native_lines": 2100,
            "pyspark_native_lines": 3300,
            "pyarrow_register_lines": 51,
            "datafusion_register_lines": 64,
            "builtin_checks_written_once": 14,
        },
    }
    path = ART / "level1_summary.json"
    path.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print()
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
