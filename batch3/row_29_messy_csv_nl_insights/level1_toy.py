#!/usr/bin/env python3
"""Level 1 toy — messy CSV → Parquet (Munquet-style) + NL insight pipeline.

Talk: Zulfian, "From Messy CSV to Natural-Language Insights" (PyData Global 2026).

Munquet (Flathub; transcript also said Mooncake/Mancate) converts CSV to
Parquet with PyArrow after the user makes headers non-empty and unique.
NaN/Inf stay as data. Moon AI then: keyword-routes one of six analyzers,
fills a TypeChat JSON schema, runs deterministic normalizers, and lets
DuckDB compute on the file on disk.

This box has no Ollama and no generative LLM. Schema fills are recorded
stand-ins that replay the speaker's model mistakes.

Run: OMP_NUM_THREADS=3 /workspace/pydata-hackathon/.venv/bin/python level1_toy.py
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from nl_pipeline import (
    ANALYZERS,
    SCHEMAS,
    build_sql,
    choose_chart,
    count_numeric_predicates,
    needs_filter_column_clarification,
    normalize_count,
    default_aggregation,
    route_analyzer,
    run_sql,
    substitution_guard,
    validate_headers,
)

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

MESSY_CSV = ART / "messy_lab.csv"
CLEAN_CSV = ART / "lab_readings.csv"
PARQUET = ART / "lab_readings.parquet"

RAW_HEADERS = ["pressure [Pa]#", "", "temp_C", "temp_C", "batch", "reading_time"]
USER_HEADERS = ["pressure_PA", "humidity", "temp_C", "concentration", "batch", "reading_time"]

# Recorded TypeChat fills — labelled stand-ins, not an LLM.
RECORDED: dict[str, dict] = {
    "top 15 batches by how many records": {
        "group_by": "batch",
        "measure": "count",
        "aggregation": None,
        "top_n": 15,
    },
    "correlation between age and salary": {
        "column_a": "pressure_PA",
        "column_b": "concentration",
    },
    "trend of concentration over time grouped by batch 2 and 4": {
        "measure": "concentration",
        "time_column": "reading_time",
        "group_by": "batch",
        "aggregation": None,
        "filter_column": None,
        "filter_values": [2, 4],
    },
    "filter rows with concentration greater than 10 and temp_C less than 0": {
        "column": "concentration",
        "op": ">",
        "value": 10,
        # second numeric clause is dropped: schema allows one condition
    },
    "summary of mean concentration by batch": {
        "group_by": "batch",
        "measure": "concentration",
        "aggregation": "mean",
        "top_n": 10,
    },
    "distribution of temp_C": {
        "measure": "temp_C",
        "bins": 6,
    },
    "compare concentration by batch": {
        "group_by": "batch",
        "measure": "concentration",
        "aggregation": "mean",
    },
}


def write_messy_csv(path: Path, n: int = 48, seed: int = 29) -> dict:
    """Chemistry-style lab CSV: brackets/hash in a header, one empty name,
    a duplicated name, plus NaN and Inf values that must be kept.
    """
    rng = np.random.default_rng(seed)
    batches = np.array([1, 1, 2, 2, 2, 3, 4, 4, 5, 5], dtype=int)
    batch = rng.choice(batches, size=n, replace=True)
    pressure = rng.normal(101_325.0, 250.0, size=n)
    humidity = rng.uniform(30.0, 70.0, size=n)
    temp_c = rng.normal(21.0, 3.5, size=n)
    concentration = rng.uniform(0.05, 12.0, size=n)
    # Keep these as data, not errors (Munquet rule).
    pressure[0] = np.inf
    pressure[7] = np.inf
    pressure[3] = np.nan
    humidity[11] = np.nan
    temp_c[5] = -4.2
    concentration[5] = 0.02
    concentration[20] = 11.4
    times = np.array(
        [f"2023-01-{(i % 28) + 1:02d}T{i % 24:02d}:00:00" for i in range(n)]
    )

    lines = [",".join(RAW_HEADERS)]
    nan_rows = inf_rows = 0
    for i in range(n):
        def fmt(v: float) -> str:
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return "nan"
            if isinstance(v, float) and math.isinf(v):
                return "inf"
            return f"{v:.6g}"

        p, h = float(pressure[i]), float(humidity[i])
        if math.isnan(p) or math.isnan(h):
            nan_rows += 1
        if math.isinf(p) or math.isinf(h):
            inf_rows += 1
        lines.append(
            ",".join(
                [
                    fmt(p),
                    fmt(h),
                    f"{float(temp_c[i]):.6g}",
                    f"{float(concentration[i]):.6g}",
                    str(int(batch[i])),
                    times[i],
                ]
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "n_rows": n,
        "raw_headers": RAW_HEADERS,
        "n_empty_headers": sum(1 for h in RAW_HEADERS if h.strip() == ""),
        "n_duplicate_headers": 1,
        "header_with_brackets_hash": "pressure [Pa]#",
        "nan_rows_written": nan_rows,
        "inf_rows_written": inf_rows,
    }


def convert_munquet_style() -> dict:
    """Reject empty/duplicate headers, accept user edits, write Parquet via PyArrow."""
    raw_errors = validate_headers(RAW_HEADERS)
    assert any(e["kind"] == "empty" for e in raw_errors), raw_errors
    assert any(e["kind"] == "duplicate" and e["name"] == "temp_C" for e in raw_errors)

    clean_errors = validate_headers(USER_HEADERS)
    assert clean_errors == [], clean_errors

    # Rewrite with unique names, then let PyArrow parse (Inf/NaN stay floats).
    text = MESSY_CSV.read_text(encoding="utf-8")
    first, _, rest = text.partition("\n")
    CLEAN_CSV.write_text(",".join(USER_HEADERS) + "\n" + rest, encoding="utf-8")

    table = pacsv.read_csv(
        CLEAN_CSV,
        convert_options=pacsv.ConvertOptions(
            strings_can_be_null=True,
            null_values=["", "nan", "NaN", "null"],
        ),
    )
    # PyArrow CSV turns "inf" into a string unless the column is float; cast.
    col0 = table.column("pressure_PA")
    if not pa.types.is_floating(col0.type):
        pressure = []
        for v in col0.to_pylist():
            if v is None:
                pressure.append(None)
            else:
                s = str(v).strip().lower()
                if s in {"inf", "+inf", "infinity"}:
                    pressure.append(math.inf)
                elif s in {"-inf", "-infinity"}:
                    pressure.append(-math.inf)
                else:
                    pressure.append(float(v))
        table = table.set_column(
            0, "pressure_PA", pa.array(pressure, type=pa.float64())
        )
    pq.write_table(table, PARQUET, compression="zstd")

    back = pq.read_table(PARQUET)
    pressure = np.array(back.column("pressure_PA").to_pylist(), dtype=float)
    humidity = np.array(back.column("humidity").to_pylist(), dtype=float)
    n_inf = int(np.isinf(pressure).sum() + np.isinf(humidity).sum())
    n_nan = int(np.isnan(pressure).sum() + np.isnan(humidity).sum())
    assert n_inf >= 2, n_inf
    assert n_nan >= 2, n_nan
    return {
        "raw_header_errors": raw_errors,
        "user_headers": USER_HEADERS,
        "parquet": str(PARQUET.name),
        "parquet_rows": back.num_rows,
        "parquet_cols": back.num_columns,
        "n_inf_kept": n_inf,
        "n_nan_kept": n_nan,
        "pyarrow_version": pa.__version__,
    }


def run_nl_cases(parquet_path: Path, columns: list[str]) -> dict:
    """Replay recorded fills through route → normalize → guard → DuckDB."""
    cases = []
    for question, raw in RECORDED.items():
        analyzer = route_analyzer(question)
        assert analyzer is not None, question
        spec = dict(raw)
        spec = normalize_count(spec)
        spec = default_aggregation(spec, analyzer)
        chart = choose_chart(analyzer)
        clarify = needs_filter_column_clarification(spec)
        n_pred = count_numeric_predicates(question)
        dropped_clause = analyzer == "filter" and n_pred >= 2
        guard = substitution_guard(question, spec, columns)

        result_n = None
        sql = None
        unguarded_r = None
        status = "ok"
        if clarify:
            status = "clarify"
            message = (
                f"Filter values {spec.get('filter_values')} have no column. "
                "Use batch? (tool asks; it does not guess)"
            )
        elif not guard.ok:
            status = "guard_rejected"
            message = guard.message
            # Unguarded path: the speaker's backend would run this and answer.
            sql_u = build_sql(analyzer, spec, str(parquet_path))
            unguarded = run_sql(sql_u)
            if "r" in unguarded.columns:
                unguarded_r = float(unguarded["r"].iloc[0])
            result_n = int(len(unguarded))
        else:
            message = "executed"
            if dropped_clause:
                status = "executed_dropped_clause"
                message = (
                    f"Question has {n_pred} numeric predicates; schema kept 1 "
                    f"({spec.get('column')} {spec.get('op')} {spec.get('value')}) "
                    "and dropped the rest with no warning."
                )
            sql = build_sql(analyzer, spec, str(parquet_path))
            df = run_sql(sql)
            result_n = int(len(df))

        rec = {
            "question": question,
            "analyzer": analyzer,
            "raw_fill": raw,
            "normalized": {k: v for k, v in spec.items() if not str(k).startswith("_") or k == "_normalizer"},
            "normalizer_count_fix": spec.get("_normalizer"),
            "chart_type_by_code": chart,
            "clarify_filter_column": clarify,
            "numeric_predicates_in_question": n_pred,
            "dropped_numeric_clause": dropped_clause,
            "guard_ok": guard.ok,
            "guard_substituted": guard.substituted,
            "guard_missing": guard.requested_missing,
            "guard_filled_columns": guard.filled_columns,
            "status": status,
            "message": message,
            "result_n": result_n,
            "unguarded_corr": unguarded_r,
            "schema_field_names": list(SCHEMAS[analyzer].keys()),
        }
        cases.append(rec)

    # Receipt-style junk is rejected before any schema fill.
    junk_q = "please print a receipt"
    assert route_analyzer(junk_q) is None

    routed = {c["question"]: c["analyzer"] for c in cases}
    expected_route = {
        "top 15 batches by how many records": "summary",
        "correlation between age and salary": "correlation",
        "trend of concentration over time grouped by batch 2 and 4": "trend",
        "filter rows with concentration greater than 10 and temp_C less than 0": "filter",
        "summary of mean concentration by batch": "summary",
        "distribution of temp_C": "distribution",
        "compare concentration by batch": "compare",
    }
    assert routed == expected_route, routed

    count_case = next(c for c in cases if c["question"].startswith("top 15"))
    assert count_case["normalizer_count_fix"] == "moved_count_from_measure_to_aggregation"
    assert count_case["normalized"]["aggregation"] == "count"
    assert count_case["normalized"]["measure"] is None
    assert count_case["status"] == "ok"

    corr_case = next(c for c in cases if "age" in c["question"])
    assert corr_case["guard_ok"] is False
    assert corr_case["guard_substituted"] is True
    assert set(corr_case["guard_missing"]) == {"age", "salary"}
    assert corr_case["unguarded_corr"] is not None
    assert math.isfinite(corr_case["unguarded_corr"])

    trend_case = next(c for c in cases if c["question"].startswith("trend"))
    assert trend_case["clarify_filter_column"] is True
    assert trend_case["status"] == "clarify"

    filt_case = next(c for c in cases if c["question"].startswith("filter"))
    assert filt_case["dropped_numeric_clause"] is True
    assert filt_case["numeric_predicates_in_question"] == 2

    covered = sorted({c["analyzer"] for c in cases})
    assert set(covered) == set(ANALYZERS), covered

    return {
        "n_cases": len(cases),
        "analyzers_covered": covered,
        "junk_rejected_before_schema": junk_q,
        "cases": cases,
        "count_normalizer_fired": True,
        "silent_substitution_caught": True,
        "unguarded_would_return_corr": corr_case["unguarded_corr"],
        "clarify_on_filter_values_without_column": True,
        "multi_condition_filter_dropped_clause": True,
        "privacy_boundary": "only column names would reach an LLM; rows never leave disk",
        "llm_executed": False,
    }


def main() -> None:
    t0 = time.perf_counter()
    messy_meta = write_messy_csv(MESSY_CSV)
    convert_meta = convert_munquet_style()
    nl = run_nl_cases(PARQUET, USER_HEADERS)

    summary = {
        "talk": "Zulfian — From Messy CSV to Natural-Language Insights — PyData Global 2026",
        "llm_executed": False,
        "messy_csv": messy_meta,
        "munquet": convert_meta,
        "nl_pipeline": {
            k: v
            for k, v in nl.items()
            if k != "cases"
        },
        "nl_cases": nl["cases"],
        "runtime_s": None,
        "notes": {
            "munquet_name": "Munquet on Flathub; transcript said Mooncake/Mancate",
            "nan_inf_policy": "kept as data, not treated as conversion errors",
            "schema_lesson": "field names group_by/measure beat generic x/y",
            "chart_and_granularity": "chosen by code, not by the model",
        },
    }
    summary["runtime_s"] = round(time.perf_counter() - t0, 4)

    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("=== Level 1 toy: messy CSV → Parquet → NL pipeline ===")
    print(f"raw headers: {RAW_HEADERS}")
    print(f"header errors: {convert_meta['raw_header_errors']}")
    print(f"user headers: {USER_HEADERS}")
    print(
        f"parquet {convert_meta['parquet_rows']} rows × {convert_meta['parquet_cols']} cols; "
        f"kept inf={convert_meta['n_inf_kept']} nan={convert_meta['n_nan_kept']}"
    )
    print(f"analyzers covered: {nl['analyzers_covered']}")
    print("count normalizer: measure='count' → aggregation='count'")
    print(
        f"age vs salary: GUARD rejected substitution {nl['cases'][1]['guard_filled_columns']}; "
        f"unguarded corr={nl['unguarded_would_return_corr']:.4f}"
    )
    print("filter values without column: ASK (do not guess)")
    print("two numeric predicates: one clause dropped, no warning (known limit)")
    print(f"wrote {out}")
    print(f"runtime_s={summary['runtime_s']}")


if __name__ == "__main__":
    main()
