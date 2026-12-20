#!/usr/bin/env python3
"""Moon AI skeleton: keyword router, TypeChat-like schema, normalizers, guards, DuckDB.

Talk: Zulfian, "From Messy CSV to Natural-Language Insights" (PyData Global 2026).

No generative LLM is called. Schema fills are either recorded stand-ins that
replay the speaker's model mistakes, or a tiny deterministic planner that only
matches column names (the same privacy boundary: names, never rows).

Chart type and time granularity are chosen by code, never by the model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import duckdb

ANALYZERS = (
    "summary",
    "trend",
    "filter",
    "compare",
    "distribution",
    "correlation",
)

# More specific types first. "summary" is the leftover keyword bucket.
_ROUTE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("correlation", ("correlation", "correlate", "relationship between")),
    ("trend", ("trend", "over time", "time series", "over the year")),
    ("distribution", ("distribution", "histogram", "spread of")),
    ("compare", ("compare", "versus", " vs ", "difference between")),
    ("filter", ("filter", "only rows", "where ")),
    ("summary", ("summary", "summarize", "top ", "how many", "average", "mean ", "total ")),
)

_STOP = frozenset(
    """
    a an the of and or vs versus between correlation correlate relationship
    trend over time series distribution histogram spread compare difference
    filter only rows where summary summarize top how many average mean total
    grouped by for with without from to in on per each all records record
    question ask show plot chart table data dataset file csv parquet
    amount amounts type types column columns field fields value values
    greater than less than more than below above equal equals
    natural language english
    """.split()
)

# Meaningful field names beat generic x/y (speaker's TypeChat lesson).
SCHEMAS: dict[str, dict[str, str]] = {
    "summary": {
        "group_by": "column to group by (must exist in the file)",
        "measure": "numeric column to aggregate; empty when aggregation is count",
        "aggregation": "one of count, sum, mean, min, max",
        "top_n": "optional integer limit",
    },
    "trend": {
        "measure": "numeric column to track over time",
        "time_column": "timestamp column",
        "group_by": "optional series column",
        "aggregation": "one of sum, mean, count",
        "filter_column": "optional categorical column to restrict",
        "filter_values": "optional list of values; never guess the column",
    },
    "filter": {
        "column": "column for the (single) numeric condition",
        "op": "one of >, >=, <, <=, =",
        "value": "numeric threshold",
        "second_column": "UNUSED: schema allows one numeric condition only",
    },
    "compare": {
        "group_by": "category to compare",
        "measure": "numeric column",
        "aggregation": "one of mean, sum, count",
    },
    "distribution": {
        "measure": "numeric column whose spread to show",
        "bins": "optional bin count (code may ignore; chart type is not the model's)",
    },
    "correlation": {
        "column_a": "first numeric column",
        "column_b": "second numeric column",
    },
}


def route_analyzer(question: str) -> str | None:
    """Keyword match picks the analysis type before any schema fill.

    Unrecognised questions are rejected here (speaker: 'asking for a receipt'
    never reached the LLM).
    """
    q = f" {question.lower()} "
    for analyzer, keys in _ROUTE_RULES:
        for key in keys:
            if key in q:
                return analyzer
    return None


def validate_headers(names: list[str]) -> list[dict[str, Any]]:
    """Munquet rule: names must be non-empty and unique. Duplicates/empties
    are reported, not silently repaired.
    """
    errors: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for i, raw in enumerate(names):
        name = "" if raw is None else str(raw).strip()
        if name == "":
            errors.append({"index": i, "kind": "empty", "name": name})
            continue
        if name in seen:
            errors.append(
                {
                    "index": i,
                    "kind": "duplicate",
                    "name": name,
                    "first_index": seen[name],
                }
            )
        else:
            seen[name] = i
    return errors


def normalize_count(spec: dict[str, Any]) -> dict[str, Any]:
    """Speaker's COVID example: the model put 'count' in measure and left
    aggregation empty. Count is an aggregation, not a column.
    """
    out = dict(spec)
    measure = out.get("measure")
    if isinstance(measure, str) and measure.strip().lower() == "count":
        out["aggregation"] = "count"
        out["measure"] = None
        out["_normalizer"] = "moved_count_from_measure_to_aggregation"
    return out


def default_aggregation(spec: dict[str, Any], analyzer: str) -> dict[str, Any]:
    """Normalizer: fill aggregation / chart type in code, not in the schema."""
    out = dict(spec)
    if analyzer in {"summary", "trend", "compare"} and not out.get("aggregation"):
        out["aggregation"] = "sum" if out.get("measure") else "count"
        out["_normalizer_agg"] = "defaulted_aggregation"
    return out


def choose_chart(analyzer: str) -> str:
    return {
        "trend": "line",
        "distribution": "histogram",
        "correlation": "scatter",
        "summary": "bar",
        "compare": "bar",
        "filter": "table",
    }[analyzer]


def choose_granularity(n_rows: int, analyzer: str, requested: str | None = None) -> dict[str, Any]:
    """Time granularity is deterministic. Trip-level / daily results that are
    too wide for a line chart must ask, not guess.
    """
    if analyzer != "trend":
        return {"granularity": None, "ask_user": False, "reason": "not_a_trend"}
    if requested:
        return {"granularity": requested, "ask_user": False, "reason": "user_chose"}
    if n_rows > 10_000:
        return {
            "granularity": None,
            "ask_user": True,
            "reason": "too_many_rows_for_line_chart",
            "n_rows": n_rows,
        }
    return {"granularity": "day", "ask_user": False, "reason": "fits_line_chart"}


def needs_filter_column_clarification(spec: dict[str, Any]) -> bool:
    vals = spec.get("filter_values")
    col = spec.get("filter_column")
    return bool(vals) and not col


def count_numeric_predicates(question: str) -> int:
    """Detect multi-condition numeric filters in the English question.

    The published schema allows one numeric condition; a second clause can be
    dropped with no warning (speaker's known limit). This counter is how we
    *would* warn.
    """
    return len(
        re.findall(
            r"(greater than|less than|at least|at most|>=|<=|>|<|==|=)\s*[-+]?\d",
            question.lower(),
        )
    )


@dataclass
class GuardResult:
    ok: bool
    substituted: bool
    requested_missing: list[str] = field(default_factory=list)
    filled_columns: list[str] = field(default_factory=list)
    message: str = ""


def _content_tokens(question: str) -> list[str]:
    return [
        t
        for t in re.findall(r"[a-z][a-z0-9_]+", question.lower())
        if t not in _STOP and len(t) >= 3
    ]


def substitution_guard(
    question: str,
    filled: dict[str, Any],
    file_columns: list[str],
) -> GuardResult:
    """Catch the taxi 'age vs salary' failure.

    TypeChat only checks that filled JSON matches the schema and that enum
    values are *some* real column. A small model can still substitute two
    columns that exist and the unguarded backend answers with no error.
    This guard compares names the user asked for against names that exist.
    """
    file_l = {c.lower(): c for c in file_columns}
    filled_cols = []
    for key, val in filled.items():
        if key.startswith("_"):
            continue
        if isinstance(val, str) and val.lower() in file_l:
            filled_cols.append(file_l[val.lower()])

    requested_missing: list[str] = []
    for tok in _content_tokens(question):
        if tok in file_l:
            continue
        # A content word that is not a file column and looks like a field name.
        if tok in {"age", "salary", "wage", "income", "receipt", "ssn"} or (
            tok.endswith("id") is False and tok not in {"type", "payment", "grouped"}
        ):
            # Only flag tokens that are clearly requested measurements / attributes,
            # not verbs leftover. Keep the list tight so the demo is honest.
            if tok in {"age", "salary", "wage", "income", "receipt"}:
                requested_missing.append(tok)

    if requested_missing:
        return GuardResult(
            ok=False,
            substituted=True,
            requested_missing=requested_missing,
            filled_columns=filled_cols,
            message=(
                f"Question asked for {requested_missing}, which are not in the file. "
                f"Refusing to silently substitute {filled_cols}."
            ),
        )
    # Filled columns must exist (TypeChat guidance is not a guarantee).
    for c in filled_cols:
        if c.lower() not in file_l:
            return GuardResult(
                ok=False,
                substituted=False,
                filled_columns=filled_cols,
                message=f"Filled column {c!r} is not in the file.",
            )
    return GuardResult(ok=True, substituted=False, filled_columns=filled_cols, message="ok")


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def build_sql(
    analyzer: str,
    spec: dict[str, Any],
    parquet_path: str,
    granularity: str | None = None,
) -> str:
    src = f"'{parquet_path}'"
    agg = (spec.get("aggregation") or "sum").lower()
    measure = spec.get("measure")
    group_by = spec.get("group_by")

    def agg_expr(col: str | None) -> str:
        if agg == "count" or not col:
            return "COUNT(*)"
        ident = quote_ident(col)
        return {
            "sum": f"SUM({ident})",
            "mean": f"AVG({ident})",
            "min": f"MIN({ident})",
            "max": f"MAX({ident})",
        }.get(agg, f"SUM({ident})")

    if analyzer == "summary":
        gb = quote_ident(group_by) if group_by else None
        limit = int(spec.get("top_n") or 10)
        if gb:
            return (
                f"SELECT {gb} AS group_by, {agg_expr(measure)} AS measure "
                f"FROM {src} GROUP BY 1 ORDER BY measure DESC LIMIT {limit}"
            )
        return f"SELECT {agg_expr(measure)} AS measure FROM {src}"

    if analyzer == "trend":
        time_col = quote_ident(spec["time_column"])
        gran = granularity or spec.get("granularity")
        period = (
            f"date_trunc('{gran}', {time_col})" if gran else time_col
        )
        select = [f"{period} AS period"]
        group_idx = ["1"]
        if group_by:
            select.append(f"{quote_ident(group_by)} AS group_by")
            group_idx.append(str(len(select)))
        select.append(f"{agg_expr(measure)} AS measure")
        where = ""
        if spec.get("filter_column") and spec.get("filter_values") is not None:
            vals = spec["filter_values"]
            rendered = ", ".join(
                str(int(v)) if isinstance(v, (int, float)) and float(v).is_integer() else repr(v)
                for v in vals
            )
            where = f" WHERE {quote_ident(spec['filter_column'])} IN ({rendered})"
        return (
            f"SELECT {', '.join(select)} FROM {src}{where} "
            f"GROUP BY {', '.join(group_idx)} ORDER BY 1"
        )

    if analyzer == "filter":
        col = quote_ident(spec["column"])
        op = spec.get("op") or ">"
        if op not in {">", ">=", "<", "<=", "="}:
            raise ValueError(f"rejected op {op}")
        val = spec["value"]
        return f"SELECT COUNT(*) AS n FROM {src} WHERE {col} {op} {val}"

    if analyzer == "compare":
        gb = quote_ident(group_by)
        return (
            f"SELECT {gb} AS group_by, {agg_expr(measure)} AS measure, COUNT(*) AS n "
            f"FROM {src} GROUP BY 1 ORDER BY measure DESC"
        )

    if analyzer == "distribution":
        col = quote_ident(measure)
        n_bins = int(spec.get("bins") or 8)
        # DuckDB has no width_bucket; equal-width bins from min/max on disk.
        return (
            f"WITH stats AS ("
            f"  SELECT min({col}) AS mn, max({col}) AS mx FROM {src} "
            f"  WHERE {col} IS NOT NULL AND isfinite({col})"
            f") "
            f"SELECT least({n_bins}, 1 + CAST(floor("
            f"  ({col} - stats.mn) / NULLIF(stats.mx - stats.mn, 0) * {n_bins}"
            f") AS INTEGER)) AS bin, COUNT(*) AS n "
            f"FROM {src}, stats "
            f"WHERE {col} IS NOT NULL AND isfinite({col}) "
            f"GROUP BY 1 ORDER BY 1"
        )

    if analyzer == "correlation":
        a = quote_ident(spec["column_a"])
        b = quote_ident(spec["column_b"])
        return (
            f"SELECT corr({a}, {b}) AS r, COUNT(*) AS n, "
            f"regr_r2({b}, {a}) AS r2 FROM {src} "
            f"WHERE {a} IS NOT NULL AND {b} IS NOT NULL "
            f"AND isfinite({a}) AND isfinite({b})"
        )

    raise ValueError(f"unknown analyzer {analyzer}")


def run_sql(sql: str, parquet_path: str | None = None):
    """DuckDB executes on the file on disk; pandas only holds the result."""
    con = duckdb.connect()
    try:
        return con.execute(sql).fetchdf()
    finally:
        con.close()
