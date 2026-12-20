"""Polars lazy Data Explorer: first 100 rows × 50 columns.

Talk: lazy loading so a web Passenger app can preview parquet/CSV/VCF
without pulling the whole file into RAM. pysam is not installed on this
box; VCF preview uses the stdlib. Unix permissions and configured roots
are still enforced (see security.confine_path).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

PREVIEW_ROWS = 100
PREVIEW_COLS = 50
VCF_EXTS = {".vcf", ".vcf.gz"}


def _limit_cols(names: list[str]) -> list[str]:
    return list(names)[:PREVIEW_COLS]


def preview_tabular(path: Path, *, n_rows: int = PREVIEW_ROWS, n_cols: int = PREVIEW_COLS) -> dict[str, Any]:
    suffix = path.suffix.lower()
    name = path.name.lower()
    if suffix == ".parquet" or name.endswith(".parquet"):
        lf = pl.scan_parquet(str(path))
        engine = "polars.scan_parquet"
    elif suffix in {".csv", ".tsv"} or name.endswith(".csv") or name.endswith(".tsv"):
        sep = "\t" if suffix == ".tsv" or name.endswith(".tsv") else ","
        lf = pl.scan_csv(str(path), separator=sep, infer_schema_length=1000)
        engine = "polars.scan_csv"
    else:
        raise ValueError(f"unsupported tabular format: {path.suffix}")

    schema = lf.collect_schema()
    all_cols = list(schema.names())
    cols = all_cols[:n_cols]
    df = lf.select(cols).head(n_rows).collect()
    dtypes = [str(dt) for dt in df.dtypes]
    return {
        "path": str(path),
        "engine": engine,
        "n_rows_preview": int(df.height),
        "n_cols_preview": int(df.width),
        "n_cols_file": int(len(all_cols)),
        "columns": cols,
        "dtypes": dtypes,
        "rows": df.to_dicts(),
        "lazy": True,
        "row_cap": n_rows,
        "col_cap": n_cols,
    }


def preview_vcf(path: Path, *, n_rows: int = PREVIEW_ROWS, n_cols: int = PREVIEW_COLS) -> dict[str, Any]:
    """Minimal VCF viewer (pysam is not installed on this box)."""
    import gzip

    opener = gzip.open if str(path).endswith(".gz") else open
    headers: list[str] = []
    cols: list[str] | None = None
    rows: list[dict[str, str]] = []
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("##"):
                if len(headers) < 40:
                    headers.append(line[2:].rstrip())
                continue
            if line.startswith("#CHROM") or line.startswith("#chrom"):
                cols = line[1:].rstrip().split("\t")[:n_cols]
                continue
            if cols is None:
                continue
            parts = line.rstrip("\n").split("\t")[: len(cols)]
            rec = {cols[i]: (parts[i] if i < len(parts) else "") for i in range(len(cols))}
            rows.append(rec)
            if len(rows) >= n_rows:
                break
    if cols is None:
        raise ValueError("not a VCF (missing #CHROM header)")
    return {
        "path": str(path),
        "engine": "stdlib.vcf (pysam not installed)",
        "n_rows_preview": len(rows),
        "n_cols_preview": len(cols),
        "n_cols_file": len(cols),
        "columns": cols,
        "dtypes": ["str"] * len(cols),
        "rows": rows,
        "headers": headers,
        "lazy": True,
        "row_cap": n_rows,
        "col_cap": n_cols,
    }


def preview_file(path: Path, *, n_rows: int = PREVIEW_ROWS, n_cols: int = PREVIEW_COLS) -> dict[str, Any]:
    name = path.name.lower()
    if name.endswith(".vcf") or name.endswith(".vcf.gz"):
        return preview_vcf(path, n_rows=n_rows, n_cols=n_cols)
    return preview_tabular(path, n_rows=n_rows, n_cols=n_cols)
