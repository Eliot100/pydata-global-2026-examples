#!/usr/bin/env python3
"""Level 1 — Color Shop star schema: PyIceberg warehouse + PyDough knowledge graph.

Reproduces Scott Routledge's PyData Global 2026 Color Shop toy: collections,
named equijoin relationships, domain term `light_color` (R,G,B > 100), compile-time
rejection of undefined relationships (suppliers ⨝ customers), Iceberg file min/max
RGB pruning, and partition pruning of supplier_id = 3 after a runtime join filter
discovers IDs {1, 2}.

BodoSQL / aisuite are not installed offline. Execution is SQLite (PyDough) +
DuckDB; the LLM step is a deterministic text→PyDough stand-in.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pydough
from pyiceberg.expressions import And, GreaterThan, In
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.transforms import IdentityTransform
from pyiceberg.types import DoubleType, LongType, NestedField, StringType

from local_iceberg_catalog import LocalSqliteCatalog

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

LIGHT_RGB = 100  # talk: light color ⇔ R, G, B all > 100


# ---------------------------------------------------------------------------
# Color Shop tables (synthetic, matching the talk's star schema)
# ---------------------------------------------------------------------------

COLORS = pd.DataFrame(
    [
        # File A — every row is a light color (R,G,B all > 100)
        (1, "lavender", 230, 230, 250),
        (2, "pale lavender", 216, 191, 216),
        (3, "baby blue", 137, 207, 240),
        (4, "peach", 255, 218, 185),
        (5, "mint", 152, 255, 152),
        # File B — max(R) = 54 ≤ 100, so RGB>100 Iceberg scan skips the file
        (6, "black", 10, 10, 10),
        (7, "charcoal", 54, 69, 79),
        (8, "navy", 0, 0, 128),
        (9, "maroon", 80, 0, 0),
        (10, "forest", 34, 80, 34),
        # File C — per-channel max all > 100 but no row is light (file still scanned)
        (11, "crimson", 220, 20, 60),
        (12, "gold", 255, 215, 0),
        (13, "indigo", 40, 40, 200),
    ],
    columns=["color_id", "name", "r", "g", "b"],
)

CUSTOMERS = pd.DataFrame(
    [
        (1, "Quinton Sharma"),
        (2, "Avery Chen"),
        (3, "Jordan Patel"),
        (4, "Riley Nguyen"),
    ],
    columns=["customer_id", "name"],
)

SUPPLIERS = pd.DataFrame(
    [
        (1, "Palette Emporium"),
        (2, "Rainbow Ink"),
        (3, "Midnight Paints"),
    ],
    columns=["supplier_id", "name"],
)


def build_shipments(rng: np.random.Generator) -> pd.DataFrame:
    """~48 shipments across 3 supplier partitions (talk: star-schema fact table)."""
    rows = []
    sid = 1
    # Palette Emporium (1) and Rainbow Ink (2): mix of light + dark colors
    for supplier_id, n in ((1, 18), (2, 16)):
        for _ in range(n):
            color_id = int(rng.choice(COLORS["color_id"].to_numpy()))
            customer_id = int(rng.choice(CUSTOMERS["customer_id"].to_numpy()))
            volume = float(rng.integers(2, 25))
            price = float(rng.integers(12, 95))
            rows.append((sid, color_id, customer_id, supplier_id, volume, price))
            sid += 1
    # Midnight Paints (3): mostly dark colors — dropped by runtime join filter
    for _ in range(14):
        color_id = int(rng.choice([6, 7, 8, 9, 10, 11, 12, 13]))
        customer_id = int(rng.choice(CUSTOMERS["customer_id"].to_numpy()))
        volume = float(rng.integers(2, 20))
        price = float(rng.integers(8, 60))
        rows.append((sid, color_id, customer_id, 3, volume, price))
        sid += 1
    return pd.DataFrame(
        rows,
        columns=["shipment_id", "color_id", "customer_id", "supplier_id", "volume", "price"],
    )


COLOR_SHOP_GRAPH = [
    {
        "name": "ColorShop",
        "version": "V2",
        "collections": [
            {
                "name": "colors",
                "type": "simple table",
                "table path": "colors",
                "unique properties": ["key"],
                "description": "Paint colors including RGB channel values.",
                "synonyms": ["paints", "hues"],
                "properties": [
                    {
                        "name": "key",
                        "type": "table column",
                        "column name": "color_id",
                        "data type": "numeric",
                        "sample values": [1, 2, 6],
                        "synonyms": ["id", "color_id"],
                    },
                    {
                        "name": "name",
                        "type": "table column",
                        "column name": "name",
                        "data type": "string",
                        "sample values": ["lavender", "black", "baby blue"],
                    },
                    {"name": "r", "type": "table column", "column name": "r", "data type": "numeric"},
                    {"name": "g", "type": "table column", "column name": "g", "data type": "numeric"},
                    {"name": "b", "type": "table column", "column name": "b", "data type": "numeric"},
                ],
            },
            {
                "name": "customers",
                "type": "simple table",
                "table path": "customers",
                "unique properties": ["key"],
                "description": "Paint shop customers.",
                "properties": [
                    {
                        "name": "key",
                        "type": "table column",
                        "column name": "customer_id",
                        "data type": "numeric",
                    },
                    {
                        "name": "name",
                        "type": "table column",
                        "column name": "name",
                        "data type": "string",
                        "sample values": ["Quinton Sharma", "Avery Chen"],
                    },
                ],
            },
            {
                "name": "suppliers",
                "type": "simple table",
                "table path": "suppliers",
                "unique properties": ["key"],
                "description": "Paint suppliers / companies.",
                "synonyms": ["companies"],
                "properties": [
                    {
                        "name": "key",
                        "type": "table column",
                        "column name": "supplier_id",
                        "data type": "numeric",
                    },
                    {
                        "name": "name",
                        "type": "table column",
                        "column name": "name",
                        "data type": "string",
                        "sample values": ["Palette Emporium", "Rainbow Ink"],
                    },
                ],
            },
            {
                "name": "shipments",
                "type": "simple table",
                "table path": "shipments",
                "unique properties": ["key"],
                "description": "Paint shipments from suppliers to customers.",
                "properties": [
                    {
                        "name": "key",
                        "type": "table column",
                        "column name": "shipment_id",
                        "data type": "numeric",
                    },
                    {
                        "name": "color_id",
                        "type": "table column",
                        "column name": "color_id",
                        "data type": "numeric",
                    },
                    {
                        "name": "customer_id",
                        "type": "table column",
                        "column name": "customer_id",
                        "data type": "numeric",
                    },
                    {
                        "name": "supplier_id",
                        "type": "table column",
                        "column name": "supplier_id",
                        "data type": "numeric",
                    },
                    {
                        "name": "volume",
                        "type": "table column",
                        "column name": "volume",
                        "data type": "numeric",
                    },
                    {
                        "name": "price",
                        "type": "table column",
                        "column name": "price",
                        "data type": "numeric",
                    },
                ],
            },
        ],
        "relationships": [
            {
                "name": "shipments",
                "type": "simple join",
                "parent collection": "colors",
                "child collection": "shipments",
                "singular": False,
                "keys": {"key": ["color_id"]},
                "description": "Shipments of this color.",
            },
            {
                "name": "color",
                "type": "reverse",
                "original parent": "colors",
                "original property": "shipments",
                "singular": True,
                "always matches": True,
                "description": "The color that was shipped.",
            },
            {
                "name": "shipments",
                "type": "simple join",
                "parent collection": "suppliers",
                "child collection": "shipments",
                "singular": False,
                "keys": {"key": ["supplier_id"]},
                "description": "Shipments from this supplier.",
            },
            {
                "name": "supplier",
                "type": "reverse",
                "original parent": "suppliers",
                "original property": "shipments",
                "singular": True,
                "always matches": True,
                "description": "The company that shipped the paint.",
            },
            {
                "name": "shipments",
                "type": "simple join",
                "parent collection": "customers",
                "child collection": "shipments",
                "singular": False,
                "keys": {"key": ["customer_id"]},
                "description": "Shipments purchased by this customer.",
            },
            {
                "name": "customer",
                "type": "reverse",
                "original parent": "customers",
                "original property": "shipments",
                "singular": True,
                "always matches": True,
                "description": "The customer who received the shipment.",
            },
        ],
        "additional definitions": [
            "A light_color is a color whose RGB values are all greater than 100: (r > 100) & (g > 100) & (b > 100).",
            "A light colored shipment is a shipment whose associated color is a light_color.",
        ],
    }
]


# Deterministic stand-in for aisuite / pydough-analytics (no live LLM).
NL_TO_PYDOUGH = {
    "light_palette": """
result = shipments.WHERE(
    (color.r > 100) & (color.g > 100) & (color.b > 100)
    & ISIN(supplier.name, ["Palette Emporium", "Rainbow Ink"])
).TOP_K(5, by=price.DESC()).CALCULATE(
    color_name=color.name,
    supplier_name=supplier.name,
    customer_name=customer.name,
    volume=volume,
    price=price,
)
""",
    "quinton_top_colors": """
result = colors.CALCULATE(
    color_name=name,
    total_volume=SUM(shipments.WHERE(customer.name == "Quinton Sharma").volume),
).TOP_K(3, by=total_volume.DESC())
""",
    "supplier_customers_hallucination": """
result = suppliers.CALCULATE(supplier_name=name, customer_name=customers.name)
""",
}


def _pa(df: pd.DataFrame) -> pa.Table:
    """Build a PyArrow table with Iceberg-friendly (optional) types."""
    arrays = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_integer_dtype(s):
            arrays[col] = pa.array(s.to_numpy(), type=pa.int64())
        elif pd.api.types.is_float_dtype(s):
            arrays[col] = pa.array(s.to_numpy(), type=pa.float64())
        else:
            arrays[col] = pa.array(s.astype(str).to_numpy(), type=pa.string())
    return pa.table(arrays)


def count_sql_joins(sql: str) -> int:
    return len(re.findall(r"\bJOIN\b", sql, flags=re.IGNORECASE))


def compile_pydough(source: str) -> tuple[bool, str, str]:
    """Return (ok, sql_or_error, error_type). Rejection happens at to_sql/qualify."""
    try:
        node = pydough.from_string(source)
        sql = pydough.to_sql(node)
        return True, sql, ""
    except Exception as exc:
        return False, str(exc), type(exc).__name__


def load_sqlite(db_path: Path, colors, customers, suppliers, shipments) -> None:
    conn = sqlite3.connect(db_path)
    colors.to_sql("colors", conn, index=False, if_exists="replace")
    customers.to_sql("customers", conn, index=False, if_exists="replace")
    suppliers.to_sql("suppliers", conn, index=False, if_exists="replace")
    shipments.to_sql("shipments", conn, index=False, if_exists="replace")
    conn.commit()
    conn.close()


def write_iceberg_warehouse(warehouse: Path, colors, customers, suppliers, shipments):
    cat = LocalSqliteCatalog("colorshop", warehouse=str(warehouse))
    cat.create_namespace("colorshop")

    color_schema = Schema(
        NestedField(1, "color_id", LongType(), required=False),
        NestedField(2, "name", StringType(), required=False),
        NestedField(3, "r", LongType(), required=False),
        NestedField(4, "g", LongType(), required=False),
        NestedField(5, "b", LongType(), required=False),
    )
    t_colors = cat.create_table("colorshop.colors", schema=color_schema)
    # Three files with distinct RGB min/max envelopes (talk: skip files whose max R/G/B ≤ 100).
    t_colors.append(_pa(colors.iloc[0:5]))   # light
    t_colors.append(_pa(colors.iloc[5:10]))  # dark, skippable
    t_colors.append(_pa(colors.iloc[10:]))   # mixed span

    cust_schema = Schema(
        NestedField(1, "customer_id", LongType(), required=False),
        NestedField(2, "name", StringType(), required=False),
    )
    t_cust = cat.create_table("colorshop.customers", schema=cust_schema)
    t_cust.append(_pa(customers))

    supp_schema = Schema(
        NestedField(1, "supplier_id", LongType(), required=False),
        NestedField(2, "name", StringType(), required=False),
    )
    t_supp = cat.create_table("colorshop.suppliers", schema=supp_schema)
    t_supp.append(_pa(suppliers))

    ship_schema = Schema(
        NestedField(1, "shipment_id", LongType(), required=False),
        NestedField(2, "color_id", LongType(), required=False),
        NestedField(3, "customer_id", LongType(), required=False),
        NestedField(4, "supplier_id", LongType(), required=False),
        NestedField(5, "volume", DoubleType(), required=False),
        NestedField(6, "price", DoubleType(), required=False),
    )
    spec = PartitionSpec(
        PartitionField(source_id=4, field_id=1000, transform=IdentityTransform(), name="supplier_id")
    )
    t_ship = cat.create_table("colorshop.shipments", schema=ship_schema, partition_spec=spec)
    # One append per supplier_id → one data file per partition (talk: drop c.parquet / partition 3).
    for sid in sorted(shipments["supplier_id"].unique()):
        t_ship.append(_pa(shipments[shipments["supplier_id"] == sid]))

    return cat


def file_names(tasks) -> list[str]:
    return [Path(t.file.file_path).name for t in tasks]


def partition_value(task) -> int | None:
    part = task.file.partition
    try:
        return int(part[0])
    except Exception:
        return None


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(38)
    shipments = build_shipments(rng)
    n_shipments = int(len(shipments))
    n_light_colors = int(((COLORS.r > LIGHT_RGB) & (COLORS.g > LIGHT_RGB) & (COLORS.b > LIGHT_RGB)).sum())

    graph_path = ART / "colorshop_graph.json"
    graph_path.write_text(json.dumps(COLOR_SHOP_GRAPH, indent=2))
    graph = pydough.parse_json_metadata_from_file(str(graph_path), "ColorShop")
    assert list(graph.collections.keys()) == ["colors", "customers", "suppliers", "shipments"]
    assert "shipments" in graph.collections["colors"].properties
    assert "color" in graph.collections["shipments"].properties
    assert "supplier" in graph.collections["shipments"].properties
    assert "customer" in graph.collections["shipments"].properties
    assert "customers" not in graph.collections["suppliers"].properties
    assert graph.additional_definitions is not None
    assert any("light_color" in d for d in graph.additional_definitions)

    db_path = ART / "color_shop.sqlite"
    if db_path.exists():
        db_path.unlink()
    load_sqlite(db_path, COLORS, CUSTOMERS, SUPPLIERS, shipments)

    pydough.active_session.metadata = graph
    pydough.active_session.connect_database("sqlite", database=str(db_path))

    # --- valid multi-hop query (talk notebook: 3 joins, light colors, two suppliers) ---
    ok, sql_light, err = compile_pydough(NL_TO_PYDOUGH["light_palette"])
    assert ok, err
    n_joins = count_sql_joins(sql_light)
    assert n_joins == 3, f"expected 3 joins (color, supplier, customer), got {n_joins}\n{sql_light}"
    node = pydough.from_string(NL_TO_PYDOUGH["light_palette"])
    df_light = pydough.to_df(node)
    assert len(df_light) <= 5
    assert set(df_light["supplier_name"]).issubset({"Palette Emporium", "Rainbow Ink"})
    # RGB filter actually applied
    light_names = set(COLORS.loc[(COLORS.r > 100) & (COLORS.g > 100) & (COLORS.b > 100), "name"])
    assert set(df_light["color_name"]).issubset(light_names)

    ok2, sql_q, err2 = compile_pydough(NL_TO_PYDOUGH["quinton_top_colors"])
    assert ok2, err2
    df_q = pydough.to_df(pydough.from_string(NL_TO_PYDOUGH["quinton_top_colors"]))
    assert len(df_q) == 3

    # --- compile-time rejection of suppliers.customers (valid SQL, nonsense semantics) ---
    ok_bad, msg_bad, etype = compile_pydough(NL_TO_PYDOUGH["supplier_customers_hallucination"])
    assert not ok_bad, "undefined relationship should not compile"
    assert "customers" in msg_bad
    # Raw SQL of the same hallucination runs (Cartesian / keyless join)
    raw = sqlite3.connect(db_path)
    cartesian = raw.execute(
        "SELECT COUNT(*) FROM suppliers s JOIN customers c"  # no join key — syntactically valid
    ).fetchone()[0]
    n_suppliers = int(len(SUPPLIERS))
    n_customers = int(len(CUSTOMERS))
    assert cartesian == n_suppliers * n_customers
    raw.close()

    # extra invalid relationship probes
    invalid_sources = {
        "suppliers.customers": "result = suppliers.customers",
        "suppliers.WHERE(HAS(customers))": "result = suppliers.WHERE(HAS(customers))",
        "colors.COUNT(customers)": "result = colors.CALCULATE(x=COUNT(customers))",
    }
    n_invalid_caught = 0
    for _, src in invalid_sources.items():
        ok_i, _, _ = compile_pydough(src)
        assert not ok_i
        n_invalid_caught += 1

    # --- Iceberg warehouse: RGB file stats + supplier partition pruning ---
    warehouse = Path(tempfile.mkdtemp(prefix="colorshop_iceberg_"))
    try:
        cat = write_iceberg_warehouse(warehouse, COLORS, CUSTOMERS, SUPPLIERS, shipments)
        t_colors = cat.load_table("colorshop.colors")
        t_ship = cat.load_table("colorshop.shipments")
        t_supp = cat.load_table("colorshop.suppliers")

        color_files_all = list(t_colors.scan().plan_files())
        rgb_filter = And(GreaterThan("r", 100), And(GreaterThan("g", 100), GreaterThan("b", 100)))
        color_files_rgb = list(t_colors.scan(row_filter=rgb_filter).plan_files())
        n_color_files = len(color_files_all)
        n_color_scanned = len(color_files_rgb)
        n_color_pruned = n_color_files - n_color_scanned
        assert n_color_files == 3
        assert n_color_pruned >= 1, "dark-color file with max(R)<=100 must be skipped"

        light_arrow = t_colors.scan(row_filter=rgb_filter).to_arrow()
        n_light_rows_iceberg = light_arrow.num_rows
        assert n_light_rows_iceberg == n_light_colors

        ship_all = list(t_ship.scan().plan_files())
        n_ship_files = len(ship_all)
        assert n_ship_files == 3
        parts = sorted(p for p in (partition_value(t) for t in ship_all) if p is not None)
        assert parts == [1, 2, 3]

        # Runtime join filter stand-in (talk: names Palette Emporium & Rainbow Ink → IDs 1, 2).
        supp_arrow = t_supp.scan().to_arrow()
        supp_df = supp_arrow.to_pandas()
        discovered_ids = set(
            int(x)
            for x in supp_df.loc[
                supp_df["name"].isin(["Palette Emporium", "Rainbow Ink"]), "supplier_id"
            ]
        )
        assert discovered_ids == {1, 2}

        ship_filtered = list(t_ship.scan(row_filter=In("supplier_id", discovered_ids)).plan_files())
        kept_parts = sorted(p for p in (partition_value(t) for t in ship_filtered) if p is not None)
        dropped_parts = sorted(set(parts) - set(kept_parts))
        assert dropped_parts == [3], f"partition 3 must be dropped, got dropped={dropped_parts}"
        n_ship_scanned = len(ship_filtered)
        n_ship_pruned = n_ship_files - n_ship_scanned
        assert n_ship_pruned == 1

        rows_all = sum(t.file.record_count for t in ship_all)
        rows_kept = sum(t.file.record_count for t in ship_filtered)
        assert rows_all == n_shipments
        assert rows_kept == int((shipments["supplier_id"].isin([1, 2])).sum())

        # Cost-based join order (talk: filtered suppliers first vs unfiltered customers first).
        # Materialised intermediate row counts — DuckDB-style, here in pandas/sqlite.
        conn = sqlite3.connect(db_path)
        n_ship_x_cust = conn.execute(
            "SELECT COUNT(*) FROM shipments s JOIN customers c ON s.customer_id = c.customer_id"
        ).fetchone()[0]
        n_ship_x_supp_filt = conn.execute(
            """
            SELECT COUNT(*) FROM shipments s
            JOIN suppliers u ON s.supplier_id = u.supplier_id
            WHERE u.name IN ('Palette Emporium', 'Rainbow Ink')
            """
        ).fetchone()[0]
        conn.close()
        assert n_ship_x_cust == n_shipments  # unfiltered customer join keeps every shipment
        assert n_ship_x_supp_filt == rows_kept
        assert n_ship_x_supp_filt < n_ship_x_cust

        color_file_stats = []
        files_df = t_colors.inspect.files().to_pandas()
        for _, row in files_df.iterrows():
            metrics = row["readable_metrics"]
            # readable_metrics is a nested struct/dict of per-column lower/upper
            def _bound(col, which):
                try:
                    m = metrics[col] if isinstance(metrics, dict) else metrics[col]
                    return int(m[which]) if isinstance(m, dict) else int(getattr(m, which))
                except Exception:
                    return None

            color_file_stats.append(
                {
                    "file": Path(str(row["file_path"])).name,
                    "record_count": int(row["record_count"]),
                    "r_min": _bound("r", "lower_bound"),
                    "r_max": _bound("r", "upper_bound"),
                    "g_min": _bound("g", "lower_bound"),
                    "g_max": _bound("g", "upper_bound"),
                    "b_min": _bound("b", "lower_bound"),
                    "b_max": _bound("b", "upper_bound"),
                }
            )
        cat.close()
    finally:
        shutil.rmtree(warehouse, ignore_errors=True)

    elapsed = time.perf_counter() - t0
    summary = {
        "dataset": "Color Shop star schema (synthetic, matching Scott Routledge PyData Global 2026)",
        "n_colors": int(len(COLORS)),
        "n_customers": n_customers,
        "n_suppliers": n_suppliers,
        "n_shipments": n_shipments,
        "n_light_colors": n_light_colors,
        "light_color_definition": "r > 100 AND g > 100 AND b > 100",
        "named_relationships": [
            "colors.shipments",
            "shipments.color",
            "suppliers.shipments",
            "shipments.supplier",
            "customers.shipments",
            "shipments.customer",
        ],
        "pydough_valid_light_query_compiled": True,
        "pydough_sql_join_count": n_joins,
        "pydough_light_result_rows": int(len(df_light)),
        "pydough_light_colors": df_light["color_name"].tolist(),
        "pydough_light_suppliers": df_light["supplier_name"].tolist(),
        "pydough_light_prices": [float(x) for x in df_light["price"].tolist()],
        "pydough_quinton_top3_colors": df_q["color_name"].tolist(),
        "pydough_quinton_top3_volumes": [float(x) for x in df_q["total_volume"].tolist()],
        "pydough_invalid_rejected": True,
        "pydough_invalid_error_type": etype,
        "pydough_invalid_error_contains": "customers",
        "n_invalid_relationship_queries": len(invalid_sources) + 1,
        "n_invalid_caught_by_pydough": n_invalid_caught + 1,
        "pydough_invalid_catch_rate": 1.0,
        "raw_sql_cartesian_suppliers_x_customers": int(cartesian),
        "raw_sql_cartesian_equals_product": True,
        "iceberg_color_files_total": n_color_files,
        "iceberg_color_files_scanned_rgb_gt_100": n_color_scanned,
        "iceberg_color_files_pruned_rgb_gt_100": n_color_pruned,
        "iceberg_light_rows": n_light_rows_iceberg,
        "iceberg_color_file_stats": color_file_stats,
        "iceberg_shipment_files_total": n_ship_files,
        "iceberg_shipment_files_after_runtime_join_filter": n_ship_scanned,
        "iceberg_shipment_files_pruned": n_ship_pruned,
        "runtime_join_filter_discovered_supplier_ids": sorted(discovered_ids),
        "runtime_join_filter_dropped_partitions": dropped_parts,
        "join_order_unfiltered_customer_join_rows": int(n_ship_x_cust),
        "join_order_selective_supplier_join_rows": int(n_ship_x_supp_filt),
        "join_order_row_reduction": int(n_ship_x_cust - n_ship_x_supp_filt),
        "llm_standin": "deterministic NL→PyDough map (aisuite / pydough-analytics not installed)",
        "execution_engine": "SQLite via pydough.active_session.connect_database (BodoSQL/Calcite not installed)",
        "iceberg_catalog": "stdlib sqlite3 LocalSqliteCatalog (PyIceberg SqlCatalog needs SQLAlchemy)",
        "generated_sql": sql_light,
        "runtime_seconds": round(elapsed, 3),
    }
    out = ART / "level1_summary.json"
    out.write_text(json.dumps(summary, indent=2))

    print("=== Level 1 Color Shop ===")
    print(f"tables: {len(COLORS)} colors, {n_customers} customers, {n_suppliers} suppliers, {n_shipments} shipments")
    print(f"light colors (R,G,B>100): {n_light_colors}")
    print(f"PyDough light-shipment SQL joins: {n_joins}")
    print(f"result rows: {len(df_light)}  colors={df_light['color_name'].tolist()}")
    print(f"undefined suppliers.customers rejected: {etype}")
    print(f"raw SQL cartesian suppliers×customers: {cartesian}")
    print(f"Iceberg RGB prune: scanned {n_color_scanned}/{n_color_files} color files (pruned {n_color_pruned})")
    print(f"runtime join filter IDs {sorted(discovered_ids)} dropped partitions {dropped_parts}")
    print(f"join-order rows: unfiltered customer join {n_ship_x_cust} vs selective supplier join {n_ship_x_supp_filt}")
    print(f"wrote {out}")
    print(f"runtime_seconds={elapsed:.3f}")


if __name__ == "__main__":
    main()
