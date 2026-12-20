"""Local Iceberg catalog backed by stdlib sqlite3.

PyIceberg's SqlCatalog requires SQLAlchemy, which is not installed in this
offline venv. This catalog stores the same iceberg_tables / namespace rows in
SQLite and uses PyIceberg's MetastoreCatalog helpers so create/append/scan,
manifests, and file-level min/max stats are real Iceberg.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from pyiceberg.catalog import (
    LOCATION,
    WAREHOUSE_LOCATION,
    Catalog,
    MetastoreCatalog,
    PropertiesUpdateSummary,
)
from pyiceberg.exceptions import (
    CommitFailedException,
    NamespaceAlreadyExistsError,
    NoSuchNamespaceError,
    NoSuchTableError,
    TableAlreadyExistsError,
)
from pyiceberg.io import load_file_io
from pyiceberg.partitioning import UNPARTITIONED_PARTITION_SPEC, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.table import CommitTableResponse, Table, TableProperties
from pyiceberg.table.locations import load_location_provider
from pyiceberg.table.metadata import new_table_metadata
from pyiceberg.table.sorting import UNSORTED_SORT_ORDER, SortOrder
from pyiceberg.table.update import TableRequirement, TableUpdate
from pyiceberg.typedef import EMPTY_DICT, Identifier, Properties
from pyiceberg.view import View
from pyiceberg.view.metadata import ViewVersion

try:
    import pyarrow as pa
except ImportError:  # pragma: no cover
    pa = None  # type: ignore


class LocalSqliteCatalog(MetastoreCatalog):
    """SQLite-backed Iceberg catalog using the stdlib sqlite3 module."""

    def __init__(self, name: str, warehouse: str | Path, catalog_db: str | Path | None = None):
        warehouse = str(warehouse)
        if not warehouse.startswith("file:"):
            warehouse_uri = f"file://{warehouse}"
        else:
            warehouse_uri = warehouse
        super().__init__(name, **{WAREHOUSE_LOCATION: warehouse_uri})
        self._warehouse_path = warehouse[7:] if warehouse.startswith("file://") else warehouse
        Path(self._warehouse_path).mkdir(parents=True, exist_ok=True)
        db_path = Path(catalog_db) if catalog_db else Path(self._warehouse_path) / "catalog.sqlite"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS iceberg_tables (
                catalog_name TEXT NOT NULL,
                table_namespace TEXT NOT NULL,
                table_name TEXT NOT NULL,
                metadata_location TEXT,
                previous_metadata_location TEXT,
                iceberg_type TEXT DEFAULT 'TABLE',
                PRIMARY KEY (catalog_name, table_namespace, table_name)
            );
            CREATE TABLE IF NOT EXISTS iceberg_namespace_properties (
                catalog_name TEXT NOT NULL,
                namespace TEXT NOT NULL,
                property_key TEXT NOT NULL,
                property_value TEXT NOT NULL,
                PRIMARY KEY (catalog_name, namespace, property_key)
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def _ns(self, identifier: str | Identifier) -> str:
        return Catalog.namespace_to_string(Catalog.identifier_to_tuple(identifier))

    def create_table(
        self,
        identifier: str | Identifier,
        schema: Schema | Any,
        location: str | None = None,
        partition_spec: PartitionSpec = UNPARTITIONED_PARTITION_SPEC,
        sort_order: SortOrder = UNSORTED_SORT_ORDER,
        properties: Properties = EMPTY_DICT,
    ) -> Table:
        schema = self._convert_schema_if_needed(
            schema,
            int(properties.get(TableProperties.FORMAT_VERSION, TableProperties.DEFAULT_FORMAT_VERSION)),
        )
        namespace_identifier = Catalog.namespace_from(identifier)
        table_name = Catalog.table_name_from(identifier)
        if not self.namespace_exists(namespace_identifier):
            raise NoSuchNamespaceError(f"Namespace does not exist: {namespace_identifier}")
        namespace = Catalog.namespace_to_string(namespace_identifier)
        location = self._resolve_table_location(location, namespace, table_name)
        location_provider = load_location_provider(table_location=location, table_properties=properties)
        metadata_location = location_provider.new_table_metadata_file_location()
        metadata = new_table_metadata(
            location=location,
            schema=schema,
            partition_spec=partition_spec,
            sort_order=sort_order,
            properties=properties,
        )
        io = load_file_io(properties=self.properties, location=metadata_location)
        self._write_metadata(metadata, io, metadata_location)
        try:
            self._conn.execute(
                """
                INSERT INTO iceberg_tables
                    (catalog_name, table_namespace, table_name, metadata_location, previous_metadata_location, iceberg_type)
                VALUES (?, ?, ?, ?, NULL, 'TABLE')
                """,
                (self.name, namespace, table_name, metadata_location),
            )
            self._conn.commit()
        except sqlite3.IntegrityError as exc:
            raise TableAlreadyExistsError(f"Table {namespace}.{table_name} already exists") from exc
        return self.load_table(identifier)

    def create_table_transaction(self, *args, **kwargs):
        return super().create_table_transaction(*args, **kwargs)

    def load_table(self, identifier: str | Identifier) -> Table:
        namespace = Catalog.namespace_to_string(Catalog.namespace_from(identifier))
        table_name = Catalog.table_name_from(identifier)
        row = self._conn.execute(
            """
            SELECT metadata_location FROM iceberg_tables
            WHERE catalog_name=? AND table_namespace=? AND table_name=?
            """,
            (self.name, namespace, table_name),
        ).fetchone()
        if not row or not row[0]:
            raise NoSuchTableError(f"Table does not exist: {namespace}.{table_name}")
        metadata_location = row[0]
        io = load_file_io(properties=self.properties, location=metadata_location)
        from pyiceberg.serializers import FromInputFile

        file = io.new_input(metadata_location)
        metadata = FromInputFile.table_metadata(file)
        return Table(
            identifier=Catalog.identifier_to_tuple(namespace) + (table_name,),
            metadata=metadata,
            metadata_location=metadata_location,
            io=self._load_file_io(metadata.properties, metadata_location),
            catalog=self,
        )

    def table_exists(self, identifier: str | Identifier) -> bool:
        try:
            self.load_table(identifier)
            return True
        except NoSuchTableError:
            return False

    def register_table(self, identifier: str | Identifier, metadata_location: str, overwrite: bool = False) -> Table:
        if overwrite:
            raise NotImplementedError("`overwrite` isn't supported")
        namespace = Catalog.namespace_to_string(Catalog.namespace_from(identifier))
        table_name = Catalog.table_name_from(identifier)
        if not self.namespace_exists(namespace):
            raise NoSuchNamespaceError(f"Namespace does not exist: {namespace}")
        try:
            self._conn.execute(
                """
                INSERT INTO iceberg_tables
                    (catalog_name, table_namespace, table_name, metadata_location, iceberg_type)
                VALUES (?, ?, ?, ?, 'TABLE')
                """,
                (self.name, namespace, table_name, metadata_location),
            )
            self._conn.commit()
        except sqlite3.IntegrityError as exc:
            raise TableAlreadyExistsError(f"Table {namespace}.{table_name} already exists") from exc
        return self.load_table(identifier)

    def drop_table(self, identifier: str | Identifier) -> None:
        namespace = Catalog.namespace_to_string(Catalog.namespace_from(identifier))
        table_name = Catalog.table_name_from(identifier)
        cur = self._conn.execute(
            "DELETE FROM iceberg_tables WHERE catalog_name=? AND table_namespace=? AND table_name=?",
            (self.name, namespace, table_name),
        )
        self._conn.commit()
        if cur.rowcount < 1:
            raise NoSuchTableError(f"Table does not exist: {namespace}.{table_name}")

    def rename_table(self, from_identifier: str | Identifier, to_identifier: str | Identifier) -> Table:
        raise NotImplementedError("rename_table is not used in this demo")

    def commit_table(
        self, table: Table, requirements: tuple[TableRequirement, ...], updates: tuple[TableUpdate, ...]
    ) -> CommitTableResponse:
        table_identifier = table.name()
        namespace = Catalog.namespace_to_string(Catalog.namespace_from(table_identifier))
        table_name = Catalog.table_name_from(table_identifier)
        try:
            current_table: Table | None = self.load_table(table_identifier)
        except NoSuchTableError:
            current_table = None
        updated_staged_table = self._update_and_stage_table(current_table, table.name(), requirements, updates)
        if current_table and updated_staged_table.metadata == current_table.metadata:
            return CommitTableResponse(metadata=current_table.metadata, metadata_location=current_table.metadata_location)
        self._write_metadata(
            metadata=updated_staged_table.metadata,
            io=updated_staged_table.io,
            metadata_path=updated_staged_table.metadata_location,
        )
        if current_table:
            cur = self._conn.execute(
                """
                UPDATE iceberg_tables
                SET metadata_location=?, previous_metadata_location=?
                WHERE catalog_name=? AND table_namespace=? AND table_name=? AND metadata_location=?
                """,
                (
                    updated_staged_table.metadata_location,
                    current_table.metadata_location,
                    self.name,
                    namespace,
                    table_name,
                    current_table.metadata_location,
                ),
            )
            self._conn.commit()
            if cur.rowcount < 1:
                raise CommitFailedException(f"Table has been updated by another process: {namespace}.{table_name}")
        else:
            try:
                self._conn.execute(
                    """
                    INSERT INTO iceberg_tables
                        (catalog_name, table_namespace, table_name, metadata_location, iceberg_type)
                    VALUES (?, ?, ?, ?, 'TABLE')
                    """,
                    (self.name, namespace, table_name, updated_staged_table.metadata_location),
                )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                raise TableAlreadyExistsError(f"Table {namespace}.{table_name} already exists") from exc
        return CommitTableResponse(
            metadata=updated_staged_table.metadata,
            metadata_location=updated_staged_table.metadata_location,
        )

    def create_namespace(self, namespace: str | Identifier, properties: Properties = EMPTY_DICT) -> None:
        ns = self._ns(namespace)
        exists = self._conn.execute(
            "SELECT 1 FROM iceberg_namespace_properties WHERE catalog_name=? AND namespace=? LIMIT 1",
            (self.name, ns),
        ).fetchone()
        if exists:
            raise NamespaceAlreadyExistsError(f"Namespace already exists: {ns}")
        props = dict(properties) if properties else {}
        props.setdefault("exists", "true")
        self._conn.executemany(
            """
            INSERT INTO iceberg_namespace_properties (catalog_name, namespace, property_key, property_value)
            VALUES (?, ?, ?, ?)
            """,
            [(self.name, ns, k, str(v)) for k, v in props.items()],
        )
        self._conn.commit()

    def drop_namespace(self, namespace: str | Identifier) -> None:
        ns = self._ns(namespace)
        self._conn.execute(
            "DELETE FROM iceberg_namespace_properties WHERE catalog_name=? AND namespace=?",
            (self.name, ns),
        )
        self._conn.commit()

    def list_tables(self, namespace: str | Identifier) -> list[Identifier]:
        ns = self._ns(namespace)
        rows = self._conn.execute(
            "SELECT table_name FROM iceberg_tables WHERE catalog_name=? AND table_namespace=?",
            (self.name, ns),
        ).fetchall()
        return [(ns, r[0]) for r in rows]

    def list_namespaces(self, namespace: str | Identifier = ()) -> list[Identifier]:
        rows = self._conn.execute(
            "SELECT DISTINCT namespace FROM iceberg_namespace_properties WHERE catalog_name=?",
            (self.name,),
        ).fetchall()
        return [tuple(r[0].split(".")) for r in rows]

    def load_namespace_properties(self, namespace: str | Identifier) -> Properties:
        ns = self._ns(namespace)
        rows = self._conn.execute(
            """
            SELECT property_key, property_value FROM iceberg_namespace_properties
            WHERE catalog_name=? AND namespace=?
            """,
            (self.name, ns),
        ).fetchall()
        if not rows:
            raise NoSuchNamespaceError(f"Namespace does not exist: {ns}")
        return {k: v for k, v in rows}

    def update_namespace_properties(
        self, namespace: str | Identifier, removals: set[str] | None = None, updates: Properties = EMPTY_DICT
    ) -> PropertiesUpdateSummary:
        current = self.load_namespace_properties(namespace)
        summary, updated = self._get_updated_props_and_update_summary(current, removals, updates)
        ns = self._ns(namespace)
        self._conn.execute(
            "DELETE FROM iceberg_namespace_properties WHERE catalog_name=? AND namespace=?",
            (self.name, ns),
        )
        self._conn.executemany(
            """
            INSERT INTO iceberg_namespace_properties (catalog_name, namespace, property_key, property_value)
            VALUES (?, ?, ?, ?)
            """,
            [(self.name, ns, k, str(v)) for k, v in updated.items()],
        )
        self._conn.commit()
        return summary

    def namespace_exists(self, namespace: str | Identifier) -> bool:
        try:
            self.load_namespace_properties(namespace)
            return True
        except NoSuchNamespaceError:
            return False

    def list_views(self, namespace: str | Identifier) -> list[Identifier]:
        return []

    def view_exists(self, identifier: str | Identifier) -> bool:
        return False

    def register_view(self, identifier: str | Identifier, metadata_location: str) -> View:
        raise NotImplementedError

    def drop_view(self, identifier: str | Identifier) -> None:
        raise NotImplementedError

    def create_view(
        self,
        identifier: str | Identifier,
        schema: Schema | Any,
        view_version: ViewVersion,
        location: str | None = None,
        properties: Properties = EMPTY_DICT,
    ) -> View:
        raise NotImplementedError

    def load_view(self, identifier: str | Identifier) -> View:
        raise NotImplementedError
