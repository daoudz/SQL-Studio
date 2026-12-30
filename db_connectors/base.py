"""Base abstractions and data models for Enterprise Multi-Engine DB Connectors."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from sql_engine.dialects import SQLDialect


_EXPLAIN_PREFIX_RE = re.compile(
    r"^\s*EXPLAIN\s+(?:QUERY\s+PLAN\s+|PLAN\s+FOR\s+)?",
    re.IGNORECASE,
)


def strip_explain_prefix(sql: str) -> str:
    """Strip an existing leading EXPLAIN / EXPLAIN PLAN FOR / EXPLAIN QUERY PLAN prefix and trailing semicolons."""
    cleaned = sql.strip().rstrip(";").strip()
    return _EXPLAIN_PREFIX_RE.sub("", cleaned, count=1).strip()


@dataclass
class ConnectionConfig:
    id: str
    name: str
    engine: SQLDialect
    host: str = ""
    port: int = 0
    database: str = ""
    service_name: str = ""  # Oracle service name / SID
    username: str = ""
    password: str = ""
    read_only: bool = True
    max_rows: int = 500
    timeout_seconds: int = 30
    use_sandbox_emulation: bool = False
    extra_options: dict[str, Any] = field(default_factory=dict)
    pool_size: int = 4
    max_overflow: int = 4
    pool_timeout_seconds: float = 10.0
    pool_recycle_seconds: int = 1800
    max_retries: int = 2
    retry_backoff_ms: int = 150
    ssl_mode: str = "prefer"
    ssl_ca: str = ""
    ssl_cert: str = ""
    ssl_key: str = ""

    def safe_dict(self) -> dict[str, Any]:
        """Return config dictionary with password and private key paths redacted."""
        return {
            "id": self.id,
            "name": self.name,
            "engine": self.engine.value,
            "host": self.host,
            "port": self.port,
            "database": self.database,
            "service_name": self.service_name,
            "username": self.username,
            "has_password": bool(self.password),
            "read_only": self.read_only,
            "max_rows": self.max_rows,
            "timeout_seconds": self.timeout_seconds,
            "use_sandbox_emulation": self.use_sandbox_emulation,
            "extra_options": self.extra_options,
            "pool_size": self.pool_size,
            "max_overflow": self.max_overflow,
            "pool_timeout_seconds": self.pool_timeout_seconds,
            "pool_recycle_seconds": self.pool_recycle_seconds,
            "max_retries": self.max_retries,
            "retry_backoff_ms": self.retry_backoff_ms,
            "ssl_mode": self.ssl_mode,
            "has_ssl_ca": bool(self.ssl_ca),
            "has_ssl_cert": bool(self.ssl_cert),
            "has_ssl_key": bool(self.ssl_key),
        }


@dataclass
class ColumnSchema:
    name: str
    data_type: str
    nullable: bool = True
    is_primary_key: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "data_type": self.data_type,
            "nullable": self.nullable,
            "is_primary_key": self.is_primary_key,
        }


@dataclass
class TableSchema:
    name: str
    schema_name: str = "main"
    table_type: str = "TABLE"
    row_count_estimate: int | None = None
    columns: list[ColumnSchema] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "schema_name": self.schema_name,
            "table_type": self.table_type,
            "row_count_estimate": self.row_count_estimate,
            "columns": [c.to_dict() for c in self.columns],
        }


@dataclass
class SchemaMetadata:
    connection_id: str
    engine: str
    database: str
    tables: list[TableSchema] = field(default_factory=list)

    def as_table_column_map(self) -> dict[str, list[str]]:
        return {t.name: [c.name for c in t.columns] for t in self.tables}

    def to_dict(self) -> dict[str, Any]:
        return {
            "connection_id": self.connection_id,
            "engine": self.engine,
            "database": self.database,
            "table_count": len(self.tables),
            "tables": [t.to_dict() for t in self.tables],
        }


@dataclass
class QueryResult:
    success: bool
    engine: str
    statement_type: str
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    rows_affected: int = 0
    truncated: bool = False
    execution_ms: float = 0.0
    executed_sql: str = ""
    dialect_emulated: bool = False
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    error_detail: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "engine": self.engine,
            "statement_type": self.statement_type,
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "rows_affected": self.rows_affected,
            "truncated": self.truncated,
            "execution_ms": self.execution_ms,
            "executed_sql": self.executed_sql,
            "dialect_emulated": self.dialect_emulated,
            "warnings": self.warnings,
            "error": self.error,
            "error_detail": self.error_detail,
        }


@dataclass
class ExplainPlanResult:
    success: bool
    engine: str
    plan_lines: list[str] = field(default_factory=list)
    plan_rows: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    executed_sql: str = ""
    dialect_emulated: bool = False
    execution_ms: float = 0.0
    error: str | None = None
    error_detail: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "engine": self.engine,
            "plan_lines": self.plan_lines,
            "plan_rows": self.plan_rows,
            "warnings": self.warnings,
            "executed_sql": self.executed_sql,
            "dialect_emulated": self.dialect_emulated,
            "execution_ms": self.execution_ms,
            "error": self.error,
            "error_detail": self.error_detail,
        }


class BaseDBConnector(ABC):
    """Abstract interface implemented by Oracle, MSSQL, MySQL, Teradata, and SQLite connectors."""

    def __init__(self, config: ConnectionConfig) -> None:
        self.config = config

    @abstractmethod
    def test_connection(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def execute_query(self, sql: str, max_rows: int | None = None, params: Any = None) -> QueryResult:
        ...

    @abstractmethod
    def explain_query(self, sql: str) -> ExplainPlanResult:
        ...

    @abstractmethod
    def introspect_schema(self) -> SchemaMetadata:
        ...

    def health_check(self) -> dict[str, Any]:
        res = self.test_connection()
        out = dict(res)
        out.setdefault("pool_stats", None)
        return out
