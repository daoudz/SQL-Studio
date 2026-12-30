"""Enterprise Connection Manager: Encrypted Credentials, Connection Pooling, Guarded Execution, Audit Logging."""

from __future__ import annotations

import inspect
import json
import uuid
from pathlib import Path
from typing import Any

from app.storage import WorkspaceStorage
from db_connectors.base import ConnectionConfig, ExplainPlanResult, QueryResult, SchemaMetadata, strip_explain_prefix
from db_connectors.drivers import create_connector, get_driver_diagnostics
from db_connectors.pool import ConnectionPoolRegistry
from db_connectors.sandbox import DEFAULT_SANDBOX_DB, ensure_demo_database
from db_connectors.security import (
    CredentialVault,
    check_execution_guardrails,
    sanitize_error_message,
    validate_connection_config,
)
from sql_engine.dialects import SQLDialect
from sql_engine.lexer import split_statements
from sql_engine.parser import parse_sql


_ADAPTER_CONFIG_KEY = "__adapter_config__"


class ConnectionManager:
    """Manages database connections across Oracle, Teradata, MSSQL, MySQL, and SQLite."""

    def __init__(
        self,
        storage: WorkspaceStorage,
        vault: CredentialVault | None = None,
        sandbox_db_path: str | Path | None = None,
    ) -> None:
        self.storage = storage
        self.vault = vault or CredentialVault()
        self.sandbox_db_path = Path(sandbox_db_path) if sandbox_db_path else DEFAULT_SANDBOX_DB
        self._pools = ConnectionPoolRegistry()
        ensure_demo_database(self.sandbox_db_path)
        self._seed_default_connections()

    def _seed_default_connections(self) -> None:
        if self.storage.list_connection_rows():
            return
        defaults = [
            ConnectionConfig(
                id="sandbox-oracle",
                name="Oracle ERP Sandbox (Emulated Local)",
                engine=SQLDialect.ORACLE,
                host="localhost",
                port=1521,
                database=str(self.sandbox_db_path),
                service_name="ERP_PROD",
                username="erp_reader",
                read_only=True,
                max_rows=500,
                use_sandbox_emulation=True,
            ),
            ConnectionConfig(
                id="sandbox-teradata",
                name="Teradata EDW Sandbox (Emulated Local)",
                engine=SQLDialect.TERADATA,
                host="localhost",
                port=1025,
                database=str(self.sandbox_db_path),
                username="td_analyst",
                read_only=True,
                max_rows=500,
                use_sandbox_emulation=True,
            ),
            ConnectionConfig(
                id="sandbox-mssql",
                name="MS SQL Server Analytics Sandbox (Emulated Local)",
                engine=SQLDialect.MSSQL,
                host="localhost",
                port=1433,
                database=str(self.sandbox_db_path),
                username="sa_readonly",
                read_only=True,
                max_rows=500,
                use_sandbox_emulation=True,
            ),
            ConnectionConfig(
                id="sandbox-mysql",
                name="MySQL Commerce Sandbox (Emulated Local)",
                engine=SQLDialect.MYSQL,
                host="localhost",
                port=3306,
                database=str(self.sandbox_db_path),
                username="mysql_ro",
                read_only=True,
                max_rows=500,
                use_sandbox_emulation=True,
            ),
            ConnectionConfig(
                id="local-sqlite",
                name="Local SQLite Enterprise Demo DB",
                engine=SQLDialect.SQLITE,
                database=str(self.sandbox_db_path),
                read_only=True,
                max_rows=500,
                use_sandbox_emulation=False,
            ),
        ]
        for cfg in defaults:
            self._persist_config(cfg)

    def _persist_config(self, cfg: ConnectionConfig) -> None:
        clean_extra = {k: v for k, v in (cfg.extra_options or {}).items() if k != _ADAPTER_CONFIG_KEY}
        stored_extra = {
            **clean_extra,
            _ADAPTER_CONFIG_KEY: {
                "pool_size": cfg.pool_size,
                "max_overflow": cfg.max_overflow,
                "pool_timeout_seconds": cfg.pool_timeout_seconds,
                "pool_recycle_seconds": cfg.pool_recycle_seconds,
                "max_retries": cfg.max_retries,
                "retry_backoff_ms": cfg.retry_backoff_ms,
                "ssl_mode": cfg.ssl_mode,
                "ssl_ca": cfg.ssl_ca,
                "ssl_cert": cfg.ssl_cert,
                "ssl_key": cfg.ssl_key,
            },
        }
        self.storage.save_connection_row(
            {
                "id": cfg.id,
                "name": cfg.name,
                "engine": cfg.engine.value,
                "host": cfg.host,
                "port": cfg.port,
                "database_name": cfg.database,
                "service_name": cfg.service_name,
                "username": cfg.username,
                "password_enc": self.vault.encrypt(cfg.password) if cfg.password else "",
                "read_only": cfg.read_only,
                "max_rows": cfg.max_rows,
                "timeout_seconds": cfg.timeout_seconds,
                "use_sandbox_emulation": cfg.use_sandbox_emulation,
                "extra_options": stored_extra,
            }
        )

    def _row_to_config(self, row: dict[str, Any]) -> ConnectionConfig:
        raw_extra = json.loads(row["extra_options_json"] or "{}")
        adapter_cfg = raw_extra.pop(_ADAPTER_CONFIG_KEY, {}) if isinstance(raw_extra, dict) else {}
        if not isinstance(adapter_cfg, dict):
            adapter_cfg = {}
        return ConnectionConfig(
            id=row["id"],
            name=row["name"],
            engine=SQLDialect.parse(row["engine"]),
            host=row["host"],
            port=int(row["port"]),
            database=row["database_name"],
            service_name=row["service_name"],
            username=row["username"],
            password=self.vault.decrypt(row["password_enc"]),
            read_only=bool(row["read_only"]),
            max_rows=int(row["max_rows"]),
            timeout_seconds=int(row["timeout_seconds"]),
            use_sandbox_emulation=bool(row["use_sandbox_emulation"]),
            extra_options=raw_extra if isinstance(raw_extra, dict) else {},
            pool_size=int(adapter_cfg.get("pool_size", 4)),
            max_overflow=int(adapter_cfg.get("max_overflow", 4)),
            pool_timeout_seconds=float(adapter_cfg.get("pool_timeout_seconds", 10.0)),
            pool_recycle_seconds=int(adapter_cfg.get("pool_recycle_seconds", 1800)),
            max_retries=int(adapter_cfg.get("max_retries", 2)),
            retry_backoff_ms=int(adapter_cfg.get("retry_backoff_ms", 150)),
            ssl_mode=str(adapter_cfg.get("ssl_mode", "prefer")),
            ssl_ca=str(adapter_cfg.get("ssl_ca", "")),
            ssl_cert=str(adapter_cfg.get("ssl_cert", "")),
            ssl_key=str(adapter_cfg.get("ssl_key", "")),
        )

    def _get_connector(self, cfg: ConnectionConfig):
        pool = self._pools.get_or_create(cfg)
        return create_connector(cfg, sandbox_db_path=str(self.sandbox_db_path), pool=pool)

    def list_connections(self) -> list[dict[str, Any]]:
        return [self._row_to_config(r).safe_dict() for r in self.storage.list_connection_rows()]

    def get_config(self, conn_id: str) -> ConnectionConfig | None:
        row = self.storage.get_connection_row(conn_id)
        return self._row_to_config(row) if row else None

    def create_connection(
        self,
        name: str,
        engine: str,
        host: str = "",
        port: int = 0,
        database: str = "",
        service_name: str = "",
        username: str = "",
        password: str = "",
        read_only: bool = True,
        max_rows: int = 500,
        timeout_seconds: int = 30,
        use_sandbox_emulation: bool = False,
        extra_options: dict[str, Any] | None = None,
        pool_size: int = 4,
        max_overflow: int = 4,
        pool_timeout_seconds: float = 10.0,
        pool_recycle_seconds: int = 1800,
        max_retries: int = 2,
        retry_backoff_ms: int = 150,
        ssl_mode: str = "prefer",
        ssl_ca: str = "",
        ssl_cert: str = "",
        ssl_key: str = "",
    ) -> dict[str, Any]:
        dialect = SQLDialect.parse(engine)
        clean_extra = {k: v for k, v in (extra_options or {}).items() if k != _ADAPTER_CONFIG_KEY}
        cfg = ConnectionConfig(
            id=f"conn-{uuid.uuid4().hex[:10]}",
            name=name,
            engine=dialect,
            host=host,
            port=port,
            database=database or (str(self.sandbox_db_path) if use_sandbox_emulation else ""),
            service_name=service_name,
            username=username,
            password=password,
            read_only=read_only,
            max_rows=max_rows,
            timeout_seconds=timeout_seconds,
            use_sandbox_emulation=use_sandbox_emulation,
            extra_options=clean_extra,
            pool_size=pool_size,
            max_overflow=max_overflow,
            pool_timeout_seconds=pool_timeout_seconds,
            pool_recycle_seconds=pool_recycle_seconds,
            max_retries=max_retries,
            retry_backoff_ms=retry_backoff_ms,
            ssl_mode=ssl_mode,
            ssl_ca=ssl_ca,
            ssl_cert=ssl_cert,
            ssl_key=ssl_key,
        )
        validate_connection_config(cfg)
        self._persist_config(cfg)
        return cfg.safe_dict()

    def delete_connection(self, conn_id: str) -> bool:
        self.close_connection_pool(conn_id)
        return self.storage.delete_connection_row(conn_id)

    def close_connection_pool(self, conn_id: str) -> bool:
        return self._pools.close_pool(conn_id)

    def close_all(self) -> None:
        self._pools.close_all()

    def test_connection(self, conn_id: str) -> dict[str, Any]:
        cfg = self.get_config(conn_id)
        if not cfg:
            return {"connected": False, "error": f"Connection '{conn_id}' not found."}
        connector = self._get_connector(cfg)
        return connector.test_connection()

    def health_check(self, conn_id: str) -> dict[str, Any]:
        cfg = self.get_config(conn_id)
        if not cfg:
            msg = f"Connection '{conn_id}' not found."
            return {
                "connected": False,
                "engine": "unknown",
                "error": msg,
                "error_detail": {
                    "category": "CONFIG_ERROR",
                    "code": None,
                    "retryable": False,
                    "message": msg,
                },
                "pool_stats": None,
            }
        connector = self._get_connector(cfg)
        res = connector.health_check()
        if "pool_stats" not in res or res["pool_stats"] is None:
            res["pool_stats"] = self._pools.get_stats(conn_id)
        return res

    def introspect_schema(self, conn_id: str) -> SchemaMetadata:
        cfg = self.get_config(conn_id)
        if not cfg:
            raise KeyError(f"Connection '{conn_id}' not found.")
        connector = self._get_connector(cfg)
        return connector.introspect_schema()

    def execute_query(
        self,
        conn_id: str,
        sql: str,
        max_rows: int | None = None,
        allow_destructive: bool = False,
        actor: str = "workspace_user",
        params: Any = None,
    ) -> QueryResult:
        cfg = self.get_config(conn_id)
        if not cfg:
            return QueryResult(
                success=False,
                engine="unknown",
                statement_type="UNKNOWN",
                error=f"Connection '{conn_id}' not found.",
            )

        effective_max_rows = cfg.max_rows if max_rows is None else int(max_rows)
        if effective_max_rows < 1:
            msg = "max_rows must be >= 1."
            return QueryResult(
                success=False,
                engine=cfg.engine.value,
                statement_type=parse_sql(sql).statement_type,
                executed_sql=sql,
                error=msg,
                error_detail={
                    "category": "CONFIG_ERROR",
                    "code": None,
                    "retryable": False,
                    "message": msg,
                },
            )

        guard = check_execution_guardrails(
            sql=sql,
            dialect=cfg.engine,
            read_only=cfg.read_only,
            allow_destructive=allow_destructive,
        )
        if not guard.allowed:
            err = "Blocked by Enterprise SQL Safety Policy: " + " | ".join(guard.reasons)
            self.storage.record_audit_event(
                connection_id=cfg.id,
                engine=cfg.engine.value,
                dialect=cfg.engine.value,
                statement_type=guard.statement_type,
                sql_text=sql,
                success=False,
                error_message=err,
                actor=actor,
            )
            return QueryResult(
                success=False,
                engine=cfg.engine.value,
                statement_type=guard.statement_type,
                executed_sql=sql,
                warnings=guard.warnings,
                error=err,
                error_detail={
                    "category": "SAFETY_BLOCKED",
                    "code": None,
                    "retryable": False,
                    "message": err,
                },
            )

        connector = self._get_connector(cfg)
        if params is not None and "params" in inspect.signature(connector.execute_query).parameters:
            result = connector.execute_query(sql, max_rows=effective_max_rows, params=params)
        else:
            result = connector.execute_query(sql, max_rows=effective_max_rows)
        if guard.warnings:
            result.warnings = guard.warnings + result.warnings

        secrets = tuple(s for s in (cfg.password, cfg.ssl_key) if s)
        audit_error = sanitize_error_message(result.error, secrets=secrets) if result.error else None
        self.storage.record_audit_event(
            connection_id=cfg.id,
            engine=cfg.engine.value,
            dialect=cfg.engine.value,
            statement_type=result.statement_type,
            sql_text=sql,
            success=result.success,
            row_count=result.row_count,
            execution_ms=result.execution_ms,
            error_message=audit_error,
            actor=actor,
        )
        return result

    def explain_query(
        self,
        conn_id: str,
        sql: str,
        actor: str = "workspace_user",
    ) -> ExplainPlanResult:
        cfg = self.get_config(conn_id)
        if not cfg:
            return ExplainPlanResult(
                success=False,
                engine="unknown",
                error=f"Connection '{conn_id}' not found.",
            )

        stmts = split_statements(sql)
        if len(stmts) > 1:
            err = "EXPLAIN PLAN supports a single SQL statement at a time. Highlight one statement in the editor."
            self.storage.record_audit_event(
                connection_id=cfg.id,
                engine=cfg.engine.value,
                dialect=cfg.engine.value,
                statement_type="EXPLAIN",
                sql_text=sql,
                success=False,
                error_message=err,
                actor=actor,
            )
            return ExplainPlanResult(
                success=False,
                engine=cfg.engine.value,
                executed_sql=sql,
                error=err,
            )

        target_sql = strip_explain_prefix(stmts[0]) if stmts else ""
        guard = check_execution_guardrails(
            sql=target_sql,
            dialect=cfg.engine,
            read_only=cfg.read_only,
            allow_destructive=False,
        )
        if not guard.allowed:
            err = "Blocked by Enterprise SQL Safety Policy: " + " | ".join(guard.reasons)
            self.storage.record_audit_event(
                connection_id=cfg.id,
                engine=cfg.engine.value,
                dialect=cfg.engine.value,
                statement_type="EXPLAIN",
                sql_text=sql,
                success=False,
                error_message=err,
                actor=actor,
            )
            return ExplainPlanResult(
                success=False,
                engine=cfg.engine.value,
                executed_sql=sql,
                warnings=guard.warnings,
                error=err,
                error_detail={
                    "category": "SAFETY_BLOCKED",
                    "code": None,
                    "retryable": False,
                    "message": err,
                },
            )

        connector = self._get_connector(cfg)
        result = connector.explain_query(target_sql)
        if guard.warnings:
            result.warnings = guard.warnings + result.warnings

        secrets = tuple(s for s in (cfg.password, cfg.ssl_key) if s)
        audit_error = sanitize_error_message(result.error, secrets=secrets) if result.error else None
        self.storage.record_audit_event(
            connection_id=cfg.id,
            engine=cfg.engine.value,
            dialect=cfg.engine.value,
            statement_type="EXPLAIN",
            sql_text=sql,
            success=result.success,
            row_count=len(result.plan_lines),
            execution_ms=result.execution_ms,
            error_message=audit_error,
            actor=actor,
        )
        return result

    @staticmethod
    def driver_diagnostics() -> dict[str, dict[str, Any]]:
        return get_driver_diagnostics()
