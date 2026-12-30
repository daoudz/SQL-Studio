"""Workspace Metadata Persistence: Saved Queries, Version History, Encrypted Connections, and Audit Log."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_WORKSPACE_DB = Path(__file__).resolve().parent.parent / "data" / "workspace.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class WorkspaceStorage:
    """SQLite-backed enterprise workspace store for queries, versions, connections, and audit trails."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_WORKSPACE_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS saved_queries (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    folder TEXT NOT NULL DEFAULT 'General',
                    dialect TEXT NOT NULL DEFAULT 'mssql',
                    connection_id TEXT,
                    sql_text TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    version INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS query_versions (
                    id TEXT PRIMARY KEY,
                    query_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    sql_text TEXT NOT NULL,
                    dialect TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (query_id) REFERENCES saved_queries(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS connections (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    engine TEXT NOT NULL,
                    host TEXT NOT NULL DEFAULT '',
                    port INTEGER NOT NULL DEFAULT 0,
                    database_name TEXT NOT NULL DEFAULT '',
                    service_name TEXT NOT NULL DEFAULT '',
                    username TEXT NOT NULL DEFAULT '',
                    password_enc TEXT NOT NULL DEFAULT '',
                    read_only INTEGER NOT NULL DEFAULT 1,
                    max_rows INTEGER NOT NULL DEFAULT 500,
                    timeout_seconds INTEGER NOT NULL DEFAULT 30,
                    use_sandbox_emulation INTEGER NOT NULL DEFAULT 0,
                    extra_options_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS execution_audit_log (
                    id TEXT PRIMARY KEY,
                    connection_id TEXT NOT NULL,
                    engine TEXT NOT NULL,
                    dialect TEXT NOT NULL,
                    statement_type TEXT NOT NULL,
                    sql_hash TEXT NOT NULL,
                    sql_preview TEXT NOT NULL,
                    success INTEGER NOT NULL,
                    row_count INTEGER NOT NULL DEFAULT 0,
                    execution_ms REAL NOT NULL DEFAULT 0.0,
                    error_message TEXT,
                    actor TEXT NOT NULL DEFAULT 'workspace_user',
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.commit()
        finally:
            conn.close()

    # ---------- Saved Queries & Versioning ----------

    def list_queries(self, folder: str | None = None, search: str | None = None, dialect: str | None = None) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            clauses: list[str] = []
            params: list[Any] = []
            if folder:
                clauses.append("folder = ?")
                params.append(folder)
            if dialect:
                clauses.append("dialect = ?")
                params.append(dialect.lower())
            if search:
                clauses.append("(name LIKE ? OR description LIKE ? OR sql_text LIKE ? OR tags_json LIKE ?)")
                pat = f"%{search}%"
                params.extend([pat, pat, pat, pat])
            where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = conn.execute(f"SELECT * FROM saved_queries{where} ORDER BY updated_at DESC", params).fetchall()
            return [self._row_to_query(r) for r in rows]
        finally:
            conn.close()

    def get_query(self, query_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM saved_queries WHERE id = ?", (query_id,)).fetchone()
            return self._row_to_query(row) if row else None
        finally:
            conn.close()

    def create_query(
        self,
        name: str,
        sql_text: str,
        dialect: str = "mssql",
        folder: str = "General",
        connection_id: str | None = None,
        description: str = "",
        tags: list[str] | None = None,
        query_id: str | None = None,
    ) -> dict[str, Any]:
        qid = query_id or str(uuid.uuid4())
        now = _utc_now()
        tags_list = tags or []
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO saved_queries (id, name, folder, dialect, connection_id, sql_text, description, tags_json, version, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (qid, name, folder, dialect.lower(), connection_id, sql_text, description, json.dumps(tags_list), now, now),
            )
            conn.execute(
                """
                INSERT INTO query_versions (id, query_id, version, sql_text, dialect, note, created_at)
                VALUES (?, ?, 1, ?, ?, 'Initial version', ?)
                """,
                (str(uuid.uuid4()), qid, sql_text, dialect.lower(), now),
            )
            conn.commit()
        finally:
            conn.close()
        return self.get_query(qid) or {}

    def update_query(
        self,
        query_id: str,
        name: str | None = None,
        sql_text: str | None = None,
        dialect: str | None = None,
        folder: str | None = None,
        connection_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        version_note: str = "Updated query",
    ) -> dict[str, Any] | None:
        existing = self.get_query(query_id)
        if not existing:
            return None
        new_name = name if name is not None else existing["name"]
        new_sql = sql_text if sql_text is not None else existing["sql_text"]
        new_dialect = (dialect or existing["dialect"]).lower()
        new_folder = folder if folder is not None else existing["folder"]
        new_conn = connection_id if connection_id is not None else existing["connection_id"]
        new_desc = description if description is not None else existing["description"]
        new_tags = tags if tags is not None else existing["tags"]
        sql_changed = new_sql != existing["sql_text"] or new_dialect != existing["dialect"]
        new_version = existing["version"] + (1 if sql_changed else 0)
        now = _utc_now()

        conn = self._connect()
        try:
            conn.execute(
                """
                UPDATE saved_queries
                SET name=?, folder=?, dialect=?, connection_id=?, sql_text=?, description=?, tags_json=?, version=?, updated_at=?
                WHERE id=?
                """,
                (new_name, new_folder, new_dialect, new_conn, new_sql, new_desc, json.dumps(new_tags), new_version, now, query_id),
            )
            if sql_changed:
                conn.execute(
                    """
                    INSERT INTO query_versions (id, query_id, version, sql_text, dialect, note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (str(uuid.uuid4()), query_id, new_version, new_sql, new_dialect, version_note, now),
                )
            conn.commit()
        finally:
            conn.close()
        return self.get_query(query_id)

    def delete_query(self, query_id: str) -> bool:
        conn = self._connect()
        try:
            cur = conn.execute("DELETE FROM saved_queries WHERE id = ?", (query_id,))
            conn.execute("DELETE FROM query_versions WHERE query_id = ?", (query_id,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

    def list_query_versions(self, query_id: str) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM query_versions WHERE query_id = ? ORDER BY version DESC",
                (query_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def restore_query_version(self, query_id: str, version: int) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM query_versions WHERE query_id = ? AND version = ?",
                (query_id, version),
            ).fetchone()
        finally:
            conn.close()
        if not row:
            return None
        return self.update_query(
            query_id,
            sql_text=row["sql_text"],
            dialect=row["dialect"],
            version_note=f"Restored from v{version}",
        )

    @staticmethod
    def _row_to_query(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "folder": row["folder"],
            "dialect": row["dialect"],
            "connection_id": row["connection_id"],
            "sql_text": row["sql_text"],
            "description": row["description"],
            "tags": json.loads(row["tags_json"] or "[]"),
            "version": row["version"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    # ---------- Connections ----------

    def save_connection_row(self, row: dict[str, Any]) -> None:
        now = _utc_now()
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO connections (
                    id, name, engine, host, port, database_name, service_name, username, password_enc,
                    read_only, max_rows, timeout_seconds, use_sandbox_emulation, extra_options_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name, engine=excluded.engine, host=excluded.host, port=excluded.port,
                    database_name=excluded.database_name, service_name=excluded.service_name,
                    username=excluded.username, password_enc=excluded.password_enc,
                    read_only=excluded.read_only, max_rows=excluded.max_rows,
                    timeout_seconds=excluded.timeout_seconds, use_sandbox_emulation=excluded.use_sandbox_emulation,
                    extra_options_json=excluded.extra_options_json, updated_at=excluded.updated_at
                """,
                (
                    row["id"],
                    row["name"],
                    row["engine"],
                    row.get("host", ""),
                    int(row.get("port", 0)),
                    row.get("database_name", ""),
                    row.get("service_name", ""),
                    row.get("username", ""),
                    row.get("password_enc", ""),
                    1 if row.get("read_only", True) else 0,
                    int(row.get("max_rows", 500)),
                    int(row.get("timeout_seconds", 30)),
                    1 if row.get("use_sandbox_emulation", False) else 0,
                    json.dumps(row.get("extra_options", {})),
                    row.get("created_at", now),
                    now,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def list_connection_rows(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM connections ORDER BY use_sandbox_emulation DESC, name ASC").fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_connection_row(self, conn_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM connections WHERE id = ?", (conn_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def delete_connection_row(self, conn_id: str) -> bool:
        conn = self._connect()
        try:
            cur = conn.execute("DELETE FROM connections WHERE id = ?", (conn_id,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

    # ---------- Execution Audit Log ----------

    def record_audit_event(
        self,
        connection_id: str,
        engine: str,
        dialect: str,
        statement_type: str,
        sql_text: str,
        success: bool,
        row_count: int = 0,
        execution_ms: float = 0.0,
        error_message: str | None = None,
        actor: str = "workspace_user",
    ) -> str:
        event_id = str(uuid.uuid4())
        sql_hash = hashlib.sha256(sql_text.encode("utf-8")).hexdigest()[:16]
        preview = " ".join(sql_text.split())[:300]
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO execution_audit_log (
                    id, connection_id, engine, dialect, statement_type, sql_hash, sql_preview,
                    success, row_count, execution_ms, error_message, actor, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    connection_id,
                    engine,
                    dialect,
                    statement_type,
                    sql_hash,
                    preview,
                    1 if success else 0,
                    row_count,
                    execution_ms,
                    error_message,
                    actor,
                    _utc_now(),
                ),
            )
            conn.commit()
        finally:
            conn.close()
        return event_id

    def list_audit_events(self, limit: int = 50, connection_id: str | None = None) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            if connection_id:
                rows = conn.execute(
                    "SELECT * FROM execution_audit_log WHERE connection_id = ? ORDER BY created_at DESC LIMIT ?",
                    (connection_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM execution_audit_log ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [
                {
                    **dict(r),
                    "success": bool(r["success"]),
                }
                for r in rows
            ]
        finally:
            conn.close()

    def seed_starter_queries(self) -> None:
        """Seed realistic enterprise multi-dialect starter queries if library is empty."""
        if self.list_queries():
            return
        starters = [
            (
                "Oracle - Top 2025 Enterprise Orders (Needs Optimization)",
                "Oracle",
                "oracle",
                "sandbox-oracle",
                "SELECT * FROM orders\nWHERE YEAR(order_date) = 2025\n  AND ROWNUM <= 5\nORDER BY total_amount DESC",
                "Demonstrates Oracle ROWNUM-before-ORDER-BY bug and non-SARGable YEAR() predicate.",
                ["oracle", "optimization-demo", "finance"],
            ),
            (
                "Teradata - Latest Order Per Customer (QUALIFY)",
                "Teradata",
                "teradata",
                "sandbox-teradata",
                "LOCKING ROW FOR ACCESS\nSELECT order_id, customer_id, order_date, total_amount, region\nFROM orders\nQUALIFY ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) = 1",
                "Idiomatic Teradata Vantage analytical query using QUALIFY and ACCESS lock.",
                ["teradata", "window-function", "qualify"],
            ),
            (
                "MSSQL - Regional Revenue with NOLOCK Anti-Pattern",
                "MSSQL",
                "mssql",
                "sandbox-mssql",
                "SELECT TOP (5) c.region, COUNT(*) AS order_cnt, SUM(ISNULL(o.total_amount, 0)) AS revenue\nFROM orders o WITH (NOLOCK)\nINNER JOIN customers c WITH (NOLOCK) ON o.customer_id = c.customer_id\nWHERE YEAR(o.order_date) = 2025\nGROUP BY c.region\nORDER BY revenue DESC",
                "T-SQL regional revenue report containing WITH (NOLOCK) and non-SARGable YEAR() for review/optimization.",
                ["mssql", "tsql", "revenue"],
            ),
            (
                "MySQL - Active Customers Without Recent Orders",
                "MySQL",
                "mysql",
                "sandbox-mysql",
                "SELECT c.customer_id, c.customer_name, c.region\nFROM customers c\nWHERE c.customer_id NOT IN (SELECT o.customer_id FROM orders o WHERE o.status = 'COMPLETED')\nLIMIT 10",
                "MySQL query demonstrating NOT IN (SELECT ...) anti-pattern that optimizes to NOT EXISTS.",
                ["mysql", "anti-pattern", "crm"],
            ),
        ]
        for name, folder, dialect, conn_id, sql, desc, tags in starters:
            self.create_query(
                name=name,
                sql_text=sql,
                dialect=dialect,
                folder=folder,
                connection_id=conn_id,
                description=desc,
                tags=tags,
            )
