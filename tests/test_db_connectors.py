"""Tests for Enterprise DB Connectors: Fernet Encryption, Guardrails, Multi-Dialect Sandboxes, Schema Introspection, and Audit Logs."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from app.storage import WorkspaceStorage
from db_connectors.base import ConnectionConfig
from db_connectors.drivers import (
    MSSQLConnector,
    MySQLConnector,
    OracleConnector,
    TeradataConnector,
    create_connector,
)
from db_connectors.manager import ConnectionManager
from db_connectors.security import CredentialVault, check_execution_guardrails
from sql_engine.dialects import SQLDialect


def _make_manager(tmp_path: Path) -> tuple[WorkspaceStorage, ConnectionManager]:
    storage = WorkspaceStorage(db_path=tmp_path / "workspace.db")
    vault = CredentialVault(key_path=tmp_path / ".vault.key")
    mgr = ConnectionManager(storage=storage, vault=vault, sandbox_db_path=tmp_path / "demo.db")
    return storage, mgr


def test_credential_vault_encrypts_passwords_at_rest(tmp_path: Path) -> None:
    storage, mgr = _make_manager(tmp_path)
    secret = "SuperSecret_Oracle_Pwd_2026!"
    created = mgr.create_connection(
        name="Prod Oracle",
        engine="oracle",
        host="ora.internal",
        port=1521,
        service_name="ORCLPDB1",
        username="scott",
        password=secret,
        read_only=True,
        use_sandbox_emulation=False,
    )
    assert created["has_password"] is True
    assert "password" not in created

    # Verify raw DB row does NOT store plaintext password
    raw_row = storage.get_connection_row(created["id"])
    assert raw_row is not None
    assert raw_row["password_enc"] != secret
    assert secret not in raw_row["password_enc"]

    # Verify decrypted config recovers exact password
    cfg = mgr.get_config(created["id"])
    assert cfg is not None and cfg.password == secret


def test_multi_dialect_sandbox_execution_and_schema(tmp_path: Path) -> None:
    storage, mgr = _make_manager(tmp_path)

    # Test Oracle FETCH FIRST + NVL + DATE literal
    ora_res = mgr.execute_query(
        "sandbox-oracle",
        "SELECT order_id, NVL(total_amount, 0) AS amt FROM orders WHERE order_date >= DATE '2025-01-01' ORDER BY amt DESC FETCH FIRST 3 ROWS ONLY",
    )
    assert ora_res.success is True
    assert ora_res.row_count == 3
    assert ora_res.dialect_emulated is True
    assert ora_res.rows[0][1] >= ora_res.rows[1][1] >= ora_res.rows[2][1]

    # Test Teradata LOCKING + QUALIFY ROW_NUMBER()
    td_res = mgr.execute_query(
        "sandbox-teradata",
        "LOCKING ROW FOR ACCESS SELECT order_id, customer_id, order_date, total_amount FROM orders QUALIFY ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) = 1",
    )
    assert td_res.success is True
    assert td_res.row_count >= 8
    assert td_res.dialect_emulated is True

    # Test MSSQL TOP (N) + WITH (NOLOCK) + ISNULL
    ms_res = mgr.execute_query(
        "sandbox-mssql",
        "SELECT TOP (4) c.region, SUM(ISNULL(o.total_amount, 0)) AS rev FROM orders o WITH (NOLOCK) INNER JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.region ORDER BY rev DESC",
    )
    assert ms_res.success is True
    assert ms_res.row_count == 4

    # Test MySQL backticks + IFNULL + LIMIT
    my_res = mgr.execute_query(
        "sandbox-mysql",
        "SELECT `customer_id`, IFNULL(`balance`, 0) AS bal FROM `accounts` ORDER BY bal DESC LIMIT 5",
    )
    assert my_res.success is True
    assert my_res.row_count == 5

    # Schema introspection returns all 8 enterprise tables
    schema = mgr.introspect_schema("sandbox-oracle")
    table_names = {t.name for t in schema.tables}
    assert {"customers", "orders", "order_items", "products", "employees", "departments", "accounts", "transactions"} <= table_names

    # Audit log recorded all 4 executions
    events = storage.list_audit_events(limit=10)
    assert len(events) == 4
    assert all(e["success"] is True for e in events)


def test_execution_guardrails_block_unsafe_and_readonly_writes(tmp_path: Path) -> None:
    storage, mgr = _make_manager(tmp_path)

    # Read-only connection blocks DELETE even with WHERE
    res_ro = mgr.execute_query("sandbox-oracle", "DELETE FROM orders WHERE order_id = 99999")
    assert res_ro.success is False
    assert "Read-Only" in (res_ro.error or "")

    # Unbounded DELETE without WHERE blocked even on read-write guardrail check
    g = check_execution_guardrails("DELETE FROM orders", dialect="mssql", read_only=False)
    assert g.allowed is False
    assert any("WHERE" in r for r in g.reasons)

    # SQL injection tautology blocked
    res_sqli = mgr.execute_query("sandbox-mssql", "SELECT order_id FROM orders WHERE customer_id = 1 OR 1=1")
    assert res_sqli.success is False
    assert "injection" in (res_sqli.error or "").lower()

    # Destructive DROP TABLE blocked unless allow_destructive=True
    g_drop = check_execution_guardrails("DROP TABLE orders", dialect="oracle", read_only=False, allow_destructive=False)
    assert g_drop.allowed is False


def test_driver_diagnostics_and_native_missing_driver_graceful(tmp_path: Path) -> None:
    _, mgr = _make_manager(tmp_path)
    diag = mgr.driver_diagnostics()
    assert set(diag.keys()) == {"oracle", "mssql", "mysql", "teradata", "sqlite"}
    assert diag["sqlite"]["driver_installed"] is True

    # Remote Oracle connection without native oracledb installed fails cleanly with actionable hint
    conn = mgr.create_connection(
        name="Remote Oracle",
        engine="oracle",
        host="127.0.0.1",
        port=1521,
        service_name="ORCL",
        username="sys",
        use_sandbox_emulation=False,
    )
    test_res = mgr.test_connection(conn["id"])
    assert test_res["connected"] is False
    assert test_res.get("error")


def test_sqlite_and_manager_explain_query(tmp_path: Path) -> None:
    storage, mgr = _make_manager(tmp_path)

    # Full scan + temp B-Tree warning on non-indexed filter/sort
    plan = mgr.explain_query(
        "sandbox-oracle",
        "SELECT order_id, total_amount FROM orders WHERE status = 'COMPLETED' ORDER BY total_amount DESC FETCH FIRST 5 ROWS ONLY",
    )
    assert plan.success is True
    assert plan.engine == "oracle"
    assert plan.dialect_emulated is True
    assert len(plan.plan_lines) >= 1
    assert any("SCAN" in line.upper() for line in plan.plan_lines)
    assert any("Full table scan" in w or "Temporary B-Tree" in w for w in plan.warnings)

    # Indexed primary key lookup should use SEARCH
    pk_plan = mgr.explain_query("local-sqlite", "SELECT order_id, total_amount FROM orders WHERE order_id = 1007")
    assert pk_plan.success is True
    assert any("SEARCH" in line.upper() for line in pk_plan.plan_lines)

    # Already-prefixed EXPLAIN is normalized cleanly without double-EXPLAIN syntax error
    prefixed_plan = mgr.explain_query("local-sqlite", "EXPLAIN QUERY PLAN SELECT order_id FROM orders WHERE order_id = 1007")
    assert prefixed_plan.success is True
    assert any("SEARCH" in line.upper() for line in prefixed_plan.plan_lines)

    # Multi-statement EXPLAIN is rejected upfront with actionable message
    multi_plan = mgr.explain_query("sandbox-oracle", "SELECT order_id FROM orders; SELECT customer_id FROM customers")
    assert multi_plan.success is False
    assert "single SQL statement" in (multi_plan.error or "")

    # Blocked unsafe SQL is rejected by guardrails
    blocked = mgr.explain_query("sandbox-mssql", "SELECT order_id FROM orders WHERE 1=1 OR 1=1")
    assert blocked.success is False
    assert "Safety Policy" in (blocked.error or "")

    # Missing connection fails gracefully
    missing = mgr.explain_query("does-not-exist", "SELECT 1")
    assert missing.success is False
    assert "not found" in (missing.error or "").lower()

    # Audit trail records EXPLAIN events
    events = storage.list_audit_events(limit=10)
    assert any(e["statement_type"] == "EXPLAIN" and e["success"] is True for e in events)


class _FakeCursor:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.description: list[tuple[str, ...]] | None = None
        self._rows: list[tuple[Any, ...]] = []
        self._extra_sets: list[tuple[list[tuple[str, ...]] | None, list[tuple[Any, ...]]]] = []
        self.rowcount: int = 0
        self.executed: list[tuple[str, Any]] = []
        self.closed = False

    def execute(self, sql: str, params: Any = None) -> None:
        self.executed.append((sql, params))
        res = self._handler(sql, params)
        self.description = res.get("description")
        self._rows = list(res.get("rows", []))
        self._extra_sets = list(res.get("extra_sets", []))
        self.rowcount = int(res.get("rowcount", len(self._rows)))

    def nextset(self) -> bool:
        if not self._extra_sets:
            return False
        desc, rows = self._extra_sets.pop(0)
        self.description = desc
        self._rows = list(rows)
        return True

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows.pop(0) if self._rows else None

    def fetchmany(self, size: int) -> list[tuple[Any, ...]]:
        out = self._rows[:size]
        self._rows = self._rows[size:]
        return out

    def fetchall(self) -> list[tuple[Any, ...]]:
        out = list(self._rows)
        self._rows = []
        return out

    def close(self) -> None:
        self.closed = True


class _FakeConnection:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.committed = False
        self.rolled_back = False
        self.closed = False
        self.timeout: Any = None
        self.call_timeout: Any = None
        self.version = "Oracle Database 23ai"
        self.cursors: list[_FakeCursor] = []

    def cursor(self) -> _FakeCursor:
        cur = _FakeCursor(self._handler)
        self.cursors.append(cur)
        return cur

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def close(self) -> None:
        self.closed = True


def _install_fake_driver(
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    handler: Any,
    extra_attrs: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    mod = types.ModuleType(module_name)

    def _connect(*args: Any, **kwargs: Any) -> _FakeConnection:
        conn = _FakeConnection(handler)
        calls.append({"args": args, "kwargs": kwargs, "conn": conn})
        return conn

    mod.connect = _connect  # type: ignore[attr-defined]
    if extra_attrs:
        for k, v in extra_attrs.items():
            setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, module_name, mod)
    return calls


def test_native_oracle_connector_with_mock_oracledb(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(sql: str, _params: Any) -> dict[str, Any]:
        su = sql.upper()
        if "V$VERSION" in su:
            return {"description": [("BANNER",)], "rows": [("Oracle Database 23ai Enterprise Edition",)]}
        if "USER_TAB_COLUMNS" in su:
            return {
                "description": [("TABLE_NAME",), ("COLUMN_NAME",), ("DATA_TYPE",), ("NULLABLE",)],
                "rows": [
                    ("ORDERS", "ORDER_ID", "NUMBER", "N"),
                    ("ORDERS", "TOTAL_AMOUNT", "NUMBER", "Y"),
                ],
            }
        if su.startswith("EXPLAIN PLAN FOR"):
            return {"description": None, "rows": [], "rowcount": 0}
        if "DBMS_XPLAN" in su:
            return {
                "description": [("PLAN_TABLE_OUTPUT",)],
                "rows": [
                    ("Plan hash value: 123456",),
                    ("| 0 | SELECT STATEMENT | | 10 |",),
                    ("| 1 | TABLE ACCESS FULL | ORDERS | 10 |",),
                ],
            }
        if su.startswith("UPDATE"):
            return {"description": None, "rows": [], "rowcount": 3}
        return {
            "description": [("ORDER_ID",), ("TOTAL_AMOUNT",)],
            "rows": [(1001, 500.0), (1002, 750.0), (1003, 900.0)],
        }

    calls = _install_fake_driver(monkeypatch, "oracledb", handler)
    cfg = ConnectionConfig(
        id="ora-1",
        name="Prod Oracle",
        engine=SQLDialect.ORACLE,
        host="ora.corp.internal",
        port=1521,
        service_name="ERP_PROD",
        username="erp_user",
        password="secret",
        read_only=False,
        max_rows=2,
        use_sandbox_emulation=False,
    )
    conn = create_connector(cfg)
    assert isinstance(conn, OracleConnector)

    t_res = conn.test_connection()
    assert t_res["connected"] is True
    assert "Oracle Database 23ai" in t_res["server_version"]
    assert calls[-1]["kwargs"]["dsn"] == "ora.corp.internal:1521/ERP_PROD"

    q_res = conn.execute_query("SELECT order_id, total_amount FROM orders;", max_rows=2)
    assert q_res.success is True
    assert q_res.columns == ["ORDER_ID", "TOTAL_AMOUNT"]
    assert q_res.row_count == 2
    assert q_res.truncated is True

    dml_res = conn.execute_query("UPDATE orders SET status = 'CLOSED' WHERE order_id = 1001")
    assert dml_res.success is True
    assert dml_res.rows_affected == 3
    assert calls[-1]["conn"].committed is True

    schema = conn.introspect_schema()
    assert schema.engine == "oracle"
    assert schema.as_table_column_map() == {"ORDERS": ["ORDER_ID", "TOTAL_AMOUNT"]}

    plan = conn.explain_query("SELECT order_id FROM orders;")
    assert plan.success is True
    assert len(plan.plan_lines) == 3
    assert any("TABLE ACCESS FULL" in w for w in plan.warnings)


def test_native_mssql_connector_with_mock_pyodbc(monkeypatch: pytest.MonkeyPatch) -> None:
    showplan_state = {"on": False}

    def handler(sql: str, _params: Any) -> dict[str, Any]:
        su = sql.upper()
        if "SET SHOWPLAN_TEXT ON" in su:
            showplan_state["on"] = True
            return {"description": None, "rows": []}
        if "SET SHOWPLAN_TEXT OFF" in su:
            showplan_state["on"] = False
            return {"description": None, "rows": []}
        if showplan_state["on"]:
            # Real SQL Server SHOWPLAN_TEXT returns 2 result sets: statement text, then plan tree via nextset()
            return {
                "description": [("StmtText",)],
                "rows": [(sql,)],
                "extra_sets": [
                    (
                        [("StmtText",)],
                        [
                            ("  |--Top(TOP EXPRESSION:((5)))",),
                            ("       |--Clustered Index Scan(OBJECT:([dbo].[orders].[PK_orders]))",),
                        ],
                    )
                ],
            }
        if "@@VERSION" in su:
            return {"description": [("VER",)], "rows": [("Microsoft SQL Server 2022 (RTM)\nCopyright",)]}
        if "INFORMATION_SCHEMA.COLUMNS" in su:
            return {
                "description": [("TABLE_SCHEMA",), ("TABLE_NAME",), ("COLUMN_NAME",), ("DATA_TYPE",), ("IS_NULLABLE",)],
                "rows": [("dbo", "orders", "order_id", "int", "NO"), ("dbo", "orders", "total_amount", "decimal", "YES")],
            }
        return {"description": [("order_id",)], "rows": [(1001,), (1002,)]}

    calls = _install_fake_driver(monkeypatch, "pyodbc", handler)
    cfg = ConnectionConfig(
        id="ms-1",
        name="Prod MSSQL",
        engine=SQLDialect.MSSQL,
        host="sql.corp.internal",
        port=1433,
        database="AnalyticsDW",
        username="sa_ro",
        password="secret",
        use_sandbox_emulation=False,
    )
    conn = create_connector(cfg)
    assert isinstance(conn, MSSQLConnector)

    t_res = conn.test_connection()
    assert t_res["connected"] is True
    assert "SQL Server 2022" in t_res["server_version"]
    assert "SERVER=sql.corp.internal,1433" in calls[-1]["args"][0]

    q_res = conn.execute_query("SELECT TOP (5) order_id FROM dbo.orders")
    assert q_res.success is True and q_res.row_count == 2

    schema = conn.introspect_schema()
    assert schema.engine == "mssql"
    assert schema.tables[0].schema_name == "dbo"
    assert schema.as_table_column_map() == {"orders": ["order_id", "total_amount"]}

    plan = conn.explain_query("SELECT TOP (5) order_id FROM dbo.orders")
    assert plan.success is True
    assert showplan_state["on"] is False  # Always turned back OFF in finally
    assert len(plan.plan_lines) == 3
    assert any("Clustered Index Scan" in w for w in plan.warnings)

    # Empty SQL fails immediately without connecting
    before_calls = len(calls)
    empty_plan = conn.explain_query("   ;")
    assert empty_plan.success is False
    assert "empty" in (empty_plan.error or "").lower()
    assert len(calls) == before_calls


def test_native_mysql_connector_with_mock_pymysql(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(sql: str, _params: Any) -> dict[str, Any]:
        su = sql.upper()
        if "SELECT VERSION()" in su:
            return {"description": [("VERSION()",)], "rows": [("8.0.36",)]}
        if "INFORMATION_SCHEMA.COLUMNS" in su:
            return {
                "description": [("TABLE_NAME",), ("COLUMN_NAME",), ("DATA_TYPE",), ("IS_NULLABLE",), ("COLUMN_KEY",)],
                "rows": [("orders", "order_id", "bigint", "NO", "PRI"), ("orders", "discount", "decimal", "YES", "")],
            }
        if su.startswith("EXPLAIN "):
            return {
                "description": [("id",), ("select_type",), ("table",), ("type",), ("Extra",)],
                "rows": [(1, "SIMPLE", "orders", "ALL", "Using where; Using filesort")],
            }
        return {"description": [("order_id",), ("discount",)], "rows": [(1001, 0.05)]}

    calls = _install_fake_driver(monkeypatch, "pymysql", handler)
    cfg = ConnectionConfig(
        id="my-1",
        name="Prod MySQL",
        engine=SQLDialect.MYSQL,
        host="mysql.corp.internal",
        port=3306,
        database="commerce",
        username="app_ro",
        password="secret",
        use_sandbox_emulation=False,
    )
    conn = create_connector(cfg)
    assert isinstance(conn, MySQLConnector)

    t_res = conn.test_connection()
    assert t_res["connected"] is True
    assert t_res["server_version"] == "MySQL 8.0.36"
    assert calls[-1]["kwargs"]["database"] == "commerce"

    q_res = conn.execute_query("SELECT order_id, IFNULL(discount, 0) FROM orders LIMIT 5")
    assert q_res.success is True and q_res.rows == [[1001, 0.05]]

    schema = conn.introspect_schema()
    assert schema.engine == "mysql"
    assert schema.tables[0].columns[0].is_primary_key is True

    plan = conn.explain_query("SELECT order_id FROM orders ORDER BY order_date DESC LIMIT 5")
    assert plan.success is True
    assert plan.plan_rows[0]["type"] == "ALL"
    assert any("type=ALL" in w for w in plan.warnings)
    assert any("filesort" in w.lower() for w in plan.warnings)


def test_native_teradata_connector_with_mock_teradatasql(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(sql: str, _params: Any) -> dict[str, Any]:
        su = sql.upper()
        if "DBC.DBCINFOV" in su:
            return {"description": [("InfoData",)], "rows": [("17.20.03.15",)]}
        if "DBC.COLUMNSV" in su:
            return {
                "description": [("TableName",), ("ColumnName",), ("ColumnType",), ("Nullable",)],
                "rows": [("orders  ", "order_id  ", "I ", "N"), ("orders  ", "total_amount ", "D ", "Y")],
            }
        if su.startswith("EXPLAIN "):
            return {
                "description": [("Explanation",)],
                "rows": [
                    ("1) First, we lock EDW_PRD.orders for access.",),
                    ("2) Next, we do an all-rows scan of EDW_PRD.orders with a condition.",),
                    ("3) Spool 1 is redistributed by hash code to all AMPs.",),
                ],
            }
        return {"description": [("order_id",), ("total_amount",)], "rows": [(1007, 95400.0)]}

    calls = _install_fake_driver(monkeypatch, "teradatasql", handler)
    cfg = ConnectionConfig(
        id="td-1",
        name="Prod Teradata",
        engine=SQLDialect.TERADATA,
        host="td.corp.internal",
        port=1025,
        database="EDW_PRD",
        username="td_user",
        password="secret",
        extra_options={"logmech": "LDAP", "tmode": "TERA"},
        use_sandbox_emulation=False,
    )
    conn = create_connector(cfg)
    assert isinstance(conn, TeradataConnector)

    t_res = conn.test_connection()
    assert t_res["connected"] is True
    assert "17.20.03.15" in t_res["server_version"]
    assert calls[-1]["kwargs"]["logmech"] == "LDAP"

    q_res = conn.execute_query("LOCKING ROW FOR ACCESS SELECT TOP 5 order_id, total_amount FROM orders")
    assert q_res.success is True and q_res.row_count == 1

    schema = conn.introspect_schema()
    assert schema.engine == "teradata"
    assert schema.as_table_column_map() == {"orders": ["order_id", "total_amount"]}

    plan = conn.explain_query("LOCKING ROW FOR ACCESS SELECT TOP 5 order_id FROM orders")
    assert plan.success is True
    assert len(plan.plan_lines) == 3
    assert any("all-rows scan" in w.lower() for w in plan.warnings)
    assert any("redistribution" in w.lower() for w in plan.warnings)


# ---------------------------------------------------------------------------
# R2: Medium-Scale Enterprise Sandbox Database Acceptance & Regression Tests
# ---------------------------------------------------------------------------


def test_r2_demo_database_scale_upgrade_fk_integrity_and_anchors(tmp_path: Path) -> None:
    import sqlite3
    from db_connectors.sandbox import (
        EXPECTED_TOTAL_ROWS,
        SANDBOX_SCHEMA_VERSION,
        SANDBOX_TABLE_TARGETS,
        SQLiteConnector,
        ensure_demo_database,
    )

    assert len(SANDBOX_TABLE_TARGETS) == 12
    assert EXPECTED_TOTAL_ROWS == 39155

    # 1. Legacy schema-v1 DB (only old 8 tables, no _sandbox_seed_meta) upgrades atomically
    legacy_db = tmp_path / "legacy_enterprise_demo.db"
    conn = sqlite3.connect(str(legacy_db))
    try:
        conn.execute("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, status TEXT)")
        conn.execute("INSERT INTO orders VALUES (1, 'COMPLETED')")
        conn.commit()
    finally:
        conn.close()

    upgraded_path = ensure_demo_database(legacy_db)
    assert upgraded_path == legacy_db

    conn = sqlite3.connect(str(legacy_db))
    try:
        counts = {
            tbl: int(conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0])
            for tbl in SANDBOX_TABLE_TARGETS
        }
        assert counts == SANDBOX_TABLE_TARGETS
        assert sum(counts.values()) == 39155

        # Foreign key integrity across all 12 tables
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []

        # Metadata table records schema_version == 2 and total_rows == 39155
        meta_row = conn.execute("SELECT schema_version, total_rows, seeded_at FROM _sandbox_seed_meta").fetchone()
        assert meta_row is not None
        assert meta_row[0] == SANDBOX_SCHEMA_VERSION
        assert meta_row[1] == 39155
        first_seeded_at = meta_row[2]

        # Anchor row preservation checks
        assert conn.execute("SELECT order_id FROM orders WHERE order_date = '2025-01-17'").fetchall() == [(1007,)]
        assert conn.execute("SELECT status FROM customers WHERE customer_id = 11").fetchone() == ("INACTIVE",)
        assert conn.execute("SELECT COUNT(*) FROM departments WHERE department_id BETWEEN 10 AND 60").fetchone()[0] == 6
        assert conn.execute("SELECT COUNT(*) FROM employees WHERE employee_id BETWEEN 101 AND 112").fetchone()[0] == 12
        assert conn.execute("SELECT COUNT(*) FROM products WHERE product_id BETWEEN 1 AND 8").fetchone()[0] == 8
        assert conn.execute("SELECT COUNT(*) FROM accounts WHERE account_id BETWEEN 5001 AND 5008").fetchone()[0] == 8
        assert conn.execute("SELECT COUNT(*) FROM transactions WHERE txn_id BETWEEN 9001 AND 9012").fetchone()[0] == 12
    finally:
        conn.close()

    # 2. Idempotent repeat call returns immediately without reseeding
    ensure_demo_database(legacy_db)
    conn = sqlite3.connect(str(legacy_db))
    try:
        second_seeded_at = conn.execute("SELECT seeded_at FROM _sandbox_seed_meta").fetchone()[0]
        assert second_seeded_at == first_seeded_at
    finally:
        conn.close()

    # 3. _sandbox_seed_meta is hidden from introspect_schema, test_connection, and health_check
    connector = SQLiteConnector(
        ConnectionConfig(
            id="r2-sqlite",
            name="R2 SQLite",
            engine=SQLDialect.SQLITE,
            database=str(legacy_db),
            read_only=True,
            use_sandbox_emulation=False,
        ),
        db_path=legacy_db,
    )
    schema = connector.introspect_schema()
    schema_tables = {t.name for t in schema.tables}
    assert schema_tables == set(SANDBOX_TABLE_TARGETS.keys())
    assert "_sandbox_seed_meta" not in schema_tables

    t_res = connector.test_connection()
    assert t_res["connected"] is True
    assert t_res["table_count"] == 12

    h_res = connector.health_check()
    assert h_res["connected"] is True
    assert h_res["table_count"] == 12
    assert h_res["total_rows"] == 39155
    assert h_res["read_only"] is True


@pytest.mark.parametrize(
    ("conn_id", "sql"),
    [
        (
            "local-sqlite",
            "SELECT v.category, d.department_name, COUNT(*) AS inv_cnt, ROUND(SUM(i.net_amount + i.tax_amount), 2) AS gross "
            "FROM invoices i INNER JOIN vendors v ON i.vendor_id = v.vendor_id "
            "INNER JOIN departments d ON i.department_id = d.department_id "
            "GROUP BY v.category, d.department_name ORDER BY gross DESC LIMIT 5",
        ),
        (
            "sandbox-oracle",
            "SELECT w.region, NVL(s.carrier, 'UNASSIGNED') AS carrier, COUNT(*) AS ship_cnt, SUM(s.freight_cost) AS total_freight "
            "FROM shipments s INNER JOIN warehouses w ON s.warehouse_id = w.warehouse_id "
            "INNER JOIN orders o ON s.order_id = o.order_id "
            "GROUP BY w.region, NVL(s.carrier, 'UNASSIGNED') ORDER BY total_freight DESC FETCH FIRST 5 ROWS ONLY",
        ),
        (
            "sandbox-mssql",
            "SELECT TOP (5) v.vendor_name, COUNT(*) AS inv_cnt, SUM(ISNULL(i.net_amount, 0)) AS net_spend "
            "FROM invoices i WITH (NOLOCK) INNER JOIN vendors v ON i.vendor_id = v.vendor_id "
            "WHERE i.status = 'PAID' GROUP BY v.vendor_name ORDER BY net_spend DESC",
        ),
        (
            "sandbox-mysql",
            "SELECT w.`warehouse_code`, IFNULL(s.`status`, 'UNKNOWN') AS ship_status, COUNT(*) AS cnt "
            "FROM `shipments` s INNER JOIN `warehouses` w ON s.`warehouse_id` = w.`warehouse_id` "
            "INNER JOIN `orders` o ON s.`order_id` = o.`order_id` "
            "GROUP BY w.`warehouse_code`, IFNULL(s.`status`, 'UNKNOWN') ORDER BY cnt DESC LIMIT 5",
        ),
        (
            "sandbox-teradata",
            "LOCKING ROW FOR ACCESS "
            "SELECT s.shipment_id, o.order_id, c.customer_name, s.freight_cost "
            "FROM shipments s INNER JOIN orders o ON s.order_id = o.order_id "
            "INNER JOIN customers c ON o.customer_id = c.customer_id "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY c.region ORDER BY s.freight_cost DESC) = 1",
        ),
    ],
)
def test_r2_multi_dialect_analytical_queries_on_expanded_tables(tmp_path: Path, conn_id: str, sql: str) -> None:
    _, mgr = _make_manager(tmp_path)
    res = mgr.execute_query(conn_id, sql)
    assert res.success is True, f"{conn_id} failed: {res.error}"
    assert res.row_count > 0
    if conn_id != "local-sqlite":
        assert res.dialect_emulated is True


def test_r2_sqlite_connector_params_timeout_and_health_check(tmp_path: Path) -> None:
    from db_connectors.sandbox import SQLiteConnector, ensure_demo_database

    db_path = ensure_demo_database(tmp_path / "r2_ops.db")

    # 1. Parameterized queries (native SQLite ?, named :status, and emulated %s / :1)
    sqlite_conn = SQLiteConnector(
        ConnectionConfig(
            id="r2-sq",
            name="R2 SQLite",
            engine=SQLDialect.SQLITE,
            database=str(db_path),
            read_only=True,
            use_sandbox_emulation=False,
        ),
        db_path=db_path,
    )
    q_pos = sqlite_conn.execute_query(
        "SELECT order_id, status FROM orders WHERE status = ? AND total_amount >= ? ORDER BY order_id LIMIT 5",
        params=("COMPLETED", 50000.0),
    )
    assert q_pos.success is True and q_pos.row_count == 5
    assert all(r[1] == "COMPLETED" for r in q_pos.rows)

    q_named = sqlite_conn.execute_query(
        "SELECT invoice_id, currency FROM invoices WHERE status = :st ORDER BY invoice_id LIMIT 3",
        params={"st": "PAID"},
    )
    assert q_named.success is True and q_named.row_count == 3

    ora_emu = SQLiteConnector(
        ConnectionConfig(
            id="r2-ora-emu",
            name="R2 Oracle Emu",
            engine=SQLDialect.ORACLE,
            database=str(db_path),
            read_only=True,
            use_sandbox_emulation=True,
        ),
        db_path=db_path,
    )
    q_emu_params = ora_emu.execute_query(
        "SELECT vendor_id, status FROM vendors WHERE status = :1 AND rating >= :2 FETCH FIRST 4 ROWS ONLY",
        params=("ACTIVE", 4.0),
    )
    assert q_emu_params.success is True and q_emu_params.row_count == 4
    assert q_emu_params.dialect_emulated is True

    # 2. health_check reports emulated dialect & row stats
    h_emu = ora_emu.health_check()
    assert h_emu["connected"] is True
    assert h_emu["dialect_emulated"] is True
    assert h_emu["table_count"] == 12
    assert h_emu["total_rows"] == 39155

    # 3. Query timeout enforcement via sqlite3 set_progress_handler
    slow_conn = SQLiteConnector(
        ConnectionConfig(
            id="r2-slow",
            name="R2 Slow",
            engine=SQLDialect.SQLITE,
            database=str(db_path),
            read_only=True,
            timeout_seconds=0.05,  # type: ignore[arg-type]
            use_sandbox_emulation=False,
        ),
        db_path=db_path,
    )
    heavy_sql = (
        "WITH RECURSIVE r(x) AS ("
        "SELECT 1 UNION ALL SELECT x + 1 FROM r WHERE x < 50000000"
        ") SELECT COUNT(*) FROM r"
    )
    timeout_res = slow_conn.execute_query(heavy_sql)
    assert timeout_res.success is False
    assert "timed out" in (timeout_res.error or "").lower()


# ---------------------------------------------------------------------------
# R3: Production Enterprise DB Adapter Acceptance & Error-Handling Tests
# ---------------------------------------------------------------------------


def test_r3_config_validation_and_odbc_escaping(tmp_path: Path) -> None:
    from db_connectors.security import ConfigValidationError, escape_odbc_value, validate_connection_config

    # Valid remote config passes
    valid_cfg = ConnectionConfig(
        id="c1",
        name="Valid Oracle",
        engine=SQLDialect.ORACLE,
        host="ora.internal",
        port=1521,
        service_name="ORCLPDB1",
        ssl_mode="verify-full",
    )
    validate_connection_config(valid_cfg)

    # Invalid configs fail with ConfigValidationError
    bad_cases = [
        {"port": -1},
        {"port": 70000},
        {"ssl_mode": "invalid_tls"},
        {"host": ""},
        {"timeout_seconds": 0},
        {"pool_size": 0},
        {"max_retries": -1},
        {"host": "bad\nhost"},
    ]
    for overrides in bad_cases:
        kw = {
            "id": "bad",
            "name": "Bad",
            "engine": SQLDialect.ORACLE,
            "host": "ora.internal",
            "port": 1521,
            **overrides,
        }
        with pytest.raises(ConfigValidationError):
            validate_connection_config(ConnectionConfig(**kw))

    # Custom DSN in extra_options allows empty host
    dsn_cfg = ConnectionConfig(
        id="dsn",
        name="DSN Oracle",
        engine=SQLDialect.ORACLE,
        host="",
        extra_options={"dsn": "(DESCRIPTION=...)"},
    )
    validate_connection_config(dsn_cfg)

    # ODBC escaping safely braces special characters
    assert escape_odbc_value("plain") == "plain"
    assert escape_odbc_value("p@ss;word{1}") == "{p@ss;word{1}}}"
    assert escape_odbc_value(" spaced ") == "{ spaced }"

    # ConnectionManager.create_connection rejects invalid config
    _, mgr = _make_manager(tmp_path)
    with pytest.raises(ConfigValidationError):
        mgr.create_connection(
            name="Bad Remote",
            engine="mssql",
            host="",
            use_sandbox_emulation=False,
        )


def test_r3_ssl_timeout_pk_introspection_params_and_readonly_enforcement(monkeypatch: pytest.MonkeyPatch) -> None:
    import datetime
    import decimal

    # 1. Oracle: TCPS + verify-full + call_timeout + v$version ORA-00942 fallback + PK fallback + JSON types + read-only block
    def ora_handler(sql: str, params: Any) -> dict[str, Any]:
        su = sql.upper()
        if "V$VERSION" in su:
            raise RuntimeError("ORA-00942: table or view does not exist")
        if "FROM DUAL" in su:
            return {"description": [("1",)], "rows": [(1,)]}
        if "USER_TAB_COLUMNS" in su:
            return {
                "description": [("TABLE_NAME",), ("COLUMN_NAME",), ("DATA_TYPE",), ("NULLABLE",)],
                "rows": [("INVOICES", "INVOICE_ID", "NUMBER", "N"), ("INVOICES", "NET_AMOUNT", "NUMBER", "Y")],
            }
        if "USER_CONS_COLUMNS" in su:
            raise RuntimeError("ORA-00942: insufficient view access")
        return {
            "description": [("ID",), ("AMT",), ("NAN_VAL",), ("DT",), ("RAW_BYTES",)],
            "rows": [
                (1, decimal.Decimal("125.50"), float("nan"), datetime.date(2025, 1, 17), b"ok"),
                (2, decimal.Decimal("NaN"), float("inf"), datetime.datetime(2025, 1, 17, 12, 0), b"hi"),
                (3, decimal.Decimal("99.00"), 1.5, None, b"x"),
            ],
        }

    ora_calls = _install_fake_driver(monkeypatch, "oracledb", ora_handler)
    ora_conn = create_connector(
        ConnectionConfig(
            id="ora-tls",
            name="TLS Oracle",
            engine=SQLDialect.ORACLE,
            host="ora-tls.corp",
            port=2484,
            service_name="SEC_PDB",
            username="sec_ro",
            password="Secret_Password_99!",
            timeout_seconds=12,
            ssl_mode="verify-full",
            ssl_ca="/etc/oracle/wallet",
            read_only=True,
            max_rows=2,
            use_sandbox_emulation=False,
        )
    )
    ora_test = ora_conn.test_connection()
    assert ora_test["connected"] is True
    assert "Oracle Database" in ora_test["server_version"]
    assert "PROTOCOL=TCPS" in ora_calls[-1]["kwargs"]["dsn"]
    assert ora_calls[-1]["kwargs"]["ssl_server_dn_match"] is True
    assert ora_calls[-1]["kwargs"]["wallet_location"] == "/etc/oracle/wallet"
    assert ora_calls[-1]["kwargs"]["tcp_connect_timeout"] == 12.0
    assert ora_calls[-1]["conn"].call_timeout == 12000
    assert all(c.closed for c in ora_calls[-1]["conn"].cursors)

    # Read-only native enforcement blocks DELETE upfront without connecting
    before_ora = len(ora_calls)
    ro_block = ora_conn.execute_query("DELETE FROM invoices WHERE invoice_id = 1")
    assert ro_block.success is False
    assert ro_block.error_detail is not None
    assert ro_block.error_detail["category"] == "SAFETY_BLOCKED"
    assert len(ora_calls) == before_ora

    # Parameterized 2-arg vs 1-arg cur.execute + fetchmany truncation + _json_safe
    q_np = ora_conn.execute_query("SELECT * FROM invoices", max_rows=2)
    assert q_np.success is True and q_np.truncated is True and q_np.row_count == 2
    assert q_np.rows[0] == [1, 125.5, None, "2025-01-17", "ok"]
    assert q_np.rows[1] == [2, None, None, "2025-01-17T12:00:00", "hi"]
    assert ora_calls[-1]["conn"].cursors[0].executed[0] == ("SELECT * FROM invoices", None)
    assert ora_calls[-1]["conn"].rolled_back is True

    q_p = ora_conn.execute_query("SELECT * FROM invoices WHERE invoice_id = :1", params=(1,))
    assert q_p.success is True
    assert ora_calls[-1]["conn"].cursors[0].executed[0][1] == (1,)

    # Schema fallback succeeds when user_cons_columns raises
    ora_schema = ora_conn.introspect_schema()
    assert ora_schema.as_table_column_map() == {"INVOICES": ["INVOICE_ID", "NET_AMOUNT"]}

    # 2. MSSQL: ODBC escaping + pyodbc.drivers() selection + PK introspection
    def ms_handler(sql: str, _params: Any) -> dict[str, Any]:
        su = sql.upper()
        if "INFORMATION_SCHEMA.COLUMNS" in su:
            return {
                "description": [("TABLE_SCHEMA",), ("TABLE_NAME",), ("COLUMN_NAME",), ("DATA_TYPE",), ("IS_NULLABLE",)],
                "rows": [("dbo", "invoices", "invoice_id", "int", "NO"), ("dbo", "invoices", "vendor_id", "int", "NO")],
            }
        if "INFORMATION_SCHEMA.TABLE_CONSTRAINTS" in su:
            return {
                "description": [("TABLE_SCHEMA",), ("TABLE_NAME",), ("COLUMN_NAME",)],
                "rows": [("dbo", "invoices", "invoice_id")],
            }
        return {"description": [("VER",)], "rows": [("Microsoft SQL Server 2022",)]}

    ms_calls = _install_fake_driver(
        monkeypatch,
        "pyodbc",
        ms_handler,
        extra_attrs={"drivers": lambda: ["ODBC Driver 17 for SQL Server"]},
    )
    ms_conn = create_connector(
        ConnectionConfig(
            id="ms-tls",
            name="TLS MSSQL",
            engine=SQLDialect.MSSQL,
            host="sql.corp",
            port=1433,
            database="FinanceDB",
            username="sa_ro",
            password="P@ss;word{1}",
            timeout_seconds=15,
            ssl_mode="verify-full",
            read_only=True,
            use_sandbox_emulation=False,
        )
    )
    assert ms_conn.test_connection()["connected"] is True
    conn_str = ms_calls[-1]["args"][0]
    assert "DRIVER={ODBC Driver 17 for SQL Server}" in conn_str
    assert "PWD={P@ss;word{1}}}" in conn_str
    assert "Encrypt=yes" in conn_str
    assert "TrustServerCertificate=no" in conn_str
    assert "ApplicationIntent=ReadOnly" in conn_str
    assert ms_calls[-1]["conn"].timeout == 15

    ms_schema = ms_conn.introspect_schema()
    assert ms_schema.tables[0].columns[0].is_primary_key is True
    assert ms_schema.tables[0].columns[1].is_primary_key is False

    # 3. MySQL: SSL dict + read_timeout + SET SESSION TRANSACTION READ ONLY + VIEW table_type
    def my_handler(sql: str, _params: Any) -> dict[str, Any]:
        su = sql.upper()
        if "SET SESSION TRANSACTION READ ONLY" in su:
            return {"description": None, "rows": []}
        if "SELECT VERSION()" in su:
            return {"description": [("VERSION()",)], "rows": [("8.0.36",)]}
        if "INFORMATION_SCHEMA.COLUMNS" in su:
            return {
                "description": [("TABLE_NAME",), ("COLUMN_NAME",), ("DATA_TYPE",), ("IS_NULLABLE",), ("COLUMN_KEY",)],
                "rows": [("v_active_vendors", "vendor_id", "int", "NO", "PRI")],
            }
        if "INFORMATION_SCHEMA.TABLES" in su:
            return {"description": [("TABLE_NAME",), ("TABLE_TYPE",)], "rows": [("v_active_vendors", "VIEW")]}
        return {"description": [], "rows": []}

    my_calls = _install_fake_driver(monkeypatch, "pymysql", my_handler)
    my_conn = create_connector(
        ConnectionConfig(
            id="my-tls",
            name="TLS MySQL",
            engine=SQLDialect.MYSQL,
            host="mysql.corp",
            port=3306,
            database="erp",
            username="ro",
            password="secret",
            timeout_seconds=9,
            ssl_mode="verify-ca",
            ssl_ca="/ca.pem",
            read_only=True,
            use_sandbox_emulation=False,
        )
    )
    my_schema = my_conn.introspect_schema()
    assert my_calls[-1]["kwargs"]["read_timeout"] == 9
    assert my_calls[-1]["kwargs"]["ssl"] == {"ca": "/ca.pem"}
    assert any("SET SESSION TRANSACTION READ ONLY" in c[0] for c in my_calls[-1]["conn"].cursors[0].executed)
    assert my_schema.tables[0].table_type == "VIEW"
    assert my_schema.tables[0].columns[0].is_primary_key is True

    # 4. Teradata: SSL kwargs + DBC.IndicesV PK enrichment
    def td_handler(sql: str, _params: Any) -> dict[str, Any]:
        su = sql.upper()
        if "DBC.COLUMNSV" in su:
            return {
                "description": [("TableName",), ("ColumnName",), ("ColumnType",), ("Nullable",)],
                "rows": [("shipments", "shipment_id", "I", "N"), ("shipments", "carrier", "CV", "Y")],
            }
        if "DBC.INDICESV" in su:
            return {"description": [("TableName",), ("ColumnName",), ("IndexType",)], "rows": [("shipments", "shipment_id", "P")]}
        return {"description": [("InfoData",)], "rows": [("17.20.03.15",)]}

    td_calls = _install_fake_driver(monkeypatch, "teradatasql", td_handler)
    td_conn = create_connector(
        ConnectionConfig(
            id="td-tls",
            name="TLS Teradata",
            engine=SQLDialect.TERADATA,
            host="td.corp",
            port=1025,
            database="EDW_PRD",
            username="td_ro",
            password="secret",
            ssl_mode="require",
            ssl_ca="/td_ca.pem",
            extra_options={"connect_timeout": 7, "request_timeout": 20},
            use_sandbox_emulation=False,
        )
    )
    td_schema = td_conn.introspect_schema()
    assert td_calls[-1]["kwargs"]["encryptdata"] == "true"
    assert td_calls[-1]["kwargs"]["sslmode"] == "REQUIRE"
    assert td_calls[-1]["kwargs"]["sslca"] == "/td_ca.pem"
    assert td_calls[-1]["kwargs"]["connect_timeout"] == 7
    assert td_calls[-1]["kwargs"]["request_timeout"] == 20
    assert td_schema.tables[0].columns[0].is_primary_key is True
    assert td_schema.tables[0].columns[1].is_primary_key is False


@pytest.mark.parametrize(
    ("exc", "expected_cat", "expected_retryable"),
    [
        (RuntimeError("ORA-01017: invalid username/password; logon denied"), "AUTH_ERROR", False),
        (RuntimeError("ORA-00942: table or view does not exist"), "OBJECT_NOT_FOUND", False),
        (RuntimeError("You have an error in your SQL syntax near 'FROMM'"), "SYNTAX_ERROR", False),
        (TimeoutError("HYT00: Query timeout expired"), "TIMEOUT_ERROR", True),
        (ConnectionError("Communication link failure: connection reset"), "CONNECTION_ERROR", True),
        (ImportError("No module named 'oracledb'"), "MISSING_DRIVER", False),
    ],
)
def test_r3_error_classification_and_secret_redaction(
    exc: Exception,
    expected_cat: str,
    expected_retryable: bool,
) -> None:
    from db_connectors.security import classify_db_error, sanitize_error_message

    detail = classify_db_error(exc, "oracle")
    assert detail["category"] == expected_cat
    assert detail["retryable"] is expected_retryable

    raw = "Failed for oracle://scott:TopSecret99@db.corp:1521 with PWD=TopSecret99; password=AnotherSecret on table ab"
    sanitized = sanitize_error_message(raw, secrets=("ab", "TopSecret99", "AnotherSecret"))
    assert "TopSecret99" not in sanitized
    assert "AnotherSecret" not in sanitized
    assert "scott:***@db.corp" in sanitized
    assert "table ab" in sanitized  # 2-char secret must NOT corrupt normal words


def test_r3_transient_retry_policy_on_reads_vs_non_retryable_and_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = {"count": 0}

    def flaky_handler(sql: str, _params: Any) -> dict[str, Any]:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise ConnectionError("Communication link failure: transient reset with PWD=TopSecret99")
        return {"description": [("VERSION()",)], "rows": [("8.0.36",)]}

    _install_fake_driver(monkeypatch, "pymysql", flaky_handler)
    cfg = ConnectionConfig(
        id="retry-my",
        name="Retry MySQL",
        engine=SQLDialect.MYSQL,
        host="mysql.corp",
        database="erp",
        username="u",
        password="TopSecret99",
        max_retries=2,
        retry_backoff_ms=0,
        read_only=False,
        use_sandbox_emulation=False,
    )
    conn = create_connector(cfg)

    # Idempotent reads retry up to max_retries and succeed on 3rd attempt
    res_test = conn.test_connection()
    assert res_test["connected"] is True
    assert attempts["count"] == 3

    attempts["count"] = 0
    res_q = conn.execute_query("SELECT 1")
    assert res_q.success is True
    assert attempts["count"] == 3

    # Non-read-only write must NEVER retry even on transient ConnectionError
    attempts["count"] = 0
    res_write = conn.execute_query("UPDATE orders SET status = 'CLOSED' WHERE order_id = 1")
    assert res_write.success is False
    assert attempts["count"] == 1
    assert res_write.error_detail is not None
    assert res_write.error_detail["category"] == "CONNECTION_ERROR"
    assert "TopSecret99" not in (res_write.error or "")

    # Non-retryable AUTH_ERROR must fail immediately without retrying
    auth_calls = {"count": 0}

    def auth_fail_handler(_sql: str, _params: Any) -> dict[str, Any]:
        auth_calls["count"] += 1
        raise RuntimeError("1045 Access denied for user 'u' (using password: YES)")

    _install_fake_driver(monkeypatch, "pymysql", auth_fail_handler)
    res_auth = conn.test_connection()
    assert res_auth["connected"] is False
    assert auth_calls["count"] == 1
    assert res_auth["error_detail"]["category"] == "AUTH_ERROR"


def test_r3_per_manager_pooling_recycling_isolation_and_config_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    ping_behavior = {"fail_next_ping": False}
    clock = {"now": 100.0}
    monkeypatch.setattr("db_connectors.pool.time.monotonic", lambda: clock["now"])

    def pool_handler(sql: str, _params: Any) -> dict[str, Any]:
        su = sql.upper()
        if su == "SELECT 1":
            if ping_behavior["fail_next_ping"]:
                ping_behavior["fail_next_ping"] = False
                raise ConnectionError("stale socket")
            return {"description": [("1",)], "rows": [(1,)]}
        if "SELECT VERSION()" in su:
            return {"description": [("VERSION()",)], "rows": [("8.0.36",)]}
        return {"description": [("val",)], "rows": [(42,)]}

    calls = _install_fake_driver(monkeypatch, "pymysql", pool_handler)

    storage1 = WorkspaceStorage(db_path=tmp_path / "ws1.db")
    vault1 = CredentialVault(key_path=tmp_path / ".v1.key")
    mgr1 = ConnectionManager(storage=storage1, vault=vault1, sandbox_db_path=tmp_path / "demo1.db")

    storage2 = WorkspaceStorage(db_path=tmp_path / "ws2.db")
    vault2 = CredentialVault(key_path=tmp_path / ".v2.key")
    mgr2 = ConnectionManager(storage=storage2, vault=vault2, sandbox_db_path=tmp_path / "demo2.db")

    created = mgr1.create_connection(
        name="Pooled MySQL",
        engine="mysql",
        host="mysql.corp",
        port=3306,
        database="erp",
        username="app_ro",
        password="secret",
        read_only=True,
        pool_size=3,
        max_overflow=2,
        pool_recycle_seconds=60,
        max_retries=2,
        ssl_mode="verify-full",
        extra_options={"custom_opt": "yes"},
        use_sandbox_emulation=False,
    )
    cid = created["id"]

    # Persistence: __adapter_config__ stored in extra_options_json, stripped from user-facing extra_options
    raw_row = storage1.get_connection_row(cid)
    assert raw_row is not None
    raw_json = json.loads(raw_row["extra_options_json"])
    assert "__adapter_config__" in raw_json
    loaded_cfg = mgr1.get_config(cid)
    assert loaded_cfg is not None
    assert loaded_cfg.pool_size == 3
    assert loaded_cfg.ssl_mode == "verify-full"
    assert loaded_cfg.extra_options == {"custom_opt": "yes"}
    assert "__adapter_config__" not in created["extra_options"]

    # Pool reuse across multiple queries
    assert mgr1.execute_query(cid, "SELECT 42").success is True
    assert mgr1.execute_query(cid, "SELECT 42").success is True
    assert len(calls) == 1
    health = mgr1.health_check(cid)
    assert health["connected"] is True
    assert health["pool_stats"]["created_total"] == 1
    assert health["pool_stats"]["idle"] == 1

    # Pre-borrow ping discards dead idle connection and opens a replacement
    ping_behavior["fail_next_ping"] = True
    assert mgr1.execute_query(cid, "SELECT 42").success is True
    assert len(calls) == 2
    assert mgr1.health_check(cid)["pool_stats"]["recycled_total"] == 1

    # pool_recycle_seconds eviction
    clock["now"] += 61.0
    assert mgr1.execute_query(cid, "SELECT 42").success is True
    assert len(calls) == 3
    assert mgr1.health_check(cid)["pool_stats"]["recycled_total"] == 2

    # Standalone create_connector remains unpooled
    standalone = create_connector(loaded_cfg)
    assert standalone.health_check()["pool_stats"] is None
    assert len(calls) == 4

    # Isolation across managers & cleanup on delete_connection / close_all
    created2 = mgr2.create_connection(
        name="Mgr2 MySQL",
        engine="mysql",
        host="mysql2.corp",
        database="erp2",
        username="u2",
        use_sandbox_emulation=False,
    )
    assert mgr2.execute_query(created2["id"], "SELECT 42").success is True
    assert mgr1.delete_connection(cid) is True
    assert mgr2.health_check(created2["id"])["pool_stats"]["closed"] is False
    mgr2.close_all()


def test_r3_connection_pool_concurrent_stress_timeout_eviction_and_config_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    import time
    from db_connectors.pool import ConnectionPool

    active_lock = threading.Lock()
    active = 0
    max_active = 0
    created: list[Any] = []

    class FakeConn:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.closed = False
            self.fail_ping = False

        def cursor(self) -> Any:
            conn = self

            class _Cur:
                description = [("1",)]

                def execute(self, _sql: str, _params: Any = None) -> None:
                    if conn.fail_ping:
                        raise ConnectionError("dead")

                def fetchone(self) -> tuple[int]:
                    return (1,)

                def close(self) -> None:
                    pass

            return _Cur()

        def rollback(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    def make_conn() -> FakeConn:
        with active_lock:
            c = FakeConn(len(created) + 1)
            created.append(c)
            return c

    pool = ConnectionPool("mysql", pool_size=2, max_overflow=2, pool_timeout_seconds=2.0)
    errors: list[str] = []

    def worker() -> None:
        nonlocal active, max_active
        for _ in range(20):
            try:
                with pool.connection(make_conn) as conn:
                    with active_lock:
                        active += 1
                        max_active = max(max_active, active)
                    time.sleep(0.001)
                    with active_lock:
                        active -= 1
                    assert not conn.closed
            except Exception as exc:
                with active_lock:
                    errors.append(repr(exc))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert max_active <= 4
    stats = pool.stats()
    assert stats["in_use"] == 0
    assert stats["idle"] == 2
    assert sum(1 for c in created if not c.closed) == 2

    # Exhaustion triggers TimeoutError
    t_pool = ConnectionPool("mysql", pool_size=1, max_overflow=1, pool_timeout_seconds=0.1)
    held = [t_pool.acquire(make_conn), t_pool.acquire(make_conn)]
    with pytest.raises(TimeoutError):
        t_pool.acquire(make_conn)
    for h in held:
        t_pool.release(h)
    t_pool.close_all()
    with pytest.raises(RuntimeError):
        t_pool.acquire(make_conn)

    # Failed connect_fn on empty pool releases slot cleanly for subsequent connections
    empty_pool = ConnectionPool("mysql", pool_size=1, max_overflow=0, pool_timeout_seconds=1.0)

    def bad_connect() -> FakeConn:
        raise ConnectionError("dial failed")

    with pytest.raises(ConnectionError):
        with empty_pool.connection(bad_connect):
            pass
    assert empty_pool.stats()["in_use"] == 0
    with empty_pool.connection(make_conn) as recovered:
        assert not recovered.closed
    empty_pool.close_all()
    pool.close_all()

    # ConnectionManager config update invalidates stale pool
    _install_fake_driver(
        monkeypatch,
        "pymysql",
        lambda sql, _p: {"description": [("1",)], "rows": [(1,)]},
    )
    storage, mgr = _make_manager(tmp_path)
    c_info = mgr.create_connection(
        name="Pool Config Test",
        engine="mysql",
        host="h1.internal",
        database="db1",
        username="u1",
        password="pw1",
        use_sandbox_emulation=False,
    )
    cid = c_info["id"]
    p1 = mgr._pools.get_or_create(mgr.get_config(cid))
    assert p1 is not None and not p1.stats()["closed"]

    cfg2 = mgr.get_config(cid)
    assert cfg2 is not None
    cfg2.host = "h2.internal"
    mgr._persist_config(cfg2)
    p2 = mgr._pools.get_or_create(mgr.get_config(cid))
    assert p2 is not None and p1 is not p2
    assert p1.stats()["closed"] is True
    assert p2.stats()["closed"] is False
    mgr.close_all()


def test_r2_all_12_table_join_and_literal_percent_s_placeholder(tmp_path: Path) -> None:
    import sqlite3
    from db_connectors.sandbox import SQLiteConnector, ensure_demo_database

    db_path = ensure_demo_database(tmp_path / "r2_join12.db")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            """
            SELECT d.department_name, e.full_name, c.customer_name, o.order_id,
                   p.product_name, oi.quantity, a.account_type, t.txn_type,
                   v.vendor_name, i.invoice_id, w.warehouse_code, s.shipment_id
            FROM shipments s
            INNER JOIN warehouses w ON s.warehouse_id = w.warehouse_id
            INNER JOIN orders o ON s.order_id = o.order_id
            INNER JOIN customers c ON o.customer_id = c.customer_id
            INNER JOIN employees e ON o.sales_rep_id = e.employee_id
            INNER JOIN departments d ON e.department_id = d.department_id
            INNER JOIN order_items oi ON o.order_id = oi.order_id
            INNER JOIN products p ON oi.product_id = p.product_id
            INNER JOIN accounts a ON c.customer_id = a.customer_id
            INNER JOIN transactions t ON a.account_id = t.account_id
            INNER JOIN invoices i ON d.department_id = i.department_id
            INNER JOIN vendors v ON i.vendor_id = v.vendor_id
            LIMIT 10
            """
        ).fetchall()
        assert len(rows) == 10
    finally:
        conn.close()

    my_emu = SQLiteConnector(
        ConnectionConfig(
            id="r2-my-lit",
            name="R2 MySQL Literal",
            engine=SQLDialect.MYSQL,
            database=str(db_path),
            read_only=True,
            use_sandbox_emulation=True,
        ),
        db_path=db_path,
    )
    res = my_emu.execute_query(
        "SELECT '100%s' AS pct, order_id FROM orders WHERE status = %s ORDER BY order_id LIMIT 2",
        params=("COMPLETED",),
    )
    assert res.success is True
    assert res.row_count == 2
    assert all(r[0] == "100%s" for r in res.rows)


def test_r3_direct_multistatement_readonly_and_invalid_max_rows_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _noop_handler(_sql: str, _params: Any) -> dict[str, Any]:
        return {"description": [("1",)], "rows": [(1,)]}

    ora_calls = _install_fake_driver(monkeypatch, "oracledb", _noop_handler)
    ms_calls = _install_fake_driver(monkeypatch, "pyodbc", _noop_handler)

    ora_conn = create_connector(
        ConnectionConfig(
            id="ro-multi-ora",
            name="RO Multi Oracle",
            engine=SQLDialect.ORACLE,
            host="ora.corp",
            port=1521,
            service_name="ORCL",
            username="ro",
            password="secret",
            read_only=True,
            use_sandbox_emulation=False,
        )
    )
    ms_conn = create_connector(
        ConnectionConfig(
            id="ro-multi-ms",
            name="RO Multi MSSQL",
            engine=SQLDialect.MSSQL,
            host="sql.corp",
            port=1433,
            database="DW",
            username="ro",
            password="secret",
            read_only=True,
            use_sandbox_emulation=False,
        )
    )

    # 1. Multi-statement batch with trailing write must be blocked upfront on read_only=True native connectors
    for conn, calls in ((ora_conn, ora_calls), (ms_conn, ms_calls)):
        res_multi = conn.execute_query("SELECT 1; DELETE FROM orders")
        assert res_multi.success is False
        assert res_multi.error_detail is not None
        assert res_multi.error_detail["category"] == "SAFETY_BLOCKED"
        assert len(calls) == 0

    # 2. max_rows <= 0 rejected upfront with CONFIG_ERROR on both direct connectors and ConnectionManager
    _, mgr = _make_manager(tmp_path)
    for bad_limit in (0, -1):
        res_ora = ora_conn.execute_query("SELECT 1 FROM DUAL", max_rows=bad_limit)
        assert res_ora.success is False
        assert res_ora.error_detail is not None
        assert res_ora.error_detail["category"] == "CONFIG_ERROR"
        assert len(ora_calls) == 0

        res_mgr = mgr.execute_query("sandbox-oracle", "SELECT order_id FROM orders FETCH FIRST 1 ROWS ONLY", max_rows=bad_limit)
        assert res_mgr.success is False
        assert res_mgr.error_detail is not None
        assert res_mgr.error_detail["category"] == "CONFIG_ERROR"
