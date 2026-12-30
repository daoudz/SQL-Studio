"""Enterprise DB Driver Adapters for Oracle, Microsoft SQL Server, MySQL, Teradata, and SQLite."""

from __future__ import annotations

import datetime
import decimal
import importlib.util
import math
import sys
import time
from typing import Any, Callable, TypeVar

from db_connectors.base import (
    BaseDBConnector,
    ColumnSchema,
    ConnectionConfig,
    ExplainPlanResult,
    QueryResult,
    SchemaMetadata,
    TableSchema,
    strip_explain_prefix,
)
from db_connectors.pool import ConnectionPool
from db_connectors.sandbox import SQLiteConnector
from db_connectors.security import (
    check_execution_guardrails,
    classify_db_error,
    escape_odbc_value,
    validate_connection_config,
)
from sql_engine.dialects import SQLDialect
from sql_engine.lexer import split_statements
from sql_engine.parser import parse_sql


T = TypeVar("T")

DRIVER_SPEC: dict[str, dict[str, Any]] = {
    "oracle": {
        "packages": ["oracledb", "cx_Oracle"],
        "install_cmd": "pip install oracledb",
        "default_port": 1521,
        "display_name": "Oracle Database",
    },
    "mssql": {
        "packages": ["pyodbc", "pymssql"],
        "install_cmd": "pip install pyodbc",
        "default_port": 1433,
        "display_name": "Microsoft SQL Server",
    },
    "mysql": {
        "packages": ["pymysql", "mysql.connector"],
        "install_cmd": "pip install pymysql",
        "default_port": 3306,
        "display_name": "MySQL / MariaDB",
    },
    "teradata": {
        "packages": ["teradatasql"],
        "install_cmd": "pip install teradatasql",
        "default_port": 1025,
        "display_name": "Teradata Vantage",
    },
    "sqlite": {
        "packages": ["sqlite3"],
        "install_cmd": "built-in (Python standard library)",
        "default_port": 0,
        "display_name": "SQLite / Multi-Dialect Sandbox",
    },
}


def _find_installed_driver(packages: list[str]) -> str | None:
    for pkg in packages:
        if pkg in sys.modules:
            return pkg
        try:
            if importlib.util.find_spec(pkg) is not None:
                return pkg
        except (ModuleNotFoundError, ValueError):
            continue
    return None


def get_driver_diagnostics() -> dict[str, dict[str, Any]]:
    """Inspect installed Python DB-API drivers for all supported enterprise engines."""
    report: dict[str, dict[str, Any]] = {}
    for engine, spec in DRIVER_SPEC.items():
        found = _find_installed_driver(spec["packages"])
        report[engine] = {
            "engine": engine,
            "display_name": spec["display_name"],
            "driver_installed": found is not None,
            "active_driver": found,
            "supported_drivers": spec["packages"],
            "install_hint": spec["install_cmd"],
            "default_port": spec["default_port"],
            "sandbox_emulation_available": True,
        }
    return report


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, decimal.Decimal):
        if value.is_nan() or value.is_infinite():
            return None
        try:
            fval = float(value)
            if math.isfinite(fval):
                return fval
        except (OverflowError, ValueError):
            pass
        return str(value)
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    return str(value)


def _has_params(params: Any) -> bool:
    if params is None:
        return False
    if isinstance(params, (list, tuple, dict, set)):
        return len(params) > 0
    return True


def _run_dbapi_query(
    conn: Any,
    sql: str,
    engine: str,
    max_rows: int,
    params: Any = None,
    read_only: bool = True,
) -> QueryResult:
    t0 = time.perf_counter()
    parsed = parse_sql(sql)
    cur = conn.cursor()
    try:
        if _has_params(params):
            cur.execute(sql, params)
        else:
            cur.execute(sql)
        if getattr(cur, "description", None) is not None:
            columns = [str(d[0]) for d in cur.description]
            fetched = cur.fetchmany(max_rows + 1)
            truncated = len(fetched) > max_rows
            rows = [[_json_safe(v) for v in r] for r in fetched[:max_rows]]
            if read_only and hasattr(conn, "rollback"):
                try:
                    conn.rollback()
                except Exception:
                    pass
            return QueryResult(
                success=True,
                engine=engine,
                statement_type=parsed.statement_type,
                columns=columns,
                rows=rows,
                row_count=len(rows),
                truncated=truncated,
                execution_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                executed_sql=sql,
            )
        if read_only:
            if hasattr(conn, "rollback"):
                try:
                    conn.rollback()
                except Exception:
                    pass
        else:
            conn.commit()
        return QueryResult(
            success=True,
            engine=engine,
            statement_type=parsed.statement_type,
            rows_affected=max(0, getattr(cur, "rowcount", 0) or 0),
            execution_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            executed_sql=sql,
        )
    except Exception:
        if hasattr(conn, "rollback"):
            try:
                conn.rollback()
            except Exception:
                pass
        raise
    finally:
        try:
            cur.close()
        except Exception:
            pass


class _EnterpriseConnectorBase(BaseDBConnector):
    """Shared connection pooling, retry/backoff, read-only enforcement, and error mapping."""

    engine_name: str = "unknown"

    def __init__(self, config: ConnectionConfig, pool: ConnectionPool | None = None) -> None:
        super().__init__(config)
        self.pool = pool

    def _secrets(self) -> tuple[str, ...]:
        return tuple(s for s in (self.config.password, self.config.ssl_key) if s)

    def _connect(self) -> Any:
        raise NotImplementedError

    def _with_connection(self, fn: Callable[[Any], T]) -> T:
        if self.pool is not None:
            with self.pool.connection(self._connect) as conn:
                return fn(conn)
        conn = self._connect()
        try:
            return fn(conn)
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _run_with_retry(self, fn: Callable[[], T], *, idempotent: bool) -> T:
        attempts = 1 + (max(0, int(self.config.max_retries)) if idempotent else 0)
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                detail = classify_db_error(exc, self.engine_name, secrets=self._secrets())
                if not idempotent or not detail["retryable"] or attempt >= attempts - 1:
                    raise
                delay_s = (max(0, int(self.config.retry_backoff_ms)) / 1000.0) * (2 ** attempt)
                if delay_s > 0:
                    time.sleep(delay_s)
        assert last_exc is not None
        raise last_exc

    def _error_detail(self, exc: Exception) -> dict[str, Any]:
        return classify_db_error(exc, self.engine_name, secrets=self._secrets())

    def _pool_stats(self) -> dict[str, Any] | None:
        return self.pool.stats() if self.pool is not None else None

    def _prepare_execute(self, sql: str, max_rows: int | None) -> tuple[QueryResult | None, int, bool, str]:
        parsed = parse_sql(sql)
        limit = self.config.max_rows if max_rows is None else int(max_rows)
        if limit < 1:
            msg = "max_rows must be >= 1."
            return (
                QueryResult(
                    success=False,
                    engine=self.engine_name,
                    statement_type=parsed.statement_type,
                    executed_sql=sql,
                    error=msg,
                    error_detail={
                        "category": "CONFIG_ERROR",
                        "code": None,
                        "retryable": False,
                        "message": msg,
                    },
                ),
                limit,
                False,
                parsed.statement_type,
            )

        if self.config.read_only:
            guard = check_execution_guardrails(sql, read_only=True, dialect=self.config.engine)
            if not guard.allowed:
                msg = "Blocked by read-only connection policy: " + " | ".join(guard.reasons)
                return (
                    QueryResult(
                        success=False,
                        engine=self.engine_name,
                        statement_type=guard.statement_type,
                        executed_sql=sql,
                        warnings=guard.warnings,
                        error=msg,
                        error_detail={
                            "category": "SAFETY_BLOCKED",
                            "code": None,
                            "retryable": False,
                            "message": msg,
                        },
                    ),
                    limit,
                    False,
                    guard.statement_type,
                )

        stmts = split_statements(sql)
        idempotent = bool(stmts) and all(parse_sql(s).is_read_only for s in stmts)
        return None, limit, idempotent, parsed.statement_type

    def health_check(self) -> dict[str, Any]:
        res = self.test_connection()
        out = dict(res)
        out["pool_stats"] = self._pool_stats()
        return out


class OracleConnector(_EnterpriseConnectorBase):
    """Oracle Database connector using python-oracledb (thin mode supported, no Instant Client required)."""

    engine_name = "oracle"

    def _connect(self) -> Any:
        validate_connection_config(self.config)
        try:
            import oracledb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("Oracle driver 'oracledb' is not installed. Run: pip install oracledb") from exc

        port = self.config.port or 1521
        service = self.config.service_name or self.config.database or "ORCLPDB1"
        ssl_mode = (self.config.ssl_mode or "prefer").strip().lower()

        if self.config.extra_options.get("dsn"):
            dsn = str(self.config.extra_options["dsn"])
        elif ssl_mode in ("require", "verify-ca", "verify-full"):
            dsn = (
                f"(DESCRIPTION=(ADDRESS=(PROTOCOL=TCPS)(HOST={self.config.host})(PORT={port}))"
                f"(CONNECT_DATA=(SERVICE_NAME={service})))"
            )
        else:
            dsn = f"{self.config.host}:{port}/{service}"

        kwargs: dict[str, Any] = {
            "user": self.config.username,
            "password": self.config.password,
            "dsn": dsn,
            "tcp_connect_timeout": float(self.config.timeout_seconds),
        }
        if ssl_mode == "verify-full":
            kwargs["ssl_server_dn_match"] = True
        if self.config.ssl_ca:
            kwargs["wallet_location"] = self.config.ssl_ca

        conn = oracledb.connect(**kwargs)
        if hasattr(conn, "call_timeout"):
            try:
                conn.call_timeout = int(self.config.timeout_seconds * 1000)
            except Exception:
                pass
        return conn

    def test_connection(self) -> dict[str, Any]:
        t0 = time.perf_counter()

        def _probe(conn: Any) -> str:
            cur = conn.cursor()
            try:
                try:
                    cur.execute("SELECT banner FROM v$version WHERE ROWNUM = 1")
                    row = cur.fetchone()
                    return str(row[0]) if row else "Oracle Database"
                except Exception as exc:
                    detail = self._error_detail(exc)
                    if detail["category"] in ("OBJECT_NOT_FOUND", "PERMISSION_ERROR"):
                        cur.execute("SELECT 1 FROM DUAL")
                        cur.fetchone()
                        return str(getattr(conn, "version", "Oracle Database"))
                    raise
            finally:
                try:
                    cur.close()
                except Exception:
                    pass

        try:
            ver = self._run_with_retry(lambda: self._with_connection(_probe), idempotent=True)
            return {
                "connected": True,
                "engine": "oracle",
                "server_version": ver,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            detail = self._error_detail(exc)
            return {
                "connected": False,
                "engine": "oracle",
                "error": detail["message"],
                "error_detail": detail,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def execute_query(self, sql: str, max_rows: int | None = None, params: Any = None) -> QueryResult:
        err_res, limit, idempotent, stmt_type = self._prepare_execute(sql, max_rows)
        if err_res is not None:
            return err_res
        clean_sql = sql.strip().rstrip(";")

        def _exec(conn: Any) -> QueryResult:
            if self.config.read_only and self.config.extra_options.get("session_read_only"):
                ro_cur = conn.cursor()
                try:
                    ro_cur.execute("SET TRANSACTION READ ONLY")
                except Exception:
                    pass
                finally:
                    try:
                        ro_cur.close()
                    except Exception:
                        pass
            return _run_dbapi_query(
                conn,
                clean_sql,
                "oracle",
                limit,
                params=params,
                read_only=self.config.read_only,
            )

        try:
            return self._run_with_retry(lambda: self._with_connection(_exec), idempotent=idempotent)
        except Exception as exc:
            detail = self._error_detail(exc)
            return QueryResult(
                success=False,
                engine="oracle",
                statement_type=stmt_type,
                executed_sql=sql,
                error=detail["message"],
                error_detail=detail,
            )

    def explain_query(self, sql: str) -> ExplainPlanResult:
        t0 = time.perf_counter()
        clean_sql = strip_explain_prefix(sql)
        if not clean_sql:
            return ExplainPlanResult(success=False, engine="oracle", error="SQL query is empty.")

        def _explain(conn: Any) -> ExplainPlanResult:
            cur = conn.cursor()
            try:
                cur.execute(f"EXPLAIN PLAN FOR {clean_sql}")
                cur.execute("SELECT PLAN_TABLE_OUTPUT FROM TABLE(DBMS_XPLAN.DISPLAY())")
                rows = cur.fetchall()
            finally:
                try:
                    cur.close()
                except Exception:
                    pass
            plan_lines = [str(r[0]) for r in rows if r]
            plan_rows = [{"line": idx + 1, "detail": line} for idx, line in enumerate(plan_lines)]
            warnings: list[str] = []
            joined = "\n".join(plan_lines).upper()
            if "TABLE ACCESS FULL" in joined:
                warnings.append("Oracle TABLE ACCESS FULL detected: verify selective predicates and supporting indexes.")
            if "MERGE JOIN CARTESIAN" in joined:
                warnings.append("Oracle CARTESIAN join detected: check missing join predicates or stale statistics.")
            return ExplainPlanResult(
                success=True,
                engine="oracle",
                plan_lines=plan_lines,
                plan_rows=plan_rows,
                warnings=warnings,
                executed_sql=clean_sql,
                execution_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        try:
            return self._run_with_retry(lambda: self._with_connection(_explain), idempotent=True)
        except Exception as exc:
            detail = self._error_detail(exc)
            return ExplainPlanResult(
                success=False,
                engine="oracle",
                executed_sql=clean_sql,
                execution_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=detail["message"],
                error_detail=detail,
            )

    def introspect_schema(self) -> SchemaMetadata:
        def _introspect(conn: Any) -> SchemaMetadata:
            tables_map: dict[str, list[ColumnSchema]] = {}
            pk_cols: set[tuple[str, str]] = set()
            cur = conn.cursor()
            try:
                cur.execute(
                    "SELECT table_name, column_name, data_type, nullable "
                    "FROM user_tab_columns ORDER BY table_name, column_id"
                )
                for row in cur.fetchall():
                    if len(row) < 4:
                        continue
                    tname, cname, dtype, nullable = row[0], row[1], row[2], row[3]
                    tables_map.setdefault(str(tname), []).append(
                        ColumnSchema(name=str(cname), data_type=str(dtype), nullable=(str(nullable).upper() == "Y"))
                    )
                try:
                    cur.execute(
                        "SELECT ucc.table_name, ucc.column_name "
                        "FROM user_cons_columns ucc "
                        "JOIN user_constraints uc ON ucc.constraint_name = uc.constraint_name "
                        "WHERE uc.constraint_type = 'P'"
                    )
                    for row in cur.fetchall():
                        if len(row) >= 2:
                            tname_pk, cname_pk = str(row[0]), str(row[1])
                            if tname_pk in tables_map:
                                pk_cols.add((tname_pk, cname_pk))
                except Exception:
                    pass
            finally:
                try:
                    cur.close()
                except Exception:
                    pass

            for tname, cols in tables_map.items():
                for col in cols:
                    if (tname, col.name) in pk_cols:
                        col.is_primary_key = True

            return SchemaMetadata(
                connection_id=self.config.id,
                engine="oracle",
                database=self.config.service_name or self.config.database,
                tables=[
                    TableSchema(name=t, schema_name=self.config.username.upper() or "USER", columns=cols)
                    for t, cols in tables_map.items()
                ],
            )

        return self._run_with_retry(lambda: self._with_connection(_introspect), idempotent=True)


class MSSQLConnector(_EnterpriseConnectorBase):
    """Microsoft SQL Server connector via pyodbc or pymssql."""

    engine_name = "mssql"

    def _select_odbc_driver(self, pyodbc_mod: Any) -> str:
        explicit = self.config.extra_options.get("odbc_driver")
        if explicit:
            return str(explicit)
        if hasattr(pyodbc_mod, "drivers"):
            try:
                available = list(pyodbc_mod.drivers())
                for candidate in ("ODBC Driver 18 for SQL Server", "ODBC Driver 17 for SQL Server", "SQL Server"):
                    if candidate in available:
                        return candidate
            except Exception:
                pass
        return "ODBC Driver 18 for SQL Server"

    def _connect(self) -> Any:
        validate_connection_config(self.config)
        port = self.config.port or 1433
        ssl_mode = (self.config.ssl_mode or "prefer").strip().lower()

        if _find_installed_driver(["pyodbc"]) is not None:
            import pyodbc  # type: ignore[import-not-found]

            driver = self._select_odbc_driver(pyodbc).replace("}", "}}")
            encrypt = "no" if ssl_mode == "disable" else "yes"
            default_trust = "no" if ssl_mode in ("verify-ca", "verify-full") else "yes"
            trust = str(self.config.extra_options.get("trust_server_certificate", default_trust))
            parts = [
                f"DRIVER={{{driver}}}",
                f"SERVER={escape_odbc_value(f'{self.config.host},{port}')}",
                f"DATABASE={escape_odbc_value(self.config.database)}",
                f"UID={escape_odbc_value(self.config.username)}",
                f"PWD={escape_odbc_value(self.config.password)}",
                f"Encrypt={encrypt}",
                f"TrustServerCertificate={escape_odbc_value(trust)}",
                f"Connection Timeout={int(self.config.timeout_seconds)}",
            ]
            if self.config.read_only:
                parts.append("ApplicationIntent=ReadOnly")
            conn_str = ";".join(parts) + ";"
            conn = pyodbc.connect(conn_str, timeout=self.config.timeout_seconds)
            if hasattr(conn, "timeout"):
                try:
                    conn.timeout = int(self.config.timeout_seconds)
                except Exception:
                    pass
            return conn

        if _find_installed_driver(["pymssql"]) is not None:
            import pymssql  # type: ignore[import-not-found]

            return pymssql.connect(
                server=self.config.host,
                port=port,
                user=self.config.username,
                password=self.config.password,
                database=self.config.database,
                login_timeout=self.config.timeout_seconds,
                timeout=self.config.timeout_seconds,
            )

        raise ImportError("MSSQL driver ('pyodbc' or 'pymssql') is not installed. Run: pip install pyodbc")

    def test_connection(self) -> dict[str, Any]:
        t0 = time.perf_counter()

        def _probe(conn: Any) -> str:
            cur = conn.cursor()
            try:
                cur.execute("SELECT @@VERSION")
                row = cur.fetchone()
                return str(row[0]).splitlines()[0] if row else "Microsoft SQL Server"
            finally:
                try:
                    cur.close()
                except Exception:
                    pass

        try:
            ver = self._run_with_retry(lambda: self._with_connection(_probe), idempotent=True)
            return {
                "connected": True,
                "engine": "mssql",
                "server_version": ver,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            detail = self._error_detail(exc)
            return {
                "connected": False,
                "engine": "mssql",
                "error": detail["message"],
                "error_detail": detail,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def execute_query(self, sql: str, max_rows: int | None = None, params: Any = None) -> QueryResult:
        err_res, limit, idempotent, stmt_type = self._prepare_execute(sql, max_rows)
        if err_res is not None:
            return err_res
        clean_sql = sql.strip()

        def _exec(conn: Any) -> QueryResult:
            return _run_dbapi_query(
                conn,
                clean_sql,
                "mssql",
                limit,
                params=params,
                read_only=self.config.read_only,
            )

        try:
            return self._run_with_retry(lambda: self._with_connection(_exec), idempotent=idempotent)
        except Exception as exc:
            detail = self._error_detail(exc)
            return QueryResult(
                success=False,
                engine="mssql",
                statement_type=stmt_type,
                executed_sql=sql,
                error=detail["message"],
                error_detail=detail,
            )

    def explain_query(self, sql: str) -> ExplainPlanResult:
        t0 = time.perf_counter()
        clean_sql = strip_explain_prefix(sql)
        if not clean_sql:
            return ExplainPlanResult(success=False, engine="mssql", error="SQL query is empty.")

        def _explain(conn: Any) -> ExplainPlanResult:
            cur = conn.cursor()
            try:
                cur.execute("SET SHOWPLAN_TEXT ON")
                rows: list[Any] = []
                try:
                    cur.execute(clean_sql)
                    while True:
                        if getattr(cur, "description", None) is not None:
                            rows.extend(cur.fetchall())
                        if not (hasattr(cur, "nextset") and cur.nextset()):
                            break
                finally:
                    try:
                        cur.execute("SET SHOWPLAN_TEXT OFF")
                    except Exception:
                        pass
            finally:
                try:
                    cur.close()
                except Exception:
                    pass
            plan_lines = [str(r[0]) for r in rows if r]
            plan_rows = [{"line": idx + 1, "detail": line} for idx, line in enumerate(plan_lines)]
            warnings: list[str] = []
            joined = "\n".join(plan_lines).upper()
            if "TABLE SCAN" in joined:
                warnings.append("MSSQL Table Scan detected: consider adding a clustered or covering nonclustered index.")
            if "CLUSTERED INDEX SCAN" in joined:
                warnings.append("MSSQL Clustered Index Scan detected: verify SARGable predicates for index seek.")
            if "KEY LOOKUP" in joined:
                warnings.append("MSSQL Key Lookup detected: consider INCLUDE columns on the nonclustered index.")
            return ExplainPlanResult(
                success=True,
                engine="mssql",
                plan_lines=plan_lines,
                plan_rows=plan_rows,
                warnings=warnings,
                executed_sql=clean_sql,
                execution_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        try:
            return self._run_with_retry(lambda: self._with_connection(_explain), idempotent=True)
        except Exception as exc:
            detail = self._error_detail(exc)
            return ExplainPlanResult(
                success=False,
                engine="mssql",
                executed_sql=clean_sql,
                execution_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=detail["message"],
                error_detail=detail,
            )

    def introspect_schema(self) -> SchemaMetadata:
        def _introspect(conn: Any) -> SchemaMetadata:
            tables_map: dict[tuple[str, str], list[ColumnSchema]] = {}
            pk_cols: set[tuple[str, str, str]] = set()
            cur = conn.cursor()
            try:
                cur.execute(
                    "SELECT TABLE_SCHEMA, TABLE_NAME, COLUMN_NAME, DATA_TYPE, IS_NULLABLE "
                    "FROM INFORMATION_SCHEMA.COLUMNS ORDER BY TABLE_SCHEMA, TABLE_NAME, ORDINAL_POSITION"
                )
                for row in cur.fetchall():
                    if len(row) < 5:
                        continue
                    sch, tname, cname, dtype, nullable = row[0], row[1], row[2], row[3], row[4]
                    tables_map.setdefault((str(sch), str(tname)), []).append(
                        ColumnSchema(name=str(cname), data_type=str(dtype), nullable=(str(nullable).upper() == "YES"))
                    )
                try:
                    cur.execute(
                        "SELECT kcu.TABLE_SCHEMA, kcu.TABLE_NAME, kcu.COLUMN_NAME "
                        "FROM INFORMATION_SCHEMA.TABLE_CONSTRAINTS tc "
                        "JOIN INFORMATION_SCHEMA.KEY_COLUMN_USAGE kcu "
                        "  ON tc.CONSTRAINT_NAME = kcu.CONSTRAINT_NAME "
                        "  AND tc.TABLE_SCHEMA = kcu.TABLE_SCHEMA "
                        "WHERE tc.CONSTRAINT_TYPE = 'PRIMARY KEY'"
                    )
                    for row in cur.fetchall():
                        if len(row) >= 3:
                            key = (str(row[0]), str(row[1]))
                            if key in tables_map:
                                pk_cols.add((key[0], key[1], str(row[2])))
                except Exception:
                    pass
            finally:
                try:
                    cur.close()
                except Exception:
                    pass

            for (sch, tname), cols in tables_map.items():
                for col in cols:
                    if (sch, tname, col.name) in pk_cols:
                        col.is_primary_key = True

            return SchemaMetadata(
                connection_id=self.config.id,
                engine="mssql",
                database=self.config.database,
                tables=[TableSchema(name=t, schema_name=s, columns=cols) for (s, t), cols in tables_map.items()],
            )

        return self._run_with_retry(lambda: self._with_connection(_introspect), idempotent=True)


class MySQLConnector(_EnterpriseConnectorBase):
    """MySQL / MariaDB connector via pymysql or mysql-connector-python."""

    engine_name = "mysql"

    def _connect(self) -> Any:
        validate_connection_config(self.config)
        port = self.config.port or 3306
        ssl_mode = (self.config.ssl_mode or "prefer").strip().lower()

        if _find_installed_driver(["pymysql"]) is not None:
            import pymysql  # type: ignore[import-not-found]

            kwargs: dict[str, Any] = {
                "host": self.config.host,
                "port": port,
                "user": self.config.username,
                "password": self.config.password,
                "database": self.config.database,
                "connect_timeout": self.config.timeout_seconds,
                "read_timeout": self.config.timeout_seconds,
                "write_timeout": self.config.timeout_seconds,
                "charset": "utf8mb4",
                "autocommit": False,
            }
            if ssl_mode != "disable":
                ssl_cfg: dict[str, Any] = {}
                if self.config.ssl_ca:
                    ssl_cfg["ca"] = self.config.ssl_ca
                if self.config.ssl_cert:
                    ssl_cfg["cert"] = self.config.ssl_cert
                if self.config.ssl_key:
                    ssl_cfg["key"] = self.config.ssl_key
                if ssl_cfg or ssl_mode in ("require", "verify-ca", "verify-full"):
                    kwargs["ssl"] = ssl_cfg
            conn = pymysql.connect(**kwargs)
        elif _find_installed_driver(["mysql.connector"]) is not None:
            import mysql.connector  # type: ignore[import-not-found]

            kwargs = {
                "host": self.config.host,
                "port": port,
                "user": self.config.username,
                "password": self.config.password,
                "database": self.config.database,
                "connection_timeout": self.config.timeout_seconds,
                "autocommit": False,
            }
            if ssl_mode == "disable":
                kwargs["ssl_disabled"] = True
            else:
                if self.config.ssl_ca:
                    kwargs["ssl_ca"] = self.config.ssl_ca
                if self.config.ssl_cert:
                    kwargs["ssl_cert"] = self.config.ssl_cert
                if self.config.ssl_key:
                    kwargs["ssl_key"] = self.config.ssl_key
            conn = mysql.connector.connect(**kwargs)
        else:
            raise ImportError(
                "MySQL driver ('pymysql' or 'mysql-connector-python') is not installed. Run: pip install pymysql"
            )

        if self.config.read_only:
            cur = None
            try:
                cur = conn.cursor()
                cur.execute("SET SESSION TRANSACTION READ ONLY")
            except Exception:
                pass
            finally:
                if cur is not None:
                    try:
                        cur.close()
                    except Exception:
                        pass
        return conn

    def test_connection(self) -> dict[str, Any]:
        t0 = time.perf_counter()

        def _probe(conn: Any) -> str:
            cur = conn.cursor()
            try:
                cur.execute("SELECT VERSION()")
                row = cur.fetchone()
                return f"MySQL {row[0]}" if row else "MySQL"
            finally:
                try:
                    cur.close()
                except Exception:
                    pass

        try:
            ver = self._run_with_retry(lambda: self._with_connection(_probe), idempotent=True)
            return {
                "connected": True,
                "engine": "mysql",
                "server_version": ver,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            detail = self._error_detail(exc)
            return {
                "connected": False,
                "engine": "mysql",
                "error": detail["message"],
                "error_detail": detail,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def execute_query(self, sql: str, max_rows: int | None = None, params: Any = None) -> QueryResult:
        err_res, limit, idempotent, stmt_type = self._prepare_execute(sql, max_rows)
        if err_res is not None:
            return err_res
        clean_sql = sql.strip()

        def _exec(conn: Any) -> QueryResult:
            return _run_dbapi_query(
                conn,
                clean_sql,
                "mysql",
                limit,
                params=params,
                read_only=self.config.read_only,
            )

        try:
            return self._run_with_retry(lambda: self._with_connection(_exec), idempotent=idempotent)
        except Exception as exc:
            detail = self._error_detail(exc)
            return QueryResult(
                success=False,
                engine="mysql",
                statement_type=stmt_type,
                executed_sql=sql,
                error=detail["message"],
                error_detail=detail,
            )

    def explain_query(self, sql: str) -> ExplainPlanResult:
        t0 = time.perf_counter()
        clean_sql = strip_explain_prefix(sql)
        if not clean_sql:
            return ExplainPlanResult(success=False, engine="mysql", error="SQL query is empty.")

        def _explain(conn: Any) -> ExplainPlanResult:
            cur = conn.cursor()
            try:
                cur.execute(f"EXPLAIN {clean_sql}")
                cols = [str(d[0]) for d in (cur.description or [])]
                rows = cur.fetchall()
            finally:
                try:
                    cur.close()
                except Exception:
                    pass
            plan_rows: list[dict[str, Any]] = []
            plan_lines: list[str] = []
            warnings: list[str] = []
            for idx, row in enumerate(rows):
                if cols:
                    item = {cols[i]: _json_safe(row[i]) for i in range(min(len(cols), len(row)))}
                else:
                    item = {"line": idx + 1, "detail": " | ".join(str(v) for v in row)}
                plan_rows.append(item)
                plan_lines.append(" | ".join(f"{k}={v}" for k, v in item.items()))
                access_type = str(item.get("type", "")).upper()
                extra = str(item.get("Extra", "") or item.get("extra", ""))
                if access_type == "ALL":
                    warnings.append(f"MySQL full table scan (type=ALL) on table '{item.get('table', '?')}': add an index.")
                if "USING FILESORT" in extra.upper():
                    warnings.append(f"MySQL Using filesort on '{item.get('table', '?')}': consider composite index for ORDER BY.")
                if "USING TEMPORARY" in extra.upper():
                    warnings.append(f"MySQL Using temporary table on '{item.get('table', '?')}': review GROUP BY/DISTINCT indexing.")
            return ExplainPlanResult(
                success=True,
                engine="mysql",
                plan_lines=plan_lines,
                plan_rows=plan_rows,
                warnings=warnings,
                executed_sql=clean_sql,
                execution_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        try:
            return self._run_with_retry(lambda: self._with_connection(_explain), idempotent=True)
        except Exception as exc:
            detail = self._error_detail(exc)
            return ExplainPlanResult(
                success=False,
                engine="mysql",
                executed_sql=clean_sql,
                execution_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=detail["message"],
                error_detail=detail,
            )

    def introspect_schema(self) -> SchemaMetadata:
        def _introspect(conn: Any) -> SchemaMetadata:
            tables_map: dict[str, list[ColumnSchema]] = {}
            table_types: dict[str, str] = {}
            cur = conn.cursor()
            try:
                cur.execute(
                    "SELECT TABLE_NAME, COLUMN_NAME, DATA_TYPE, IS_NULLABLE, COLUMN_KEY "
                    "FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_SCHEMA = DATABASE() "
                    "ORDER BY TABLE_NAME, ORDINAL_POSITION"
                )
                for row in cur.fetchall():
                    if len(row) < 5:
                        continue
                    tname, cname, dtype, nullable, ckey = row[0], row[1], row[2], row[3], row[4]
                    tables_map.setdefault(str(tname), []).append(
                        ColumnSchema(
                            name=str(cname),
                            data_type=str(dtype),
                            nullable=(str(nullable).upper() == "YES"),
                            is_primary_key=(str(ckey).upper() == "PRI"),
                        )
                    )
                try:
                    cur.execute(
                        "SELECT TABLE_NAME, TABLE_TYPE FROM INFORMATION_SCHEMA.TABLES "
                        "WHERE TABLE_SCHEMA = DATABASE()"
                    )
                    for row in cur.fetchall():
                        if len(row) >= 2:
                            tname = str(row[0])
                            if tname in tables_map:
                                raw_type = str(row[1]).upper()
                                table_types[tname] = "VIEW" if "VIEW" in raw_type else "TABLE"
                except Exception:
                    pass
            finally:
                try:
                    cur.close()
                except Exception:
                    pass
            return SchemaMetadata(
                connection_id=self.config.id,
                engine="mysql",
                database=self.config.database,
                tables=[
                    TableSchema(
                        name=t,
                        schema_name=self.config.database,
                        table_type=table_types.get(t, "TABLE"),
                        columns=cols,
                    )
                    for t, cols in tables_map.items()
                ],
            )

        return self._run_with_retry(lambda: self._with_connection(_introspect), idempotent=True)


class TeradataConnector(_EnterpriseConnectorBase):
    """Teradata Vantage connector via official teradatasql driver."""

    engine_name = "teradata"

    def _connect(self) -> Any:
        validate_connection_config(self.config)
        try:
            import teradatasql  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("Teradata driver 'teradatasql' is not installed. Run: pip install teradatasql") from exc

        kwargs: dict[str, Any] = {
            "host": self.config.host,
            "user": self.config.username,
            "password": self.config.password,
        }
        if self.config.database:
            kwargs["database"] = self.config.database
        if self.config.port:
            kwargs["dbs_port"] = str(self.config.port)
        if self.config.extra_options.get("logmech"):
            kwargs["logmech"] = self.config.extra_options["logmech"]
        if self.config.extra_options.get("tmode"):
            kwargs["tmode"] = self.config.extra_options["tmode"]

        ssl_mode = (self.config.ssl_mode or "prefer").strip().lower()
        if ssl_mode in ("require", "verify-ca", "verify-full"):
            kwargs["encryptdata"] = "true"
            kwargs["sslmode"] = ssl_mode.upper()
        elif ssl_mode == "disable":
            kwargs["encryptdata"] = "false"
            kwargs["sslmode"] = "DISABLE"
        if self.config.ssl_ca:
            kwargs["sslca"] = self.config.ssl_ca
        if self.config.extra_options.get("connect_timeout") is not None:
            kwargs["connect_timeout"] = int(self.config.extra_options["connect_timeout"])
        if self.config.extra_options.get("request_timeout") is not None:
            kwargs["request_timeout"] = int(self.config.extra_options["request_timeout"])

        return teradatasql.connect(**kwargs)

    def test_connection(self) -> dict[str, Any]:
        t0 = time.perf_counter()

        def _probe(conn: Any) -> str:
            cur = conn.cursor()
            try:
                cur.execute("SELECT InfoData FROM DBC.DBCInfoV WHERE InfoKey = 'VERSION'")
                row = cur.fetchone()
                return f"Teradata {row[0]}" if row else "Teradata Vantage"
            finally:
                try:
                    cur.close()
                except Exception:
                    pass

        try:
            ver = self._run_with_retry(lambda: self._with_connection(_probe), idempotent=True)
            return {
                "connected": True,
                "engine": "teradata",
                "server_version": ver,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            detail = self._error_detail(exc)
            return {
                "connected": False,
                "engine": "teradata",
                "error": detail["message"],
                "error_detail": detail,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def execute_query(self, sql: str, max_rows: int | None = None, params: Any = None) -> QueryResult:
        err_res, limit, idempotent, stmt_type = self._prepare_execute(sql, max_rows)
        if err_res is not None:
            return err_res
        clean_sql = sql.strip()

        def _exec(conn: Any) -> QueryResult:
            return _run_dbapi_query(
                conn,
                clean_sql,
                "teradata",
                limit,
                params=params,
                read_only=self.config.read_only,
            )

        try:
            return self._run_with_retry(lambda: self._with_connection(_exec), idempotent=idempotent)
        except Exception as exc:
            detail = self._error_detail(exc)
            return QueryResult(
                success=False,
                engine="teradata",
                statement_type=stmt_type,
                executed_sql=sql,
                error=detail["message"],
                error_detail=detail,
            )

    def explain_query(self, sql: str) -> ExplainPlanResult:
        t0 = time.perf_counter()
        clean_sql = strip_explain_prefix(sql)
        if not clean_sql:
            return ExplainPlanResult(success=False, engine="teradata", error="SQL query is empty.")

        def _explain(conn: Any) -> ExplainPlanResult:
            cur = conn.cursor()
            try:
                cur.execute(f"EXPLAIN {clean_sql}")
                rows = cur.fetchall()
            finally:
                try:
                    cur.close()
                except Exception:
                    pass
            plan_lines = [str(r[0]) for r in rows if r]
            plan_rows = [{"line": idx + 1, "detail": line} for idx, line in enumerate(plan_lines)]
            warnings: list[str] = []
            joined = "\n".join(plan_lines).lower()
            if "all-rows scan" in joined:
                warnings.append("Teradata all-rows scan detected: check Primary Index / Secondary Index alignment and COLLECT STATISTICS.")
            if "product join" in joined:
                warnings.append("Teradata product join detected: verify join conditions and avoid NOT IN subqueries.")
            if "redistributed" in joined:
                warnings.append("Teradata spool redistribution detected: align join keys with table Primary Index if possible.")
            return ExplainPlanResult(
                success=True,
                engine="teradata",
                plan_lines=plan_lines,
                plan_rows=plan_rows,
                warnings=warnings,
                executed_sql=clean_sql,
                execution_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        try:
            return self._run_with_retry(lambda: self._with_connection(_explain), idempotent=True)
        except Exception as exc:
            detail = self._error_detail(exc)
            return ExplainPlanResult(
                success=False,
                engine="teradata",
                executed_sql=clean_sql,
                execution_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=detail["message"],
                error_detail=detail,
            )

    def introspect_schema(self) -> SchemaMetadata:
        db_name = self.config.database or self.config.username

        def _introspect(conn: Any) -> SchemaMetadata:
            tables_map: dict[str, list[ColumnSchema]] = {}
            pk_cols: set[tuple[str, str]] = set()
            cur = conn.cursor()
            try:
                cur.execute(
                    "LOCKING ROW FOR ACCESS "
                    "SELECT TableName, ColumnName, ColumnType, Nullable "
                    "FROM DBC.ColumnsV WHERE DatabaseName = ? ORDER BY TableName, ColumnId",
                    [db_name],
                )
                for row in cur.fetchall():
                    if len(row) < 4:
                        continue
                    tname, cname, dtype, nullable = row[0], row[1], row[2], row[3]
                    tables_map.setdefault(str(tname).strip(), []).append(
                        ColumnSchema(
                            name=str(cname).strip(),
                            data_type=str(dtype).strip(),
                            nullable=(str(nullable).strip().upper() == "Y"),
                        )
                    )
                try:
                    cur.execute(
                        "LOCKING ROW FOR ACCESS "
                        "SELECT TableName, ColumnName, IndexType "
                        "FROM DBC.IndicesV WHERE DatabaseName = ? AND IndexType IN ('K', 'P', 'U')",
                        [db_name],
                    )
                    for row in cur.fetchall():
                        if len(row) >= 3:
                            tname_pk = str(row[0]).strip()
                            cname_pk = str(row[1]).strip()
                            if tname_pk in tables_map:
                                pk_cols.add((tname_pk, cname_pk))
                except Exception:
                    pass
            finally:
                try:
                    cur.close()
                except Exception:
                    pass

            for tname, cols in tables_map.items():
                for col in cols:
                    if (tname, col.name) in pk_cols:
                        col.is_primary_key = True

            return SchemaMetadata(
                connection_id=self.config.id,
                engine="teradata",
                database=db_name,
                tables=[TableSchema(name=t, schema_name=db_name, columns=cols) for t, cols in tables_map.items()],
            )

        return self._run_with_retry(lambda: self._with_connection(_introspect), idempotent=True)


def create_connector(
    config: ConnectionConfig,
    sandbox_db_path: str | None = None,
    pool: ConnectionPool | None = None,
) -> BaseDBConnector:
    """Instantiate the appropriate connector (live native driver or local dialect sandbox)."""
    if config.use_sandbox_emulation or config.engine == SQLDialect.SQLITE:
        return SQLiteConnector(
            config,
            db_path=sandbox_db_path or (config.database if config.engine == SQLDialect.SQLITE and config.database else None),
        )
    if config.engine == SQLDialect.ORACLE:
        return OracleConnector(config, pool=pool)
    if config.engine == SQLDialect.MSSQL:
        return MSSQLConnector(config, pool=pool)
    if config.engine == SQLDialect.MYSQL:
        return MySQLConnector(config, pool=pool)
    if config.engine == SQLDialect.TERADATA:
        return TeradataConnector(config, pool=pool)
    raise ValueError(f"Unsupported database engine: {config.engine}")
