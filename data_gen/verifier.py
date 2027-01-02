"""Read-only SQL execution verifier with strict schema/dialect validation and non-trivial result checks."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from sql_engine.transpiler import transpile_sql
from sql_engine.validator import validate_sql


@dataclass(frozen=True)
class VerificationOutcome:
    passed: bool
    reason: str
    error: str | None
    row_count: int
    result_hash: str | None
    sqlite_sql: str | None
    method: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "error": self.error,
            "row_count": self.row_count,
            "result_hash": self.result_hash,
            "method": self.method,
        }


def is_non_trivial_result(rows: list[tuple[Any, ...]]) -> tuple[bool, str]:
    """Reject empty, all-NULL, or single-row all-zero/empty scalar results."""
    if not rows:
        return False, "empty_result_set"
    has_non_null = any(cell is not None for row in rows for cell in row)
    if not has_non_null:
        return False, "all_null_result"
    if len(rows) == 1 and all(cell in (None, 0, 0.0, "") for cell in rows[0]):
        return False, "trivial_zero_result"
    return True, "ok"


def _canonical_result_hash(rows: list[tuple[Any, ...]]) -> str:
    norm_rows = []
    for row in rows:
        norm_row = []
        for cell in row:
            if isinstance(cell, float):
                norm_row.append(round(cell, 4))
            else:
                norm_row.append(cell)
        norm_rows.append(norm_row)
    payload = json.dumps(norm_rows, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def verify_sql_execution(
    gold_sql: str,
    dialect: str,
    schema_tables: dict[str, list[str]],
    sqlite_conn: sqlite3.Connection,
    *,
    sqlite_override_sql: str | None = None,
    max_rows: int = 500,
) -> VerificationOutcome:
    """Validate gold_sql strictly for its dialect and verify non-trivial execution on read-only SQLite."""
    v = validate_sql(gold_sql, dialect=dialect, schema_tables=schema_tables, strict_schema=True)
    if not v.valid:
        err_msgs = "; ".join(f"{i.code}: {i.message}" for i in v.issues if i.severity == "ERROR")
        return VerificationOutcome(
            passed=False,
            reason="validation_failed",
            error=err_msgs or "SQL validation failed.",
            row_count=0,
            result_hash=None,
            sqlite_sql=None,
            method="validation",
        )

    d = dialect.lower().strip()
    if sqlite_override_sql:
        sqlite_sql = sqlite_override_sql.strip()
        method = "recursive_cte_equiv"
    elif d == "sqlite":
        sqlite_sql = gold_sql.strip()
        method = "native_sqlite"
    else:
        sqlite_sql = transpile_sql(gold_sql, source_dialect=d, target_dialect="sqlite", pretty=False).translated_sql.strip()
        method = "transpiled_sqlite"

    try:
        cur = sqlite_conn.execute(sqlite_sql)
        rows = cur.fetchmany(max_rows)
    except sqlite3.Error as exc:
        return VerificationOutcome(
            passed=False,
            reason="execution_failed",
            error=str(exc),
            row_count=0,
            result_hash=None,
            sqlite_sql=sqlite_sql,
            method=method,
        )

    ok, triv_reason = is_non_trivial_result(rows)
    if not ok:
        return VerificationOutcome(
            passed=False,
            reason="trivial_result",
            error=triv_reason,
            row_count=len(rows),
            result_hash=None,
            sqlite_sql=sqlite_sql,
            method=method,
        )

    return VerificationOutcome(
        passed=True,
        reason="ok",
        error=None,
        row_count=len(rows),
        result_hash=_canonical_result_hash(rows),
        sqlite_sql=sqlite_sql,
        method=method,
    )
