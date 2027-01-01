"""Multi-Dialect SQL Validator: syntax, dialect compatibility, schema checks, and enterprise safety guardrails."""

from __future__ import annotations

import datetime
import difflib
import re
from dataclasses import dataclass, field
from typing import Any

from sql_engine.dialects import SQLDialect
from sql_engine.lexer import SQL_KEYWORDS, Token, TokenType, split_statements, strip_identifier_quotes
from sql_engine.masking import mask_sql_literals_and_comments
from sql_engine.parser import ParsedQuery, TableRef, parse_sql


@dataclass
class ValidationIssue:
    code: str
    severity: str  # "ERROR", "WARNING", "INFO"
    category: str  # "syntax", "dialect", "schema", "safety"
    message: str
    line: int = 1
    suggestion: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "category": self.category,
            "message": self.message,
            "line": self.line,
            "suggestion": self.suggestion,
        }


@dataclass
class ValidationResult:
    valid: bool
    dialect: str
    statement_type: str
    is_read_only: bool
    is_safe: bool
    issues: list[ValidationIssue] = field(default_factory=list)
    parsed: ParsedQuery | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "dialect": self.dialect,
            "statement_type": self.statement_type,
            "is_read_only": self.is_read_only,
            "is_safe": self.is_safe,
            "error_count": sum(1 for i in self.issues if i.severity == "ERROR"),
            "warning_count": sum(1 for i in self.issues if i.severity == "WARNING"),
            "issues": [i.to_dict() for i in self.issues],
        }


# Dialect incompatibility rules: (target_dialect, forbidden_token_upper, requires_call, message, suggestion)
DIALECT_INCOMPATIBILITIES: list[tuple[SQLDialect, str, bool, str, str]] = [
    # Oracle incompatibilities
    (SQLDialect.ORACLE, "LIMIT", False, "Oracle does not support LIMIT clause.", "Use FETCH FIRST N ROWS ONLY (Oracle 12c+) or ROW_NUMBER()."),
    (SQLDialect.ORACLE, "TOP", False, "Oracle does not support SELECT TOP N.", "Use FETCH FIRST N ROWS ONLY."),
    (SQLDialect.ORACLE, "NOLOCK", False, "Oracle does not support WITH (NOLOCK); MVCC provides non-blocking reads natively.", "Remove WITH (NOLOCK)."),
    (SQLDialect.ORACLE, "GETDATE", True, "GETDATE() is T-SQL (MSSQL), not Oracle.", "Use SYSDATE or SYSTIMESTAMP."),
    (SQLDialect.ORACLE, "SYSDATETIME", True, "SYSDATETIME() is T-SQL (MSSQL), not Oracle.", "Use SYSTIMESTAMP."),
    (SQLDialect.ORACLE, "DATEADD", True, "DATEADD() is T-SQL (MSSQL), not Oracle.", "Use date + N, ADD_MONTHS(), or NUMTODSINTERVAL()."),
    (SQLDialect.ORACLE, "EOMONTH", True, "EOMONTH() is T-SQL (MSSQL), not Oracle.", "Use LAST_DAY(date_col)."),
    (SQLDialect.ORACLE, "TRY_CONVERT", True, "TRY_CONVERT() is T-SQL (MSSQL), not Oracle.", "Use CAST(... DEFAULT NULL ON CONVERSION ERROR) (12cR2+)."),
    (SQLDialect.ORACLE, "ISNULL", True, "ISNULL() is T-SQL (MSSQL), not Oracle.", "Use COALESCE() or NVL()."),
    (SQLDialect.ORACLE, "IFNULL", True, "IFNULL() is MySQL/SQLite, not Oracle.", "Use COALESCE() or NVL()."),
    (SQLDialect.ORACLE, "DATE_FORMAT", True, "DATE_FORMAT() is MySQL-specific and not supported in Oracle.", "Use TO_CHAR(date_col, 'YYYY-MM') or TRUNC(date_col, 'MM')."),
    (SQLDialect.ORACLE, "STR_TO_DATE", True, "STR_TO_DATE() is MySQL-specific and not supported in Oracle.", "Use TO_DATE(str, 'YYYY-MM-DD')."),
    (SQLDialect.ORACLE, "CURDATE", True, "CURDATE() is MySQL-specific and not supported in Oracle.", "Use TRUNC(SYSDATE) or CURRENT_DATE."),
    (SQLDialect.ORACLE, "GROUP_CONCAT", True, "GROUP_CONCAT() is MySQL/SQLite-specific, not Oracle.", "Use LISTAGG(col, ',') WITHIN GROUP (ORDER BY col)."),
    (SQLDialect.ORACLE, "STRFTIME", True, "STRFTIME() is SQLite-specific, not Oracle.", "Use TO_CHAR(date_col, fmt)."),
    (SQLDialect.ORACLE, "QUALIFY", False, "Oracle does not support Teradata QUALIFY clause.", "Wrap the window function in a CTE or subquery and filter in WHERE."),
    (SQLDialect.ORACLE, "ZEROIFNULL", True, "ZEROIFNULL() is Teradata-specific.", "Use COALESCE(col, 0) or NVL(col, 0)."),
    (SQLDialect.ORACLE, "NULLIFZERO", True, "NULLIFZERO() is Teradata-specific.", "Use NULLIF(col, 0)."),
    (SQLDialect.ORACLE, "SEL", False, "SEL shorthand is Teradata-specific.", "Use SELECT."),
    # Teradata incompatibilities
    (SQLDialect.TERADATA, "LIMIT", False, "Teradata does not support LIMIT clause.", "Use SELECT TOP N or QUALIFY ROW_NUMBER()."),
    (SQLDialect.TERADATA, "ROWNUM", False, "ROWNUM is Oracle-specific, not supported in Teradata.", "Use TOP N or QUALIFY ROW_NUMBER() OVER (...) <= N."),
    (SQLDialect.TERADATA, "SYSDATE", False, "SYSDATE is Oracle-specific.", "Use CURRENT_DATE or CURRENT_TIMESTAMP."),
    (SQLDialect.TERADATA, "SYSTIMESTAMP", False, "SYSTIMESTAMP is Oracle-specific.", "Use CURRENT_TIMESTAMP."),
    (SQLDialect.TERADATA, "GETDATE", True, "GETDATE() is MSSQL-specific.", "Use CURRENT_TIMESTAMP."),
    (SQLDialect.TERADATA, "SYSDATETIME", True, "SYSDATETIME() is MSSQL-specific.", "Use CURRENT_TIMESTAMP."),
    (SQLDialect.TERADATA, "DATEADD", True, "DATEADD() is MSSQL-specific.", "Use INTERVAL arithmetic (e.g. col + INTERVAL '1' MONTH) or ADD_MONTHS()."),
    (SQLDialect.TERADATA, "EOMONTH", True, "EOMONTH() is MSSQL-specific.", "Use TD_MONTH_END(col) or LAST_DAY(col)."),
    (SQLDialect.TERADATA, "TRY_CONVERT", True, "TRY_CONVERT() is MSSQL-specific.", "Use TRYCAST(expr AS type)."),
    (SQLDialect.TERADATA, "NVL", True, "NVL() is Oracle-specific and not standard in Teradata.", "Use COALESCE() or ZEROIFNULL()."),
    (SQLDialect.TERADATA, "NVL2", True, "NVL2() is Oracle-specific.", "Use CASE WHEN col IS NOT NULL THEN a ELSE b END."),
    (SQLDialect.TERADATA, "DECODE", True, "DECODE() is Oracle-specific.", "Use ANSI CASE WHEN ... END."),
    (SQLDialect.TERADATA, "LISTAGG", True, "LISTAGG() is Oracle-specific.", "Use XMLAGG() or TDSTATS / string aggregation in Teradata."),
    (SQLDialect.TERADATA, "ISNULL", True, "ISNULL() is MSSQL-specific.", "Use COALESCE()."),
    (SQLDialect.TERADATA, "IFNULL", True, "IFNULL() is MySQL-specific.", "Use COALESCE()."),
    (SQLDialect.TERADATA, "DATE_FORMAT", True, "DATE_FORMAT() is MySQL-specific and not valid in Teradata.", "Use TRUNC(date_col, 'MM'), EXTRACT(YEAR/MONTH FROM date_col), or CAST(date_col AS FORMAT 'YYYY-MM')."),
    (SQLDialect.TERADATA, "STR_TO_DATE", True, "STR_TO_DATE() is MySQL-specific and not valid in Teradata.", "Use CAST(str AS DATE FORMAT 'YYYY-MM-DD') or TO_DATE(str, 'YYYY-MM-DD')."),
    (SQLDialect.TERADATA, "CURDATE", True, "CURDATE() is MySQL-specific.", "Use CURRENT_DATE."),
    (SQLDialect.TERADATA, "GROUP_CONCAT", True, "GROUP_CONCAT() is MySQL/SQLite-specific.", "Use XMLAGG() in Teradata."),
    (SQLDialect.TERADATA, "STRFTIME", True, "STRFTIME() is SQLite-specific.", "Use TRUNC(col, 'MM') or EXTRACT()."),
    (SQLDialect.TERADATA, "NOLOCK", False, "WITH (NOLOCK) is MSSQL-specific.", "Use LOCKING ROW FOR ACCESS before the SELECT statement."),
    # MSSQL incompatibilities
    (SQLDialect.MSSQL, "LIMIT", False, "SQL Server (T-SQL) does not support LIMIT.", "Use SELECT TOP (N) or OFFSET m ROWS FETCH NEXT n ROWS ONLY."),
    (SQLDialect.MSSQL, "ROWNUM", False, "ROWNUM is Oracle-specific.", "Use TOP (N) or ROW_NUMBER() OVER (...)."),
    (SQLDialect.MSSQL, "SYSDATE", False, "SYSDATE is Oracle-specific.", "Use GETDATE() or SYSDATETIME()."),
    (SQLDialect.MSSQL, "SYSTIMESTAMP", False, "SYSTIMESTAMP is Oracle-specific.", "Use SYSDATETIME() or SYSDATETIMEOFFSET()."),
    (SQLDialect.MSSQL, "NVL", True, "NVL() is Oracle-specific.", "Use COALESCE() or ISNULL()."),
    (SQLDialect.MSSQL, "NVL2", True, "NVL2() is Oracle-specific.", "Use CASE WHEN col IS NOT NULL THEN a ELSE b END."),
    (SQLDialect.MSSQL, "DECODE", True, "DECODE() is Oracle-specific.", "Use CASE WHEN ... END."),
    (SQLDialect.MSSQL, "LISTAGG", True, "LISTAGG() is Oracle-specific.", "Use STRING_AGG(col, ',')."),
    (SQLDialect.MSSQL, "IFNULL", True, "IFNULL() is MySQL-specific.", "Use COALESCE() or ISNULL()."),
    (SQLDialect.MSSQL, "DATE_FORMAT", True, "DATE_FORMAT() is MySQL-specific.", "Use FORMAT(date_col, 'yyyy-MM') or CONVERT(varchar(7), date_col, 120)."),
    (SQLDialect.MSSQL, "STR_TO_DATE", True, "STR_TO_DATE() is MySQL-specific.", "Use CONVERT(date, str, 120) or TRY_CAST(str AS DATE)."),
    (SQLDialect.MSSQL, "CURDATE", True, "CURDATE() is MySQL-specific.", "Use CAST(GETDATE() AS DATE)."),
    (SQLDialect.MSSQL, "GROUP_CONCAT", True, "GROUP_CONCAT() is MySQL/SQLite-specific.", "Use STRING_AGG(col, ',')."),
    (SQLDialect.MSSQL, "STRFTIME", True, "STRFTIME() is SQLite-specific.", "Use FORMAT() or CONVERT()."),
    (SQLDialect.MSSQL, "QUALIFY", False, "SQL Server does not support QUALIFY.", "Move the window function into a CTE and filter in WHERE."),
    (SQLDialect.MSSQL, "SEL", False, "SEL shorthand is Teradata-specific.", "Use SELECT."),
    (SQLDialect.MSSQL, "ZEROIFNULL", True, "ZEROIFNULL() is Teradata-specific.", "Use COALESCE(col, 0) or ISNULL(col, 0)."),
    (SQLDialect.MSSQL, "NULLIFZERO", True, "NULLIFZERO() is Teradata-specific.", "Use NULLIF(col, 0)."),
    (SQLDialect.MSSQL, "DUAL", False, "FROM DUAL is Oracle-specific.", "Omit the FROM clause in T-SQL."),
    # MySQL incompatibilities
    (SQLDialect.MYSQL, "TOP", False, "MySQL does not support SELECT TOP N.", "Use LIMIT N."),
    (SQLDialect.MYSQL, "ROWNUM", False, "ROWNUM is Oracle-specific.", "Use LIMIT N or ROW_NUMBER()."),
    (SQLDialect.MYSQL, "SYSDATE", False, "Oracle SYSDATE without parentheses is invalid in MySQL.", "Use NOW() or CURRENT_TIMESTAMP."),
    (SQLDialect.MYSQL, "SYSTIMESTAMP", False, "SYSTIMESTAMP is Oracle-specific.", "Use NOW() or CURRENT_TIMESTAMP."),
    (SQLDialect.MYSQL, "GETDATE", True, "GETDATE() is MSSQL-specific.", "Use NOW() or CURRENT_TIMESTAMP."),
    (SQLDialect.MYSQL, "SYSDATETIME", True, "SYSDATETIME() is MSSQL-specific.", "Use NOW() or CURRENT_TIMESTAMP."),
    (SQLDialect.MYSQL, "DATEADD", True, "DATEADD() is MSSQL-specific.", "Use DATE_ADD(col, INTERVAL n DAY)."),
    (SQLDialect.MYSQL, "EOMONTH", True, "EOMONTH() is MSSQL-specific.", "Use LAST_DAY(col)."),
    (SQLDialect.MYSQL, "TRY_CONVERT", True, "TRY_CONVERT() is MSSQL-specific.", "Use CAST()."),
    (SQLDialect.MYSQL, "NVL", True, "NVL() is Oracle-specific.", "Use COALESCE() or IFNULL()."),
    (SQLDialect.MYSQL, "NVL2", True, "NVL2() is Oracle-specific.", "Use IF(col IS NOT NULL, a, b) or CASE WHEN."),
    (SQLDialect.MYSQL, "DECODE", True, "DECODE() is Oracle-specific.", "Use CASE WHEN ... END."),
    (SQLDialect.MYSQL, "LISTAGG", True, "LISTAGG() is Oracle-specific.", "Use GROUP_CONCAT(col SEPARATOR ',')."),
    (SQLDialect.MYSQL, "ISNULL", True, "T-SQL two-argument ISNULL(a,b) differs in MySQL where ISNULL(x) returns boolean.", "Use COALESCE(a, b) or IFNULL(a, b)."),
    (SQLDialect.MYSQL, "STRFTIME", True, "STRFTIME() is SQLite-specific.", "Use DATE_FORMAT(col, fmt)."),
    (SQLDialect.MYSQL, "QUALIFY", False, "MySQL does not support QUALIFY.", "Wrap the window function in a CTE and filter in WHERE."),
    (SQLDialect.MYSQL, "NOLOCK", False, "WITH (NOLOCK) is MSSQL-specific.", "Use SET TRANSACTION ISOLATION LEVEL READ UNCOMMITTED if truly needed."),
    (SQLDialect.MYSQL, "SEL", False, "SEL shorthand is Teradata-specific.", "Use SELECT."),
    (SQLDialect.MYSQL, "ZEROIFNULL", True, "ZEROIFNULL() is Teradata-specific.", "Use COALESCE(col, 0) or IFNULL(col, 0)."),
    (SQLDialect.MYSQL, "NULLIFZERO", True, "NULLIFZERO() is Teradata-specific.", "Use NULLIF(col, 0)."),
    # SQLite incompatibilities
    (SQLDialect.SQLITE, "TOP", False, "SQLite does not support SELECT TOP N.", "Use LIMIT N."),
    (SQLDialect.SQLITE, "ROWNUM", False, "ROWNUM is Oracle-specific.", "Use LIMIT N or ROW_NUMBER() OVER (...)."),
    (SQLDialect.SQLITE, "SYSDATE", False, "SYSDATE is Oracle-specific.", "Use CURRENT_DATE or date('now')."),
    (SQLDialect.SQLITE, "SYSTIMESTAMP", False, "SYSTIMESTAMP is Oracle-specific.", "Use CURRENT_TIMESTAMP."),
    (SQLDialect.SQLITE, "GETDATE", True, "GETDATE() is MSSQL-specific.", "Use CURRENT_TIMESTAMP or datetime('now')."),
    (SQLDialect.SQLITE, "SYSDATETIME", True, "SYSDATETIME() is MSSQL-specific.", "Use CURRENT_TIMESTAMP."),
    (SQLDialect.SQLITE, "DATEADD", True, "DATEADD() is MSSQL-specific.", "Use date(col, '+N day')."),
    (SQLDialect.SQLITE, "NVL", True, "NVL() is Oracle-specific.", "Use COALESCE() or IFNULL()."),
    (SQLDialect.SQLITE, "ISNULL", True, "ISNULL() is MSSQL-specific.", "Use COALESCE() or IFNULL()."),
    (SQLDialect.SQLITE, "DATE_FORMAT", True, "DATE_FORMAT() is MySQL-specific and not supported in SQLite.", "Use strftime('%Y-%m', col)."),
    (SQLDialect.SQLITE, "STR_TO_DATE", True, "STR_TO_DATE() is MySQL-specific and not supported in SQLite.", "Use ISO-8601 strings 'YYYY-MM-DD' with date()."),
    (SQLDialect.SQLITE, "CURDATE", True, "CURDATE() is MySQL-specific.", "Use CURRENT_DATE or date('now')."),
    (SQLDialect.SQLITE, "QUALIFY", False, "SQLite does not support QUALIFY.", "Wrap the window function in a CTE and filter in WHERE."),
    (SQLDialect.SQLITE, "NOLOCK", False, "WITH (NOLOCK) is MSSQL-specific.", "Remove WITH (NOLOCK)."),
    (SQLDialect.SQLITE, "SEL", False, "SEL shorthand is Teradata-specific.", "Use SELECT."),
    (SQLDialect.SQLITE, "ZEROIFNULL", True, "ZEROIFNULL() is Teradata-specific.", "Use COALESCE(col, 0)."),
    (SQLDialect.SQLITE, "NULLIFZERO", True, "NULLIFZERO() is Teradata-specific.", "Use NULLIF(col, 0)."),
]

_ISO_DATE_STRICT_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_ISO_TS_STRICT_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?$"
)
_DATE_LIKE_DASH_RE = re.compile(r"^(?:\d{4}-\d{0,2}-\d{0,2}|(?:19|20)\d{2}-+\d{0,3}-+\d{0,3})$")
_DATE_LIKE_SLASH_RE = re.compile(r"^\d{4}/\d{0,2}/\d{0,2}$")
_DATE_LIKE_DMY_SLASH_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/((?:19|20)\d{2})$")
_TS_LIKE_RE = re.compile(r"^\d{4}-\d{0,2}-\d{0,2}[ T]\d{0,2}:\d{0,2}(?::\d{0,2})?(?:\.\d+)?$")

_SQL_BUILTINS_AND_UNITS: frozenset[str] = frozenset(
    {
        "CURRENT_DATE", "CURRENT_TIMESTAMP", "CURRENT_TIME", "CURRENT_USER", "SESSION_USER",
        "SYSTEM_USER", "USER", "SYSDATE", "SYSTIMESTAMP", "ROWNUM", "ROWID", "LEVEL",
        "DUAL", "NULL", "TRUE", "FALSE", "YEAR", "MONTH", "DAY", "HOUR", "MINUTE", "SECOND",
        "QUARTER", "WEEK", "YYYY", "MM", "DD", "HH", "MI", "SS", "ROW", "ROWS", "ONLY",
        "FIRST", "NEXT", "LAST", "TIES", "PERCENT", "ASC", "DESC", "NULLS", "UNBOUNDED",
        "PRECEDING", "FOLLOWING", "CURRENT", "RANGE", "GROUPS", "ACCESS", "SHARE", "WRITE",
        "READ", "EXCLUSIVE", "COMMIT", "PRESERVE", "DELETE", "STATISTICS", "STATS",
        "PRIMARY", "INDEX", "FALLBACK", "JOURNAL", "VOLATILE", "MULTISET", "SET",
        "FORMAT", "TITLE", "NAMED", "SAMPLE", "NOCYCLE", "PRIOR", "CONNECT_BY_ISLEAF",
        "CONNECT_BY_ROOT", "SYS_CONNECT_BY_PATH", "SIBLINGS",
        "FOR", "OF", "TO", "AT", "ZONE", "LOCAL", "BOTH", "LEADING", "TRAILING",
        "WAIT", "NOWAIT", "SKIP", "LOCKED", "ROLLUP", "CUBE", "SETS", "GROUPING",
        "WITHIN", "KEEP", "DENSE_RANK", "OVER", "NO", "DATA", "ON", "PIVOT", "UNPIVOT",
    }
)


def _unquote_sql_string(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 3 and s[0] in ("N", "n") and s[1] == "'" and s[-1] == "'":
        s = s[1:]
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    return s


def _validate_calendar_date(year_s: str, month_s: str, day_s: str) -> str | None:
    """Return error description if (year, month, day) is not a valid calendar date, else None."""
    if not year_s or not month_s or not day_s:
        return "missing year, month, or day component"
    y, m, d = int(year_s), int(month_s), int(day_s)
    if m < 1 or m > 12:
        return f"month {m:02d} is out of range (01-12)"
    if d < 1 or d > 31:
        return f"day {d:02d} is out of range (01-31)"
    try:
        datetime.date(y, m, d)
    except ValueError as exc:
        return str(exc)
    return None


def _validate_date_literals(tokens: list[Token], target_dialect: SQLDialect) -> list[ValidationIssue]:
    """Strictly validate DATE/TIMESTAMP literals and date-like string literals per dialect."""
    issues: list[ValidationIssue] = []
    n = len(tokens)
    checked_indices: set[int] = set()

    for i, tok in enumerate(tokens):
        # 1. Explicit typed DATE '...' literal
        if tok.is_kw("DATE") and i + 1 < n and tokens[i + 1].type == TokenType.STRING:
            str_tok = tokens[i + 1]
            checked_indices.add(i + 1)
            val = _unquote_sql_string(str_tok.value)
            m = _ISO_DATE_STRICT_RE.match(val)
            if not m:
                issues.append(
                    ValidationIssue(
                        code="DAT001",
                        severity="ERROR",
                        category="syntax",
                        message=f"Malformed DATE literal '{val}' for {target_dialect.value} (expected ISO format 'YYYY-MM-DD').",
                        line=str_tok.line,
                        suggestion="Use strict ISO-8601 DATE literal format DATE 'YYYY-MM-DD' with valid year, month (01-12), and day.",
                    )
                )
            else:
                err = _validate_calendar_date(m.group(1), m.group(2), m.group(3))
                if err:
                    issues.append(
                        ValidationIssue(
                            code="DAT001",
                            severity="ERROR",
                            category="syntax",
                            message=f"Invalid calendar date in DATE literal '{val}': {err}.",
                            line=str_tok.line,
                            suggestion="Provide a valid calendar date in 'YYYY-MM-DD' format.",
                        )
                    )
            continue

        # 2. Explicit typed TIMESTAMP '...' literal
        if tok.is_kw("TIMESTAMP") and i + 1 < n and tokens[i + 1].type == TokenType.STRING:
            str_tok = tokens[i + 1]
            checked_indices.add(i + 1)
            val = _unquote_sql_string(str_tok.value)
            m = _ISO_TS_STRICT_RE.match(val)
            if not m:
                issues.append(
                    ValidationIssue(
                        code="DAT002",
                        severity="ERROR",
                        category="syntax",
                        message=f"Malformed TIMESTAMP literal '{val}' for {target_dialect.value} (expected 'YYYY-MM-DD HH:MM:SS').",
                        line=str_tok.line,
                        suggestion="Use ISO-8601 format TIMESTAMP 'YYYY-MM-DD HH:MM:SS'.",
                    )
                )
            else:
                err = _validate_calendar_date(m.group(1), m.group(2), m.group(3))
                hh, mm = int(m.group(4)), int(m.group(5))
                ss = int(m.group(6)) if m.group(6) is not None else 0
                if err:
                    issues.append(
                        ValidationIssue(
                            code="DAT002",
                            severity="ERROR",
                            category="syntax",
                            message=f"Invalid calendar date in TIMESTAMP literal '{val}': {err}.",
                            line=str_tok.line,
                            suggestion="Provide a valid calendar date and time in 'YYYY-MM-DD HH:MM:SS' format.",
                        )
                    )
                elif hh > 23 or mm > 59 or ss > 59:
                    issues.append(
                        ValidationIssue(
                            code="DAT002",
                            severity="ERROR",
                            category="syntax",
                            message=f"Invalid time component in TIMESTAMP literal '{val}' (HH:MM:SS out of range).",
                            line=str_tok.line,
                            suggestion="Ensure hour is 00-23, minute is 00-59, and second is 00-59.",
                        )
                    )
            continue

        # 3. CAST('...' AS DATE / TIMESTAMP)
        if (
            tok.is_kw("CAST")
            and i + 5 < n
            and tokens[i + 1].value == "("
            and tokens[i + 2].type == TokenType.STRING
            and tokens[i + 3].is_kw("AS")
            and tokens[i + 4].is_kw("DATE", "TIMESTAMP")
        ):
            str_tok = tokens[i + 2]
            checked_indices.add(i + 2)
            val = _unquote_sql_string(str_tok.value)
            is_ts = tokens[i + 4].is_kw("TIMESTAMP")
            pat = _ISO_TS_STRICT_RE if is_ts else _ISO_DATE_STRICT_RE
            m = pat.match(val)
            if not m:
                issues.append(
                    ValidationIssue(
                        code="DAT002" if is_ts else "DAT001",
                        severity="ERROR",
                        category="syntax",
                        message=f"Malformed {'TIMESTAMP' if is_ts else 'DATE'} string '{val}' inside CAST().",
                        line=str_tok.line,
                        suggestion=f"Use valid ISO format {'YYYY-MM-DD HH:MM:SS' if is_ts else 'YYYY-MM-DD'}.",
                    )
                )
            else:
                err = _validate_calendar_date(m.group(1), m.group(2), m.group(3))
                if err:
                    issues.append(
                        ValidationIssue(
                            code="DAT002" if is_ts else "DAT001",
                            severity="ERROR",
                            category="syntax",
                            message=f"Invalid calendar date '{val}' inside CAST(): {err}.",
                            line=str_tok.line,
                            suggestion="Provide a valid calendar date.",
                        )
                    )
                elif is_ts:
                    hh, mm = int(m.group(4)), int(m.group(5))
                    ss = int(m.group(6)) if m.group(6) is not None else 0
                    if hh > 23 or mm > 59 or ss > 59:
                        issues.append(
                            ValidationIssue(
                                code="DAT002",
                                severity="ERROR",
                                category="syntax",
                                message=f"Invalid time component in TIMESTAMP string '{val}' inside CAST() (HH:MM:SS out of range).",
                                line=str_tok.line,
                                suggestion="Ensure hour is 00-23, minute is 00-59, and second is 00-59.",
                            )
                        )
            continue

        # 3b. TO_DATE('...', 'YYYY-MM-DD') / TO_TIMESTAMP('...', 'YYYY-MM-DD HH24:MI:SS')
        if (
            tok.upper in ("TO_DATE", "TO_TIMESTAMP")
            and i + 5 < n
            and tokens[i + 1].value == "("
            and tokens[i + 2].type == TokenType.STRING
            and tokens[i + 3].value == ","
            and tokens[i + 4].type == TokenType.STRING
        ):
            str_tok = tokens[i + 2]
            fmt_val = _unquote_sql_string(tokens[i + 4].value).strip().upper()
            val = _unquote_sql_string(str_tok.value)
            if fmt_val == "YYYY-MM-DD":
                checked_indices.add(i + 2)
                m = _ISO_DATE_STRICT_RE.match(val)
                err = _validate_calendar_date(m.group(1), m.group(2), m.group(3)) if m else "expected 'YYYY-MM-DD'"
                if err:
                    issues.append(
                        ValidationIssue(
                            code="DAT001",
                            severity="ERROR",
                            category="syntax",
                            message=f"Invalid date literal '{val}' for {tok.upper} format '{fmt_val}': {err}.",
                            line=str_tok.line,
                            suggestion="Provide a valid calendar date matching format 'YYYY-MM-DD'.",
                        )
                    )
            elif fmt_val in ("YYYY-MM-DD HH24:MI:SS", "YYYY-MM-DD HH:MI:SS", "YYYY-MM-DD\"T\"HH24:MI:SS"):
                checked_indices.add(i + 2)
                m = _ISO_TS_STRICT_RE.match(val)
                if not m:
                    issues.append(
                        ValidationIssue(
                            code="DAT002",
                            severity="ERROR",
                            category="syntax",
                            message=f"Malformed timestamp literal '{val}' for {tok.upper} format '{fmt_val}'.",
                            line=str_tok.line,
                            suggestion="Provide a valid ISO timestamp 'YYYY-MM-DD HH:MM:SS'.",
                        )
                    )
                else:
                    err = _validate_calendar_date(m.group(1), m.group(2), m.group(3))
                    hh, mm = int(m.group(4)), int(m.group(5))
                    ss = int(m.group(6)) if m.group(6) is not None else 0
                    if err or hh > 23 or mm > 59 or ss > 59:
                        issues.append(
                            ValidationIssue(
                                code="DAT002",
                                severity="ERROR",
                                category="syntax",
                                message=f"Invalid timestamp literal '{val}' for {tok.upper}: {err or 'time component out of range'}.",
                                line=str_tok.line,
                                suggestion="Ensure date and HH:MM:SS time components are valid.",
                            )
                        )
            continue

    # 4. Standalone date-like / timestamp-like string literals (e.g. '2025--31', '2025-13-01', '2025-02-30')
    for i, tok in enumerate(tokens):
        if i in checked_indices or tok.type != TokenType.STRING:
            continue
        val = _unquote_sql_string(tok.value)
        if not val:
            continue
        if _TS_LIKE_RE.match(val):
            m = _ISO_TS_STRICT_RE.match(val)
            if not m:
                issues.append(
                    ValidationIssue(
                        code="DAT002",
                        severity="ERROR",
                        category="syntax",
                        message=f"Malformed timestamp literal '{val}'.",
                        line=tok.line,
                        suggestion="Use strict ISO-8601 format 'YYYY-MM-DD HH:MM:SS' with zero-padded fields.",
                    )
                )
            else:
                err = _validate_calendar_date(m.group(1), m.group(2), m.group(3))
                hh, mm = int(m.group(4)), int(m.group(5))
                ss = int(m.group(6)) if m.group(6) is not None else 0
                if err or hh > 23 or mm > 59 or ss > 59:
                    issues.append(
                        ValidationIssue(
                            code="DAT002",
                            severity="ERROR",
                            category="syntax",
                            message=f"Invalid timestamp literal '{val}': {err or 'time component out of range'}.",
                            line=tok.line,
                            suggestion="Provide a valid calendar date and time in 'YYYY-MM-DD HH:MM:SS' format.",
                        )
                    )
        elif _DATE_LIKE_DASH_RE.match(val):
            parts = val.split("-")
            if len(parts) != 3:
                issues.append(
                    ValidationIssue(
                        code="DAT001",
                        severity="ERROR",
                        category="syntax",
                        message=f"Malformed date literal '{val}': unexpected hyphen structure.",
                        line=tok.line,
                        suggestion="Use a valid ISO-8601 date literal such as '2025-12-31' (or DATE '2025-12-31' in Oracle/Teradata).",
                    )
                )
            else:
                err = _validate_calendar_date(parts[0], parts[1], parts[2])
                if err:
                    issues.append(
                        ValidationIssue(
                            code="DAT001",
                            severity="ERROR",
                            category="syntax",
                            message=f"Malformed or invalid date literal '{val}': {err}.",
                            line=tok.line,
                            suggestion="Use a valid ISO-8601 date literal such as '2025-12-31' (or DATE '2025-12-31' in Oracle/Teradata).",
                        )
                    )
                elif len(parts[1]) != 2 or len(parts[2]) != 2:
                    issues.append(
                        ValidationIssue(
                            code="DAT001",
                            severity="ERROR",
                            category="syntax",
                            message=f"Non-standard date literal '{val}' (month and day must be zero-padded 2 digits).",
                            line=tok.line,
                            suggestion=f"Use zero-padded ISO-8601 format '{parts[0]}-{int(parts[1]):02d}-{int(parts[2]):02d}'.",
                        )
                    )
        elif _DATE_LIKE_SLASH_RE.match(val):
            parts = val.split("/")
            err = _validate_calendar_date(parts[0], parts[1], parts[2])
            if err:
                issues.append(
                    ValidationIssue(
                        code="DAT001",
                        severity="ERROR",
                        category="syntax",
                        message=f"Malformed or invalid slash date literal '{val}': {err}.",
                        line=tok.line,
                        suggestion="Use a valid ISO-8601 date literal 'YYYY-MM-DD'.",
                    )
                )
            elif target_dialect in (SQLDialect.ORACLE, SQLDialect.TERADATA):
                issues.append(
                    ValidationIssue(
                        code="DAT003",
                        severity="ERROR",
                        category="dialect",
                        message=f"Slash-delimited date literal '{val}' is not a valid ANSI date literal in {target_dialect.value}.",
                        line=tok.line,
                        suggestion=f"Use DATE '{parts[0]}-{int(parts[1]):02d}-{int(parts[2]):02d}' or TO_DATE().",
                    )
                )
        elif _DATE_LIKE_DMY_SLASH_RE.match(val):
            dm = _DATE_LIKE_DMY_SLASH_RE.match(val)
            assert dm is not None
            p1, p2, yr = dm.group(1), dm.group(2), dm.group(3)
            # Invalid if neither MM/DD/YYYY nor DD/MM/YYYY forms a real calendar date
            err_mdy = _validate_calendar_date(yr, p1, p2)
            err_dmy = _validate_calendar_date(yr, p2, p1)
            if err_mdy is not None and err_dmy is not None:
                issues.append(
                    ValidationIssue(
                        code="DAT001",
                        severity="ERROR",
                        category="syntax",
                        message=f"Invalid calendar date in slash literal '{val}': {err_mdy}.",
                        line=tok.line,
                        suggestion="Use a valid ISO-8601 date literal 'YYYY-MM-DD'.",
                    )
                )

    return issues


def _closest_match(name: str, candidates: set[str]) -> str | None:
    if not candidates:
        return None
    matches = difflib.get_close_matches(name.lower(), sorted(candidates), n=1, cutoff=0.55)
    return matches[0] if matches else None


def _validate_schema_references(
    parsed: ParsedQuery,
    schema_tables: dict[str, list[str]],
    strict_schema: bool,
) -> list[ValidationIssue]:
    """Validate referenced tables, qualified alias.column references, and unqualified columns against schema_tables."""
    issues: list[ValidationIssue] = []
    known_full: dict[str, set[str]] = {}
    known_short: dict[str, set[str]] = {}
    col_to_tables: dict[str, list[str]] = {}
    for tbl, cols in schema_tables.items():
        cset = {c.lower() for c in cols}
        known_full[tbl.lower()] = cset
        short = tbl.split(".")[-1].lower()
        known_short.setdefault(short, set()).update(cset)
        for c in cset:
            col_to_tables.setdefault(c, []).append(tbl)

    def _cols_for_tref(tref: TableRef) -> set[str] | None:
        if tref.full_name.lower() in known_full:
            return known_full[tref.full_name.lower()]
        if tref.name.lower() in known_short:
            return known_short[tref.name.lower()]
        return None

    # 1. Table existence check + alias resolution map
    alias_to_tref: dict[str, TableRef] = {}
    aliased_only_tables: dict[str, str] = {}
    unaliased_tables: set[str] = set()
    known_schemas: set[str] = {"dbo", "dbc", "sys", "public"}
    cte_names_lower = {c.lower() for c in parsed.ctes}
    unknown_table_count = 0
    referenced_known_tables: list[str] = []
    referenced_known_cols: set[str] = set()

    for tref in parsed.tables:
        if tref.schema:
            known_schemas.add(tref.schema.lower())
            for part in tref.schema.lower().split("."):
                known_schemas.add(part)
        if tref.is_cte or tref.name.upper() == "DUAL":
            if tref.alias:
                alias_to_tref[tref.alias.lower()] = tref
            else:
                alias_to_tref[tref.name.lower()] = tref
            continue
        cols = _cols_for_tref(tref)
        if cols is None:
            unknown_table_count += 1
            closest_t = _closest_match(tref.name, set(known_short.keys()))
            sugg = (
                f"Did you mean table '{closest_t}'?"
                if closest_t
                else "Verify table name, schema prefix, or refresh the schema catalog."
            )
            issues.append(
                ValidationIssue(
                    code="SCH001",
                    severity="ERROR" if strict_schema else "WARNING",
                    category="schema",
                    message=f"Table '{tref.full_name}' was not found in the active connection schema.",
                    line=tref.line,
                    suggestion=sugg,
                )
            )
        else:
            referenced_known_tables.append(tref.full_name)
            referenced_known_cols |= cols
        if tref.alias:
            alias_to_tref[tref.alias.lower()] = tref
            if tref.name.lower() not in unaliased_tables:
                aliased_only_tables[tref.name.lower()] = tref.alias
        else:
            unaliased_tables.add(tref.name.lower())
            aliased_only_tables.pop(tref.name.lower(), None)
            alias_to_tref[tref.name.lower()] = tref

    # 2. Collect token positions that are table declarations (after FROM / JOIN / INTO / UPDATE / TABLE),
    #    derived table aliases (`FROM (SELECT ...) [AS] sub`), and SELECT output aliases
    tokens = parsed.tokens
    n = len(tokens)
    table_name_positions: set[int] = set()
    select_alias_positions: set[int] = set()
    declared_aliases: set[str] = set()
    derived_aliases: set[str] = set()

    for i, tok in enumerate(tokens):
        if tok.is_kw("FROM", "JOIN", "INTO", "UPDATE", "TABLE"):
            j = i + 1
            # Derived table / inline view: FROM (SELECT ...) [AS] sub
            if tok.is_kw("FROM", "JOIN") and j < n and tokens[j].value == "(":
                depth = 0
                k = j
                while k < n:
                    if tokens[k].value == "(":
                        depth += 1
                    elif tokens[k].value == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    k += 1
                if k < n and tokens[k].value == ")":
                    if k + 2 < n and tokens[k + 1].is_kw("AS") and tokens[k + 2].type in (TokenType.IDENTIFIER, TokenType.QUOTED_IDENT):
                        table_name_positions.add(k + 2)
                        derived_aliases.add(strip_identifier_quotes(tokens[k + 2].value).lower())
                    elif (
                        k + 1 < n
                        and tokens[k + 1].type in (TokenType.IDENTIFIER, TokenType.QUOTED_IDENT)
                        and tokens[k + 1].upper not in SQL_KEYWORDS
                    ):
                        table_name_positions.add(k + 1)
                        derived_aliases.add(strip_identifier_quotes(tokens[k + 1].value).lower())
                continue
            while j < n and tokens[j].type in (TokenType.IDENTIFIER, TokenType.QUOTED_IDENT):
                table_name_positions.add(j)
                if j + 1 < n and tokens[j + 1].value == ".":
                    j += 2
                    continue
                # Optional AS alias or bare alias
                if j + 2 < n and tokens[j + 1].is_kw("AS") and tokens[j + 2].type in (TokenType.IDENTIFIER, TokenType.QUOTED_IDENT):
                    table_name_positions.add(j + 2)
                    j += 3
                elif j + 1 < n and tokens[j + 1].type in (TokenType.IDENTIFIER, TokenType.QUOTED_IDENT):
                    table_name_positions.add(j + 1)
                    j += 2
                else:
                    j += 1
                if tok.is_kw("FROM") and j < n and tokens[j].value == ",":
                    j += 1
                    continue
                break
        if tok.is_kw("AS") and i + 1 < n and tokens[i + 1].type in (TokenType.IDENTIFIER, TokenType.QUOTED_IDENT):
            # Skip CAST(x AS TYPE) where next token is a type keyword
            alias_tok = tokens[i + 1]
            if i == 0 or not tokens[i - 1].is_kw("CAST"):
                select_alias_positions.add(i + 1)
                declared_aliases.add(strip_identifier_quotes(alias_tok.value).lower())

    # 3. Qualified alias.column checks (ALWAYS ERROR when column doesn't belong to alias's table!)
    qualified_token_indices: set[int] = set()
    seen_sch_errors: set[tuple[str, str, int]] = set()
    for i in range(n - 2):
        qual_tok, dot_tok, col_tok = tokens[i], tokens[i + 1], tokens[i + 2]
        if dot_tok.value != ".":
            continue
        if qual_tok.type not in (TokenType.IDENTIFIER, TokenType.QUOTED_IDENT):
            continue
        # Skip schema.table in FROM/JOIN/INTO/UPDATE or 3-part schema.table.col prefix
        if i in table_name_positions or (i + 2) in table_name_positions:
            qualified_token_indices.add(i)
            qualified_token_indices.add(i + 2)
            continue
        if i + 3 < n and tokens[i + 3].value == ".":
            # schema.table.column -> let the next iteration check table.column
            qualified_token_indices.add(i)
            continue
        if col_tok.value == "*":
            qualified_token_indices.add(i)
            continue
        if col_tok.type not in (TokenType.IDENTIFIER, TokenType.QUOTED_IDENT):
            continue
        # Skip method/function calls like schema.func(...)
        if i + 3 < n and tokens[i + 3].value == "(":
            qualified_token_indices.add(i)
            qualified_token_indices.add(i + 2)
            continue

        qualified_token_indices.add(i)
        qualified_token_indices.add(i + 2)

        qual_name = strip_identifier_quotes(qual_tok.value).lower()
        col_name = strip_identifier_quotes(col_tok.value).lower()

        if qual_name in alias_to_tref:
            tref = alias_to_tref[qual_name]
            if tref.is_cte or tref.name.upper() == "DUAL":
                continue
            tbl_cols = _cols_for_tref(tref)
            if tbl_cols is None:
                continue  # unknown table already reported via SCH001
            if col_name not in tbl_cols:
                key = ("SCH002", f"{qual_name}.{col_name}", col_tok.line)
                if key in seen_sch_errors:
                    continue
                seen_sch_errors.add(key)
                other_tbls = [t for t in col_to_tables.get(col_name, []) if t.split(".")[-1].lower() != tref.name.lower()]
                closest_c = _closest_match(col_name, tbl_cols)
                if other_tbls:
                    sugg = f"Column '{col_name}' belongs to table '{other_tbls[0]}', not '{tref.full_name}'. Join '{other_tbls[0]}' and qualify with its alias."
                elif closest_c:
                    sugg = f"Did you mean '{qual_name}.{closest_c}' on table '{tref.full_name}'?"
                else:
                    sugg = f"Available columns on '{tref.full_name}': {', '.join(sorted(tbl_cols)[:8])}."
                issues.append(
                    ValidationIssue(
                        code="SCH002",
                        severity="ERROR",
                        category="schema",
                        message=f"Column '{col_name}' does not exist on table '{tref.full_name}' (referenced as '{qual_name}.{col_name}').",
                        line=col_tok.line,
                        suggestion=sugg,
                    )
                )
        elif qual_name in derived_aliases:
            continue
        elif qual_name in aliased_only_tables:
            key = ("SCH004", f"{qual_name}.{col_name}", qual_tok.line)
            if key in seen_sch_errors:
                continue
            seen_sch_errors.add(key)
            declared_a = aliased_only_tables[qual_name]
            issues.append(
                ValidationIssue(
                    code="SCH004",
                    severity="ERROR",
                    category="schema",
                    message=f"Table '{qual_name}' is aliased as '{declared_a}'; cannot reference base table name in '{qual_name}.{col_name}'.",
                    line=qual_tok.line,
                    suggestion=f"Replace '{qual_name}.{col_name}' with '{declared_a}.{col_name}'.",
                )
            )
        elif qual_name not in known_schemas and qual_name not in cte_names_lower and parsed.tables:
            key = ("SCH004", f"{qual_name}.{col_name}", qual_tok.line)
            if key in seen_sch_errors:
                continue
            seen_sch_errors.add(key)
            valid_aliases = sorted({t.alias or t.name for t in parsed.tables})
            issues.append(
                ValidationIssue(
                    code="SCH004",
                    severity="ERROR",
                    category="schema",
                    message=f"Unknown table alias or qualifier '{qual_name}' in '{qual_name}.{col_name}'.",
                    line=qual_tok.line,
                    suggestion=f"Use a declared table/alias from FROM/JOIN: {', '.join(valid_aliases)}.",
                )
            )

    # 4. Unqualified column checks (only when all base tables are known and no CTE/subquery hides columns)
    if (
        referenced_known_tables
        and unknown_table_count == 0
        and not parsed.ctes
        and not parsed.has_subquery
        and parsed.statement_type == "SELECT"
    ):
        for i, tok in enumerate(tokens):
            if tok.type not in (TokenType.IDENTIFIER, TokenType.QUOTED_IDENT):
                continue
            if i in table_name_positions or i in select_alias_positions or i in qualified_token_indices:
                continue
            # Skip function calls: ident(
            if i + 1 < n and tokens[i + 1].value == "(":
                continue
            # Skip bare CTE / alias names
            ident = strip_identifier_quotes(tok.value)
            ident_l = ident.lower()
            if (
                ident.upper() in SQL_KEYWORDS
                or ident.upper() in _SQL_BUILTINS_AND_UNITS
                or ident_l in referenced_known_cols
                or ident_l in declared_aliases
                or ident_l in alias_to_tref
                or ident_l in cte_names_lower
            ):
                continue
            # Skip implicit alias right after a string/number/closing-paren/identifier in SELECT (e.g. `COUNT(*) cnt`)
            if i > 0 and tokens[i - 1].type in (TokenType.STRING, TokenType.NUMBER, TokenType.IDENTIFIER, TokenType.QUOTED_IDENT):
                continue
            if i > 0 and tokens[i - 1].value == ")":
                continue
            key = ("SCH003", ident_l, tok.line)
            if key in seen_sch_errors:
                continue
            seen_sch_errors.add(key)
            closest_c = _closest_match(ident_l, referenced_known_cols)
            sugg = (
                f"Did you mean '{closest_c}'?"
                if closest_c
                else f"Available columns: {', '.join(sorted(referenced_known_cols)[:8])}."
            )
            issues.append(
                ValidationIssue(
                    code="SCH003",
                    severity="ERROR" if strict_schema else "WARNING",
                    category="schema",
                    message=f"Column '{ident}' was not found in referenced schema table(s): {', '.join(referenced_known_tables)}.",
                    line=tok.line,
                    suggestion=sugg,
                )
            )

    return issues


def _find_projection_lines(parsed: ParsedQuery) -> list[int]:
    """Return 1-based start line for each top-level SELECT projection item."""
    lines: list[int] = []
    tokens = parsed.tokens
    n = len(tokens)
    sel_idx = next((idx for idx, t in enumerate(tokens) if t.is_kw("SELECT")), -1)
    if sel_idx < 0:
        return lines
    i = sel_idx + 1
    while i < n and tokens[i].is_kw("DISTINCT", "ALL"):
        i += 1
    if i < n and tokens[i].is_kw("TOP"):
        i += 1
        if i < n and tokens[i].value == "(":
            depth = 0
            while i < n:
                if tokens[i].value == "(":
                    depth += 1
                elif tokens[i].value == ")":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
        elif i < n and tokens[i].type == TokenType.NUMBER:
            i += 1
        if i < n and tokens[i].is_kw("PERCENT"):
            i += 1
    depth = 0
    cur_line: int | None = None
    while i < n:
        tok = tokens[i]
        if depth == 0 and tok.is_kw("FROM", "WHERE", "GROUP", "ORDER", "QUALIFY", "LIMIT", "FETCH", "UNION", "INTERSECT", "EXCEPT"):
            break
        if tok.value == "(":
            depth += 1
        elif tok.value == ")":
            depth = max(0, depth - 1)
        if depth == 0 and tok.value == ",":
            lines.append(cur_line or 1)
            cur_line = None
        elif cur_line is None:
            cur_line = tok.line
        i += 1
    if cur_line is not None:
        lines.append(cur_line)
    return lines


def _validate_duplicate_projections(parsed: ParsedQuery) -> list[ValidationIssue]:
    """Emit PROJ001 warning when a SELECT statement projects duplicate expressions or duplicate output column names."""
    if parsed.statement_type != "SELECT" or len(parsed.select_columns) < 2:
        return []
    issues: list[ValidationIssue] = []
    seen_exprs: set[str] = set()
    seen_outputs: set[str] = set()
    reported: set[str] = set()
    proj_lines = _find_projection_lines(parsed)

    for idx, col_expr in enumerate(parsed.select_columns):
        raw = col_expr.strip()
        if not raw or raw == "*" or raw.endswith(".*") or raw.endswith(". *"):
            continue
        line_no = proj_lines[idx] if idx < len(proj_lines) else 1
        norm_expr = re.sub(r"\s+", " ", raw).lower()
        # Extract output column name (explicit AS alias, implicit trailing alias, or bare/qualified column)
        as_m = re.search(r"\bAS\s+([A-Za-z_\"`\[\]][\w\"`\[\]]*)\s*$", raw, re.IGNORECASE)
        if as_m:
            out_name = strip_identifier_quotes(as_m.group(1)).lower()
        elif "(" not in raw and " " not in raw:
            out_name = strip_identifier_quotes(raw.split(".")[-1]).lower()
        else:
            # Implicit trailing alias without AS: e.g. `order_id id` or `SUM(total_amount) total`
            imp_m = re.search(r"(?:[)\w\"`\]])\s+([A-Za-z_\"`\[\]][\w\"`\[\]]*)\s*$", raw)
            if imp_m:
                cand = strip_identifier_quotes(imp_m.group(1))
                out_name = cand.lower() if cand.upper() not in SQL_KEYWORDS else ""
            else:
                out_name = ""

        if norm_expr in seen_exprs and norm_expr not in reported:
            reported.add(norm_expr)
            issues.append(
                ValidationIssue(
                    code="PROJ001",
                    severity="WARNING",
                    category="schema",
                    message=f"Duplicate projected expression '{raw}' in SELECT list.",
                    line=line_no,
                    suggestion="Remove the duplicate column or give each projected expression a distinct alias.",
                )
            )
        elif out_name and out_name in seen_outputs and out_name not in reported:
            reported.add(out_name)
            issues.append(
                ValidationIssue(
                    code="PROJ001",
                    severity="WARNING",
                    category="schema",
                    message=f"Duplicate output column name/alias '{out_name}' in SELECT list.",
                    line=line_no,
                    suggestion=f"Assign a unique alias instead of repeating '{out_name}'.",
                )
            )
        seen_exprs.add(norm_expr)
        if out_name:
            seen_outputs.add(out_name)

    return issues


def _detect_tautological_join_predicates(tokens: list[Token]) -> list[ValidationIssue]:
    """Detect self-comparing JOIN ON predicates like `ON o.customer_id = o.customer_id` (Cartesian join bug)."""
    issues: list[ValidationIssue] = []
    n = len(tokens)
    in_on = False
    seen: set[tuple[str, int]] = set()
    for i, tok in enumerate(tokens):
        if tok.is_kw("ON"):
            in_on = True
            continue
        if in_on and tok.is_kw("WHERE", "GROUP", "ORDER", "HAVING", "QUALIFY", "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "CROSS", "UNION", "LIMIT", "FETCH"):
            in_on = False
            continue
        if not in_on:
            continue
        # Match: qual1 . col1 = qual2 . col2
        if (
            i + 6 < n
            and tok.type in (TokenType.IDENTIFIER, TokenType.QUOTED_IDENT)
            and tokens[i + 1].value == "."
            and tokens[i + 2].type in (TokenType.IDENTIFIER, TokenType.QUOTED_IDENT)
            and tokens[i + 3].type == TokenType.OPERATOR
            and tokens[i + 3].value == "="
            and tokens[i + 4].type in (TokenType.IDENTIFIER, TokenType.QUOTED_IDENT)
            and tokens[i + 5].value == "."
            and tokens[i + 6].type in (TokenType.IDENTIFIER, TokenType.QUOTED_IDENT)
        ):
            lhs_q = strip_identifier_quotes(tok.value).lower()
            lhs_c = strip_identifier_quotes(tokens[i + 2].value).lower()
            rhs_q = strip_identifier_quotes(tokens[i + 4].value).lower()
            rhs_c = strip_identifier_quotes(tokens[i + 6].value).lower()
            if lhs_q == rhs_q and lhs_c == rhs_c:
                key = (f"{lhs_q}.{lhs_c}", tok.line)
                if key not in seen:
                    seen.add(key)
                    issues.append(
                        ValidationIssue(
                            code="SYN015",
                            severity="ERROR",
                            category="syntax",
                            message=f"Tautological self-comparing JOIN predicate '{lhs_q}.{lhs_c} = {rhs_q}.{rhs_c}' causes a Cartesian join.",
                            line=tok.line,
                            suggestion="Compare matching join keys across two distinct tables/aliases in the JOIN ON clause.",
                        )
                    )
    return issues


def _has_sqli_tautology(tokens: list[Token]) -> bool:
    """Detect SQL injection tautologies like `OR 1 = 1` or `OR '1' = '1'` on actual SQL tokens (never inside string literals)."""
    n = len(tokens)
    for i in range(n - 3):
        if tokens[i].is_kw("OR"):
            lhs = tokens[i + 1]
            op = tokens[i + 2]
            rhs = tokens[i + 3]
            if (
                op.type == TokenType.OPERATOR
                and op.value == "="
                and lhs.type == rhs.type
                and lhs.type in (TokenType.NUMBER, TokenType.STRING)
                and lhs.value == rhs.value
            ):
                return True
    return False


def _validate_single_statement(
    stmt: str,
    target_dialect: SQLDialect,
    schema_tables: dict[str, list[str]] | None,
    read_only_policy: bool,
    strict_schema: bool = False,
) -> tuple[ParsedQuery, list[ValidationIssue], bool]:
    """Validate a single SQL statement. Returns (parsed, issues, is_safe)."""
    issues: list[ValidationIssue] = []
    parsed = parse_sql(stmt)

    # 1. Lexer & parser syntax errors
    for idx, err in enumerate(parsed.syntax_errors):
        issues.append(
            ValidationIssue(
                code=f"SYN{idx + 1:03d}",
                severity="ERROR",
                category="syntax",
                message=err,
            )
        )

    # Collect keyword/identifier tokens excluding qualified column names after '.' and quoted identifiers/strings
    unqualified_uppers: set[str] = set()
    function_call_uppers: set[str] = set()
    tok_lines: dict[str, int] = {}
    ntoks = len(parsed.tokens)
    for idx, t in enumerate(parsed.tokens):
        if t.type in (TokenType.STRING, TokenType.QUOTED_IDENT, TokenType.COMMENT):
            continue
        prev = parsed.tokens[idx - 1] if idx > 0 else None
        if prev is not None and prev.value == ".":
            continue
        unqualified_uppers.add(t.upper)
        tok_lines.setdefault(t.upper, t.line)
        if idx + 1 < ntoks and parsed.tokens[idx + 1].value == "(":
            function_call_uppers.add(t.upper)

    tok_uppers = {t.upper for t in parsed.tokens if t.type not in (TokenType.STRING, TokenType.QUOTED_IDENT)}

    # Structural clause checks
    valid_starts = {
        "SELECT", "INSERT", "UPDATE", "DELETE", "MERGE", "CREATE", "ALTER", "DROP",
        "TRUNCATE", "EXPLAIN", "SHOW", "DESCRIBE", "PRAGMA", "COLLECT_STATISTICS",
        "GRANT", "REVOKE", "EXEC", "EXECUTE", "DECLARE", "SET", "USE", "BEGIN", "COMMIT", "ROLLBACK",
    }
    if parsed.statement_type not in valid_starts:
        issues.append(
            ValidationIssue(
                code="SYN010",
                severity="ERROR",
                category="syntax",
                message=f"Unrecognized or invalid SQL statement start: {parsed.statement_type!r}.",
                suggestion="Start with a valid SQL keyword such as SELECT, WITH, INSERT, UPDATE, DELETE, CREATE, etc.",
            )
        )

    if parsed.statement_type == "SELECT":
        if not parsed.select_columns and not parsed.has_select_star:
            issues.append(
                ValidationIssue(
                    code="SYN011",
                    severity="ERROR",
                    category="syntax",
                    message="SELECT statement has an empty projection list.",
                    suggestion="Specify one or more columns or expressions after SELECT.",
                )
            )
        if (parsed.has_where or parsed.has_group_by or parsed.joins) and "FROM" not in tok_uppers:
            issues.append(
                ValidationIssue(
                    code="SYN012",
                    severity="ERROR",
                    category="syntax",
                    message="WHERE / GROUP BY / JOIN clause used without a FROM clause.",
                    suggestion="Add a valid FROM <table> clause.",
                )
            )
        for jc in parsed.joins:
            if jc.join_type in ("INNER", "LEFT", "RIGHT", "FULL") and not jc.has_on_or_using:
                issues.append(
                    ValidationIssue(
                        code="SYN013",
                        severity="ERROR",
                        category="syntax",
                        message=f"{jc.join_type} JOIN to '{jc.table.full_name}' is missing ON or USING condition.",
                        line=jc.line,
                        suggestion="Add an explicit ON join predicate.",
                    )
                )

    if parsed.statement_type == "UPDATE" and "SET" not in tok_uppers:
        issues.append(
            ValidationIssue(
                code="SYN014",
                severity="ERROR",
                category="syntax",
                message="UPDATE statement is missing a SET clause.",
                suggestion="Specify column assignments using SET col = value.",
            )
        )

    # 1b. Strict date/timestamp literal validation & tautological JOIN predicate check
    issues.extend(_validate_date_literals(parsed.tokens, target_dialect))
    issues.extend(_detect_tautological_join_predicates(parsed.tokens))

    # 2. Dialect compatibility checks (using masked SQL for regex checks & unqualified tokens)
    masked_stmt, _ = mask_sql_literals_and_comments(stmt)
    for d, forbidden_tok, requires_call, msg, sugg in DIALECT_INCOMPATIBILITIES:
        if target_dialect != d:
            continue
        present = (forbidden_tok in function_call_uppers) if requires_call else (forbidden_tok in unqualified_uppers)
        if not present:
            continue
        if d == SQLDialect.MYSQL and forbidden_tok == "ISNULL":
            if not re.search(r"\bISNULL\s*\([^,)]+,[^)]+\)", masked_stmt, re.IGNORECASE):
                continue
        issues.append(
            ValidationIssue(
                code=f"DIA_{d.value.upper()}_{forbidden_tok}",
                severity="ERROR",
                category="dialect",
                message=msg,
                line=tok_lines.get(forbidden_tok, 1),
                suggestion=sugg,
            )
        )

    if target_dialect in (SQLDialect.MYSQL, SQLDialect.SQLITE) and re.search(
        r"\bFETCH\s+(?:FIRST|NEXT)\s+\d+\s+ROWS?\s+ONLY\b", masked_stmt, re.IGNORECASE
    ):
        issues.append(
            ValidationIssue(
                code=f"DIA_{target_dialect.value.upper()}_FETCH_FIRST",
                severity="ERROR",
                category="dialect",
                message=f"{target_dialect.value.upper()} does not support FETCH FIRST N ROWS ONLY.",
                line=tok_lines.get("FETCH", 1),
                suggestion="Use LIMIT N.",
            )
        )

    if parsed.has_oracle_outer_join and target_dialect != SQLDialect.ORACLE:
        issues.append(
            ValidationIssue(
                code="DIA_OUTER_PLUS",
                severity="ERROR",
                category="dialect",
                message=f"Oracle outer-join operator (+) is not valid in {target_dialect.value}.",
                suggestion="Rewrite using ANSI LEFT OUTER JOIN / RIGHT OUTER JOIN.",
            )
        )

    if parsed.has_locking_modifier and target_dialect != SQLDialect.TERADATA:
        issues.append(
            ValidationIssue(
                code="DIA_LOCKING",
                severity="ERROR",
                category="dialect",
                message=f"Teradata LOCKING modifier is not valid in {target_dialect.value}.",
                suggestion="Remove LOCKING modifier or use target dialect transaction isolation settings.",
            )
        )

    # 3. Schema-aware table & column validation (optional)
    if schema_tables:
        issues.extend(_validate_schema_references(parsed, schema_tables, strict_schema=strict_schema))

    # 3b. Duplicate projection warning
    issues.extend(_validate_duplicate_projections(parsed))

    # 4. Enterprise safety guardrails
    is_safe = True
    if parsed.statement_type in ("DELETE", "UPDATE") and not parsed.has_where:
        is_safe = False
        issues.append(
            ValidationIssue(
                code="SAFE001",
                severity="ERROR",
                category="safety",
                message=f"Unbounded {parsed.statement_type} without a WHERE clause will modify/delete every row in the table.",
                suggestion="Add a selective WHERE predicate before execution.",
            )
        )

    if parsed.statement_type in ("DROP", "TRUNCATE"):
        is_safe = False
        issues.append(
            ValidationIssue(
                code="SAFE002",
                severity="WARNING",
                category="safety",
                message=f"Destructive DDL/DML statement ({parsed.statement_type}) detected.",
                suggestion="Confirm target environment and take a backup before running destructive statements.",
            )
        )

    if _has_sqli_tautology(parsed.tokens):
        is_safe = False
        issues.append(
            ValidationIssue(
                code="SAFE003",
                severity="ERROR",
                category="safety",
                message="Potential SQL injection tautology (OR 1=1) detected.",
                suggestion="Remove tautological predicates and use bound parameters.",
            )
        )

    if read_only_policy and not parsed.is_read_only:
        is_safe = False
        issues.append(
            ValidationIssue(
                code="SAFE004",
                severity="ERROR",
                category="safety",
                message=f"Connection is in Read-Only mode; {parsed.statement_type} statements are blocked.",
                suggestion="Switch to a read-write connection or run a SELECT query.",
            )
        )

    return parsed, issues, is_safe


def validate_sql(
    sql: str,
    dialect: str | SQLDialect = SQLDialect.MSSQL,
    schema_tables: dict[str, list[str]] | None = None,
    read_only_policy: bool = False,
    strict_schema: bool = False,
) -> ValidationResult:
    """Validate SQL syntax, dialect compatibility, date literals, schema references, and enterprise safety rules."""
    target_dialect = SQLDialect.parse(dialect)
    issues: list[ValidationIssue] = []

    if not sql or not sql.strip():
        issues.append(
            ValidationIssue(
                code="SQL001",
                severity="ERROR",
                category="syntax",
                message="SQL query cannot be empty.",
            )
        )
        return ValidationResult(
            valid=False,
            dialect=target_dialect.value,
            statement_type="EMPTY",
            is_read_only=True,
            is_safe=True,
            issues=issues,
        )

    statements = split_statements(sql)
    if not statements:
        issues.append(
            ValidationIssue(
                code="SQL001",
                severity="ERROR",
                category="syntax",
                message="SQL query cannot be empty.",
            )
        )
        return ValidationResult(
            valid=False,
            dialect=target_dialect.value,
            statement_type="EMPTY",
            is_read_only=True,
            is_safe=True,
            issues=issues,
        )

    if len(statements) > 1:
        issues.append(
            ValidationIssue(
                code="SAFE005",
                severity="WARNING",
                category="safety",
                message=f"Script contains {len(statements)} stacked SQL statements.",
                suggestion="Execute statements individually or verify multi-statement execution is intentional.",
            )
        )

    first_parsed: ParsedQuery | None = None
    all_read_only = True
    all_safe = True

    for stmt in statements:
        parsed, stmt_issues, stmt_safe = _validate_single_statement(
            stmt, target_dialect, schema_tables, read_only_policy, strict_schema=strict_schema
        )
        if first_parsed is None:
            first_parsed = parsed
        if not parsed.is_read_only:
            all_read_only = False
        if not stmt_safe:
            all_safe = False
        issues.extend(stmt_issues)

    assert first_parsed is not None
    has_errors = any(i.severity == "ERROR" for i in issues)
    return ValidationResult(
        valid=not has_errors,
        dialect=target_dialect.value,
        statement_type=first_parsed.statement_type,
        is_read_only=all_read_only,
        is_safe=all_safe,
        issues=issues,
        parsed=first_parsed,
    )
