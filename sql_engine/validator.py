"""Multi-Dialect SQL Validator: syntax, dialect compatibility, schema checks, and enterprise safety guardrails."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from sql_engine.dialects import SQLDialect
from sql_engine.lexer import Token, TokenType, split_statements
from sql_engine.masking import mask_sql_literals_and_comments
from sql_engine.parser import ParsedQuery, parse_sql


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


# Dialect incompatibility rules: (target_dialect, forbidden_token_upper, message, suggestion)
DIALECT_INCOMPATIBILITIES: list[tuple[SQLDialect, str, str, str]] = [
    # Oracle incompatibilities
    (SQLDialect.ORACLE, "LIMIT", "Oracle does not support LIMIT clause.", "Use FETCH FIRST N ROWS ONLY (Oracle 12c+) or ROW_NUMBER()."),
    (SQLDialect.ORACLE, "TOP", "Oracle does not support SELECT TOP N.", "Use FETCH FIRST N ROWS ONLY."),
    (SQLDialect.ORACLE, "NOLOCK", "Oracle does not support WITH (NOLOCK); MVCC provides non-blocking reads natively.", "Remove WITH (NOLOCK)."),
    (SQLDialect.ORACLE, "GETDATE", "GETDATE() is T-SQL (MSSQL), not Oracle.", "Use SYSDATE or SYSTIMESTAMP."),
    (SQLDialect.ORACLE, "ISNULL", "ISNULL() is T-SQL (MSSQL), not Oracle.", "Use COALESCE() or NVL()."),
    (SQLDialect.ORACLE, "IFNULL", "IFNULL() is MySQL/SQLite, not Oracle.", "Use COALESCE() or NVL()."),
    (SQLDialect.ORACLE, "QUALIFY", "Oracle does not support Teradata QUALIFY clause.", "Wrap the window function in a CTE or subquery and filter in WHERE."),
    (SQLDialect.ORACLE, "ZEROIFNULL", "ZEROIFNULL() is Teradata-specific.", "Use COALESCE(col, 0) or NVL(col, 0)."),
    # Teradata incompatibilities
    (SQLDialect.TERADATA, "LIMIT", "Teradata does not support LIMIT clause.", "Use SELECT TOP N or QUALIFY ROW_NUMBER()."),
    (SQLDialect.TERADATA, "ROWNUM", "ROWNUM is Oracle-specific, not supported in Teradata.", "Use TOP N or QUALIFY ROW_NUMBER() OVER (...) <= N."),
    (SQLDialect.TERADATA, "SYSDATE", "SYSDATE is Oracle-specific.", "Use CURRENT_DATE or CURRENT_TIMESTAMP."),
    (SQLDialect.TERADATA, "GETDATE", "GETDATE() is MSSQL-specific.", "Use CURRENT_TIMESTAMP."),
    (SQLDialect.TERADATA, "NVL", "NVL() is Oracle-specific.", "Use COALESCE() or ZEROIFNULL()."),
    (SQLDialect.TERADATA, "ISNULL", "ISNULL() is MSSQL-specific.", "Use COALESCE()."),
    (SQLDialect.TERADATA, "IFNULL", "IFNULL() is MySQL-specific.", "Use COALESCE()."),
    (SQLDialect.TERADATA, "NOLOCK", "WITH (NOLOCK) is MSSQL-specific.", "Use LOCKING ROW FOR ACCESS before the SELECT statement."),
    # MSSQL incompatibilities
    (SQLDialect.MSSQL, "LIMIT", "SQL Server (T-SQL) does not support LIMIT.", "Use SELECT TOP (N) or OFFSET m ROWS FETCH NEXT n ROWS ONLY."),
    (SQLDialect.MSSQL, "ROWNUM", "ROWNUM is Oracle-specific.", "Use TOP (N) or ROW_NUMBER() OVER (...)."),
    (SQLDialect.MSSQL, "SYSDATE", "SYSDATE is Oracle-specific.", "Use GETDATE() or SYSDATETIME()."),
    (SQLDialect.MSSQL, "NVL", "NVL() is Oracle-specific.", "Use COALESCE() or ISNULL()."),
    (SQLDialect.MSSQL, "IFNULL", "IFNULL() is MySQL-specific.", "Use COALESCE() or ISNULL()."),
    (SQLDialect.MSSQL, "QUALIFY", "SQL Server does not support QUALIFY.", "Move the window function into a CTE and filter in WHERE."),
    (SQLDialect.MSSQL, "SEL", "SEL shorthand is Teradata-specific.", "Use SELECT."),
    (SQLDialect.MSSQL, "ZEROIFNULL", "ZEROIFNULL() is Teradata-specific.", "Use COALESCE(col, 0) or ISNULL(col, 0)."),
    (SQLDialect.MSSQL, "DUAL", "FROM DUAL is Oracle-specific.", "Omit the FROM clause in T-SQL."),
    # MySQL incompatibilities
    (SQLDialect.MYSQL, "TOP", "MySQL does not support SELECT TOP N.", "Use LIMIT N."),
    (SQLDialect.MYSQL, "ROWNUM", "ROWNUM is Oracle-specific.", "Use LIMIT N or ROW_NUMBER()."),
    (SQLDialect.MYSQL, "SYSDATE", "Oracle SYSDATE without parentheses is invalid in MySQL.", "Use NOW() or CURRENT_TIMESTAMP."),
    (SQLDialect.MYSQL, "GETDATE", "GETDATE() is MSSQL-specific.", "Use NOW() or CURRENT_TIMESTAMP."),
    (SQLDialect.MYSQL, "NVL", "NVL() is Oracle-specific.", "Use COALESCE() or IFNULL()."),
    (SQLDialect.MYSQL, "ISNULL", "T-SQL two-argument ISNULL(a,b) differs in MySQL where ISNULL(x) returns boolean.", "Use COALESCE(a, b) or IFNULL(a, b)."),
    (SQLDialect.MYSQL, "QUALIFY", "MySQL does not support QUALIFY.", "Wrap the window function in a CTE and filter in WHERE."),
    (SQLDialect.MYSQL, "NOLOCK", "WITH (NOLOCK) is MSSQL-specific.", "Use SET TRANSACTION ISOLATION LEVEL READ UNCOMMITTED if truly needed."),
    (SQLDialect.MYSQL, "SEL", "SEL shorthand is Teradata-specific.", "Use SELECT."),
]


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
    tok_lines: dict[str, int] = {}
    for idx, t in enumerate(parsed.tokens):
        if t.type in (TokenType.STRING, TokenType.QUOTED_IDENT, TokenType.COMMENT):
            continue
        prev = parsed.tokens[idx - 1] if idx > 0 else None
        if prev is not None and prev.value == ".":
            continue
        unqualified_uppers.add(t.upper)
        tok_lines.setdefault(t.upper, t.line)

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

    # 2. Dialect compatibility checks (using masked SQL for regex checks & unqualified tokens)
    masked_stmt, _ = mask_sql_literals_and_comments(stmt)
    for d, forbidden_tok, msg, sugg in DIALECT_INCOMPATIBILITIES:
        if target_dialect == d and forbidden_tok in unqualified_uppers:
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

    # 3. Schema-aware table validation (optional)
    if schema_tables:
        known_lower = {k.lower(): [c.lower() for c in v] for k, v in schema_tables.items()}
        known_short = {k.split(".")[-1].lower() for k in schema_tables}
        for tref in parsed.tables:
            if tref.is_cte or tref.name.upper() == "DUAL":
                continue
            if tref.full_name.lower() not in known_lower and tref.name.lower() not in known_short:
                issues.append(
                    ValidationIssue(
                        code="SCH001",
                        severity="WARNING",
                        category="schema",
                        message=f"Table '{tref.full_name}' was not found in the active connection schema.",
                        line=tref.line,
                        suggestion="Verify table name, schema prefix, or refresh the schema catalog.",
                    )
                )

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
) -> ValidationResult:
    """Validate SQL syntax, dialect compatibility, schema references, and enterprise safety rules across all statements."""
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
            stmt, target_dialect, schema_tables, read_only_policy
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
