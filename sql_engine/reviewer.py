"""Enterprise Multi-Dialect SQL Reviewer & Code Understanding Analyzer."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from sql_engine.dialects import SQLDialect, get_dialect_profile
from sql_engine.masking import mask_sql_literals_and_comments
from sql_engine.parser import parse_sql
from sql_engine.validator import validate_sql


@dataclass
class ReviewFinding:
    rule_id: str
    severity: str  # "CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"
    category: str  # "performance", "correctness", "dialect", "security", "maintainability"
    title: str
    description: str
    recommendation: str
    line: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "category": self.category,
            "title": self.title,
            "description": self.description,
            "recommendation": self.recommendation,
            "line": self.line,
        }


@dataclass
class ReviewReport:
    dialect: str
    detected_dialect: str
    quality_score: int  # 0-100
    grade: str  # A, B, C, D, F
    complexity_level: str  # LOW, MEDIUM, HIGH
    summary: str
    findings: list[ReviewFinding] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dialect": self.dialect,
            "detected_dialect": self.detected_dialect,
            "quality_score": self.quality_score,
            "grade": self.grade,
            "complexity_level": self.complexity_level,
            "summary": self.summary,
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
            "metrics": self.metrics,
        }


SEVERITY_PENALTY = {
    "CRITICAL": 28,
    "HIGH": 16,
    "MEDIUM": 9,
    "LOW": 4,
    "INFO": 0,
}


def review_sql(
    sql: str,
    dialect: str | SQLDialect = SQLDialect.MSSQL,
    schema_tables: dict[str, list[str]] | None = None,
) -> ReviewReport:
    """Perform a comprehensive enterprise code review of a SQL query for Oracle, Teradata, MSSQL, or MySQL."""
    target = SQLDialect.parse(dialect)
    validation = validate_sql(sql, dialect=target, schema_tables=schema_tables)
    parsed = validation.parsed or parse_sql(sql)
    masked_sql, _ = mask_sql_literals_and_comments(sql)
    findings: list[ReviewFinding] = []

    # Pull in validation errors first
    for issue in validation.issues:
        sev = "CRITICAL" if issue.severity == "ERROR" else ("MEDIUM" if issue.severity == "WARNING" else "INFO")
        findings.append(
            ReviewFinding(
                rule_id=issue.code,
                severity=sev,
                category=issue.category,
                title=f"Validation ({issue.category.title()}): {issue.code}",
                description=issue.message,
                recommendation=issue.suggestion or "Fix the validation issue before deployment.",
                line=issue.line,
            )
        )

    # Rule PERF001: SELECT *
    if parsed.has_select_star:
        td_note = " In Teradata, SELECT * widens AMP spool rows and hurts redistribution performance." if target == SQLDialect.TERADATA else ""
        findings.append(
            ReviewFinding(
                rule_id="PERF001",
                severity="MEDIUM",
                category="performance",
                title="Avoid SELECT * in production queries",
                description=f"SELECT * fetches unnecessary columns, increases I/O/network transfer, and breaks covering indexes.{td_note}",
                recommendation="Explicitly project only the columns required by the consumer.",
            )
        )

    # Rule PERF002: Non-SARGable predicate (function wrapped around column in WHERE)
    non_sargable = re.search(
        r"\bWHERE\b[\s\S]*?\b(YEAR|MONTH|DAY|TRUNC|UPPER|LOWER|SUBSTR|SUBSTRING|CAST|CONVERT|TO_CHAR|DATE|COALESCE|NVL|ISNULL)\s*\(\s*[a-zA-Z_][\w.]*\s*\)\s*(=|<>|!=|<|>|<=|>=|IN\b)",
        masked_sql,
        re.IGNORECASE,
    )
    if non_sargable:
        fn_name = non_sargable.group(1).upper()
        findings.append(
            ReviewFinding(
                rule_id="PERF002",
                severity="HIGH",
                category="performance",
                title=f"Non-SARGable predicate using {fn_name}() in WHERE clause",
                description=f"Wrapping a column in {fn_name}() inside WHERE prevents B-Tree index seeks and forces full table/partition scans.",
                recommendation="Rewrite date/range filters using sargable half-open bounds (e.g., col >= '2025-01-01' AND col < '2026-01-01') or create a function-based / computed index.",
            )
        )

    # Rule PERF003: Leading wildcard LIKE '%...'
    if re.search(r"\bLIKE\s+N?'%[^']*'", sql, re.IGNORECASE):
        findings.append(
            ReviewFinding(
                rule_id="PERF003",
                severity="HIGH",
                category="performance",
                title="Leading wildcard in LIKE predicate",
                description="LIKE '%...' cannot use a standard B-Tree index seek and triggers a full scan.",
                recommendation="Use prefix search ('term%'), full-text search index, or trigram/inverted index where appropriate.",
            )
        )

    # Rule CORR001: NOT IN with subquery (NULL trap + Teradata product join risk)
    if re.search(r"\bNOT\s+IN\s*\(\s*SELECT\b", masked_sql, re.IGNORECASE):
        extra = " In Teradata, NOT IN subqueries frequently trigger expensive product joins and spool blowup." if target == SQLDialect.TERADATA else ""
        findings.append(
            ReviewFinding(
                rule_id="CORR001",
                severity="HIGH",
                category="correctness",
                title="NOT IN (SELECT ...) NULL-handling trap and performance hazard",
                description=f"If the subquery returns any NULL value, NOT IN evaluates to UNKNOWN and yields zero rows.{extra}",
                recommendation="Rewrite using NOT EXISTS with correlated keys or LEFT JOIN ... WHERE right.key IS NULL.",
            )
        )

    # Rule PERF004: Implicit comma join
    if any(j.join_type == "IMPLICIT" for j in parsed.joins):
        findings.append(
            ReviewFinding(
                rule_id="MAINT001",
                severity="MEDIUM",
                category="maintainability",
                title="Legacy comma-separated implicit join syntax",
                description="Comma-separated tables in FROM mix join logic with filter predicates and increase accidental Cartesian product risk.",
                recommendation="Use explicit ANSI INNER JOIN / LEFT OUTER JOIN ... ON syntax.",
            )
        )

    # Rule PERF005: UNION instead of UNION ALL
    if parsed.has_union and not parsed.has_union_all:
        td_hint = " In Teradata, UNION forces a full-AMP hash redistribution and sort/dedup across spool." if target == SQLDialect.TERADATA else ""
        findings.append(
            ReviewFinding(
                rule_id="PERF005",
                severity="MEDIUM",
                category="performance",
                title="UNION triggers expensive sort/distinct deduplication",
                description=f"UNION eliminates duplicates across result sets using an extra sort or hash aggregation.{td_hint}",
                recommendation="Use UNION ALL if input sets are already disjoint or duplicates are acceptable.",
            )
        )

    # Rule PERF006: DISTINCT combined with GROUP BY or large joins
    if parsed.has_distinct and parsed.has_group_by:
        findings.append(
            ReviewFinding(
                rule_id="PERF006",
                severity="LOW",
                category="performance",
                title="Redundant DISTINCT with GROUP BY",
                description="GROUP BY already guarantees uniqueness per grouping key; DISTINCT adds redundant work or signals an unclear grain.",
                recommendation="Remove DISTINCT unless intentionally deduplicating post-aggregation expressions.",
            )
        )

    # Rule PERF007: Unbounded SELECT on large table without WHERE or row limit
    if parsed.statement_type == "SELECT" and parsed.tables and not parsed.has_where and not parsed.has_limit_or_top and not parsed.has_group_by:
        if not (len(parsed.tables) == 1 and parsed.tables[0].name.upper() == "DUAL"):
            findings.append(
                ReviewFinding(
                    rule_id="PERF007",
                    severity="LOW",
                    category="performance",
                    title="Unfiltered SELECT without WHERE or row limit",
                    description="Query scans the entire table and returns all rows without filtering or pagination.",
                    recommendation="Add a selective WHERE filter or a dialect-appropriate row limit (FETCH FIRST / TOP / LIMIT).",
                )
            )

    # Rule PERF008: Correlated subquery in SELECT list
    if re.search(r"\bSELECT\b[\s\S]*?\(\s*SELECT\b[\s\S]*?\bFROM\b", masked_sql, re.IGNORECASE):
        if re.search(r"\bSELECT\b[^;]*\(\s*SELECT\b[^)]*\)\s*(?:AS\s+\w+|\w+)?\s*(?:,|\bFROM\b)", masked_sql, re.IGNORECASE):
            findings.append(
                ReviewFinding(
                    rule_id="PERF008",
                    severity="HIGH",
                    category="performance",
                    title="Scalar subquery inside SELECT projection list",
                    description="Scalar subqueries in SELECT often execute row-by-row (RBAR) unless unnested by the optimizer.",
                    recommendation="Rewrite as a LEFT JOIN to a pre-aggregated CTE or use an analytic window function.",
                )
            )

    # Dialect-specific enterprise rules
    if target == SQLDialect.ORACLE:
        if parsed.has_rownum and parsed.has_order_by:
            # Check if ROWNUM is at same level as ORDER BY without nested subquery
            if not re.search(r"\bFROM\s*\(\s*SELECT\b[\s\S]*?\bORDER\s+BY\b", masked_sql, re.IGNORECASE):
                findings.append(
                    ReviewFinding(
                        rule_id="ORA001",
                        severity="CRITICAL",
                        category="correctness",
                        title="Oracle ROWNUM evaluated BEFORE ORDER BY",
                        description="In Oracle, ROWNUM is assigned before ORDER BY runs, returning arbitrary rows before sorting!",
                        recommendation="Replace ROWNUM with Oracle 12c+ FETCH FIRST N ROWS ONLY or wrap ORDER BY in an inline view / ROW_NUMBER() CTE.",
                    )
                )
        if parsed.has_oracle_outer_join:
            findings.append(
                ReviewFinding(
                    rule_id="ORA002",
                    severity="MEDIUM",
                    category="dialect",
                    title="Deprecated Oracle (+) outer join operator",
                    description="The legacy (+) operator has strict restrictions (cannot combine with OR/IN or full outer joins).",
                    recommendation="Convert to standard ANSI LEFT OUTER JOIN / RIGHT OUTER JOIN.",
                )
            )
        if "NVL" in parsed.functions or "DECODE" in parsed.functions:
            findings.append(
                ReviewFinding(
                    rule_id="ORA003",
                    severity="LOW",
                    category="dialect",
                    title="Oracle NVL/DECODE evaluates arguments eagerly",
                    description="Unlike COALESCE/CASE, Oracle NVL always evaluates both arguments (which can execute expensive subqueries/UDFs even when not NULL).",
                    recommendation="Prefer ANSI COALESCE() or CASE WHEN for short-circuit evaluation and portability.",
                )
            )

    elif target == SQLDialect.TERADATA:
        if parsed.statement_type == "SELECT" and not parsed.has_locking_modifier:
            findings.append(
                ReviewFinding(
                    rule_id="TD001",
                    severity="INFO",
                    category="dialect",
                    title="Consider LOCKING ROW FOR ACCESS for Teradata reporting reads",
                    description="Without an ACCESS lock, Teradata SELECT acquires a READ lock which can block concurrent ETL/Load jobs.",
                    recommendation="Prefix analytical/reporting queries with LOCKING ROW FOR ACCESS when dirty reads are acceptable.",
                )
            )
        if any(t.upper == "SEL" for t in parsed.tokens):
            findings.append(
                ReviewFinding(
                    rule_id="TD002",
                    severity="LOW",
                    category="maintainability",
                    title="Non-standard Teradata shorthand 'SEL'",
                    description="'SEL' is a Teradata BTEQ shorthand that reduces readability and cross-platform portability.",
                    recommendation="Use full ANSI keyword SELECT.",
                )
            )
        if parsed.has_window_functions and parsed.has_subquery and not parsed.has_qualify:
            findings.append(
                ReviewFinding(
                    rule_id="TD003",
                    severity="LOW",
                    category="dialect",
                    title="Use Teradata QUALIFY instead of nested window-function subquery",
                    description="Teradata natively supports filtering analytic functions via QUALIFY without extra derived-table spool overhead.",
                    recommendation="Flatten nested ROW_NUMBER()/RANK() filters into a single SELECT with QUALIFY.",
                )
            )
        if re.search(r"\bCREATE\s+(?:VOLATILE\s+|MULTISET\s+)*TABLE\b", masked_sql, re.IGNORECASE) and not re.search(
            r"\bPRIMARY\s+INDEX\b|\bNO\s+PRIMARY\s+INDEX\b", masked_sql, re.IGNORECASE
        ):
            findings.append(
                ReviewFinding(
                    rule_id="TD004",
                    severity="HIGH",
                    category="dialect",
                    title="Teradata CREATE TABLE missing explicit PRIMARY INDEX",
                    description="Omitting PRIMARY INDEX causes Teradata to default to the first column, risking severe AMP data skew.",
                    recommendation="Explicitly declare PRIMARY INDEX (high_cardinality_join_col) or NO PRIMARY INDEX for staging.",
                )
            )

    elif target == SQLDialect.MSSQL:
        if parsed.has_nolock:
            findings.append(
                ReviewFinding(
                    rule_id="MSSQL001",
                    severity="HIGH",
                    category="correctness",
                    title="WITH (NOLOCK) risks dirty, phantom, and skipped rows",
                    description="NOLOCK (READ UNCOMMITTED) can read uncommitted rollbacks or miss/duplicate rows during page splits.",
                    recommendation="Prefer READ COMMITTED SNAPSHOT ISOLATION (RCSI) at database level instead of scattering NOLOCK hints.",
                )
            )
        if re.search(r"\bTOP\s*(?:\(\s*\d+\s*\)|\d+\b)", masked_sql, re.IGNORECASE) and not parsed.has_order_by:
            findings.append(
                ReviewFinding(
                    rule_id="MSSQL002",
                    severity="MEDIUM",
                    category="correctness",
                    title="SELECT TOP without ORDER BY is non-deterministic",
                    description="Without ORDER BY, SQL Server may return different rows across executions as plans or pages change.",
                    recommendation="Add a deterministic ORDER BY clause alongside TOP (N).",
                )
            )
        if "ISNULL" in parsed.functions:
            findings.append(
                ReviewFinding(
                    rule_id="MSSQL003",
                    severity="INFO",
                    category="dialect",
                    title="ISNULL() truncates return type to first argument's length",
                    description="In T-SQL, ISNULL(a, b) adopts the data type/length of 'a' and is non-ANSI.",
                    recommendation="Consider ANSI COALESCE(a, b) unless exact first-argument type coercion is specifically required.",
                )
            )

    elif target == SQLDialect.MYSQL:
        if re.search(r"\bORDER\s+BY\s+RAND\s*\(\s*\)", masked_sql, re.IGNORECASE):
            findings.append(
                ReviewFinding(
                    rule_id="MY001",
                    severity="HIGH",
                    category="performance",
                    title="ORDER BY RAND() forces full table filesort",
                    description="MySQL evaluates RAND() per row and sorts the entire table.",
                    recommendation="Sample by primary key range or pre-computed random keys.",
                )
            )

    # Calculate score
    penalty = sum(SEVERITY_PENALTY.get(f.severity, 0) for f in findings)
    score = max(0, min(100, 100 - penalty))
    grade = "A" if score >= 90 else "B" if score >= 78 else "C" if score >= 62 else "D" if score >= 45 else "F"

    # Complexity classification
    complexity_points = (
        len(parsed.tables)
        + len(parsed.joins) * 2
        + len(parsed.ctes) * 2
        + (3 if parsed.has_window_functions else 0)
        + (3 if parsed.has_subquery else 0)
        + (2 if parsed.has_union else 0)
        + parsed.max_paren_depth
    )
    complexity = "LOW" if complexity_points <= 4 else ("MEDIUM" if complexity_points <= 11 else "HIGH")

    critical_high = sum(1 for f in findings if f.severity in ("CRITICAL", "HIGH"))
    if not findings:
        summary = f"Clean {get_dialect_profile(target).display_name} {parsed.statement_type} query with no issues detected (Score: {score}/100)."
    else:
        summary = (
            f"Reviewed {get_dialect_profile(target).display_name} {parsed.statement_type} query: "
            f"{len(findings)} finding(s) ({critical_high} critical/high), quality score {score}/100 (Grade {grade})."
        )

    metrics = {
        "statement_type": parsed.statement_type,
        "is_read_only": parsed.is_read_only,
        "table_count": len([t for t in parsed.tables if not t.is_cte]),
        "cte_count": len(parsed.ctes),
        "join_count": len(parsed.joins),
        "function_count": len(parsed.functions),
        "max_nesting_depth": parsed.max_paren_depth,
        "token_count": len(parsed.tokens),
        "has_window_functions": parsed.has_window_functions,
        "has_subquery": parsed.has_subquery,
    }

    return ReviewReport(
        dialect=target.value,
        detected_dialect=parsed.detected_dialect.value,
        quality_score=score,
        grade=grade,
        complexity_level=complexity,
        summary=summary,
        findings=findings,
        metrics=metrics,
    )


def understand_sql(sql: str, dialect: str | SQLDialect | None = None) -> dict[str, Any]:
    """Produce a structured semantic explanation of what a SQL query does."""
    parsed = parse_sql(sql)
    target = SQLDialect.parse(dialect) if dialect else parsed.detected_dialect
    profile = get_dialect_profile(target)

    base_tables = [t for t in parsed.tables if not t.is_cte]
    table_names = [f"{t.full_name}" + (f" (alias `{t.alias}`)" if t.alias else "") for t in base_tables]

    steps: list[str] = []
    if parsed.has_locking_modifier:
        steps.append("Applies a Teradata LOCKING modifier to control table/row lock acquisition before execution.")
    if parsed.ctes:
        steps.append(f"Defines {len(parsed.ctes)} Common Table Expression(s) (CTE): {', '.join(parsed.ctes)}.")

    if parsed.statement_type == "SELECT":
        proj = "all columns (SELECT *)" if parsed.has_select_star else f"{len(parsed.select_columns)} projected expression(s)"
        src = ", ".join(table_names) if table_names else "no table source (expression evaluation)"
        steps.append(f"Reads {proj} from {src}.")
        if parsed.joins:
            join_desc = ", ".join(f"{j.join_type} JOIN {j.table.full_name}" for j in parsed.joins)
            steps.append(f"Combines datasets via {len(parsed.joins)} join(s): {join_desc}.")
        if parsed.has_where:
            steps.append("Filters input rows using a WHERE predicate.")
        if parsed.has_group_by:
            steps.append("Aggregates rows with GROUP BY" + (" and post-filters groups with HAVING." if parsed.has_having else "."))
        if parsed.has_window_functions:
            steps.append("Computes analytic/window functions using OVER (...).")
        if parsed.has_qualify:
            steps.append("Applies Teradata QUALIFY to filter analytic window function outputs.")
        if parsed.has_union:
            steps.append("Combines multiple result sets with " + ("UNION ALL." if parsed.has_union_all else "UNION (deduplicating rows)."))
        if parsed.has_order_by:
            steps.append("Sorts the output rows with ORDER BY.")
        if parsed.has_limit_or_top:
            steps.append("Caps the number of returned rows via TOP / LIMIT / FETCH FIRST / SAMPLE.")
    else:
        tgt = table_names[0] if table_names else "target object"
        steps.append(f"Executes a {parsed.statement_type} operation targeting {tgt}.")
        if parsed.has_where:
            steps.append("Scopes the modification using a WHERE filter.")
        elif parsed.statement_type in ("UPDATE", "DELETE"):
            steps.append("WARNING: No WHERE clause present — affects all rows in the target table.")

    return {
        "dialect": target.value,
        "dialect_name": profile.display_name,
        "detected_dialect": parsed.detected_dialect.value,
        "dialect_scores": parsed.dialect_scores,
        "dialect_signals": parsed.dialect_signals,
        "statement_type": parsed.statement_type,
        "is_read_only": parsed.is_read_only,
        "ctes": parsed.ctes,
        "tables": [{"name": t.name, "schema": t.schema, "alias": t.alias, "is_cte": t.is_cte} for t in parsed.tables],
        "joins": [{"type": j.join_type, "table": j.table.full_name, "has_on": j.has_on_or_using} for j in parsed.joins],
        "select_columns": parsed.select_columns,
        "functions": parsed.functions,
        "hints": parsed.hints,
        "execution_flow": steps,
        "summary": " ".join(steps),
    }
