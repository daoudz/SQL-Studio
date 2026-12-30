"""Dialect-Aware SQL Optimizer & Rewriter for Oracle, Teradata, MSSQL, MySQL, and SQLite."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any

from sql_engine.dialects import SQLDialect
from sql_engine.formatter import format_sql
from sql_engine.masking import (
    extract_balanced_parens,
    mask_sql_literals_and_comments,
    unmask_sql,
)
from sql_engine.parser import TableRef, parse_sql
from sql_engine.reviewer import review_sql


@dataclass
class OptimizationChange:
    rule_id: str
    title: str
    impact: str  # "HIGH", "MEDIUM", "LOW"
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "title": self.title,
            "impact": self.impact,
            "explanation": self.explanation,
        }


@dataclass
class OptimizationResult:
    dialect: str
    original_sql: str
    optimized_sql: str
    changed: bool
    changes: list[OptimizationChange] = field(default_factory=list)
    advisories: list[str] = field(default_factory=list)
    index_recommendations: list[str] = field(default_factory=list)
    before_score: int = 0
    after_score: int = 0
    diff: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "dialect": self.dialect,
            "original_sql": self.original_sql,
            "optimized_sql": self.optimized_sql,
            "changed": self.changed,
            "changes": [c.to_dict() for c in self.changes],
            "advisories": self.advisories,
            "index_recommendations": self.index_recommendations,
            "before_score": self.before_score,
            "after_score": self.after_score,
            "diff": self.diff,
        }


def _date_literal(dialect: SQLDialect, date_str: str) -> str:
    if dialect in (SQLDialect.ORACLE, SQLDialect.TERADATA):
        return f"DATE '{date_str}'"
    return f"'{date_str}'"


def _rewrite_not_in_subqueries(
    masked_sql: str,
    outer_tables: list[TableRef],
) -> tuple[str, int]:
    """Safely rewrite `outer_col NOT IN (SELECT inner_col FROM inner_tbl [WHERE ...])` to NULL-safe NOT EXISTS."""
    # Find `<col> NOT IN (` and extract balanced inner SELECT cleanly
    head_re = re.compile(r"\b([a-zA-Z_][\w.]*)\s+NOT\s+IN\s*\(", re.IGNORECASE)
    inner_re = re.compile(
        r"^\s*SELECT\s+(?:DISTINCT\s+)?([a-zA-Z_][\w.]*)\s+FROM\s+([a-zA-Z_][\w.\[\]`\"]+)"
        r"(?:\s+(?:AS\s+)?(?!WHERE\b)([a-zA-Z_]\w*))?"
        r"(?:\s+WHERE\s+([\s\S]+?))?\s*$",
        re.IGNORECASE,
    )

    out_parts: list[str] = []
    pos = 0
    count = 0

    for m in head_re.finditer(masked_sql):
        if m.start() < pos:
            continue
        open_paren_idx = m.end() - 1
        close_paren_idx = extract_balanced_parens(masked_sql, open_paren_idx)
        if close_paren_idx is None:
            continue

        inner_body = masked_sql[open_paren_idx + 1 : close_paren_idx]
        im = inner_re.match(inner_body)
        if not im:
            continue

        # Skip complex subqueries with GROUP BY / UNION / HAVING / ORDER BY / LIMIT
        if re.search(r"\b(?:GROUP\s+BY|HAVING|UNION|INTERSECT|EXCEPT|MINUS|ORDER\s+BY|LIMIT|FETCH)\b", inner_body, re.IGNORECASE):
            continue

        outer_col = m.group(1)
        inner_col = im.group(1)
        inner_tbl = im.group(2)
        inner_alias = im.group(3)
        inner_where = im.group(4)

        # Ensure outer_col is properly qualified so it never resolves to the inner table!
        qualified_outer_col = outer_col
        if "." not in outer_col:
            # Find outer base tables excluding the subquery table if it only appears inside the subquery
            if len(outer_tables) >= 1:
                primary_outer = outer_tables[0]
                outer_qual = primary_outer.alias or primary_outer.name
                # Only qualify unambiguously if primary outer table is distinct from inner_tbl or aliased
                if len(outer_tables) == 1 or outer_qual.lower() != inner_tbl.split(".")[-1].lower():
                    qualified_outer_col = f"{outer_qual}.{outer_col}"
                else:
                    continue
            else:
                continue

        # Choose a non-colliding inner alias
        outer_quals = {
            (t.alias or t.name).lower()
            for t in outer_tables
        }
        if not inner_alias:
            cand = "sub_excl"
            if cand in outer_quals:
                cand = "sub_excl_1"
            inner_alias = cand

        inner_col_ref = inner_col if "." in inner_col else f"{inner_alias}.{inner_col}"
        extra = f" AND ({inner_where.strip()})" if inner_where else ""
        replacement = (
            f"NOT EXISTS (SELECT 1 FROM {inner_tbl} {inner_alias} "
            f"WHERE {inner_col_ref} = {qualified_outer_col}{extra})"
        )

        out_parts.append(masked_sql[pos : m.start()])
        out_parts.append(replacement)
        pos = close_paren_idx + 1
        count += 1

    if count == 0:
        return masked_sql, 0

    out_parts.append(masked_sql[pos:])
    return "".join(out_parts), count


def optimize_sql(
    sql: str,
    dialect: str | SQLDialect = SQLDialect.MSSQL,
    schema_tables: dict[str, list[str]] | None = None,
    add_teradata_access_lock: bool = False,
) -> OptimizationResult:
    """Optimize a SQL query with semantically safe dialect-specific rewrites and tuning recommendations."""
    target = SQLDialect.parse(dialect)
    before_review = review_sql(sql, dialect=target, schema_tables=schema_tables)
    parsed = parse_sql(sql)

    # Mask string literals and comments so no rewrite rule ever corrupts string contents
    current, masks = mask_sql_literals_and_comments(sql.strip())
    changes: list[OptimizationChange] = []
    advisories: list[str] = []
    index_recs: list[str] = []

    # 1. Teradata shorthand SEL -> SELECT
    if re.match(r"^\s*SEL\b", current, re.IGNORECASE):
        current = re.sub(r"^\s*SEL\b", "SELECT", current, count=1, flags=re.IGNORECASE)
        changes.append(
            OptimizationChange(
                rule_id="OPT_TD_SEL",
                title="Normalized Teradata SEL shorthand to ANSI SELECT",
                impact="LOW",
                explanation="Standardized shorthand keyword for readability and cross-tool compatibility.",
            )
        )

    # 2. Schema-aware SELECT * expansion (when unambiguous single base table is present)
    base_tables_all = [t for t in parsed.tables if not t.is_cte and t.name.upper() != "DUAL"]
    if parsed.has_select_star and schema_tables and len(base_tables_all) == 1 and not parsed.ctes:
        tref = base_tables_all[0]
        matched_cols: list[str] | None = None
        for tbl_name, cols in schema_tables.items():
            if tbl_name.lower() == tref.full_name.lower() or tbl_name.split(".")[-1].lower() == tref.name.lower():
                matched_cols = cols
                break
        if matched_cols:
            def _expand_star_match(m: re.Match[str]) -> str:
                lead = m.group(1)
                explicit_qual = m.group(2)
                qual = explicit_qual or tref.alias
                prefix = f"{qual}." if qual else ""
                col_list = ", ".join(f"{prefix}{c}" for c in matched_cols)
                return f"{lead}{col_list}"

            new_sql, count = re.subn(
                r"(\bSELECT\s+(?:DISTINCT\s+)?(?:TOP\s+\(?\d+\)?\s+)?)(?:([a-zA-Z_]\w*)\.)?\*",
                _expand_star_match,
                current,
                count=1,
                flags=re.IGNORECASE,
            )
            if count > 0 and new_sql != current:
                current = new_sql
                changes.append(
                    OptimizationChange(
                        rule_id="OPT_EXPAND_STAR",
                        title=f"Expanded SELECT * to {len(matched_cols)} explicit columns",
                        impact="MEDIUM",
                        explanation="Explicit column projection enables covering index usage, reduces I/O/spool width, and prevents schema-drift bugs.",
                    )
                )

    # 3. Non-SARGable YEAR(col) = YYYY -> half-open date range
    def _replace_year(m: re.Match[str]) -> str:
        col = m.group(1)
        yr = int(m.group(2))
        start = _date_literal(target, f"{yr}-01-01")
        end = _date_literal(target, f"{yr + 1}-01-01")
        return f"({col} >= {start} AND {col} < {end})"

    new_sql, cnt = re.subn(
        r"\bYEAR\s*\(\s*([a-zA-Z_][\w.]*)\s*\)\s*=\s*(\d{4})\b",
        _replace_year,
        current,
        flags=re.IGNORECASE,
    )
    if cnt > 0:
        current = new_sql
        changes.append(
            OptimizationChange(
                rule_id="OPT_SARG_YEAR",
                title="Rewrote non-SARGable YEAR(col) = YYYY to index-friendly range predicate",
                impact="HIGH",
                explanation="Replacing YEAR(col) = N with col >= Jan 1 AND col < next Jan 1 allows B-Tree index seeks and partition pruning.",
            )
        )

    # 4. Oracle TRUNC(col) = DATE 'YYYY-MM-DD' or TO_DATE('YYYY-MM-DD', 'YYYY-MM-DD') -> SARGable range
    # Note: string literals inside DATE '...' or TO_DATE(...) are masked as __SQLMASKn__
    def _replace_trunc(m: re.Match[str]) -> str:
        col = m.group(1)
        date_expr = m.group(2).strip()
        if target == SQLDialect.ORACLE:
            return f"({col} >= {date_expr} AND {col} < {date_expr} + 1)"
        return m.group(0)

    if target == SQLDialect.ORACLE:
        new_sql, cnt = re.subn(
            r"\bTRUNC\s*\(\s*([a-zA-Z_][\w.]*)\s*\)\s*=\s*(TO_DATE\s*\([^)]+\)|DATE\s+__SQLMASK\d+__)",
            _replace_trunc,
            current,
            flags=re.IGNORECASE,
        )
        if cnt > 0:
            current = new_sql
            changes.append(
                OptimizationChange(
                    rule_id="OPT_ORA_TRUNC",
                    title="Rewrote Oracle TRUNC(col) = date to SARGable half-open range",
                    impact="HIGH",
                    explanation="Avoids disabling standard B-Tree indexes on date/timestamp columns in Oracle.",
                )
            )

    # 5. Oracle ROWNUM <= N combined with ORDER BY -> FETCH FIRST N ROWS ONLY
    if target == SQLDialect.ORACLE and parsed.has_rownum and parsed.has_order_by:
        rn_match = re.search(
            r"(\bAND\s+)?\bROWNUM\s*<=\s*(\d+)(\s+AND\b)?",
            current,
            flags=re.IGNORECASE,
        )
        if rn_match and not re.search(r"\bFETCH\s+FIRST\b", current, re.IGNORECASE):
            limit_n = rn_match.group(2)
            has_lead_and = bool(rn_match.group(1))
            has_trail_and = bool(rn_match.group(3))
            if has_lead_and and has_trail_and:
                cleaned = current[: rn_match.start()] + "AND" + current[rn_match.end() :]
            elif has_lead_and or has_trail_and:
                cleaned = current[: rn_match.start()] + current[rn_match.end() :]
            else:
                cleaned = re.sub(r"\bWHERE\s+ROWNUM\s*<=\s*\d+\b", "", current, count=1, flags=re.IGNORECASE)
            cleaned = cleaned.rstrip().rstrip(";") + f"\nFETCH FIRST {limit_n} ROWS ONLY"
            current = cleaned
            changes.append(
                OptimizationChange(
                    rule_id="OPT_ORA_ROWNUM",
                    title=f"Replaced buggy Oracle ROWNUM <= {limit_n} with FETCH FIRST {limit_n} ROWS ONLY",
                    impact="HIGH",
                    explanation="ROWNUM filters rows BEFORE ORDER BY executes. Oracle 12c+ FETCH FIRST applies after sorting and enables top-N stopkey optimization.",
                )
            )

    # 6. Oracle NVL(a, b) -> COALESCE(a, b) for short-circuit evaluation
    if target == SQLDialect.ORACLE and re.search(r"\bNVL\s*\(", current, re.IGNORECASE):
        new_sql, cnt = re.subn(r"\bNVL\s*\(", "COALESCE(", current, flags=re.IGNORECASE)
        if cnt > 0:
            current = new_sql
            changes.append(
                OptimizationChange(
                    rule_id="OPT_ORA_NVL",
                    title="Replaced NVL() with short-circuiting ANSI COALESCE()",
                    impact="LOW",
                    explanation="COALESCE short-circuits evaluation of the fallback argument and improves ANSI SQL portability.",
                )
            )

    # 7. Redundant DISTINCT with GROUP BY
    if parsed.has_distinct and parsed.has_group_by:
        new_sql, cnt = re.subn(r"\bSELECT\s+DISTINCT\b", "SELECT", current, count=1, flags=re.IGNORECASE)
        if cnt > 0:
            current = new_sql
            changes.append(
                OptimizationChange(
                    rule_id="OPT_REDUNDANT_DISTINCT",
                    title="Removed redundant DISTINCT from GROUP BY query",
                    impact="MEDIUM",
                    explanation="GROUP BY already produces unique groups; removing DISTINCT avoids an unnecessary sort/hash stage.",
                )
            )

    # 8. Simple NOT IN (SELECT sub_col FROM sub_tbl [WHERE ...]) -> NULL-safe NOT EXISTS
    new_sql, cnt = _rewrite_not_in_subqueries(current, base_tables_all)
    if cnt > 0:
        current = new_sql
        changes.append(
            OptimizationChange(
                rule_id="OPT_NOT_IN_TO_EXISTS",
                title="Rewrote NOT IN (SELECT ...) to NULL-safe NOT EXISTS",
                impact="HIGH",
                explanation="Prevents NULL-trap empty result bugs and enables anti-semi-join execution plans (crucial in Oracle, MSSQL, and Teradata).",
            )
        )

    # 9. MSSQL WITH (NOLOCK) removal / warning
    if target == SQLDialect.MSSQL and parsed.has_nolock:
        new_sql, cnt = re.subn(r"\s*WITH\s*\(\s*NOLOCK\s*\)", "", current, flags=re.IGNORECASE)
        if cnt > 0:
            current = new_sql
            changes.append(
                OptimizationChange(
                    rule_id="OPT_MSSQL_NOLOCK",
                    title="Removed unsafe WITH (NOLOCK) hint",
                    impact="MEDIUM",
                    explanation="Eliminates dirty-read and phantom-row corruption risks; enable Read Committed Snapshot Isolation (RCSI) at the DB level instead.",
                )
            )

    # 10. Teradata optional LOCKING ROW FOR ACCESS prefix for reporting SELECT
    if target == SQLDialect.TERADATA and add_teradata_access_lock and parsed.statement_type == "SELECT" and not parsed.has_locking_modifier:
        current = "LOCKING ROW FOR ACCESS\n" + current
        changes.append(
            OptimizationChange(
                rule_id="OPT_TD_LOCKING",
                title="Added Teradata LOCKING ROW FOR ACCESS modifier",
                impact="MEDIUM",
                explanation="Prevents analytical SELECT queries from holding READ locks that block concurrent ETL loads.",
            )
        )

    # 11. Strip redundant tautology WHERE 1=1 AND ...
    new_sql, cnt = re.subn(r"\bWHERE\s+1\s*=\s*1\s+AND\s+", "WHERE ", current, flags=re.IGNORECASE)
    if cnt > 0:
        current = new_sql
        changes.append(
            OptimizationChange(
                rule_id="OPT_CLEAN_TAUTOLOGY",
                title="Removed redundant WHERE 1=1 AND boilerplate",
                impact="LOW",
                explanation="Simplifies predicate tree for cleaner query plan inspection.",
            )
        )

    # Restore string literals and comments BEFORE advisory regexes & formatting
    restored = unmask_sql(current, masks)

    # 12. Advisories (non-rewriting recommendations that preserve semantics)
    if parsed.has_union and not parsed.has_union_all:
        advisories.append("Consider replacing UNION with UNION ALL if duplicate elimination is unnecessary (avoids sort/hash dedup).")
    if re.search(r"\bLIKE\s+N?'%", restored, re.IGNORECASE):
        advisories.append("Leading wildcard LIKE '%...' prevents B-Tree index seek; evaluate full-text indexing or prefix search.")
    if parsed.has_oracle_outer_join:
        advisories.append("Legacy Oracle (+) outer join detected; refactor to ANSI LEFT/RIGHT OUTER JOIN for clarity and full-outer support.")

    # 13. Index / Statistics recommendations from WHERE predicates (on masked SQL so strings are ignored)
    where_match = re.search(
        r"\bWHERE\b([\s\S]*?)(?:\bGROUP\s+BY\b|\bORDER\s+BY\b|\bHAVING\b|\bQUALIFY\b|\bLIMIT\b|\bFETCH\b|$)",
        current,
        re.IGNORECASE,
    )
    if where_match and base_tables_all:
        where_body = where_match.group(1)
        filter_cols = list(
            dict.fromkeys(
                re.findall(r"\b(?:[a-zA-Z_]\w*\.)?([a-zA-Z_]\w*)\s*(?:=|>=|<=|>|<|IN\b|BETWEEN\b)", where_body, re.IGNORECASE)
            )
        )
        filter_cols = [
            c
            for c in filter_cols
            if c.upper() not in {"AND", "OR", "NOT", "NULL", "TRUE", "FALSE", "CASE", "WHEN", "THEN", "ELSE", "END"}
            and not c.startswith("__SQLMASK")
        ]
        if filter_cols:
            primary_tbl = base_tables_all[0].full_name
            cols_str = ", ".join(filter_cols[:3])
            if target == SQLDialect.TERADATA:
                index_recs.append(f"COLLECT STATISTICS ON {primary_tbl} COLUMN ({cols_str});")
            else:
                idx_name = f"IX_{base_tables_all[0].name}_{'_'.join(filter_cols[:2])}"
                index_recs.append(f"CREATE INDEX {idx_name} ON {primary_tbl} ({cols_str});")

    formatted = format_sql(restored)
    original_formatted = format_sql(sql)
    changed = formatted.strip() != original_formatted.strip() or len(changes) > 0

    after_review = review_sql(formatted, dialect=target, schema_tables=schema_tables)
    diff = "\n".join(
        difflib.unified_diff(
            original_formatted.splitlines(),
            formatted.splitlines(),
            fromfile="original.sql",
            tofile="optimized.sql",
            lineterm="",
        )
    )

    return OptimizationResult(
        dialect=target.value,
        original_sql=sql,
        optimized_sql=formatted,
        changed=changed,
        changes=changes,
        advisories=advisories,
        index_recommendations=index_recs,
        before_score=before_review.quality_score,
        after_score=after_review.quality_score,
        diff=diff,
    )
