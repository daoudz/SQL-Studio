"""Deterministic-First SQL Repair Loop, Confidence Calibration, Abstention & Rationale Grounding."""

from __future__ import annotations

import calendar
import difflib
import re
from dataclasses import dataclass, field
from typing import Any

from sql_engine.dialects import SQLDialect
from sql_engine.formatter import format_sql
from sql_engine.masking import mask_sql_literals_and_comments, unmask_sql
from sql_engine.parser import parse_sql
from sql_engine.transpiler import transpile_sql
from sql_engine.validator import ValidationIssue, validate_sql


_UNANCHORED_DATE_PHRASES: tuple[str, ...] = (
    r"\bthat\s+period\b",
    r"\bthose\s+dates\b",
    r"\bthe\s+selected\s+(?:range|period|dates)\b",
    r"\bbetween\s+the\s+two\s+dates\b",
    r"\bfor\s+the\s+period\b",
    r"\bcompare\s+the\s+two\s+periods\b",
    r"\bspecified\s+date\s+range\b",
)

_GENERIC_UNGROUNDED_PROMPT_RE = re.compile(
    r"^\s*(?:show|get|list|select|find|give\s+me|fetch|count)?\s*(?:all|top\s+\d+|the)?\s*"
    r"(?:records|rows|data|entries|stuff|things|everything|info|information)\s*[?.!]*\s*$",
    re.IGNORECASE,
)


@dataclass
class RepairRoundLog:
    round_num: int
    strategy: str
    trigger_codes: list[str]
    actions: list[str]
    before_valid: bool
    after_valid: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round_num,
            "strategy": self.strategy,
            "trigger_codes": self.trigger_codes,
            "actions": self.actions,
            "before_valid": self.before_valid,
            "after_valid": self.after_valid,
        }


@dataclass
class ConfidenceAssessment:
    score: float
    abstained: bool
    abstain_reason: str | None
    clarifying_questions: list[str] = field(default_factory=list)
    breakdown: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "confidence": self.score,
            "abstained": self.abstained,
            "abstain_reason": self.abstain_reason,
            "clarifying_questions": self.clarifying_questions,
            "confidence_breakdown": self.breakdown,
        }


def build_repair_instructions(issues: list[ValidationIssue]) -> list[dict[str, Any]]:
    """Convert validator issues into structured repair instructions for deterministic or neural repair."""
    instructions: list[dict[str, Any]] = []
    for issue in issues:
        if issue.severity == "INFO":
            continue
        if issue.code.startswith("DAT"):
            action = "fix_date_literal"
        elif issue.code.startswith("DIA_"):
            action = "swap_dialect_construct"
        elif issue.code in ("SCH002", "SCH003", "SCH004"):
            action = "relink_column_or_alias"
        elif issue.code == "SCH001":
            action = "relink_table"
        elif issue.code == "PROJ001":
            action = "deduplicate_projection"
        else:
            action = "rewrite_syntax"
        instructions.append(
            {
                "code": issue.code,
                "severity": issue.severity,
                "category": issue.category,
                "action": action,
                "line": issue.line,
                "message": issue.message,
                "suggestion": issue.suggestion,
            }
        )
    return instructions


def _fix_date_literals(sql: str, dialect: SQLDialect) -> tuple[str, list[str]]:
    """Deterministically repair unambiguously fixable malformed date literals (e.g. '2025--31', '2025-1-5', Feb 30)."""
    actions: list[str] = []
    out = sql

    # 1. Missing month like '2025--31' -> '2025-12-31' or '2025--01' -> '2025-01-01'
    def _repl_missing_month(m: re.Match[str]) -> str:
        yr = int(m.group(1))
        day = int(m.group(2))
        if day == 31:
            fixed = f"'{yr:04d}-12-31'"
        elif day == 1:
            fixed = f"'{yr:04d}-01-01'"
        elif 1 <= day <= 28:
            fixed = f"'{yr:04d}-01-{day:02d}'"
        else:
            return m.group(0)
        actions.append(f"Repaired malformed date literal {m.group(0)} -> {fixed}.")
        return fixed

    out = re.sub(r"'(\d{4})--(\d{1,2})'", _repl_missing_month, out)

    # 2. Zero-pad single-digit month/day or clamp out-of-range calendar day (e.g. 2025-02-30 -> 2025-02-28)
    #    Intentionally do NOT guess when month > 12 or month == 0 (truly ambiguous!).
    def _repl_ymd(m: re.Match[str]) -> str:
        yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if mo < 1 or mo > 12 or dy < 1:
            return m.group(0)
        max_day = calendar.monthrange(yr, mo)[1]
        clamped_dy = min(dy, max_day)
        fixed = f"'{yr:04d}-{mo:02d}-{clamped_dy:02d}'"
        if fixed != m.group(0):
            actions.append(f"Normalized/clamped date literal {m.group(0)} -> {fixed}.")
        return fixed

    out = re.sub(r"'(\d{4})-(\d{1,2})-(\d{1,2})'", _repl_ymd, out)

    # 3. Slash date 'YYYY/MM/DD' -> ANSI DATE 'YYYY-MM-DD' (Oracle/Teradata) or 'YYYY-MM-DD'
    def _repl_slash(m: re.Match[str]) -> str:
        yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if mo < 1 or mo > 12 or dy < 1:
            return m.group(0)
        max_day = calendar.monthrange(yr, mo)[1]
        clamped_dy = min(dy, max_day)
        iso = f"{yr:04d}-{mo:02d}-{clamped_dy:02d}"
        repl = f"DATE '{iso}'" if dialect in (SQLDialect.ORACLE, SQLDialect.TERADATA) else f"'{iso}'"
        actions.append(f"Converted slash date {m.group(0)} -> {repl}.")
        return repl

    out = re.sub(r"'(\d{4})/(\d{1,2})/(\d{1,2})'", _repl_slash, out)
    # Deduplicate accidental DATE DATE '...'
    out = re.sub(r"\bDATE\s+DATE\s+'", "DATE '", out, flags=re.IGNORECASE)
    return out, actions


def _rewrite_two_arg_call(
    text: str,
    func_name: str,
    replacer: Any,
) -> tuple[str, list[str]]:
    """Rewrite `FUNC_NAME(arg1, arg2)` handling arbitrary nested parentheses inside arg1/arg2."""
    actions: list[str] = []
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(", re.IGNORECASE)
    pos = 0
    out_parts: list[str] = []
    while True:
        m = pat.search(text, pos)
        if not m:
            out_parts.append(text[pos:])
            break
        out_parts.append(text[pos : m.start()])
        start_args = m.end()
        depth = 1
        comma_idx = -1
        i = start_args
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 1 and comma_idx == -1:
                comma_idx = i
            i += 1
        if depth != 0 or comma_idx == -1:
            out_parts.append(text[m.start() : i])
            pos = i
            continue
        arg1 = text[start_args:comma_idx].strip()
        arg2 = text[comma_idx + 1 : i - 1].strip()
        replacement, note = replacer(arg1, arg2, text[m.start() : i])
        out_parts.append(replacement)
        if note:
            actions.append(note)
        pos = i
    return "".join(out_parts), actions


def _swap_dialect_functions(sql: str, dialect: SQLDialect) -> tuple[str, list[str]]:
    """Swap wrong-dialect functions and clauses using deterministic dialect mappings."""
    actions: list[str] = []
    out, masks = mask_sql_literals_and_comments(sql)

    # 1. DATE_FORMAT(col_expr, fmt) -> target dialect equivalent (supports nested parens!)
    def _repl_date_format(col_expr: str, fmt_mask: str, original: str) -> tuple[str, str | None]:
        raw_fmt = masks.get(fmt_mask, fmt_mask)
        is_ym = "%y-%m" in raw_fmt.lower() or "yyyy-mm" in raw_fmt.lower()
        if dialect == SQLDialect.TERADATA:
            repl = f"TRUNC({col_expr}, 'MM')" if is_ym else f"CAST({col_expr} AS VARCHAR(20))"
        elif dialect == SQLDialect.ORACLE:
            repl = f"TO_CHAR({col_expr}, 'YYYY-MM')" if is_ym else f"TO_CHAR({col_expr}, 'YYYY-MM-DD')"
        elif dialect == SQLDialect.MSSQL:
            repl = f"CONVERT(VARCHAR(7), {col_expr}, 120)" if is_ym else f"CONVERT(VARCHAR(10), {col_expr}, 120)"
        elif dialect == SQLDialect.SQLITE:
            repl = f"strftime('%Y-%m', {col_expr})" if is_ym else f"strftime('%Y-%m-%d', {col_expr})"
        else:
            return original, None
        return repl, f"Replaced MySQL DATE_FORMAT() with {dialect.value}-native {repl}."

    if dialect != SQLDialect.MYSQL and re.search(r"\bDATE_FORMAT\s*\(", out, re.IGNORECASE):
        out, df_acts = _rewrite_two_arg_call(out, "DATE_FORMAT", _repl_date_format)
        actions.extend(df_acts)

    # 2. STR_TO_DATE(expr, fmt) -> target dialect equivalent (supports nested parens!)
    def _repl_str_to_date(expr: str, _fmt_mask: str, original: str) -> tuple[str, str | None]:
        if dialect in (SQLDialect.ORACLE, SQLDialect.TERADATA):
            return f"TO_DATE({expr}, 'YYYY-MM-DD')", f"Replaced MySQL STR_TO_DATE() with {dialect.value} TO_DATE()."
        if dialect == SQLDialect.MSSQL:
            return f"TRY_CAST({expr} AS DATE)", "Replaced MySQL STR_TO_DATE() with MSSQL TRY_CAST(... AS DATE)."
        if dialect == SQLDialect.SQLITE:
            return f"date({expr})", "Replaced MySQL STR_TO_DATE() with SQLite date()."
        return original, None

    if dialect != SQLDialect.MYSQL and re.search(r"\bSTR_TO_DATE\s*\(", out, re.IGNORECASE):
        out, std_acts = _rewrite_two_arg_call(out, "STR_TO_DATE", _repl_str_to_date)
        actions.extend(std_acts)

    restored = unmask_sql(out, masks)

    # 3. Delegate standard cross-dialect rewrites (NVL/ISNULL/IFNULL, LIMIT/TOP/FETCH FIRST, QUALIFY, SYSDATE/GETDATE)
    #    to transpile_sql across detected dialect and any remaining contrasting dialects.
    parsed = parse_sql(restored)
    cand_order: list[SQLDialect] = []
    if parsed.detected_dialect != dialect:
        cand_order.append(parsed.detected_dialect)
    for src_cand in (SQLDialect.MYSQL, SQLDialect.ORACLE, SQLDialect.MSSQL, SQLDialect.TERADATA):
        if src_cand != dialect and src_cand not in cand_order:
            cand_order.append(src_cand)

    for src_cand in cand_order:
        tr = transpile_sql(restored, source_dialect=src_cand, target_dialect=dialect, pretty=False)
        if tr.translated_sql.strip() != restored.strip():
            restored = tr.translated_sql
            actions.extend(tr.transformations)

    return restored, actions


def _relink_columns_and_aliases(
    sql: str,
    schema_tables: dict[str, list[str]],
    issues: list[ValidationIssue],
) -> tuple[str, list[str]]:
    """Deterministically re-link mismatched qualified aliases (e.g. e.department_name -> d.department_name) or typos."""
    actions: list[str] = []
    parsed = parse_sql(sql)
    if not parsed.tables:
        return sql, actions

    known_full = {k.lower(): cols for k, cols in schema_tables.items()}
    known_short = {k.split(".")[-1].lower(): cols for k, cols in schema_tables.items()}

    # Map declared aliases/tables in the query -> their real schema columns
    query_alias_cols: dict[str, list[str]] = {}
    for tref in parsed.tables:
        if tref.is_cte or tref.name.upper() == "DUAL":
            continue
        cols = known_full.get(tref.full_name.lower()) or known_short.get(tref.name.lower())
        if cols:
            ref_name = tref.alias or tref.name
            query_alias_cols[ref_name] = cols

    out, masks = mask_sql_literals_and_comments(sql)

    for issue in issues:
        if issue.code == "SCH002":
            # Parse "referenced as 'e.department_name'"
            m = re.search(r"referenced as '([A-Za-z_]\w*)\.([A-Za-z_]\w*)'", issue.message)
            if not m:
                continue
            bad_alias, bad_col = m.group(1), m.group(2)
            # Case A: column exists on ANOTHER already-joined table in the query!
            target_alias = None
            for alias_name, cols in query_alias_cols.items():
                if alias_name.lower() == bad_alias.lower():
                    continue
                if any(c.lower() == bad_col.lower() for c in cols):
                    target_alias = alias_name
                    break
            if target_alias:
                new_out = re.sub(
                    rf"\b{re.escape(bad_alias)}\.{re.escape(bad_col)}\b",
                    f"{target_alias}.{bad_col}",
                    out,
                    flags=re.IGNORECASE,
                )
                if new_out != out:
                    out = new_out
                    actions.append(f"Re-linked column qualifier {bad_alias}.{bad_col} -> {target_alias}.{bad_col}.")
                    continue
            # Case B: close typo on the same alias's table
            own_cols = next((cols for a, cols in query_alias_cols.items() if a.lower() == bad_alias.lower()), [])
            if own_cols:
                close = difflib.get_close_matches(bad_col.lower(), [c.lower() for c in own_cols], n=1, cutoff=0.72)
                if close:
                    real_col = next(c for c in own_cols if c.lower() == close[0])
                    new_out = re.sub(
                        rf"\b{re.escape(bad_alias)}\.{re.escape(bad_col)}\b",
                        f"{bad_alias}.{real_col}",
                        out,
                        flags=re.IGNORECASE,
                    )
                    if new_out != out:
                        out = new_out
                        actions.append(f"Re-linked column {bad_alias}.{bad_col} -> {bad_alias}.{real_col}.")

        elif issue.code == "SCH004":
            # Case A: aliased table referenced by base table name -> replace with declared alias
            m_aliased = re.search(
                r"Table '([A-Za-z_]\w*)' is aliased as '([A-Za-z_]\w*)';.*in '([A-Za-z_]\w*)\.([A-Za-z_]\w*)'",
                issue.message,
            )
            if m_aliased:
                base_tbl, decl_alias, _, col_name = m_aliased.groups()
                new_out = re.sub(
                    rf"\b{re.escape(base_tbl)}\.{re.escape(col_name)}\b",
                    f"{decl_alias}.{col_name}",
                    out,
                    flags=re.IGNORECASE,
                )
                if new_out != out:
                    out = new_out
                    actions.append(f"Replaced shadowed table qualifier {base_tbl}.{col_name} -> {decl_alias}.{col_name}.")
                continue
            m = re.search(r"in '([A-Za-z_]\w*)\.([A-Za-z_]\w*)'", issue.message)
            if not m:
                continue
            unk_alias, col_name = m.group(1), m.group(2)
            owners = [a for a, cols in query_alias_cols.items() if any(c.lower() == col_name.lower() for c in cols)]
            if len(owners) == 1:
                new_out = re.sub(
                    rf"\b{re.escape(unk_alias)}\.{re.escape(col_name)}\b",
                    f"{owners[0]}.{col_name}",
                    out,
                    flags=re.IGNORECASE,
                )
                if new_out != out:
                    out = new_out
                    actions.append(f"Re-linked unknown alias {unk_alias}.{col_name} -> {owners[0]}.{col_name}.")

        elif issue.code == "SCH003":
            m = re.search(r"Column '([A-Za-z_]\w*)' was not found", issue.message)
            if not m:
                continue
            bad_col = m.group(1)
            all_cols = [c for cols in query_alias_cols.values() for c in cols]
            close = difflib.get_close_matches(bad_col.lower(), [c.lower() for c in all_cols], n=1, cutoff=0.75)
            if close:
                real_col = next(c for c in all_cols if c.lower() == close[0])
                new_out = re.sub(rf"(?<!\.)\b{re.escape(bad_col)}\b", real_col, out, flags=re.IGNORECASE)
                if new_out != out:
                    out = new_out
                    actions.append(f"Re-linked unqualified column {bad_col} -> {real_col}.")

    return unmask_sql(out, masks), actions


def _deduplicate_select_projections(sql: str) -> tuple[str, list[str]]:
    """Remove duplicate identical column projections from top-level SELECT."""
    m = re.match(r"^(\s*(?:LOCKING[\s\S]*?\bFOR\s+\w+\s+)?SELECT\s+(?:DISTINCT\s+)?(?:TOP\s*(?:\(\d+\)|\d+)\s+)?)([\s\S]+?)(\bFROM\b[\s\S]*)$", sql, re.IGNORECASE)
    if not m:
        return sql, []
    prefix, proj_str, rest = m.group(1), m.group(2), m.group(3)
    # Split projections at top-level commas
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in proj_str:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())

    seen: set[str] = set()
    kept: list[str] = []
    removed: list[str] = []
    for p in parts:
        norm = re.sub(r"\s+", " ", p).lower()
        if norm in seen:
            removed.append(p)
        else:
            seen.add(norm)
            kept.append(p)
    if not removed:
        return sql, []
    rebuilt = f"{prefix}{', '.join(kept)} {rest}"
    return rebuilt, [f"Removed duplicate SELECT projection(s): {', '.join(removed)}."]


def repair_sql_deterministic(
    sql: str,
    dialect: str | SQLDialect,
    issues: list[ValidationIssue],
    schema_tables: dict[str, list[str]] | None = None,
) -> tuple[str, list[str]]:
    """Apply deterministic validator-guided SQL repairs (date literal fix, dialect swap, column re-link, dedupe)."""
    target = SQLDialect.parse(dialect)
    current = sql
    all_actions: list[str] = []

    codes = {i.code for i in issues}
    if any(c.startswith("DAT") for c in codes):
        current, acts = _fix_date_literals(current, target)
        all_actions.extend(acts)

    if any(c.startswith("DIA_") for c in codes):
        current, acts = _swap_dialect_functions(current, target)
        all_actions.extend(acts)

    if schema_tables and any(c in ("SCH002", "SCH003", "SCH004") for c in codes):
        current, acts = _relink_columns_and_aliases(current, schema_tables, issues)
        all_actions.extend(acts)

    if "PROJ001" in codes:
        current, acts = _deduplicate_select_projections(current)
        all_actions.extend(acts)

    if all_actions:
        current = format_sql(current)
    return current, all_actions


def reconcile_rationale(final_sql: str, base_rationale: list[str], dialect: str) -> list[str]:
    """Ensure every rationale bullet is factually supported by final_sql (never claim a CTE/window function absent from SQL)."""
    if not final_sql or not final_sql.strip():
        return []
    parsed = parse_sql(final_sql)
    kept: list[str] = []

    for bullet in base_rationale:
        bl = bullet.lower()
        if (re.search(r"\bctes?\b", bl) or "common table expression" in bl) and not parsed.ctes:
            continue
        if ("window function" in bl or "row_number" in bl or "per-group ranking" in bl) and not parsed.has_window_functions:
            continue
        if "qualify" in bl and not parsed.has_qualify:
            continue
        if "locking row for access" in bl and not parsed.has_locking_modifier:
            continue
        if ("joined" in bl or "inner join" in bl or "left join" in bl) and not parsed.joins:
            continue
        if ("aggregated" in bl or "grouped by" in bl) and not parsed.has_group_by:
            continue
        if ("row limit" in bl or "top-" in bl) and not parsed.has_limit_or_top:
            continue
        if ("date range" in bl or "date predicate" in bl or "date bounds" in bl) and not parsed.has_where:
            continue
        kept.append(bullet)

    if kept:
        return kept

    # Build fresh factual rationale directly from the parsed final SQL
    factual: list[str] = []
    base_tbls = [t.full_name for t in parsed.tables if not t.is_cte]
    if parsed.ctes:
        factual.append(f"Used CTE(s) ({', '.join(parsed.ctes)}) for structured multi-step evaluation in {dialect}.")
    if parsed.has_window_functions:
        if parsed.has_qualify:
            factual.append("Used Teradata QUALIFY with analytic window function filtering.")
        else:
            factual.append(f"Used analytic window function(s) in {dialect}.")
    if parsed.joins:
        factual.append(f"Joined {', '.join(base_tbls)} using explicit ANSI JOIN.")
    elif base_tbls:
        if parsed.has_group_by:
            factual.append(f"Aggregated {', '.join(base_tbls)} with GROUP BY.")
        else:
            factual.append(f"Projected columns from {', '.join(base_tbls)} in {dialect}.")
    if parsed.has_where:
        factual.append("Applied WHERE filtering predicates.")
    if parsed.has_limit_or_top:
        factual.append(f"Applied {dialect}-idiomatic row limit.")
    return factual or [f"Generated validated {dialect} SQL query."]


def assess_confidence_and_abstain(
    prompt: str,
    final_sql: str,
    validation: dict[str, Any],
    schema_tables: dict[str, list[str]],
    *,
    link_margin: float,
    has_schema_match: bool,
    ambiguous_candidates: list[str],
    neural_validity_score: float | None = None,
    confidence_threshold: float = 0.55,
    allow_abstain: bool = True,
) -> ConfidenceAssessment:
    """Compute calibrated confidence score from validator result, schema-link margin, and neural validity head."""
    pl = (prompt or "").strip().lower()
    val_valid = bool(validation.get("valid", False))
    warn_count = int(validation.get("warning_count", 0))
    err_count = int(validation.get("error_count", 0))

    validator_score = (1.0 if warn_count == 0 else 0.85) if val_valid else 0.0
    schema_score = round(max(0.0, min(1.0, (0.45 + 0.55 * link_margin) if has_schema_match else 0.0)), 4)
    neural_score = round(float(neural_validity_score), 4) if neural_validity_score is not None else (0.85 if val_valid else 0.15)

    # Weighted blend; deterministic validator strictly caps confidence if SQL is invalid
    raw_conf = 0.50 * validator_score + 0.30 * schema_score + 0.20 * neural_score
    if not val_valid:
        raw_conf = min(raw_conf, 0.30)
    if not has_schema_match:
        raw_conf = min(raw_conf, 0.35)
    confidence = round(max(0.0, min(1.0, raw_conf)), 4)

    # Check explicit abstention triggers
    questions: list[str] = []
    reason: str | None = None
    available_tables = list(schema_tables.keys())[:6]

    # 1. Missing/unanchored date range in prompt
    has_unanchored_date = any(re.search(pat, pl) for pat in _UNANCHORED_DATE_PHRASES)
    has_explicit_date_or_year = bool(re.search(r"\b(?:19\d{2}|20\d{2}|\d{4}-\d{2}-\d{2}|last\s+\d+|past\s+\d+|today|yesterday|ytd|mtd|q[1-4])\b", pl))
    if has_unanchored_date and not has_explicit_date_or_year:
        reason = "missing_date_range"
        confidence = min(confidence, 0.40)
        questions.append("Which exact start and end dates (YYYY-MM-DD) or year should be used for the date range filter?")
        date_cols = [
            f"{t}.{c}"
            for t, cols in schema_tables.items()
            for c in cols
            if any(k in c.lower() for k in ("date", "created", "time"))
        ][:3]
        if date_cols:
            questions.append(f"Which date column should be filtered ({', '.join(date_cols)})?")

    # 2. Validation still failed after max repair rounds
    if not val_valid or err_count > 0:
        reason = reason or "validation_failed_after_repair"
        err_msgs = [i.get("message", "") for i in validation.get("issues", []) if i.get("severity") == "ERROR"]
        if err_msgs:
            questions.append(f"Generated SQL could not be verified ({err_msgs[0]}). Please clarify the target table/columns or date format.")
        else:
            questions.append("Generated SQL failed dialect/schema validation. Please clarify the intended tables and filters.")

    # 3. No table/column match against schema or generic ambiguous request
    if not has_schema_match or _GENERIC_UNGROUNDED_PROMPT_RE.match(pl):
        if reason is None:
            reason = "ambiguous_or_unmatched_schema"
        confidence = min(confidence, 0.35)
        if available_tables:
            questions.append(f"Which table(s) should this query use? Available schema tables: {', '.join(available_tables)}.")
        questions.append("Which columns, filters, or aggregations do you need in the result?")
    elif ambiguous_candidates and link_margin < 0.15 and len(available_tables) >= 2:
        if reason is None:
            reason = "ambiguous_table_selection"
        confidence = min(confidence, 0.48)
        questions.append(
            f"Multiple tables match your request closely ({', '.join(ambiguous_candidates[:4])}). Which specific table should be queried?"
        )

    should_abstain = bool(allow_abstain and (reason is not None or confidence < confidence_threshold))
    if should_abstain and not questions:
        reason = reason or "low_confidence"
        questions.append(
            f"Confidence ({confidence:.2f}) is below threshold ({confidence_threshold:.2f}). "
            f"Please specify exact table names ({', '.join(available_tables)}) and filter criteria."
        )

    return ConfidenceAssessment(
        score=confidence,
        abstained=should_abstain,
        abstain_reason=reason if should_abstain else None,
        clarifying_questions=questions if should_abstain else [],
        breakdown={
            "validator": round(validator_score, 4),
            "schema_link": round(schema_score, 4),
            "neural_validity": round(neural_score, 4),
        },
    )


def run_repair_loop(
    candidate_sql: str,
    dialect: str | SQLDialect,
    schema_tables: dict[str, list[str]],
    *,
    max_rounds: int = 2,
    fallback_generator: Any | None = None,
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    """Run deterministic-first validate -> repair loop (max_rounds=2) with full audit logging."""
    target = SQLDialect.parse(dialect)
    current_sql = candidate_sql
    repair_logs: list[dict[str, Any]] = []

    val_res = validate_sql(current_sql, dialect=target, schema_tables=schema_tables, strict_schema=True)
    if val_res.valid and not any(i.code == "PROJ001" for i in val_res.issues):
        return current_sql, val_res.to_dict(), repair_logs

    for round_num in range(1, max_rounds + 1):
        trigger_codes = [i.code for i in val_res.issues if i.severity == "ERROR" or i.code == "PROJ001"]
        if not trigger_codes:
            break
        before_valid = val_res.valid
        repaired_sql, actions = repair_sql_deterministic(
            current_sql,
            dialect=target,
            issues=val_res.issues,
            schema_tables=schema_tables,
        )
        strategy = "deterministic_fixer"
        fallback_stalled = False
        if actions and repaired_sql.strip() != current_sql.strip():
            next_val = validate_sql(repaired_sql, dialect=target, schema_tables=schema_tables, strict_schema=True)
            current_sql = repaired_sql
            val_res = next_val
        elif fallback_generator is not None and not val_res.valid:
            # Deterministic fixer could not resolve all issues; invoke structured repair fallback
            instructions = build_repair_instructions(val_res.issues)
            fb_res = fallback_generator(instructions)
            fb_note: str | None = None
            if isinstance(fb_res, dict):
                regen_sql = (fb_res.get("sql") or "").strip()
                strategy = str(fb_res.get("strategy") or "neural_regen")
                fb_note = fb_res.get("action")
            elif isinstance(fb_res, tuple) and len(fb_res) == 2:
                regen_sql = (fb_res[0] or "").strip()
                strategy = str(fb_res[1] or "neural_regen")
            else:
                regen_sql = (fb_res or "").strip() if isinstance(fb_res, str) else ""
                strategy = "grounded_regen"

            if regen_sql and regen_sql != current_sql.strip():
                cand_val = validate_sql(regen_sql, dialect=target, schema_tables=schema_tables, strict_schema=True)
                if cand_val.valid:
                    actions = [
                        fb_note
                        or f"Accepted {strategy} SQL resolving validation issue(s): {', '.join(trigger_codes)}."
                    ]
                    current_sql = regen_sql
                    val_res = cand_val
                else:
                    err_codes = [i.code for i in cand_val.issues if i.severity == "ERROR"]
                    actions = [
                        fb_note
                        or f"Rejected {strategy} SQL; validation errors persisted ({', '.join(err_codes) or 'invalid'})."
                    ]
                    fallback_stalled = True
            else:
                actions = [
                    fb_note
                    or f"{strategy} produced no valid replacement for issue(s): {', '.join(trigger_codes)}."
                ]
                fallback_stalled = True

        repair_logs.append(
            RepairRoundLog(
                round_num=round_num,
                strategy=strategy,
                trigger_codes=trigger_codes,
                actions=actions or ["No deterministic patch applicable."],
                before_valid=before_valid,
                after_valid=val_res.valid,
            ).to_dict()
        )
        if val_res.valid and not any(i.code == "PROJ001" for i in val_res.issues):
            break
        if fallback_stalled:
            break

    return current_sql, val_res.to_dict(), repair_logs
