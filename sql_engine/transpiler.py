"""Cross-Dialect SQL Transpiler across Oracle, Teradata, MSSQL, MySQL, and SQLite."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from sql_engine.dialects import SQLDialect
from sql_engine.formatter import format_sql
from sql_engine.lexer import tokenize_sql
from sql_engine.masking import (
    extract_balanced_parens,
    find_top_level_keyword_after,
    find_top_level_select_token,
    mask_sql_literals_and_comments,
    unmask_sql,
)


@dataclass
class TranspileResult:
    source_dialect: str
    target_dialect: str
    original_sql: str
    translated_sql: str
    transformations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_dialect": self.source_dialect,
            "target_dialect": self.target_dialect,
            "original_sql": self.original_sql,
            "translated_sql": self.translated_sql,
            "transformations": self.transformations,
        }


def _rewrite_qualify_to_cte(masked_sql: str) -> tuple[str, bool]:
    """Rewrite a Teradata [WITH ...] SELECT ... FROM ... QUALIFY <win_fn> <op> <num> [ORDER BY ...] into an ANSI CTE."""
    tokens = tokenize_sql(masked_sql, include_whitespace=False, include_comments=False)
    main_sel = find_top_level_select_token(tokens)
    if main_sel is None:
        return masked_sql, False

    qualify_tok = find_top_level_keyword_after(tokens, main_sel.start, "QUALIFY")
    if qualify_tok is None:
        return masked_sql, False

    # Parse window expression after QUALIFY: (ROW_NUMBER|RANK|DENSE_RANK)(...) OVER (...) <op> <num>
    after_qualify = masked_sql[qualify_tok.end() if callable(getattr(qualify_tok, "end", None)) else qualify_tok.end :]
    win_start_m = re.match(r"\s*((?:ROW_NUMBER|RANK|DENSE_RANK)\s*\()", after_qualify, re.IGNORECASE)
    if not win_start_m:
        return masked_sql, False

    fn_open = win_start_m.end() - 1
    fn_close = extract_balanced_parens(after_qualify, fn_open)
    if fn_close is None:
        return masked_sql, False

    over_m = re.match(r"\s*OVER\s*\(", after_qualify[fn_close + 1 :], re.IGNORECASE)
    if not over_m:
        return masked_sql, False

    over_open = fn_close + 1 + over_m.end() - 1
    over_close = extract_balanced_parens(after_qualify, over_open)
    if over_close is None:
        return masked_sql, False

    cmp_m = re.match(r"\s*(=|<=|<|>=|>)\s*(\d+)", after_qualify[over_close + 1 :])
    if not cmp_m:
        return masked_sql, False

    win_expr = after_qualify[win_start_m.start(1) : over_close + 1].strip()
    op = cmp_m.group(1).strip()
    num = cmp_m.group(2).strip()
    trailing = after_qualify[over_close + 1 + cmp_m.end() :].strip().rstrip(";").strip()

    # Locate top-level FROM after main_sel
    from_tok = find_top_level_keyword_after(tokens, main_sel.end, "FROM")
    if from_tok is None or from_tok.start >= qualify_tok.start:
        return masked_sql, False

    cte_prefix = masked_sql[: main_sel.start].strip()
    select_part = masked_sql[main_sel.start : from_tok.start].rstrip()
    rest_part = masked_sql[from_tok.start : qualify_tok.start].rstrip()
    outer_tail = f"\n{trailing}" if trailing else ""

    # Preserve exact outer projection columns instead of leaking synthetic _rn via SELECT *
    outer_proj = "*"
    proj_body = re.sub(
        r"^\s*(?:SELECT|SEL)\s+(?:DISTINCT\s+)?(?:TOP\s*(?:\(\d+\)|\d+)\s+)?",
        "",
        select_part,
        count=1,
        flags=re.IGNORECASE,
    ).strip()
    if proj_body and "*" not in proj_body:
        out_cols: list[str] = []
        ok_cols = True
        depth = 0
        buf: list[str] = []
        parts: list[str] = []
        for ch in proj_body:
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
        for part in parts:
            as_m = re.search(r"\bAS\s+([A-Za-z_\"`\[\]][\w\"`\[\]]*)\s*$", part, re.IGNORECASE)
            if as_m:
                out_cols.append(as_m.group(1))
            elif re.match(r"^(?:[A-Za-z_]\w*\.)?([A-Za-z_]\w*)$", part):
                out_cols.append(part.split(".")[-1])
            else:
                ok_cols = False
                break
        if ok_cols and out_cols:
            outer_proj = ", ".join(out_cols)

    if cte_prefix and re.match(r"^WITH\b", cte_prefix, re.IGNORECASE):
        # Append _ranked_cte to existing WITH clause instead of nesting WITH
        cte_sql = (
            f"{cte_prefix},\n"
            f"_ranked_cte AS (\n"
            f"  {select_part}, {win_expr} AS _rn\n"
            f"  {rest_part}\n"
            f")\n"
            f"SELECT {outer_proj} FROM _ranked_cte WHERE _rn {op} {num}{outer_tail}"
        )
    else:
        cte_sql = (
            f"WITH _ranked_cte AS (\n"
            f"  {select_part}, {win_expr} AS _rn\n"
            f"  {rest_part}\n"
            f")\n"
            f"SELECT {outer_proj} FROM _ranked_cte WHERE _rn {op} {num}{outer_tail}"
        )
    return cte_sql, True


def _extract_outer_top(masked_sql: str) -> tuple[str, str | None]:
    """Extract TOP N or TOP (N) from the top-level outer SELECT (never inside CTEs or subqueries)."""
    tokens = tokenize_sql(masked_sql, include_whitespace=False, include_comments=False)
    main_sel = find_top_level_select_token(tokens)
    if main_sel is None:
        return masked_sql, None

    after_sel = masked_sql[main_sel.end :]
    m = re.match(r"(\s+(?:DISTINCT\s+)?)TOP\s*(?:\(\s*(\d+)\s*\)|(\d+)\b)\s*", after_sel, re.IGNORECASE)
    if not m:
        return masked_sql, None
    limit_n = m.group(2) or m.group(3)
    distinct_part = m.group(1) or " "
    new_sql = masked_sql[: main_sel.end] + distinct_part + after_sel[m.end() :]
    return new_sql, limit_n


def _inject_outer_top(masked_sql: str, limit_n: str, parenthesized: bool) -> str:
    """Inject TOP (N) or TOP N into the top-level outer SELECT (preserving CTEs and DISTINCT)."""
    tokens = tokenize_sql(masked_sql, include_whitespace=False, include_comments=False)
    main_sel = find_top_level_select_token(tokens)
    if main_sel is None:
        return masked_sql

    after_sel = masked_sql[main_sel.end :]
    dist_m = re.match(r"(\s+DISTINCT\b)", after_sel, re.IGNORECASE)
    insert_at = main_sel.end + (dist_m.end() if dist_m else 0)
    top_clause = f" TOP ({limit_n})" if parenthesized else f" TOP {limit_n}"
    return masked_sql[:insert_at] + top_clause + masked_sql[insert_at:]


def transpile_sql(
    sql: str,
    source_dialect: str | SQLDialect,
    target_dialect: str | SQLDialect,
    pretty: bool = True,
) -> TranspileResult:
    """Translate SQL between Oracle, Teradata, MSSQL, MySQL, and SQLite."""
    src = SQLDialect.parse(source_dialect)
    dst = SQLDialect.parse(target_dialect)
    notes: list[str] = []

    if src == dst:
        return TranspileResult(
            source_dialect=src.value,
            target_dialect=dst.value,
            original_sql=sql,
            translated_sql=format_sql(sql) if pretty else sql.strip(),
            transformations=["Source and target dialect are identical; normalized formatting."],
        )

    raw_clean = sql.strip().rstrip(";").strip()
    out, masks = mask_sql_literals_and_comments(raw_clean)

    # 1. Teradata LOCKING modifier & SEL shorthand
    if re.match(r"^\s*LOCKING\b[\s\S]*?\bFOR\s+(?:ACCESS|SHARE|WRITE|READ|EXCLUSIVE)\b", out, re.IGNORECASE):
        if dst != SQLDialect.TERADATA:
            out = re.sub(
                r"^\s*LOCKING\b[\s\S]*?\bFOR\s+(?:ACCESS|SHARE|WRITE|READ|EXCLUSIVE)\s+",
                "",
                out,
                count=1,
                flags=re.IGNORECASE,
            )
            notes.append("Removed Teradata LOCKING modifier.")

    if re.match(r"^\s*SEL\b", out, re.IGNORECASE):
        out = re.sub(r"^\s*SEL\b", "SELECT", out, count=1, flags=re.IGNORECASE)
        notes.append("Converted Teradata SEL shorthand to SELECT.")

    # 2. Teradata QUALIFY -> ANSI CTE when targeting non-Teradata
    if dst != SQLDialect.TERADATA and re.search(r"\bQUALIFY\b", out, re.IGNORECASE):
        new_out, rewritten = _rewrite_qualify_to_cte(out)
        if rewritten:
            out = new_out
            notes.append("Rewrote Teradata QUALIFY clause into ANSI CTE with window function filter.")

    # 3. MSSQL WITH (NOLOCK) removal when leaving MSSQL
    if dst != SQLDialect.MSSQL and re.search(r"\bWITH\s*\(\s*NOLOCK\s*\)", out, re.IGNORECASE):
        out = re.sub(r"\s*WITH\s*\(\s*NOLOCK\s*\)", "", out, flags=re.IGNORECASE)
        notes.append("Removed MSSQL WITH (NOLOCK) table hint.")

    # 4. Oracle FROM DUAL
    if dst in (SQLDialect.MSSQL, SQLDialect.MYSQL, SQLDialect.SQLITE, SQLDialect.TERADATA):
        if re.search(r"\bFROM\s+DUAL\b", out, re.IGNORECASE):
            out = re.sub(r"\s*\bFROM\s+DUAL\b", "", out, flags=re.IGNORECASE)
            notes.append("Removed Oracle FROM DUAL clause.")
    elif dst == SQLDialect.ORACLE:
        if re.match(r"^\s*SELECT\b", out, re.IGNORECASE) and not re.search(r"\bFROM\b", out, re.IGNORECASE):
            out = out + " FROM DUAL"
            notes.append("Added Oracle FROM DUAL clause for table-less SELECT.")

    # 5. Identifier quoting normalization (safe because string literals & comments are masked!)
    if dst == SQLDialect.MSSQL:
        if "`" in out:
            out = re.sub(r"`([^`]+)`", r"[\1]", out)
            notes.append("Converted backtick identifiers to MSSQL [brackets].")
    elif dst == SQLDialect.MYSQL:
        if "[" in out:
            out = re.sub(r"\[([^\]]+)\]", r"`\1`", out)
            notes.append("Converted bracket identifiers to MySQL `backticks`.")
    else:
        if "[" in out:
            out = re.sub(r"\[([^\]]+)\]", r'"\1"', out)
            notes.append('Converted bracket identifiers to ANSI "double quotes".')
        if "`" in out:
            out = re.sub(r"`([^`]+)`", r'"\1"', out)
            notes.append('Converted backtick identifiers to ANSI "double quotes".')

    # 6. NULL-handling functions: NVL / ISNULL / IFNULL / ZEROIFNULL / NULLIFZERO
    if re.search(r"\bZEROIFNULL\s*\(", out, re.IGNORECASE) and dst != SQLDialect.TERADATA:
        out = re.sub(r"\bZEROIFNULL\s*\(([^)]+)\)", r"COALESCE(\1, 0)", out, flags=re.IGNORECASE)
        notes.append("Converted Teradata ZEROIFNULL(x) to COALESCE(x, 0).")

    if re.search(r"\bNULLIFZERO\s*\(", out, re.IGNORECASE) and dst != SQLDialect.TERADATA:
        out = re.sub(r"\bNULLIFZERO\s*\(([^)]+)\)", r"NULLIF(\1, 0)", out, flags=re.IGNORECASE)
        notes.append("Converted Teradata NULLIFZERO(x) to NULLIF(x, 0).")

    target_null_fn = {
        SQLDialect.ORACLE: "COALESCE",
        SQLDialect.TERADATA: "COALESCE",
        SQLDialect.MSSQL: "ISNULL",
        SQLDialect.MYSQL: "IFNULL",
        SQLDialect.SQLITE: "COALESCE",
    }[dst]

    for fn in ("NVL", "ISNULL", "IFNULL"):
        if re.search(rf"\b{fn}\s*\(", out, re.IGNORECASE):
            if (fn == "ISNULL" and dst == SQLDialect.MSSQL) or (fn == "IFNULL" and dst == SQLDialect.MYSQL):
                continue
            if fn == "ISNULL" and not re.search(r"\bISNULL\s*\([^,)]+,[^)]+\)", out, re.IGNORECASE):
                continue
            out = re.sub(rf"\b{fn}\s*\(", f"{target_null_fn}(", out, flags=re.IGNORECASE)
            notes.append(f"Converted {fn}() to {target_null_fn}().")

    # 7. Current date / timestamp expressions
    now_target = {
        SQLDialect.ORACLE: "SYSTIMESTAMP",
        SQLDialect.TERADATA: "CURRENT_TIMESTAMP",
        SQLDialect.MSSQL: "GETDATE()",
        SQLDialect.MYSQL: "NOW()",
        SQLDialect.SQLITE: "CURRENT_TIMESTAMP",
    }[dst]
    date_target = {
        SQLDialect.ORACLE: "SYSDATE",
        SQLDialect.TERADATA: "CURRENT_DATE",
        SQLDialect.MSSQL: "CAST(GETDATE() AS DATE)",
        SQLDialect.MYSQL: "CURDATE()",
        SQLDialect.SQLITE: "CURRENT_DATE",
    }[dst]

    for expr, repl in [
        (r"\bSYSTIMESTAMP\b", now_target),
        (r"\bGETDATE\s*\(\s*\)", now_target),
        (r"\bSYSDATETIME\s*\(\s*\)", now_target),
        (r"\bNOW\s*\(\s*\)", now_target),
        (r"\bSYSDATE\b", date_target),
        (r"\bCURDATE\s*\(\s*\)", date_target),
    ]:
        if re.search(expr, out, re.IGNORECASE):
            new_out = re.sub(expr, repl, out, flags=re.IGNORECASE)
            if new_out != out:
                out = new_out
                notes.append(f"Converted current date/time expression to {repl}.")

    # 8. Set difference: MINUS <-> EXCEPT
    if dst == SQLDialect.ORACLE and re.search(r"\bEXCEPT\b", out, re.IGNORECASE):
        out = re.sub(r"\bEXCEPT\b", "MINUS", out, flags=re.IGNORECASE)
        notes.append("Converted EXCEPT to Oracle MINUS.")
    elif dst != SQLDialect.ORACLE and re.search(r"\bMINUS\b", out, re.IGNORECASE):
        out = re.sub(r"\bMINUS\b", "EXCEPT", out, flags=re.IGNORECASE)
        notes.append("Converted Oracle MINUS to ANSI EXCEPT.")

    # 9. Date literals, date arithmetic & SQLite-specific helpers
    if dst == SQLDialect.SQLITE:
        # Oracle/ANSI DATE 'YYYY-MM-DD' +/- N -> date('YYYY-MM-DD', '+/-N day')
        def _repl_date_arith(m: re.Match[str]) -> str:
            mask_key = m.group(1)
            sign = m.group(2)
            days = m.group(3)
            return f"date({mask_key}, '{sign}{days} day')"

        new_out, cnt = re.subn(
            r"\bDATE\s+(__SQLMASK\d+__)\s*([+-])\s*(\d+)\b",
            _repl_date_arith,
            out,
            flags=re.IGNORECASE,
        )
        if cnt > 0:
            out = new_out
            notes.append("Converted DATE literal day arithmetic to SQLite date(..., '+/-N day').")

        # TO_DATE('YYYY-MM-DD', 'FMT') +/- N -> date('YYYY-MM-DD', '+/-N day')
        new_out, cnt = re.subn(
            r"\bTO_DATE\s*\(\s*(__SQLMASK\d+__)\s*,\s*__SQLMASK\d+__\s*\)\s*([+-])\s*(\d+)\b",
            _repl_date_arith,
            out,
            flags=re.IGNORECASE,
        )
        if cnt > 0:
            out = new_out
            notes.append("Converted Oracle TO_DATE() day arithmetic to SQLite date(..., '+/-N day').")

        # Bare DATE '2025-01-01' -> '2025-01-01'
        if re.search(r"\bDATE\s+(__SQLMASK\d+__)", out, re.IGNORECASE):
            out = re.sub(r"\bDATE\s+(__SQLMASK\d+__)", r"\1", out, flags=re.IGNORECASE)
            notes.append("Normalized ANSI DATE '...' literal to ISO string for SQLite.")

        # Bare TO_DATE('2025-01-01', 'YYYY-MM-DD') -> '2025-01-01'
        if re.search(r"\bTO_DATE\s*\(\s*(__SQLMASK\d+__)\s*,\s*__SQLMASK\d+__\s*\)", out, re.IGNORECASE):
            out = re.sub(r"\bTO_DATE\s*\(\s*(__SQLMASK\d+__)\s*,\s*__SQLMASK\d+__\s*\)", r"\1", out, flags=re.IGNORECASE)
            notes.append("Normalized Oracle TO_DATE() to ISO string for SQLite.")

        # YEAR(col) -> CAST(strftime('%Y', col) AS INTEGER)
        if re.search(r"\bYEAR\s*\(\s*([a-zA-Z_][\w.]*)\s*\)", out, re.IGNORECASE):
            out = re.sub(
                r"\bYEAR\s*\(\s*([a-zA-Z_][\w.]*)\s*\)",
                r"CAST(strftime('%Y', \1) AS INTEGER)",
                out,
                flags=re.IGNORECASE,
            )
            notes.append("Converted YEAR(col) to SQLite strftime('%Y', col).")

        # TRUNC(col, 'MM'|'YYYY') -> date(col, 'start of month'|'start of year')
        def _repl_trunc_unit(m: re.Match[str]) -> str:
            col = m.group(1)
            unit_raw = masks.get(m.group(2), "").strip("'\"").upper()
            if unit_raw in ("MM", "MON", "MONTH"):
                return f"date({col}, 'start of month')"
            if unit_raw in ("YYYY", "YY", "YEAR"):
                return f"date({col}, 'start of year')"
            return f"date({col})"

        new_out, cnt = re.subn(
            r"\bTRUNC\s*\(\s*([a-zA-Z_][\w.]*)\s*,\s*(__SQLMASK\d+__)\s*\)",
            _repl_trunc_unit,
            out,
            flags=re.IGNORECASE,
        )
        if cnt > 0:
            out = new_out
            notes.append("Converted TRUNC(col, unit) to SQLite date(col, 'start of ...').")

        # TRUNC(col) -> date(col)
        if re.search(r"\bTRUNC\s*\(\s*([a-zA-Z_][\w.]*)\s*\)", out, re.IGNORECASE):
            out = re.sub(r"\bTRUNC\s*\(\s*([a-zA-Z_][\w.]*)\s*\)", r"date(\1)", out, flags=re.IGNORECASE)
            notes.append("Converted Oracle TRUNC(col) to SQLite date(col).")

        # TO_CHAR(col, 'YYYY-MM') / DATE_FORMAT(col, '%Y-%m') / CONVERT(VARCHAR(7), col, 120) -> strftime('%Y-%m', col)
        def _repl_ym_fmt(m: re.Match[str]) -> str:
            col = m.group(1)
            fmt_raw = masks.get(m.group(2), "").strip("'\"").lower()
            if fmt_raw in ("yyyy-mm", "%y-%m"):
                return f"strftime('%Y-%m', {col})"
            if fmt_raw in ("yyyy", "%y"):
                return f"strftime('%Y', {col})"
            return f"strftime('%Y-%m-%d', {col})"

        for fn_pat, label in (
            (r"\bTO_CHAR\s*\(\s*([a-zA-Z_][\w.]*)\s*,\s*(__SQLMASK\d+__)\s*\)", "TO_CHAR"),
            (r"\bDATE_FORMAT\s*\(\s*([a-zA-Z_][\w.]*)\s*,\s*(__SQLMASK\d+__)\s*\)", "DATE_FORMAT"),
        ):
            new_out, cnt = re.subn(fn_pat, _repl_ym_fmt, out, flags=re.IGNORECASE)
            if cnt > 0:
                out = new_out
                notes.append(f"Converted {label}() to SQLite strftime().")

        new_out, cnt = re.subn(
            r"\bCONVERT\s*\(\s*VARCHAR\s*\(\s*7\s*\)\s*,\s*([a-zA-Z_][\w.]*)\s*,\s*120\s*\)",
            r"strftime('%Y-%m', \1)",
            out,
            flags=re.IGNORECASE,
        )
        if cnt > 0:
            out = new_out
            notes.append("Converted MSSQL CONVERT(VARCHAR(7), col, 120) to SQLite strftime('%Y-%m', col).")

        # EXTRACT(YEAR|MONTH|DAY FROM col) -> CAST(strftime(...) AS INTEGER)
        def _repl_extract(m: re.Match[str]) -> str:
            part = m.group(1).upper()
            col = m.group(2)
            fmt = {"YEAR": "%Y", "MONTH": "%m", "DAY": "%d"}.get(part, "%Y")
            return f"CAST(strftime('{fmt}', {col}) AS INTEGER)"

        new_out, cnt = re.subn(
            r"\bEXTRACT\s*\(\s*(YEAR|MONTH|DAY)\s+FROM\s+([a-zA-Z_][\w.]*)\s*\)",
            _repl_extract,
            out,
            flags=re.IGNORECASE,
        )
        if cnt > 0:
            out = new_out
            notes.append("Converted EXTRACT(part FROM col) to SQLite strftime().")

        # Teradata SAMPLE N -> LIMIT N (integer count)
        samp_m = re.search(r"\bSAMPLE\s+(\d+)\s*$", out, re.IGNORECASE)
        if samp_m:
            out = out[: samp_m.start()].rstrip() + f"\nLIMIT {samp_m.group(1)}"
            notes.append(f"Converted Teradata SAMPLE {samp_m.group(1)} to SQLite LIMIT {samp_m.group(1)}.")

        # Oracle optimizer hints /*+ ... */ -> remove for SQLite
        if "/*+" in out:
            out = re.sub(r"/\*\+[\s\S]*?\*/", "", out)
            notes.append("Stripped Oracle optimizer hints for SQLite execution.")

    # 10. Row limiting conversions: TOP N / LIMIT N / FETCH FIRST N ROWS ONLY / ROWNUM <= N
    out, limit_n = _extract_outer_top(out)

    # Extract trailing LIMIT N
    lim_m = re.search(r"\bLIMIT\s+(\d+)\s*$", out, re.IGNORECASE)
    if lim_m and limit_n is None:
        limit_n = lim_m.group(1)
        out = out[: lim_m.start()].rstrip()

    # Extract trailing FETCH FIRST N ROWS ONLY
    fetch_m = re.search(r"\bFETCH\s+(?:FIRST|NEXT)\s+(\d+)\s+ROWS?\s+ONLY\s*$", out, re.IGNORECASE)
    if fetch_m and limit_n is None:
        limit_n = fetch_m.group(1)
        out = out[: fetch_m.start()].rstrip()

    # Extract Oracle ROWNUM <= N (safely preserving one AND when surrounded by AND ... AND)
    rn_m = re.search(r"(\bAND\s+)?\bROWNUM\s*<=\s*(\d+)(\s+AND\b)?", out, re.IGNORECASE)
    if rn_m and limit_n is None:
        limit_n = rn_m.group(2)
        if rn_m.group(1) and rn_m.group(3):
            out = out[: rn_m.start()] + "AND" + out[rn_m.end() :]
        elif rn_m.group(1) or rn_m.group(3):
            out = out[: rn_m.start()] + out[rn_m.end() :]
        else:
            out = re.sub(r"\bWHERE\s+ROWNUM\s*<=\s*\d+\b", "", out, count=1, flags=re.IGNORECASE)

    # Re-apply row limit in target dialect style (at the outer top-level SELECT!)
    if limit_n is not None:
        if dst == SQLDialect.MSSQL:
            out = _inject_outer_top(out, limit_n, parenthesized=True)
            notes.append(f"Converted row limit to MSSQL TOP ({limit_n}).")
        elif dst == SQLDialect.TERADATA:
            out = _inject_outer_top(out, limit_n, parenthesized=False)
            notes.append(f"Converted row limit to Teradata TOP {limit_n}.")
        elif dst == SQLDialect.ORACLE:
            out = out.rstrip() + f"\nFETCH FIRST {limit_n} ROWS ONLY"
            notes.append(f"Converted row limit to Oracle FETCH FIRST {limit_n} ROWS ONLY.")
        else:  # MySQL / SQLite
            out = out.rstrip() + f"\nLIMIT {limit_n}"
            notes.append(f"Converted row limit to {dst.value.upper()} LIMIT {limit_n}.")

    # 11. String aggregation: LISTAGG / STRING_AGG / GROUP_CONCAT
    if dst == SQLDialect.MSSQL and re.search(r"\bGROUP_CONCAT\s*\(([^)]+)\)", out, re.IGNORECASE):
        out = re.sub(r"\bGROUP_CONCAT\s*\(([^)]+)\)", r"STRING_AGG(\1, ',')", out, flags=re.IGNORECASE)
        notes.append("Converted GROUP_CONCAT to MSSQL STRING_AGG.")
    elif dst == SQLDialect.MYSQL and re.search(r"\bSTRING_AGG\s*\(([^,]+),\s*(__SQLMASK\d+__)\)", out, re.IGNORECASE):
        out = re.sub(
            r"\bSTRING_AGG\s*\(([^,]+),\s*(__SQLMASK\d+__)\)",
            r"GROUP_CONCAT(\1 SEPARATOR \2)",
            out,
            flags=re.IGNORECASE,
        )
        notes.append("Converted STRING_AGG to MySQL GROUP_CONCAT.")

    restored = unmask_sql(out, masks)
    final_sql = format_sql(restored) if pretty else restored
    return TranspileResult(
        source_dialect=src.value,
        target_dialect=dst.value,
        original_sql=sql,
        translated_sql=final_sql,
        transformations=notes or ["Normalized syntax to target dialect."],
    )
