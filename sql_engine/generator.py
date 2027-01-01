"""Schema-Grounded Multi-Dialect SQL Generator (Oracle, Teradata, MSSQL, MySQL, SQLite)."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from sql_engine.dialects import SQLDialect
from sql_engine.formatter import format_sql


DEFAULT_SCHEMA: dict[str, list[str]] = {
    "customers": ["customer_id", "customer_name", "segment", "region", "country", "email", "created_at", "status"],
    "orders": ["order_id", "customer_id", "order_date", "status", "total_amount", "currency", "region", "sales_rep_id"],
    "order_items": ["item_id", "order_id", "product_id", "quantity", "unit_price", "discount_pct"],
    "products": ["product_id", "sku", "product_name", "category", "unit_cost", "list_price", "is_active"],
    "employees": ["employee_id", "full_name", "department_id", "title", "salary", "hire_date", "manager_id"],
    "departments": ["department_id", "department_name", "cost_center", "location"],
    "accounts": ["account_id", "customer_id", "account_type", "balance", "currency", "opened_date", "status"],
    "transactions": ["txn_id", "account_id", "txn_date", "txn_type", "amount", "merchant", "status"],
}


METRIC_COL_HINTS = (
    "total_amount",
    "net_amount",
    "amount",
    "salary",
    "balance",
    "list_price",
    "unit_price",
    "unit_cost",
    "revenue",
    "freight_cost",
    "quantity",
)

REVENUE_KEYWORDS = ("revenue", "sales", "spend", "gmv", "order value")
PAYROLL_KEYWORDS = ("salary", "payroll", "compensation", "wage")


def _find_metric_column(cols: list[str], prompt_lower: str) -> str | None:
    """Return the best numeric/metric column in `cols`, or None if none exists."""
    lower_map = {c.lower(): c for c in cols}
    # First check if prompt explicitly names a metric column
    for cand in METRIC_COL_HINTS:
        if cand in prompt_lower or cand.replace("_", " ") in prompt_lower:
            for cl, orig in lower_map.items():
                if cand == cl or cand in cl:
                    return orig
    # Otherwise pick first recognized metric column present in table
    for cand in METRIC_COL_HINTS:
        for cl, orig in lower_map.items():
            if cand == cl or cand in cl:
                return orig
    return None


def _match_tables(prompt_lower: str, schema: dict[str, list[str]]) -> list[str]:
    """Match tables intentionally referenced by name, unique column, or domain metric (avoiding spurious joins on shared columns)."""
    words = set(re.findall(r"[a-z_][a-z0-9_]*", prompt_lower))
    col_freq: Counter[str] = Counter()
    for cols in schema.values():
        for c in cols:
            col_freq[c.lower()] += 1

    wants_revenue = any(re.search(rf"\b{re.escape(kw)}\b", prompt_lower) for kw in REVENUE_KEYWORDS)
    wants_payroll = any(re.search(rf"\b{re.escape(kw)}\b", prompt_lower) for kw in PAYROLL_KEYWORDS)
    wants_metric = wants_revenue or wants_payroll or any(
        re.search(rf"\b{kw}\b", prompt_lower) for kw in ("total", "sum", "amount", "avg", "average", "balance", "price")
    )

    scored: list[tuple[int, int, str]] = []
    for tbl, cols in schema.items():
        short = tbl.split(".")[-1].lower()
        stem = short[:-1] if short.endswith("s") and len(short) > 3 else short
        score = 0
        pos = 10_000

        m_exact = re.search(rf"\b{re.escape(short)}\b", prompt_lower)
        m_stem = re.search(rf"\b{re.escape(stem)}\b", prompt_lower)
        if m_exact:
            score += 15
            pos = m_exact.start()
        elif m_stem:
            score += 11
            pos = m_stem.start()

        # Check table-specific (unique) columns mentioned by exact name or spaced name (e.g. "customer name" -> customer_name)
        for col in cols:
            cl = col.lower()
            if col_freq[cl] == 1:
                spaced = cl.replace("_", " ")
                if cl in words or (len(spaced) >= 5 and re.search(rf"\b{re.escape(spaced)}\b", prompt_lower)):
                    score += 8
                    m_c = re.search(rf"\b(?:{re.escape(cl)}|{re.escape(spaced)})\b", prompt_lower)
                    if m_c:
                        pos = min(pos, m_c.start())

        # Domain metric inference when user asks for "revenue" / "sales" / "payroll" without naming the fact table
        metric_col = _find_metric_column(cols, prompt_lower)
        if wants_revenue and metric_col == "total_amount":
            score += 14
            pos = min(pos, 500)
        elif wants_payroll and metric_col == "salary":
            score += 14
            pos = min(pos, 500)
        elif score > 0 and wants_metric and metric_col is not None:
            score += 6

        if score > 0:
            scored.append((score, pos, tbl))

    # Sort by highest score first, then earliest mention in prompt, then table name
    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    return [t for _, _, t in scored]


def _find_join_key(cols_a: list[str], cols_b: list[str]) -> str | None:
    set_b = {c.lower(): c for c in cols_b}
    for c in cols_a:
        cl = c.lower()
        if cl in set_b and (cl.endswith("_id") or cl == "id"):
            return c
    for c in cols_a:
        if c.lower() in set_b:
            return c
    return None


def _pick_column(cols: list[str], candidates: tuple[str, ...], fallback_idx: int = 0) -> str:
    lower_map = {c.lower(): c for c in cols}
    for cand in candidates:
        for cl, orig in lower_map.items():
            if cand in cl:
                return orig
    return cols[min(fallback_idx, len(cols) - 1)] if cols else "*"


def _insert_top_into_outer_select(select_sql: str, top_clause: str) -> str:
    """Insert a `TOP N` / `TOP (N)` clause into the outer SELECT, supporting leading WITH (...) CTEs."""
    s = select_sql.lstrip()
    lead_ws = select_sql[: len(select_sql) - len(s)]
    if re.match(r"^SELECT\b", s, re.IGNORECASE):
        return lead_ws + re.sub(
            r"^(SELECT\s+(?:DISTINCT\s+)?)",
            rf"\1{top_clause} ",
            s,
            count=1,
            flags=re.IGNORECASE,
        )
    if re.match(r"^WITH\b", s, re.IGNORECASE):
        # Scan top-level tokens (depth == 0 outside string literals) to locate the outer SELECT after CTEs
        depth = 0
        in_str = False
        i = 0
        n = len(s)
        while i < n:
            ch = s[i]
            if in_str:
                if ch == "'" and i + 1 < n and s[i + 1] == "'":
                    i += 2
                    continue
                if ch == "'":
                    in_str = False
                i += 1
                continue
            if ch == "'":
                in_str = True
                i += 1
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif depth == 0:
                m = re.match(r"SELECT\s+(?:DISTINCT\s+)?", s[i:], re.IGNORECASE)
                if m and (i == 0 or not (s[i - 1].isalnum() or s[i - 1] == "_")):
                    return lead_ws + s[: i + m.end()] + f"{top_clause} " + s[i + m.end() :]
            i += 1
    return select_sql


def _apply_row_limit(select_sql: str, limit_n: int, dialect: SQLDialect) -> str:
    if dialect == SQLDialect.MSSQL:
        return _insert_top_into_outer_select(select_sql, f"TOP ({limit_n})")
    if dialect == SQLDialect.TERADATA:
        return _insert_top_into_outer_select(select_sql, f"TOP {limit_n}")
    if dialect == SQLDialect.ORACLE:
        return f"{select_sql}\nFETCH FIRST {limit_n} ROWS ONLY"
    return f"{select_sql}\nLIMIT {limit_n}"


def _extract_numeric_filters(prompt_lower: str, cols: list[str], prefix: str) -> list[str]:
    """Extract numeric comparison predicates such as `salary greater than 150000` or `total_amount >= 50000`."""
    filters: list[str] = []
    op_patterns = [
        (r"(?:>=|at\s+least|greater\s+than\s+or\s+equal\s+to)", ">="),
        (r"(?:<=|at\s+most|less\s+than\s+or\s+equal\s+to)", "<="),
        (r"(?:>|greater\s+than|more\s+than|above|over|exceeding)", ">"),
        (r"(?:<|less\s+than|below|under)", "<"),
    ]
    for col in cols:
        cl = col.lower()
        if not any(h in cl for h in METRIC_COL_HINTS):
            continue
        names = [re.escape(cl)]
        if "_" in cl:
            names.append(re.escape(cl.replace("_", " ")))
        name_pat = "|".join(names)
        for op_pat, sql_op in op_patterns:
            m = re.search(rf"\b(?:{name_pat})\s+{op_pat}\s+\$?(\d+(?:\.\d+)?)\b", prompt_lower)
            if m:
                filters.append(f"{prefix}{col} {sql_op} {m.group(1)}")
                break
    return filters


def _format_date_literal(iso_date: str, dialect: SQLDialect) -> str:
    if dialect in (SQLDialect.ORACLE, SQLDialect.TERADATA):
        return f"DATE '{iso_date}'"
    return f"'{iso_date}'"


def _extract_date_predicates(
    prompt_lower: str,
    date_col: str,
    prefix: str,
    dialect: SQLDialect,
) -> tuple[list[str], str | None]:
    """Extract SARGable temporal predicates preserving operator polarity (after/before/since/between/in/exact date).

    Returns ``(where_predicates, rationale_note)``.
    """
    if not any(d in date_col.lower() for d in ("date", "created", "time")):
        return [], None

    col_ref = f"{prefix}{date_col}"

    # 1. Explicit ISO date comparisons: after/before/since/on YYYY-MM-DD
    m_iso_between = re.search(
        r"\bbetween\s+(\d{4}-\d{2}-\d{2})\s+and\s+(\d{4}-\d{2}-\d{2})\b",
        prompt_lower,
    )
    if m_iso_between:
        d1, d2 = m_iso_between.group(1), m_iso_between.group(2)
        return (
            [f"{col_ref} >= {_format_date_literal(d1, dialect)}", f"{col_ref} <= {_format_date_literal(d2, dialect)}"],
            f"Used SARGable date bounds between {d1} and {d2}.",
        )

    m_iso_op = re.search(
        r"\b(after|since|from|on\s+or\s+after|before|prior\s+to|until|on)\s+(\d{4}-\d{2}-\d{2})\b",
        prompt_lower,
    )
    if m_iso_op:
        kw, dt = m_iso_op.group(1), m_iso_op.group(2)
        if kw == "after":
            return ([f"{col_ref} > {_format_date_literal(dt, dialect)}"], f"Used SARGable predicate strictly after {dt}.")
        if kw in ("since", "from") or "or after" in kw:
            return ([f"{col_ref} >= {_format_date_literal(dt, dialect)}"], f"Used SARGable predicate on or after {dt}.")
        if kw in ("before", "prior to"):
            return ([f"{col_ref} < {_format_date_literal(dt, dialect)}"], f"Used SARGable predicate before {dt}.")
        if kw == "until":
            return ([f"{col_ref} <= {_format_date_literal(dt, dialect)}"], f"Used SARGable predicate through {dt}.")
        return ([f"{col_ref} = {_format_date_literal(dt, dialect)}"], f"Used SARGable equality predicate on {dt}.")

    # 2. Year range: between YYYY and YYYY / from YYYY to YYYY
    m_yr_range = re.search(
        r"\b(?:between\s+(19\d{2}|20\d{2})\s+and\s+(19\d{2}|20\d{2})|from\s+(19\d{2}|20\d{2})\s+to\s+(19\d{2}|20\d{2}))\b",
        prompt_lower,
    )
    if m_yr_range:
        y1 = int(m_yr_range.group(1) or m_yr_range.group(3))
        y2 = int(m_yr_range.group(2) or m_yr_range.group(4))
        lo, hi = min(y1, y2), max(y1, y2)
        return (
            [
                f"{col_ref} >= {_format_date_literal(f'{lo}-01-01', dialect)}",
                f"{col_ref} < {_format_date_literal(f'{hi + 1}-01-01', dialect)}",
            ],
            f"Used SARGable half-open date range for years {lo}-{hi}.",
        )

    # 3. Directional year predicates: after / before / since / until YYYY
    m_after = re.search(r"\b(?:after|later\s+than|post|past)\s+(19\d{2}|20\d{2})\b", prompt_lower)
    if m_after:
        yr = int(m_after.group(1))
        return (
            [f"{col_ref} >= {_format_date_literal(f'{yr + 1}-01-01', dialect)}"],
            f"Used SARGable lower-bound date predicate for dates strictly after {yr} (>= {yr + 1}-01-01).",
        )

    m_since = re.search(r"\b(?:since|from|starting(?:\s+in)?|on\s+or\s+after)\s+(19\d{2}|20\d{2})\b", prompt_lower)
    if m_since:
        yr = int(m_since.group(1))
        return (
            [f"{col_ref} >= {_format_date_literal(f'{yr}-01-01', dialect)}"],
            f"Used SARGable lower-bound date predicate for dates since {yr} (>= {yr}-01-01).",
        )

    m_before = re.search(r"\b(?:before|prior\s+to|earlier\s+than|pre)\s+(19\d{2}|20\d{2})\b", prompt_lower)
    if m_before:
        yr = int(m_before.group(1))
        return (
            [f"{col_ref} < {_format_date_literal(f'{yr}-01-01', dialect)}"],
            f"Used SARGable upper-bound date predicate for dates before {yr} (< {yr}-01-01).",
        )

    m_until = re.search(r"\b(?:through|until|up\s+to)\s+(19\d{2}|20\d{2})\b", prompt_lower)
    if m_until:
        yr = int(m_until.group(1))
        return (
            [f"{col_ref} < {_format_date_literal(f'{yr + 1}-01-01', dialect)}"],
            f"Used SARGable upper-bound date predicate through {yr} (< {yr + 1}-01-01).",
        )

    # 4. Exact calendar year (e.g. "in 2025", "2025 orders")
    m_year = re.search(r"\b(19\d{2}|20\d{2})\b", prompt_lower)
    if m_year:
        yr = int(m_year.group(1))
        return (
            [
                f"{col_ref} >= {_format_date_literal(f'{yr}-01-01', dialect)}",
                f"{col_ref} < {_format_date_literal(f'{yr + 1}-01-01', dialect)}",
            ],
            f"Used SARGable date range predicates for year {yr} instead of YEAR(col).",
        )

    return [], None


def _month_bucket_expr(col_ref: str, dialect: SQLDialect) -> tuple[str, str]:
    """Return (select_expr, group_by_expr) for dialect-idiomatic monthly aggregation (never MySQL DATE_FORMAT in Teradata/Oracle)."""
    if dialect == SQLDialect.TERADATA:
        expr = f"TRUNC({col_ref}, 'MM')"
        return f"{expr} AS month_start", expr
    if dialect == SQLDialect.ORACLE:
        expr = f"TRUNC({col_ref}, 'MM')"
        return f"{expr} AS month_start", expr
    if dialect == SQLDialect.MSSQL:
        expr = f"CONVERT(VARCHAR(7), {col_ref}, 120)"
        return f"{expr} AS month_bucket", expr
    if dialect == SQLDialect.MYSQL:
        expr = f"DATE_FORMAT({col_ref}, '%Y-%m')"
        return f"{expr} AS month_bucket", expr
    # SQLite
    expr = f"strftime('%Y-%m', {col_ref})"
    return f"{expr} AS month_bucket", expr


def generate_grounded_sql(
    prompt: str,
    dialect: str | SQLDialect = SQLDialect.MSSQL,
    schema_tables: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Generate high-quality, dialect-idiomatic, schema-grounded SQL from a natural-language specification."""
    target = SQLDialect.parse(dialect)
    schema = schema_tables if schema_tables else DEFAULT_SCHEMA
    p = prompt.strip()
    pl = p.lower()

    matched = _match_tables(pl, schema)
    if not matched:
        matched = [next(iter(schema.keys()))]

    primary_tbl = matched[0]
    primary_cols = schema[primary_tbl]
    secondary_tbl = matched[1] if len(matched) > 1 else None
    secondary_cols = schema[secondary_tbl] if secondary_tbl else []

    # Ensure fact/metric table is primary whenever aggregating/sorting by a numeric metric
    primary_metric = _find_metric_column(primary_cols, pl)
    secondary_metric = _find_metric_column(secondary_cols, pl) if secondary_tbl else None
    if secondary_tbl and primary_metric is None and secondary_metric is not None:
        primary_tbl, secondary_tbl = secondary_tbl, primary_tbl
        primary_cols, secondary_cols = secondary_cols, primary_cols
        primary_metric, secondary_metric = secondary_metric, primary_metric

    # Detect intent flags
    top_m = re.search(r"\b(?:top|first|limit)\s+(\d+)\b", pl)
    limit_n = int(top_m.group(1)) if top_m else None

    wants_monthly = bool(re.search(r"\b(?:monthly|by\s+month|per\s+month|each\s+month)\b", pl))

    wants_rank_per_group = any(
        kw in pl for kw in ("latest", "most recent", "rank", "dedup", "duplicate", "row_number", "qualify", "highest per", "top 1 per")
    ) or (
        not wants_monthly and any(kw in pl for kw in ("per ", "each "))
    )
    wants_agg = wants_monthly or any(
        re.search(pat, pl)
        for pat in (
            r"\btotal\b", r"\bsum\b", r"\brevenue\b", r"\bsales\b", r"\bcount\b", r"\baverage\b", r"\bavg\b",
            r"\bby\s+region\b", r"\bby\s+category\b", r"\bby\s+department\b", r"\bby\s+customer\b",
            r"\bby\s+status\b", r"\bgroup\s+by\b", r"\bbreakdown\b", r"\bsummary\b",
        )
    )
    wants_join = secondary_tbl is not None and (_find_join_key(primary_cols, secondary_cols) is not None)

    date_col = _pick_column(primary_cols, ("order_date", "txn_date", "hire_date", "created_at", "opened_date", "date"), fallback_idx=0)
    amount_col = primary_metric or _pick_column(primary_cols, METRIC_COL_HINTS, fallback_idx=0)
    id_col = _pick_column(primary_cols, ("_id", "id"), fallback_idx=0)
    status_col = next((c for c in primary_cols if "status" in c.lower()), None)

    # Identify grouping dimension cleanly (preferring secondary dimension table name column when prompted e.g. "by department" / "by customer name")
    group_col: str | None = None
    if wants_join and secondary_tbl:
        sec_short = secondary_tbl.split(".")[-1].lower()
        sec_stem = sec_short[:-1] if sec_short.endswith("s") and len(sec_short) > 3 else sec_short
        if re.search(rf"\b(?:by|per)\s+{re.escape(sec_stem)}\b|\b{re.escape(sec_stem)}\s+name\b", pl):
            dim_name = _pick_column(secondary_cols, (f"{sec_stem}_name", "name", "title", "category", "region"), fallback_idx=1)
            group_col = f"b.{dim_name}"

    if group_col is None:
        for dim in ("region", "segment", "category", "status", "country", "department_id", "currency", "txn_type", "account_type"):
            if dim in pl or (dim.replace("_id", "") in pl):
                found = next((c for c in primary_cols if c.lower() == dim), None)
                if found:
                    group_col = f"a.{found}" if wants_join else found
                    break
                if wants_join and secondary_cols:
                    found2 = next((c for c in secondary_cols if dim.replace("_id", "") in c.lower()), None)
                    if found2:
                        group_col = f"b.{found2}"
                        break

    # Build WHERE conditions (SARGable!)
    where_parts: list[str] = []
    prefix = "a." if wants_join else ""
    date_preds, date_rationale = _extract_date_predicates(pl, date_col, prefix, target)
    where_parts.extend(date_preds)

    if status_col:
        for st in ("completed", "active", "pending", "cancelled", "closed", "posted", "open", "shipped"):
            if re.search(rf"\b{st}\b", pl):
                where_parts.append(f"{prefix}{status_col} = '{st.upper()}'")
                break

    region_col = next((c for c in primary_cols if c.lower() == "region"), None)
    if region_col:
        for reg in ("emea", "apac", "latam"):
            if re.search(rf"\b{reg}\b", pl):
                where_parts.append(f"{prefix}{region_col} = '{reg.upper()}'")
                break
        else:
            if re.search(r"\bNA\b", p) or re.search(r"\b(?:in\s+na|na\s+region|region\s*=\s*'?na'?)\b", pl):
                where_parts.append(f"{prefix}{region_col} = 'NA'")

    where_parts.extend(_extract_numeric_filters(pl, primary_cols, prefix))
    where_clause = f"\nWHERE {' AND '.join(where_parts)}" if where_parts else ""
    rationale: list[str] = []

    # Detect explicit sort column & direction
    sort_dir = "ASC" if re.search(r"\b(?:asc|ascending|lowest|smallest|cheapest|oldest)\b", pl) else "DESC"
    explicit_order_col = amount_col
    ord_m = re.search(r"\b(?:order(?:ed)?\s+by|sort(?:ed)?\s+by)\s+([a-z_][a-z0-9_]*)\b", pl)
    if ord_m:
        cand = ord_m.group(1).lower()
        found_ord = next((c for c in primary_cols if c.lower() == cand), None)
        if found_ord:
            explicit_order_col = found_ord

    # Case 0: Specialized Oracle & Teradata enterprise patterns (CONNECT BY, PIVOT, VOLATILE TABLE, SAMPLE)
    if target == SQLDialect.ORACLE and re.search(r"\b(?:connect\s+by|hierarchy|hierarchical|org\s+tree)\b", pl):
        parent_col = next((c for c in primary_cols if any(k in c.lower() for k in ("manager_id", "parent_id", "supervisor_id"))), None)
        if parent_col:
            name_col = _pick_column(primary_cols, ("full_name", "name", "title"), fallback_idx=min(1, len(primary_cols) - 1))
            sql = (
                f"SELECT {id_col}, {name_col}, {parent_col}, LEVEL AS org_level\n"
                f"FROM {primary_tbl}\n"
                f"START WITH {parent_col} IS NULL\n"
                f"CONNECT BY PRIOR {id_col} = {parent_col}"
            )
            rationale.append(f"Used Oracle START WITH ... CONNECT BY PRIOR hierarchical query on {primary_tbl}.")
            return {
                "dialect": target.value,
                "sql": format_sql(sql),
                "tables_used": [primary_tbl],
                "rationale": rationale,
            }

    if target == SQLDialect.ORACLE and re.search(r"\bpivot\b", pl) and status_col:
        row_dim = group_col.split(".")[-1] if group_col else _pick_column(primary_cols, ("region", "segment", "category", "department_id"), fallback_idx=min(1, len(primary_cols) - 1))
        val_col = amount_col
        sql = (
            f"SELECT {row_dim}, completed_amt, pending_amt\n"
            f"FROM (\n"
            f"  SELECT {row_dim}, {status_col}, {val_col} FROM {primary_tbl}\n"
            f")\n"
            f"PIVOT (\n"
            f"  SUM({val_col}) FOR {status_col} IN ('COMPLETED' AS completed_amt, 'PENDING' AS pending_amt)\n"
            f")"
        )
        rationale.append(f"Used Oracle PIVOT on {primary_tbl} aggregating {val_col} by {row_dim} across {status_col}.")
        return {
            "dialect": target.value,
            "sql": format_sql(sql),
            "tables_used": [primary_tbl],
            "rationale": rationale,
        }

    if target == SQLDialect.TERADATA and re.search(r"\bvolatile\s+table\b", pl):
        tbl_m = re.search(r"\bvolatile\s+table\s+([a-z_][a-z0-9_]*)\b", pl)
        vt_name = tbl_m.group(1) if tbl_m else "vt_stage_results"
        proj = ", ".join(primary_cols[:5])
        sql = (
            f"CREATE MULTISET VOLATILE TABLE {vt_name} AS (\n"
            f"  SELECT {proj}\n"
            f"  FROM {primary_tbl}"
            f"{where_clause}\n"
            f") WITH DATA\n"
            f"PRIMARY INDEX ({id_col})\n"
            f"ON COMMIT PRESERVE ROWS"
        )
        rationale.append(
            f"Created Teradata MULTISET VOLATILE TABLE '{vt_name}' with explicit PRIMARY INDEX ({id_col}) and ON COMMIT PRESERVE ROWS."
        )
        if date_rationale:
            rationale.append(date_rationale)
        return {
            "dialect": target.value,
            "sql": sql,
            "tables_used": [primary_tbl],
            "rationale": rationale,
        }

    td_sample_m = re.search(r"\bsample\s+(?:of\s+)?(\d+(?:\.\d+)?)\b", pl) if target == SQLDialect.TERADATA else None
    if td_sample_m:
        sample_val = td_sample_m.group(1)
        proj = ", ".join(primary_cols[:7])
        sql = (
            f"LOCKING ROW FOR ACCESS\n"
            f"SELECT {proj}\n"
            f"FROM {primary_tbl}"
            f"{where_clause}\n"
            f"SAMPLE {sample_val}"
        )
        rationale.append(f"Used Teradata-native SAMPLE {sample_val} with LOCKING ROW FOR ACCESS.")
        if date_rationale:
            rationale.append(date_rationale)
        return {
            "dialect": target.value,
            "sql": format_sql(sql),
            "tables_used": [primary_tbl],
            "rationale": rationale,
        }

    # Case 0b: Multi-table reconciliation / MERGE staging read (CTE + LEFT JOIN across both tables)
    wants_merge_reconcile = (
        wants_join
        and secondary_tbl is not None
        and bool(re.search(r"\b(?:reconcil\w*|merge\s+staging|merge[- ]read|staging\s+read)\b", pl))
    )
    if wants_merge_reconcile and secondary_tbl is not None:
        fact_names = {"orders", "order_items", "transactions", "invoices", "payments", "sales", "events", "shipments"}
        entity_names = {"accounts", "customers", "products", "departments", "employees"}
        p_short = primary_tbl.split(".")[-1].lower()
        s_short = secondary_tbl.split(".")[-1].lower()
        if (p_short in entity_names and s_short in fact_names) or (
            any(c.lower() == "balance" for c in primary_cols)
            and any(c.lower() in ("total_amount", "amount") for c in secondary_cols)
        ):
            src_tbl, src_cols = secondary_tbl, secondary_cols
            tgt_tbl, tgt_cols = primary_tbl, primary_cols
        else:
            src_tbl, src_cols = primary_tbl, primary_cols
            tgt_tbl, tgt_cols = secondary_tbl, secondary_cols

        jkey = _find_join_key(src_cols, tgt_cols)
        assert jkey is not None
        src_metric = _find_metric_column(src_cols, pl) or _pick_column(src_cols, METRIC_COL_HINTS, fallback_idx=0)
        src_short = src_tbl.split(".")[-1].lower()
        if src_short.endswith("ies") and len(src_short) > 4:
            src_stem = src_short[:-3] + "y"
        elif src_short.endswith("s") and len(src_short) > 3:
            src_stem = src_short[:-1]
        else:
            src_stem = src_short
        agg_alias = f"{src_stem}_total"

        src_date_col = _pick_column(src_cols, ("order_date", "txn_date", "hire_date", "created_at", "opened_date", "date"), fallback_idx=0)
        src_where_parts, src_date_rat = _extract_date_predicates(pl, src_date_col, "", target)
        src_status_col = next((c for c in src_cols if "status" in c.lower()), None)
        if src_status_col:
            for st in ("completed", "active", "pending", "cancelled", "closed", "posted", "open", "shipped"):
                if re.search(rf"\b{st}\b", pl):
                    src_where_parts.append(f"{src_status_col} = '{st.upper()}'")
                    break
        src_region_col = next((c for c in src_cols if c.lower() == "region"), None)
        if src_region_col:
            for reg in ("emea", "apac", "latam"):
                if re.search(rf"\b{reg}\b", pl):
                    src_where_parts.append(f"{src_region_col} = '{reg.upper()}'")
                    break
            else:
                if re.search(r"\bNA\b", p) or re.search(r"\b(?:in\s+na|na\s+region|region\s*=\s*'?na'?)\b", pl):
                    src_where_parts.append(f"{src_region_col} = 'NA'")
        src_where_parts.extend(_extract_numeric_filters(pl, src_cols, ""))
        src_where = f"\n  WHERE {' AND '.join(src_where_parts)}" if src_where_parts else ""

        tgt_id = _pick_column(tgt_cols, ("_id", "id"), fallback_idx=0)
        tgt_metric = _find_metric_column(tgt_cols, pl)
        tgt_proj_cols: list[str] = [tgt_id]
        if jkey not in tgt_proj_cols:
            tgt_proj_cols.append(jkey)
        if tgt_metric and tgt_metric not in tgt_proj_cols:
            tgt_proj_cols.append(tgt_metric)
        if len(tgt_proj_cols) < 3:
            extra_col = next(
                (c for c in tgt_cols if c not in tgt_proj_cols and any(k in c.lower() for k in ("name", "status", "type"))),
                None,
            )
            if extra_col:
                tgt_proj_cols.append(extra_col)

        outer_proj = ", ".join([f"a.{c}" for c in tgt_proj_cols] + [f"COALESCE(s.{agg_alias}, 0) AS {agg_alias}"])
        sql = (
            f"WITH src_totals AS (\n"
            f"  SELECT {jkey}, SUM({src_metric}) AS {agg_alias}\n"
            f"  FROM {src_tbl}"
            f"{src_where}\n"
            f"  GROUP BY {jkey}\n"
            f")\n"
            f"SELECT {outer_proj}\n"
            f"FROM {tgt_tbl} a\n"
            f"LEFT JOIN src_totals s ON a.{jkey} = s.{jkey}\n"
            f"ORDER BY a.{tgt_id} ASC"
        )
        if limit_n:
            sql = _apply_row_limit(sql, limit_n, target)
        rationale.append(
            f"Used CTE (src_totals) aggregating {src_tbl} by {jkey} and LEFT JOIN against {tgt_tbl} for merge staging reconciliation in {target.value}."
        )
        if src_date_rat:
            rationale.append(src_date_rat)
        return {
            "dialect": target.value,
            "sql": format_sql(sql),
            "tables_used": [src_tbl, tgt_tbl],
            "rationale": rationale,
        }

    # Case 1: Window / Per-Group Ranking / Latest record (highlights Teradata QUALIFY vs Oracle/MSSQL CTE!)
    if wants_rank_per_group and not (wants_agg and not any(k in pl for k in ("latest", "most recent", "rank", "qualify", "row_number", "dedup"))):
        part_col = next(
            (c for c in primary_cols if c.lower() in ("customer_id", "department_id", "account_id", "region", "category")),
            id_col,
        )
        order_metric = date_col if any(k in pl for k in ("latest", "most recent", "last")) else amount_col
        proj_cols = ", ".join(primary_cols[:6])
        rank_limit = limit_n or 1

        if target == SQLDialect.TERADATA:
            sql = (
                f"LOCKING ROW FOR ACCESS\n"
                f"SELECT {proj_cols}\n"
                f"FROM {primary_tbl}"
                f"{where_clause}\n"
                f"QUALIFY ROW_NUMBER() OVER (PARTITION BY {part_col} ORDER BY {order_metric} DESC) <= {rank_limit}"
            )
            rationale.append("Used Teradata-native QUALIFY with LOCKING ROW FOR ACCESS to avoid nested derived-table spool overhead.")
        else:
            sql = (
                f"WITH ranked_rows AS (\n"
                f"  SELECT {proj_cols},\n"
                f"         ROW_NUMBER() OVER (PARTITION BY {part_col} ORDER BY {order_metric} DESC) AS rn\n"
                f"  FROM {primary_tbl}"
                f"{where_clause}\n"
                f")\n"
                f"SELECT {proj_cols}\n"
                f"FROM ranked_rows\n"
                f"WHERE rn <= {rank_limit}\n"
                f"ORDER BY {order_metric} DESC"
            )
            rationale.append(f"Used ANSI CTE with ROW_NUMBER() window function for deterministic per-group ranking in {target.value}.")
        if date_rationale:
            rationale.append(date_rationale)
        return {
            "dialect": target.value,
            "sql": format_sql(sql),
            "tables_used": [primary_tbl],
            "rationale": rationale,
        }

    # Case 2: Aggregation / Revenue / Monthly / Summary (with optional Join)
    elif wants_agg:
        is_count_only = False
        if primary_metric and any(re.search(rf"\b{k}\b", pl) for k in ("sum", "total", "revenue", "sales", "spend", "payroll")):
            agg_fn = f"SUM({prefix}{primary_metric})"
            agg_alias = primary_metric if primary_metric.startswith("total_") else f"total_{primary_metric}"
        elif primary_metric and any(re.search(rf"\b{k}\b", pl) for k in ("average", "avg", "mean")):
            agg_fn = f"AVG({prefix}{primary_metric})"
            agg_alias = f"avg_{primary_metric}"
        else:
            is_count_only = True
            agg_fn = "COUNT(*)"
            agg_alias = "record_count"

        if wants_monthly and any(d in date_col.lower() for d in ("date", "created", "time")):
            month_sel, month_grp = _month_bucket_expr(f"{prefix}{date_col}", target)
            if wants_join and secondary_tbl:
                jkey = _find_join_key(primary_cols, secondary_cols)
                agg_select = (
                    f"{month_sel},\n       {agg_fn} AS {agg_alias}"
                    if is_count_only
                    else f"{month_sel},\n       COUNT(*) AS row_count,\n       {agg_fn} AS {agg_alias}"
                )
                sql = (
                    f"SELECT {agg_select}\n"
                    f"FROM {primary_tbl} a\n"
                    f"INNER JOIN {secondary_tbl} b ON a.{jkey} = b.{jkey}"
                    f"{where_clause}\n"
                    f"GROUP BY {month_grp}\n"
                    f"ORDER BY {month_grp} ASC"
                )
                rationale.append(
                    f"Aggregated {primary_tbl} monthly using {target.value}-idiomatic expression ({month_grp}) joined to {secondary_tbl} on {jkey}."
                )
            else:
                agg_select = (
                    f"{month_sel},\n       {agg_fn} AS {agg_alias}"
                    if is_count_only
                    else f"{month_sel},\n       COUNT(*) AS row_count,\n       {agg_fn} AS {agg_alias}"
                )
                sql = (
                    f"SELECT {agg_select}\n"
                    f"FROM {primary_tbl}"
                    f"{where_clause}\n"
                    f"GROUP BY {month_grp}\n"
                    f"ORDER BY {month_grp} ASC"
                )
                rationale.append(
                    f"Aggregated {primary_tbl} monthly using {target.value}-idiomatic expression ({month_grp}) with explicit projection."
                )
        elif wants_join and secondary_tbl:
            jkey = _find_join_key(primary_cols, secondary_cols)
            name_col = _pick_column(secondary_cols, ("name", "title", "category", "region", "segment"), fallback_idx=1)
            grp = group_col or f"b.{name_col}"
            if "." not in grp:
                grp = f"a.{grp}"
            agg_select = (
                f"{grp},\n       {agg_fn} AS {agg_alias}"
                if is_count_only
                else f"{grp},\n       COUNT(*) AS row_count,\n       {agg_fn} AS {agg_alias}"
            )
            sql = (
                f"SELECT {agg_select}\n"
                f"FROM {primary_tbl} a\n"
                f"INNER JOIN {secondary_tbl} b ON a.{jkey} = b.{jkey}"
                f"{where_clause}\n"
                f"GROUP BY {grp}\n"
                f"ORDER BY {agg_alias} DESC"
            )
            rationale.append(f"Joined {primary_tbl} and {secondary_tbl} on {jkey} using explicit ANSI INNER JOIN.")
        else:
            grp = group_col or _pick_column(primary_cols, ("region", "category", "status", "segment", "department_id", "txn_type"), fallback_idx=min(1, len(primary_cols) - 1))
            agg_select = (
                f"{grp},\n       {agg_fn} AS {agg_alias}"
                if is_count_only
                else f"{grp},\n       COUNT(*) AS row_count,\n       {agg_fn} AS {agg_alias}"
            )
            sql = (
                f"SELECT {agg_select}\n"
                f"FROM {primary_tbl}"
                f"{where_clause}\n"
                f"GROUP BY {grp}\n"
                f"ORDER BY {agg_alias} DESC"
            )
            rationale.append(f"Aggregated {primary_tbl} grouped by {grp} with explicit projection (no SELECT *).")

        if limit_n:
            sql = _apply_row_limit(sql, limit_n, target)
            rationale.append(f"Applied {target.value}-idiomatic top-{limit_n} row limit.")

    # Case 3: Standard Filtered / Joined Projection Query
    else:
        if wants_join and secondary_tbl:
            jkey = _find_join_key(primary_cols, secondary_cols)
            cols_a = [f"a.{c}" for c in primary_cols[:4]]
            cols_b = [f"b.{c}" for c in secondary_cols[:3] if c != jkey]
            proj = ", ".join(cols_a + cols_b)
            sql = (
                f"SELECT {proj}\n"
                f"FROM {primary_tbl} a\n"
                f"INNER JOIN {secondary_tbl} b ON a.{jkey} = b.{jkey}"
                f"{where_clause}\n"
                f"ORDER BY a.{explicit_order_col} {sort_dir}"
            )
            rationale.append(f"Generated explicit ANSI INNER JOIN between {primary_tbl} and {secondary_tbl} on {jkey}.")
        else:
            proj = ", ".join(primary_cols[:7])
            sql = (
                f"SELECT {proj}\n"
                f"FROM {primary_tbl}"
                f"{where_clause}\n"
                f"ORDER BY {explicit_order_col} {sort_dir}"
            )
            rationale.append(f"Projected explicit columns from {primary_tbl} avoiding SELECT *.")

        if limit_n:
            sql = _apply_row_limit(sql, limit_n, target)
            rationale.append(f"Applied {target.value}-idiomatic row limit ({limit_n}).")

    if date_rationale:
        rationale.append(date_rationale)

    return {
        "dialect": target.value,
        "sql": format_sql(sql),
        "tables_used": [t for t in (primary_tbl, secondary_tbl if wants_join else None) if t],
        "rationale": rationale,
    }
