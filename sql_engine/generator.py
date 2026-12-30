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


def _apply_row_limit(select_sql: str, limit_n: int, dialect: SQLDialect) -> str:
    if dialect == SQLDialect.MSSQL:
        return re.sub(r"^SELECT\s+", f"SELECT TOP ({limit_n}) ", select_sql, count=1, flags=re.IGNORECASE)
    if dialect == SQLDialect.TERADATA:
        return re.sub(r"^SELECT\s+", f"SELECT TOP {limit_n} ", select_sql, count=1, flags=re.IGNORECASE)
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

    year_m = re.search(r"\b(20\d{2})\b", pl)
    filter_year = int(year_m.group(1)) if year_m else None

    wants_rank_per_group = any(
        kw in pl for kw in ("latest", "most recent", "rank", "per ", "each ", "dedup", "duplicate", "row_number", "qualify", "highest per", "top 1 per")
    )
    wants_agg = any(
        re.search(pat, pl)
        for pat in (
            r"\btotal\b", r"\bsum\b", r"\brevenue\b", r"\bcount\b", r"\baverage\b", r"\bavg\b",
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
    if filter_year and any(d in date_col.lower() for d in ("date", "created", "time")):
        if target in (SQLDialect.ORACLE, SQLDialect.TERADATA):
            where_parts.append(f"{prefix}{date_col} >= DATE '{filter_year}-01-01'")
            where_parts.append(f"{prefix}{date_col} < DATE '{filter_year + 1}-01-01'")
        else:
            where_parts.append(f"{prefix}{date_col} >= '{filter_year}-01-01'")
            where_parts.append(f"{prefix}{date_col} < '{filter_year + 1}-01-01'")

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

    # Case 2: Aggregation / Revenue / Summary (with optional Join)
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

        if wants_join and secondary_tbl:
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

    if filter_year:
        rationale.append(f"Used SARGable date range predicates for year {filter_year} instead of YEAR(col).")

    return {
        "dialect": target.value,
        "sql": format_sql(sql),
        "tables_used": [t for t in (primary_tbl, secondary_tbl if wants_join else None) if t],
        "rationale": rationale,
    }
