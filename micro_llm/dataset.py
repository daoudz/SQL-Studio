"""Hybrid Public + Multi-Dialect SQL Training & Evaluation Corpus Builder (Oracle, Teradata, MSSQL, MySQL, SQLite)."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from micro_llm.config import DIALECT_LABELS, ISSUE_LABELS
from sql_engine.dialects import SQLDialect
from sql_engine.transpiler import transpile_sql
from sql_engine.validator import validate_sql


@dataclass
class SQLTrainingSample:
    task: str
    dialect: str
    prompt_text: str
    target_text: str
    dialect_id: int
    issue_labels: list[float]  # len == len(ISSUE_LABELS)
    source_sql: str
    validity_label: float | None = None
    supervise_dialect_issue: bool = True


DIALECT_TO_ID = {d: i for i, d in enumerate(DIALECT_LABELS)}

DOMAIN_TABLES: list[dict[str, object]] = [
    {
        "table": "orders",
        "alias": "o",
        "id": "order_id",
        "fk": "customer_id",
        "join_table": "customers",
        "join_alias": "c",
        "join_name": "customer_name",
        "date": "order_date",
        "metric": "total_amount",
        "dim": "region",
        "status": "status",
        "nullable_num": "discount",
        "cols": ["order_id", "customer_id", "order_date", "status", "total_amount", "region"],
    },
    {
        "table": "customers",
        "alias": "c",
        "id": "customer_id",
        "fk": "customer_id",
        "join_table": "orders",
        "join_alias": "o",
        "join_name": "order_date",
        "date": "created_at",
        "metric": "customer_id",
        "dim": "region",
        "status": "status",
        "nullable_num": "credit_limit",
        "cols": ["customer_id", "customer_name", "segment", "region", "country", "status"],
    },
    {
        "table": "products",
        "alias": "p",
        "id": "product_id",
        "fk": "product_id",
        "join_table": "order_items",
        "join_alias": "oi",
        "join_name": "quantity",
        "date": "created_at",
        "metric": "list_price",
        "dim": "category",
        "status": "category",
        "nullable_num": "unit_cost",
        "cols": ["product_id", "sku", "product_name", "category", "unit_cost", "list_price"],
    },
    {
        "table": "accounts",
        "alias": "a",
        "id": "account_id",
        "fk": "customer_id",
        "join_table": "customers",
        "join_alias": "c",
        "join_name": "customer_name",
        "date": "opened_date",
        "metric": "balance",
        "dim": "account_type",
        "status": "status",
        "nullable_num": "balance",
        "cols": ["account_id", "customer_id", "account_type", "balance", "currency", "status"],
    },
    {
        "table": "transactions",
        "alias": "t",
        "id": "txn_id",
        "fk": "account_id",
        "join_table": "accounts",
        "join_alias": "a",
        "join_name": "account_type",
        "date": "txn_date",
        "metric": "amount",
        "dim": "txn_type",
        "status": "status",
        "nullable_num": "fee_amount",
        "cols": ["txn_id", "account_id", "txn_date", "txn_type", "amount", "status"],
    },
    {
        "table": "employees",
        "alias": "e",
        "id": "employee_id",
        "fk": "department_id",
        "join_table": "departments",
        "join_alias": "d",
        "join_name": "department_name",
        "date": "hire_date",
        "metric": "salary",
        "dim": "title",
        "status": "title",
        "nullable_num": "bonus",
        "cols": ["employee_id", "full_name", "department_id", "title", "salary", "hire_date"],
    },
    {
        "table": "invoices",
        "alias": "inv",
        "id": "invoice_id",
        "fk": "vendor_id",
        "join_table": "vendors",
        "join_alias": "v",
        "join_name": "vendor_name",
        "date": "invoice_date",
        "metric": "net_amount",
        "dim": "currency",
        "status": "status",
        "nullable_num": "tax_amount",
        "cols": ["invoice_id", "vendor_id", "invoice_date", "net_amount", "currency", "status"],
    },
    {
        "table": "shipments",
        "alias": "s",
        "id": "shipment_id",
        "fk": "warehouse_id",
        "join_table": "warehouses",
        "join_alias": "w",
        "join_name": "warehouse_name",
        "date": "ship_date",
        "metric": "freight_cost",
        "dim": "carrier",
        "status": "status",
        "nullable_num": "discount",
        "cols": ["shipment_id", "warehouse_id", "ship_date", "freight_cost", "carrier", "status"],
    },
]

STATUS_VALUES = ("COMPLETED", "ACTIVE", "POSTED", "OPEN", "PENDING", "SHIPPED", "CANCELLED")
REGION_VALUES = ("EMEA", "NA", "APAC", "LATAM", "WEST", "EAST")
YEARS = (2023, 2024, 2025, 2026)
LIMITS = (3, 5, 10, 20, 25, 50, 100)


def extract_issue_vector(sql: str, dialect: str) -> list[float]:
    """Deterministically compute multi-label issue targets matching ISSUE_LABELS."""
    s = sql
    su = s.upper()
    vec = [0.0] * len(ISSUE_LABELS)
    idx = {name: i for i, name in enumerate(ISSUE_LABELS)}

    if re.search(r"\b(?:SELECT|SEL)\s+(?:DISTINCT\s+)?(?:TOP\s+\(?\d+\)?\s+)?(?:\w+\.)?\*", s, re.IGNORECASE):
        vec[idx["select_star"]] = 1.0
    if re.search(
        r"\bWHERE\b[\s\S]*?\b(YEAR|TRUNC|UPPER|LOWER|MONTH|TO_CHAR|DATE_FORMAT)\s*\(\s*[`\[\]a-zA-Z_][\w.`\[\]]*",
        s,
        re.IGNORECASE,
    ):
        vec[idx["non_sargable"]] = 1.0
    if re.search(r"\bNOT\s+IN\s*\(\s*(?:SELECT|SEL)\b", s, re.IGNORECASE):
        vec[idx["not_in_subquery"]] = 1.0
    if "ROWNUM" in su and "ORDER BY" in su:
        vec[idx["oracle_rownum_order"]] = 1.0
    if "(+)" in s:
        vec[idx["oracle_outer_plus"]] = 1.0
    if re.match(r"^\s*SEL\b", s, re.IGNORECASE) or (dialect == "teradata" and "LOCKING" in su):
        vec[idx["teradata_sel_or_lock"]] = 1.0
    if "NOLOCK" in su:
        vec[idx["mssql_nolock"]] = 1.0
    if re.match(r"^\s*(?:DELETE|UPDATE)\b", s, re.IGNORECASE) and "WHERE" not in su:
        vec[idx["missing_where_dml"]] = 1.0
    if re.search(r"\bLIKE\s+N?'%", s, re.IGNORECASE):
        vec[idx["leading_wildcard"]] = 1.0
    if re.search(r"\bUNION\b(?!\s+ALL\b)", s, re.IGNORECASE):
        vec[idx["union_dedup"]] = 1.0
    return vec


def _make_prompt(task: str, dialect: str, user_input: str, schema_hint: str = "") -> str:
    schema_part = f"<|schema|>{schema_hint}" if schema_hint else ""
    return f"<|task:{task}|><|dialect:{dialect}|>{schema_part}<|in|>{user_input}<|out|>"


def _maybe_multiline(sql: str, rng: random.Random, prob: float = 0.25) -> str:
    if rng.random() >= prob:
        return sql
    out = re.sub(r"\s+(FROM|WHERE|INNER JOIN|LEFT JOIN|GROUP BY|ORDER BY|QUALIFY|FETCH FIRST|LIMIT)\b", r"\n\1", sql)
    out = re.sub(r"\s+AND\s+", "\n  AND ", out, count=1)
    return out


def _top_n_query(d: str, dom: dict[str, object], limit: int, year: int, status: str) -> str:
    tbl = dom["table"]
    cols = ", ".join(dom["cols"][:4])  # type: ignore[index]
    dt = dom["date"]
    met = dom["metric"]
    st = dom["status"]
    date_lit = f"DATE '{year}-01-01'" if d in ("oracle", "teradata") else f"'{year}-01-01'"
    next_lit = f"DATE '{year + 1}-01-01'" if d in ("oracle", "teradata") else f"'{year + 1}-01-01'"
    if d == "oracle":
        return f"SELECT {cols} FROM {tbl} WHERE {dt} >= {date_lit} AND {dt} < {next_lit} AND {st} = '{status}' ORDER BY {met} DESC FETCH FIRST {limit} ROWS ONLY"
    if d == "teradata":
        return f"LOCKING ROW FOR ACCESS SELECT TOP {limit} {cols} FROM {tbl} WHERE {dt} >= {date_lit} AND {dt} < {next_lit} AND {st} = '{status}' ORDER BY {met} DESC"
    if d == "mssql":
        return f"SELECT TOP ({limit}) {cols} FROM {tbl} WHERE {dt} >= {date_lit} AND {dt} < {next_lit} AND {st} = '{status}' ORDER BY {met} DESC"
    return f"SELECT {cols} FROM {tbl} WHERE {dt} >= {date_lit} AND {dt} < {next_lit} AND {st} = '{status}' ORDER BY {met} DESC LIMIT {limit}"


def _simple_null_query(d: str, dom: dict[str, object], limit: int) -> str:
    tbl = dom["table"]
    id_col = dom["id"]
    n_col = dom["nullable_num"]
    met = dom["metric"]
    if d == "oracle":
        return f"SELECT {id_col}, NVL({n_col}, 0) AS {n_col} FROM {tbl} ORDER BY {met} DESC FETCH FIRST {limit} ROWS ONLY"
    if d == "teradata":
        return f"SELECT TOP {limit} {id_col}, ZEROIFNULL({n_col}) AS {n_col} FROM {tbl} ORDER BY {met} DESC"
    if d == "mssql":
        return f"SELECT TOP ({limit}) {id_col}, ISNULL({n_col}, 0) AS {n_col} FROM [dbo].[{tbl}] ORDER BY {met} DESC"
    if d == "mysql":
        return f"SELECT {id_col}, IFNULL({n_col}, 0) FROM {tbl} LIMIT {limit}"
    return f"SELECT {id_col}, COALESCE({n_col}, 0) FROM {tbl} LIMIT {limit}"


def _window_latest_query(d: str, dom: dict[str, object]) -> str:
    tbl = dom["table"]
    cols = ", ".join(dom["cols"][:4])  # type: ignore[index]
    fk = dom["fk"]
    dt = dom["date"]
    if d == "teradata":
        return f"LOCKING ROW FOR ACCESS SELECT {cols} FROM {tbl} QUALIFY ROW_NUMBER() OVER (PARTITION BY {fk} ORDER BY {dt} DESC) = 1"
    return f"WITH ranked AS (SELECT {cols}, ROW_NUMBER() OVER (PARTITION BY {fk} ORDER BY {dt} DESC) AS rn FROM {tbl}) SELECT {cols} FROM ranked WHERE rn = 1"


def _agg_join_query(d: str, dom: dict[str, object], year: int) -> str:
    tbl, a = dom["table"], dom["alias"]
    jtbl, ja = dom["join_table"], dom["join_alias"]
    fk, jname = dom["fk"], dom["join_name"]
    met, dt = dom["metric"], dom["date"]
    null_fn = {"oracle": "COALESCE", "teradata": "ZEROIFNULL", "mssql": "ISNULL", "mysql": "IFNULL", "sqlite": "COALESCE"}[d]
    agg_expr = f"SUM({null_fn}({a}.{met}))" if null_fn == "ZEROIFNULL" else f"SUM({null_fn}({a}.{met}, 0))"
    date_lit = f"DATE '{year}-01-01'" if d in ("oracle", "teradata") else f"'{year}-01-01'"
    return (
        f"SELECT {ja}.{jname}, COUNT(*) AS cnt, {agg_expr} AS total_{met} "
        f"FROM {tbl} {a} INNER JOIN {jtbl} {ja} ON {a}.{fk} = {ja}.{fk} "
        f"WHERE {a}.{dt} >= {date_lit} GROUP BY {ja}.{jname} ORDER BY total_{met} DESC"
    )


def _build_raw_classify_sql(d: str, dom: dict[str, object], rng: random.Random) -> str:
    """Build diverse, unmistakable dialect-specific SQL (both clean and with anti-patterns) for tag-free classification."""
    tbl = str(dom["table"])
    alias = str(dom["alias"])
    jtbl = str(dom["join_table"])
    jalias = str(dom["join_alias"])
    id_col = str(dom["id"])
    fk = str(dom["fk"])
    dt = str(dom["date"])
    met = str(dom["metric"])
    dim = str(dom["dim"])
    st = str(dom["status"])
    n_col = str(dom["nullable_num"])
    cols = list(dom["cols"])  # type: ignore[arg-type]
    cols_str = ", ".join(cols[:4])
    year = rng.choice(YEARS)
    limit = rng.choice(LIMITS)
    status = rng.choice(STATUS_VALUES)
    region = rng.choice(REGION_VALUES)

    v = rng.randint(0, 12)

    if d == "oracle":
        if v == 0:
            return f"SELECT {id_col}, NVL({n_col}, 0) FROM {tbl} WHERE {dt} >= DATE '{year}-01-01' FETCH FIRST {limit} ROWS ONLY"
        if v == 1:
            return f"SELECT * FROM {tbl} WHERE ROWNUM <= {limit} ORDER BY {met} DESC"
        if v == 2:
            return f"SELECT {id_col}, NVL({met}, 0) FROM {tbl} WHERE ROWNUM <= {limit} ORDER BY {met} DESC"
        if v == 3:
            return f"SELECT * FROM {tbl} WHERE YEAR({dt}) = {year} AND ROWNUM <= {limit} ORDER BY {met} DESC"
        if v == 4:
            if rng.random() < 0.5:
                return f"SELECT {alias}.{id_col}, {jalias}.{dom['join_name']} FROM {tbl} {alias}, {jtbl} {jalias} WHERE {alias}.{fk} = {jalias}.{fk}(+)"
            return f"SELECT a.{id_col}, b.{dom['join_name']} FROM {tbl} a, {jtbl} b WHERE a.{fk} = b.{fk}(+) AND a.{st} = '{status}'"
        if v == 5:
            return f"SELECT NVL({met}, 0), TO_CHAR({dt}, 'YYYY-MM') FROM {tbl} WHERE TRUNC({dt}) = DATE '{year}-06-15'"
        if v == 6:
            return f"SELECT * FROM {tbl} WHERE TRUNC({dt}) = DATE '{year}-01-15' FETCH FIRST {limit} ROWS ONLY"
        if v == 7:
            return f"SELECT /*+ INDEX(o idx_dt) */ {cols_str} FROM {tbl} o WHERE {dt} >= TO_DATE('{year}-01-01', 'YYYY-MM-DD') FETCH FIRST {limit} ROWS ONLY"
        if v == 8:
            return "SELECT SYSDATE, USER FROM DUAL"
        if v == 9:
            return f"SELECT {id_col}, {met} FROM {tbl} WHERE {fk} NOT IN (SELECT {fk} FROM {jtbl}) FETCH FIRST {limit} ROWS ONLY"
        if v == 10:
            return f"SELECT {cols_str} FROM {tbl} WHERE UPPER({dim}) = '{region}' UNION SELECT {cols_str} FROM {tbl} WHERE {st} = '{status}'"
        if v == 11:
            return f"SELECT {id_col}, {met} FROM {tbl} WHERE ROWNUM <= {limit} ORDER BY {dt} DESC"
        return _top_n_query("oracle", dom, limit, year, status)

    if d == "teradata":
        if v == 0:
            return f"LOCKING ROW FOR ACCESS SELECT {cols_str} FROM {tbl} QUALIFY ROW_NUMBER() OVER (PARTITION BY {fk} ORDER BY {dt} DESC) = 1"
        if v == 1:
            return f"SEL * FROM {tbl} WHERE {st} = '{status}' SAMPLE {limit}"
        if v == 2:
            return f"SEL {id_col}, {met} FROM {tbl} SAMPLE {limit}"
        if v == 3:
            return f"SEL {id_col}, ZEROIFNULL({n_col}) FROM {tbl} WHERE YEAR({dt}) = {year}"
        if v == 4:
            return f"SELECT TOP {limit} {id_col}, ZEROIFNULL({met}) FROM {tbl} QUALIFY ROW_NUMBER() OVER (PARTITION BY {fk} ORDER BY {dt} DESC) = 1"
        if v == 5:
            return f"SELECT TOP {limit} {id_col}, ZEROIFNULL({met}) AS amt FROM {tbl} WHERE {dt} >= DATE '{year}-01-01' ORDER BY amt DESC"
        if v == 6:
            return f"SEL * FROM {tbl} WHERE {fk} NOT IN (SELECT {fk} FROM {jtbl}) UNION SEL * FROM {tbl}"
        if v == 7:
            return f"LOCKING ROW FOR ACCESS SELECT TOP {limit} {cols_str} FROM {tbl} WHERE {dim} LIKE '%{region}%' ORDER BY {met} DESC"
        if v == 8:
            return f"SELECT {id_col}, NULLIFZERO({met}) FROM {tbl} QUALIFY RANK() OVER (PARTITION BY {dim} ORDER BY {met} DESC) <= {limit}"
        if v == 9:
            return f"LOCKING ROW FOR ACCESS SELECT {cols_str} FROM {tbl} WHERE UPPER({dim}) = '{region}'"
        if v == 10:
            return f"SEL TOP {limit} {cols_str} FROM {tbl} ORDER BY {dt} DESC"
        if v == 11:
            return f"DELETE FROM {tbl} ALL"
        return _top_n_query("teradata", dom, limit, year, status)

    if d == "mssql":
        if v == 0:
            return f"SELECT TOP ({limit}) {id_col}, ISNULL({n_col}, 0) FROM [dbo].[{tbl}] ORDER BY {met} DESC"
        if v == 1:
            return f"SELECT * FROM [dbo].[{tbl}] WITH (NOLOCK) WHERE {dim} LIKE '%{region}%'"
        if v == 2:
            return f"SELECT TOP ({limit}) {id_col}, ISNULL({met}, 0) FROM dbo.{tbl} WITH (NOLOCK) WHERE YEAR({dt}) = {year}"
        if v == 3:
            return f"SELECT TOP ({limit}) {cols_str} FROM {tbl} WITH (NOLOCK) WHERE YEAR({dt}) = {year} ORDER BY {met} DESC"
        if v == 4:
            return f"SELECT {id_col}, ISNULL({met}, 0) AS amt FROM {tbl} WITH (NOLOCK) WHERE {st} = '{status}'"
        if v == 5:
            return f"SELECT [{id_col}], [{met}] FROM [dbo].[{tbl}] WHERE {st} = '{status}' ORDER BY {met} DESC OFFSET 0 ROWS FETCH NEXT {limit} ROWS ONLY"
        if v == 6:
            return f"SELECT TOP ({limit}) [{id_col}], [{met}] FROM [dbo].[{tbl}] WHERE {dt} >= DATEADD(year, -1, GETDATE()) ORDER BY [{met}] DESC"
        if v == 7:
            return f"SELECT {cols_str} FROM [dbo].[{tbl}] WHERE {fk} NOT IN (SELECT {fk} FROM [dbo].[{jtbl}])"
        if v == 8:
            return f"SELECT {dim}, SUM(ISNULL({met}, 0)) AS total_amt FROM {tbl} WITH (NOLOCK) GROUP BY {dim} ORDER BY total_amt DESC"
        if v == 9:
            return f"SELECT TOP ({limit}) * FROM {tbl} WHERE YEAR({dt}) = {year} AND {dim} LIKE '%{region}'"
        if v == 10:
            return f"SELECT {id_col}, {met} FROM [dbo].[{tbl}] WHERE {st} = '{status}' UNION SELECT {id_col}, {met} FROM [dbo].[{tbl}] WHERE {dim} = '{region}'"
        if v == 11:
            return f"DELETE FROM [dbo].[{tbl}]"
        return _top_n_query("mssql", dom, limit, year, status)

    if d == "mysql":
        if v == 0:
            return f"SELECT {id_col}, IFNULL({n_col}, 0) FROM {tbl} LIMIT {limit}"
        if v == 1:
            return f"SELECT `{id_col}`, IFNULL(`{met}`, 0) AS amt FROM `{tbl}` ORDER BY amt DESC LIMIT {limit}"
        if v == 2:
            return f"SELECT `{id_col}`, `{dim}`, `{met}` FROM `{tbl}` WHERE `{st}` = '{status}' LIMIT {limit}"
        if v == 3:
            return f"SELECT {jalias}.{dom['join_name']}, COUNT(*) FROM {jtbl} {jalias} JOIN {tbl} {alias} ON {jalias}.{fk} = {alias}.{fk} GROUP BY {jalias}.{dom['join_name']} LIMIT {limit}"
        if v == 4:
            return f"SELECT {cols_str} FROM {tbl} WHERE YEAR({dt}) = {year} ORDER BY {met} DESC LIMIT {limit}"
        if v == 5:
            return f"SELECT * FROM `{tbl}` WHERE `{dim}` LIKE '%{region}%' LIMIT {limit}"
        if v == 6:
            return f"SELECT {id_col}, DATE_FORMAT({dt}, '%Y-%m') AS ym, IFNULL({met}, 0) FROM {tbl} WHERE {dt} >= '{year}-01-01' LIMIT {limit}"
        if v == 7:
            return f"SELECT {dim}, GROUP_CONCAT({id_col}) AS ids, SUM(IFNULL({met}, 0)) FROM {tbl} GROUP BY {dim} LIMIT {limit}"
        if v == 8:
            return f"SELECT {id_col}, IFNULL({n_col}, 0) FROM {tbl} WHERE {fk} NOT IN (SELECT {fk} FROM {jtbl}) LIMIT {limit}"
        if v == 9:
            return f"SELECT {cols_str} FROM `{tbl}` WHERE {dt} <= NOW() UNION SELECT {cols_str} FROM `{tbl}` WHERE {st} = '{status}'"
        if v == 10:
            return f"SELECT {alias}.{id_col}, {jalias}.{dom['join_name']}, {alias}.{met} FROM {tbl} {alias} INNER JOIN {jtbl} {jalias} ON {alias}.{fk} = {jalias}.{fk} ORDER BY {alias}.{met} DESC LIMIT {limit}"
        if v == 11:
            return f"DELETE FROM `{tbl}`"
        return _top_n_query("mysql", dom, limit, year, status)

    # sqlite
    if v in (0, 1, 2, 3):
        return f"SELECT {id_col}, COALESCE({n_col}, 0) FROM {tbl} WHERE STRFTIME('%Y', {dt}) = '{year}' LIMIT {limit}"
    if v in (4, 5):
        return f"PRAGMA table_info({tbl})"
    if v in (6, 7):
        return "SELECT sqlite_version()"
    if v == 8:
        return "SELECT name FROM sqlite_master WHERE type = 'table'"
    if v == 9:
        return f"DELETE FROM {tbl}"
    if v == 10:
        return f"UPDATE {tbl} SET {st} = '{status}'"
    return f"SELECT {id_col}, COALESCE({n_col}, 0) FROM {tbl} WHERE {st} = '{status}' ORDER BY {met} DESC LIMIT {limit}"


def _build_understand_pair(d: str, dom: dict[str, object], rng: random.Random) -> tuple[str, str]:
    tbl = str(dom["table"])
    alias = str(dom["alias"])
    jtbl = str(dom["join_table"])
    jalias = str(dom["join_alias"])
    jname = str(dom["join_name"])
    id_col = str(dom["id"])
    fk = str(dom["fk"])
    dt = str(dom["date"])
    met = str(dom["metric"])
    dim = str(dom["dim"])
    st = str(dom["status"])
    n_col = str(dom["nullable_num"])
    cols = list(dom["cols"])  # type: ignore[arg-type]
    cols_str = ", ".join(cols[:4])
    year = rng.choice(YEARS)
    limit = rng.choice(LIMITS)
    status = rng.choice(STATUS_VALUES)
    region = rng.choice(REGION_VALUES)

    variant = rng.randint(0, 13)
    if variant == 0:
        src = _top_n_query(d, dom, limit, year, status)
        tgt = f"{d} SELECT reads {tbl} filtered by {dt} in {year} and {st} = '{status}', sorted by {met} DESC, limited to {limit} rows."
    elif variant == 1:
        src = _agg_join_query(d, dom, year)
        tgt = f"{d} SELECT joins {tbl} with {jtbl} on {fk}, filters {dt} >= {year}, and aggregates COUNT and SUM({met}) grouped by {jname}."
    elif variant == 2:
        src = _window_latest_query(d, dom)
        tgt = f"{d} analytic query partitions {tbl} by {fk}, ranks by {dt} DESC, and returns the latest row per group."
    elif variant == 3:
        src = f"SELECT {id_col}, {met} FROM {tbl} WHERE {st} = '{status}'"
        tgt = f"{d} SELECT retrieves {id_col} and {met} from {tbl} filtered by {st} = '{status}'."
    elif variant == 4:
        if d == "oracle":
            src = f"SELECT * FROM {tbl} WHERE YEAR({dt}) = {year} AND ROWNUM <= {limit} ORDER BY {met} DESC"
            tgt = f"oracle SELECT reads all columns from {tbl} for year {year} using ROWNUM <= {limit} with ORDER BY {met} DESC."
        elif d == "mssql":
            src = f"SELECT TOP ({limit}) * FROM [dbo].[{tbl}] WITH (NOLOCK) WHERE {dim} LIKE '%{region}%' ORDER BY {met} DESC"
            tgt = f"mssql SELECT reads top {limit} rows from {tbl} with NOLOCK matching {dim} pattern '{region}', sorted by {met} DESC."
        elif d == "teradata":
            src = f"SEL * FROM {tbl} WHERE {fk} NOT IN (SELECT {fk} FROM {jtbl}) AND YEAR({dt}) = {year}"
            tgt = f"teradata SELECT reads all columns from {tbl} excluding {fk} in {jtbl} for year {year}."
        else:
            src = f"SELECT * FROM {tbl} WHERE YEAR({dt}) = {year} ORDER BY {met} DESC LIMIT {limit}"
            tgt = f"{d} SELECT reads all columns from {tbl} for year {year}, sorted by {met} DESC, limited to {limit} rows."
    elif variant == 5:
        src = _simple_null_query(d, dom, limit)
        tgt = f"{d} SELECT reads {id_col} and null-safe {n_col} from {tbl}, limited to {limit} rows."
    elif variant == 6:
        src = f"SELECT {dim}, COUNT(*) AS cnt, SUM({met}) AS total_{met} FROM {tbl} WHERE {st} = '{status}' GROUP BY {dim} ORDER BY total_{met} DESC"
        tgt = f"{d} SELECT aggregates {tbl} where {st} = '{status}', computing COUNT and SUM({met}) grouped by {dim}."
    elif variant == 7:
        src = f"SELECT {cols_str} FROM {tbl} a WHERE NOT EXISTS (SELECT 1 FROM {jtbl} b WHERE b.{fk} = a.{fk})"
        tgt = f"{d} anti-join SELECT returns rows from {tbl} with no matching {fk} in {jtbl}."
    elif variant == 8:
        src = f"SELECT {cols_str} FROM {tbl} WHERE {dim} = '{region}' ORDER BY {dt} DESC"
        tgt = f"{d} SELECT reads {tbl} filtered by {dim} = '{region}', ordered by {dt} DESC."
    elif variant == 9:
        cte_name = f"top_{tbl}"
        if d == "oracle":
            src = f"WITH {cte_name} AS (SELECT {fk}, SUM({met}) AS rev FROM {tbl} GROUP BY {fk}) SELECT * FROM {cte_name} FETCH FIRST {limit} ROWS ONLY"
        elif d == "mssql":
            src = f"WITH {cte_name} AS (SELECT {fk}, SUM({met}) AS rev FROM {tbl} GROUP BY {fk}) SELECT TOP ({limit}) * FROM {cte_name}"
        elif d == "teradata":
            src = f"WITH {cte_name} AS (SELECT {fk}, SUM({met}) AS rev FROM {tbl} GROUP BY {fk}) SELECT TOP {limit} * FROM {cte_name}"
        else:
            src = f"WITH {cte_name} AS (SELECT {fk}, SUM({met}) AS rev FROM {tbl} GROUP BY {fk}) SELECT * FROM {cte_name} LIMIT {limit}"
        tgt = f"{d} CTE query aggregates SUM({met}) by {fk} from {tbl} and returns {limit} rows."
    elif variant == 10 and d == "mssql":
        src = (
            f"SELECT TOP ({limit}) [{alias}].[{id_col}], [{jalias}].[{jname}] "
            f"FROM [dbo].[{tbl}] [{alias}] INNER JOIN [dbo].[{jtbl}] [{jalias}] "
            f"ON [{alias}].[{fk}] = [{jalias}].[{fk}] WITH (NOLOCK)"
        )
        tgt = f"mssql SELECT joins {tbl} with {jtbl} on {fk} with NOLOCK, returning top {limit} rows of {id_col} and {jname}."
    elif variant == 10 and d == "oracle":
        src = f"SELECT {id_col}, NVL({met}, 0) FROM {tbl} WHERE ROWNUM <= {limit} ORDER BY {met} DESC"
        tgt = f"oracle SELECT reads {id_col} and null-safe {met} from {tbl} using ROWNUM <= {limit} with ORDER BY {met} DESC."
    elif variant == 10 and d == "teradata":
        src = f"SEL * FROM {tbl} WHERE {fk} NOT IN (SELECT {fk} FROM {jtbl}) SAMPLE {limit}"
        tgt = f"teradata SELECT samples {limit} rows from {tbl} excluding {fk} in {jtbl}."
    elif variant == 10 and d == "mysql":
        src = f"SELECT `{fk}`, IFNULL(`{met}`, 0) FROM `{tbl}` WHERE {st} = '{status}' ORDER BY {met} DESC LIMIT {limit}"
        tgt = f"mysql SELECT reads {fk} and null-safe {met} from {tbl} where {st} = '{status}', sorted by {met} DESC, limited to {limit} rows."
    elif variant == 11 and d == "oracle":
        src = f"SELECT {alias}.{id_col}, {jalias}.{jname} FROM {tbl} {alias}, {jtbl} {jalias} WHERE {alias}.{fk} = {jalias}.{fk}(+)"
        tgt = f"oracle SELECT outer-joins {tbl} with {jtbl} on {fk} using legacy (+) syntax."
    elif variant == 12:
        src = f"SELECT {id_col}, {met} FROM {tbl} WHERE {st} = '{status}' ORDER BY {met} DESC"
        tgt = f"{d} SELECT reads {id_col} and {met} from {tbl} where {st} = '{status}', sorted by {met} DESC."
    else:
        if rng.random() < 0.5:
            src = f"DELETE FROM {tbl} WHERE {st} = '{status}'"
            tgt = f"{d} DELETE removes rows from {tbl} matching {st} = '{status}'."
        else:
            src = f"UPDATE {tbl} SET {st} = '{status}' WHERE {id_col} = 1001"
            tgt = f"{d} UPDATE modifies {st} on {tbl} for matching {id_col}."

    return _maybe_multiline(src, rng, prob=0.25), tgt


def _build_optimize_pair(
    d: str, dom: dict[str, object], rng: random.Random, include_schema: bool
) -> tuple[str, str, str]:
    """Return (bad_sql, optimized_sql, schema_hint). Works cleanly BOTH with and without schema_hint."""
    tbl = str(dom["table"])
    jtbl = str(dom["join_table"])
    id_col = str(dom["id"])
    fk = str(dom["fk"])
    dt = str(dom["date"])
    met = str(dom["metric"])
    dim = str(dom["dim"])
    st = str(dom["status"])
    cols = list(dom["cols"])  # type: ignore[arg-type]
    cols_str = ", ".join(cols[:4])
    year = rng.choice(YEARS)
    limit = rng.choice(LIMITS)
    status = rng.choice(STATUS_VALUES)

    schema_hint = f"{tbl}({','.join(cols[:5])})" if include_schema else ""
    proj = cols_str if include_schema else "*"
    date_lit = f"DATE '{year}-01-01'" if d in ("oracle", "teradata") else f"'{year}-01-01'"
    next_lit = f"DATE '{year + 1}-01-01'" if d in ("oracle", "teradata") else f"'{year + 1}-01-01'"

    variant = rng.randint(0, 7)
    if variant == 0 and d == "oracle":
        bad = f"SELECT * FROM {tbl} WHERE YEAR({dt}) = {year} AND ROWNUM <= {limit} ORDER BY {met} DESC"
        good = f"SELECT {proj} FROM {tbl} WHERE {dt} >= DATE '{year}-01-01' AND {dt} < DATE '{year + 1}-01-01' ORDER BY {met} DESC FETCH FIRST {limit} ROWS ONLY"
    elif variant == 1 and d == "oracle":
        bad = f"SELECT {cols_str} FROM {tbl} WHERE ROWNUM <= {limit} ORDER BY {met} DESC"
        good = f"SELECT {cols_str} FROM {tbl} ORDER BY {met} DESC FETCH FIRST {limit} ROWS ONLY"
    elif variant == 2 and d == "teradata":
        bad = f"SEL * FROM {tbl} WHERE {fk} NOT IN (SELECT {fk} FROM {jtbl}) AND YEAR({dt}) = {year}"
        good = f"LOCKING ROW FOR ACCESS SELECT {proj} FROM {tbl} a WHERE NOT EXISTS (SELECT 1 FROM {jtbl} b WHERE b.{fk} = a.{fk}) AND a.{dt} >= DATE '{year}-01-01' AND a.{dt} < DATE '{year + 1}-01-01'"
    elif variant == 3 and d == "mssql":
        tbl_ref = f"[dbo].[{tbl}]" if rng.random() < 0.5 else tbl
        bad = f"SELECT TOP {limit} * FROM {tbl_ref} WITH (NOLOCK) WHERE YEAR({dt}) = {year} ORDER BY {met} DESC"
        good = f"SELECT TOP ({limit}) {proj} FROM {tbl_ref} WHERE {dt} >= '{year}-01-01' AND {dt} < '{year + 1}-01-01' ORDER BY {met} DESC"
    elif variant == 4:
        bad = f"SELECT DISTINCT {dim}, SUM({met}) FROM {tbl} WHERE {fk} NOT IN (SELECT {fk} FROM {jtbl}) GROUP BY {dim}"
        good = f"SELECT {dim}, SUM({met}) FROM {tbl} a WHERE NOT EXISTS (SELECT 1 FROM {jtbl} b WHERE b.{fk} = a.{fk}) GROUP BY {dim}"
    elif variant == 5 and d == "oracle":
        bad = f"SELECT {id_col}, NVL({met}, 0) FROM {tbl} WHERE TRUNC({dt}) = DATE '{year}-06-15'"
        good = f"SELECT {id_col}, COALESCE({met}, 0) FROM {tbl} WHERE {dt} >= DATE '{year}-06-15' AND {dt} < DATE '{year}-06-15' + 1"
    elif variant == 5 and d == "mssql":
        bad = f"SELECT {id_col}, {met} FROM [dbo].[{tbl}] WITH (NOLOCK) WHERE {st} = '{status}'"
        good = f"SELECT {id_col}, {met} FROM [dbo].[{tbl}] WHERE {st} = '{status}'"
    elif variant == 6 and d == "mysql":
        bad = f"SELECT * FROM {tbl} WHERE YEAR({dt}) = {year} AND {st} = '{status}' LIMIT {limit}"
        good = f"SELECT {proj} FROM {tbl} WHERE {dt} >= '{year}-01-01' AND {dt} < '{year + 1}-01-01' AND {st} = '{status}' LIMIT {limit}"
    elif variant == 6:
        bad = f"SELECT {cols_str} FROM {tbl} WHERE YEAR({dt}) = {year} AND {st} = '{status}'"
        good = f"SELECT {cols_str} FROM {tbl} WHERE {dt} >= {date_lit} AND {dt} < {next_lit} AND {st} = '{status}'"
    else:
        bad = f"SELECT * FROM {tbl} WHERE 1=1 AND YEAR({dt}) = {year}"
        good = f"SELECT {proj} FROM {tbl} WHERE {dt} >= {date_lit} AND {dt} < {next_lit}"

    return _maybe_multiline(bad, rng, prob=0.25), good, schema_hint


def _pick_table_and_cols(public_rows: list[dict[str, Any]], rng: random.Random) -> tuple[str, list[str], str, dict[str, list[str]]]:
    if public_rows and rng.random() < 0.70:
        rec = rng.choice(public_rows)
        stbl = rec["schema_tables"]
        tbl = rng.choice(list(stbl.keys()))
        cols = stbl[tbl]
        if len(cols) >= 1:
            return tbl, cols, rec["compact_schema"], stbl
    dom = rng.choice(DOMAIN_TABLES)
    tbl = str(dom["table"])
    cols = list(dom["cols"])  # type: ignore[arg-type]
    stbl = {tbl: cols}
    return tbl, cols, f"{tbl}({','.join(cols[:5])})", stbl


def _make_dialect_agnostic_invalid_sql(public_rows: list[dict[str, Any]], rng: random.Random) -> str:
    """Create deterministic dialect-agnostic syntax or safety invalid SQL (verified invalid via validate_sql)."""
    tbl, cols, _, _ = _pick_table_and_cols(public_rows, rng)
    c1 = cols[0]
    c2 = cols[1] if len(cols) > 1 else cols[0]
    tbl2 = "customers" if tbl != "customers" else "orders"
    kind = rng.randint(0, 9)

    if kind == 0:
        # Unterminated string literal
        return f"SELECT {c1}, {c2} FROM {tbl} WHERE {c1} = 'ACTIVE"
    if kind == 1:
        # Unclosed parenthesis
        return f"SELECT COUNT({c1} FROM {tbl} WHERE {c2} IS NOT NULL"
    if kind == 2:
        # Extra unmatched closing parenthesis
        return f"SELECT {c1}, {c2} FROM {tbl} WHERE {c1} = 1)"
    if kind == 3:
        # Missing FROM with WHERE/GROUP BY
        return f"SELECT {c1}, COUNT(*) WHERE {c2} = 'OPEN' GROUP BY {c1}"
    if kind == 4:
        # JOIN missing ON / USING
        return f"SELECT a.{c1} FROM {tbl} a INNER JOIN {tbl2} b"
    if kind == 5:
        # Empty SELECT projection
        return f"SELECT FROM {tbl} WHERE {c1} IS NOT NULL"
    if kind == 6:
        # Invalid statement keyword / typo
        return rng.choice([f"SELEC {c1}, {c2} FROM {tbl}", f"FROM {tbl} SELECT {c1}"])
    if kind == 7:
        # Unbounded DELETE / UPDATE without WHERE (safety violation)
        return rng.choice([f"DELETE FROM {tbl}", f"UPDATE {tbl} SET {c1} = 'CLOSED'"])
    if kind == 8:
        # SQL injection tautology
        return f"SELECT {c1}, {c2} FROM {tbl} WHERE {c1} = 1 OR 1=1"
    # UPDATE missing SET
    return f"UPDATE {tbl} WHERE {c1} = 1"


def build_raw_validity_examples(
    public_rows: list[dict[str, Any]],
    count: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build balanced raw SQL validity examples (dialect-agnostic valid vs syntax/safety invalid)."""
    half = count // 2
    out: list[dict[str, Any]] = []

    # Valid half: clean public SELECTs + clean 5-dialect procedural SELECTs
    dialects = ("oracle", "teradata", "mssql", "mysql", "sqlite")
    for i in range(half):
        if public_rows and i % 4 != 0:
            rec = rng.choice(public_rows)
            sql = rec["sql"]
            if rng.random() < 0.45:
                d = rng.choice(("oracle", "teradata", "mssql", "mysql"))
                tr = transpile_sql(sql, source_dialect="sqlite", target_dialect=d, pretty=False).translated_sql
                if validate_sql(tr, dialect=d, schema_tables=rec["schema_tables"]).valid:
                    sql = tr
        else:
            d = dialects[i % len(dialects)]
            dom = rng.choice(DOMAIN_TABLES)
            limit = rng.choice(LIMITS)
            year = rng.choice(YEARS)
            status = rng.choice(STATUS_VALUES)
            pick = rng.randint(0, 3)
            if pick == 0:
                sql = _top_n_query(d, dom, limit, year, status)
            elif pick == 1:
                sql = _simple_null_query(d, dom, limit)
            elif pick == 2:
                sql = _window_latest_query(d, dom)
            else:
                sql = _agg_join_query(d, dom, year)
        out.append({"text": sql, "validity_label": 1.0})

    # Invalid half: dialect-agnostic syntax & safety failures
    for _ in range(count - half):
        bad_sql = _make_dialect_agnostic_invalid_sql(public_rows, rng)
        # Double-check against validator
        v = validate_sql(bad_sql, dialect=SQLDialect.SQLITE)
        if v.valid and v.is_safe:
            bad_sql = f"SELECT FROM {bad_sql}"
        out.append({"text": bad_sql, "validity_label": 0.0})

    rng.shuffle(out)
    return out


def _schema_hint_from_dict(schema_tables: dict[str, list[str]], max_tables: int = 2, max_cols: int = 6) -> str:
    items = list(schema_tables.items())[:max_tables]
    return ";".join(f"{tbl}({','.join(cols[:max_cols])})" for tbl, cols in items)


def build_conditioned_validate_examples(
    public_rows: list[dict[str, Any]],
    count: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build balanced dialect- & schema-conditioned `<|task:validate|>` examples."""
    half = count // 2
    out: list[dict[str, Any]] = []
    dialects = ("oracle", "teradata", "mssql", "mysql", "sqlite")

    # Valid half (50%): valid under specified dialect AND strictly matching <|schema|>
    for i in range(half):
        d = dialects[i % len(dialects)]
        if public_rows and i % 3 != 0:
            rec = rng.choice(public_rows)
            sql = rec["sql"]
            schema_tables = rec["schema_tables"]
            if d != "sqlite":
                tr = transpile_sql(sql, source_dialect="sqlite", target_dialect=d, pretty=False).translated_sql
                v = validate_sql(tr, dialect=d, schema_tables=schema_tables)
                if v.valid and not any(iss.code.startswith("SCH") for iss in v.issues):
                    sql = tr
                else:
                    d = "sqlite"
            schema_hint = _schema_hint_from_dict(schema_tables, max_tables=2, max_cols=6)
        else:
            dom = rng.choice(DOMAIN_TABLES)
            tbl = str(dom["table"])
            jtbl = str(dom["join_table"])
            cols = list(dom["cols"])  # type: ignore[arg-type]
            limit = rng.choice(LIMITS)
            year = rng.choice(YEARS)
            status = rng.choice(STATUS_VALUES)
            pick = rng.randint(0, 3)
            if pick == 0:
                sql = _top_n_query(d, dom, limit, year, status)
                schema_hint = f"{tbl}({','.join(cols[:6])})"
            elif pick == 1:
                sql = _simple_null_query(d, dom, limit)
                schema_hint = f"{tbl}({','.join(cols[:6])})"
            elif pick == 2:
                sql = _window_latest_query(d, dom)
                schema_hint = f"{tbl}({','.join(cols[:6])})"
            else:
                sql = _agg_join_query(d, dom, year)
                jcols = [str(dom["fk"]), str(dom["join_name"])]
                schema_hint = f"{tbl}({','.join(cols[:6])});{jtbl}({','.join(jcols)})"
        prompt_text = _make_prompt("validate", d, sql, schema_hint=schema_hint)
        out.append({"dialect": d, "prompt_text": prompt_text, "sql": sql, "validity_label": 1.0})

    # Invalid half (50%): cross-dialect mismatches, schema mismatches, syntax errors, safety violations
    for i in range(count - half):
        bucket = i % 10
        tbl, cols, schema_hint, schema_tables = _pick_table_and_cols(public_rows, rng)
        c1 = cols[0]
        c2 = cols[1] if len(cols) > 1 else cols[0]
        limit = rng.choice((5, 10, 20, 25))
        # Ensure schema_hint shows the relevant table first
        if tbl in schema_tables:
            ordered = {tbl: schema_tables[tbl]}
            for k, v in schema_tables.items():
                if k != tbl:
                    ordered[k] = v
            schema_hint = _schema_hint_from_dict(ordered, max_tables=2, max_cols=6)

        if bucket in (0, 1, 2, 3):
            # Cross-dialect incompatibility (40% of invalids) — verified via validate_sql(..., valid==False)
            cross_cases = [
                ("oracle", f"SELECT {c1}, {c2} FROM {tbl} LIMIT {limit}"),
                ("mssql", f"SELECT {c1}, {c2} FROM {tbl} ORDER BY {c1} DESC LIMIT {limit}"),
                ("teradata", f"SELECT {c1}, {c2} FROM {tbl} LIMIT {limit}"),
                ("mysql", f"SELECT TOP {limit} {c1}, {c2} FROM {tbl}"),
                ("oracle", f"SELECT TOP ({limit}) {c1}, {c2} FROM {tbl}"),
                ("mysql", f"SELECT {c1}, {c2} FROM {tbl} WHERE ROWNUM <= {limit}"),
                ("mssql", f"SELECT {c1}, {c2} FROM {tbl} WHERE ROWNUM <= {limit}"),
                ("teradata", f"SELECT {c1}, {c2} FROM {tbl} WHERE ROWNUM <= {limit}"),
                ("oracle", f"SELECT {c1}, {c2} FROM {tbl} QUALIFY ROW_NUMBER() OVER (ORDER BY {c1} DESC) = 1"),
                ("mssql", f"SELECT {c1}, {c2} FROM {tbl} QUALIFY ROW_NUMBER() OVER (ORDER BY {c1} DESC) = 1"),
                ("mysql", f"SELECT {c1}, {c2} FROM {tbl} QUALIFY ROW_NUMBER() OVER (ORDER BY {c1} DESC) = 1"),
                ("teradata", f"SELECT {c1}, NVL({c2}, 0) FROM {tbl}"),
                ("mssql", f"SELECT {c1}, NVL({c2}, 0) FROM {tbl}"),
                ("mysql", f"SELECT {c1}, NVL({c2}, 0) FROM {tbl}"),
                ("oracle", f"SELECT {c1}, IFNULL({c2}, 0) FROM {tbl}"),
                ("teradata", f"SELECT {c1}, IFNULL({c2}, 0) FROM {tbl}"),
                ("mssql", f"SELECT {c1}, IFNULL({c2}, 0) FROM {tbl}"),
                ("oracle", f"SELECT {c1}, ISNULL({c2}, 0) FROM {tbl}"),
                ("mysql", f"SELECT {c1}, ISNULL({c2}, 0) FROM {tbl}"),
                ("mysql", f"SELECT {c1}, SYSDATE FROM {tbl}"),
                ("mssql", f"SELECT {c1}, GETDATE() FROM DUAL"),
                ("oracle", f"SELECT {c1}, GETDATE() FROM {tbl} WITH (NOLOCK)"),
                ("oracle", f"LOCKING ROW FOR ACCESS SELECT {c1} FROM {tbl}"),
                ("mssql", f"SEL {c1}, {c2} FROM {tbl}"),
            ]
            d, bad_sql = rng.choice(cross_cases)
            # Confirm deterministically with validate_sql
            v = validate_sql(bad_sql, dialect=d)
            if v.valid:
                d, bad_sql = "oracle", f"SELECT {c1} FROM {tbl} LIMIT {limit}"
        elif bucket in (4, 5, 6):
            # Schema mismatch (30% of invalids): unknown table OR unknown column relative to <|schema|>
            d = rng.choice(dialects)
            if rng.random() < 0.5:
                bad_tbl = rng.choice(["missing_ledger", "ghost_events", "unknown_audit", "phantom_records"])
                if bad_tbl in schema_tables:
                    bad_tbl = "unknown_tbl_xyz"
                bad_sql = f"SELECT {c1}, {c2} FROM {bad_tbl}"
            else:
                bad_col = rng.choice(["ghost_col", "unknown_metric", "missing_flag", "invalid_field"])
                bad_sql = f"SELECT {c1}, {bad_col} FROM {tbl}"
        elif bucket in (7, 8):
            # Syntax error under <|task:validate|>
            d = rng.choice(dialects)
            bad_sql = _make_dialect_agnostic_invalid_sql(public_rows, rng)
        else:
            # Safety failure under <|task:validate|>
            d = rng.choice(dialects)
            bad_sql = rng.choice(
                [
                    f"DELETE FROM {tbl}",
                    f"UPDATE {tbl} SET {c1} = 'X'",
                    f"SELECT {c1} FROM {tbl} WHERE {c1} = 1 OR 1=1",
                ]
            )

        prompt_text = _make_prompt("validate", d, bad_sql, schema_hint=schema_hint)
        out.append({"dialect": d, "prompt_text": prompt_text, "sql": bad_sql, "validity_label": 0.0})

    rng.shuffle(out)
    return out


def _load_public_split(cache_dir: Path, split_name: str) -> list[dict[str, Any]]:
    path = cache_dir / f"{split_name}.jsonl"
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _make_procedural_samples(count: int, rng: random.Random) -> list[SQLTrainingSample]:
    """Generate procedural 5-dialect samples preserving enterprise query/review/optimize/translate coverage."""
    samples: list[SQLTrainingSample] = []
    dialects = ("oracle", "teradata", "mssql", "mysql", "sqlite")
    dialect_weights = (0.24, 0.24, 0.24, 0.20, 0.08)
    tasks = ("classify", "understand", "review", "optimize", "generate", "translate")
    task_weights = (0.22, 0.20, 0.16, 0.18, 0.14, 0.10)

    for _ in range(count):
        d = rng.choices(dialects, weights=dialect_weights, k=1)[0]
        dom = rng.choice(DOMAIN_TABLES)
        year = rng.choice(YEARS)
        limit = rng.choice(LIMITS)
        status = rng.choice(STATUS_VALUES)
        region = rng.choice(REGION_VALUES)
        tbl = str(dom["table"])
        jtbl = str(dom["join_table"])
        fk = str(dom["fk"])
        dt = str(dom["date"])
        met = str(dom["metric"])
        dim = str(dom["dim"])
        st = str(dom["status"])
        cols = list(dom["cols"])  # type: ignore[arg-type]
        cols_str = ", ".join(cols[:4])
        schema_hint = f"{tbl}({','.join(cols[:5])})"

        task = rng.choices(tasks, weights=task_weights, k=1)[0]

        if task == "classify":
            raw_sql = _build_raw_classify_sql(d, dom, rng)
            ivec = extract_issue_vector(raw_sql, d)
            missing_where_idx = ISSUE_LABELS.index("missing_where_dml")
            val_lbl = 0.0 if ivec[missing_where_idx] > 0.5 else 1.0
            samples.append(
                SQLTrainingSample(
                    task="classify",
                    dialect=d,
                    prompt_text=raw_sql,
                    target_text="",
                    dialect_id=DIALECT_TO_ID[d],
                    issue_labels=ivec,
                    source_sql=raw_sql,
                    validity_label=val_lbl,
                    supervise_dialect_issue=True,
                )
            )
            continue

        if task == "generate":
            variant = rng.randint(0, 3)
            if variant == 0:
                nl = f"top {limit} {status.lower()} {tbl} in {year} by {met}"
                target = _top_n_query(d, dom, limit, year, status)
            elif variant == 1:
                nl = f"top {limit} {tbl} in {year} with {st} {status} ordered by {met}"
                target = _top_n_query(d, dom, limit, year, status)
            elif variant == 2:
                nl = f"latest {tbl} per {fk} by {dt}"
                target = _window_latest_query(d, dom)
            else:
                nl = f"total {met} from {tbl} joined with {jtbl} since {year}"
                target = _agg_join_query(d, dom, year)
            src_sql = target
            use_schema = schema_hint if rng.random() < 0.75 else ""
            prompt = _make_prompt("generate", d, nl, schema_hint=use_schema)

        elif task == "optimize":
            include_schema = rng.random() < 0.50
            bad_sql, good_sql, opt_schema = _build_optimize_pair(d, dom, rng, include_schema=include_schema)
            src_sql = bad_sql
            target = good_sql
            prompt = _make_prompt("optimize", d, bad_sql, schema_hint=opt_schema)

        elif task == "review":
            variant = rng.randint(0, 10)
            if variant == 0:
                src_sql = _top_n_query(d, dom, limit, year, status)
                target = f"CLEAN {d}: explicit columns, sargable date range, deterministic ordering."
            elif variant == 1 and d == "oracle":
                src_sql = f"SELECT * FROM {tbl} WHERE YEAR({dt}) = {year} AND ROWNUM <= {limit} ORDER BY {met} DESC"
                target = f"HIGH oracle: ROWNUM runs before ORDER BY; non-sargable YEAR({dt}) disables index; avoid SELECT *."
            elif variant == 2 and d == "oracle":
                src_sql = f"SELECT * FROM {tbl} a, {jtbl} b WHERE a.{fk} = b.{fk}(+) AND ROWNUM <= {limit} ORDER BY a.{met} DESC"
                target = "HIGH oracle: ROWNUM runs before ORDER BY; replace legacy (+) outer join with LEFT JOIN; avoid SELECT *."
            elif variant == 3 and d == "mssql":
                src_sql = f"SELECT * FROM [dbo].[{tbl}] WITH (NOLOCK) WHERE {dim} LIKE '%{region}%'"
                target = "HIGH mssql: remove WITH (NOLOCK) dirty-read risk; leading wildcard LIKE disables index; avoid SELECT *."
            elif variant == 4 and d == "teradata":
                src_sql = f"SEL * FROM {tbl} WHERE {fk} NOT IN (SELECT {fk} FROM {jtbl}) UNION SEL * FROM {tbl}"
                target = "HIGH teradata: replace SEL with SELECT; NOT IN causes product join/NULL trap; UNION causes spool dedup; avoid SELECT *."
            elif variant == 5:
                src_sql = f"DELETE FROM {tbl}" if rng.random() < 0.5 else f"UPDATE {tbl} SET {st} = '{status}'"
                target = f"CRITICAL {d}: unbounded DML without WHERE clause will affect all rows."
            elif variant == 6:
                src_sql = f"SELECT {cols_str} FROM {tbl} WHERE YEAR({dt}) = {year} AND {dim} LIKE '%{region}'"
                target = f"HIGH {d}: non-sargable YEAR({dt}) and leading wildcard LIKE prevent index seek."
            elif variant == 7:
                src_sql = f"SELECT * FROM {tbl} WHERE {st} = '{status}' ORDER BY {met} DESC"
                target = f"MEDIUM {d}: avoid SELECT *; explicitly list required columns."
            elif variant == 8:
                src_sql = f"SELECT {cols_str} FROM {tbl} WHERE {fk} NOT IN (SELECT {fk} FROM {jtbl})"
                target = f"HIGH {d}: NOT IN subquery has NULL trap; rewrite using NOT EXISTS."
            elif variant == 9 and d == "mysql":
                src_sql = f"SELECT {dom['id']}, IFNULL({dom['nullable_num']}, 0) FROM {tbl} LIMIT {limit}"
                target = "CLEAN mysql: explicit columns, null-safe IFNULL projection, bounded LIMIT."
            else:
                src_sql = _window_latest_query(d, dom)
                target = f"CLEAN {d}: uses analytic window ranking cleanly with explicit column projection."
            src_sql = _maybe_multiline(src_sql, rng, prob=0.25)
            prompt = _make_prompt("review", d, src_sql)

        elif task == "understand":
            src_sql, target = _build_understand_pair(d, dom, rng)
            prompt = _make_prompt("understand", d, src_sql)

        else:  # translate
            src_d = rng.choice([x for x in ("oracle", "teradata", "mssql", "mysql") if x != d])
            if rng.random() < 0.65:
                src_sql = _top_n_query(src_d, dom, limit, year, status)
                target = _top_n_query(d, dom, limit, year, status)
            else:
                src_sql = _simple_null_query(src_d, dom, limit)
                target = _simple_null_query(d, dom, limit)
            prompt = _make_prompt("translate", d, f"[{src_d}->{d}] {src_sql}")
            samples.append(
                SQLTrainingSample(
                    task=task,
                    dialect=src_d,
                    prompt_text=prompt,
                    target_text=target,
                    dialect_id=DIALECT_TO_ID[src_d],
                    issue_labels=extract_issue_vector(src_sql, src_d),
                    source_sql=src_sql,
                    validity_label=None,
                    supervise_dialect_issue=True,
                )
            )
            continue

        samples.append(
            SQLTrainingSample(
                task=task,
                dialect=d,
                prompt_text=prompt,
                target_text=target,
                dialect_id=DIALECT_TO_ID[d],
                issue_labels=extract_issue_vector(src_sql, d),
                source_sql=src_sql,
                validity_label=None,
                supervise_dialect_issue=True,
            )
        )
    return samples


def _select_public_generate_rows(
    public_rows: list[dict[str, Any]],
    count: int,
    rng: random.Random,
    *,
    slice_index: int = 0,
    complex_boost: float = 0.0,
    diverse_source_ratio: float = 0.22,
) -> list[dict[str, Any]]:
    """Draw a fresh, source-diverse slice of public SQL rows across all cached datasets."""
    if not public_rows or count <= 0:
        return []

    core_sources = {"gretelai/synthetic_text_to_sql", "b-mc2/sql-create-context"}
    core_rows = [r for r in public_rows if r.get("source") in core_sources]
    extra_rows = [r for r in public_rows if r.get("source") not in core_sources]

    # Deterministic base shuffles so disjoint slice_index windows cover new unseen rows each cycle
    core_rng = random.Random(101)
    core_pool = list(core_rows)
    core_rng.shuffle(core_pool)

    extra_rng = random.Random(202)
    extra_pool = list(extra_rows)
    extra_rng.shuffle(extra_pool)

    if complex_boost > 0.0:
        def _is_complex(rec: dict[str, Any]) -> bool:
            comp = str(rec.get("complexity", "")).lower()
            if "basic" not in comp:
                return True
            su = str(rec.get("sql", "")).upper()
            return any(k in su for k in (" JOIN ", "GROUP BY", "HAVING", "WITH ", "OVER (", "UNION"))

        core_complex = [r for r in core_pool if _is_complex(r)]
        core_basic = [r for r in core_pool if not _is_complex(r)]
        n_extra = min(len(extra_pool), int(count * diverse_source_ratio)) if extra_pool else 0
        rem = count - n_extra
        n_complex = int(rem * min(0.75, 0.45 + complex_boost))
        n_basic = max(0, rem - n_complex)

        selected: list[dict[str, Any]] = []
        if core_complex:
            start_c = (slice_index * n_complex) % len(core_complex)
            selected.extend(core_complex[(start_c + i) % len(core_complex)] for i in range(n_complex))
        if core_basic:
            start_b = (slice_index * n_basic) % len(core_basic)
            selected.extend(core_basic[(start_b + i) % len(core_basic)] for i in range(n_basic))
        if extra_pool and n_extra > 0:
            start_e = (slice_index * n_extra) % len(extra_pool)
            selected.extend(extra_pool[(start_e + i) % len(extra_pool)] for i in range(n_extra))
    else:
        n_extra = min(len(extra_pool), int(count * diverse_source_ratio)) if extra_pool else 0
        n_core = count - n_extra
        selected = []
        if core_pool:
            start_c = (slice_index * n_core) % len(core_pool)
            selected.extend(core_pool[(start_c + i) % len(core_pool)] for i in range(n_core))
        if extra_pool and n_extra > 0:
            start_e = (slice_index * n_extra) % len(extra_pool)
            selected.extend(extra_pool[(start_e + i) % len(extra_pool)] for i in range(n_extra))

    rng.shuffle(selected)
    return selected[:count]


def _build_split_from_public(
    public_rows: list[dict[str, Any]],
    total_count: int,
    rng: random.Random,
    *,
    slice_index: int = 0,
    generate_pub_ratio: float = 0.50,
    understand_pub_ratio: float = 0.08,
    raw_validity_ratio: float = 0.04,
    cond_validate_ratio: float = 0.08,
    complex_boost: float = 0.0,
    diverse_source_ratio: float = 0.22,
) -> list[SQLTrainingSample]:
    """Build curated multi-task split mixing multi-dataset public SQL with 5-dialect enterprise & validation data."""
    samples: list[SQLTrainingSample] = []
    dialects = ("oracle", "teradata", "mssql", "mysql", "sqlite")

    n_generate_pub = int(total_count * generate_pub_ratio)
    n_understand_pub = int(total_count * understand_pub_ratio)
    n_raw_validity = int(total_count * raw_validity_ratio)
    n_cond_validate = int(total_count * cond_validate_ratio)
    n_proc = max(1, total_count - (n_generate_pub + n_understand_pub + n_raw_validity + n_cond_validate))

    # 1. Public generate (NL + compact schema -> SQL across SQLite/MySQL/Oracle/Teradata/MSSQL)
    selected_pub = _select_public_generate_rows(
        public_rows,
        n_generate_pub,
        rng,
        slice_index=slice_index,
        complex_boost=complex_boost,
        diverse_source_ratio=diverse_source_ratio,
    )
    for i, rec in enumerate(selected_pub):
        d = dialects[(i + slice_index) % len(dialects)]
        target_sql = rec["sql"]
        if d != "sqlite":
            tr = transpile_sql(rec["sql"], source_dialect="sqlite", target_dialect=d, pretty=False).translated_sql
            if validate_sql(tr, dialect=d, schema_tables=rec["schema_tables"]).valid:
                target_sql = tr
            else:
                d = "sqlite"
        schema_hint = rec.get("compact_schema") or _schema_hint_from_dict(rec["schema_tables"], max_tables=3, max_cols=8)
        prompt = _make_prompt("generate", d, rec["prompt"], schema_hint=schema_hint)
        samples.append(
            SQLTrainingSample(
                task="generate",
                dialect=d,
                prompt_text=prompt,
                target_text=target_sql,
                dialect_id=DIALECT_TO_ID[d],
                issue_labels=extract_issue_vector(target_sql, d),
                source_sql=target_sql,
                validity_label=None,
                supervise_dialect_issue=False,
            )
        )

    # 2. Public understand (GretelAI sql_explanation)
    explain_rows = [r for r in public_rows if r.get("explanation")]
    if explain_rows:
        exp_rng = random.Random(303 + slice_index)
        exp_pool = list(explain_rows)
        exp_rng.shuffle(exp_pool)
        start_ex = (slice_index * n_understand_pub) % len(exp_pool)
        for i in range(n_understand_pub):
            rec = exp_pool[(start_ex + i) % len(exp_pool)]
            d = rng.choice(("sqlite", "mysql", "mssql", "oracle"))
            src_sql = rec["sql"]
            if d != "sqlite":
                tr = transpile_sql(src_sql, source_dialect="sqlite", target_dialect=d, pretty=False).translated_sql
                if validate_sql(tr, dialect=d, schema_tables=rec["schema_tables"]).valid:
                    src_sql = tr
                else:
                    d = "sqlite"
            prompt = _make_prompt("understand", d, src_sql)
            samples.append(
                SQLTrainingSample(
                    task="understand",
                    dialect=d,
                    prompt_text=prompt,
                    target_text=rec["explanation"],
                    dialect_id=DIALECT_TO_ID[d],
                    issue_labels=extract_issue_vector(src_sql, d),
                    source_sql=src_sql,
                    validity_label=None,
                    supervise_dialect_issue=False,
                )
            )

    # 3. Raw dialect-agnostic syntax/safety validity examples
    for ex in build_raw_validity_examples(public_rows, count=n_raw_validity, rng=rng):
        samples.append(
            SQLTrainingSample(
                task="classify",
                dialect="sqlite",
                prompt_text=ex["text"],
                target_text="",
                dialect_id=DIALECT_TO_ID["sqlite"],
                issue_labels=[0.0] * len(ISSUE_LABELS),
                source_sql=ex["text"],
                validity_label=ex["validity_label"],
                supervise_dialect_issue=False,
            )
        )

    # 4. Conditioned <|task:validate|> examples (cross-dialect, schema mismatch, syntax, safety)
    for ex in build_conditioned_validate_examples(public_rows, count=n_cond_validate, rng=rng):
        d = ex["dialect"]
        samples.append(
            SQLTrainingSample(
                task="validate",
                dialect=d,
                prompt_text=ex["prompt_text"],
                target_text="",
                dialect_id=DIALECT_TO_ID[d],
                issue_labels=[0.0] * len(ISSUE_LABELS),
                source_sql=ex["sql"],
                validity_label=ex["validity_label"],
                supervise_dialect_issue=False,
            )
        )

    # 5. Procedural 5-dialect enterprise samples (classify, understand, review, optimize, generate, translate)
    samples.extend(_make_procedural_samples(n_proc, rng))
    rng.shuffle(samples)
    return samples


def build_cycle_train_samples(
    num_samples: int,
    *,
    seed: int = 42,
    cache_dir: str | Path | None = None,
    slice_index: int = 0,
    generate_pub_ratio: float = 0.58,
    understand_pub_ratio: float = 0.06,
    raw_validity_ratio: float = 0.05,
    cond_validate_ratio: float = 0.09,
    complex_boost: float = 0.0,
    diverse_source_ratio: float = 0.22,
) -> list[SQLTrainingSample]:
    """Build a fresh multi-dataset training split for a curriculum training cycle."""
    cdir = Path(cache_dir) if cache_dir is not None else (Path(__file__).resolve().parent.parent / "data" / "hf_cache")
    train_pub = _load_public_split(cdir, "train")
    if not train_pub:
        samples, _ = build_training_dataset(num_samples=num_samples, seed=seed, cache_dir=cdir)
        return samples
    return _build_split_from_public(
        train_pub,
        num_samples,
        random.Random(seed),
        slice_index=slice_index,
        generate_pub_ratio=generate_pub_ratio,
        understand_pub_ratio=understand_pub_ratio,
        raw_validity_ratio=raw_validity_ratio,
        cond_validate_ratio=cond_validate_ratio,
        complex_boost=complex_boost,
        diverse_source_ratio=diverse_source_ratio,
    )


def build_validation_samples(
    num_samples: int = 3000,
    *,
    seed: int = 43,
    cache_dir: str | Path | None = None,
) -> list[SQLTrainingSample]:
    """Build a fixed multi-dataset validation split for consistent cycle-to-cycle tracking."""
    cdir = Path(cache_dir) if cache_dir is not None else (Path(__file__).resolve().parent.parent / "data" / "hf_cache")
    val_pub = _load_public_split(cdir, "val")
    if not val_pub:
        _, val_s = build_training_dataset(num_samples=max(4000, num_samples * 10), seed=seed, cache_dir=cdir)
        return val_s[:num_samples]
    return _build_split_from_public(
        val_pub,
        num_samples,
        random.Random(seed),
        slice_index=0,
        generate_pub_ratio=0.54,
        understand_pub_ratio=0.07,
        raw_validity_ratio=0.05,
        cond_validate_ratio=0.09,
        complex_boost=0.0,
        diverse_source_ratio=0.22,
    )


def build_training_dataset(
    num_samples: int = 20000,
    seed: int = 42,
    val_ratio: float = 0.10,
    cache_dir: str | Path | None = None,
) -> tuple[list[SQLTrainingSample], list[SQLTrainingSample]]:
    """Build deterministic train/validation splits mixing public SQL datasets and multi-dialect enterprise SQL."""
    rng = random.Random(seed)
    cdir = Path(cache_dir) if cache_dir is not None else (Path(__file__).resolve().parent.parent / "data" / "hf_cache")
    train_pub = _load_public_split(cdir, "train")
    val_pub = _load_public_split(cdir, "val")

    if train_pub and val_pub:
        val_count = max(400, int(num_samples * val_ratio))
        train_count = max(1, num_samples - val_count)
        train_samples = _build_split_from_public(train_pub, train_count, random.Random(seed))
        val_samples = _build_split_from_public(val_pub, val_count, random.Random(seed + 1))
        return train_samples, val_samples

    # Fallback procedural-only build when no cache_dir JSONL splits are present
    samples = _make_procedural_samples(num_samples, rng)
    samples.extend(
        SQLTrainingSample(
            task="classify",
            dialect="sqlite",
            prompt_text=ex["text"],
            target_text="",
            dialect_id=DIALECT_TO_ID["sqlite"],
            issue_labels=[0.0] * len(ISSUE_LABELS),
            source_sql=ex["text"],
            validity_label=ex["validity_label"],
            supervise_dialect_issue=False,
        )
        for ex in build_raw_validity_examples([], count=max(20, num_samples // 10), rng=rng)
    )
    samples.extend(
        SQLTrainingSample(
            task="validate",
            dialect=ex["dialect"],
            prompt_text=ex["prompt_text"],
            target_text="",
            dialect_id=DIALECT_TO_ID[ex["dialect"]],
            issue_labels=[0.0] * len(ISSUE_LABELS),
            source_sql=ex["sql"],
            validity_label=ex["validity_label"],
            supervise_dialect_issue=False,
        )
        for ex in build_conditioned_validate_examples([], count=max(20, num_samples // 10), rng=rng)
    )
    rng.shuffle(samples)
    val_size = max(1, int(len(samples) * val_ratio))
    return samples[val_size:], samples[:val_size]
