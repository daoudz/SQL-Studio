"""Tests for the Multi-Dialect SQL Engine across Oracle, Teradata, MSSQL, MySQL, and SQLite."""

from __future__ import annotations

import pytest

from sql_engine import (
    SQLDialect,
    format_sql,
    optimize_sql,
    parse_sql,
    review_sql,
    split_statements,
    tokenize_sql,
    transpile_sql,
    validate_sql,
)


def test_lexer_hints_quotes_and_unterminated_detection() -> None:
    sql = "SELECT /*+ FULL(o) */ [dbo].[orders].order_id, 'it''s ok' FROM orders o WHERE o.id = c.id(+)"
    tokens = tokenize_sql(sql)
    types = [t.type.value for t in tokens]
    assert "HINT" in types
    assert "QUOTED_IDENT" in types
    assert "STRING" in types
    assert any(t.value == "(+)" for t in tokens)

    # Unterminated string & paren
    bad = validate_sql("SELECT * FROM orders WHERE status = 'OPEN", dialect="mssql")
    assert bad.valid is False
    assert any("Unterminated string" in i.message for i in bad.issues)

    bad_paren = validate_sql("SELECT COUNT(* FROM orders", dialect="oracle")
    assert bad_paren.valid is False
    assert any("Unclosed parenthesis" in i.message for i in bad_paren.issues)


def test_split_statements_handles_semicolons_strings_and_mssql_go() -> None:
    script = "SELECT 'a;b' FROM orders;\nSELECT 2 FROM customers\nGO\nSELECT 3 FROM products;"
    stmts = split_statements(script)
    assert len(stmts) == 3
    assert "'a;b'" in stmts[0]


def test_parser_ctes_joins_and_dialect_detection() -> None:
    td_sql = """
    LOCKING ROW FOR ACCESS
    WITH active_cust AS (SELECT customer_id, region FROM customers WHERE status = 'ACTIVE')
    SELECT o.order_id, ac.region
    FROM orders o
    INNER JOIN active_cust ac ON o.customer_id = ac.customer_id
    QUALIFY ROW_NUMBER() OVER (PARTITION BY ac.region ORDER BY o.total_amount DESC) = 1
    """
    parsed = parse_sql(td_sql)
    assert parsed.statement_type == "SELECT"
    assert parsed.is_read_only is True
    assert parsed.has_locking_modifier is True
    assert parsed.has_qualify is True
    assert parsed.has_window_functions is True
    assert "active_cust" in parsed.ctes
    assert parsed.detected_dialect == SQLDialect.TERADATA
    assert len(parsed.joins) == 1 and parsed.joins[0].has_on_or_using is True


def test_dialect_incompatibilities_caught_strictly() -> None:
    # LIMIT is invalid in Oracle, Teradata, MSSQL
    for d in ("oracle", "teradata", "mssql"):
        res = validate_sql("SELECT order_id FROM orders LIMIT 10", dialect=d)
        assert res.valid is False
        assert any(i.category == "dialect" for i in res.issues)

    # QUALIFY is valid in Teradata, invalid in MSSQL/Oracle/MySQL
    td_ok = validate_sql(
        "SELECT order_id FROM orders QUALIFY ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) = 1",
        dialect="teradata",
    )
    assert td_ok.valid is True
    ms_bad = validate_sql(
        "SELECT order_id FROM orders QUALIFY ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) = 1",
        dialect="mssql",
    )
    assert ms_bad.valid is False

    # Unbounded DELETE & SQLi tautology blocked
    del_bad = validate_sql("DELETE FROM orders", dialect="oracle")
    assert del_bad.valid is False and del_bad.is_safe is False
    sqli = validate_sql("SELECT order_id FROM orders WHERE customer_id = 1 OR 1=1", dialect="mysql")
    assert sqli.valid is False and sqli.is_safe is False


def test_reviewer_and_optimizer_across_dialects() -> None:
    # Teradata SEL + NOT IN + YEAR()
    td_bad = "SEL * FROM orders WHERE customer_id NOT IN (SELECT customer_id FROM customers) AND YEAR(order_date) = 2025"
    td_rev = review_sql(td_bad, dialect="teradata")
    assert {f.rule_id for f in td_rev.findings} >= {"TD002", "CORR001", "PERF001", "PERF002"}

    td_opt = optimize_sql(td_bad, dialect="teradata", add_teradata_access_lock=True)
    assert td_opt.changed is True
    assert "LOCKING ROW FOR ACCESS" in td_opt.optimized_sql.upper()
    assert "NOT EXISTS" in td_opt.optimized_sql.upper()
    assert "DATE '2025-01-01'" in td_opt.optimized_sql.upper()
    assert any("COLLECT STATISTICS" in rec for rec in td_opt.index_recommendations)

    # MSSQL WITH (NOLOCK) + redundant DISTINCT with GROUP BY
    ms_bad = "SELECT DISTINCT region, SUM(total_amount) FROM orders WITH (NOLOCK) WHERE YEAR(order_date) = 2025 GROUP BY region"
    ms_opt = optimize_sql(ms_bad, dialect="mssql")
    assert "NOLOCK" not in ms_opt.optimized_sql.upper()
    assert "SELECT DISTINCT" not in ms_opt.optimized_sql.upper()
    assert ms_opt.after_score > ms_opt.before_score

    # UNION must NOT be blindly rewritten to UNION ALL (preserves semantics!)
    union_opt = optimize_sql("SELECT customer_id FROM orders UNION SELECT customer_id FROM customers", dialect="oracle")
    assert "UNION ALL" not in union_opt.optimized_sql.upper()
    assert any("UNION ALL" in adv for adv in union_opt.advisories)


def test_cross_dialect_transpiler() -> None:
    # Teradata QUALIFY -> MSSQL CTE + TOP
    td_q = "LOCKING ROW FOR ACCESS SELECT order_id, total_amount FROM orders QUALIFY ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) = 1"
    to_mssql = transpile_sql(td_q, source_dialect="teradata", target_dialect="mssql")
    assert "LOCKING" not in to_mssql.translated_sql.upper()
    assert "QUALIFY" not in to_mssql.translated_sql.upper()
    assert "WITH _RANKED_CTE AS" in to_mssql.translated_sql.upper()
    assert validate_sql(to_mssql.translated_sql, dialect="mssql").valid is True

    # MSSQL -> Oracle
    ms_q = "SELECT TOP (5) [order_id], ISNULL([total_amount], 0) AS amt FROM [orders] WITH (NOLOCK) ORDER BY amt DESC"
    to_ora = transpile_sql(ms_q, source_dialect="mssql", target_dialect="oracle")
    assert "FETCH FIRST 5 ROWS ONLY" in to_ora.translated_sql.upper()
    assert "COALESCE(" in to_ora.translated_sql.upper()
    assert "NOLOCK" not in to_ora.translated_sql.upper()
    assert validate_sql(to_ora.translated_sql, dialect="oracle").valid is True

    # Oracle -> MySQL
    ora_q = "SELECT order_id, NVL(total_amount, 0) FROM orders WHERE order_date <= SYSDATE FETCH FIRST 10 ROWS ONLY"
    to_my = transpile_sql(ora_q, source_dialect="oracle", target_dialect="mysql")
    assert "LIMIT 10" in to_my.translated_sql.upper()
    assert "IFNULL(" in to_my.translated_sql.upper()
    assert "CURDATE()" in to_my.translated_sql.upper()
    assert validate_sql(to_my.translated_sql, dialect="mysql").valid is True


def test_formatter_and_invalid_dialect_error() -> None:
    fmt = format_sql("select a, b from orders where status = 'COMPLETED' order by a desc")
    assert "SELECT a, b" in fmt
    assert "\nFROM orders" in fmt
    assert "\nWHERE status = 'COMPLETED'" in fmt

    with pytest.raises(ValueError):
        SQLDialect.parse("nonexistent_db_engine")


def test_formatter_preserves_line_and_block_comments() -> None:
    import sqlite3
    from db_connectors.sandbox import ensure_demo_database

    conn = sqlite3.connect(str(ensure_demo_database()))
    try:
        expected_all = conn.execute("SELECT order_id, customer_id FROM orders").fetchall()
        expected_completed = conn.execute("SELECT order_id FROM orders WHERE status = 'COMPLETED'").fetchall()
        assert len(expected_all) >= 6000
        assert len(expected_completed) > 0

        # Single-line comment before projected columns must not comment them out
        q1 = "SELECT -- pick order id\n order_id, customer_id FROM orders"
        f1 = format_sql(q1)
        assert conn.execute(f1).fetchall() == expected_all

        # Apostrophe inside single-line comment must not break string tracking
        q2 = "-- don't remove this filter\nSELECT order_id FROM orders WHERE status = 'COMPLETED'"
        f2 = format_sql(q2)
        assert conn.execute(f2).fetchall() == expected_completed

        # Block comment containing SQL keywords and '(' must remain intact
        q3 = "SELECT /* FROM WHERE ( */ order_id FROM orders WHERE status = 'COMPLETED'"
        f3 = format_sql(q3)
        assert "/* FROM WHERE ( */" in f3
        assert conn.execute(f3).fetchall() == expected_completed
    finally:
        conn.close()


def test_optimizer_edge_cases_and_semantic_preservation() -> None:
    import sqlite3
    from db_connectors.sandbox import ensure_demo_database

    # 1. Aliased SELECT o.* must NOT produce doubled alias oo.col
    r1 = optimize_sql(
        "SELECT o.* FROM orders o WHERE o.status = 'COMPLETED'",
        dialect="mssql",
        schema_tables={"orders": ["order_id", "customer_id", "status"]},
    )
    assert "oo." not in r1.optimized_sql
    assert "o.order_id, o.customer_id, o.status" in r1.optimized_sql

    # 2. Unqualified NOT IN -> NOT EXISTS must qualify outer column so inner table does not self-match
    conn = sqlite3.connect(str(ensure_demo_database()))
    try:
        q_ni = "SELECT order_id FROM orders WHERE customer_id NOT IN (SELECT customer_id FROM customers WHERE status = 'INACTIVE')"
        r_ni = optimize_sql(q_ni, dialect="mysql")
        assert "orders.customer_id" in r_ni.optimized_sql
        assert conn.execute(q_ni).fetchall() == conn.execute(r_ni.optimized_sql).fetchall()
    finally:
        conn.close()

    # 3. Oracle ROWNUM <= N between two ANDs must preserve one AND
    r_rn = optimize_sql(
        "SELECT order_id FROM orders WHERE status = 'COMPLETED' AND ROWNUM <= 5 AND region = 'NA' ORDER BY total_amount DESC",
        dialect="oracle",
    )
    assert "AND region = 'NA'" in r_rn.optimized_sql
    assert "FETCH FIRST 5 ROWS ONLY" in r_rn.optimized_sql

    # 4. String literals containing SQL keywords/functions must NEVER be rewritten
    q_str = "SELECT order_id, 'YEAR(order_date) = 2025' AS note FROM orders WHERE merchant = 'NVL(a,0) WITH (NOLOCK)'"
    r_str = optimize_sql(q_str, dialect="oracle")
    assert "'YEAR(order_date) = 2025'" in r_str.optimized_sql
    assert "'NVL(a,0) WITH (NOLOCK)'" in r_str.optimized_sql


def test_transpiler_cte_qualify_string_and_date_arithmetic_edge_cases() -> None:
    import sqlite3
    from db_connectors.sandbox import ensure_demo_database

    # 1. CTE + LIMIT -> MSSQL TOP must attach to outer SELECT, not inner CTE
    q_cte = "WITH cte AS (SELECT order_id, total_amount FROM orders) SELECT order_id, total_amount FROM cte ORDER BY total_amount DESC LIMIT 5"
    t_cte = transpile_sql(q_cte, source_dialect="mysql", target_dialect="mssql")
    assert "WITH cte AS (SELECT order_id, total_amount FROM orders)" in t_cte.translated_sql
    assert "SELECT TOP (5) order_id, total_amount" in t_cte.translated_sql

    # 2. CTE + Teradata QUALIFY must append to existing WITH (no nested WITH) and execute cleanly
    conn = sqlite3.connect(str(ensure_demo_database()))
    try:
        expected_distinct_customers = conn.execute("SELECT COUNT(DISTINCT customer_id) FROM orders").fetchone()[0]
        assert expected_distinct_customers >= 1000

        q_cq = "WITH base AS (SELECT order_id, customer_id, order_date FROM orders) SELECT order_id, customer_id FROM base QUALIFY ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) = 1"
        t_cq = transpile_sql(q_cq, source_dialect="teradata", target_dialect="sqlite", pretty=False)
        assert "WITH _ranked_cte AS (WITH" not in t_cq.translated_sql
        assert len(conn.execute(t_cq.translated_sql).fetchall()) == expected_distinct_customers

        # 3. Teradata QUALIFY followed by ORDER BY must still rewrite QUALIFY cleanly
        q_qo = "SELECT order_id, customer_id, order_date FROM orders QUALIFY ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) = 1 ORDER BY order_date DESC"
        t_qo = transpile_sql(q_qo, source_dialect="teradata", target_dialect="sqlite", pretty=False)
        assert "QUALIFY" not in t_qo.translated_sql.upper()
        assert len(conn.execute(t_qo.translated_sql).fetchall()) == expected_distinct_customers

        # 4. Oracle DATE '...' + 1 day arithmetic must map to SQLite date(..., '+1 day')
        q_tr = "SELECT order_id FROM orders WHERE TRUNC(order_date) = DATE '2025-01-17'"
        opt_tr = optimize_sql(q_tr, dialect="oracle")
        sq_opt = transpile_sql(opt_tr.optimized_sql, source_dialect="oracle", target_dialect="sqlite", pretty=False)
        sq_orig = transpile_sql(q_tr, source_dialect="oracle", target_dialect="sqlite", pretty=False)
        assert "date('2025-01-17', '+1 day')" in sq_opt.translated_sql
        assert conn.execute(sq_opt.translated_sql).fetchall() == conn.execute(sq_orig.translated_sql).fetchall() == [(1007,)]
    finally:
        conn.close()

    # 5. String literals with keywords must not be rewritten by transpiler
    t_str = transpile_sql("SELECT 'FROM DUAL' AS a, 'GETDATE()' AS b, 'SELECT TOP 5' AS c FROM orders LIMIT 5", "mysql", "oracle")
    assert "'FROM DUAL'" in t_str.translated_sql
    assert "'GETDATE()'" in t_str.translated_sql
    assert "'SELECT TOP 5'" in t_str.translated_sql
    assert "LIMIT 5" not in t_str.translated_sql
    assert "FETCH FIRST 5 ROWS ONLY" in t_str.translated_sql


def test_validator_multi_statement_and_false_positive_guards() -> None:
    # Stacked statement with destructive DELETE must be caught even when statement 1 is benign
    v_multi = validate_sql("SELECT 1; DELETE FROM orders;", dialect="mssql", read_only_policy=True)
    assert v_multi.valid is False
    assert v_multi.is_safe is False
    assert v_multi.is_read_only is False
    assert any(i.code == "SAFE001" for i in v_multi.issues)

    # String literal containing 'OR 1=1' must NOT be falsely flagged as SQL injection
    v_lit = validate_sql("SELECT order_id FROM orders WHERE status = 'foo OR 1=1'", dialect="mssql")
    assert v_lit.valid is True
    assert v_lit.is_safe is True

    # Qualified column names o.top and o.limit must NOT trigger dialect incompatibility errors in Oracle
    v_col = validate_sql("SELECT o.top, o.limit FROM quotas o", dialect="oracle")
    assert v_col.valid is True


def test_generator_no_hallucinated_joins_or_string_aggregates() -> None:
    from sql_engine.generator import generate_grounded_sql

    # 1. Single-table prompt must not hallucinate joins on shared columns like 'status'
    g1 = generate_grounded_sql("top 5 orders in 2025 with status COMPLETED ordered by total_amount", dialect="oracle")
    assert "JOIN" not in g1["sql"].upper()

    # 2. Revenue by customer name must sum orders.total_amount (not SUM(customer_name))
    g2 = generate_grounded_sql("total revenue by customer name in 2025", dialect="teradata")
    assert "SUM(a.total_amount)" in g2["sql"]
    assert "GROUP BY b.customer_name" in g2["sql"]

    # 3. Average salary by department must AVG(a.salary) (not AVG(department_name))
    g3 = generate_grounded_sql("average salary by department", dialect="teradata")
    assert "AVG(a.salary)" in g3["sql"]
    assert "GROUP BY b.department_name" in g3["sql"]

    # 4. Count query must not emit duplicate COUNT(*) columns
    g4 = generate_grounded_sql("count of pending orders by region", dialect="oracle")
    assert g4["sql"].upper().count("COUNT(*)") == 1
    assert "JOIN" not in g4["sql"].upper()

    # 5. Numeric comparison filter must be emitted in WHERE
    g5 = generate_grounded_sql("employees with salary greater than 150000", dialect="mssql")
    assert "salary > 150000" in g5["sql"]
