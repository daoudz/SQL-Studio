"""Tests for Prompt 0 & Prompt 1: Validator Hardening (strict dates, wrong-dialect functions, schema alias/column checks, duplicate projections)."""

from __future__ import annotations

from micro_llm.sdk import MicroSQLClient
from sql_engine.generator import DEFAULT_SCHEMA
from sql_engine.validator import validate_sql


def test_strict_date_and_timestamp_literal_validation() -> None:
    # Exact failing Prompt-0 malformed date '2025--31'
    bad_dates = [
        ("teradata", "SELECT order_id FROM orders WHERE order_date <= '2025--31'"),
        ("teradata", "SELECT order_id FROM orders WHERE order_date >= DATE '2025--31'"),
        ("oracle", "SELECT order_id FROM orders WHERE order_date = DATE '2025-13-01'"),
        ("oracle", "SELECT order_id FROM orders WHERE order_date = DATE '2025-02-30'"),
        ("oracle", "SELECT order_id FROM orders WHERE order_date = DATE '2025-02-29'"),  # 2025 not leap year
        ("mssql", "SELECT order_id FROM orders WHERE order_date = '2025-00-10'"),
        ("mysql", "SELECT order_id FROM orders WHERE order_date = '2025-01-32'"),
        ("oracle", "SELECT order_id FROM orders WHERE order_date = DATE '01/15/2025'"),
        ("teradata", "SELECT order_id FROM orders WHERE order_date = '2025/01/15'"),
        ("oracle", "SELECT order_id FROM orders WHERE order_date = CAST('2025--31' AS DATE)"),
        ("oracle", "SELECT order_id FROM orders WHERE created_at >= TIMESTAMP '2025-12-31 25:00:00'"),
        ("mssql", "SELECT order_id FROM orders WHERE created_at >= '2025-12-31 12:75:00'"),
    ]
    for dialect, sql in bad_dates:
        res = validate_sql(sql, dialect=dialect)
        assert res.valid is False, f"Expected invalid date for {dialect}: {sql}"
        dat_issues = [i for i in res.issues if i.code.startswith("DAT")]
        assert dat_issues, f"Expected DAT* issue for {dialect}: {sql}, got {[i.to_dict() for i in res.issues]}"
        for iss in dat_issues:
            assert iss.severity == "ERROR"
            assert iss.line >= 1
            assert iss.suggestion

    # Valid calendar dates including leap-day 2024-02-29 must pass
    good_dates = [
        ("oracle", "SELECT order_id FROM orders WHERE order_date = DATE '2024-02-29'"),
        ("teradata", "SELECT order_id FROM orders WHERE order_date >= DATE '2025-01-01' AND order_date < DATE '2026-01-01'"),
        ("mssql", "SELECT order_id FROM orders WHERE order_date = '2025-12-31'"),
        ("mysql", "SELECT order_id FROM orders WHERE created_at >= '2025-06-15 23:59:59'"),
        ("oracle", "SELECT order_id FROM orders WHERE created_at >= TIMESTAMP '2025-06-15 08:30:00'"),
    ]
    for dialect, sql in good_dates:
        res = validate_sql(sql, dialect=dialect)
        assert res.valid is True, f"Expected valid date for {dialect}: {sql}, got {[i.to_dict() for i in res.issues]}"


def test_wrong_dialect_function_and_clause_detection() -> None:
    # DATE_FORMAT / STR_TO_DATE forbidden in Teradata, Oracle, MSSQL, SQLite (allowed in MySQL)
    for d in ("teradata", "oracle", "mssql", "sqlite"):
        v_df = validate_sql("SELECT DATE_FORMAT(order_date, '%Y-%m'), SUM(total_amount) FROM orders GROUP BY DATE_FORMAT(order_date, '%Y-%m')", dialect=d)
        assert v_df.valid is False
        assert any(i.code == f"DIA_{d.upper()}_DATE_FORMAT" and i.suggestion for i in v_df.issues)

        v_std = validate_sql("SELECT STR_TO_DATE('2025-01-15', '%Y-%m-%d') FROM orders", dialect=d)
        assert v_std.valid is False
        assert any(i.code == f"DIA_{d.upper()}_STR_TO_DATE" for i in v_std.issues)

    assert validate_sql("SELECT DATE_FORMAT(order_date, '%Y-%m') FROM orders", dialect="mysql").valid is True

    # NVL forbidden in Teradata, MSSQL, MySQL, SQLite (allowed in Oracle)
    for d in ("teradata", "mssql", "mysql", "sqlite"):
        v_nvl = validate_sql("SELECT NVL(total_amount, 0) FROM orders", dialect=d)
        assert v_nvl.valid is False
        assert any(i.code == f"DIA_{d.upper()}_NVL" for i in v_nvl.issues)
    assert validate_sql("SELECT NVL(total_amount, 0) FROM orders", dialect="oracle").valid is True

    # QUALIFY allowed ONLY in Teradata
    q_sql = "SELECT order_id FROM orders QUALIFY ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) = 1"
    assert validate_sql(q_sql, dialect="teradata").valid is True
    for d in ("oracle", "mssql", "mysql", "sqlite"):
        v_q = validate_sql(q_sql, dialect=d)
        assert v_q.valid is False
        assert any("QUALIFY" in i.code for i in v_q.issues)

    # TOP forbidden in Oracle, MySQL, SQLite
    for d in ("oracle", "mysql", "sqlite"):
        v_top = validate_sql("SELECT TOP 10 order_id FROM orders", dialect=d)
        assert v_top.valid is False
        assert any("TOP" in i.code for i in v_top.issues)


def test_unknown_table_and_qualified_alias_column_checks() -> None:
    schema = {
        "employees": ["employee_id", "full_name", "department_id", "salary", "hire_date"],
        "departments": ["department_id", "department_name", "location"],
    }

    # Exact Prompt-1 example: e.department_name when department_name is NOT on employees
    v_bad_qual = validate_sql(
        "SELECT e.full_name, e.department_name FROM employees e",
        dialect="oracle",
        schema_tables=schema,
    )
    assert v_bad_qual.valid is False
    sch2 = [i for i in v_bad_qual.issues if i.code == "SCH002"]
    assert len(sch2) == 1
    assert sch2[0].severity == "ERROR"
    assert "departments" in sch2[0].suggestion

    # Unknown table alias x.salary
    v_bad_alias = validate_sql(
        "SELECT x.salary FROM employees e",
        dialect="oracle",
        schema_tables=schema,
    )
    assert v_bad_alias.valid is False
    assert any(i.code == "SCH004" and i.severity == "ERROR" for i in v_bad_alias.issues)

    # Unknown unqualified column & unknown table under strict_schema=True
    v_unk_col = validate_sql(
        "SELECT employee_id, ghost_col FROM employees",
        dialect="oracle",
        schema_tables=schema,
        strict_schema=True,
    )
    assert v_unk_col.valid is False
    assert any(i.code == "SCH003" and i.severity == "ERROR" for i in v_unk_col.issues)

    v_unk_tbl = validate_sql(
        "SELECT employee_id FROM ghost_table",
        dialect="oracle",
        schema_tables=schema,
        strict_schema=True,
    )
    assert v_unk_tbl.valid is False
    assert any(i.code == "SCH001" and i.severity == "ERROR" for i in v_unk_tbl.issues)

    # Valid joined query with proper aliases passes strict validation cleanly
    v_good = validate_sql(
        "SELECT e.full_name, d.department_name, e.salary FROM employees e INNER JOIN departments d ON e.department_id = d.department_id",
        dialect="oracle",
        schema_tables=schema,
        strict_schema=True,
    )
    assert v_good.valid is True
    assert v_good.issues == []


def test_duplicate_projection_warning() -> None:
    v1 = validate_sql("SELECT order_id, order_id, total_amount FROM orders", dialect="oracle")
    assert v1.valid is True  # WARNING, not ERROR
    proj_issues = [i for i in v1.issues if i.code == "PROJ001"]
    assert len(proj_issues) == 1
    assert proj_issues[0].severity == "WARNING"
    assert proj_issues[0].suggestion

    v2 = validate_sql(
        "SELECT a.order_id AS id, b.customer_id AS id FROM orders a INNER JOIN customers b ON a.customer_id = b.customer_id",
        dialect="teradata",
    )
    assert any(i.code == "PROJ001" and i.severity == "WARNING" for i in v2.issues)


def test_prompt0_exact_failing_examples_rejected_and_hybrid_never_returns_valid_broken() -> None:
    # Exact Prompt-0 Teradata failure: DATE_FORMAT + malformed date '2025--31'
    broken_td = (
        "SELECT DATE_FORMAT(order_date, '%Y-%m') AS ym, SUM(total_amount) AS rev "
        "FROM orders WHERE order_date >= '2025-01-01' AND order_date <= '2025--31' "
        "GROUP BY DATE_FORMAT(order_date, '%Y-%m')"
    )
    res = validate_sql(broken_td, dialect="teradata", schema_tables=DEFAULT_SCHEMA, strict_schema=True)
    assert res.valid is False
    codes = {i.code for i in res.issues}
    assert "DIA_TERADATA_DATE_FORMAT" in codes
    assert "DAT001" in codes

    # Hybrid generate() must never return valid=True with DATE_FORMAT or malformed date
    client = MicroSQLClient(mode="hybrid")
    gen = client.generate("monthly sales revenue in 2025", dialect="teradata", schema_tables={"orders": DEFAULT_SCHEMA["orders"]})
    if not gen["abstained"]:
        assert gen["validation"]["valid"] is True
        assert "DATE_FORMAT" not in gen["sql"].upper()
        assert "--" not in gen["sql"]
        reval = validate_sql(gen["sql"], dialect="teradata", schema_tables={"orders": DEFAULT_SCHEMA["orders"]}, strict_schema=True)
        assert reval.valid is True


def test_validator_edge_cases_dates_derived_aliases_shadowing_and_tautological_joins() -> None:
    schema = {
        "orders": ["order_id", "customer_id", "order_date", "status", "total_amount", "region"],
        "customers": ["customer_id", "customer_name", "region"],
    }

    # 1. CAST(... AS TIMESTAMP) invalid time, malformed multi-dash/3-digit dates, invalid DMY slash, bad TO_DATE
    for bad_sql in (
        "SELECT CAST('2025-12-31 25:99:99' AS TIMESTAMP) FROM orders",
        "SELECT order_id FROM orders WHERE order_date = '2025-123-01'",
        "SELECT order_id FROM orders WHERE order_date = '2025---31'",
        "SELECT order_id FROM orders WHERE order_date = '31/02/2025'",
        "SELECT order_id FROM orders WHERE order_date = TO_DATE('not-a-date', 'YYYY-MM-DD')",
        "SELECT order_id FROM orders WHERE order_date = TO_TIMESTAMP('2025-12-31 25:00:00', 'YYYY-MM-DD HH24:MI:SS')",
    ):
        v = validate_sql(bad_sql, dialect="oracle", schema_tables=schema, strict_schema=True)
        assert v.valid is False, f"Expected invalid date/timestamp for: {bad_sql}"
        assert any(i.code.startswith("DAT") for i in v.issues)

    # Valid non-ISO Oracle TO_DATE and dates inside comments must NOT false-positive
    v_non_iso = validate_sql(
        "-- ignored comment '2025--31'\nSELECT order_id FROM orders WHERE order_date >= TO_DATE('15-JAN-2025', 'DD-MON-YYYY')",
        dialect="oracle",
        schema_tables=schema,
        strict_schema=True,
    )
    assert v_non_iso.valid is True

    # 2. Derived table / inline view aliases in FROM and JOIN must NOT trigger false SCH004
    v_sub_from = validate_sql(
        "SELECT sub.customer_id, sub.total_amt FROM (SELECT customer_id, SUM(total_amount) AS total_amt FROM orders GROUP BY customer_id) sub",
        dialect="oracle",
        schema_tables=schema,
        strict_schema=True,
    )
    assert v_sub_from.valid is True, f"False positive on FROM derived alias: {[i.to_dict() for i in v_sub_from.issues]}"

    v_sub_join = validate_sql(
        "SELECT o.order_id, sub.cnt FROM orders o INNER JOIN (SELECT customer_id, COUNT(*) AS cnt FROM orders GROUP BY customer_id) sub ON o.customer_id = sub.customer_id",
        dialect="oracle",
        schema_tables=schema,
        strict_schema=True,
    )
    assert v_sub_join.valid is True, f"False positive on JOIN derived alias: {[i.to_dict() for i in v_sub_join.issues]}"

    # 3. Aliased table referenced by base name (`FROM orders o` -> `orders.total_amount`) must fail SCH004
    v_shadow = validate_sql(
        "SELECT orders.total_amount FROM orders o",
        dialect="oracle",
        schema_tables=schema,
        strict_schema=True,
    )
    assert v_shadow.valid is False
    assert any(i.code == "SCH004" and "o.total_amount" in i.suggestion for i in v_shadow.issues)

    # 4. Tautological self-comparing JOIN ON predicate (`ON o.customer_id = o.customer_id`) must fail SYN015
    v_taut = validate_sql(
        "SELECT c.customer_name, SUM(o.total_amount) FROM orders o INNER JOIN customers c ON o.customer_id = o.customer_id GROUP BY c.customer_name",
        dialect="oracle",
        schema_tables=schema,
        strict_schema=True,
    )
    assert v_taut.valid is False
    assert any(i.code == "SYN015" and i.severity == "ERROR" for i in v_taut.issues)

    # 5. Implicit duplicate projection aliases + accurate line number
    v_imp_dup = validate_sql(
        "SELECT order_id id,\n  customer_id id\nFROM orders",
        dialect="oracle",
        schema_tables=schema,
    )
    proj = [i for i in v_imp_dup.issues if i.code == "PROJ001"]
    assert len(proj) == 1
    assert proj[0].line == 2

    # 6. SDK client.validate supports strict_schema=True
    client = MicroSQLClient(mode="hybrid")
    sdk_v = client.validate("SELECT ghost_col FROM orders", dialect="oracle", schema_tables=schema, strict_schema=True)
    assert sdk_v["valid"] is False
    assert any(i["code"] == "SCH003" for i in sdk_v["issues"])
