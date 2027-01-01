"""Tests for Prompt 4 (Oracle Dialect Pack + 20 Golden Queries) and Prompt 5 (Teradata Dialect Pack + 20 Golden Queries)."""

from __future__ import annotations

import datetime
from pathlib import Path

from evals.fixture_db import create_fixture_db
from evals.golden_sets import ORACLE_GOLDEN_CASES, TERADATA_GOLDEN_CASES
from micro_llm.context_pack import build_context_pack
from micro_llm.execution_eval import execute_sqlite_query, has_top_level_order_by, results_match
from sql_engine.oracle_pack import (
    generate_oracle_sql,
    import_oracle_catalog,
    parse_oracle_explain_plan,
    review_oracle_sql,
)
from sql_engine.teradata_pack import (
    generate_teradata_sql,
    import_teradata_catalog,
    parse_teradata_explain,
    review_teradata_sql,
)
from sql_engine.transpiler import transpile_sql
from sql_engine.validator import validate_sql


# ---------------------------------------------------------------------------
# Prompt 4: Oracle Dialect Pack
# ---------------------------------------------------------------------------


def test_oracle_catalog_csv_importer_and_context_pack() -> None:
    all_tables_csv = (
        "OWNER,TABLE_NAME,NUM_ROWS,PARTITIONED,COMMENTS\n"
        "FIN,ORDERS,4500000,YES,Enterprise sales orders\n"
        "FIN,CUSTOMERS,120000,NO,Customer master\n"
    )
    all_tab_columns_csv = (
        "OWNER,TABLE_NAME,COLUMN_NAME,DATA_TYPE,NULLABLE,NUM_DISTINCT,SAMPLE_VALUES\n"
        "FIN,ORDERS,ORDER_ID,NUMBER(10,0),N,4500000,\n"
        "FIN,ORDERS,CUSTOMER_ID,NUMBER(10,0),N,120000,\n"
        "FIN,ORDERS,ORDER_DATE,DATE,N,1825,\n"
        "FIN,ORDERS,STATUS,VARCHAR2(20),N,3,COMPLETED|PENDING|CANCELLED\n"
        "FIN,ORDERS,TOTAL_AMOUNT,NUMBER(14,2),N,850000,\n"
        "FIN,CUSTOMERS,CUSTOMER_ID,NUMBER(10,0),N,120000,\n"
        "FIN,CUSTOMERS,CUSTOMER_NAME,VARCHAR2(120),N,119000,\n"
    )
    all_constraints_csv = (
        "OWNER,CONSTRAINT_NAME,CONSTRAINT_TYPE,TABLE_NAME,COLUMN_NAME,R_OWNER,R_CONSTRAINT_NAME\n"
        "FIN,PK_CUST,P,CUSTOMERS,CUSTOMER_ID,,\n"
        "FIN,PK_ORD,P,ORDERS,ORDER_ID,,\n"
        "FIN,FK_ORD_CUST,R,ORDERS,CUSTOMER_ID,FIN,PK_CUST\n"
    )
    all_synonyms_csv = (
        "OWNER,SYNONYM_NAME,TABLE_OWNER,TABLE_NAME,DB_LINK\n"
        "PUBLIC,SALES_ORDERS,FIN,ORDERS,ERP_PROD_LINK\n"
        "PUBLIC,CLIENT_DIM,FIN,CUSTOMERS,\n"
    )
    all_part_csv = "OWNER,NAME,COLUMN_NAME,COLUMN_POSITION\nFIN,ORDERS,ORDER_DATE,1\n"

    cat = import_oracle_catalog(
        all_tables_csv=all_tables_csv,
        all_tab_columns_csv=all_tab_columns_csv,
        all_constraints_csv=all_constraints_csv,
        all_synonyms_csv=all_synonyms_csv,
        all_part_key_columns_csv=all_part_csv,
    )
    assert "fin.orders" in cat.tables
    assert "fin.customers" in cat.tables
    ord_tbl = cat.tables["fin.orders"]
    assert "sales_orders" in ord_tbl.synonyms
    assert ord_tbl.db_link == "ERP_PROD_LINK"
    assert ord_tbl.partition_columns == ["order_date"]
    assert ord_tbl.row_count == 4_500_000
    assert len(cat.foreign_keys) == 1

    # Context pack must include synonym linking, DB-link flag, and partition key
    pack = build_context_pack("total revenue from sales_orders by customer_name", cat)
    assert "fin.orders" in pack.selected_tables
    assert "fin.customers" in pack.selected_tables
    assert "@ERP_PROD_LINK" in pack.compact_text
    assert "P:order_date" in pack.compact_text
    assert "db_link=@ERP_PROD_LINK" in pack.report


def test_oracle_generation_review_rules_and_explain_plan() -> None:
    # Generation with bind variables, FETCH FIRST, no DATE_FORMAT
    gen = generate_oracle_sql(
        "top 5 completed orders in 2025 ordered by total_amount",
        use_bind_variables=True,
    )
    assert gen["validation"]["valid"] is True
    assert "FETCH FIRST 5 ROWS ONLY" in gen["sql"].upper()
    assert "DATE_FORMAT" not in gen["sql"].upper()
    assert gen["bind_params"]
    assert ":" in gen["sql"]

    # Review rules: ORA001 (ROWNUM before ORDER BY), ORA002 ((+)), ORA004 (implicit conversion), ORA005 (missing binds), ORA006 (hint misuse), ORA007 (DB-link)
    bad_ora = (
        "SELECT /*+ RULE FULL(o) INDEX(o idx_dt) */ o.order_id, c.customer_name "
        "FROM orders@REMOTE_DB o, customers c "
        "WHERE o.customer_id = c.customer_id(+) "
        "AND o.customer_id = '12345' "
        "AND ROWNUM <= 10 "
        "ORDER BY o.total_amount DESC"
    )
    rep = review_oracle_sql(bad_ora)
    rule_ids = {f.rule_id for f in rep.findings}
    assert {"ORA001", "ORA002", "ORA004", "ORA005", "ORA006", "ORA007"} <= rule_ids

    # EXPLAIN PLAN parser
    xplan = """
--------------------------------------------------------------------------------------
| Id  | Operation               | Name   | Rows  | Bytes | Cost (%CPU)| Time     |
--------------------------------------------------------------------------------------
|   0 | SELECT STATEMENT        |        |  100K |   12M |  2450   (2)| 00:00:01 |
|   1 |  SORT ORDER BY          |        |  100K |   12M |  2450   (2)| 00:00:01 |
|   2 |   MERGE JOIN CARTESIAN  |        |  100K |   12M |  1800   (1)| 00:00:01 |
|   3 |    PARTITION RANGE ALL  |        |  500K |   20M |  1200   (1)| 00:00:01 |
|   4 |     TABLE ACCESS FULL   | ORDERS |  500K |   20M |  1200   (1)| 00:00:01 |
--------------------------------------------------------------------------------------
"""
    exp = parse_oracle_explain_plan(xplan)
    codes = {i["code"] for i in exp.issues}
    assert {"XPLAN_FTS", "XPLAN_CARTESIAN", "XPLAN_NO_PRUNE", "XPLAN_TEMP_SPILL"} <= codes
    assert exp.recommendations


def test_20_oracle_golden_queries_valid_and_executable(tmp_path: Path) -> None:
    assert len(ORACLE_GOLDEN_CASES) == 20
    categories = {c.category for c in ORACLE_GOLDEN_CASES}
    assert {"connect_by", "merge_read", "pivot"} <= categories

    db_path = create_fixture_db(tmp_path / "ora_fixture.sqlite")
    exec_checked = 0
    for case in ORACLE_GOLDEN_CASES:
        # Every Oracle golden SQL must pass strict Oracle validation
        val = validate_sql(case.gold_sql, dialect="oracle", schema_tables=case.schema_tables, strict_schema=True)
        assert val.valid is True, f"Oracle golden {case.case_id} failed validation: {[i.to_dict() for i in val.issues]}"
        assert "DATE_FORMAT" not in case.gold_sql.upper()

        if case.sqlite_gold_sql:
            tr = transpile_sql(case.gold_sql, source_dialect="oracle", target_dialect="sqlite", pretty=False)
            ordered = has_top_level_order_by(case.sqlite_gold_sql)
            res_tr = execute_sqlite_query(db_path, tr.translated_sql, ordered=ordered)
            res_gold = execute_sqlite_query(db_path, case.sqlite_gold_sql, ordered=ordered)
            assert res_tr.ok and res_gold.ok, f"Exec failed for {case.case_id}: {res_tr.error} / {res_gold.error}"
            assert results_match(res_tr, res_gold), f"Result mismatch for {case.case_id}"
            exec_checked += 1

    assert exec_checked >= 15


# ---------------------------------------------------------------------------
# Prompt 5: Teradata Dialect Pack
# ---------------------------------------------------------------------------


def test_teradata_dbc_catalog_importer_and_context_pack() -> None:
    tables_v = (
        "DatabaseName,TableName,TableKind,RowCount,CommentString\n"
        "EDW,ORDERS,T,25000000,Core enterprise sales orders\n"
        "EDW,CUSTOMERS,T,500000,Customer dimension\n"
    )
    columns_v = (
        "DatabaseName,TableName,ColumnName,ColumnType,Nullable,SampleValues\n"
        "EDW,ORDERS,ORDER_ID,I8,N,\n"
        "EDW,ORDERS,CUSTOMER_ID,I,N,\n"
        "EDW,ORDERS,ORDER_DATE,DA,N,\n"
        "EDW,ORDERS,STATUS,CV,N,COMPLETED|PENDING|CANCELLED\n"
        "EDW,ORDERS,TOTAL_AMOUNT,D,N,\n"
        "EDW,CUSTOMERS,CUSTOMER_ID,I,N,\n"
        "EDW,CUSTOMERS,CUSTOMER_NAME,CV,N,\n"
    )
    indices_v = (
        "DatabaseName,TableName,IndexType,IndexNumber,ColumnName,ColumnPosition\n"
        "EDW,ORDERS,P,1,STATUS,1\n"
        "EDW,ORDERS,Q,1,ORDER_DATE,1\n"
        "EDW,CUSTOMERS,U,1,CUSTOMER_ID,1\n"
    )
    stats_v = (
        "DatabaseName,TableName,ColumnName,LastCollectTimeStamp,RowCount,UniqueValueCount\n"
        "EDW,ORDERS,STATUS,2024-01-01 00:00:00,25000000,3\n"
        "EDW,CUSTOMERS,CUSTOMER_ID,2026-12-25 02:00:00,500000,500000\n"
    )

    cat = import_teradata_catalog(
        tables_v_csv=tables_v,
        columns_v_csv=columns_v,
        indices_v_csv=indices_v,
        stats_v_csv=stats_v,
        stats_reference_date=datetime.date(2027, 1, 1),
    )
    ord_t = cat.tables["edw.orders"]
    cust_t = cat.tables["edw.customers"]
    assert ord_t.primary_index == ["status"]
    assert ord_t.partition_columns == ["order_date"]
    assert ord_t.stats_fresh is False  # stale (2024 vs 2027)
    assert cust_t.stats_fresh is True
    assert ord_t.row_count == 25_000_000

    pack = build_context_pack("monthly orders revenue by customer_name", cat)
    assert "PI:status" in pack.compact_text
    assert "P:order_date" in pack.compact_text
    assert "STALE_STATS" in pack.compact_text

    # Review Teradata SQL against dbc catalog -> catches TD005 (missing PI), TD006 (skew low-card PI), TD007 (stale stats), TD009 (PPI in fn)
    bad_td = (
        "LOCKING TABLE edw.orders FOR WRITE\n"
        "SEL status, SUM(total_amount) "
        "FROM edw.orders "
        "WHERE YEAR(order_date) = 2025 "
        "GROUP BY status"
    )
    rep = review_teradata_sql(bad_td, catalog=cat)
    rules = {f.rule_id for f in rep.findings}
    assert {"TD002", "TD005", "TD006", "TD007", "TD008", "TD009"} <= rules


def test_teradata_generation_patterns_and_explain_parser() -> None:
    # Volatile table generation
    vt = generate_teradata_sql("create volatile table vt_sales_2025 with completed orders in 2025")
    assert "CREATE MULTISET VOLATILE TABLE VT_SALES_2025" in vt["sql"].upper()
    assert "PRIMARY INDEX (" in vt["sql"].upper()
    assert "ON COMMIT PRESERVE ROWS" in vt["sql"].upper()

    # SAMPLE generation
    smp = generate_teradata_sql("sample 10 completed orders in 2025")
    assert "SAMPLE 10" in smp["sql"].upper()
    assert "LOCKING ROW FOR ACCESS" in smp["sql"].upper()

    # Monthly aggregation done the Teradata way (never DATE_FORMAT)
    mth = generate_teradata_sql("monthly sales revenue in 2025")
    assert mth["validation"]["valid"] is True
    assert "DATE_FORMAT" not in mth["sql"].upper()
    assert "TRUNC(" in mth["sql"].upper()

    # Teradata EXPLAIN parser
    td_exp = """
  1) First, we lock EDW.ORDERS for access.
  2) Next, we do an all-AMPs RETRIEVE step from EDW.ORDERS by way of an all-rows scan with no confidence.
  3) We do an all-AMPs JOIN step from Spool 1 (Last Use) which is duplicated on all AMPs by way of a product join into Spool 2 redistributed by the hash code of (EDW.ORDERS.STATUS).
"""
    parsed_exp = parse_teradata_explain(td_exp)
    codes = {i["code"] for i in parsed_exp.issues}
    assert {
        "TD_EXPLAIN_ALL_AMP_SCAN",
        "TD_EXPLAIN_LOW_CONFIDENCE",
        "TD_EXPLAIN_DUPLICATION",
        "TD_EXPLAIN_PRODUCT_JOIN",
        "TD_EXPLAIN_REDISTRIBUTION",
    } <= codes


def test_20_teradata_golden_queries_valid_and_executable(tmp_path: Path) -> None:
    assert len(TERADATA_GOLDEN_CASES) == 20
    monthly_cases = [c for c in TERADATA_GOLDEN_CASES if c.category == "monthly"]
    assert len(monthly_cases) >= 3

    db_path = create_fixture_db(tmp_path / "td_fixture.sqlite")
    exec_checked = 0
    for case in TERADATA_GOLDEN_CASES:
        val = validate_sql(case.gold_sql, dialect="teradata", schema_tables=case.schema_tables, strict_schema=True)
        assert val.valid is True, f"Teradata golden {case.case_id} failed validation: {[i.to_dict() for i in val.issues]}"
        assert "DATE_FORMAT" not in case.gold_sql.upper()

        if case.sqlite_gold_sql:
            tr = transpile_sql(case.gold_sql, source_dialect="teradata", target_dialect="sqlite", pretty=False)
            ordered = has_top_level_order_by(case.sqlite_gold_sql)
            res_tr = execute_sqlite_query(db_path, tr.translated_sql, ordered=ordered)
            res_gold = execute_sqlite_query(db_path, case.sqlite_gold_sql, ordered=ordered)
            assert res_tr.ok and res_gold.ok, f"Exec failed for {case.case_id}: {res_tr.error} / {res_gold.error}"
            assert results_match(res_tr, res_gold), f"Result mismatch for {case.case_id}"
            exec_checked += 1

    assert exec_checked >= 15


def test_oracle_and_teradata_pack_edge_cases() -> None:
    from micro_llm.sdk import MicroSQLClient
    from sql_engine.oracle_pack import parameterize_oracle_literals

    # 1. Oracle parameterize_oracle_literals handles IN (...) and BETWEEN DATE ... AND DATE ...
    p_sql, binds = parameterize_oracle_literals(
        "SELECT order_id, 'USD' AS ccy FROM orders "
        "WHERE status IN ('COMPLETED', 'PENDING') "
        "AND order_date BETWEEN DATE '2025-01-01' AND DATE '2025-12-31'"
    )
    assert "'USD' AS ccy" in p_sql  # SELECT literal untouched
    assert "IN (:p_status, :p_status_1)" in p_sql
    assert "BETWEEN :p_order_date_start AND :p_order_date_end" in p_sql
    assert binds["p_status"] == "COMPLETED"
    assert binds["p_order_date_end"] == "2025-12-31"

    # 2. Oracle review: ROWNUM-only WHERE does not falsely fire ORA005; dual implicit conversions both reported
    rep_rn = review_oracle_sql("SELECT order_id FROM orders WHERE ROWNUM <= 10")
    assert "ORA005" not in {f.rule_id for f in rep_rn.findings}

    rep_dual = review_oracle_sql("SELECT order_id FROM orders WHERE customer_id = '123' AND order_date = '2025-01-01'")
    ora4_findings = [f for f in rep_dual.findings if f.rule_id == "ORA004"]
    assert len(ora4_findings) == 2

    # 3. Oracle DBMS_XPLAN DISPLAY_CURSOR dynamic column parsing (Starts | E-Rows | A-Rows)
    xplan_cur = (
        "---------------------------------------------------------------------------------------------------\n"
        "| Id  | Operation             | Name   | Starts | E-Rows | A-Rows |   A-Time   | Buffers |  OMem  |\n"
        "---------------------------------------------------------------------------------------------------\n"
        "|   0 | SELECT STATEMENT      |        |      1 |        |    100 |00:00:00.12 |    4500 |        |\n"
        "|*  1 |  TABLE ACCESS FULL    | ORDERS |      1 |   500K |   500K |00:00:00.09 |    4500 |        |\n"
        "---------------------------------------------------------------------------------------------------\n"
    )
    parsed_cur = parse_oracle_explain_plan(xplan_cur)
    fts_step = next(s for s in parsed_cur.steps if s.step_id == 1)
    assert fts_step.rows == 500_000
    assert fts_step.cost is None  # no Cost column in DISPLAY_CURSOR header

    # 4. Teradata TD010 catches OR inside JOIN ON; composite PI checks full PI
    td_or = review_teradata_sql(
        "SELECT a.order_id FROM orders a INNER JOIN customers b ON a.customer_id = b.customer_id OR a.region = b.region"
    )
    assert "TD010" in {f.rule_id for f in td_or.findings}

    # 5. Empty/malformed CSVs return empty catalog without crashing
    assert len(import_oracle_catalog(all_tables_csv="", all_tab_columns_csv="bad,col\n1,2\n").tables) == 0
    assert len(import_teradata_catalog(tables_v_csv="", columns_v_csv="bad\n1\n").tables) == 0

    # 6. Oracle synonym catalog in MicroSQLClient.generate produces valid non-Cartesian SQL
    ora_cat = import_oracle_catalog(
        all_tables_csv="OWNER,TABLE_NAME,NUM_ROWS,PARTITIONED\nFIN,ORDERS,4500000,YES\nFIN,CUSTOMERS,120000,NO\n",
        all_tab_columns_csv=(
            "OWNER,TABLE_NAME,COLUMN_NAME,DATA_TYPE\n"
            "FIN,ORDERS,ORDER_ID,NUMBER(10,0)\n"
            "FIN,ORDERS,CUSTOMER_ID,NUMBER(10,0)\n"
            "FIN,ORDERS,ORDER_DATE,DATE\n"
            "FIN,ORDERS,TOTAL_AMOUNT,NUMBER(14,2)\n"
            "FIN,CUSTOMERS,CUSTOMER_ID,NUMBER(10,0)\n"
            "FIN,CUSTOMERS,CUSTOMER_NAME,VARCHAR2(120)\n"
        ),
        all_synonyms_csv="OWNER,SYNONYM_NAME,TABLE_OWNER,TABLE_NAME,DB_LINK\nPUBLIC,SALES_ORDERS,FIN,ORDERS,ERP_LINK\n",
    )
    client = MicroSQLClient(mode="hybrid")
    res_syn = client.generate("total revenue from sales_orders by customer_name", dialect="oracle", catalog=ora_cat)
    assert res_syn["abstained"] is False
    assert res_syn["validation"]["valid"] is True
    assert "o.customer_id = o.customer_id" not in res_syn["sql"]
    assert "a.customer_id = b.customer_id" in res_syn["sql"].lower()
