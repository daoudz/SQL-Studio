"""Tests for the Autonomous SQL Verification, Optimization, and Self-Healing Agent."""

from __future__ import annotations

from pathlib import Path

from agent.sql_agent import AutonomousSQLAgent
from app.storage import WorkspaceStorage
from db_connectors.manager import ConnectionManager
from db_connectors.security import CredentialVault
from micro_llm.service import MicroSQLLLMService


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _make_agent(tmp_path: Path) -> AutonomousSQLAgent:
    storage = WorkspaceStorage(db_path=tmp_path / "workspace.db")
    vault = CredentialVault(key_path=tmp_path / ".vault.key")
    mgr = ConnectionManager(storage=storage, vault=vault, sandbox_db_path=tmp_path / "demo.db")
    llm = MicroSQLLLMService(model_dir=MODELS_DIR)
    return AutonomousSQLAgent(llm_service=llm, conn_manager=mgr)


def test_agent_generate_and_verify_across_dialects(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path)

    # Teradata QUALIFY window query generated, executed, and verified
    td = agent.run(
        connection_id="sandbox-teradata",
        mode="generate_and_verify",
        prompt="latest orders per customer_id by order_date",
    )
    assert td["verdict"] == "VERIFIED"
    assert "QUALIFY" in td["final_sql"].upper()
    assert td["query_result"]["row_count"] >= 8

    # Oracle top-N aggregation generated, executed, and verified
    ora = agent.run(
        connection_id="sandbox-oracle",
        mode="generate_and_verify",
        prompt="top 3 total revenue from orders joined with customers by region in 2025",
    )
    assert ora["verdict"] == "VERIFIED"
    assert "FETCH FIRST 3 ROWS ONLY" in ora["final_sql"].upper()
    assert ora["query_result"]["row_count"] == 3


def test_agent_optimize_and_verify_semantic_equivalence(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path)

    # MSSQL query with NOLOCK and non-SARGable YEAR() -> optimized must match baseline rows identically!
    ms_sql = (
        "SELECT TOP (5) c.region, COUNT(*) AS cnt, SUM(ISNULL(o.total_amount, 0)) AS rev "
        "FROM orders o WITH (NOLOCK) "
        "INNER JOIN customers c WITH (NOLOCK) ON o.customer_id = c.customer_id "
        "WHERE YEAR(o.order_date) = 2025 "
        "GROUP BY c.region "
        "ORDER BY rev DESC"
    )
    res = agent.run(
        connection_id="sandbox-mssql",
        mode="optimize_and_verify",
        sql=ms_sql,
        verify_equivalence=True,
    )
    assert res["verdict"] == "VERIFIED"
    assert "NOLOCK" not in res["final_sql"].upper()
    assert "YEAR(" not in res["final_sql"].upper()
    eq = res["verification"]["equivalence"]
    assert eq is not None
    assert eq["exact_row_match"] is True
    assert eq["equivalent_or_fixed"] is True


def test_agent_self_heals_misspelled_column_and_wrong_dialect(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path)

    # 1. Misspelled column name 'total_amnt' -> self-repairs to 'total_amount'
    res_col = agent.run(
        connection_id="sandbox-mssql",
        mode="run_and_verify",
        sql="SELECT TOP (3) order_id, total_amnt FROM orders ORDER BY order_id DESC",
        max_retries=2,
    )
    assert res_col["verdict"] == "VERIFIED"
    assert "total_amount" in res_col["final_sql"].lower()
    assert any(s["tool"] == "self_repair" for s in res_col["steps"])
    assert res_col["query_result"]["row_count"] == 3

    # 2. MySQL LIMIT syntax submitted to Oracle connection -> auto-transpiles to Oracle FETCH FIRST and runs!
    res_dia = agent.run(
        connection_id="sandbox-oracle",
        mode="run_and_verify",
        sql="SELECT order_id, total_amount FROM orders ORDER BY total_amount DESC LIMIT 4",
        max_retries=2,
    )
    assert res_dia["verdict"] == "VERIFIED"
    assert "FETCH FIRST 4 ROWS ONLY" in res_dia["final_sql"].upper()
    assert any(s["tool"] == "auto_transpile" for s in res_dia["steps"])
    assert res_dia["query_result"]["row_count"] == 4


def test_agent_blocks_destructive_sql(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path)
    res = agent.run(
        connection_id="sandbox-oracle",
        mode="run_and_verify",
        sql="DELETE FROM orders",
    )
    assert res["verdict"] == "BLOCKED"
    assert any(s["status"] == "BLOCKED" for s in res["steps"])


def test_agent_optimize_equivalence_not_in_and_oracle_trunc(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path)

    # Unqualified NOT IN -> NOT EXISTS must preserve exact row count and rows (bounded + ordered to avoid 500-row truncation skew)
    res_ni = agent.run(
        connection_id="sandbox-mysql",
        mode="optimize_and_verify",
        sql=(
            "SELECT order_id FROM orders "
            "WHERE order_id <= 1400 "
            "AND customer_id NOT IN (SELECT customer_id FROM customers WHERE status = 'INACTIVE') "
            "ORDER BY order_id"
        ),
        dialect="mysql",
    )
    assert res_ni["verdict"] == "VERIFIED"
    assert res_ni["query_result"]["row_count"] > 0
    assert res_ni["verification"]["equivalence"]["exact_row_match"] is True

    # Oracle TRUNC(order_date) = DATE '...' -> half-open range must match identically on sandbox
    res_tr = agent.run(
        connection_id="sandbox-oracle",
        mode="optimize_and_verify",
        sql="SELECT order_id FROM orders WHERE TRUNC(order_date) = DATE '2025-01-17'",
        dialect="oracle",
    )
    assert res_tr["verdict"] == "VERIFIED"
    assert res_tr["verification"]["equivalence"]["exact_row_match"] is True


def test_agent_table_scoped_and_multi_engine_column_self_repair(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path)

    # Typo 'o.amnt' on orders must repair to orders.total_amount (NOT transactions.amount!)
    res = agent.run(
        connection_id="sandbox-mssql",
        mode="run_and_verify",
        sql="SELECT TOP (5) o.order_id, o.amnt FROM orders o",
        dialect="mssql",
    )
    assert res["verdict"] == "VERIFIED"
    assert "o.total_amount" in res["final_sql"]

    # Multi-engine DB error formats (Oracle ORA-00904, MSSQL Invalid column name, MySQL Unknown column)
    schema = {"orders": ["order_id", "customer_id", "total_amount", "status"]}
    for err in (
        'ORA-00904: "o.totl_amount": invalid identifier',
        "Invalid column name 'totl_amount'",
        "Unknown column 'o.totl_amount' in 'field list'",
    ):
        repaired, reason = agent._attempt_self_repair(
            "SELECT o.totl_amount FROM orders o", err, agent.conn_manager.get_config("sandbox-oracle").engine, schema
        )
        assert "total_amount" in repaired
        assert "total_amount" in reason
