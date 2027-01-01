"""Tests for Prompt 6 (Team Eval Harness & CI Gate) and Prompt 7 (Offline Workflows + Audit Log)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.runner import DEFAULT_BASELINE_PATH, check_ci_gate, run_team_eval
from micro_llm.sdk import MicroSQLClient
from micro_llm.workflows import (
    WorkflowAuditLog,
    explain_slow_query,
    migrate_oracle_teradata,
    review_pr_sql_files,
)


# ---------------------------------------------------------------------------
# Prompt 6: Team Eval Harness + CI Regression Gate
# ---------------------------------------------------------------------------


def test_team_eval_harness_and_ci_regression_gate(tmp_path: Path) -> None:
    client = MicroSQLClient(mode="hybrid")
    report = run_team_eval(client)

    overall = report["overall"]
    assert overall["total_cases"] >= 50
    assert overall["valid_execution_rate"] == 1.0
    assert overall["parse_schema_match_rate"] == 1.0
    assert overall["execution_match_rate"] >= 0.80
    assert overall["abstain_precision"] == 1.0
    assert overall["avg_latency_ms"] >= 0.0

    # Complexity splits present
    assert set(report["by_complexity"].keys()) == {"basic", "join", "date", "analytic"}
    assert {"oracle", "teradata", "mssql", "mysql", "sqlite"} <= set(report["by_dialect"].keys())

    # All Prompt-0 regressions pass
    assert report["prompt0_regressions"]["passed"] is True
    assert report["prompt0_regressions"]["failed_count"] == 0

    # CI gate passes against shipped baseline
    assert DEFAULT_BASELINE_PATH.is_file()
    gate_ok = check_ci_gate(report, baseline_path=DEFAULT_BASELINE_PATH)
    assert gate_ok["passed"] is True

    # CI gate MUST fail if execution match drops > 1 percentage point
    regressed_report = {
        **report,
        "overall": {
            **overall,
            "execution_match_rate": round(overall["execution_match_rate"] - 0.025, 4),
        },
    }
    gate_drop = check_ci_gate(regressed_report, baseline_path=DEFAULT_BASELINE_PATH)
    assert gate_drop["passed"] is False
    assert any("dropped" in r.lower() for r in gate_drop["reasons"])

    # CI gate MUST fail if ANY Prompt-0 regression returns
    p0_bad_report = {
        **report,
        "prompt0_regressions": {
            "passed": False,
            "total_checks": 6,
            "failed_count": 1,
            "regressions": [{"id": "P0_03_hired_after_2020_polarity", "detail": "simulated regression"}],
        },
    }
    gate_p0 = check_ci_gate(p0_bad_report, baseline_path=DEFAULT_BASELINE_PATH)
    assert gate_p0["passed"] is False
    assert any("Prompt-0" in r for r in gate_p0["reasons"])


def test_merge_read_reconciliation_preserves_both_tables_and_enforces_construct() -> None:
    from evals.golden_sets import ORACLE_GOLDEN_CASES
    from evals.runner import _matches_category_construct

    merge_case = next(c for c in ORACLE_GOLDEN_CASES if c.case_id == "ora_analytic_04_merge_read")
    assert merge_case.sqlite_gold_sql is not None

    # A single-table ROW_NUMBER() query dropping `accounts` MUST fail _matches_category_construct
    dropped_table_sql = (
        "WITH ranked_rows AS ("
        "  SELECT order_id, customer_id, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) AS rn "
        "  FROM orders"
        ") SELECT order_id, customer_id FROM ranked_rows WHERE rn <= 1"
    )
    assert _matches_category_construct(dropped_table_sql, merge_case) is False

    # Live hybrid generation emits a valid CTE + LEFT JOIN covering BOTH orders and accounts
    client = MicroSQLClient(mode="hybrid")
    res = client.generate(
        merge_case.question,
        dialect="oracle",
        schema_tables=merge_case.schema_tables,
    )
    assert res["abstained"] is False
    assert res["validation"]["valid"] is True
    assert _matches_category_construct(res["sql"], merge_case) is True
    assert set(res["tables_used"]) == {"orders", "accounts"}
    assert "LEFT JOIN" in res["sql"].upper()

    # Reversed table order & explicit status filter also work generally
    res_filt = client.generate(
        "reconcile accounts and completed orders per customer for merge staging read",
        dialect="oracle",
        schema_tables=merge_case.schema_tables,
    )
    assert res_filt["validation"]["valid"] is True
    assert _matches_category_construct(res_filt["sql"], merge_case) is True
    assert "STATUS = 'COMPLETED'" in res_filt["sql"].upper()

    # Row-limited merge_read emits dialect-native TOP / FETCH FIRST even with leading WITH CTE
    from sql_engine.transpiler import transpile_sql

    for dialect, expected_limit_tok in (
        ("oracle", "FETCH FIRST 5 ROWS ONLY"),
        ("teradata", "SELECT TOP 5 "),
        ("mssql", "SELECT TOP (5) "),
    ):
        res_lim = client.generate(
            "top 5 reconcile orders and accounts per customer for merge staging read",
            dialect=dialect,
            schema_tables=merge_case.schema_tables,
        )
        assert res_lim["abstained"] is False
        assert res_lim["validation"]["valid"] is True
        assert expected_limit_tok in res_lim["sql"].upper()
        tr_sq = transpile_sql(res_lim["sql"], source_dialect=dialect, target_dialect="sqlite", pretty=False)
        assert "LIMIT 5" in tr_sq.translated_sql.upper()


# ---------------------------------------------------------------------------
# Prompt 7: Real-Work Offline Workflows (dry-run default, explicit apply, audit log)
# ---------------------------------------------------------------------------


def test_workflow_pr_query_review_dry_run_and_apply(tmp_path: Path) -> None:
    bad_file = tmp_path / "01_report.sql"
    bad_file.write_text(
        "SELECT * FROM orders WHERE ROWNUM <= 10 AND customer_id = '999' ORDER BY total_amount DESC",
        encoding="utf-8",
    )
    good_file = tmp_path / "02_clean.sql"
    good_file.write_text(
        "SELECT order_id, total_amount FROM orders WHERE status = :p_status ORDER BY total_amount DESC FETCH FIRST 5 ROWS ONLY",
        encoding="utf-8",
    )
    out_md = tmp_path / "pr_comment.md"
    audit = WorkflowAuditLog()

    # Dry-run default (apply=False): must NOT write output_path
    dry = review_pr_sql_files(
        [bad_file, good_file],
        dialect="oracle",
        output_path=out_md,
        audit_log=audit,
    )
    assert dry["dry_run"] is True
    assert dry["applied"] is False
    assert not out_md.exists()
    assert dry["passed"] is False  # CRITICAL/HIGH findings present in 01_report.sql
    assert dry["severity_counts"]["CRITICAL"] >= 1
    assert "ORA001" in dry["markdown_comment"]
    assert audit.verify_chain() is True

    # Explicit apply=True writes markdown review comment
    applied = review_pr_sql_files(
        [bad_file, good_file],
        dialect="oracle",
        apply=True,
        output_path=out_md,
        audit_log=audit,
    )
    assert applied["dry_run"] is False
    assert applied["applied"] is True
    assert out_md.is_file()
    assert len(audit.to_list()) == 2
    assert audit.verify_chain() is True


def test_workflow_oracle_teradata_migration_assistant(tmp_path: Path) -> None:
    ora_sql = (
        "SELECT o.order_id, NVL(c.customer_name, '') AS cname, o.order_date + 7 AS due_dt "
        "FROM orders o INNER JOIN customers c ON o.customer_id = c.customer_id "
        "WHERE o.order_date >= SYSDATE - 30 "
        "FETCH FIRST 10 ROWS ONLY"
    )
    out_sql = tmp_path / "migrated_td.sql"
    audit = WorkflowAuditLog()

    # Oracle -> Teradata (dry-run default)
    res_o2t = migrate_oracle_teradata(
        ora_sql,
        source_dialect="oracle",
        target_dialect="teradata",
        output_path=out_sql,
        audit_log=audit,
    )
    assert res_o2t["dry_run"] is True
    assert not out_sql.exists()
    assert res_o2t["validation"]["valid"] is True
    assert "COALESCE(" in res_o2t["translated_sql"].upper()
    assert "TOP 10" in res_o2t["translated_sql"].upper()
    assert res_o2t["requires_human_signoff"] is True
    risk_cats = {r["category"] for r in res_o2t["semantic_risks"]}
    assert {"date_arithmetic", "empty_string_as_null", "primary_index_choice"} <= risk_cats

    # Teradata -> Oracle with QUALIFY + explicit apply=True
    td_sql = (
        "LOCKING ROW FOR ACCESS "
        "SELECT order_id, customer_id, total_amount FROM orders "
        "QUALIFY ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) = 1"
    )
    out_ora = tmp_path / "migrated_ora.sql"
    res_t2o = migrate_oracle_teradata(
        td_sql,
        source_dialect="teradata",
        target_dialect="oracle",
        apply=True,
        output_path=out_ora,
        audit_log=audit,
    )
    assert res_t2o["dry_run"] is False
    assert res_t2o["applied"] is True
    assert out_ora.is_file()
    assert res_t2o["validation"]["valid"] is True
    assert "QUALIFY" not in res_t2o["translated_sql"].upper()
    assert any(r["category"] == "qualify_vs_analytic" for r in res_t2o["semantic_risks"])

    # Invalid dialect pair raises ValueError
    with pytest.raises(ValueError):
        migrate_oracle_teradata("SELECT 1", source_dialect="mysql", target_dialect="oracle")


def test_workflow_slow_query_explainer_never_auto_applies_and_exports_audit(tmp_path: Path) -> None:
    td_explain = (
        "1) First, we lock EDW.ORDERS for access.\n"
        "2) We do an all-AMPs RETRIEVE step from EDW.ORDERS by way of an all-rows scan with no confidence.\n"
        "3) We do an all-AMPs JOIN step duplicated on all AMPs by way of a product join redistributed by the hash code of (status).\n"
    )
    report_path = tmp_path / "slow_report.md"
    audit = WorkflowAuditLog()

    # Dry-run default
    res_dry = explain_slow_query(td_explain, dialect="teradata", output_path=report_path, audit_log=audit)
    assert res_dry["dry_run"] is True
    assert res_dry["auto_applied"] is False
    assert not report_path.exists()
    assert res_dry["bottlenecks"]["scan"]
    assert res_dry["bottlenecks"]["spool"]
    assert res_dry["bottlenecks"]["skew"]
    assert res_dry["suggested_fixes"]

    # Even with apply=True, auto_applied MUST remain False (only writes advisory report)
    res_app = explain_slow_query(td_explain, dialect="teradata", apply=True, output_path=report_path, audit_log=audit)
    assert res_app["dry_run"] is False
    assert res_app["auto_applied"] is False
    assert report_path.is_file()
    assert "auto_applied=False" in report_path.read_text(encoding="utf-8")

    # Export audit trail in both JSON and JSONL and verify hash chain integrity
    json_path = audit.export_json(tmp_path / "audit.json")
    jsonl_path = audit.export_jsonl(tmp_path / "audit.jsonl")
    assert len(json.loads(json_path.read_text(encoding="utf-8"))) == 2
    assert len(jsonl_path.read_text(encoding="utf-8").strip().splitlines()) == 2
    assert audit.verify_chain() is True

    # Modern SQLite 3.36+ `SCAN <table>` (without the keyword TABLE) is detected as a scan bottleneck
    sq_exp = explain_slow_query("SCAN orders\nUSE TEMP B-TREE FOR ORDER BY", dialect="sqlite")
    assert sq_exp["auto_applied"] is False
    assert sq_exp["bottlenecks"]["scan"]
    assert sq_exp["bottlenecks"]["spool"]


def test_workflows_cli_subprocess_end_to_end(tmp_path: Path) -> None:
    import subprocess
    import sys

    # 1. pr-review exits 1 on blocked SQL, writes markdown with --apply, exports valid JSON audit trail
    bad_sql = tmp_path / "bad_ora.sql"
    bad_sql.write_text("SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC", encoding="utf-8")
    out_md = tmp_path / "pr_review.md"
    audit_json = tmp_path / "pr_audit.json"

    cp_pr = subprocess.run(
        [
            sys.executable, "-m", "micro_llm.workflows",
            "--apply", "--output", str(out_md), "--audit-out", str(audit_json),
            "pr-review", "--dialect", "oracle", str(bad_sql),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp_pr.returncode == 1
    assert out_md.is_file() and "ORA001" in out_md.read_text(encoding="utf-8")
    audit_entries = json.loads(audit_json.read_text(encoding="utf-8"))
    assert len(audit_entries) == 1 and audit_entries[0]["status"] == "BLOCKED"

    # 2. migrate exits 0 and emits semantic risks JSON
    cp_mig = subprocess.run(
        [
            sys.executable, "-m", "micro_llm.workflows",
            "migrate", "--source", "oracle", "--target", "teradata",
            "--sql", "SELECT NVL(customer_name, '') FROM customers FETCH FIRST 5 ROWS ONLY",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp_mig.returncode == 0
    mig_data = json.loads(cp_mig.stdout)
    assert mig_data["dry_run"] is True
    assert mig_data["requires_human_signoff"] is True

    # 3. explain-slow exits 0 and preserves auto_applied=False
    exp_f = tmp_path / "td_explain.txt"
    exp_f.write_text("1) We do an all-AMPs RETRIEVE step by way of an all-rows scan with no confidence.", encoding="utf-8")
    cp_exp = subprocess.run(
        [
            sys.executable, "-m", "micro_llm.workflows",
            "explain-slow", "--dialect", "teradata", "--explain-file", str(exp_f),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp_exp.returncode == 0
    exp_data = json.loads(cp_exp.stdout)
    assert exp_data["auto_applied"] is False
    assert exp_data["bottlenecks"]["scan"]
