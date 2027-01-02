"""Unit & integration tests for Phase 2 / Prompt 12: Hard-Example Mining Loop."""

from __future__ import annotations

import json
from pathlib import Path

from data_gen.hard_mine_job import run_hard_mining_job
from evals.golden_sets import ALL_GOLDEN_CASES
from evals.runner import run_team_eval
from micro_llm.hard_mining import (
    FAILURE_CLASSES,
    HardExampleLogger,
    build_failure_dashboard,
    classify_failure_classes,
    format_failure_dashboard_markdown,
    load_events,
)
from micro_llm.sdk import MicroSQLClient

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def test_hard_mining_is_opt_in_and_local_only(tmp_path: Path) -> None:
    default_client = MicroSQLClient(model_dir=MODELS_DIR, mode="hybrid")
    assert not default_client.hard_miner.enabled
    res = default_client.validate("SELECT DATE_FORMAT(sale_date, '%Y-%m') FROM sales", dialect="teradata")
    assert not res["valid"]
    assert list(tmp_path.iterdir()) == []

    log_path = tmp_path / "hard_mining" / "events.jsonl"
    opt_in_client = MicroSQLClient(model_dir=MODELS_DIR, mode="hybrid", hard_mining_log=log_path)
    assert opt_in_client.hard_miner.enabled
    opt_in_client.validate("SELECT DATE_FORMAT(sale_date, '%Y-%m') FROM sales", dialect="teradata")
    assert log_path.is_file()
    events = load_events(log_path)
    assert len(events) == 1
    assert events[0]["event_type"] == "validator_rejection"
    assert "date" in events[0]["failure_classes"]
    assert "dialect" in events[0]["failure_classes"]


def test_logs_abstention_repair_rejection_and_user_correction(tmp_path: Path) -> None:
    log_path = tmp_path / "events.jsonl"
    logger = HardExampleLogger(log_path)
    schema = {"ledgers": ["ledger_id", "acct_code", "posting_date", "net_amount"]}

    e1 = logger.log_abstention(
        dialect="oracle",
        question="Show ambiguous records without date range",
        schema_tables=schema,
        abstain_reason="ambiguous_table",
        timestamp_utc="2027-01-01T10:00:00Z",
    )
    e2 = logger.log_repair(
        dialect="teradata",
        question="Monthly net amount in 2025",
        schema_tables=schema,
        failed_sql="SELECT DATE_FORMAT(posting_date, '%Y-%m'), SUM(net_amount) FROM ledgers WHERE posting_date <= '2025--31' GROUP BY 1",
        corrected_sql="SELECT TRUNC(posting_date, 'MM') AS ym, SUM(net_amount) FROM ledgers WHERE posting_date >= DATE '2025-01-01' AND posting_date < DATE '2026-01-01' GROUP BY TRUNC(posting_date, 'MM')",
        repair_log=[{"round": 1, "codes": ["DAT001", "DIA_TERADATA_DATE_FORMAT"]}],
        timestamp_utc="2027-01-01T12:00:00Z",
    )
    e3 = logger.log_validator_rejection(
        dialect="teradata",
        question="Show ledger dept",
        schema_tables=schema,
        failed_sql="SELECT dept_name FROM ledgers",
        validator_codes=["SCH002"],
        timestamp_utc="2027-01-01T14:00:00Z",
    )
    e4 = logger.log_user_correction(
        dialect="oracle",
        question="Top 3 ledgers by net_amount using window rank",
        schema_tables=schema,
        failed_sql="SELECT ledger_id FROM ledgers ORDER BY net_amount DESC",
        corrected_sql="SELECT ledger_id, net_amount FROM (SELECT ledger_id, net_amount, ROW_NUMBER() OVER (ORDER BY net_amount DESC) AS rn FROM ledgers) t WHERE rn <= 3",
        timestamp_utc="2027-01-02T09:00:00Z",
    )

    assert all(e is not None for e in (e1, e2, e3, e4))
    loaded = load_events(log_path)
    assert [e["event_type"] for e in loaded] == [
        "abstention",
        "repair",
        "validator_rejection",
        "user_correction",
    ]
    assert "schema-link" in loaded[0]["failure_classes"]
    assert "date" in loaded[1]["failure_classes"]
    assert "dialect" in loaded[1]["failure_classes"]
    assert "schema-link" in loaded[2]["failure_classes"]
    assert "analytic" in loaded[3]["failure_classes"]
    assert loaded[3]["complexity"] == "analytic"
    assert loaded[0]["week_bucket"] == "2026-W53"


def test_seeded_failure_converts_to_verified_training_case_and_blocks_bad_and_leaks(tmp_path: Path) -> None:
    log_path = tmp_path / "events.jsonl"
    out_jsonl = tmp_path / "hard_mined.jsonl"
    manifest_path = tmp_path / "manifest.json"
    dash_path = tmp_path / "dashboard.md"

    logger = HardExampleLogger(log_path)
    custom_schema = {"wire_batches": ["batch_id", "settlement_date", "batch_amount", "batch_status"]}

    # (a) Valid seeded failure + verified user correction (non-eval schema)
    logger.log_user_correction(
        dialect="teradata",
        question="Total settled wire batch amount by month in 2025",
        schema_tables=custom_schema,
        failed_sql="SELECT DATE_FORMAT(settlement_date, '%Y-%m'), SUM(batch_amount) FROM wire_batches WHERE settlement_date <= '2025--31' GROUP BY 1",
        corrected_sql="SELECT TRUNC(settlement_date, 'MM') AS ym, SUM(batch_amount) AS total_amt FROM wire_batches WHERE settlement_date >= DATE '2025-01-01' AND settlement_date < DATE '2026-01-01' GROUP BY TRUNC(settlement_date, 'MM')",
        validator_codes=["DAT001", "DIA_TERADATA_DATE_FORMAT"],
        timestamp_utc="2027-01-02T08:00:00Z",
    )

    # (b) Broken correction must be rejected by strict verifier
    logger.log_user_correction(
        dialect="teradata",
        question="Broken wire batch query",
        schema_tables=custom_schema,
        failed_sql="SELECT * FROM wire_batches",
        corrected_sql="SELECT DATE_FORMAT(settlement_date, '%Y-%m') FROM wire_batches WHERE settlement_date <= '2025--31'",
        timestamp_utc="2027-01-02T08:05:00Z",
    )

    # (c) Planted eval leak copied verbatim from fixture golden set must be blocked
    leaked_case = ALL_GOLDEN_CASES[0]
    logger.log_user_correction(
        dialect=leaked_case.dialect,
        question=leaked_case.question,
        schema_tables=leaked_case.schema_tables,
        failed_sql="SELECT 1",
        corrected_sql=leaked_case.gold_sql,
        timestamp_utc="2027-01-02T08:10:00Z",
    )

    manifest = run_hard_mining_job(
        events_path=log_path,
        output_path=out_jsonl,
        manifest_path=manifest_path,
        dashboard_path=dash_path,
    )
    assert manifest["events_seen"] == 3
    assert manifest["kept_count"] == 1
    assert manifest["rejected_by_reason"].get("validation_failed", 0) == 1
    assert any(k.startswith("eval_") for k in manifest["rejected_by_reason"])

    rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 1
    row = rows[0]
    assert row["source"] == "hard_mined_verified_v1"
    assert row["complexity"] == "date"
    assert row["verification"]["passed"] is True
    assert "date" in row["failure_classes"]
    assert "dialect" in row["failure_classes"]
    assert "wire_batches" in row["gold_sql"]
    assert dash_path.is_file()
    assert "Weekly Trend" in dash_path.read_text(encoding="utf-8")


def test_failure_dashboard_tracks_counts_over_time() -> None:
    events = [
        {
            "event_type": "validator_rejection",
            "dialect": "teradata",
            "timestamp_utc": "2026-12-22T10:00:00Z",
            "failure_classes": ["date", "dialect"],
            "complexity": "date",
        },
        {
            "event_type": "repair",
            "dialect": "oracle",
            "timestamp_utc": "2026-12-23T11:00:00Z",
            "failure_classes": ["join", "schema-link"],
            "complexity": "join",
        },
        {
            "event_type": "user_correction",
            "dialect": "oracle",
            "timestamp_utc": "2027-01-02T12:00:00Z",
            "failure_classes": ["analytic"],
            "complexity": "analytic",
        },
    ]
    dash = build_failure_dashboard(events)
    assert dash["total_events"] == 3
    assert dash["class_counts"] == {
        "date": 1,
        "join": 1,
        "analytic": 1,
        "schema-link": 1,
        "dialect": 1,
    }
    assert list(dash["timeline_by_week"].keys()) == ["2026-W52", "2026-W53"]
    assert dash["timeline_by_week"]["2026-W52"]["total"] == 2
    assert dash["timeline_by_week"]["2026-W53"]["class_counts"]["analytic"] == 1
    md = format_failure_dashboard_markdown(dash)
    for cls in FAILURE_CLASSES:
        assert f"`{cls}`" in md


def test_eval_runner_and_classifier_report_all_failure_classes() -> None:
    subset = list(ALL_GOLDEN_CASES[:4])
    report = run_team_eval(cases=subset, mode="hybrid", model_dir=MODELS_DIR)
    assert "failure_class_counts" in report
    assert "failure_class_counts" in report["overall"]
    for cls in FAILURE_CLASSES:
        assert cls in report["failure_class_counts"]
        assert cls in report["overall"]["failure_class_counts"]

    # Direct classifier sanity check for SQLite exec errors
    classes = classify_failure_classes(
        question="Show orders by month",
        sql="SELECT unknown_col FROM orders",
        dialect="sqlite",
        exec_error="OperationalError: no such column: unknown_col",
    )
    assert "schema-link" in classes
    assert "date" in classes
