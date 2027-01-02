"""Team Golden-Query Eval Runner & CI Regression Gate for MicroSQL-LLM.

Measures real execution match (against the deterministic SQLite fixture DB),
valid-execution rate, parse+schema match, abstain rate/precision, and latency —
broken down by dialect and complexity (basic / join / date / analytic).

Also enforces the Prompt-0 regression suite and the CI merge gate:
  - Fails if execution match drops > 1.0 percentage point vs baseline.
  - Fails if ANY Prompt-0 live-test regression returns.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from evals.fixture_db import FIXTURE_SCHEMA, create_fixture_db
from evals.golden_sets import ALL_GOLDEN_CASES, GoldenCase
from micro_llm.execution_eval import execute_sqlite_query, has_top_level_order_by, results_match
from micro_llm.hard_mining import (
    build_failure_dashboard,
    classify_failure_classes,
    empty_failure_class_counts,
    load_events,
)
from micro_llm.sdk import MicroSQLClient
from sql_engine.parser import parse_sql
from sql_engine.transpiler import transpile_sql
from sql_engine.validator import validate_sql


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE_PATH = Path(__file__).resolve().parent / "baseline_metrics.json"


def run_prompt0_regressions(client: MicroSQLClient) -> dict[str, Any]:
    """Verify all 5 known Prompt-0 live-test failures remain permanently fixed."""
    failures: list[dict[str, str]] = []
    checks: list[dict[str, Any]] = []

    # Regression 1: Teradata DATE_FORMAT + malformed date '2025--31' must NEVER validate as valid=True
    bad_td_sql = (
        "SELECT DATE_FORMAT(order_date, '%Y-%m') AS ym, SUM(total_amount) "
        "FROM orders WHERE order_date <= '2025--31' GROUP BY DATE_FORMAT(order_date, '%Y-%m')"
    )
    v_td = validate_sql(bad_td_sql, dialect="teradata", schema_tables=FIXTURE_SCHEMA, strict_schema=True)
    td_codes = {i.code for i in v_td.issues}
    r1_ok = (not v_td.valid) and ("DIA_TERADATA_DATE_FORMAT" in td_codes) and ("DAT001" in td_codes)
    checks.append({"id": "P0_01_teradata_date_format_malformed_date", "passed": r1_ok, "codes": sorted(td_codes)})
    if not r1_ok:
        failures.append(
            {
                "id": "P0_01_teradata_date_format_malformed_date",
                "detail": f"Expected invalid Teradata SQL with DIA_TERADATA_DATE_FORMAT & DAT001, got valid={v_td.valid}, codes={sorted(td_codes)}",
            }
        )

    # Regression 1b: Live Teradata monthly-sales generation must end valid (no DATE_FORMAT, no malformed date) or abstain
    gen_td_monthly = client.generate(
        "monthly sales revenue in 2025",
        dialect="teradata",
        schema_tables={"orders": FIXTURE_SCHEMA["orders"]},
    )
    sql_td = gen_td_monthly.get("sql", "")
    r1b_ok = bool(gen_td_monthly.get("abstained")) or (
        bool(gen_td_monthly.get("validation", {}).get("valid"))
        and "DATE_FORMAT" not in sql_td.upper()
        and "--" not in sql_td
    )
    checks.append({"id": "P0_01b_teradata_monthly_sales_live", "passed": r1b_ok, "abstained": bool(gen_td_monthly.get("abstained"))})
    if not r1b_ok:
        failures.append(
            {
                "id": "P0_01b_teradata_monthly_sales_live",
                "detail": f"Teradata monthly sales produced invalid/broken output: {sql_td!r}",
            }
        )

    # Regression 2: Hybrid rationale must never claim a CTE or window function absent from the SQL
    gen_r2 = client.generate(
        "top 5 completed orders in 2025 ordered by total_amount",
        dialect="oracle",
        schema_tables={"orders": FIXTURE_SCHEMA["orders"]},
    )
    parsed_r2 = parse_sql(gen_r2.get("sql", ""))
    rationale_text = " ".join(gen_r2.get("rationale", [])).lower()
    false_cte = bool(re.search(r"\bctes?\b", rationale_text)) and not parsed_r2.ctes
    false_win = ("window function" in rationale_text or "row_number" in rationale_text) and not parsed_r2.has_window_functions
    r2_ok = not false_cte and not false_win
    checks.append({"id": "P0_02_rationale_matches_sql", "passed": r2_ok})
    if not r2_ok:
        failures.append(
            {
                "id": "P0_02_rationale_matches_sql",
                "detail": f"Rationale claimed absent CTE/window: {gen_r2.get('rationale')!r} for SQL {gen_r2.get('sql')!r}",
            }
        )

    # Regression 3: "Hired after 2020" must NOT become "during 2020 only" (>=2020 AND <2021)
    gen_r3 = client.generate(
        "employees hired after 2020",
        dialect="oracle",
        schema_tables={"employees": FIXTURE_SCHEMA["employees"]},
    )
    sql_r3 = gen_r3.get("sql", "")
    r3_ok = (
        bool(gen_r3.get("validation", {}).get("valid"))
        and ("2021-01-01" in sql_r3 or "2020-12-31" in sql_r3)
        and "< DATE '2021-01-01'" not in sql_r3.upper()
        and "< '2021-01-01'" not in sql_r3
    )
    checks.append({"id": "P0_03_hired_after_2020_polarity", "passed": r3_ok, "sql": sql_r3})
    if not r3_ok:
        failures.append(
            {
                "id": "P0_03_hired_after_2020_polarity",
                "detail": f"'employees hired after 2020' emitted wrong predicate: {sql_r3!r}",
            }
        )

    # Regression 4: Oracle generation without date request must NOT invent a 2024 date filter
    gen_r4 = client.generate(
        "top 5 highest paid employees",
        dialect="oracle",
        schema_tables={"employees": FIXTURE_SCHEMA["employees"]},
    )
    sql_r4 = gen_r4.get("sql", "")
    r4_ok = bool(gen_r4.get("validation", {}).get("valid")) and ("2024" not in sql_r4)
    checks.append({"id": "P0_04_no_invented_2024_filter", "passed": r4_ok, "sql": sql_r4})
    if not r4_ok:
        failures.append(
            {
                "id": "P0_04_no_invented_2024_filter",
                "detail": f"Oracle output invented unrequested 2024 filter: {sql_r4!r}",
            }
        )

    # Regression 5: "SELECT TOP 10 * FROM dbo.Orders" must classify as MSSQL (NOT Teradata)
    ana_r5 = client.analyze("SELECT TOP 10 * FROM dbo.Orders")
    r5_ok = ana_r5.get("predicted_dialect") == "mssql"
    checks.append(
        {
            "id": "P0_05_top10_dbo_orders_mssql",
            "passed": r5_ok,
            "predicted_dialect": ana_r5.get("predicted_dialect"),
            "overruled": ana_r5.get("dialect_overruled"),
        }
    )
    if not r5_ok:
        failures.append(
            {
                "id": "P0_05_top10_dbo_orders_mssql",
                "detail": f"Expected mssql for 'SELECT TOP 10 * FROM dbo.Orders', got {ana_r5.get('predicted_dialect')!r}",
            }
        )

    return {
        "passed": len(failures) == 0,
        "total_checks": len(checks),
        "failed_count": len(failures),
        "checks": checks,
        "regressions": failures,
    }


def _aggregate_bucket(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    answerable = [r for r in records if not r["expect_abstain"]]
    executable = [r for r in answerable if r["has_sqlite_gold"]]
    abstained = [r for r in records if r["abstained"]]
    true_abstains = [r for r in abstained if r["expect_abstain"]]

    exec_matches = sum(1 for r in executable if r["execution_match"])
    valid_execs = sum(1 for r in executable if r["valid_execution"])
    parse_schema_ok = sum(1 for r in answerable if r["parse_schema_match"])
    latencies = [r["latency_ms"] for r in records]
    repair_rounds_list = [int(r.get("repair_rounds", 0)) for r in records]
    neural_draft_invalid = sum(1 for r in answerable if not r.get("neural_candidate_valid", False))
    final_invalid = sum(1 for r in answerable if not r.get("abstained", False) and not r.get("parse_schema_match", False))
    fc_counts = empty_failure_class_counts()
    for r in records:
        for fc in r.get("failure_classes", ()):
            if fc in fc_counts:
                fc_counts[fc] += 1

    return {
        "total_cases": total,
        "answerable_cases": len(answerable),
        "executable_cases": len(executable),
        "execution_match_count": exec_matches,
        "execution_match_rate": round(exec_matches / len(executable), 4) if executable else None,
        "valid_execution_count": valid_execs,
        "valid_execution_rate": round(valid_execs / len(executable), 4) if executable else None,
        "parse_schema_match_count": parse_schema_ok,
        "parse_schema_match_rate": round(parse_schema_ok / len(answerable), 4) if answerable else None,
        "abstain_count": len(abstained),
        "abstain_rate": round(len(abstained) / total, 4) if total else 0.0,
        "abstain_precision": round(len(true_abstains) / len(abstained), 4) if abstained else None,
        "total_repair_rounds": sum(repair_rounds_list),
        "avg_repair_rounds": round(sum(repair_rounds_list) / total, 4) if total else 0.0,
        "neural_draft_invalid_rate": round(neural_draft_invalid / len(answerable), 4) if answerable else None,
        "final_invalid_rate": round(final_invalid / len(answerable), 4) if answerable else None,
        "failure_class_counts": fc_counts,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
    }


def _matches_category_construct(pred_sql: str, case: GoldenCase) -> bool:
    """Verify specialized golden categories actually emit the requested dialect construct."""
    u = pred_sql.upper()
    if case.category == "connect_by":
        return "CONNECT BY" in u
    if case.category == "pivot":
        return "PIVOT" in u
    if case.category == "merge_read":
        parsed = parse_sql(pred_sql)
        used_tbls = {t.name.lower() for t in parsed.tables if not t.is_cte}
        expected_tbls = {t.split(".")[-1].lower() for t in case.schema_tables.keys()}
        return (
            bool(parsed.ctes)
            and bool(re.search(r"\bLEFT\s+(?:OUTER\s+)?JOIN\b", u))
            and expected_tbls.issubset(used_tbls)
        )
    if case.category == "sample":
        return bool(re.search(r"\bSAMPLE\s+\d+", u))
    if case.category == "volatile":
        return "VOLATILE TABLE" in u and "PRIMARY INDEX" in u
    if case.category == "monthly" and case.dialect in ("oracle", "teradata"):
        return ("DATE_FORMAT" not in u) and bool(re.search(r"\b(?:TRUNC|TO_CHAR|EXTRACT|TD_MONTH_BEGIN)\b", u))
    return True


def run_team_eval(
    client: MicroSQLClient | None = None,
    *,
    cases: tuple[GoldenCase, ...] | list[GoldenCase] = ALL_GOLDEN_CASES,
    mode: str = "hybrid",
    model_dir: str | Path | None = None,
    constrained_decoding: bool = True,
) -> dict[str, Any]:
    """Run the full team golden-query evaluation suite against the deterministic SQLite fixture DB."""
    cli = client if client is not None else MicroSQLClient(model_dir=model_dir, mode=mode)
    records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="microsql_eval_") as tmpdir:
        db_path = create_fixture_db(Path(tmpdir) / "fixture.sqlite")

        for case in cases:
            t0 = time.perf_counter()
            gen = cli.generate(
                prompt=case.question,
                dialect=case.dialect,
                schema_tables=case.schema_tables,
                constrained_decoding=constrained_decoding,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            abstained = bool(gen.get("abstained", False))
            pred_sql = (gen.get("sql") or "").strip()

            parse_schema_match = False
            valid_execution = False
            execution_match = False
            exec_error: str | None = None
            val_codes: list[str] = []

            if not case.expect_abstain and not abstained and pred_sql:
                v = validate_sql(pred_sql, dialect=case.dialect, schema_tables=case.schema_tables, strict_schema=True)
                val_codes = [i.code for i in v.issues if i.severity == "ERROR"]
                parse_schema_match = v.valid and _matches_category_construct(pred_sql, case)

                if case.sqlite_gold_sql:
                    ordered = has_top_level_order_by(case.sqlite_gold_sql)
                    gold_exec = execute_sqlite_query(db_path, case.sqlite_gold_sql, ordered=ordered)
                    if not gold_exec.ok:
                        raise RuntimeError(f"Gold SQLite query failed for {case.case_id}: {gold_exec.error}")
                    tr_pred = (
                        pred_sql
                        if case.dialect == "sqlite"
                        else transpile_sql(pred_sql, source_dialect=case.dialect, target_dialect="sqlite", pretty=False).translated_sql
                    )
                    pred_exec = execute_sqlite_query(db_path, tr_pred, ordered=ordered)
                    valid_execution = pred_exec.ok
                    if pred_exec.ok:
                        execution_match = results_match(pred_exec, gold_exec)
                    else:
                        exec_error = pred_exec.error

            is_failure = (
                (not case.expect_abstain and (abstained or not parse_schema_match or (case.sqlite_gold_sql and not execution_match)))
                or (int(gen.get("repair_rounds", 0)) > 0)
            )
            failure_classes = (
                classify_failure_classes(
                    question=case.question,
                    sql=pred_sql or case.gold_sql,
                    dialect=case.dialect,
                    validator_codes=val_codes,
                    abstain_reason=gen.get("abstain_reason"),
                    repair_log=gen.get("repair_log") or (),
                    exec_error=exec_error,
                    schema_tables=case.schema_tables,
                )
                if is_failure
                else []
            )

            records.append(
                {
                    "case_id": case.case_id,
                    "dialect": case.dialect,
                    "complexity": case.complexity,
                    "category": case.category,
                    "expect_abstain": case.expect_abstain,
                    "has_sqlite_gold": bool(case.sqlite_gold_sql),
                    "abstained": abstained,
                    "parse_schema_match": parse_schema_match,
                    "valid_execution": valid_execution,
                    "execution_match": execution_match,
                    "confidence": gen.get("confidence"),
                    "repair_rounds": gen.get("repair_rounds", 0),
                    "neural_candidate_valid": bool(gen.get("neural_candidate_valid", False)),
                    "constrained_steps": int(gen.get("neural_telemetry", {}).get("constrained_steps", 0)),
                    "failure_classes": failure_classes,
                    "latency_ms": elapsed_ms,
                    "exec_error": exec_error,
                }
            )

    overall = _aggregate_bucket(records)

    by_dialect: dict[str, dict[str, Any]] = {}
    for d in sorted({r["dialect"] for r in records}):
        by_dialect[d] = _aggregate_bucket([r for r in records if r["dialect"] == d])

    by_complexity: dict[str, dict[str, Any]] = {}
    for comp in ("basic", "join", "date", "analytic"):
        bucket = [r for r in records if r["complexity"] == comp]
        if bucket:
            by_complexity[comp] = _aggregate_bucket(bucket)

    prompt0 = run_prompt0_regressions(cli)

    return {
        "sdk_mode": cli.mode,
        "model_name": cli.engine.cfg.model_name,
        "constrained_decoding": constrained_decoding,
        "overall": overall,
        "failure_class_counts": overall["failure_class_counts"],
        "by_dialect": by_dialect,
        "by_complexity": by_complexity,
        "prompt0_regressions": prompt0,
        "cases": records,
    }


def check_ci_gate(
    report: dict[str, Any],
    *,
    baseline_path: str | Path = DEFAULT_BASELINE_PATH,
    max_execution_drop: float = 0.01,
) -> dict[str, Any]:
    """Enforce CI merge gate: block if execution match drops >1pt vs baseline or any Prompt-0 regression returns."""
    reasons: list[str] = []

    p0 = report.get("prompt0_regressions", {})
    if not p0.get("passed", False):
        for reg in p0.get("regressions", []):
            reasons.append(f"Prompt-0 regression returned: {reg['id']} — {reg['detail']}")

    bpath = Path(baseline_path)
    baseline_exec: float | None = None
    current_exec = report.get("overall", {}).get("execution_match_rate")

    if bpath.exists():
        baseline = json.loads(bpath.read_text(encoding="utf-8"))
        baseline_exec = baseline.get("overall", {}).get("execution_match_rate")
        if baseline_exec is not None and current_exec is not None:
            if (baseline_exec - current_exec) > max_execution_drop + 1e-9:
                reasons.append(
                    f"Execution match dropped by {(baseline_exec - current_exec) * 100:.2f} pp "
                    f"(baseline={baseline_exec * 100:.2f}%, current={current_exec * 100:.2f}%, max_allowed_drop={max_execution_drop * 100:.2f} pp)."
                )
    else:
        reasons.append(f"Baseline metrics file not found: {bpath}")

    return {
        "passed": len(reasons) == 0,
        "baseline_execution_match_rate": baseline_exec,
        "current_execution_match_rate": current_exec,
        "max_execution_drop": max_execution_drop,
        "reasons": reasons,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.runner",
        description="Run Team Golden-Query Eval Harness & CI Regression Gate.",
    )
    parser.add_argument("--mode", choices=["hybrid", "neural"], default="hybrid")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--no-constrained", dest="constrained_decoding", action="store_false", default=True)
    parser.add_argument("--hard-mining-log", default=None, help="Optional local hard-mining JSONL to attach trend dashboard.")
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE_PATH))
    parser.add_argument("--write-baseline", action="store_true", help="Write measured summary to --baseline")
    parser.add_argument("--ci-gate", action="store_true", help="Enforce CI regression gate (exit 1 on failure)")
    parser.add_argument("--output", default=None, help="Optional JSON report output file")
    args = parser.parse_args(argv)

    report = run_team_eval(
        mode=args.mode,
        model_dir=args.model_dir,
        constrained_decoding=args.constrained_decoding,
    )
    if args.hard_mining_log:
        hm_events = load_events(args.hard_mining_log)
        report["hard_mining_dashboard"] = build_failure_dashboard(hm_events)

    if args.write_baseline:
        summary_only = {k: v for k, v in report.items() if k != "cases"}
        Path(args.baseline).write_text(json.dumps(summary_only, indent=2) + "\n", encoding="utf-8")

    gate_result: dict[str, Any] | None = None
    if args.ci_gate:
        gate_result = check_ci_gate(report, baseline_path=args.baseline)
        report["ci_gate"] = gate_result

    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    printable = {k: v for k, v in report.items() if k != "cases"}
    print(json.dumps(printable, indent=2))

    if gate_result is not None and not gate_result["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
