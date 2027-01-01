"""Tests for Prompt 3: Deterministic-First Repair Loop, Confidence Scoring, Abstention & All 5 Live-Test Regressions."""

from __future__ import annotations

import re

from micro_llm.repair import reconcile_rationale, repair_sql_deterministic, run_repair_loop
from micro_llm.sdk import MicroSQLClient
from sql_engine.generator import DEFAULT_SCHEMA
from sql_engine.parser import parse_sql
from sql_engine.validator import validate_sql


def test_deterministic_repair_loop_fixes_date_dialect_alias_and_dupes() -> None:
    schema = {
        "orders": ["order_id", "customer_id", "order_date", "status", "total_amount"],
        "employees": ["employee_id", "full_name", "department_id", "salary", "hire_date"],
        "departments": ["department_id", "department_name", "location"],
    }

    # 1. Teradata DATE_FORMAT + malformed date '2025--31' -> deterministically repaired in <=2 rounds
    broken_td = (
        "SELECT DATE_FORMAT(order_date, '%Y-%m') AS ym, SUM(total_amount) AS rev "
        "FROM orders WHERE order_date >= DATE '2025-01-01' AND order_date <= '2025--31' "
        "GROUP BY DATE_FORMAT(order_date, '%Y-%m')"
    )
    repaired_sql, val, logs = run_repair_loop(broken_td, dialect="teradata", schema_tables=schema, max_rounds=2)
    assert val["valid"] is True
    assert "DATE_FORMAT" not in repaired_sql.upper()
    assert "'2025--31'" not in repaired_sql
    assert "2025-12-31" in repaired_sql
    assert "TRUNC(" in repaired_sql.upper()
    assert len(logs) >= 1 and logs[0]["strategy"] == "deterministic_fixer"
    assert logs[0]["after_valid"] is True

    # 2. Qualified alias mismatch e.department_name -> re-linked to d.department_name
    bad_qual = (
        "SELECT e.full_name, e.department_name "
        "FROM employees e INNER JOIN departments d ON e.department_id = d.department_id"
    )
    repaired_q, val_q, logs_q = run_repair_loop(bad_qual, dialect="oracle", schema_tables=schema, max_rounds=2)
    assert val_q["valid"] is True
    assert "d.department_name" in repaired_q
    assert "e.department_name" not in repaired_q
    assert len(logs_q) == 1

    # 3. Duplicate projection PROJ001 cleaned up deterministically
    dup_sql = "SELECT order_id, order_id, total_amount FROM orders"
    repaired_d, val_d, logs_d = run_repair_loop(dup_sql, dialect="oracle", schema_tables=schema, max_rounds=2)
    assert val_d["valid"] is True
    assert val_d["warning_count"] == 0
    assert repaired_d.lower().count("order_id") == 1
    assert len(logs_d) == 1

    # 4. Truly ambiguous date (month=13) is NOT silently guessed by deterministic fixer -> remains invalid unless fallback fixes it
    ambig_date = "SELECT order_id FROM orders WHERE order_date = DATE '2025-13-01'"
    v_amb = validate_sql(ambig_date, dialect="oracle", schema_tables=schema, strict_schema=True)
    patched, _ = repair_sql_deterministic(ambig_date, dialect="oracle", issues=v_amb.issues, schema_tables=schema)
    assert validate_sql(patched, dialect="oracle", schema_tables=schema, strict_schema=True).valid is False


def test_five_live_test_prompts_end_to_end() -> None:
    client = MicroSQLClient(mode="hybrid")

    # 1. Teradata monthly sales: must end valid (no DATE_FORMAT, no malformed date) or abstain — never valid-but-broken
    r1 = client.generate(
        "monthly sales revenue in 2025",
        dialect="teradata",
        schema_tables={"orders": DEFAULT_SCHEMA["orders"]},
    )
    if r1["abstained"]:
        assert r1["sql"] == ""
        assert r1["clarifying_questions"]
    else:
        assert r1["validation"]["valid"] is True
        assert "DATE_FORMAT" not in r1["sql"].upper()
        assert "'2025--31'" not in r1["sql"]
        assert "TRUNC(" in r1["sql"].upper()

    # 2. Rationale must never claim CTE/window absent from SQL
    r2 = client.generate(
        "top 5 completed orders in 2025 ordered by total_amount",
        dialect="oracle",
        schema_tables={"orders": DEFAULT_SCHEMA["orders"]},
    )
    p2 = parse_sql(r2["sql"])
    rat_lower = " ".join(r2["rationale"]).lower()
    if not p2.ctes:
        assert not re.search(r"\bctes?\b", rat_lower)
    if not p2.has_window_functions:
        assert "window function" not in rat_lower and "row_number" not in rat_lower

    # Direct unit test of reconcile_rationale stripping false CTE/window claims
    cleaned_rat = reconcile_rationale(
        "SELECT order_id, total_amount FROM orders ORDER BY total_amount DESC FETCH FIRST 5 ROWS ONLY",
        ["Used ANSI CTE with ROW_NUMBER() window function for deterministic per-group ranking in oracle."],
        "oracle",
    )
    assert all(not re.search(r"\bcte\b|\bwindow\b", b.lower()) for b in cleaned_rat)

    # 3. "Hired after 2020" must NOT become "during 2020 only" (>=2020 AND <2021)
    r3 = client.generate(
        "employees hired after 2020",
        dialect="oracle",
        schema_tables={"employees": DEFAULT_SCHEMA["employees"]},
    )
    assert r3["abstained"] is False
    assert r3["validation"]["valid"] is True
    assert "DATE '2021-01-01'" in r3["sql"]
    assert "< DATE '2021-01-01'" not in r3["sql"]

    # 4. Oracle output must NOT invent an unrequested 2024 date filter
    r4 = client.generate(
        "top 5 highest paid employees",
        dialect="oracle",
        schema_tables={"employees": DEFAULT_SCHEMA["employees"]},
    )
    assert r4["abstained"] is False
    assert r4["validation"]["valid"] is True
    assert "2024" not in r4["sql"]
    assert "FETCH FIRST 5 ROWS ONLY" in r4["sql"].upper()

    # 5. "SELECT TOP 10 * FROM dbo.Orders" must classify as MSSQL, NOT Teradata
    a5 = client.analyze("SELECT TOP 10 * FROM dbo.Orders")
    assert a5["predicted_dialect"] == "mssql"
    assert a5["dialect_overruled"] is True
    assert a5["neural_predicted_dialect"] == "teradata"


def test_confidence_scoring_and_abstention_with_clarifying_questions() -> None:
    client = MicroSQLClient(mode="hybrid")

    # 1. Generic ambiguous prompt -> abstains with clarifying questions naming schema tables
    r_amb = client.generate("show all records", dialect="oracle", schema_tables=DEFAULT_SCHEMA)
    assert r_amb["abstained"] is True
    assert r_amb["sql"] == ""
    assert r_amb["confidence"] < 0.55
    assert r_amb["clarifying_questions"]
    assert any("orders" in q or "employees" in q for q in r_amb["clarifying_questions"])

    # 2. Unmatched domain prompt -> abstains
    r_unm = client.generate(
        "top 5 airline flights by baggage delay",
        dialect="teradata",
        schema_tables={"orders": DEFAULT_SCHEMA["orders"], "customers": DEFAULT_SCHEMA["customers"]},
    )
    assert r_unm["abstained"] is True
    assert r_unm["clarifying_questions"]

    # 3. Missing date range prompt -> abstains and asks for start/end dates
    r_date = client.generate(
        "total sales revenue for that period",
        dialect="oracle",
        schema_tables={"orders": DEFAULT_SCHEMA["orders"]},
    )
    assert r_date["abstained"] is True
    assert r_date["abstain_reason"] == "missing_date_range"
    assert any("YYYY-MM-DD" in q for q in r_date["clarifying_questions"])


def test_adversarial_multi_error_repair_and_monkeypatched_neural_override(monkeypatch) -> None:
    schema = {
        "orders": ["order_id", "customer_id", "order_date", "status", "total_amount", "region"],
        "customers": ["customer_id", "customer_name", "region"],
    }

    # 1. Nested-paren DATE_FORMAT(COALESCE(...)) + shadowed base table name repair
    nested_bad = (
        "SELECT DATE_FORMAT(COALESCE(o.order_date, CURRENT_DATE), '%Y-%m') AS ym, "
        "SUM(orders.total_amount) AS rev "
        "FROM orders o WHERE o.order_date <= '2025--31' "
        "GROUP BY DATE_FORMAT(COALESCE(o.order_date, CURRENT_DATE), '%Y-%m')"
    )
    fixed, val, logs = run_repair_loop(nested_bad, dialect="teradata", schema_tables=schema, max_rounds=2)
    assert val["valid"] is True
    assert "DATE_FORMAT" not in fixed.upper()
    assert "o.total_amount" in fixed
    assert "orders.total_amount" not in fixed
    assert "2025-12-31" in fixed
    assert len(logs) <= 2

    # 2. Monkeypatch neural model to emit simultaneous errors (DATE_FORMAT + '2025--31' + e.department_name + 2024 + tautological join)
    client = MicroSQLClient(mode="hybrid")
    assert client._service is not None

    def _evil_neural(*_args, **_kwargs):
        return {
            "text": (
                "SELECT DATE_FORMAT(o.order_date, '%Y-%m'), o.customer_name, SUM(orders.total_amount) "
                "FROM orders o INNER JOIN customers c ON o.customer_id = o.customer_id "
                "WHERE o.order_date >= '2024-01-01' AND o.order_date <= '2025--31'"
            ),
            "dialect_probabilities": {"teradata": 0.9},
            "issue_probabilities": {},
            "latency_ms": 1.0,
            "generated_tokens": 30,
        }

    monkeypatch.setattr(client._service.engine, "generate", _evil_neural)
    res = client.generate(
        "monthly sales revenue in 2025",
        dialect="teradata",
        schema_tables=schema,
    )
    assert res["used_neural_direct"] is False
    assert res["abstained"] is False
    assert res["validation"]["valid"] is True
    assert "DATE_FORMAT" not in res["sql"].upper()
    assert "'2025--31'" not in res["sql"]
    assert "2024" not in res["sql"]
    assert "o.customer_id = o.customer_id" not in res["sql"]
    assert res["repair_rounds"] <= 2


def test_repair_loop_neural_regen_conditioned_on_validator_instructions(monkeypatch) -> None:
    import micro_llm.service as svc_mod

    schema = {
        "orders": ["order_id", "customer_id", "order_date", "status", "total_amount", "region"],
    }
    client = MicroSQLClient(mode="hybrid")
    assert client._service is not None

    # Force grounded SQL to contain an unfixable invalid month ('2025-13-01', DAT001)
    def _broken_grounded(*_args, **_kwargs):
        return {
            "dialect": "oracle",
            "sql": "SELECT order_id, total_amount FROM orders WHERE order_date >= DATE '2025-13-01'",
            "tables_used": ["orders"],
            "rationale": ["Simulated broken grounded SQL."],
        }

    monkeypatch.setattr(svc_mod, "generate_grounded_sql", _broken_grounded)

    # Case A: Repair-conditioned neural re-gen receives structured [FIX: DAT001...] instructions and returns valid SQL
    seen_prompts: list[str] = []

    def _neural_fixes_on_repair(prompt: str, *_args, **_kwargs):
        seen_prompts.append(prompt)
        if "[FIX:" in prompt:
            return {
                "text": "SELECT order_id, total_amount FROM orders WHERE order_date >= DATE '2025-01-01' FETCH FIRST 5 ROWS ONLY",
                "dialect_probabilities": {"oracle": 0.95},
                "issue_probabilities": {},
                "latency_ms": 1.0,
                "generated_tokens": 20,
            }
        # Initial draft is deliberately invalid so it falls into grounded -> repair loop
        return {
            "text": "SELECT bad_col FROM nonexistent_tbl",
            "dialect_probabilities": {"oracle": 0.9},
            "issue_probabilities": {},
            "latency_ms": 1.0,
            "generated_tokens": 10,
        }

    monkeypatch.setattr(client._service.engine, "generate", _neural_fixes_on_repair)
    res_ok = client.generate("top 5 orders in 2025", dialect="oracle", schema_tables=schema)
    assert len(seen_prompts) == 2
    assert "[FIX:" in seen_prompts[1]
    assert "DAT001" in seen_prompts[1]
    assert res_ok["abstained"] is False
    assert res_ok["validation"]["valid"] is True
    assert "DATE '2025-01-01'" in res_ok["sql"]
    assert res_ok["repair_rounds"] == 1
    assert res_ok["repair_log"][0]["strategy"] == "neural_regen"
    assert res_ok["repair_log"][0]["after_valid"] is True

    # Case B: Repair-conditioned neural re-gen STILL returns invalid SQL -> rejected, logged, and abstains
    def _neural_stays_broken(prompt: str, *_args, **_kwargs):
        return {
            "text": "SELECT nonexistent_col FROM orders WHERE order_date = DATE '2025-99-99'",
            "dialect_probabilities": {"oracle": 0.9},
            "issue_probabilities": {},
            "latency_ms": 1.0,
            "generated_tokens": 12,
        }

    monkeypatch.setattr(client._service.engine, "generate", _neural_stays_broken)
    res_fail = client.generate("top 5 orders in 2025", dialect="oracle", schema_tables=schema)
    assert res_fail["abstained"] is True
    assert res_fail["sql"] == ""
    assert res_fail["repair_log"][0]["strategy"] == "neural_regen"
    assert res_fail["repair_log"][0]["after_valid"] is False

    # Case C: Direct run_repair_loop supports grounded_regen strategy tuple/dict when broken candidate came from neural
    fixed_g, val_g, logs_g = run_repair_loop(
        "SELECT order_id FROM orders WHERE order_date = DATE '2025-13-01'",
        dialect="oracle",
        schema_tables=schema,
        max_rounds=2,
        fallback_generator=lambda instrs: {
            "sql": "SELECT order_id FROM orders WHERE order_date >= DATE '2025-01-01'",
            "strategy": "grounded_regen",
            "action": f"Grounded fallback resolved {instrs[0]['code']}.",
        },
    )
    assert val_g["valid"] is True
    assert "DATE '2025-01-01'" in fixed_g
    assert logs_g[0]["strategy"] == "grounded_regen"
    assert logs_g[0]["after_valid"] is True

    # Case D: Repair-conditioned neural re-gen emits syntactically valid SQL that violates Prompt-0 guardrails
    # (hallucinates unrequested 2024 filter & drops TOP 5) -> MUST be rejected and abstain!
    def _neural_hallucinates_2024(prompt: str, *_args, **_kwargs):
        if "[FIX:" in prompt:
            return {
                "text": "SELECT order_id FROM orders WHERE order_date >= DATE '2024-01-01'",
                "dialect_probabilities": {"oracle": 0.95},
                "issue_probabilities": {},
                "latency_ms": 1.0,
                "generated_tokens": 16,
            }
        return {
            "text": "SELECT bad_col FROM nonexistent_tbl",
            "dialect_probabilities": {"oracle": 0.9},
            "issue_probabilities": {},
            "latency_ms": 1.0,
            "generated_tokens": 10,
        }

    monkeypatch.setattr(client._service.engine, "generate", _neural_hallucinates_2024)
    res_hal = client.generate("top 5 orders ordered by total_amount", dialect="oracle", schema_tables=schema)
    assert res_hal["abstained"] is True
    assert res_hal["sql"] == ""
    assert res_hal["repair_log"][0]["strategy"] == "neural_regen"
    assert res_hal["repair_log"][0]["after_valid"] is False
    assert any("grounding" in act.lower() for act in res_hal["repair_log"][0]["actions"])
