"""Unit tests for Phase 2 / Prompt 8: execution-verified synthetic data generator (data_gen/)."""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from pathlib import Path

from data_gen.dedupe import EvalLeakageFilter, schema_fingerprint
from data_gen.pipeline import run_generation_pipeline
from data_gen.schemas import DOMAINS, create_domain_fixture_db, get_domain_catalog, sample_domain_schema
from data_gen.verifier import is_non_trivial_result, verify_sql_execution


def test_schema_sampler_and_seeded_fixtures() -> None:
    rng = random.Random(123)
    for domain in DOMAINS:
        spec = sample_domain_schema(domain, rng, schema_prefix="EDW")
        assert spec.domain == domain
        assert spec.schema_tables
        assert spec.catalog.foreign_keys

        # Verify PI / PPI / partition metadata is populated
        has_pi = any(meta["primary_index"] for meta in spec.metadata.values())
        has_part = any(meta["partition_columns"] for meta in spec.metadata.values())
        assert has_pi, f"Expected Teradata Primary Index metadata in {domain}"
        assert has_part, f"Expected partition/PPI metadata in {domain}"

        conn = create_domain_fixture_db(domain, seed=42)
        try:
            # Verify strict read-only PRAGMA query_only = ON
            q_only = conn.execute("PRAGMA query_only;").fetchone()[0]
            assert q_only == 1
            try:
                conn.execute(f"DELETE FROM {spec.hierarchy.table}")
                raise AssertionError("Expected read-only SQLite connection to block DELETE")
            except sqlite3.OperationalError:
                pass

            # Verify every table is populated
            for tbl in spec.schema_tables:
                cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                assert cnt > 0, f"Table {domain}.{tbl} should be non-empty"

            # Verify 3-level hierarchy exists for CONNECT BY / WITH RECURSIVE
            h = spec.hierarchy
            roots = conn.execute(f"SELECT COUNT(*) FROM {h.table} WHERE {h.parent_col} IS NULL").fetchone()[0]
            children = conn.execute(f"SELECT COUNT(*) FROM {h.table} WHERE {h.parent_col} IS NOT NULL").fetchone()[0]
            assert roots >= 1 and children >= 10
        finally:
            conn.close()


def test_verifier_rejects_broken_gold_and_trivial_results() -> None:
    spec = get_domain_catalog("banking")
    conn = create_domain_fixture_db("banking", seed=42)
    try:
        bad_cases = [
            # Wrong-dialect functions
            ("teradata", "SELECT DATE_FORMAT(txn_date, '%Y-%m'), SUM(amount) FROM transactions GROUP BY DATE_FORMAT(txn_date, '%Y-%m')", "validation_failed"),
            ("teradata", "SELECT NVL(amount, 0) FROM transactions", "validation_failed"),
            # Malformed / invalid calendar dates
            ("teradata", "SELECT txn_id FROM transactions WHERE txn_date <= '2025--31'", "validation_failed"),
            ("oracle", "SELECT txn_id FROM transactions WHERE txn_date = DATE '2025-02-29'", "validation_failed"),
            # Unknown column / bad syntax
            ("oracle", "SELECT ghost_col FROM transactions", "validation_failed"),
            ("oracle", "SELECT txn_id FROM transactions WHERE", "execution_failed"),
            # Empty result set
            ("oracle", "SELECT txn_id, amount FROM transactions WHERE 1 = 0", "trivial_result"),
            # All-NULL aggregate
            ("oracle", "SELECT SUM(amount) FROM transactions WHERE 1 = 0", "trivial_result"),
            # Zero-count scalar
            ("oracle", "SELECT COUNT(*) FROM transactions WHERE 1 = 0", "trivial_result"),
        ]
        for dialect, sql, expected_reason in bad_cases:
            out = verify_sql_execution(sql, dialect, spec.schema_tables, conn)
            assert out.passed is False, f"Verifier must reject broken/trivial SQL: {dialect} | {sql}"
            assert out.reason == expected_reason, f"Expected {expected_reason}, got {out.reason} for {sql}"

        # Direct is_non_trivial_result unit checks
        assert is_non_trivial_result([])[0] is False
        assert is_non_trivial_result([(None, None)])[0] is False
        assert is_non_trivial_result([(0,)])[0] is False
        assert is_non_trivial_result([(0.0, "")])[0] is False
        assert is_non_trivial_result([(42, "ACTIVE")])[0] is True

        # Valid query passes with row_count > 0 and deterministic result_hash
        good = verify_sql_execution(
            "SELECT txn_id, amount FROM transactions WHERE status = 'COMPLETED' ORDER BY amount DESC FETCH FIRST 5 ROWS ONLY",
            "oracle",
            spec.schema_tables,
            conn,
        )
        assert good.passed is True
        assert good.row_count == 5
        assert good.result_hash and len(good.result_hash) == 24
    finally:
        conn.close()


def test_dedupe_catches_planted_eval_leaks() -> None:
    flt = EvalLeakageFilter.from_repo()
    # Plant a synthetic eval item (ensures portability even on clean clones without bird/kaggledbqa caches)
    planted_schema = {"widgets": ["widget_id", "widget_name", "price", "created_date"]}
    planted_sql = "SELECT widget_name, price FROM widgets WHERE price > 50 ORDER BY price DESC"
    planted_q = "List the names and prices of all widgets priced above fifty dollars"
    flt.add_eval_entry("planted_eval", sql=planted_sql, question=planted_q, schema_tables=planted_schema)

    # 1. Exact SQL leak with changed casing/whitespace/comment
    leak_sql = flt.check_candidate(
        dialect="oracle",
        question="Completely unrelated question text for test",
        sql="/* comment */ select   widget_name ,  price from widgets where price > 50 order by price desc;",
        schema_tables={"other_tbl": ["id", "val"]},
    )
    assert leak_sql.leaked is True
    assert leak_sql.reason == "eval_leak_sql"
    assert leak_sql.matched_source == "planted_eval"

    # 2. Exact schema-fingerprint leak (reordered tables and columns)
    leak_sch = flt.check_candidate(
        dialect="teradata",
        question="Totally fresh question with no overlap whatsoever",
        sql="SELECT COUNT(*) FROM widgets",
        schema_tables={"EDW.widgets": ["created_date", "price", "widget_id", "widget_name"]},
    )
    assert leak_sch.leaked is True
    assert leak_sch.reason == "eval_leak_schema"

    # 3. Paraphrased question n-gram leak (high 4-gram overlap)
    leak_ng = flt.check_candidate(
        dialect="oracle",
        question="Show the names and prices of all widgets priced above fifty dollars please",
        sql="SELECT widget_id FROM alt_table WHERE active = 1",
        schema_tables={"alt_table": ["widget_id", "active"]},
    )
    assert leak_ng.leaked is True
    assert leak_ng.reason == "eval_leak_question_ngram"

    # 4. Fixture golden SQL leak (always indexed from evals/golden_sets.py)
    leak_fixture = flt.check_candidate(
        dialect="oracle",
        question="Unrelated prompt text",
        sql="SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id FROM employees ORDER BY salary DESC FETCH FIRST 5 ROWS ONLY",
        schema_tables={"fake_tbl": ["a"]},
    )
    assert leak_fixture.leaked is True
    assert leak_fixture.reason == "eval_leak_sql"
    assert leak_fixture.matched_source and leak_fixture.matched_source.startswith("fixture_golden:")

    # 5. Schema fingerprint invariant to column/table order & schema prefix
    fp1 = schema_fingerprint({"dbo.orders": ["b", "a"], "customers": ["c", "d"]})
    fp2 = schema_fingerprint({"customers": ["d", "c"], "orders": ["a", "b"]})
    assert fp1 == fp2

    # 6. Clean non-overlapping candidate passes
    clean = flt.check_candidate(
        dialect="teradata",
        question="Monthly billing invoice due amount by payment method across telecom regions",
        sql="SELECT payment_method, SUM(due_amount) FROM billing_invoices GROUP BY payment_method",
        schema_tables={"billing_invoices": ["invoice_id", "payment_method", "due_amount", "invoice_date"]},
    )
    assert clean.leaked is False
    assert clean.reason == "ok"


def test_mini_pipeline_end_to_end_stratified_and_verified(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "mini_v1.jsonl"
    out_manifest = tmp_path / "mini_manifest.json"
    manifest = run_generation_pipeline(
        target_count=200,
        output_path=out_jsonl,
        manifest_path=out_manifest,
        seed=7,
    )
    assert manifest["kept_count"] == 200
    assert manifest["written_rows"] == 200
    assert manifest["by_complexity"] == {"analytic": 50, "basic": 40, "date": 50, "join": 60}
    assert out_jsonl.is_file() and out_manifest.is_file()

    # SHA-256 matches actual file
    actual_sha = hashlib.sha256(out_jsonl.read_bytes()).hexdigest()
    assert manifest["output_sha256"] == actual_sha

    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 200
    assert all(r["verification"]["passed"] is True for r in rows)
    assert all(r["verification"]["row_count"] >= 1 for r in rows)
    assert all(r["split"] == "train" for r in rows)

    dialects = {r["dialect"] for r in rows}
    assert {"oracle", "teradata"} <= dialects
    categories = {r["category"] for r in rows}
    assert {"anti_join", "monthly_agg", "qualify", "top_n_per_group"} <= categories
    assert "connect_by" in categories
    for r in rows:
        if r["category"] == "connect_by":
            u = r["gold_sql"].upper()
            if "WHERE " in u:
                assert u.index("WHERE ") < u.index("START WITH "), f"Oracle WHERE must precede START WITH: {r['gold_sql']}"
