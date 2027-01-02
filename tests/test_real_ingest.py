"""Unit tests for Phase 2 / Prompt 9: real-data ingestion, hard-fail dev/test guard & MANIFEST.md."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from data_gen.real_ingest import (
    DevTestSplitViolationError,
    assert_no_dev_test_files,
    run_real_ingestion_pipeline,
)


def test_hard_fail_on_dev_or_test_split_files(tmp_path: Path) -> None:
    forbidden_names = (
        "cosql_dev.json",
        "spider_context_val.json",
        "mini_dev_sqlite.jsonl",
        "gretelai_test.snappy.parquet",
        "dev_gold.txt",
        "validation_sql.json",
    )
    for name in forbidden_names:
        with pytest.raises(DevTestSplitViolationError):
            assert_no_dev_test_files([tmp_path / name])

    # Non-split filenames containing substrings like "device" or "delivery" must NOT false-positive
    assert_no_dev_test_files([tmp_path / "device_train.json", tmp_path / "delivery_train.parquet"])

    # Dev file hidden inside a scanned directory must hard-fail
    sub = tmp_path / "raw_dir"
    sub.mkdir()
    (sub / "cosql_dev.json").write_text("[]", encoding="utf-8")
    with pytest.raises(DevTestSplitViolationError):
        assert_no_dev_test_files([sub])

    # Eval DB inside a training DB directory must hard-fail
    db_dir = tmp_path / "train_dbs"
    (db_dir / "concert_singer").mkdir(parents=True)
    (db_dir / "concert_singer" / "concert_singer.sqlite").write_bytes(b"")
    with pytest.raises(DevTestSplitViolationError):
        assert_no_dev_test_files([], db_dirs=[db_dir], extra_eval_dbs={"concert_singer"})

    # CLI must exit non-zero when handed a dev/test file
    cp = subprocess.run(
        [sys.executable, "-m", "data_gen.real_ingest", "--spider-train", str(tmp_path / "cosql_dev.json"), "--bird-train", ""],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp.returncode == 2
    assert "Hard-fail" in cp.stderr


def test_real_ingestion_mini_end_to_end_and_manifest(tmp_path: Path) -> None:
    # Build a real temp training SQLite DB
    db_dir = tmp_path / "dbs"
    (db_dir / "toy_shop").mkdir(parents=True)
    db_path = db_dir / "toy_shop" / "toy_shop.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE items (item_id INTEGER PRIMARY KEY, item_name TEXT, category TEXT, price REAL);
        INSERT INTO items VALUES (1, 'Cable', 'TECH', 19.99), (2, 'Lamp', 'HOME', 49.50), (3, 'Monitor', 'TECH', 299.00);
        """
    )
    conn.commit()
    conn.close()

    # 1. Mini BIRD train JSONL (1 valid, 1 broken column, 1 fixture-golden SQL leak)
    bird_path = tmp_path / "bird_train.jsonl"
    bird_rows = [
        {
            "db_id": "toy_bird",
            "question": "List names of active widgets with price over 25",
            "evidence": "active widgets means flag = 1",
            "SQL": "SELECT name FROM widgets WHERE flag = 1 AND price > 25",
            "schema": "CREATE TABLE widgets (id INTEGER PRIMARY KEY, name TEXT, flag INTEGER, price REAL);",
        },
        {
            "db_id": "toy_bird",
            "question": "Show nonexistent column from widgets",
            "evidence": "",
            "SQL": "SELECT missing_col FROM widgets",
            "schema": "CREATE TABLE widgets (id INTEGER PRIMARY KEY, name TEXT, flag INTEGER, price REAL);",
        },
        {
            "db_id": "toy_bird",
            "question": "Top 5 employees by salary",
            "evidence": "",
            "SQL": "SELECT employee_id, full_name, department_id, title, salary, hire_date, manager_id FROM employees ORDER BY salary DESC FETCH FIRST 5 ROWS ONLY",
            "schema": "CREATE TABLE employees (employee_id INTEGER, full_name TEXT, department_id INTEGER, title TEXT, salary REAL, hire_date TEXT, manager_id INTEGER);",
        },
    ]
    bird_path.write_text("\n".join(json.dumps(r) for r in bird_rows) + "\n", encoding="utf-8")

    # 2. Mini Spider train JSON (1 valid executed, 1 empty trivial result, 1 broken SQL)
    spider_path = tmp_path / "spider_train.json"
    spider_rows = [
        {
            "db_id": "toy_shop",
            "question": "Which items cost more than 20 dollars?",
            "query": "SELECT item_name, price FROM items WHERE price > 20 ORDER BY price DESC",
            "schema_tables": {"items": ["item_id", "item_name", "category", "price"]},
        },
        {
            "db_id": "toy_shop",
            "question": "Which items cost more than 99999 dollars?",
            "query": "SELECT item_name FROM items WHERE price > 99999",
            "schema_tables": {"items": ["item_id", "item_name", "category", "price"]},
        },
        {
            "db_id": "toy_shop",
            "question": "Broken SQL query on items",
            "query": "SELECT ghost_col FROM items",
            "schema_tables": {"items": ["item_id", "item_name", "category", "price"]},
        },
    ]
    spider_path.write_text(json.dumps(spider_rows), encoding="utf-8")

    # 3. Mini CoSQL train JSON (final + multi-turn follow-up preserving context)
    cosql_path = tmp_path / "cosql_train.json"
    cosql_rows = [
        {
            "database_id": "toy_shop",
            "final": {
                "utterance": "Show average price per category in toy shop",
                "query": "SELECT category, AVG(price) FROM items GROUP BY category",
            },
            "interaction": [
                {
                    "utterance": "List all tech items",
                    "query": "SELECT item_name FROM items WHERE category = 'TECH'",
                },
                {
                    "utterance": "Now only those above 100",
                    "query": "SELECT item_name FROM items WHERE category = 'TECH' AND price > 100",
                },
            ],
        }
    ]
    cosql_path.write_text(json.dumps(cosql_rows), encoding="utf-8")

    out_jsonl = tmp_path / "real_out.jsonl"
    out_json = tmp_path / "real_manifest.json"
    out_md = tmp_path / "MANIFEST.md"

    manifest = run_real_ingestion_pipeline(
        bird_train_path=bird_path,
        spider_train_path=spider_path,
        cosql_train_path=cosql_path,
        spider_db_dir=db_dir,
        output_path=out_jsonl,
        manifest_json_path=out_json,
        manifest_md_path=out_md,
        synthetic_manifest_path=None,
    )

    assert manifest["sources"]["bird_train"]["kept_rows"] == 1
    assert manifest["sources"]["bird_train"]["dropped_by_reason"]["execution_failed"] == 1
    assert manifest["sources"]["bird_train"]["dropped_by_reason"]["eval_leak_sql"] == 1

    assert manifest["sources"]["spider_train"]["kept_rows"] == 1
    assert manifest["sources"]["spider_train"]["dropped_by_reason"]["trivial_result"] == 1
    assert manifest["sources"]["spider_train"]["dropped_by_reason"]["execution_failed"] == 1

    assert manifest["sources"]["cosql_train"]["kept_rows"] == 3
    assert manifest["kept_total"] == 5

    rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 5
    assert all(r["split"] == "train" and r["verification"]["passed"] is True for r in rows)
    followups = [r for r in rows if r["category"] == "cosql_followup"]
    assert len(followups) == 1
    assert "Context:" in followups[0]["question"] and "Follow-up:" in followups[0]["question"]

    # Manifest Markdown has licence, attribution, sha256, and overlap audit
    md_text = out_md.read_text(encoding="utf-8")
    assert "CC BY-SA 4.0" in md_text
    assert "bird_train" in md_text and "spider_train" in md_text and "cosql_train" in md_text
    assert "Zero-Leakage & Eval Overlap Audit" in md_text
    actual_sha = hashlib.sha256(out_jsonl.read_bytes()).hexdigest()
    assert actual_sha == manifest["output_sha256"]
    assert actual_sha in md_text
