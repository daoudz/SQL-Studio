"""Unit and integration tests for micro_llm.execution_eval and Fix 2 metric reporting."""

from __future__ import annotations

import io
import json
import sqlite3
import zipfile
from pathlib import Path

import pytest

from micro_llm.execution_eval import (
    DedupeIndex,
    EvalExample,
    _download_file,
    _extract_sqlite_dbs_from_zip,
    _format_summary_report,
    build_schema_hint_for_question,
    canonicalize_dataset_name,
    dedupe_eval_examples,
    evaluate_execution,
    execute_sqlite_query,
    has_top_level_order_by,
    introspect_sqlite_schema,
    load_manifest_dedupe_index,
    main as eval_main,
    normalize_cell,
    normalize_sql,
    normalized_question_hash,
    normalized_sql_hash,
    results_match,
)
from micro_llm.tokenizer import MicroSQLTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"


def _create_sample_sqlite(db_path: Path) -> Path:
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, price REAL, tag TEXT, raw BLOB)")
    conn.executemany(
        "INSERT INTO items (name, price, tag, raw) VALUES (?, ?, ?, ?)",
        [
            ("alpha", 10.0, "a", b"\x01\x02"),
            ("beta", 20.5, None, b"\x03"),
            ("gamma", 10.0, "a", None),
            ("delta", 30.0, "b", b""),
        ],
    )
    conn.commit()
    conn.close()
    return db_path


def test_has_top_level_order_by_edge_cases() -> None:
    # True cases (top-level ORDER BY)
    assert has_top_level_order_by("SELECT id FROM items ORDER BY id DESC") is True
    assert has_top_level_order_by("SELECT id FROM items ORDER\n\tBY price ASC LIMIT 5") is True
    assert has_top_level_order_by("SELECT id FROM items ORDER /* inline */ BY id") is True
    assert has_top_level_order_by("WITH c AS (SELECT id FROM items) SELECT * FROM c ORDER BY id") is True
    assert has_top_level_order_by("SELECT id FROM a UNION SELECT id FROM b ORDER BY id") is True
    assert has_top_level_order_by(
        "SELECT id, ROW_NUMBER() OVER (PARTITION BY tag ORDER BY price) FROM items ORDER BY id"
    ) is True
    assert has_top_level_order_by("SELECT id FROM items WHERE name = 'it''s fine' ORDER BY id") is True

    # False cases (nested, commented, quoted, literal, or absent)
    assert has_top_level_order_by("") is False
    assert has_top_level_order_by("SELECT order_id FROM orders") is False
    assert has_top_level_order_by(
        "SELECT id, ROW_NUMBER() OVER (PARTITION BY tag ORDER BY price DESC) AS rn FROM items"
    ) is False
    assert has_top_level_order_by(
        "SELECT * FROM (SELECT id FROM items ORDER BY price DESC LIMIT 3) sub"
    ) is False
    assert has_top_level_order_by(
        "WITH top_items AS (SELECT id FROM items ORDER BY price DESC LIMIT 3) SELECT * FROM top_items"
    ) is False
    assert has_top_level_order_by("SELECT GROUP_CONCAT(name ORDER BY name) FROM items") is False
    assert has_top_level_order_by("SELECT 'ORDER BY id' FROM items") is False
    assert has_top_level_order_by("SELECT 'a'' ORDER BY id' FROM items") is False
    assert has_top_level_order_by("SELECT id FROM items -- ORDER BY id") is False
    assert has_top_level_order_by("SELECT id /* ORDER BY id */ FROM items") is False
    assert has_top_level_order_by('SELECT "ORDER BY" FROM items') is False
    assert has_top_level_order_by("SELECT `order by` FROM items") is False
    assert has_top_level_order_by("SELECT [ORDER BY] FROM items") is False


def test_sqlite_execution_multiset_ordered_types_and_guards(tmp_path: Path) -> None:
    db = _create_sample_sqlite(tmp_path / "sample.sqlite")

    # 1. Multiset match ignores row order, preserves duplicates, handles NULL + bytes + int/float equivalence
    g_unord = execute_sqlite_query(db, "SELECT price, tag FROM items ORDER BY id ASC", ordered=False)
    p_unord = execute_sqlite_query(db, "SELECT CAST(price AS REAL), tag FROM items ORDER BY id DESC", ordered=False)
    assert g_unord.ok and p_unord.ok
    assert results_match(p_unord, g_unord) is True

    # Multiplicity matters in multiset comparison: [10, 10, 20.5, 30] != [10, 20.5, 30]
    p_distinct = execute_sqlite_query(db, "SELECT DISTINCT price, tag FROM items", ordered=False)
    assert p_distinct.ok
    assert results_match(p_distinct, g_unord) is False

    # 2. Ordered match requires exact order
    g_ord = execute_sqlite_query(db, "SELECT id FROM items ORDER BY id ASC", ordered=True)
    p_ord_same = execute_sqlite_query(db, "SELECT id FROM items ORDER BY id ASC", ordered=True)
    p_ord_rev = execute_sqlite_query(db, "SELECT id FROM items ORDER BY id DESC", ordered=True)
    assert results_match(p_ord_same, g_ord) is True
    assert results_match(p_ord_rev, g_ord) is False

    # 3. Numeric equivalence (int vs float, -0.0 vs 0, float rounding to int boundary, NaN/Inf)
    assert normalize_cell(10) == normalize_cell(10.0)
    assert normalize_cell(0) == normalize_cell(-0.0)
    assert normalize_cell(0.9999999) == normalize_cell(1)
    assert normalize_cell(0.9999999) == normalize_cell(1.0)
    assert normalize_cell(1e-10) == normalize_cell(0)
    assert normalize_cell(-1e-10) == normalize_cell(0)
    assert normalize_cell(2.0000001) == normalize_cell(2)
    assert normalize_cell(0.1 + 0.2) == normalize_cell(0.3)
    assert normalize_cell(float("nan")) == normalize_cell(float("nan"))
    assert normalize_cell(float("inf")) != normalize_cell(float("-inf"))

    # Mismatched ordered flags in results_match
    assert results_match(p_ord_rev, g_ord) is False
    g_id_unord = execute_sqlite_query(db, "SELECT id FROM items", ordered=False)
    assert results_match(p_ord_rev, g_id_unord) is True
    with pytest.raises(ValueError, match="ordered=True"):
        results_match(g_id_unord, g_ord)

    g_num = execute_sqlite_query(db, "SELECT 10, 0.1 + 0.2, NULL", ordered=False)
    p_num = execute_sqlite_query(db, "SELECT 10.0, 0.3, NULL", ordered=False)
    assert results_match(p_num, g_num) is True

    # 4. Empty result sets match only empty result sets
    g_empty = execute_sqlite_query(db, "SELECT id FROM items WHERE id < 0", ordered=False)
    p_empty = execute_sqlite_query(db, "SELECT id FROM items WHERE name = 'missing'", ordered=False)
    assert g_empty.ok and p_empty.ok and g_empty.row_count == 0
    assert results_match(p_empty, g_empty) is True
    assert results_match(g_ord, g_empty) is False

    # 5. Error & safety guards: empty SQL, syntax error, multi-statement, read-only write block
    assert execute_sqlite_query(db, "   ", ordered=False).error == "empty_sql"
    assert execute_sqlite_query(db, "SELECT FROM items", ordered=False).ok is False
    assert execute_sqlite_query(db, "SELECT 1; DROP TABLE items", ordered=False).ok is False
    assert execute_sqlite_query(db, "DELETE FROM items", ordered=False).ok is False
    assert execute_sqlite_query(db, "INSERT INTO items (name) VALUES ('hack')", ordered=False).ok is False

    # Verify DB was NOT modified
    verify = execute_sqlite_query(db, "SELECT COUNT(*) FROM items", ordered=False)
    assert verify.ok and verify.rows_multiset == {((("int", 4),)): 1}

    # 6. Row-limit protection rejects truncated output (prevents false matches)
    r_capped = execute_sqlite_query(db, "SELECT id FROM items", ordered=False, max_rows=2)
    assert r_capped.ok is False
    assert "row_limit_exceeded" in (r_capped.error or "")

    # 7. Timeout protection aborts runaway recursive queries promptly
    slow_sql = (
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 50000000) "
        "SELECT COUNT(*) FROM cnt"
    )
    r_to = execute_sqlite_query(db, slow_sql, ordered=False, timeout_seconds=0.05)
    assert r_to.ok is False
    assert "interrupted" in (r_to.error or "").lower()


def test_dedupe_against_manifest_sql_and_question_hashes(tmp_path: Path) -> None:
    # Normalization invariance: comments outside quotes, Spider spacing, and literal preservation
    assert normalized_sql_hash("SELECT  a  FROM t; -- c") == normalized_sql_hash("select a /* x */ from t")
    assert normalized_sql_hash("select count ( * ) from singer") == normalized_sql_hash("SELECT COUNT(*) FROM singer")
    assert normalized_sql_hash("SELECT a , b FROM t") == normalized_sql_hash("select a, b from t")
    assert normalize_sql("SELECT 'a--b' FROM t") == "select 'a--b' from t"
    assert normalize_sql("SELECT 'a/*b*/c' FROM t") == "select 'a/*b*/c' from t"
    assert normalized_question_hash("  What is total sales? ") == normalized_question_hash("what is total sales")

    # Build a miniature dataset_manifest.json + train.jsonl + raw json
    cache_dir = tmp_path / "hf_cache"
    raw_dir = cache_dir / "raw"
    raw_dir.mkdir(parents=True)
    (cache_dir / "train.jsonl").write_text(
        json.dumps({"prompt": "How many items exist? (count rows)", "sql": "SELECT COUNT(*) FROM items"}) + "\n",
        encoding="utf-8",
    )
    (raw_dir / "sample_raw.json").write_text(
        json.dumps([{"question": "List all item names", "answer": "SELECT name FROM items"}]),
        encoding="utf-8",
    )
    manifest_path = cache_dir / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps({"version": 2, "artifacts": [{"local_name": "sample_raw.json"}]}),
        encoding="utf-8",
    )

    idx = load_manifest_dedupe_index(manifest_path)
    assert isinstance(idx, DedupeIndex)
    assert "train.jsonl" in idx.sources_indexed
    assert "raw/sample_raw.json" in idx.sources_indexed

    fake_db = tmp_path / "x.sqlite"
    examples = [
        # Collides by BOTH SQL hash and base question hash (BIRD evidence stripped)
        EvalExample("1", "db", fake_db, "How many items exist?", "select count(*) from items;"),
        # Collides by SQL hash only
        EvalExample("2", "db", fake_db, "Totally new phrasing", "SELECT name FROM items"),
        # Collides by question hash only
        EvalExample("3", "db", fake_db, "List all item names?", "SELECT DISTINCT name FROM items"),
        # Clean non-colliding row
        EvalExample("4", "db", fake_db, "What is the max price?", "SELECT MAX(price) FROM items"),
    ]
    kept, stats = dedupe_eval_examples(examples, idx)
    assert [e.example_id for e in kept] == ["4"]
    assert stats.total_before_dedupe == 4
    assert stats.dropped_by_sql_hash == 2
    assert stats.dropped_by_question_hash == 2
    assert stats.dropped_by_both == 1
    assert stats.total_dropped == 3
    assert stats.total_after_dedupe == 1


def test_spider_dev_explicitly_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    for bad in ("spider", "spider_dev", "spider-dev", "xlangai/spider", "richardr1126/spider-context-validation"):
        with pytest.raises(ValueError, match="contaminated"):
            canonicalize_dataset_name(bad)

    assert canonicalize_dataset_name("birdsql/bird_mini_dev") == "birdsql/bird_mini_dev"
    assert canonicalize_dataset_name("kaggledbqa") == "KaggleDBQA"

    rc = eval_main(["--dataset", "spider_dev"])
    assert rc == 2
    assert "contaminated" in capsys.readouterr().err.lower()

    # Non-positive --limit is explicitly rejected rather than silently ignored
    rc_lim = eval_main(["--dataset", "kaggledbqa", "--limit", "0"])
    assert rc_lim == 2
    assert "positive integer" in capsys.readouterr().err.lower()


def test_incomplete_dedupe_warnings_zip_extraction_and_download_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Empty manifest cache produces explicit incomplete dedupe warnings
    empty_dir = tmp_path / "empty_hf"
    empty_dir.mkdir()
    manifest = empty_dir / "dataset_manifest.json"
    manifest.write_text(
        json.dumps({"version": 2, "artifacts": [{"local_name": "missing.parquet"}]}),
        encoding="utf-8",
    )
    idx = load_manifest_dedupe_index(manifest)
    _, stats = dedupe_eval_examples([EvalExample("1", "db", tmp_path / "x.sqlite", "Q?", "SELECT 1")], idx)
    assert stats.complete is False
    assert any("EMPTY" in w for w in stats.warnings)
    assert any("missing.parquet" in w for w in stats.warnings)
    summary = _format_summary_report(
        {
            "dataset": "KaggleDBQA",
            "model_name": "test",
            "mode": "neural",
            "dedupe": stats.to_dict(),
            "evaluated_count": 1,
            "valid_execution_count": 0,
            "valid_execution_rate": 0.0,
            "execution_match_count": 0,
            "execution_match_rate": 0.0,
            "ordered_gold_count": 0,
            "ordered_match_count": 0,
            "unordered_gold_count": 1,
            "unordered_match_count": 0,
            "avg_generate_latency_ms": 1.0,
            "avg_exec_latency_ms": 1.0,
            "total_eval_seconds": 0.1,
            "error_categories": {},
        }
    )
    assert "Dedupe warning:" in summary

    # 1b. Prebuilt train_hash_index.jsonl.gz enables complete=True on clean clones without raw/ or train.jsonl
    from micro_llm.build_dedupe_index import build_dedupe_index

    src_dir = tmp_path / "hydrated_hf"
    src_raw = src_dir / "raw"
    src_raw.mkdir(parents=True)
    (src_dir / "train.jsonl").write_text(
        json.dumps({"prompt": "Total items count?", "sql": "SELECT COUNT(*) FROM items"}) + "\n",
        encoding="utf-8",
    )
    (src_raw / "sample.json").write_text(
        json.dumps([{"question": "List item names", "answer": "SELECT name FROM items"}]),
        encoding="utf-8",
    )
    src_manifest = src_dir / "dataset_manifest.json"
    src_manifest.write_text(
        json.dumps({"version": 2, "artifacts": [{"local_name": "sample.json"}]}),
        encoding="utf-8",
    )
    idx_out = empty_dir / "train_hash_index.jsonl.gz"
    with pytest.raises(RuntimeError, match="partial dedupe index"):
        build_dedupe_index(src_manifest, idx_out)
    (src_dir / "val.jsonl").write_text("", encoding="utf-8")
    (src_dir / "heldout_test.jsonl").write_text("", encoding="utf-8")
    build_summary = build_dedupe_index(src_manifest, idx_out)
    assert build_summary["sql_hashes"] == 2
    assert build_summary["question_hashes"] == 2
    assert build_summary["size_bytes"] > 0

    clean_idx = load_manifest_dedupe_index(manifest)
    assert "train_hash_index.jsonl.gz" in clean_idx.sources_indexed
    assert clean_idx.skipped_sources == []
    kept_clean, clean_stats = dedupe_eval_examples(
        [
            EvalExample("1", "db", tmp_path / "x.sqlite", "Different question", "select count(*) from items;"),
            EvalExample("2", "db", tmp_path / "x.sqlite", "List item names?", "SELECT id FROM items"),
            EvalExample("3", "db", tmp_path / "x.sqlite", "Max price?", "SELECT MAX(price) FROM items"),
        ],
        clean_idx,
    )
    assert clean_stats.complete is True
    assert clean_stats.warnings == []
    assert clean_stats.dropped_by_sql_hash == 1
    assert clean_stats.dropped_by_question_hash == 1
    assert [e.example_id for e in kept_clean] == ["3"]

    # 2. Zip extraction ignores macOS __MACOSX / ._ resource forks
    zip_path = tmp_path / "dbs.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("__MACOSX/databases/._real.sqlite", b"garbage-appledouble")
        zf.writestr("databases/real/real.sqlite", b"SQLite format 3\x00")
    extracted = _extract_sqlite_dbs_from_zip(zip_path, tmp_path / "extracted")
    assert list(extracted.keys()) == ["real"]
    assert extracted["real"].read_bytes() == b"SQLite format 3\x00"
    assert not (tmp_path / "extracted" / "._real.sqlite").exists()

    # 3. expect_zip=True rejects HTML error pages and cleans up .tmp file
    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=60: _FakeResp(b"<html>rate limited</html>"))
    dest = tmp_path / "bad.zip"
    with pytest.raises(RuntimeError, match="not a valid ZIP archive"):
        _download_file("https://example.invalid/bad.zip", dest, expect_zip=True)
    assert not dest.exists()
    assert not dest.with_suffix(".zip.tmp").exists()


def test_schema_introspection_and_budgeted_prompt(tmp_path: Path) -> None:
    db = _create_sample_sqlite(tmp_path / "schema_test.sqlite")
    schema = introspect_sqlite_schema(db)
    assert list(schema.keys()) == ["items"]
    assert schema["items"] == ["id", "name", "price", "tag", "raw"]

    tok = MicroSQLTokenizer.load(MODELS_DIR / "tokenizer.json")
    big_schema = {
        f"table_{t}": [f"col_{c}" for c in range(25)] + (["Capacity", "County"] if t == 7 else [])
        for t in range(10)
    }
    hint, eff_q = build_schema_hint_for_question(
        big_schema,
        "Which counties have the highest capacities across regions?",
        tok,
        max_prompt_tokens=150,
    )
    assert "table_7(" in hint
    assert "Capacity" in hint and "County" in hint
    full_prompt = tok.format_prompt("generate", "sqlite", eff_q, schema_hint=hint)
    ids = tok.encode(full_prompt, add_bos=True)
    assert len(ids) <= 150
    assert tok.token_to_id["<|in|>"] in ids
    assert ids[-1] == tok.token_to_id["<|out|>"]


def test_evaluate_execution_end_to_end_with_mocked_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _create_sample_sqlite(tmp_path / "mini.sqlite")
    cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir()
    (cache_dir / "train.jsonl").write_text(
        json.dumps({"prompt": "Contaminated question", "sql": "SELECT 1"}) + "\n",
        encoding="utf-8",
    )
    manifest = cache_dir / "dataset_manifest.json"
    manifest.write_text(json.dumps({"version": 2, "artifacts": []}), encoding="utf-8")

    examples = [
        EvalExample("dup", "mini", db, "Contaminated question", "SELECT 1"),
        EvalExample("q1", "mini", db, "Show all item prices", "SELECT price FROM items"),
        EvalExample("q2", "mini", db, "List items ordered by price descending", "SELECT name FROM items ORDER BY price DESC"),
    ]
    monkeypatch.setattr("micro_llm.execution_eval.load_kaggledbqa", lambda _dir: examples)

    # Monkeypatch engine.generate to return 1 exact match (different order, unordered gold -> match!)
    # and 1 wrong order (ordered gold -> valid execution, no match!)
    answers = iter(["SELECT price FROM items ORDER BY id DESC", "SELECT name FROM items ORDER BY price ASC"])
    monkeypatch.setattr(
        "micro_llm.inference.MicroSQLInferenceEngine.generate",
        lambda self, prompt, **kwargs: {"text": next(answers), "latency_ms": 1.2, "generated_tokens": 8},
    )

    report = evaluate_execution(
        dataset="kaggledbqa",
        model_dir=MODELS_DIR,
        manifest_path=manifest,
        eval_cache_dir=tmp_path,
        mode="neural",
    )
    assert report["dataset"] == "KaggleDBQA"
    assert report["dedupe"]["total_before_dedupe"] == 3
    assert report["dedupe"]["total_dropped"] == 1
    assert report["dedupe"]["total_after_dedupe"] == 2
    assert report["evaluated_count"] == 2
    assert report["valid_execution_count"] == 2
    assert report["valid_execution_rate"] == 1.0
    assert report["execution_match_count"] == 1
    assert report["execution_match_rate"] == 0.5
    assert report["unordered_match_count"] == 1
    assert report["ordered_match_count"] == 0


def test_training_metrics_has_renamed_labels_floor_and_execution_benchmark() -> None:
    metrics = json.loads((MODELS_DIR / "training_metrics.json").read_text(encoding="utf-8"))
    hb = metrics["heldout_benchmark"]
    assert hb["Parses & Matches Schema (not execution accuracy)"] == 0.9133
    assert hb["Basic Parses & Matches Schema (not execution accuracy)"] == 0.949
    assert "Parses & Matches Schema (not execution accuracy)" in metrics["metric_definitions"]
    assert "Basic Parses & Matches Schema (not execution accuracy)" in metrics["metric_definitions"]

    floor = metrics["classification_majority_class_floor"]
    assert floor["raw_dialect_accuracy_majority_floor"] == 0.2
    assert floor["raw_issue_f1_majority_floor"] == 0.0
    assert floor["validity_accuracy_majority_floor"] == 0.5

    exec_bench = metrics["execution_benchmark"]
    ds_names = {d["dataset"] for d in exec_bench["datasets"]}
    assert ds_names == {"birdsql/bird_mini_dev", "KaggleDBQA"}
    assert "spider-context-validation" in exec_bench["spider_dev_excluded_reason"]

    assert metrics["heldout_comparison"]["retrained_parses_matches_schema"] == 0.9133
    assert metrics["v1_to_v2_comparison"]["v2_parses_matches_schema"] == 0.9133
    assert metrics["v1_to_v2_comparison"]["v2_basic_parses_matches_schema"] == 0.949
    for stage in metrics["stage_progression"]:
        assert "Parses & Matches Schema (not execution accuracy)" in stage
        assert "Basic Parses & Matches Schema (not execution accuracy)" in stage
