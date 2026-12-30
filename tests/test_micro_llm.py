"""Tests for the Ultra-Compact Micro-SQL-LLM: tokenizer, quantized model footprint, KV-cache parity, neural heads, and service."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from micro_llm.inference import MicroSQLInferenceEngine
from micro_llm.service import MicroSQLLLMService, _compact_schema_hint
from micro_llm.tokenizer import MicroSQLTokenizer


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_quantized_model_footprint_and_cpu_budget() -> None:
    npz_path = MODELS_DIR / "micro_sql_llm.npz"
    assert npz_path.exists(), "Trained quantized checkpoint models/micro_sql_llm.npz must exist."
    disk_bytes = npz_path.stat().st_size
    assert disk_bytes <= 6 * 1024 * 1024, f"Expected <= 6 MB CPU-runnable INT8 checkpoint, got {disk_bytes} bytes."

    engine = MicroSQLInferenceEngine.load(MODELS_DIR)
    info = engine.model_info()
    assert info["parameters"] <= 5_000_000
    assert info["vocab_size"] >= 2560
    assert info["compression_ratio"] >= 3.5
    assert "Pure NumPy" in info["inference_runtime"]
    assert info["training_metrics"]["fp32_vs_int8_cosine_similarity"] >= 0.998
    assert info["training_metrics"]["fp32_vs_int8_top1_match"] is True
    assert "torch" not in sys.modules


def test_tokenizer_lossless_sql_roundtrip() -> None:
    tok = MicroSQLTokenizer.load(MODELS_DIR / "tokenizer.json")
    samples = [
        "SELECT /*+ INDEX(o idx_dt) */ o.order_id, NVL(o.total_amount, 0) FROM orders o, customers c WHERE o.customer_id = c.customer_id(+)",
        "LOCKING ROW FOR ACCESS\nSELECT TOP 10 order_id, total_amount FROM orders QUALIFY ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) = 1",
        "SELECT TOP (5) [o].[order_id], ISNULL([o].[total_amount], 0) FROM [dbo].[orders] [o] WITH (NOLOCK)",
        "SELECT `customer_id`, IFNULL(`balance`, 0) FROM `accounts` LIMIT 25;",
    ]
    for s in samples:
        ids = tok.encode(s, add_bos=False, add_eos=False)
        assert tok.unk_id not in ids, f"Unexpected UNK token in ASCII SQL: {s}"
        decoded = tok.decode(ids, skip_special_tokens=True)
        assert decoded == s

    # Special control tokens must NEVER be split or eaten by adjacent punctuation like ')<|in|>' or ')<|out|>'
    in_id = tok.token_to_id["<|in|>"]
    out_id = tok.token_to_id["<|out|>"]
    for prompt in (
        tok.format_prompt("generate", "teradata", "top 5 orders", schema_hint="orders(order_id,total_amount)"),
        tok.format_prompt("understand", "mssql", "SELECT TOP (5) [o].[order_id] FROM [dbo].[orders] [o] WITH (NOLOCK)"),
        tok.format_prompt("review", "oracle", "SELECT order_id FROM orders "),
    ):
        ids = tok.encode(prompt, add_bos=True)
        assert in_id in ids, f"<|in|> corrupted in prompt: {prompt}"
        assert out_id in ids, f"<|out|> corrupted in prompt: {prompt}"
        assert ids[-1] == out_id


def test_kv_cache_matches_full_forward_pass() -> None:
    """Verify incremental KV-cached decoding matches full uncached forward pass numerically."""
    engine = MicroSQLInferenceEngine.load(MODELS_DIR)
    prompt = engine.tokenizer.format_prompt("generate", "teradata", "latest orders per customer_id by order_date")
    ids = engine.tokenizer.encode(prompt, add_bos=True)

    # Full uncached forward pass
    _, full_logits, _ = engine._forward_step(ids, kv_cache=None, start_pos=0)

    # Split into prefill + 3 single-token incremental KV-cache steps
    split = len(ids) - 3
    _, pre_logits, cache = engine._forward_step(ids[:split], kv_cache=None, start_pos=0)
    assert np.allclose(pre_logits, full_logits[:split], atol=1e-4)

    for offset in range(3):
        pos = split + offset
        _, step_logits, cache = engine._forward_step([ids[pos]], kv_cache=cache, start_pos=pos)
        assert np.allclose(step_logits[0], full_logits[pos], atol=1e-4)


def test_neural_dialect_and_issue_classification() -> None:
    engine = MicroSQLInferenceEngine.load(MODELS_DIR)

    # Oracle query with ROWNUM + ORDER BY + SELECT *
    ora_prompt = engine.tokenizer.format_prompt(
        "review", "oracle", "SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC"
    )
    ora_res = engine.analyze_sequence(ora_prompt)
    assert ora_res["predicted_dialect"] == "oracle"
    assert ora_res["dialect_probabilities"]["oracle"] > 0.7
    assert ora_res["issue_probabilities"]["select_star"] > 0.5
    assert ora_res["issue_probabilities"]["oracle_rownum_order"] > 0.5

    # Teradata query with QUALIFY + LOCKING
    td_prompt = engine.tokenizer.format_prompt(
        "understand",
        "teradata",
        "LOCKING ROW FOR ACCESS SELECT order_id, customer_id FROM orders QUALIFY ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) = 1",
    )
    td_res = engine.analyze_sequence(td_prompt)
    assert td_res["predicted_dialect"] == "teradata"
    assert td_res["dialect_probabilities"]["teradata"] > 0.7

    # MSSQL query with WITH (NOLOCK)
    ms_prompt = engine.tokenizer.format_prompt(
        "review", "mssql", "SELECT * FROM [dbo].[orders] WITH (NOLOCK) WHERE region LIKE '%EMEA%'"
    )
    ms_res = engine.analyze_sequence(ms_prompt)
    assert ms_res["predicted_dialect"] == "mssql"
    assert ms_res["issue_probabilities"]["mssql_nolock"] > 0.5
    assert ms_res["issue_probabilities"]["leading_wildcard"] > 0.5


def test_llm_service_full_capabilities() -> None:
    svc = MicroSQLLLMService(model_dir=MODELS_DIR)

    # 1. Understand
    und = svc.understand(
        "LOCKING ROW FOR ACCESS SELECT order_id, total_amount FROM orders QUALIFY ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) = 1",
        dialect="teradata",
    )
    assert und["dialect"] == "teradata"
    assert und["statement_type"] == "SELECT"
    assert "QUALIFY" in und["summary"]
    assert und["neural_telemetry"]["latency_ms"] >= 0

    # 2. Review
    rev = svc.review(
        "SELECT * FROM orders WHERE YEAR(order_date) = 2025 AND ROWNUM <= 5 ORDER BY total_amount DESC",
        dialect="oracle",
    )
    rule_ids = {f["rule_id"] for f in rev["findings"]}
    assert "ORA001" in rule_ids
    assert "PERF001" in rule_ids
    assert "PERF002" in rule_ids
    assert rev["quality_score"] < 65

    # 3. Optimize
    opt = svc.optimize(
        "SELECT * FROM orders WHERE YEAR(order_date) = 2025 AND ROWNUM <= 5 ORDER BY total_amount DESC",
        dialect="oracle",
        schema_tables={"orders": ["order_id", "customer_id", "order_date", "total_amount"]},
    )
    assert opt["changed"] is True
    assert "FETCH FIRST 5 ROWS ONLY" in opt["optimized_sql"].upper()
    assert "DATE '2025-01-01'" in opt["optimized_sql"].upper()
    assert "SELECT *" not in opt["optimized_sql"].upper()
    assert opt["after_score"] > opt["before_score"]

    # 4. Generate across Oracle, Teradata, MSSQL, MySQL
    for d, marker in [
        ("oracle", "FETCH FIRST 5 ROWS ONLY"),
        ("teradata", "TOP 5"),
        ("mssql", "TOP (5)"),
        ("mysql", "LIMIT 5"),
    ]:
        gen = svc.generate("top 5 orders in 2025 by total_amount", dialect=d)
        assert gen["validation"]["valid"] is True
        assert marker in gen["sql"].upper(), f"Expected {marker} in {d} SQL:\n{gen['sql']}"

    # 5. Translate Oracle -> Teradata
    tr = svc.translate(
        "SELECT order_id, NVL(total_amount, 0) FROM orders WHERE order_date >= DATE '2025-01-01' FETCH FIRST 10 ROWS ONLY",
        source_dialect="oracle",
        target_dialect="teradata",
    )
    assert tr["validation"]["valid"] is True
    assert "TOP 10" in tr["translated_sql"].upper()
    assert "COALESCE(" in tr["translated_sql"].upper()


def test_empty_and_boundary_inputs() -> None:
    engine = MicroSQLInferenceEngine.load(MODELS_DIR)
    # Empty string does not crash inference
    res = engine.analyze_sequence("")
    assert res["token_count"] >= 1
    assert sum(res["dialect_probabilities"].values()) == pytest.approx(1.0, abs=0.01)

    # Very long input beyond max_seq_len truncates cleanly without crashing
    long_sql = "SELECT " + ", ".join(f"col_{i}" for i in range(400)) + " FROM orders"
    res_long = engine.analyze_sequence(long_sql)
    assert res_long["token_count"] <= engine.cfg.max_seq_len

    # Long prompt generation preserves trailing <|out|> control token when truncating
    long_prompt = engine.tokenizer.format_prompt("optimize", "mssql", long_sql)
    gen_long = engine.generate(long_prompt, max_new_tokens=16, temperature=0.0)
    assert gen_long["prompt_tokens"] <= engine.cfg.max_seq_len - 8
    assert isinstance(gen_long["text"], str)


def test_raw_sql_tag_free_dialect_and_issue_classification() -> None:
    """Verify tag-free raw SQL dialect & issue classification (no <|dialect:...|> shortcut)."""
    engine = MicroSQLInferenceEngine.load(MODELS_DIR)

    # Exact MySQL probe that previously failed (predicted mssql with mysql=0.0001)
    mysql_res = engine.analyze_sequence("SELECT order_id, IFNULL(discount, 0) FROM orders LIMIT 5")
    assert mysql_res["predicted_dialect"] == "mysql"
    assert mysql_res["dialect_probabilities"]["mysql"] > 0.7

    # Standard MySQL JOIN + GROUP BY + LIMIT (without IFNULL or backticks)
    mysql_join = engine.analyze_sequence(
        "SELECT c.customer_name, COUNT(*) FROM customers c JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.customer_name LIMIT 10"
    )
    assert mysql_join["predicted_dialect"] == "mysql"
    assert mysql_join["dialect_probabilities"]["mysql"] > 0.5

    # Oracle raw SQL with ROWNUM + YEAR() non-sargable + SELECT *
    ora_res = engine.analyze_sequence(
        "SELECT * FROM orders WHERE YEAR(order_date) = 2025 AND ROWNUM <= 5 ORDER BY total_amount DESC"
    )
    assert ora_res["predicted_dialect"] == "oracle"
    assert ora_res["dialect_probabilities"]["oracle"] > 0.7
    assert ora_res["issue_probabilities"]["select_star"] > 0.5
    assert ora_res["issue_probabilities"]["non_sargable"] > 0.5
    assert ora_res["issue_probabilities"]["oracle_rownum_order"] > 0.5

    # Oracle combined NVL + ROWNUM + ORDER BY (without SELECT *) and legacy (+) outer join
    ora_nvl_rn = engine.analyze_sequence(
        "SELECT order_id, NVL(total_amount, 0) FROM orders WHERE ROWNUM <= 5 ORDER BY total_amount DESC"
    )
    assert ora_nvl_rn["predicted_dialect"] == "oracle"
    assert ora_nvl_rn["issue_probabilities"]["oracle_rownum_order"] > 0.5

    ora_plus = engine.analyze_sequence(
        "SELECT o.order_id, c.customer_name FROM orders o, customers c WHERE o.customer_id = c.customer_id(+)"
    )
    assert ora_plus["predicted_dialect"] == "oracle"
    assert ora_plus["issue_probabilities"]["oracle_outer_plus"] > 0.5

    # Teradata raw SQL with LOCKING + QUALIFY
    td_res = engine.analyze_sequence(
        "LOCKING ROW FOR ACCESS SELECT order_id, total_amount FROM orders QUALIFY ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) = 1"
    )
    assert td_res["predicted_dialect"] == "teradata"
    assert td_res["dialect_probabilities"]["teradata"] > 0.7

    # MSSQL raw SQL with WITH (NOLOCK) + non-sargable YEAR()
    ms_res = engine.analyze_sequence(
        "SELECT TOP (10) order_id, total_amount FROM [dbo].[orders] WITH (NOLOCK) WHERE YEAR(order_date) = 2025 ORDER BY total_amount DESC"
    )
    assert ms_res["predicted_dialect"] == "mssql"
    assert ms_res["dialect_probabilities"]["mssql"] > 0.7
    assert ms_res["issue_probabilities"]["mssql_nolock"] > 0.5
    assert ms_res["issue_probabilities"]["non_sargable"] > 0.5


def test_neural_understand_review_and_schemaless_optimize_coherence() -> None:
    """Verify neural completions for understand, review, and schemaless optimize are coherent and task-accurate."""
    svc = MicroSQLLLMService(model_dir=MODELS_DIR)

    # Understand should produce a coherent English summary referencing the table/clause, not garbled SQL soup
    und = svc.understand(
        "SELECT order_id, total_amount FROM orders WHERE status = 'COMPLETED'",
        dialect="oracle",
    )
    exp = und["neural_explanation"]
    assert len(exp) >= 15
    assert "orders" in exp.lower()
    assert not exp.upper().startswith("SELECT ")

    # MSSQL bracketed JOIN ending in WITH (NOLOCK) must NOT degenerate into bracket repetition
    und_ms = svc.understand(
        "SELECT TOP (5) [o].[order_id], [c].[customer_name] FROM [dbo].[orders] [o] INNER JOIN [dbo].[customers] [c] ON [o].[customer_id] = [c].[customer_id] WITH (NOLOCK)",
        dialect="mssql",
    )
    exp_ms = und_ms["neural_explanation"]
    assert "orders" in exp_ms.lower()
    assert "]]]" not in exp_ms

    # Oracle CTE query must produce a coherent summary
    und_cte = svc.understand(
        "WITH top_orders AS (SELECT customer_id, SUM(total_amount) AS rev FROM orders GROUP BY customer_id) SELECT * FROM top_orders FETCH FIRST 5 ROWS ONLY",
        dialect="oracle",
    )
    assert "orders" in und_cte["neural_explanation"].lower()
    assert "IFNULL" not in und_cte["neural_explanation"]

    # Optimize WITHOUT schema_tables must still emit valid SQL (never a review sentence like 'HIGH oracle: ...')
    opt_no_schema = svc.optimize(
        "SELECT * FROM orders WHERE YEAR(order_date) = 2025 AND ROWNUM <= 5 ORDER BY total_amount DESC",
        dialect="oracle",
        schema_tables=None,
    )
    cand = opt_no_schema["neural_candidate_sql"].strip()
    assert opt_no_schema["neural_candidate_valid"] is True
    assert cand.upper().startswith(("SELECT", "WITH", "LOCKING")), f"Expected SQL candidate, got: {cand!r}"
    assert not cand.upper().startswith(("HIGH ", "MEDIUM ", "CRITICAL ", "CLEAN "))
    assert "FETCH FIRST" in cand.upper() and "ROWS ONLY" in cand.upper()
    assert "DATE '2025-01-01'" in cand.upper()
    assert "FETCH FIRST 5 ROWS ONLY" in opt_no_schema["optimized_sql"].upper()

    # Review should produce a coherent severity-prefixed review summary
    rev = svc.review(
        "SELECT * FROM orders WHERE YEAR(order_date) = 2025 AND ROWNUM <= 5 ORDER BY total_amount DESC",
        dialect="oracle",
    )
    assert rev["neural_review_summary"].upper().startswith(("HIGH ", "MEDIUM ", "CRITICAL ", "CLEAN "))


def test_generate_grounding_regression_limit_status_and_order_by(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: 'top 5 completed orders in 2025 by total_amount' must never accept TOP 10 via '5' in '2025'."""
    svc = MicroSQLLLMService(model_dir=MODELS_DIR)

    # 1. Live end-to-end probe with the real trained model
    live = svc.generate("top 5 completed orders in 2025 by total_amount", dialect="teradata")
    assert live["validation"]["valid"] is True
    assert "TOP 5" in live["sql"].upper()
    assert "TOP 10" not in live["sql"].upper()
    assert "COMPLETED" in live["sql"].upper()
    assert "TOTAL_AMOUNT" in live["sql"].upper()

    # 2. Explicit adversarial neural drafts verifying grounding gate rejects subtle mismatches
    def _fake_gen(sql_text: str):
        def _inner(*_args, **_kwargs):
            return {
                "text": sql_text,
                "generated_tokens": 20,
                "prompt_tokens": 20,
                "latency_ms": 1.0,
                "dialect_probabilities": {"teradata": 0.99},
                "issue_probabilities": {},
            }
        return _inner

    # Wrong limit (TOP 10 when prompt asks top 5, even though '2025-01-01' contains digit '5')
    monkeypatch.setattr(
        svc.engine,
        "generate",
        _fake_gen(
            "LOCKING ROW FOR ACCESS SELECT TOP 10 order_id, customer_id, order_date, status "
            "FROM orders WHERE order_date >= DATE '2025-01-01' AND order_date < DATE '2026-01-01' "
            "AND status = 'COMPLETED' ORDER BY total_amount DESC"
        ),
    )
    r_bad_lim = svc.generate("top 5 completed orders in 2025 by total_amount", dialect="teradata")
    assert r_bad_lim["used_neural_direct"] is False
    assert "TOP 5" in r_bad_lim["sql"].upper()
    assert "TOP 10" not in r_bad_lim["sql"].upper()

    # Missing requested status filter ('COMPLETED' dropped)
    monkeypatch.setattr(
        svc.engine,
        "generate",
        _fake_gen(
            "LOCKING ROW FOR ACCESS SELECT TOP 5 order_id, customer_id, order_date, status "
            "FROM orders WHERE order_date >= DATE '2025-01-01' AND order_date < DATE '2026-01-01' "
            "ORDER BY total_amount DESC"
        ),
    )
    r_missing_status = svc.generate("top 5 completed orders in 2025 by total_amount", dialect="teradata")
    assert r_missing_status["used_neural_direct"] is False
    assert "'COMPLETED'" in r_missing_status["sql"].upper()

    # Wrong ORDER BY column (order_date instead of requested total_amount)
    monkeypatch.setattr(
        svc.engine,
        "generate",
        _fake_gen(
            "LOCKING ROW FOR ACCESS SELECT TOP 5 order_id, customer_id, order_date, status "
            "FROM orders WHERE order_date >= DATE '2025-01-01' AND order_date < DATE '2026-01-01' "
            "AND status = 'COMPLETED' ORDER BY order_date DESC"
        ),
    )
    r_wrong_order = svc.generate("top 5 completed orders in 2025 by total_amount", dialect="teradata")
    assert r_wrong_order["used_neural_direct"] is False
    assert "ORDER BY total_amount" in r_wrong_order["sql"]

    # Wrong sort direction (DESC when prompt explicitly asks ASC) must be rejected
    monkeypatch.setattr(
        svc.engine,
        "generate",
        _fake_gen(
            "SELECT TOP (3) order_id, customer_id, order_date, status "
            "FROM orders WHERE order_date >= '2025-01-01' AND order_date < '2026-01-01' "
            "AND status = 'PENDING' ORDER BY total_amount DESC"
        ),
    )
    r_wrong_dir = svc.generate("top 3 pending orders in 2025 ordered by total_amount asc", dialect="mssql")
    assert r_wrong_dir["used_neural_direct"] is False
    assert "ORDER BY total_amount ASC" in r_wrong_dir["sql"]

    # Wrong numeric comparison operator (< when prompt asks greater than) must be rejected
    monkeypatch.setattr(
        svc.engine,
        "generate",
        _fake_gen(
            "SELECT order_id, customer_id, order_date, total_amount "
            "FROM orders WHERE order_date >= '2024-01-01' AND order_date < '2025-01-01' "
            "AND total_amount < 50000 ORDER BY total_amount DESC LIMIT 5"
        ),
    )
    r_wrong_op = svc.generate("top 5 orders in 2024 with total_amount greater than 50000 by total_amount", dialect="mysql")
    assert r_wrong_op["used_neural_direct"] is False
    assert "total_amount > 50000" in r_wrong_op["sql"]

    # Region filter (EMEA and NA) must be grounded in generated SQL
    r_emea = svc.generate("top 5 completed orders in EMEA in 2025 by total_amount", dialect="oracle")
    assert "REGION = 'EMEA'" in r_emea["sql"].upper()
    r_na = svc.generate("top 5 completed orders in NA in 2025 by total_amount", dialect="teradata")
    assert "REGION = 'NA'" in r_na["sql"].upper()

    # Exact grounded match IS accepted directly
    monkeypatch.setattr(
        svc.engine,
        "generate",
        _fake_gen(
            "LOCKING ROW FOR ACCESS SELECT TOP 5 order_id, customer_id, order_date, status "
            "FROM orders WHERE order_date >= DATE '2025-01-01' AND order_date < DATE '2026-01-01' "
            "AND status = 'COMPLETED' ORDER BY total_amount DESC"
        ),
    )
    r_exact = svc.generate("top 5 completed orders in 2025 by total_amount", dialect="teradata")
    assert r_exact["used_neural_direct"] is True
    assert "TOP 5" in r_exact["sql"].upper()


# ---------------------------------------------------------------------------
# R1: Public Dataset Manifest, Held-Out Benchmark & Neural Validation Tests
# ---------------------------------------------------------------------------


def test_r1_public_dataset_manifest_and_zero_leakage() -> None:
    manifest_path = DATA_DIR / "hf_cache" / "dataset_manifest.json"
    assert manifest_path.exists(), "data/hf_cache/dataset_manifest.json must exist."
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    artifacts = manifest["artifacts"]
    repos = {a["repo_id"] for a in artifacts}
    assert {"gretelai/synthetic_text_to_sql", "b-mc2/sql-create-context"} <= repos
    for art in artifacts:
        assert art["bytes"] > 0
        assert isinstance(art["sha256"], str) and len(art["sha256"]) == 64

    raw_counts = manifest["raw_row_counts"]
    assert raw_counts["gretelai_train"] == 100_000
    assert raw_counts["gretelai_test"] == 5_851
    assert raw_counts["b_mc2_sql_create_context"] == 78_577

    splits = manifest["filtered_split_counts"]
    assert splits["train"] > 0 and splits["val"] > 0 and splits["heldout_test"] > 0

    leakage = manifest["leakage_checks"]
    assert leakage["sql_hash_overlap"] == 0
    assert leakage["schema_fingerprint_overlap"] == 0
    assert leakage["zero_leakage_verified"] is True


def test_r1_heldout_benchmark_meets_spec_thresholds() -> None:
    baseline_path = MODELS_DIR / "baseline_eval.json"
    metrics_path = MODELS_DIR / "training_metrics.json"
    assert baseline_path.exists(), "models/baseline_eval.json must exist."
    assert metrics_path.exists(), "models/training_metrics.json must exist."

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert baseline["validity_head_present"] is False
    assert baseline["validity_accuracy"] is None

    hb = metrics["heldout_benchmark"]
    assert hb["generate_completion_perplexity"] <= 4.5
    assert hb["generate_completion_perplexity"] < baseline["generate_completion_perplexity"]
    assert hb["generate_completion_token_accuracy"] >= 0.65
    assert hb["generate_ast_schema_pass_rate"] >= 0.50
    assert (hb["generate_ast_schema_pass_rate"] - baseline["generate_ast_schema_pass_rate"]) >= 0.25
    assert hb["generate_basic_sql_pass_rate"] >= 0.70
    assert hb["raw_dialect_accuracy"] >= 0.96
    assert hb["raw_issue_f1"] >= 0.93
    assert hb["validity_head_present"] is True
    assert hb["validity_accuracy"] >= 0.92
    assert hb["validity_f1"] >= 0.90
    assert metrics["fp32_vs_int8_cosine_similarity"] >= 0.998
    assert metrics["fp32_vs_int8_top1_match"] is True
    assert hb["avg_analyze_latency_ms"] < 50.0
    assert hb["avg_generate_latency_ms"] < 300.0


def test_r1_pure_numpy_neural_validation_and_schema_hint() -> None:
    svc = MicroSQLLLMService(model_dir=MODELS_DIR)
    assert "torch" not in sys.modules

    raw_ok = svc.engine.analyze_sequence("SELECT order_id, total_amount FROM orders WHERE status = 'COMPLETED' LIMIT 5")
    assert 0.0 <= raw_ok["validity_probability"] <= 1.0
    assert raw_ok["predicted_valid"] is True

    schema = {
        "customers": ["customer_id", "customer_name", "region", "status"],
        "orders": ["order_id", "customer_id", "order_date", "total_amount", "status"],
        "warehouses": ["warehouse_id", "warehouse_code", "region", "country"],
    }

    # Multi-table _compact_schema_hint selects relevant tables and matched columns
    hint = _compact_schema_hint(
        schema,
        context_text="total_amount by customer_name from orders and customers",
        max_tables=2,
    )
    assert "orders(" in hint and "customers(" in hint
    assert "total_amount" in hint and "customer_name" in hint
    assert "warehouses(" not in hint

    cases = [
        ("oracle", "SELECT order_id, total_amount FROM orders WHERE status = 'COMPLETED' FETCH FIRST 5 ROWS ONLY", True),
        ("mssql", "SELECT TOP (5) order_id, total_amount FROM orders WHERE status = 'COMPLETED' ORDER BY total_amount DESC", True),
        ("mysql", "SELECT c.customer_name, SUM(o.total_amount) AS rev FROM customers c INNER JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.customer_name LIMIT 10", True),
        ("mssql", "SELECT COUNT(* FROM orders", False),
        ("oracle", "SELECT order_id FROM orders WHERE status = 'COMPLETED", False),
        ("oracle", "SELECT order_id, total_amount FROM orders LIMIT 5", False),
        ("mssql", "SELECT order_id FROM orders QUALIFY ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC) = 1", False),
        ("oracle", "SELECT order_id, total_amount FROM missing_ledger", False),
        ("oracle", "SELECT order_id, ghost_col FROM orders", False),
        ("mysql", "SELECT order_id FROM orders WHERE customer_id = 1 OR 1=1", False),
    ]
    for dialect, sql, expected_valid in cases:
        v_res = svc.validate(sql, dialect=dialect, schema_tables=schema)
        r_res = svc.review(sql, dialect=dialect, schema_tables=schema)
        assert 0.0 <= v_res["neural_validity_score"] <= 1.0
        assert v_res["neural_predicted_valid"] is expected_valid, f"validate failed for {dialect}: {sql} -> {v_res}"
        assert r_res["neural_predicted_valid"] is expected_valid, f"review failed for {dialect}: {sql} -> {r_res}"


def test_r1_adversarial_sql_and_cross_dialect_conflicts() -> None:
    svc = MicroSQLLLMService(model_dir=MODELS_DIR)
    assert "torch" not in sys.modules

    schema = {"orders": ["order_id", "customer_id", "order_date", "status", "total_amount"]}

    # Adversarial inputs never crash and symbolic validation rejects SQLi / empty inputs
    for bad_sql in (
        "",
        "   \n\t  ",
        "1; DROP TABLE orders; --",
        "SELECT * FROM orders WHERE order_id = 1; DROP TABLE orders; --",
        "SELECT order_id FROM orders WHERE customer_id = '' OR '1'='1'",
    ):
        v = svc.validate(bad_sql, dialect="mssql", schema_tables=schema)
        assert v["valid"] is False
        assert isinstance(svc.review(bad_sql, dialect="mssql", schema_tables=schema)["quality_score"], int)

    # Unicode, emoji, control characters, and >300-token truncation execute safely
    uni = svc.validate("SELECT '🚀🔥', café, '\x00\x07\u200bこんにちは' AS txt FROM orders", dialect="mysql", schema_tables=schema)
    assert uni["valid"] is True
    long_sql = "SELECT " + ", ".join(f"col_{i}" for i in range(350)) + " FROM orders WHERE status = 'COMPLETED'"
    long_a = svc.engine.analyze_sequence(long_sql)
    assert long_a["token_count"] <= svc.engine.cfg.max_seq_len

    # Cross-dialect conflicts rejected by both symbolic validator and neural validity head
    conflicts = [
        ("oracle", "SELECT TOP 5 order_id FROM orders"),
        ("mysql", "SELECT TOP 5 order_id FROM orders"),
        ("oracle", "SELECT order_id FROM orders LIMIT 5"),
        ("mssql", "SELECT order_id FROM orders LIMIT 5"),
        ("teradata", "SELECT order_id FROM orders LIMIT 5"),
        ("mssql", "SELECT order_id FROM orders QUALIFY ROW_NUMBER() OVER (ORDER BY order_id) = 1"),
        ("mysql", "SELECT order_id FROM orders QUALIFY ROW_NUMBER() OVER (ORDER BY order_id) = 1"),
        ("mysql", "SELECT order_id FROM orders WHERE ROWNUM <= 5"),
        ("mssql", "SELECT order_id FROM orders WHERE ROWNUM <= 5"),
        ("teradata", "SELECT order_id FROM orders WHERE ROWNUM <= 5"),
    ]
    for dialect, sql in conflicts:
        res = svc.validate(sql, dialect=dialect, schema_tables=schema)
        assert res["valid"] is False, f"Expected symbolic invalid for {dialect}: {sql}"
        assert res["neural_predicted_valid"] is False, f"Expected neural invalid for {dialect}: {sql} -> {res}"


def test_v2_multidataset_manifest_and_3stage_accuracy_gains() -> None:
    """Verify expanded 6+ public dataset manifest, zero frozen-eval leakage, and v2 gains over 4.0M v1."""
    manifest = json.loads((DATA_DIR / "hf_cache" / "dataset_manifest.json").read_text(encoding="utf-8"))
    repos = {a["repo_id"] for a in manifest["artifacts"]}
    expected_repos = {
        "gretelai/synthetic_text_to_sql",
        "b-mc2/sql-create-context",
        "knowrohit07/know_sql",
        "richardr1126/spider-context-instruct",
        "richardr1126/spider-context-validation",
        "xu3kev/BIRD-SQL-data-train",
        "motherduckdb/duckdb-text2sql-25k",
    }
    assert expected_repos <= repos
    lc = manifest["leakage_checks"]
    assert lc["sql_hash_overlap"] == 0
    assert lc["schema_fingerprint_overlap"] == 0
    assert lc["frozen_eval_sql_hash_overlap"] == 0
    assert lc["frozen_eval_schema_overlap"] == 0
    assert manifest["filtered_split_counts"]["total_filtered_unique"] > 175_000

    v1_path = MODELS_DIR / "baseline_v1_4m_eval.json"
    assert v1_path.exists(), "models/baseline_v1_4m_eval.json must preserve 4.0M v1 snapshot."
    v1_hb = json.loads(v1_path.read_text(encoding="utf-8"))["heldout_benchmark"]
    metrics = json.loads((MODELS_DIR / "training_metrics.json").read_text(encoding="utf-8"))
    v2_hb = metrics["heldout_benchmark"]

    assert len(metrics["stage_progression"]) == 3
    assert metrics["cycles_completed"] >= 4
    assert len(metrics["cycles"]) >= 4
    assert len(metrics["history"]) >= 8

    # Measurable held-out accuracy gains over 4.0M v1 on identical frozen_eval.json
    assert v2_hb["generate_completion_perplexity"] < v1_hb["generate_completion_perplexity"]
    assert v2_hb["generate_completion_perplexity"] <= 1.80
    assert v2_hb["generate_completion_token_accuracy"] > v1_hb["generate_completion_token_accuracy"]
    assert v2_hb["generate_completion_token_accuracy"] >= 0.86
    assert v2_hb["generate_ast_schema_pass_rate"] > v1_hb["generate_ast_schema_pass_rate"]
    assert v2_hb["generate_ast_schema_pass_rate"] >= 0.91
    assert v2_hb["raw_dialect_accuracy"] == 1.0
    assert v2_hb["raw_issue_f1"] == 1.0
    assert v2_hb["validity_accuracy"] > v1_hb["validity_accuracy"]
    assert v2_hb["validity_accuracy"] >= 0.99
    assert v2_hb["validity_f1"] > v1_hb["validity_f1"]
    assert v2_hb["validity_f1"] >= 0.99
