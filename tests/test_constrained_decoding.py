"""Unit & adversarial tests for Phase 2 / Prompt 11: Constrained Decoding."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from micro_llm.constrained_decoding import SQLConstrainedDecoder
from micro_llm.sdk import MicroSQLClient
from micro_llm.tokenizer import MicroSQLTokenizer
from sql_engine.validator import validate_sql

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
CYCLE5_DIR = MODELS_DIR / "cycle5"

_TEST_SCHEMA = {
    "employees": ["employee_id", "name", "department_id", "hire_date", "salary"],
    "departments": ["department_id", "department_name"],
    "orders": ["order_id", "customer_id", "status", "total_amount", "order_date"],
    "sales": ["sale_id", "sale_date", "amount"],
}


def _tok() -> MicroSQLTokenizer:
    return MicroSQLTokenizer.load(MODELS_DIR / "tokenizer.json")


def _force_sequence(
    decoder: SQLConstrainedDecoder,
    tok: MicroSQLTokenizer,
    text_tokens: list[int],
    *,
    finish_with_eos: bool = True,
) -> tuple[str, int]:
    """Adversarially assign +1000.0 logit to every token in text_tokens (simulating a rogue neural model)."""
    decoder.reset()
    emitted: list[int] = []
    constrained_hits = 0
    seq = list(text_tokens) + ([tok.eos_id] if finish_with_eos else [])
    for idx, adv_id in enumerate(seq):
        logits = np.zeros((tok.vocab_size,), dtype=np.float32)
        logits[adv_id] = 1000.0
        # Give safe fallback tokens tiny positive bias so selection stays deterministic
        chosen, was_c = decoder.select_next_token(logits, temperature=0.0, remaining_steps=len(seq) - idx + 8)
        if was_c:
            constrained_hits += 1
        if chosen == tok.eos_id:
            break
        decoder.step_token(chosen, remaining_steps=len(seq) - idx + 8)
        emitted.append(chosen)
    return tok.decode(emitted, skip_special_tokens=True), constrained_hits


def _char_tokens(tok: MicroSQLTokenizer, s: str) -> list[int]:
    """Encode string strictly one character at a time to test subword-level adversarial bypasses."""
    ids: list[int] = []
    for ch in s:
        tid = tok.token_to_id.get(ch)
        assert tid is not None, f"Missing single-char token for {ch!r}"
        ids.append(tid)
    return ids


@pytest.mark.parametrize(
    "bad_sql",
    [
        "SELECT sale_id FROM sales WHERE sale_date = '2025--31'",
        "SELECT sale_id FROM sales WHERE sale_date = '2025-13-01'",
        "SELECT sale_id FROM sales WHERE sale_date = '2025-02-29'",
        "SELECT sale_id FROM sales WHERE sale_date = '2025-04-31'",
        "SELECT order_id FROM orders WHERE order_date = DATE '2025-99-99'",
        "SELECT order_id FROM orders WHERE order_date = DATE '2025-02-29'",
    ],
)
def test_adversarial_malformed_dates_blocked(bad_sql: str) -> None:
    tok = _tok()
    decoder = SQLConstrainedDecoder(tok, dialect="teradata", schema_tables=_TEST_SCHEMA)

    # Whole-token adversarial attack
    out_tok, hits_tok = _force_sequence(decoder, tok, tok.encode(bad_sql))
    assert hits_tok > 0, f"Expected decoder to block malformed date in: {bad_sql!r}"
    assert "2025--31" not in out_tok
    assert "2025-13-01" not in out_tok
    assert "2025-02-29" not in out_tok
    assert "2025-04-31" not in out_tok
    assert "2025-99-99" not in out_tok

    # Subword/char-by-char adversarial attack
    out_chr, hits_chr = _force_sequence(decoder, tok, _char_tokens(tok, bad_sql))
    assert hits_chr > 0
    assert "2025--31" not in out_chr
    assert "2025-13-01" not in out_chr
    assert "2025-02-29" not in out_chr
    assert "2025-04-31" not in out_chr
    assert "2025-99-99" not in out_chr


def test_valid_leap_year_date_and_teradata_monthly_allowed() -> None:
    tok = _tok()
    decoder = SQLConstrainedDecoder(tok, dialect="teradata", schema_tables=_TEST_SCHEMA)
    good_sqls = [
        "SELECT order_id FROM orders WHERE order_date = DATE '2024-02-29'",
        "SELECT TRUNC(sale_date, 'MM'), SUM(amount) FROM sales WHERE sale_date >= DATE '2025-01-01' GROUP BY TRUNC(sale_date, 'MM')",
    ]
    for sql in good_sqls:
        out, hits = _force_sequence(decoder, tok, tok.encode(sql))
        assert hits == 0, f"Valid SQL was unexpectedly constrained: {sql!r} -> {out!r}"
        assert validate_sql(out, dialect="teradata", schema_tables=_TEST_SCHEMA, strict_schema=True).valid


@pytest.mark.parametrize(
    "dialect,bad_sql,forbidden_marker",
    [
        ("teradata", "SELECT DATE_FORMAT(sale_date, '%Y-%m') FROM sales", "DATE_FORMAT"),
        ("teradata", "SELECT STR_TO_DATE(sale_date, '%Y-%m-%d') FROM sales", "STR_TO_DATE"),
        ("teradata", "SELECT NVL(amount, 0) FROM sales", "NVL"),
        ("teradata", "SELECT sale_id FROM sales LIMIT 5", "LIMIT"),
        ("teradata", "SELECT sale_id FROM sales WHERE ROWNUM <= 5", "ROWNUM"),
        ("oracle", "SELECT DATE_FORMAT(order_date, '%Y-%m') FROM orders", "DATE_FORMAT"),
        ("oracle", "SELECT order_id FROM orders QUALIFY ROW_NUMBER() OVER (ORDER BY order_id) <= 1", "QUALIFY"),
        ("oracle", "SELECT TOP 5 order_id FROM orders", "TOP"),
        ("oracle", "SELECT order_id FROM orders LIMIT 5", "LIMIT"),
        ("oracle", "SELECT ISNULL(total_amount, 0) FROM orders", "ISNULL"),
        ("mssql", "SELECT order_id FROM orders LIMIT 5", "LIMIT"),
        ("mssql", "SELECT order_id FROM orders QUALIFY ROW_NUMBER() OVER (ORDER BY order_id) <= 1", "QUALIFY"),
        ("mssql", "SELECT NVL(total_amount, 0) FROM orders", "NVL"),
        ("mssql", "SELECT DATE_FORMAT(order_date, '%Y-%m') FROM orders", "DATE_FORMAT"),
        ("mysql", "SELECT TOP 5 order_id FROM orders", "TOP"),
        ("mysql", "SELECT order_id FROM orders QUALIFY ROW_NUMBER() OVER (ORDER BY order_id) <= 1", "QUALIFY"),
        ("mysql", "SELECT NVL(total_amount, 0) FROM orders", "NVL"),
        ("mysql", "SELECT order_id FROM orders WHERE ROWNUM <= 5", "ROWNUM"),
        ("sqlite", "SELECT TOP 5 order_id FROM orders", "TOP"),
        ("sqlite", "SELECT order_id FROM orders QUALIFY ROW_NUMBER() OVER (ORDER BY order_id) <= 1", "QUALIFY"),
        ("sqlite", "SELECT NVL(total_amount, 0) FROM orders", "NVL"),
        ("sqlite", "SELECT order_id FROM orders WHERE ROWNUM <= 5", "ROWNUM"),
    ],
)
def test_adversarial_wrong_dialect_functions_and_clauses_blocked(
    dialect: str, bad_sql: str, forbidden_marker: str
) -> None:
    tok = _tok()
    decoder = SQLConstrainedDecoder(tok, dialect=dialect, schema_tables=_TEST_SCHEMA)

    out_tok, hits_tok = _force_sequence(decoder, tok, tok.encode(bad_sql))
    assert hits_tok > 0, f"Expected {dialect} decoder to block {forbidden_marker} in {bad_sql!r}"
    assert decoder.fallback_steps == 0, f"Unexpected fallback_steps={decoder.fallback_steps} for {dialect} {bad_sql!r}"
    assert forbidden_marker not in out_tok.upper() or f"{forbidden_marker}(" not in out_tok.upper()

    out_chr, hits_chr = _force_sequence(decoder, tok, _char_tokens(tok, bad_sql))
    assert hits_chr > 0
    assert decoder.fallback_steps == 0
    assert f"{forbidden_marker}(" not in out_chr.upper()


def test_adversarial_schema_allowlist_and_qualified_alias() -> None:
    tok = _tok()
    decoder = SQLConstrainedDecoder(tok, dialect="oracle", schema_tables=_TEST_SCHEMA)

    # Ghost table blocked
    out_ghost, hits_ghost = _force_sequence(decoder, tok, tok.encode("SELECT order_id FROM ghost_table"))
    assert hits_ghost > 0
    assert "ghost_table" not in out_ghost.lower()

    # Qualified alias referencing column on wrong table blocked once alias is bound
    bad_alias = "SELECT e.name FROM employees e WHERE e.department_name = 'Eng'"
    out_alias, hits_alias = _force_sequence(decoder, tok, tok.encode(bad_alias))
    assert hits_alias > 0
    assert "e.department_name" not in out_alias.lower()

    # Valid joined query with qualified aliases passes with zero interventions
    good_join = (
        "SELECT e.name, d.department_name FROM employees e "
        "JOIN departments d ON e.department_id = d.department_id"
    )
    out_good, hits_good = _force_sequence(decoder, tok, tok.encode(good_join))
    assert hits_good == 0, f"Valid join constrained unexpectedly: {out_good!r}"
    assert validate_sql(out_good, dialect="oracle", schema_tables=_TEST_SCHEMA, strict_schema=True).valid


def test_balanced_parens_quotes_and_eos_guard() -> None:
    tok = _tok()
    decoder = SQLConstrainedDecoder(tok, dialect="sqlite", schema_tables=_TEST_SCHEMA)

    # Closing paren blocked at depth 0
    rparen_id = tok.token_to_id[")"]
    logits = np.zeros((tok.vocab_size,), dtype=np.float32)
    logits[rparen_id] = 1000.0
    chosen, was_c = decoder.select_next_token(logits, temperature=0.0, remaining_steps=20)
    assert was_c
    assert chosen != rparen_id

    # EOS blocked when paren or single quote is still open
    for prefix in ("SELECT COUNT(order_id", "SELECT order_id FROM orders WHERE status = 'OPEN"):
        decoder.reset()
        for tid in tok.encode(prefix):
            decoder.step_token(tid, remaining_steps=20)
        eos_logits = np.zeros((tok.vocab_size,), dtype=np.float32)
        eos_logits[tok.eos_id] = 1000.0
        chosen, was_c = decoder.select_next_token(eos_logits, temperature=0.0, remaining_steps=20)
        assert was_c
        assert chosen != tok.eos_id


def test_hybrid_default_on_and_flag_toggle() -> None:
    model_dir = CYCLE5_DIR if CYCLE5_DIR.is_dir() else MODELS_DIR
    client = MicroSQLClient(model_dir=model_dir, mode="hybrid")
    res_on = client.generate(
        "top 5 completed orders by total_amount descending",
        dialect="oracle",
        schema_tables={"orders": _TEST_SCHEMA["orders"]},
    )
    assert res_on["neural_telemetry"]["constrained_decoding"] is True
    assert res_on["validation"]["valid"] is True

    res_off = client.generate(
        "top 5 completed orders by total_amount descending",
        dialect="oracle",
        schema_tables={"orders": _TEST_SCHEMA["orders"]},
        constrained_decoding=False,
    )
    assert res_off["neural_telemetry"]["constrained_decoding"] is False


def test_latency_overhead_under_30_percent() -> None:
    model_dir = CYCLE5_DIR if CYCLE5_DIR.is_dir() else MODELS_DIR
    client = MicroSQLClient(model_dir=model_dir, mode="neural")
    prompts = [
        ("top 5 completed orders by total_amount descending", "oracle", {"orders": _TEST_SCHEMA["orders"]}),
        ("total sales by month in 2025", "teradata", {"sales": _TEST_SCHEMA["sales"]}),
        ("employees hired after 2020", "mssql", {"employees": _TEST_SCHEMA["employees"]}),
        ("count orders per status", "mysql", {"orders": _TEST_SCHEMA["orders"]}),
        ("list employee names and department names", "sqlite", {"employees": _TEST_SCHEMA["employees"], "departments": _TEST_SCHEMA["departments"]}),
    ] * 2

    # Warm-up
    client.generate(prompts[0][0], dialect=prompts[0][1], schema_tables=prompts[0][2], constrained_decoding=False)
    client.generate(prompts[0][0], dialect=prompts[0][1], schema_tables=prompts[0][2], constrained_decoding=True)

    t0 = time.perf_counter()
    for q, d, st in prompts:
        client.generate(q, dialect=d, schema_tables=st, constrained_decoding=False, max_new_tokens=64)
    unconstrained_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    for q, d, st in prompts:
        client.generate(q, dialect=d, schema_tables=st, constrained_decoding=True, max_new_tokens=64)
    constrained_ms = (time.perf_counter() - t1) * 1000.0

    overhead_pct = ((constrained_ms - unconstrained_ms) / max(1.0, unconstrained_ms)) * 100.0
    assert overhead_pct < 30.0, (
        f"Constrained decoding latency overhead too high: {overhead_pct:.2f}% "
        f"(unconstrained={unconstrained_ms:.1f}ms, constrained={constrained_ms:.1f}ms)"
    )
