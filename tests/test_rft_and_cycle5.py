"""Unit tests for Phase 2 / Prompt 10: rejection sampling, preference pairs, DPO loss & Cycle 5 SFT/DPO."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from data_gen.rejection_sample import (
    evaluate_candidate_against_gold,
    is_sql_schema_grounded,
    select_rft_and_pairs,
)
from micro_llm.config import MicroSQLConfig
from micro_llm.inference import MicroSQLInferenceEngine
from micro_llm.tokenizer import MicroSQLTokenizer

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def test_is_sql_schema_grounded() -> None:
    schema_tables = {
        "cards": ["id", "name", "duelDeck", "borderColor"],
        "sets": ["id", "code", "block"],
    }
    hint = "cards(id,name,duelDeck);sets(id,code)"
    assert is_sql_schema_grounded("SELECT id FROM cards WHERE duelDeck = 'a'", schema_tables, hint)
    assert is_sql_schema_grounded("SELECT c.name FROM cards c JOIN sets s ON c.id = s.id", schema_tables, hint)
    # Column present in full schema but truncated out of hint -> rejected
    assert not is_sql_schema_grounded("SELECT id FROM cards WHERE borderColor = 'white'", schema_tables, hint)
    # Table present in full schema but missing from hint -> rejected
    schema_with_extra = {**schema_tables, "rulings": ["id", "text"]}
    assert not is_sql_schema_grounded("SELECT id FROM rulings", schema_with_extra, hint)


def test_rejection_sampling_labels_correct_plausible_wrong_and_caps_rft(tmp_path: Path) -> None:
    db_path = tmp_path / "toy.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE orders (order_id INTEGER PRIMARY KEY, status TEXT, amount REAL);
        INSERT INTO orders VALUES (1, 'DONE', 100.0), (2, 'DONE', 250.0), (3, 'OPEN', 50.0);
        """
    )
    conn.commit()
    conn.close()

    gold_sql = "SELECT order_id, amount FROM orders WHERE status = 'DONE' ORDER BY amount DESC"
    raw_cands = [
        ("SELECT order_id, amount FROM orders WHERE status = 'DONE' ORDER BY amount DESC", "c1_exact"),
        ("select  order_id, amount from orders where status='DONE' order by amount desc;", "c2_dup"),
        ("SELECT o.order_id, o.amount FROM orders o WHERE o.status = 'DONE' ORDER BY o.amount DESC", "c3_diverse"),
        ("SELECT order_id, amount FROM orders WHERE status = 'OPEN'", "c4_exec_wrong"),
        ("SELECT order_id FROM orders WHERE", "c5_syntax_invalid"),
    ]
    outcomes = [
        evaluate_candidate_against_gold(sql, gold_sql, "sqlite", orig, db_path=db_path)
        for sql, orig in raw_cands
    ]
    by_orig = {o.origin: o for o in outcomes}
    assert by_orig["c1_exact"].label == "correct"
    assert by_orig["c2_dup"].label == "correct"
    assert by_orig["c3_diverse"].label == "correct"
    assert by_orig["c4_exec_wrong"].label == "plausible_exec_wrong"
    assert by_orig["c5_syntax_invalid"].label == "invalid"

    rft, pairs = select_rft_and_pairs(outcomes, gold_sql, max_rft_per_question=2, max_pairs_per_question=2)
    # Deduplicated: c1 and c3 kept (c2 dropped as duplicate of c1)
    assert len(rft) == 2
    assert {r.origin for r in rft} == {"c1_exact", "c3_diverse"}

    # Only plausible-wrong pairs kept (syntax-invalid excluded)
    assert len(pairs) == 1
    chosen, rejected, chosen_src, rej_lbl = pairs[0]
    assert "DONE" in chosen
    assert "OPEN" in rejected
    assert rej_lbl == "plausible_exec_wrong"
    assert chosen_src in ("c1_exact", "c3_diverse")


def test_dpo_loss_prefers_chosen_and_updates_weights() -> None:
    torch = pytest.importorskip("torch")
    from micro_llm.model_torch import MicroSQLTransformerTorch
    from micro_llm.train_cycle5 import compute_dpo_loss, compute_sequence_logprobs

    torch.manual_seed(0)
    cfg = MicroSQLConfig(
        model_name="tiny-dpo",
        vocab_size=64,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=32,
        has_validity_head=True,
    )
    policy = MicroSQLTransformerTorch(cfg)
    ref = MicroSQLTransformerTorch(cfg)
    ref.load_state_dict(policy.state_dict())
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False

    chosen = torch.tensor([[1, 5, 6, 7, 10, 11, 2, 0]], dtype=torch.long)
    rejected = torch.tensor([[1, 5, 6, 7, 12, 13, 2, 0]], dtype=torch.long)
    pl = torch.tensor([4], dtype=torch.long)

    opt = torch.optim.AdamW(policy.parameters(), lr=1e-2)
    _, s0 = compute_dpo_loss(
        policy, ref, chosen, pl, rejected, pl, pad_id=0, beta=1.0, sft_weight=1.0, length_normalize=True
    )
    for _ in range(6):
        loss, s_last = compute_dpo_loss(
            policy, ref, chosen, pl, rejected, pl, pad_id=0, beta=1.0, sft_weight=1.0, length_normalize=True
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    assert s_last["loss"] < s0["loss"]
    assert s_last["margin"] > s0["margin"]
    with torch.no_grad():
        lp_c, _ = compute_sequence_logprobs(policy, chosen, pl, pad_id=0)
        lp_r, _ = compute_sequence_logprobs(policy, rejected, pl, pad_id=0)
    assert float((lp_c - lp_r).item()) > 0.0


def test_cycle5_sft_prompt_parity_and_tiny_export(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from micro_llm.train_cycle5 import build_cycle5_sft_samples, train_cycle5

    tok = MicroSQLTokenizer.load(MODELS_DIR / "tokenizer.json")
    real_j = tmp_path / "real.jsonl"
    real_j.write_text(
        json.dumps(
            {
                "question": "Count items in category TECH",
                "gold_sql": "SELECT COUNT(*) FROM items WHERE category = 'TECH'",
                "dialect": "sqlite",
                "schema_tables": {"items": ["item_id", "category", "price"], "unrelated": ["x", "y"]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pairs_j = tmp_path / "pairs.jsonl"
    pairs_j.write_text(
        json.dumps(
            {
                "question": "Count items in category TECH",
                "chosen_sql": "SELECT COUNT(*) FROM items WHERE category = 'TECH'",
                "rejected_sql": "SELECT COUNT(*) FROM items WHERE category = 'HOME'",
                "dialect": "sqlite",
                "schema_tables": {"items": ["item_id", "category", "price"]},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    samples, counts = build_cycle5_sft_samples(
        tok,
        real_jsonl_path=real_j,
        synthetic_jsonl_path=tmp_path / "none.jsonl",
        rft_jsonl_path=tmp_path / "none2.jsonl",
        max_seq_len=256,
        max_synthetic=0,
        anchor_samples=0,
    )
    assert counts["real_train"] == 1
    assert len(samples) == 1
    ids = tok.encode(samples[0].prompt_text + " " + samples[0].target_text, add_bos=True, add_eos=True)
    assert len(ids) <= 256

    out_dir = tmp_path / "tiny_c5"
    sft_dir = tmp_path / "tiny_c5_sft"
    metrics = train_cycle5(
        base_model_dir=MODELS_DIR,
        output_dir=out_dir,
        save_sft_dir=sft_dir,
        real_jsonl_path=real_j,
        synthetic_jsonl_path=tmp_path / "none.jsonl",
        rft_jsonl_path=tmp_path / "none2.jsonl",
        pairs_jsonl_path=pairs_j,
        cache_dir=tmp_path / "no_cache",
        epochs_sft=1,
        epochs_dpo=1,
        batch_size_sft=1,
        batch_size_dpo=1,
        anchor_samples=0,
        export_gguf_flag=False,
    )
    assert (sft_dir / "micro_sql_llm.npz").is_file()
    assert (out_dir / "micro_sql_llm.npz").is_file()
    assert metrics["preference_pairs_used"] == 1
    assert len(metrics["dpo_history"]) == 1
    sft_eng = MicroSQLInferenceEngine.load(sft_dir)
    assert sft_eng.cfg.model_name == "MicroSQL-LM-4.0M-INT8-c5-sft"
    eng = MicroSQLInferenceEngine.load(out_dir)
    assert eng.cfg.model_name == "MicroSQL-LM-4.0M-INT8-c5"
