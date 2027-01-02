"""Unit tests for Phase 2 / Prompt 13: 12.6M / 1024-ctx / 4096-vocab capacity bump experiment."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from micro_llm.config import MicroSQLConfig
from micro_llm.constrained_decoding import SQLConstrainedDecoder
from micro_llm.inference import MicroSQLInferenceEngine


def test_capacity_12m_config_specs() -> None:
    pytest.importorskip("torch")
    from micro_llm.model_torch import MicroSQLTransformerTorch
    from micro_llm.train_capacity12m import make_capacity_12m_config

    cfg = make_capacity_12m_config()
    assert cfg.vocab_size == 4096
    assert cfg.max_seq_len == 1024
    assert cfg.has_validity_head is True
    model = MicroSQLTransformerTorch(cfg)
    actual = sum(p.numel() for p in model.parameters())
    assert actual == cfg.estimated_param_count()
    assert 12_000_000 <= actual <= 16_000_000
    assert actual < 25 * 1024 * 1024  # INT8 < 25 MB


def test_capacity_12m_tiny_end_to_end_export_and_numpy_constrained(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from micro_llm.train_capacity12m import train_capacity_12m

    real_j = tmp_path / "real.jsonl"
    real_j.write_text(
        json.dumps(
            {
                "source": "bird_train",
                "dialect": "sqlite",
                "question": "Count items in category TECH",
                "gold_sql": "SELECT COUNT(*) FROM items WHERE category = 'TECH'",
                "schema_tables": {"items": ["item_id", "category", "price"]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pairs_j = tmp_path / "pairs.jsonl"
    pairs_j.write_text(
        json.dumps(
            {
                "dialect": "sqlite",
                "question": "Count items in category TECH",
                "chosen_sql": "SELECT COUNT(*) FROM items WHERE category = 'TECH'",
                "rejected_sql": "SELECT COUNT(*) FROM items WHERE category = 'HOME'",
                "rejected_label": "plausible_exec_wrong",
                "schema_tables": {"items": ["item_id", "category", "price"]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    tiny_cfg = MicroSQLConfig(
        model_name="tiny-cap-1024",
        vocab_size=256,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=1024,
        has_validity_head=True,
    )
    out_dir = tmp_path / "exp_tiny"
    metrics = train_capacity_12m(
        output_dir=out_dir,
        real_jsonl_path=real_j,
        synthetic_jsonl_path=tmp_path / "none.jsonl",
        rft_paths=[],
        pairs_jsonl_path=pairs_j,
        cache_dir=tmp_path / "no_cache",
        vocab_size=256,
        max_seq_len=1024,
        epochs_sft=1,
        epochs_dpo=1,
        batch_size_sft=1,
        batch_size_dpo=1,
        anchor_samples=0,
        export_gguf_flag=False,
        cfg_override=tiny_cfg,
    )
    assert metrics["under_25mb_int8"] is True
    assert metrics["numpy_smoke"]["ok"] is True
    assert (out_dir / "micro_sql_llm.npz").is_file()

    # Pure-NumPy inference + constrained decoder works with `<|extra_*|>` masked out
    eng = MicroSQLInferenceEngine.load(out_dir)
    dec = SQLConstrainedDecoder(eng.tokenizer, dialect="sqlite", schema_tables={"items": ["item_id", "category", "price"]})
    gen = eng.generate(
        eng.tokenizer.format_prompt("generate", "sqlite", "Count items", schema_hint="items(item_id,category,price)"),
        max_new_tokens=16,
        temperature=0.0,
        constrained_decoder=dec,
    )
    assert gen["constrained_decoding"] is True
    assert "<|extra_" not in gen["text"]


def test_capacity_12m_device_grad_accum_hf_stream_and_resume(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from micro_llm.train_capacity12m import select_device, train_capacity_12m

    assert select_device("cpu").type == "cpu"
    assert select_device("auto").type in ("cuda", "mps", "cpu")

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "train.jsonl").write_text(
        json.dumps(
            {
                "dialect": "sqlite",
                "prompt": "Show all orders",
                "sql": "SELECT order_id FROM orders",
                "schema_tables": {"orders": ["order_id", "status"]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    real_j = tmp_path / "real.jsonl"
    real_j.write_text(
        json.dumps(
            {
                "source": "bird_train",
                "dialect": "sqlite",
                "question": "Count items in category TECH",
                "gold_sql": "SELECT COUNT(*) FROM items WHERE category = 'TECH'",
                "schema_tables": {"items": ["item_id", "category", "price"]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    tiny_cfg = MicroSQLConfig(
        model_name="tiny-cap-resume",
        vocab_size=256,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=1024,
        has_validity_head=True,
    )
    out_dir = tmp_path / "exp_resume"
    sft_dir = tmp_path / "exp_resume_sft"

    # Run epoch 1
    m1 = train_capacity_12m(
        output_dir=out_dir,
        save_sft_dir=sft_dir,
        real_jsonl_path=real_j,
        synthetic_jsonl_path=tmp_path / "none.jsonl",
        rft_paths=[],
        pairs_jsonl_path=tmp_path / "no_pairs.jsonl",
        cache_dir=cache_dir,
        vocab_size=256,
        max_seq_len=1024,
        epochs_sft=1,
        epochs_dpo=0,
        batch_size_sft=1,
        grad_accum=2,
        hf_train_samples=1,
        anchor_samples=0,
        device_name="cpu",
        amp="none",
        export_gguf_flag=False,
        cfg_override=tiny_cfg,
    )
    assert m1["sft_mix_counts"]["hf_train_pretrain"] == 1
    assert (out_dir / "checkpoint_latest.pt").is_file()
    assert (sft_dir / "micro_sql_llm.npz").is_file()
    assert len(m1["sft_history"]) == 1

    # Resume to epoch 2
    m2 = train_capacity_12m(
        output_dir=out_dir,
        real_jsonl_path=real_j,
        synthetic_jsonl_path=tmp_path / "none.jsonl",
        rft_paths=[],
        pairs_jsonl_path=tmp_path / "no_pairs.jsonl",
        cache_dir=cache_dir,
        vocab_size=256,
        max_seq_len=1024,
        epochs_sft=2,
        epochs_dpo=0,
        batch_size_sft=1,
        grad_accum=2,
        hf_train_samples=1,
        anchor_samples=0,
        device_name="cpu",
        amp="none",
        resume=True,
        export_gguf_flag=False,
        cfg_override=tiny_cfg,
    )
    assert [r["epoch"] for r in m2["sft_history"]] == [1, 2]

