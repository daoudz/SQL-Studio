"""Capacity Bump Experiment: MicroSQL-LM-12.6M-1024-INT8 (Phase 2 / Prompt 13).

Supports Apple Silicon GPUs (``mps`` with ``bf16`` autocast), NVIDIA GPUs (``cuda`` with
``bf16``/``fp16`` AMP + GradScaler), and CPU fallback. Includes gradient accumulation,
full ``train.jsonl`` Stage 1 pretraining, atomic per-epoch resumable checkpointing
(``--resume``), intermediate post-SFT INT8 export (``--save-sft-dir``), and the
``--preset m5-full`` Chinchilla-optimal config for an Apple M5 Pro (24 GB unified memory).

Keeps the 4.0M / 256 model (``models/``, ``models/cycle5/``) untouched as the embedded tier.

Usage (M5 Pro Mac):
    python -m micro_llm.train_capacity12m --preset m5-full --device mps --amp bf16 \\
        --output-dir models/exp_12m_1024 --save-sft-dir models/exp_12m_1024_sft --resume --no-gguf
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_gen.rejection_sample import is_sql_schema_grounded
from micro_llm.config import DIALECT_LABELS, ISSUE_LABELS, MicroSQLConfig
from micro_llm.dataset import SQLTrainingSample, build_cycle_train_samples, build_validation_samples
from micro_llm.evaluate import evaluate_model
from micro_llm.execution_eval import build_schema_hint_for_question
from micro_llm.export_gguf import export_to_gguf, verify_gguf
from micro_llm.inference import MicroSQLInferenceEngine
from micro_llm.model_torch import MicroSQLTransformerTorch, export_quantized_npz
from micro_llm.public_datasets import DEFAULT_CACHE_DIR
from micro_llm.tokenizer import MicroSQLTokenizer
from micro_llm.train import SQLTorchDataset, _make_collate_fn
from micro_llm.train_cycle5 import (
    DEFAULT_PAIRS_JSONL,
    DEFAULT_REAL_JSONL,
    DEFAULT_RFT_JSONL,
    DEFAULT_SYN_JSONL,
    _pad_pair_batch,
    _tokenize_preference_pairs,
    compute_dpo_loss,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RFT_V2_JSONL = REPO_ROOT / "data" / "generated" / "rft_correct_v2.jsonl"
DEFAULT_PAIRS_V2_JSONL = REPO_ROOT / "data" / "generated" / "preference_pairs_v2.jsonl"

_DIALECT_TO_ID = {d: idx for idx, d in enumerate(DIALECT_LABELS)}
_ZERO_ISSUES = [0.0] * len(ISSUE_LABELS)
MAX_INT8_BYTES = 25 * 1024 * 1024  # Prompt 13 <25 MB ship constraint

M5_FULL_PRESET: dict[str, Any] = {
    "epochs_sft": 4,
    "epochs_dpo": 1,
    "batch_size_sft": 32,
    "batch_size_dpo": 16,
    "grad_accum": 4,  # effective batch size 128 (64 on >320-tok buckets)
    "lr_sft": 1.2e-3,
    "lr_dpo": 1.0e-5,
    "max_real": 15000,
    "max_long_real": 2500,
    "max_synthetic": 20000,
    "hf_train_samples": 148767,
    "anchor_samples": 20000,
    "bird_simple_repeat": 2,
    "tokenizer_max_hf_rows": 60000,
    "prompt_lm_weight": 0.05,
    "device": "auto",
    "amp": "auto",
}


def select_device(requested: str = "auto") -> torch.device:
    """Resolve training device cleanly: auto prefers cuda -> mps -> cpu."""
    req = (requested or "auto").strip().lower()
    has_mps = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if has_mps:
            return torch.device("mps")
        return torch.device("cpu")
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device='cuda' but CUDA is not available.")
        return torch.device("cuda")
    if req == "mps":
        if not has_mps:
            raise RuntimeError("Requested device='mps' but Apple Silicon MPS is not available.")
        return torch.device("mps")
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device {requested!r}; expected 'auto', 'cuda', 'mps', or 'cpu'.")


def _resolve_amp_dtype(device: torch.device, amp: str = "auto") -> tuple[torch.dtype | None, bool]:
    """Return (autocast_dtype, use_grad_scaler) safe for CUDA, MPS, or CPU."""
    mode = (amp or "auto").strip().lower()
    if mode in ("none", "off", "fp32") or device.type == "cpu":
        return None, False
    if device.type == "cuda":
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        if mode == "fp16" or (mode == "auto" and not bf16_ok):
            return torch.float16, True
        return torch.bfloat16, False
    if device.type == "mps":
        if mode == "fp16":
            return torch.float16, False
        # PyTorch 2.6+ supports bf16 autocast cleanly on Apple Silicon M-series
        return torch.bfloat16, False
    return None, False


def _autocast_ctx(device: torch.device, amp_dtype: torch.dtype | None):
    if amp_dtype is None:
        return contextlib.nullcontext()
    try:
        return torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
    except (TypeError, RuntimeError):
        return contextlib.nullcontext()


def _empty_device_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def make_capacity_12m_config(
    *,
    vocab_size: int = 4096,
    max_seq_len: int = 1024,
    model_name: str = "MicroSQL-LM-12.6M-1024-INT8",
) -> MicroSQLConfig:
    """Return the 12.59M-parameter, 1024-context, 4096-vocab experiment config."""
    return MicroSQLConfig(
        model_name=model_name,
        vocab_size=vocab_size,
        d_model=384,
        n_layers=7,
        n_heads=6,
        n_kv_heads=2,
        d_ff=1024,
        max_seq_len=max_seq_len,
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        tie_embeddings=True,
        has_validity_head=True,
    )


def build_4096_tokenizer(
    *,
    real_jsonl_path: str | Path = DEFAULT_REAL_JSONL,
    synthetic_jsonl_path: str | Path = DEFAULT_SYN_JSONL,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    target_vocab_size: int = 4096,
    max_hf_train_rows: int = 12000,
    seed: int = 42,
) -> MicroSQLTokenizer:
    """Train a 4096-vocab SQL BPE tokenizer strictly from verified training texts (zero eval text)."""
    rng = random.Random(seed)
    texts: list[str] = []

    rp = Path(real_jsonl_path)
    if rp.is_file():
        with rp.open("r", encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                texts.append(str(r.get("question") or ""))
                texts.append(str(r.get("gold_sql") or ""))
                for tbl, cols in (r.get("schema_tables") or {}).items():
                    texts.append(f"{tbl}({','.join(cols)})")

    sp = Path(synthetic_jsonl_path)
    if sp.is_file():
        syn_rows = [json.loads(ln) for ln in sp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng.shuffle(syn_rows)
        for r in syn_rows[:20000]:
            texts.append(str(r.get("question") or ""))
            texts.append(str(r.get("gold_sql") or ""))
            for tbl, cols in (r.get("schema_tables") or {}).items():
                texts.append(f"{tbl}({','.join(cols)})")

    train_jsonl = Path(cache_dir) / "train.jsonl"
    if train_jsonl.is_file() and max_hf_train_rows > 0:
        with train_jsonl.open("r", encoding="utf-8") as fh:
            for idx, ln in enumerate(fh):
                if idx >= max_hf_train_rows:
                    break
                ln = ln.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                texts.append(str(r.get("prompt") or ""))
                texts.append(str(r.get("sql") or ""))

    tok = MicroSQLTokenizer()
    tok.train_from_texts(texts, target_vocab_size=target_vocab_size)
    return tok


def _make_1024_gen_sample(
    question: str,
    sql: str,
    dialect: str,
    schema_tables: dict[str, list[str]],
    tokenizer: MicroSQLTokenizer,
    *,
    max_seq_len: int = 1024,
    max_new_tokens: int = 160,
    require_schema_grounded: bool = True,
) -> tuple[SQLTrainingSample | None, int, str | None]:
    d = dialect.lower().strip()
    if d not in _DIALECT_TO_ID:
        return None, 0, "bad_dialect"
    target_sql = " ".join((sql or "").strip().split())
    if not target_sql:
        return None, 0, "empty"
    t_ids = tokenizer.encode(target_sql)
    if len(t_ids) + 1 > max_new_tokens:
        return None, 0, "too_long"

    max_prompt_tokens = max(128, max_seq_len - max_new_tokens)
    schema_hint, eff_q = build_schema_hint_for_question(
        schema_tables,
        question,
        tokenizer,
        dialect=d,
        max_prompt_tokens=max_prompt_tokens,
    )
    if require_schema_grounded and not is_sql_schema_grounded(target_sql, schema_tables, schema_hint):
        return None, 0, "ungrounded"
    prompt_text = tokenizer.format_prompt("generate", d, eff_q, schema_hint=schema_hint)
    p_ids = [tokenizer.bos_id] + tokenizer.encode(prompt_text)
    total_len = len(p_ids) + len(t_ids) + 1
    if total_len > max_seq_len:
        return None, 0, "too_long"

    return (
        SQLTrainingSample(
            task="generate",
            dialect=d,
            prompt_text=prompt_text,
            target_text=target_sql,
            dialect_id=_DIALECT_TO_ID[d],
            issue_labels=list(_ZERO_ISSUES),
            source_sql=target_sql,
            supervise_dialect_issue=False,
            validity_label=None,
        ),
        total_len,
        None,
    )


def build_1024_training_samples(
    tokenizer: MicroSQLTokenizer,
    *,
    real_jsonl_path: str | Path = DEFAULT_REAL_JSONL,
    synthetic_jsonl_path: str | Path = DEFAULT_SYN_JSONL,
    rft_paths: list[str | Path] | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    max_seq_len: int = 1024,
    max_new_tokens: int = 160,
    max_real: int = 8500,
    max_long_real: int = 1000,
    max_synthetic: int = 3000,
    hf_train_samples: int = 0,
    bird_simple_repeat: int = 1,
    rft_repeat: int = 2,
    anchor_samples: int = 3000,
    seed: int = 42,
) -> tuple[list[SQLTrainingSample], dict[str, int]]:
    """Build balanced 1024-context verified training mix (including optional full train.jsonl)."""
    rng = random.Random(seed)
    counts: dict[str, int] = {
        "real_short_med": 0,
        "real_long_449_896": 0,
        "synthetic_train": 0,
        "hf_train_pretrain": 0,
        "rft_correct": 0,
        "anchor_replay": 0,
        "dropped_ungrounded": 0,
        "dropped_too_long": 0,
    }
    samples: list[SQLTrainingSample] = []

    rp = Path(real_jsonl_path)
    if rp.is_file() and max_real > 0:
        raw_real = [json.loads(ln) for ln in rp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        bird_clean = [r for r in raw_real if r.get("source") == "bird_train" and r["gold_sql"].upper().count(" JOIN ") <= 2]
        others = [r for r in raw_real if not (r.get("source") == "bird_train" and r["gold_sql"].upper().count(" JOIN ") <= 2)]
        rng.shuffle(bird_clean)
        rng.shuffle(others)

        short_budget = max(0, max_real - max_long_real)
        short_list: list[SQLTrainingSample] = []
        long_list: list[SQLTrainingSample] = []
        for r in bird_clean + others:
            if len(short_list) >= short_budget and len(long_list) >= max_long_real:
                break
            join_cnt = r["gold_sql"].upper().count(" JOIN ")
            s, tlen, drop = _make_1024_gen_sample(
                r["question"],
                r["gold_sql"],
                r.get("dialect", "sqlite"),
                r["schema_tables"],
                tokenizer,
                max_seq_len=max_seq_len,
                max_new_tokens=max_new_tokens,
                require_schema_grounded=True,
            )
            if s is None:
                if drop == "ungrounded":
                    counts["dropped_ungrounded"] += 1
                else:
                    counts["dropped_too_long"] += 1
                continue
            rep = bird_simple_repeat if (r.get("source") == "bird_train" and join_cnt <= 1) else 1
            if tlen > 448 and len(long_list) < max_long_real:
                for _ in range(max(1, rep)):
                    long_list.append(s)
            elif tlen <= 448 and len(short_list) < short_budget:
                for _ in range(max(1, rep)):
                    short_list.append(s)

        samples.extend(short_list)
        samples.extend(long_list)
        counts["real_short_med"] = len(short_list)
        counts["real_long_449_896"] = len(long_list)

    sp = Path(synthetic_jsonl_path)
    if sp.is_file() and max_synthetic > 0:
        syn_rows = [json.loads(ln) for ln in sp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng.shuffle(syn_rows)
        for r in syn_rows:
            if counts["synthetic_train"] >= max_synthetic:
                break
            s, _tlen, drop = _make_1024_gen_sample(
                r["question"],
                r["gold_sql"],
                r.get("dialect", "oracle"),
                r["schema_tables"],
                tokenizer,
                max_seq_len=max_seq_len,
                max_new_tokens=max_new_tokens,
                require_schema_grounded=True,
            )
            if s is None:
                if drop == "ungrounded":
                    counts["dropped_ungrounded"] += 1
                else:
                    counts["dropped_too_long"] += 1
                continue
            samples.append(s)
            counts["synthetic_train"] += 1

    # Full HF cache train.jsonl pretraining stream (schema-grounded parity)
    hf_train_path = Path(cache_dir) / "train.jsonl"
    if hf_train_samples > 0 and hf_train_path.is_file():
        with hf_train_path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if counts["hf_train_pretrain"] >= hf_train_samples:
                    break
                ln = ln.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                st = r.get("schema_tables")
                if not st or not isinstance(st, dict):
                    continue
                s, _tlen, drop = _make_1024_gen_sample(
                    str(r.get("prompt") or ""),
                    str(r.get("sql") or ""),
                    str(r.get("dialect") or "sqlite"),
                    st,
                    tokenizer,
                    max_seq_len=max_seq_len,
                    max_new_tokens=max_new_tokens,
                    require_schema_grounded=True,
                )
                if s is None:
                    if drop == "ungrounded":
                        counts["dropped_ungrounded"] += 1
                    else:
                        counts["dropped_too_long"] += 1
                    continue
                samples.append(s)
                counts["hf_train_pretrain"] += 1

    # RFT winners deduped
    default_rft = [p for p in (DEFAULT_RFT_JSONL, DEFAULT_RFT_V2_JSONL) if p.is_file()]
    all_rft_paths = [Path(p) for p in rft_paths] if rft_paths is not None else default_rft
    seen_rft: set[tuple[str, str]] = set()
    for rftp in all_rft_paths:
        if not rftp.is_file():
            continue
        with rftp.open("r", encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                dk = (" ".join(str(r["question"]).lower().split()), " ".join(str(r["sql"]).lower().split()))
                if dk in seen_rft:
                    continue
                seen_rft.add(dk)
                s, _tlen, _ = _make_1024_gen_sample(
                    r["question"],
                    r["sql"],
                    r.get("dialect", "sqlite"),
                    r["schema_tables"],
                    tokenizer,
                    max_seq_len=max_seq_len,
                    max_new_tokens=max_new_tokens,
                    require_schema_grounded=True,
                )
                if s is None:
                    continue
                for _ in range(max(1, rft_repeat)):
                    samples.append(s)
                    counts["rft_correct"] += 1

    if anchor_samples > 0 and hf_train_path.is_file():
        anchors = build_cycle_train_samples(
            num_samples=anchor_samples,
            seed=seed + 130,
            cache_dir=Path(cache_dir),
            slice_index=0,
            generate_pub_ratio=0.25,
            understand_pub_ratio=0.10,
            raw_validity_ratio=0.12,
            cond_validate_ratio=0.15,
            complex_boost=0.10,
            diverse_source_ratio=0.20,
        )
        samples.extend(anchors)
        counts["anchor_replay"] = len(anchors)

    rng.shuffle(samples)
    return samples, counts


def _make_adaptive_bucketed_batches(
    lengths: list[int],
    batch_size: int,
    rng: np.random.Generator,
    long_seq_threshold: int = 320,
) -> list[list[int]]:
    """Bucket by length and halve batch size for sequences >320 tokens."""
    noisy_order = sorted(range(len(lengths)), key=lambda idx: lengths[idx] + float(rng.integers(-12, 13)))
    batches: list[list[int]] = []
    i = 0
    n = len(noisy_order)
    while i < n:
        cur_len = lengths[noisy_order[i]]
        eff_bsz = max(1, batch_size // 2) if cur_len > long_seq_threshold else batch_size
        batches.append(noisy_order[i : i + eff_bsz])
        i += eff_bsz
    rng.shuffle(batches)
    return batches


def _save_atomic_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def train_capacity_12m(
    *,
    output_dir: str | Path = "models/exp_12m_1024",
    save_sft_dir: str | Path | None = None,
    real_jsonl_path: str | Path = DEFAULT_REAL_JSONL,
    synthetic_jsonl_path: str | Path = DEFAULT_SYN_JSONL,
    rft_paths: list[str | Path] | None = None,
    pairs_jsonl_path: str | Path = DEFAULT_PAIRS_V2_JSONL,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    vocab_size: int = 4096,
    max_seq_len: int = 1024,
    epochs_sft: int = 3,
    epochs_dpo: int = 1,
    batch_size_sft: int = 32,
    batch_size_dpo: int = 16,
    grad_accum: int = 1,
    lr_sft: float = 1.0e-3,
    lr_dpo: float = 2.0e-5,
    beta_dpo: float = 1.0,
    sft_anchor_weight: float = 1.0,
    max_real: int = 8500,
    max_long_real: int = 1000,
    max_synthetic: int = 3000,
    hf_train_samples: int = 0,
    bird_simple_repeat: int = 1,
    tokenizer_max_hf_rows: int = 12000,
    anchor_samples: int = 3000,
    prompt_lm_weight: float = 0.05,
    device_name: str = "auto",
    amp: str = "auto",
    resume: bool = False,
    export_gguf_flag: bool = False,
    seed: int = 42,
    cfg_override: MicroSQLConfig | None = None,
) -> dict[str, Any]:
    """Train 12.6M / 1024 / 4096 model on CUDA, Apple Silicon MPS, or CPU and export INT8 .npz."""
    t_start = time.perf_counter()
    grad_accum = max(1, int(grad_accum))
    device = select_device(device_name)
    amp_dtype, use_scaler = _resolve_amp_dtype(device, amp)
    if device.type == "cpu":
        torch.set_num_threads(min(12, os.cpu_count() or 8))
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"
    ckpt_path = out_dir / "checkpoint_latest.pt"

    if resume and tok_path.is_file():
        print(f"[Cap12M] Resuming with existing tokenizer: {tok_path}", flush=True)
        tokenizer = MicroSQLTokenizer.load(tok_path)
    else:
        print(f"[Cap12M] Training {vocab_size}-vocab SQL BPE tokenizer from train-only corpora...", flush=True)
        tokenizer = build_4096_tokenizer(
            real_jsonl_path=real_jsonl_path,
            synthetic_jsonl_path=synthetic_jsonl_path,
            cache_dir=cache_dir,
            target_vocab_size=vocab_size,
            max_hf_train_rows=tokenizer_max_hf_rows,
            seed=seed,
        )
        tokenizer.save(tok_path)

    cfg = cfg_override if cfg_override is not None else make_capacity_12m_config(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=max_seq_len,
    )
    cfg.vocab_size = tokenizer.vocab_size
    cfg.max_seq_len = max_seq_len
    cfg.save(out_dir / "config.json")

    model = MicroSQLTransformerTorch(cfg).to(device)
    actual_params = model.count_parameters()
    print(
        f"[Cap12M] Device={device.type} AMP={amp_dtype} grad_accum={grad_accum} | "
        f"{cfg.model_name}: {actual_params:,} params ({actual_params/1e6:.2f}M), "
        f"vocab={cfg.vocab_size}, ctx={cfg.max_seq_len}",
        flush=True,
    )

    samples, mix_counts = build_1024_training_samples(
        tokenizer,
        real_jsonl_path=real_jsonl_path,
        synthetic_jsonl_path=synthetic_jsonl_path,
        rft_paths=rft_paths,
        cache_dir=cache_dir,
        max_seq_len=cfg.max_seq_len,
        max_real=max_real,
        max_long_real=max_long_real,
        max_synthetic=max_synthetic,
        hf_train_samples=hf_train_samples,
        bird_simple_repeat=bird_simple_repeat,
        anchor_samples=anchor_samples,
        seed=seed,
    )
    print(f"[Cap12M] Training mix: {mix_counts} (total={len(samples)})", flush=True)

    ds = SQLTorchDataset(samples, tokenizer, max_seq_len=cfg.max_seq_len, prompt_lm_weight=prompt_lm_weight)
    lengths = [len(item[0]) for item in ds.items]
    collate_fn = _make_collate_fn(tokenizer.pad_id)
    pin_mem = device.type == "cuda"

    val_loader = None
    if (Path(cache_dir) / "val.jsonl").is_file():
        val_samples = build_validation_samples(num_samples=1200, seed=seed + 1, cache_dir=Path(cache_dir))
        val_ds = SQLTorchDataset(val_samples, tokenizer, max_seq_len=cfg.max_seq_len)
        val_lengths = [len(item[0]) for item in val_ds.items]
        val_batches = [
            sorted(range(len(val_lengths)), key=lambda idx: val_lengths[idx])[i : i + batch_size_sft]
            for i in range(0, len(val_lengths), batch_size_sft)
        ]
        val_loader = DataLoader(val_ds, batch_sampler=val_batches, collate_fn=collate_fn, pin_memory=pin_mem)

    issue_pos_weight = torch.full((cfg.num_issues,), 2.0, device=device)
    batch_rng = np.random.default_rng(seed + 1300)
    sft_history: list[dict[str, Any]] = []
    best_val_gen_ppl = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    selected_sft_epoch: int | None = None
    start_epoch = 1

    if epochs_sft > 0 and len(ds) > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=lr_sft, weight_decay=0.05, betas=(0.9, 0.95))
        micro_steps_per_ep = max(1, len(_make_adaptive_bucketed_batches(lengths, batch_size_sft, np.random.default_rng(seed))))
        opt_steps_per_ep = max(1, math.ceil(micro_steps_per_ep / grad_accum))
        total_opt_steps = epochs_sft * opt_steps_per_ep
        warmup = max(1, int(0.06 * total_opt_steps))

        def _lr_fn(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = float(step - warmup) / float(max(1, total_opt_steps - warmup))
            return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

        if resume and ckpt_path.is_file():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            opt.load_state_dict(ckpt["opt_state"])
            sched.load_state_dict(ckpt["sched_state"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_val_gen_ppl = float(ckpt.get("best_val_gen_ppl", float("inf")))
            selected_sft_epoch = ckpt.get("selected_sft_epoch")
            sft_history = list(ckpt.get("sft_history", []))
            if ckpt.get("best_state") is not None:
                best_state = ckpt["best_state"]
            print(f"[Cap12M] Resumed SFT checkpoint after epoch {start_epoch - 1} (best_ppl={best_val_gen_ppl:.3f})", flush=True)

        for ep in range(start_epoch, epochs_sft + 1):
            t_ep = time.perf_counter()
            model.train()
            ep_batches = _make_adaptive_bucketed_batches(lengths, batch_size_sft, batch_rng)
            loader = DataLoader(ds, batch_sampler=ep_batches, collate_fn=collate_fn, pin_memory=pin_mem)
            loss_sum = 0.0
            n_micro = 0
            n_opt = 0
            opt.zero_grad(set_to_none=True)

            for b_idx, (
                input_ids,
                labels,
                lm_weights,
                _cm,
                _gcm,
                aux_mask,
                _aux_valid,
                dialect_ids,
                issue_vecs,
                supervise_di,
                val_labels,
                val_valid,
                _is_raw,
            ) in enumerate(loader, start=1):
                input_ids = input_ids.to(device, non_blocking=pin_mem)
                labels = labels.to(device, non_blocking=pin_mem)
                lm_weights = lm_weights.to(device, non_blocking=pin_mem)
                aux_mask = aux_mask.to(device, non_blocking=pin_mem)
                dialect_ids = dialect_ids.to(device, non_blocking=pin_mem)
                issue_vecs = issue_vecs.to(device, non_blocking=pin_mem)
                supervise_di = supervise_di.to(device, non_blocking=pin_mem)
                val_labels = val_labels.to(device, non_blocking=pin_mem)
                val_valid = val_valid.to(device, non_blocking=pin_mem)

                with _autocast_ctx(device, amp_dtype):
                    out = model(input_ids=input_ids, attention_mask=aux_mask)
                    lm_logits = out["lm_logits"][:, :-1, :].float().contiguous()
                    lm_targets = labels[:, 1:].contiguous()
                    lm_w = lm_weights[:, 1:].contiguous()
                    tok_loss = F.cross_entropy(
                        lm_logits.view(-1, lm_logits.size(-1)),
                        lm_targets.view(-1),
                        ignore_index=-100,
                        reduction="none",
                    ).view_as(lm_targets)
                    lm_loss = (tok_loss * lm_w).sum() / lm_w.sum().clamp(min=1.0)

                    loss = lm_loss
                    if supervise_di.sum() > 0:
                        d_raw = F.cross_entropy(out["dialect_logits"].float(), dialect_ids, reduction="none")
                        d_loss = (d_raw * supervise_di).sum() / supervise_di.sum().clamp(min=1.0)
                        i_raw = F.binary_cross_entropy_with_logits(
                            out["issue_logits"].float(), issue_vecs, pos_weight=issue_pos_weight, reduction="none"
                        ).mean(dim=-1)
                        i_loss = (i_raw * supervise_di).sum() / supervise_di.sum().clamp(min=1.0)
                        loss = loss + 0.15 * d_loss + 0.15 * i_loss
                    if "validity_logits" in out and val_valid.sum() > 0:
                        v_raw = F.binary_cross_entropy_with_logits(
                            out["validity_logits"].float(), val_labels, reduction="none"
                        )
                        v_loss = (v_raw * val_valid).sum() / val_valid.sum().clamp(min=1.0)
                        loss = loss + 0.15 * v_loss

                scaled_loss = loss / float(grad_accum)
                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                loss_sum += float(loss.item())
                n_micro += 1

                if (b_idx % grad_accum == 0) or (b_idx == len(ep_batches)):
                    if scaler is not None:
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    n_opt += 1

            rec: dict[str, Any] = {
                "epoch": ep,
                "micro_steps": n_micro,
                "opt_steps": n_opt,
                "train_loss": round(loss_sum / max(1, n_micro), 4),
                "epoch_seconds": round(time.perf_counter() - t_ep, 2),
            }
            if val_loader is not None:
                vs = evaluate_model(model, val_loader, device)
                val_ppl = float(vs["val_generate_completion_perplexity"])
                rec.update(
                    {
                        "val_lm_loss": round(vs["val_lm_loss"], 4),
                        "val_gen_ppl": round(val_ppl, 3),
                        "val_raw_dialect_acc": round(vs["val_raw_dialect_accuracy"], 4),
                        "val_raw_issue_f1": round(vs["val_raw_issue_f1"], 4),
                        "val_validity_acc": round(vs["val_validity_accuracy"], 4),
                    }
                )
                if val_ppl < best_val_gen_ppl:
                    best_val_gen_ppl = val_ppl
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    selected_sft_epoch = ep
            sft_history.append(rec)
            print(f"[Cap12M SFT] Epoch {ep}/{epochs_sft}: {rec}", flush=True)

            _save_atomic_checkpoint(
                ckpt_path,
                {
                    "epoch": ep,
                    "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "opt_state": opt.state_dict(),
                    "sched_state": sched.state_dict(),
                    "best_val_gen_ppl": best_val_gen_ppl,
                    "selected_sft_epoch": selected_sft_epoch,
                    "best_state": best_state,
                    "sft_history": sft_history,
                },
            )
            _empty_device_cache(device)

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            print(f"[Cap12M SFT] Restored best epoch {selected_sft_epoch} (val_gen_ppl={best_val_gen_ppl:.3f})", flush=True)

    if save_sft_dir is not None:
        sft_out = Path(save_sft_dir)
        sft_out.mkdir(parents=True, exist_ok=True)
        orig_name = cfg.model_name
        cfg.model_name = f"{orig_name}-sft"
        cfg.save(sft_out / "config.json")
        tokenizer.save(sft_out / "tokenizer.json")
        export_quantized_npz(model, sft_out / "micro_sql_llm.npz")
        cfg.model_name = orig_name
        print(f"[Cap12M SFT] Saved intermediate SFT checkpoint to {sft_out}", flush=True)

    # Stage 2: Anchored length-normalized DPO
    pairs_p = Path(pairs_jsonl_path)
    if not pairs_p.is_file() and DEFAULT_PAIRS_JSONL.is_file():
        pairs_p = DEFAULT_PAIRS_JSONL
    pair_items = _tokenize_preference_pairs(
        pairs_p,
        tokenizer,
        max_seq_len=cfg.max_seq_len,
        only_exec_wrong=False,
        max_pairs_per_question=2,
        require_schema_grounded=True,
        balanced_pair_types=True,
    )
    dpo_history: list[dict[str, Any]] = []
    if epochs_dpo > 0 and pair_items:
        print(f"[Cap12M DPO] Running {epochs_dpo} epoch(s) on {len(pair_items)} pairs (lr={lr_dpo})...", flush=True)
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad = False
        opt_dpo = torch.optim.AdamW(model.parameters(), lr=lr_dpo, weight_decay=0.01, betas=(0.9, 0.95))
        total_dpo_steps = epochs_dpo * max(1, math.ceil(len(pair_items) / batch_size_dpo))
        warmup_dpo = max(1, int(0.10 * total_dpo_steps))

        def _lr_dpo(step: int) -> float:
            if step < warmup_dpo:
                return float(step + 1) / float(warmup_dpo)
            prog = float(step - warmup_dpo) / float(max(1, total_dpo_steps - warmup_dpo))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched_dpo = torch.optim.lr_scheduler.LambdaLR(opt_dpo, _lr_dpo)
        py_rng = random.Random(seed + 1313)
        for ep in range(1, epochs_dpo + 1):
            t_ep = time.perf_counter()
            model.train()
            py_rng.shuffle(pair_items)
            totals = {"loss": 0.0, "dpo_loss": 0.0, "sft_loss": 0.0, "pref_acc": 0.0, "margin": 0.0}
            n_b = 0
            early_stopped = False
            for start in range(0, len(pair_items), batch_size_dpo):
                batch = pair_items[start : start + batch_size_dpo]
                c_ids, c_pl, j_ids, j_pl = _pad_pair_batch(batch, tokenizer.pad_id, device)
                with _autocast_ctx(device, amp_dtype):
                    loss, st = compute_dpo_loss(
                        model,
                        ref_model,
                        c_ids,
                        c_pl,
                        j_ids,
                        j_pl,
                        tokenizer.pad_id,
                        beta=beta_dpo,
                        sft_weight=sft_anchor_weight,
                        length_normalize=True,
                    )
                opt_dpo.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_dpo.step()
                sched_dpo.step()
                for k_st in totals:
                    totals[k_st] += st[k_st]
                n_b += 1
                if n_b >= 15 and ((totals["margin"] / n_b) > 0.8 or (totals["pref_acc"] / n_b) > 0.96):
                    early_stopped = True
                    break

            ep_rec: dict[str, Any] = {
                "epoch": ep,
                "steps_run": n_b,
                "early_stopped": early_stopped,
                **{k_st: round(v / max(1, n_b), 4) for k_st, v in totals.items()},
                "epoch_seconds": round(time.perf_counter() - t_ep, 2),
            }
            if val_loader is not None:
                vs = evaluate_model(model, val_loader, device)
                ep_rec.update(
                    {
                        "val_lm_loss": round(vs["val_lm_loss"], 4),
                        "val_gen_ppl": round(vs["val_generate_completion_perplexity"], 3),
                        "val_raw_dialect_acc": round(vs["val_raw_dialect_accuracy"], 4),
                        "val_raw_issue_f1": round(vs["val_raw_issue_f1"], 4),
                        "val_validity_acc": round(vs["val_validity_accuracy"], 4),
                    }
                )
            dpo_history.append(ep_rec)
            print(f"[Cap12M DPO] Epoch {ep}/{epochs_dpo}: {ep_rec}", flush=True)
            _empty_device_cache(device)

    # Export config, tokenizer, quantized INT8 .npz, and optional GGUF
    cfg.save(out_dir / "config.json")
    tokenizer.save(out_dir / "tokenizer.json")
    q_stats = export_quantized_npz(model, out_dir / "micro_sql_llm.npz")
    disk_bytes = int(q_stats["quantized_disk_bytes"])

    gguf_info: dict[str, Any] | None = None
    if export_gguf_flag:
        gguf_path = out_dir / "micro_sql_llm.gguf"
        export_to_gguf(model_dir=out_dir, output_path=gguf_path, dtype="q8_0")
        insp = verify_gguf(gguf_path, expected_config=cfg)
        gguf_info = {"valid": insp.valid, "bytes": insp.file_size_bytes, "errors": insp.errors}

    eng = MicroSQLInferenceEngine.load(out_dir)
    smoke = eng.generate(
        eng.tokenizer.format_prompt("generate", "sqlite", "count orders", schema_hint="orders(order_id,status)"),
        max_new_tokens=16,
        temperature=0.0,
    )

    metrics = {
        "model_name": cfg.model_name,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": device.type,
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "fp32",
        "grad_accum": grad_accum,
        "parameters": actual_params,
        "vocab_size": cfg.vocab_size,
        "max_seq_len": cfg.max_seq_len,
        "d_model": cfg.d_model,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "n_kv_heads": cfg.n_kv_heads,
        "d_ff": cfg.d_ff,
        "seed": seed,
        "sft_mix_counts": mix_counts,
        "selected_sft_epoch": selected_sft_epoch,
        "sft_history": sft_history,
        "preference_pairs_used": len(pair_items),
        "dpo_history": dpo_history,
        "quantization": q_stats,
        "under_25mb_int8": disk_bytes < MAX_INT8_BYTES,
        "gguf": gguf_info,
        "numpy_smoke": {
            "ok": True,
            "latency_ms": smoke["latency_ms"],
            "generated_tokens": smoke["generated_tokens"],
        },
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    (out_dir / "capacity_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m micro_llm.train_capacity12m",
        description="Train 12.6M / 1024-ctx / 4096-vocab INT8 model on MPS, CUDA, or CPU (Prompt 13).",
    )
    parser.add_argument("--preset", choices=("default", "m5-full"), default="default")
    parser.add_argument("--output-dir", default="models/exp_12m_1024")
    parser.add_argument("--save-sft-dir", default=None)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default=None)
    parser.add_argument("--amp", choices=("auto", "bf16", "fp16", "none"), default=None)
    parser.add_argument("--epochs-sft", type=int, default=None)
    parser.add_argument("--epochs-dpo", type=int, default=None)
    parser.add_argument("--batch-size-sft", type=int, default=None)
    parser.add_argument("--batch-size-dpo", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr-sft", type=float, default=None)
    parser.add_argument("--lr-dpo", type=float, default=None)
    parser.add_argument("--max-real", type=int, default=None)
    parser.add_argument("--max-long-real", type=int, default=None)
    parser.add_argument("--max-synthetic", type=int, default=None)
    parser.add_argument("--hf-train-samples", type=int, default=None)
    parser.add_argument("--bird-simple-repeat", type=int, default=None)
    parser.add_argument("--tokenizer-max-hf-rows", type=int, default=None)
    parser.add_argument("--anchor-samples", type=int, default=None)
    parser.add_argument("--prompt-lm-weight", type=float, default=None)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--no-gguf", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    defaults: dict[str, Any] = {
        "epochs_sft": 3,
        "epochs_dpo": 1,
        "batch_size_sft": 32,
        "batch_size_dpo": 16,
        "grad_accum": 1,
        "lr_sft": 1.0e-3,
        "lr_dpo": 2.0e-5,
        "max_real": 8500,
        "max_long_real": 1000,
        "max_synthetic": 3000,
        "hf_train_samples": 0,
        "bird_simple_repeat": 1,
        "tokenizer_max_hf_rows": 12000,
        "anchor_samples": 3000,
        "prompt_lm_weight": 0.05,
        "device": "auto",
        "amp": "auto",
    }
    if args.preset == "m5-full":
        defaults.update(M5_FULL_PRESET)

    def _pick(name: str) -> Any:
        val = getattr(args, name)
        return defaults[name] if val is None else val

    metrics = train_capacity_12m(
        output_dir=args.output_dir,
        save_sft_dir=args.save_sft_dir,
        device_name=_pick("device"),
        amp=_pick("amp"),
        epochs_sft=_pick("epochs_sft"),
        epochs_dpo=_pick("epochs_dpo"),
        batch_size_sft=_pick("batch_size_sft"),
        batch_size_dpo=_pick("batch_size_dpo"),
        grad_accum=_pick("grad_accum"),
        lr_sft=_pick("lr_sft"),
        lr_dpo=_pick("lr_dpo"),
        max_real=_pick("max_real"),
        max_long_real=_pick("max_long_real"),
        max_synthetic=_pick("max_synthetic"),
        hf_train_samples=_pick("hf_train_samples"),
        bird_simple_repeat=_pick("bird_simple_repeat"),
        tokenizer_max_hf_rows=_pick("tokenizer_max_hf_rows"),
        anchor_samples=_pick("anchor_samples"),
        prompt_lm_weight=_pick("prompt_lm_weight"),
        resume=args.resume,
        export_gguf_flag=not args.no_gguf,
        seed=args.seed,
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
