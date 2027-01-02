"""Cycle 5 Training: Execution-Verified SFT (Prompts 8+9+RFT) + DPO Preference Optimization (Prompt 10).

Trains warm-started from `models/micro_sql_llm.npz` (4.0M-INT8-v2) with exact train-eval
schema-hint parity (`build_schema_hint_for_question`, zero gold-SQL column peeking):
  - Stage 5a: SFT on BIRD/Spider/CoSQL train + stratified synthetic v1 + 2x RFT winners + aux-head anchors
  - Stage 5b: DPO preference optimization on (correct, plausible-wrong) pairs with NLL anchor loss
Exports quantized INT8 `.npz` + verified `Q8_0` GGUF v3 into `models/cycle5/` (never overwrites `models/`).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import random
import shutil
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
from micro_llm.model_torch import MicroSQLTransformerTorch, export_quantized_npz, load_weights_from_npz
from micro_llm.public_datasets import DEFAULT_CACHE_DIR
from micro_llm.tokenizer import MicroSQLTokenizer
from micro_llm.train import SQLTorchDataset, _make_bucketed_batches, _make_collate_fn

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REAL_JSONL = REPO_ROOT / "data" / "generated" / "real_train_verified_v1.jsonl"
DEFAULT_SYN_JSONL = REPO_ROOT / "data" / "generated" / "synthetic_verified_v1.jsonl"
DEFAULT_RFT_JSONL = REPO_ROOT / "data" / "generated" / "rft_correct_v1.jsonl"
DEFAULT_PAIRS_JSONL = REPO_ROOT / "data" / "generated" / "preference_pairs_v1.jsonl"

_DIALECT_TO_ID = {d: idx for idx, d in enumerate(DIALECT_LABELS)}
_ZERO_ISSUES = [0.0] * len(ISSUE_LABELS)


def compute_sequence_logprobs(
    model: MicroSQLTransformerTorch,
    input_ids: torch.Tensor,
    prompt_lens: torch.Tensor,
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (sum_logprob, mean_nll) over completion tokens strictly after prompt_lens."""
    out = model(input_ids=input_ids, attention_mask=(input_ids != pad_id).long())
    logits = out["lm_logits"][:, :-1, :].float()  # (B, T-1, V)
    targets = input_ids[:, 1:]  # (B, T-1)
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (B, T-1)

    seq_len = targets.size(1)
    pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)  # (1, T-1)
    # Target position t predicts token at index t+1; completion starts at index prompt_len
    comp_mask = (pos >= (prompt_lens.unsqueeze(1) - 1)) & (targets != pad_id)
    comp_mask_f = comp_mask.float()
    denom = comp_mask_f.sum(dim=1).clamp(min=1.0)
    sum_lp = (tok_lp * comp_mask_f).sum(dim=1)
    mean_nll = -sum_lp / denom
    return sum_lp, mean_nll


def compute_dpo_loss(
    policy_model: MicroSQLTransformerTorch,
    ref_model: MicroSQLTransformerTorch,
    chosen_ids: torch.Tensor,
    chosen_prompt_lens: torch.Tensor,
    rejected_ids: torch.Tensor,
    rejected_prompt_lens: torch.Tensor,
    pad_id: int,
    *,
    beta: float = 1.0,
    sft_weight: float = 1.0,
    length_normalize: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute (optionally length-normalized) DPO loss + NLL anchor on chosen completions."""
    pi_w_sum, nll_w = compute_sequence_logprobs(policy_model, chosen_ids, chosen_prompt_lens, pad_id)
    pi_l_sum, nll_l = compute_sequence_logprobs(policy_model, rejected_ids, rejected_prompt_lens, pad_id)
    with torch.no_grad():
        ref_w_sum, ref_nll_w = compute_sequence_logprobs(ref_model, chosen_ids, chosen_prompt_lens, pad_id)
        ref_l_sum, ref_nll_l = compute_sequence_logprobs(ref_model, rejected_ids, rejected_prompt_lens, pad_id)

    if length_normalize:
        pi_w, pi_l = -nll_w, -nll_l
        ref_w, ref_l = -ref_nll_w, -ref_nll_l
    else:
        pi_w, pi_l = pi_w_sum, pi_l_sum
        ref_w, ref_l = ref_w_sum, ref_l_sum

    reward_w = beta * (pi_w - ref_w)
    reward_l = beta * (pi_l - ref_l)
    margin = reward_w - reward_l
    dpo_loss = -F.logsigmoid(margin).mean()
    sft_loss = nll_w.mean()
    total_loss = dpo_loss + sft_weight * sft_loss
    acc = (margin > 0).float().mean()
    stats = {
        "loss": float(total_loss.item()),
        "dpo_loss": float(dpo_loss.item()),
        "sft_loss": float(sft_loss.item()),
        "pref_acc": float(acc.item()),
        "margin": float(margin.mean().item()),
    }
    return total_loss, stats


def _make_gen_sample(
    question: str,
    sql: str,
    dialect: str,
    schema_tables: dict[str, list[str]],
    tokenizer: MicroSQLTokenizer,
    *,
    max_seq_len: int = 256,
    max_new_tokens: int = 96,
    require_schema_grounded: bool = True,
) -> tuple[SQLTrainingSample | None, str | None]:
    d = dialect.lower().strip()
    if d not in _DIALECT_TO_ID:
        return None, "too_long"
    target_sql = " ".join((sql or "").strip().split())
    if not target_sql:
        return None, "too_long"
    t_ids = tokenizer.encode(target_sql)
    if len(t_ids) + 1 > max_new_tokens:
        return None, "too_long"

    # Exact train-eval parity with micro_llm.execution_eval (always reserves max_new_tokens)
    max_prompt_tokens = max(64, max_seq_len - max_new_tokens)
    schema_hint, eff_q = build_schema_hint_for_question(
        schema_tables,
        question,
        tokenizer,
        dialect=d,
        max_prompt_tokens=max_prompt_tokens,
    )
    if require_schema_grounded and not is_sql_schema_grounded(target_sql, schema_tables, schema_hint):
        return None, "ungrounded"
    prompt_text = tokenizer.format_prompt("generate", d, eff_q, schema_hint=schema_hint)
    p_ids = [tokenizer.bos_id] + tokenizer.encode(prompt_text)
    if len(p_ids) + len(t_ids) + 1 > max_seq_len:
        return None, "too_long"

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
        None,
    )


def build_cycle5_sft_samples(
    tokenizer: MicroSQLTokenizer,
    *,
    real_jsonl_path: str | Path = DEFAULT_REAL_JSONL,
    synthetic_jsonl_path: str | Path = DEFAULT_SYN_JSONL,
    rft_jsonl_path: str | Path = DEFAULT_RFT_JSONL,
    extra_rft_paths: list[str | Path] | None = None,
    max_seq_len: int = 256,
    max_synthetic: int = 6000,
    rft_repeat: int = 4,
    anchor_samples: int = 4500,
    max_real_joins: int = 2,
    bird_simple_repeat: int = 2,
    require_schema_grounded: bool = True,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    seed: int = 42,
) -> tuple[list[SQLTrainingSample], dict[str, int]]:
    """Build Cycle 5 SFT mix with exact question-only schema-hint parity."""
    rng = random.Random(seed)
    samples: list[SQLTrainingSample] = []
    counts: dict[str, int] = {
        "real_train": 0,
        "synthetic_train": 0,
        "rft_correct": 0,
        "anchor_replay": 0,
        "dropped_complex_joins": 0,
        "dropped_ungrounded": 0,
        "dropped_too_long": 0,
    }

    # 1. Real verified train (BIRD + Spider + CoSQL), excluding overly complex multi-join SQL
    rp = Path(real_jsonl_path)
    if rp.is_file():
        with rp.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                join_cnt = r["gold_sql"].upper().count(" JOIN ")
                if join_cnt > max_real_joins:
                    counts["dropped_complex_joins"] += 1
                    continue
                s, drop_reason = _make_gen_sample(
                    r["question"],
                    r["gold_sql"],
                    r.get("dialect", "sqlite"),
                    r["schema_tables"],
                    tokenizer,
                    max_seq_len=max_seq_len,
                    require_schema_grounded=require_schema_grounded,
                )
                if s is None:
                    if drop_reason == "ungrounded":
                        counts["dropped_ungrounded"] += 1
                    else:
                        counts["dropped_too_long"] += 1
                    continue
                rep = bird_simple_repeat if (r.get("source") == "bird_train" and join_cnt <= 1) else 1
                for _ in range(max(1, rep)):
                    samples.append(s)
                    counts["real_train"] += 1

    # 2. Stratified synthetic multi-dialect subset (Oracle, Teradata, MSSQL, MySQL, SQLite)
    sp = Path(synthetic_jsonl_path)
    if sp.is_file() and max_synthetic > 0:
        syn_rows = [json.loads(ln) for ln in sp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng.shuffle(syn_rows)
        for r in syn_rows:
            if counts["synthetic_train"] >= max_synthetic:
                break
            s, drop_reason = _make_gen_sample(
                r["question"],
                r["gold_sql"],
                r.get("dialect", "oracle"),
                r["schema_tables"],
                tokenizer,
                max_seq_len=max_seq_len,
                require_schema_grounded=require_schema_grounded,
            )
            if s is None:
                if drop_reason == "ungrounded":
                    counts["dropped_ungrounded"] += 1
                else:
                    counts["dropped_too_long"] += 1
                continue
            samples.append(s)
            counts["synthetic_train"] += 1

    # 3. RFT verified-correct model samples (deduped across rounds, upweighted)
    rft_paths = [Path(rft_jsonl_path)] + [Path(p) for p in (extra_rft_paths or [])]
    seen_rft: set[tuple[str, str]] = set()
    for rftp in rft_paths:
        if not rftp.is_file():
            continue
        with rftp.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                dedupe_key = (
                    " ".join(str(r["question"]).lower().split()),
                    " ".join(str(r["sql"]).lower().split()),
                )
                if dedupe_key in seen_rft:
                    continue
                seen_rft.add(dedupe_key)
                s, _ = _make_gen_sample(
                    r["question"],
                    r["sql"],
                    r.get("dialect", "sqlite"),
                    r["schema_tables"],
                    tokenizer,
                    max_seq_len=max_seq_len,
                    require_schema_grounded=require_schema_grounded,
                )
                if s is None:
                    continue
                for _ in range(max(1, rft_repeat)):
                    samples.append(s)
                    counts["rft_correct"] += 1

    # 4. Multi-task anchor replay (keeps dialect_head, issue_head, validity_head calibrated)
    if anchor_samples > 0 and (Path(cache_dir) / "train.jsonl").is_file():
        anchors = build_cycle_train_samples(
            num_samples=anchor_samples,
            seed=seed + 55,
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


def _tokenize_preference_pairs(
    pairs_path: Path,
    tokenizer: MicroSQLTokenizer,
    max_seq_len: int = 256,
    *,
    only_exec_wrong: bool = True,
    max_pairs_per_question: int = 2,
    require_schema_grounded: bool = True,
    balanced_pair_types: bool = True,
) -> list[tuple[list[int], int, list[int], int]]:
    items: list[tuple[list[int], int, list[int], int]] = []
    if not pairs_path.is_file():
        return items
    raw_rows = [json.loads(ln) for ln in pairs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not raw_rows:
        return items

    if only_exec_wrong:
        filtered = [
            r for r in raw_rows if r.get("rejected_label") in (None, "plausible_exec_wrong")
        ]
        candidate_rows = filtered if filtered else raw_rows
    else:
        candidate_rows = raw_rows

    seen_per_q: dict[str, int] = {}
    seen_types_per_q: dict[str, dict[str, int]] = {}
    max_prompt_tokens = max(64, max_seq_len - 96)
    for r in candidate_rows:
        d = str(r.get("dialect", "sqlite")).lower()
        if d not in _DIALECT_TO_ID:
            continue
        q_norm = " ".join(str(r.get("question", "")).lower().split())
        if max_pairs_per_question > 0 and seen_per_q.get(q_norm, 0) >= max_pairs_per_question:
            continue
        rej_label = str(r.get("rejected_label") or "unknown")
        if (
            not only_exec_wrong
            and balanced_pair_types
            and max_pairs_per_question >= 2
            and rej_label in ("plausible_exec_wrong", "plausible_parse_wrong")
        ):
            type_counts = seen_types_per_q.setdefault(q_norm, {})
            if type_counts.get(rej_label, 0) >= 1:
                continue
        chosen_sql = " ".join(str(r["chosen_sql"]).strip().split())
        rejected_sql = " ".join(str(r["rejected_sql"]).strip().split())
        if not chosen_sql or not rejected_sql:
            continue
        schema_hint, eff_q = build_schema_hint_for_question(
            r["schema_tables"],
            r["question"],
            tokenizer,
            dialect=d,
            max_prompt_tokens=max_prompt_tokens,
        )
        if require_schema_grounded and not is_sql_schema_grounded(chosen_sql, r["schema_tables"], schema_hint):
            continue
        prompt_text = tokenizer.format_prompt("generate", d, eff_q, schema_hint=schema_hint)
        p_ids = [tokenizer.bos_id] + tokenizer.encode(prompt_text)
        c_ids = tokenizer.encode(chosen_sql) + [tokenizer.eos_id]
        j_ids = tokenizer.encode(rejected_sql) + [tokenizer.eos_id]
        full_c = (p_ids + c_ids)[:max_seq_len]
        full_j = (p_ids + j_ids)[:max_seq_len]
        if len(full_c) <= len(p_ids) or len(full_j) <= len(p_ids):
            continue
        items.append((full_c, len(p_ids), full_j, len(p_ids)))
        seen_per_q[q_norm] = seen_per_q.get(q_norm, 0) + 1
        seen_types_per_q.setdefault(q_norm, {})[rej_label] = (
            seen_types_per_q.setdefault(q_norm, {}).get(rej_label, 0) + 1
        )
    return items


def _pad_pair_batch(
    batch: list[tuple[list[int], int, list[int], int]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(max(len(x[0]), len(x[2])) for x in batch)
    max_len = ((max_len + 7) // 8) * 8
    bsz = len(batch)
    c_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    j_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    c_pl = torch.zeros((bsz,), dtype=torch.long)
    j_pl = torch.zeros((bsz,), dtype=torch.long)
    for i, (fc, pl_c, fj, pl_j) in enumerate(batch):
        c_ids[i, : len(fc)] = torch.tensor(fc, dtype=torch.long)
        j_ids[i, : len(fj)] = torch.tensor(fj, dtype=torch.long)
        c_pl[i] = pl_c
        j_pl[i] = pl_j
    return c_ids.to(device), c_pl.to(device), j_ids.to(device), j_pl.to(device)


def train_cycle5(
    *,
    base_model_dir: str | Path = "models",
    output_dir: str | Path = "models/cycle5",
    save_sft_dir: str | Path | None = None,
    real_jsonl_path: str | Path = DEFAULT_REAL_JSONL,
    synthetic_jsonl_path: str | Path = DEFAULT_SYN_JSONL,
    rft_jsonl_path: str | Path = DEFAULT_RFT_JSONL,
    extra_rft_paths: list[str | Path] | None = None,
    pairs_jsonl_path: str | Path = DEFAULT_PAIRS_JSONL,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    epochs_sft: int = 2,
    epochs_dpo: int = 1,
    batch_size_sft: int = 32,
    batch_size_dpo: int = 16,
    lr_sft: float = 1.8e-4,
    lr_dpo: float = 8.0e-6,
    beta_dpo: float = 1.0,
    sft_anchor_weight: float = 1.0,
    max_synthetic: int = 6000,
    anchor_samples: int = 4500,
    bird_simple_repeat: int = 2,
    prompt_lm_weight: float = 0.0,
    require_schema_grounded: bool = True,
    only_exec_wrong: bool = True,
    max_pairs_per_question: int = 2,
    length_normalize_dpo: bool = True,
    max_dpo_margin: float = 1.2,
    stop_on_pref_acc: float = 0.96,
    export_gguf_flag: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Cycle 5 Stage 5a (SFT) + Stage 5b (DPO) and export quantized checkpoint to output_dir."""
    t_start = time.perf_counter()
    torch.set_num_threads(min(12, os.cpu_count() or 8))
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_dir = Path(base_model_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = MicroSQLConfig.load(base_dir / "config.json")
    cfg.model_name = "MicroSQL-LM-4.0M-INT8-c5"
    cfg.has_validity_head = True
    tokenizer = MicroSQLTokenizer.load(base_dir / "tokenizer.json")
    cfg.vocab_size = tokenizer.vocab_size

    model = MicroSQLTransformerTorch(cfg).to(device)
    load_weights_from_npz(model, base_dir / "micro_sql_llm.npz")

    # Stage 5a: Execution-Verified SFT
    print("[Cycle 5] Building Stage 5a SFT mix (real + synthetic + RFT + anchor replay)...", flush=True)
    sft_samples, mix_counts = build_cycle5_sft_samples(
        tokenizer,
        real_jsonl_path=real_jsonl_path,
        synthetic_jsonl_path=synthetic_jsonl_path,
        rft_jsonl_path=rft_jsonl_path,
        extra_rft_paths=extra_rft_paths,
        max_seq_len=cfg.max_seq_len,
        max_synthetic=max_synthetic,
        anchor_samples=anchor_samples,
        bird_simple_repeat=bird_simple_repeat,
        require_schema_grounded=require_schema_grounded,
        cache_dir=cache_dir,
        seed=seed,
    )
    print(f"[Cycle 5] SFT mix counts: {mix_counts} (total={len(sft_samples)})", flush=True)

    sft_ds = SQLTorchDataset(
        sft_samples, tokenizer, max_seq_len=cfg.max_seq_len, prompt_lm_weight=prompt_lm_weight
    )
    sft_lengths = [len(item[0]) for item in sft_ds.items]
    collate_fn = _make_collate_fn(tokenizer.pad_id)

    val_loader = None
    if (Path(cache_dir) / "val.jsonl").is_file():
        val_samples = build_validation_samples(num_samples=1500, seed=seed + 1, cache_dir=Path(cache_dir))
        val_ds = SQLTorchDataset(val_samples, tokenizer, max_seq_len=cfg.max_seq_len)
        val_lengths = [len(item[0]) for item in val_ds.items]
        val_batches = [
            sorted(range(len(val_lengths)), key=lambda idx: val_lengths[idx])[i : i + batch_size_sft]
            for i in range(0, len(val_lengths), batch_size_sft)
        ]
        val_loader = DataLoader(val_ds, batch_sampler=val_batches, collate_fn=collate_fn)

    issue_pos_weight = torch.full((cfg.num_issues,), 2.0, device=device)
    batch_rng = np.random.default_rng(seed + 500)
    sft_history: list[dict[str, Any]] = []
    best_val_gen_ppl = float("inf")
    best_sft_state: dict[str, torch.Tensor] | None = None
    selected_sft_epoch: int | None = None

    if epochs_sft > 0 and len(sft_ds) > 0:
        opt_sft = torch.optim.AdamW(model.parameters(), lr=lr_sft, weight_decay=0.01, betas=(0.9, 0.95))
        steps_per_ep = max(1, math.ceil(len(sft_ds) / batch_size_sft))
        total_steps = epochs_sft * steps_per_ep
        warmup = max(1, int(0.08 * total_steps))

        def _lr_sft(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = float(step - warmup) / float(max(1, total_steps - warmup))
            return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched_sft = torch.optim.lr_scheduler.LambdaLR(opt_sft, _lr_sft)
        for ep in range(1, epochs_sft + 1):
            t_ep = time.perf_counter()
            model.train()
            ep_batches = _make_bucketed_batches(sft_lengths, batch_size_sft, batch_rng)
            loader = DataLoader(sft_ds, batch_sampler=ep_batches, collate_fn=collate_fn)
            loss_sum = 0.0
            n_steps = 0
            for (
                input_ids,
                labels,
                lm_weights,
                _cm,
                _gcm,
                aux_mask,
                aux_valid,
                dialect_ids,
                issue_vecs,
                supervise_di,
                val_labels,
                val_valid,
                _is_raw,
            ) in loader:
                input_ids = input_ids.to(device)
                labels = labels.to(device)
                lm_weights = lm_weights.to(device)
                aux_mask = aux_mask.to(device)
                aux_valid = aux_valid.to(device)
                dialect_ids = dialect_ids.to(device)
                issue_vecs = issue_vecs.to(device)
                supervise_di = supervise_di.to(device)
                val_labels = val_labels.to(device)
                val_valid = val_valid.to(device)

                out = model(input_ids=input_ids, attention_mask=aux_mask)
                lm_logits = out["lm_logits"][:, :-1, :].contiguous()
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
                    d_raw = F.cross_entropy(out["dialect_logits"], dialect_ids, reduction="none")
                    d_loss = (d_raw * supervise_di).sum() / supervise_di.sum().clamp(min=1.0)
                    i_raw = F.binary_cross_entropy_with_logits(
                        out["issue_logits"], issue_vecs, pos_weight=issue_pos_weight, reduction="none"
                    ).mean(dim=-1)
                    i_loss = (i_raw * supervise_di).sum() / supervise_di.sum().clamp(min=1.0)
                    loss = loss + 0.15 * d_loss + 0.15 * i_loss
                if "validity_logits" in out and val_valid.sum() > 0:
                    v_raw = F.binary_cross_entropy_with_logits(out["validity_logits"], val_labels, reduction="none")
                    v_loss = (v_raw * val_valid).sum() / val_valid.sum().clamp(min=1.0)
                    loss = loss + 0.15 * v_loss

                opt_sft.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_sft.step()
                sched_sft.step()
                loss_sum += float(loss.item())
                n_steps += 1

            rec: dict[str, Any] = {
                "epoch": ep,
                "train_loss": round(loss_sum / max(1, n_steps), 4),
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
                    best_sft_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    selected_sft_epoch = ep
            sft_history.append(rec)
            print(f"[Cycle 5a SFT] Epoch {ep}/{epochs_sft}: {rec}", flush=True)

        if best_sft_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_sft_state.items()})
            print(
                f"[Cycle 5a SFT] Restored best checkpoint from epoch {selected_sft_epoch} (val_gen_ppl={best_val_gen_ppl:.3f})",
                flush=True,
            )

    if save_sft_dir is not None:
        sft_out = Path(save_sft_dir)
        sft_out.mkdir(parents=True, exist_ok=True)
        cfg.model_name = "MicroSQL-LM-4.0M-INT8-c5-sft"
        cfg.save(sft_out / "config.json")
        shutil.copy2(base_dir / "tokenizer.json", sft_out / "tokenizer.json")
        export_quantized_npz(model, sft_out / "micro_sql_llm.npz")
        cfg.model_name = "MicroSQL-LM-4.0M-INT8-c5"
        print(f"[Cycle 5a SFT] Saved intermediate SFT checkpoint to {sft_out}", flush=True)

    # Stage 5b: DPO Preference Optimization on (correct, plausible-wrong) pairs
    pair_items = _tokenize_preference_pairs(
        Path(pairs_jsonl_path),
        tokenizer,
        max_seq_len=cfg.max_seq_len,
        only_exec_wrong=only_exec_wrong,
        max_pairs_per_question=max_pairs_per_question,
        require_schema_grounded=require_schema_grounded,
        balanced_pair_types=True,
    )
    dpo_history: list[dict[str, Any]] = []
    if epochs_dpo > 0 and pair_items:
        print(
            f"[Cycle 5b DPO] Starting {epochs_dpo} epoch(s) on {len(pair_items)} preference pairs "
            f"(beta={beta_dpo}, lr={lr_dpo}, sft_weight={sft_anchor_weight}, length_norm={length_normalize_dpo}, "
            f"max_margin={max_dpo_margin}, stop_on_pref_acc={stop_on_pref_acc})...",
            flush=True,
        )
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad = False
        opt_dpo = torch.optim.AdamW(model.parameters(), lr=lr_dpo, weight_decay=0.01, betas=(0.9, 0.95))
        dpo_steps_per_ep = max(1, math.ceil(len(pair_items) / batch_size_dpo))
        total_dpo_steps = epochs_dpo * dpo_steps_per_ep
        warmup_dpo = max(1, int(0.10 * total_dpo_steps))

        def _lr_dpo(step: int) -> float:
            if step < warmup_dpo:
                return float(step + 1) / float(warmup_dpo)
            prog = float(step - warmup_dpo) / float(max(1, total_dpo_steps - warmup_dpo))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched_dpo = torch.optim.lr_scheduler.LambdaLR(opt_dpo, _lr_dpo)
        py_rng = random.Random(seed + 777)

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
                    length_normalize=length_normalize_dpo,
                )
                opt_dpo.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_dpo.step()
                sched_dpo.step()
                for k_st in totals:
                    totals[k_st] += st[k_st]
                n_b += 1
                if n_b >= 15 and ((totals["margin"] / n_b) > max_dpo_margin or (totals["pref_acc"] / n_b) > stop_on_pref_acc):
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
            print(f"[Cycle 5b DPO] Epoch {ep}/{epochs_dpo}: {ep_rec}", flush=True)
            if early_stopped:
                break

    # Save config, tokenizer, quantized INT8 .npz & optional GGUF v3
    cfg.save(out_dir / "config.json")
    shutil.copy2(base_dir / "tokenizer.json", out_dir / "tokenizer.json")
    q_stats = export_quantized_npz(model, out_dir / "micro_sql_llm.npz")

    gguf_info: dict[str, Any] | None = None
    if export_gguf_flag:
        gguf_path = out_dir / "micro_sql_llm.gguf"
        export_to_gguf(model_dir=out_dir, output_path=gguf_path, dtype="q8_0")
        insp = verify_gguf(gguf_path, expected_config=cfg)
        gguf_info = {"valid": insp.valid, "bytes": insp.file_size_bytes, "errors": insp.errors}

    metrics = {
        "model_name": cfg.model_name,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "warm_started_from": str(base_dir),
        "seed": seed,
        "sft_mix_counts": mix_counts,
        "selected_sft_epoch": selected_sft_epoch,
        "sft_history": sft_history,
        "preference_pairs_used": len(pair_items),
        "dpo_config": {
            "epochs_dpo": epochs_dpo,
            "lr_dpo": lr_dpo,
            "beta_dpo": beta_dpo,
            "sft_anchor_weight": sft_anchor_weight,
            "only_exec_wrong": only_exec_wrong,
            "max_pairs_per_question": max_pairs_per_question,
            "length_normalize_dpo": length_normalize_dpo,
            "max_dpo_margin": max_dpo_margin,
            "stop_on_pref_acc": stop_on_pref_acc,
            "require_schema_grounded": require_schema_grounded,
            "bird_simple_repeat": bird_simple_repeat,
            "prompt_lm_weight": prompt_lm_weight,
        },
        "dpo_history": dpo_history,
        "quantization": q_stats,
        "gguf": gguf_info,
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    (out_dir / "cycle5_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m micro_llm.train_cycle5",
        description="Run Cycle 5 execution-verified SFT + DPO training (Prompt 10).",
    )
    parser.add_argument("--base-model-dir", default="models")
    parser.add_argument("--output-dir", default="models/cycle5")
    parser.add_argument("--save-sft-dir", default=None)
    parser.add_argument("--epochs-sft", type=int, default=2)
    parser.add_argument("--epochs-dpo", type=int, default=1)
    parser.add_argument("--batch-size-sft", type=int, default=32)
    parser.add_argument("--batch-size-dpo", type=int, default=16)
    parser.add_argument("--lr-sft", type=float, default=1.8e-4)
    parser.add_argument("--lr-dpo", type=float, default=8.0e-6)
    parser.add_argument("--beta-dpo", type=float, default=1.0)
    parser.add_argument("--sft-anchor-weight", type=float, default=1.0)
    parser.add_argument("--rft-jsonl", default=str(DEFAULT_RFT_JSONL))
    parser.add_argument("--extra-rft-jsonl", action="append", default=[])
    parser.add_argument("--pairs-jsonl", default=str(DEFAULT_PAIRS_JSONL))
    parser.add_argument("--max-synthetic", type=int, default=6000)
    parser.add_argument("--anchor-samples", type=int, default=4500)
    parser.add_argument("--bird-simple-repeat", type=int, default=2)
    parser.add_argument("--prompt-lm-weight", type=float, default=0.0)
    parser.add_argument("--no-require-schema-grounded", dest="require_schema_grounded", action="store_false", default=True)
    parser.add_argument("--only-exec-wrong", action="store_true", default=True)
    parser.add_argument("--all-pairs", dest="only_exec_wrong", action="store_false")
    parser.add_argument("--max-pairs-per-question", type=int, default=2)
    parser.add_argument("--max-dpo-margin", type=float, default=1.2)
    parser.add_argument("--stop-on-pref-acc", type=float, default=0.96)
    parser.add_argument("--no-length-normalize-dpo", dest="length_normalize_dpo", action="store_false", default=True)
    parser.add_argument("--no-gguf", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    extra_rft: list[str] = []
    for item in args.extra_rft_jsonl:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                extra_rft.append(part)

    metrics = train_cycle5(
        base_model_dir=args.base_model_dir,
        output_dir=args.output_dir,
        save_sft_dir=args.save_sft_dir,
        rft_jsonl_path=args.rft_jsonl,
        extra_rft_paths=extra_rft or None,
        pairs_jsonl_path=args.pairs_jsonl,
        epochs_sft=args.epochs_sft,
        epochs_dpo=args.epochs_dpo,
        batch_size_sft=args.batch_size_sft,
        batch_size_dpo=args.batch_size_dpo,
        lr_sft=args.lr_sft,
        lr_dpo=args.lr_dpo,
        beta_dpo=args.beta_dpo,
        sft_anchor_weight=args.sft_anchor_weight,
        max_synthetic=args.max_synthetic,
        anchor_samples=args.anchor_samples,
        bird_simple_repeat=args.bird_simple_repeat,
        prompt_lm_weight=args.prompt_lm_weight,
        require_schema_grounded=args.require_schema_grounded,
        only_exec_wrong=args.only_exec_wrong,
        max_pairs_per_question=args.max_pairs_per_question,
        length_normalize_dpo=args.length_normalize_dpo,
        max_dpo_margin=args.max_dpo_margin,
        stop_on_pref_acc=args.stop_on_pref_acc,
        export_gguf_flag=not args.no_gguf,
        seed=args.seed,
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
