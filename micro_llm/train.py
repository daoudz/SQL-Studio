"""Training, Frozen Held-Out Benchmarking & INT8 Quantization Export Pipeline for Micro-SQL-LLM."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from micro_llm.config import ISSUE_LABELS, MicroSQLConfig
from micro_llm.dataset import (
    SQLTrainingSample,
    build_cycle_train_samples,
    build_training_dataset,
    build_validation_samples,
)
from micro_llm.inference import MicroSQLInferenceEngine
from micro_llm.model_torch import MicroSQLTransformerTorch, export_quantized_npz, load_weights_from_npz
from micro_llm.public_datasets import DEFAULT_CACHE_DIR, build_frozen_heldout_benchmark
from micro_llm.tokenizer import MicroSQLTokenizer
from sql_engine.parser import parse_sql
from sql_engine.validator import validate_sql


class SQLTorchDataset(Dataset):
    """Stores variable-length tokenized samples; batch padding is applied dynamically via collate_fn."""

    def __init__(
        self,
        samples: list[SQLTrainingSample],
        tokenizer: MicroSQLTokenizer,
        max_seq_len: int,
        prompt_lm_weight: float = 0.15,
    ) -> None:
        self.items: list[
            tuple[list[int], list[int], list[float], list[float], list[float], list[float], float, int, list[float], float, float, float, int]
        ] = []
        bos_id = tokenizer.bos_id
        eos_id = tokenizer.eos_id
        in_id = tokenizer.token_to_id.get("<|in|>")
        out_id = tokenizer.token_to_id.get("<|out|>")

        for s in samples:
            is_invalid_sql = s.validity_label is not None and s.validity_label < 0.5
            if s.task == "classify":
                # Pure raw SQL without control tags — prevents <|dialect:...|> shortcut leakage
                full = ([bos_id] + tokenizer.encode(s.prompt_text))[:max_seq_len]
                labels = list(full)
                # Never train generative LM head on corrupted/invalid SQL
                lm_weights = [0.0] * len(full) if is_invalid_sql else ([0.0] + [0.20] * (len(full) - 1))
                comp_mask = [0.0] * len(full)
                gen_comp_mask = [0.0] * len(full)
                aux_mask = [0.0] + [1.0] * (len(full) - 1)
                aux_valid = 1.0 if len(full) > 1 else 0.0
                is_raw = 1
            elif s.task == "validate":
                # Dialect- & schema-conditioned validation prompt ending at <|out|>
                full = ([bos_id] + tokenizer.encode(s.prompt_text))[:max_seq_len]
                labels = list(full)
                lm_weights = [0.0] * len(full)
                comp_mask = [0.0] * len(full)
                gen_comp_mask = [0.0] * len(full)
                aux_mask = [0.0] * len(full)
                aux_valid = 0.0
                if in_id is not None and in_id in full:
                    start = full.index(in_id) + 1
                    end = full.index(out_id, start) if (out_id is not None and out_id in full[start:]) else len(full)
                    if end > start:
                        for idx in range(start, end):
                            aux_mask[idx] = 1.0
                        aux_valid = 1.0
                is_raw = 0
            else:
                p_ids = [bos_id] + tokenizer.encode(s.prompt_text)
                t_ids = tokenizer.encode(s.target_text) + [eos_id]
                full = (p_ids + t_ids)[:max_seq_len]
                p_len = min(len(p_ids), len(full))

                labels = list(full)
                # Focus LM loss strongly on completion tokens strictly after <|out|>
                pw = prompt_lm_weight if s.task == "generate" else 0.15
                lm_weights = [0.0] + [pw] * max(0, p_len - 1) + [1.0] * max(0, len(full) - p_len)
                comp_mask = [0.0] * p_len + [1.0] * max(0, len(full) - p_len)
                gen_comp_mask = list(comp_mask) if s.task == "generate" else [0.0] * len(full)

                aux_mask = [0.0] * len(full)
                aux_valid = 0.0
                if s.task != "generate" and in_id is not None and in_id in p_ids:
                    start = p_ids.index(in_id) + 1
                    end = p_ids.index(out_id, start) if (out_id is not None and out_id in p_ids[start:]) else p_len
                    # Skip translate prefix like "[oracle->teradata] "
                    if s.task == "translate":
                        for idx in range(start, min(end, start + 10)):
                            if "]" in tokenizer.id_to_token[p_ids[idx]]:
                                start = idx + 1
                                break
                    end = min(end, len(full))
                    if end > start:
                        for idx in range(start, end):
                            aux_mask[idx] = 1.0
                        aux_valid = 1.0
                is_raw = 0

            supervise_di = 1.0 if (s.supervise_dialect_issue and aux_valid > 0.5) else 0.0
            val_valid = 1.0 if (s.validity_label is not None and aux_valid > 0.5) else 0.0
            val_lbl = float(s.validity_label) if s.validity_label is not None else 0.0

            self.items.append(
                (
                    full,
                    labels,
                    lm_weights,
                    comp_mask,
                    gen_comp_mask,
                    aux_mask,
                    aux_valid,
                    s.dialect_id,
                    s.issue_labels,
                    supervise_di,
                    val_lbl,
                    val_valid,
                    is_raw,
                )
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def _make_bucketed_batches(
    lengths: list[int],
    batch_size: int,
    rng: np.random.Generator,
) -> list[list[int]]:
    """Group similar-length sequences into batches (with mild jitter) to eliminate padding waste."""
    order = sorted(range(len(lengths)), key=lambda idx: lengths[idx] + float(rng.uniform(-6.0, 6.0)))
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    perm = rng.permutation(len(batches))
    return [batches[i] for i in perm]


def _make_collate_fn(pad_id: int):
    def collate(batch) -> tuple[torch.Tensor, ...]:
        max_len = max(len(x[0]) for x in batch)
        max_len = ((max_len + 7) // 8) * 8

        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        lm_weights = torch.zeros((bsz, max_len), dtype=torch.float32)
        comp_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
        gen_comp_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
        aux_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
        aux_valid = torch.zeros((bsz,), dtype=torch.float32)
        dialect_ids = torch.zeros((bsz,), dtype=torch.long)
        issue_vecs = torch.zeros((bsz, len(batch[0][8])), dtype=torch.float32)
        supervise_di = torch.zeros((bsz,), dtype=torch.float32)
        val_labels = torch.zeros((bsz,), dtype=torch.float32)
        val_valid = torch.zeros((bsz,), dtype=torch.float32)
        is_raw = torch.zeros((bsz,), dtype=torch.long)

        for i, (full, lab, lw, cm, gcm, am, av, did, ivec, sdi, vlbl, vv, raw_flag) in enumerate(batch):
            n = len(full)
            input_ids[i, :n] = torch.tensor(full, dtype=torch.long)
            labels[i, :n] = torch.tensor(lab, dtype=torch.long)
            lm_weights[i, :n] = torch.tensor(lw, dtype=torch.float32)
            comp_mask[i, :n] = torch.tensor(cm, dtype=torch.float32)
            gen_comp_mask[i, :n] = torch.tensor(gcm, dtype=torch.float32)
            aux_mask[i, :n] = torch.tensor(am, dtype=torch.float32)
            aux_valid[i] = av
            dialect_ids[i] = did
            issue_vecs[i] = torch.tensor(ivec, dtype=torch.float32)
            supervise_di[i] = sdi
            val_labels[i] = vlbl
            val_valid[i] = vv
            is_raw[i] = raw_flag

        return (
            input_ids,
            labels,
            lm_weights,
            comp_mask,
            gen_comp_mask,
            aux_mask,
            aux_valid,
            dialect_ids,
            issue_vecs,
            supervise_di,
            val_labels,
            val_valid,
            is_raw,
        )

    return collate


def _weighted_lm_loss(
    lm_logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    shift_logits = lm_logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_weights = weights[:, 1:].contiguous()

    per_tok = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(shift_labels)
    valid_w = shift_weights * (shift_labels != -100).float()
    return (per_tok * valid_w).sum() / valid_w.sum().clamp(min=1.0)


def _binary_macro_f1(y_true: list[int], y_pred: list[int]) -> float:
    if not y_true:
        return 0.0
    f1s: list[float] = []
    for cls in (0, 1):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        f1s.append((2.0 * tp) / max(1, 2 * tp + fp + fn))
    return sum(f1s) / 2.0


def evaluate_model(
    model: MicroSQLTransformerTorch,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_lm_loss = 0.0
    total_comp_loss = 0.0
    comp_batches = 0
    total_gen_comp_loss = 0.0
    gen_comp_batches = 0
    total_d_correct = 0
    total_d_samples = 0
    raw_d_correct = 0
    raw_d_samples = 0
    total_i_correct = 0
    total_i_elements = 0
    raw_tp = 0
    raw_fp = 0
    raw_fn = 0
    val_true: list[int] = []
    val_pred: list[int] = []
    batches = 0

    with torch.no_grad():
        for (
            input_ids,
            labels,
            lm_weights,
            comp_mask,
            gen_comp_mask,
            aux_mask,
            _aux_valid,
            dialect_ids,
            issue_vecs,
            supervise_di,
            val_labels,
            val_valid,
            is_raw,
        ) in loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            lm_weights = lm_weights.to(device)
            comp_mask = comp_mask.to(device)
            gen_comp_mask = gen_comp_mask.to(device)
            aux_mask = aux_mask.to(device)
            dialect_ids = dialect_ids.to(device)
            issue_vecs = issue_vecs.to(device)
            supervise_di = supervise_di.to(device)
            val_labels = val_labels.to(device)
            val_valid = val_valid.to(device)
            is_raw = is_raw.to(device)

            out = model(input_ids, attention_mask=aux_mask)
            if lm_weights[:, 1:].sum().item() > 0:
                lm_loss = _weighted_lm_loss(out["lm_logits"], labels, lm_weights)
                total_lm_loss += float(lm_loss.item())
                batches += 1

            if comp_mask[:, 1:].sum().item() > 0:
                comp_loss = _weighted_lm_loss(out["lm_logits"], labels, comp_mask)
                total_comp_loss += float(comp_loss.item())
                comp_batches += 1

            if gen_comp_mask[:, 1:].sum().item() > 0:
                g_loss = _weighted_lm_loss(out["lm_logits"], labels, gen_comp_mask)
                total_gen_comp_loss += float(g_loss.item())
                gen_comp_batches += 1

            di_mask = supervise_di > 0.5
            if di_mask.any():
                d_preds = out["dialect_logits"][di_mask].argmax(dim=-1)
                d_true = dialect_ids[di_mask]
                total_d_correct += int((d_preds == d_true).sum().item())
                total_d_samples += int(d_true.numel())

                i_preds = (torch.sigmoid(out["issue_logits"][di_mask]) >= 0.5).float()
                i_true = issue_vecs[di_mask]
                total_i_correct += int((i_preds == i_true).sum().item())
                total_i_elements += int(i_true.numel())

            raw_mask = (is_raw == 1) & di_mask
            if raw_mask.any():
                rd_preds = out["dialect_logits"][raw_mask].argmax(dim=-1)
                rd_true = dialect_ids[raw_mask]
                raw_d_correct += int((rd_preds == rd_true).sum().item())
                raw_d_samples += int(rd_true.numel())

                ri_preds = (torch.sigmoid(out["issue_logits"][raw_mask]) >= 0.5).float()
                ri_true = issue_vecs[raw_mask]
                raw_tp += int(((ri_preds == 1.0) & (ri_true == 1.0)).sum().item())
                raw_fp += int(((ri_preds == 1.0) & (ri_true == 0.0)).sum().item())
                raw_fn += int(((ri_preds == 0.0) & (ri_true == 1.0)).sum().item())

            if "validity_logits" in out:
                vmask = val_valid > 0.5
                if vmask.any():
                    vp = (torch.sigmoid(out["validity_logits"][vmask]) >= 0.5).long().tolist()
                    vt = (val_labels[vmask] >= 0.5).long().tolist()
                    val_pred.extend(vp)
                    val_true.extend(vt)

    avg_lm = total_lm_loss / max(1, batches)
    avg_comp = total_comp_loss / max(1, comp_batches)
    avg_gen_comp = total_gen_comp_loss / max(1, gen_comp_batches)
    raw_f1 = (2.0 * raw_tp) / max(1, 2 * raw_tp + raw_fp + raw_fn)
    val_acc = sum(1 for t, p in zip(val_true, val_pred) if t == p) / max(1, len(val_true))
    val_f1 = _binary_macro_f1(val_true, val_pred)
    return {
        "val_lm_loss": round(avg_lm, 4),
        "val_perplexity": round(math.exp(min(20.0, avg_lm)), 3),
        "val_completion_lm_loss": round(avg_comp, 4),
        "val_completion_perplexity": round(math.exp(min(20.0, avg_comp)), 3),
        "val_generate_completion_lm_loss": round(avg_gen_comp, 4),
        "val_generate_completion_perplexity": round(math.exp(min(20.0, avg_gen_comp)), 3),
        "val_dialect_accuracy": round(total_d_correct / max(1, total_d_samples), 4),
        "val_raw_dialect_accuracy": round(raw_d_correct / max(1, raw_d_samples), 4),
        "val_issue_accuracy": round(total_i_correct / max(1, total_i_elements), 4),
        "val_raw_issue_f1": round(raw_f1, 4),
        "val_validity_accuracy": round(val_acc, 4),
        "val_validity_f1": round(val_f1, 4),
    }


def evaluate_heldout_benchmark(
    engine: MicroSQLInferenceEngine,
    bench: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a pure-NumPy MicroSQLInferenceEngine on the frozen stratified held-out benchmark."""
    gen_samples = bench["generate_samples"]
    cv_samples = bench["classify_validate_samples"]

    # 1. Held-out Generate: completion perplexity, token accuracy, AST/schema grounding pass rate & latency
    total_nll = 0.0
    total_toks = 0
    correct_toks = 0
    ast_schema_pass = 0
    basic_total = 0
    basic_pass = 0
    gen_latencies: list[float] = []

    for s in gen_samples:
        prompt = engine.tokenizer.format_prompt(
            "generate", s["dialect"], s["prompt"], schema_hint=s["compact_schema"]
        )
        p_ids = [engine.cfg.bos_token_id] + engine.tokenizer.encode(prompt)
        t_ids = engine.tokenizer.encode(s["target_sql"]) + [engine.cfg.eos_token_id]
        full_ids = (p_ids + t_ids)[: engine.cfg.max_seq_len]
        p_len = min(len(p_ids), len(full_ids))

        if len(full_ids) > p_len:
            _, lm_logits, _ = engine._forward_step(full_ids)
            for pos in range(p_len - 1, len(full_ids) - 1):
                tgt = full_ids[pos + 1]
                logits = lm_logits[pos]
                m = float(np.max(logits))
                lse = m + math.log(float(np.sum(np.exp(logits - m))))
                total_nll += lse - float(logits[tgt])
                total_toks += 1
                if int(np.argmax(logits)) == tgt:
                    correct_toks += 1

        # Autoregressive neural draft check
        gen = engine.generate(prompt, max_new_tokens=64, temperature=0.0)
        gen_latencies.append(float(gen["latency_ms"]))
        draft = gen["text"].strip()
        passed = False
        if draft and draft.upper().startswith(("SELECT", "WITH", "LOCKING")):
            v = validate_sql(draft, dialect=s["dialect"], schema_tables=s["schema_tables"])
            if v.valid:
                parsed_d = parse_sql(draft)
                parsed_t = parse_sql(s["target_sql"])
                known_tbls = {k.lower() for k in s["schema_tables"]}
                draft_tbls = [t.name.lower() for t in parsed_d.tables if not t.is_cte and t.name.upper() != "DUAL"]
                exp_tbls = {t.name.lower() for t in parsed_t.tables if not t.is_cte and t.name.upper() != "DUAL"}
                if draft_tbls and all(t in known_tbls for t in draft_tbls):
                    if not exp_tbls or any(t in exp_tbls for t in draft_tbls):
                        passed = True

        if passed:
            ast_schema_pass += 1
        if "basic" in str(s.get("complexity", "")).lower():
            basic_total += 1
            if passed:
                basic_pass += 1

    avg_nll = total_nll / max(1, total_toks)
    gen_ppl = math.exp(min(20.0, avg_nll))
    gen_tok_acc = correct_toks / max(1, total_toks)

    # 2. Held-out Classification & Validation (1500 samples)
    d_correct = 0
    d_total = 0
    i_tp = 0
    i_fp = 0
    i_fn = 0

    has_validity_head = "validity_head.weight" in engine.w and "validity_head.bias" in engine.w
    raw_v_true: list[int] = []
    raw_v_pred: list[int] = []
    cond_v_true: list[int] = []
    cond_v_pred: list[int] = []
    analyze_latencies: list[float] = []

    for s in cv_samples:
        res = engine.analyze_sequence(s["text"])
        analyze_latencies.append(float(res["latency_ms"]))
        kind = s["kind"]
        if kind == "raw_dialect_issue":
            d_total += 1
            if res["predicted_dialect"] == s["dialect"]:
                d_correct += 1
            true_ivec = s["issue_labels"]
            for idx, lbl in enumerate(ISSUE_LABELS):
                pred_bit = 1 if res["issue_probabilities"][lbl] >= 0.5 else 0
                true_bit = 1 if true_ivec[idx] >= 0.5 else 0
                if pred_bit == 1 and true_bit == 1:
                    i_tp += 1
                elif pred_bit == 1 and true_bit == 0:
                    i_fp += 1
                elif pred_bit == 0 and true_bit == 1:
                    i_fn += 1
        elif has_validity_head and res["predicted_valid"] is not None:
            pred_bit = 1 if res["predicted_valid"] else 0
            true_bit = 1 if float(s["validity_label"]) >= 0.5 else 0
            if kind == "raw_validity":
                raw_v_true.append(true_bit)
                raw_v_pred.append(pred_bit)
            elif kind == "conditioned_validate":
                cond_v_true.append(true_bit)
                cond_v_pred.append(pred_bit)

    issue_f1 = (2.0 * i_tp) / max(1, 2 * i_tp + i_fp + i_fn)

    all_v_true = raw_v_true + cond_v_true
    all_v_pred = raw_v_pred + cond_v_pred
    if has_validity_head and all_v_true:
        val_acc = round(sum(1 for t, p in zip(all_v_true, all_v_pred) if t == p) / len(all_v_true), 4)
        val_f1 = round(_binary_macro_f1(all_v_true, all_v_pred), 4)
        raw_val_acc = round(sum(1 for t, p in zip(raw_v_true, raw_v_pred) if t == p) / max(1, len(raw_v_true)), 4)
        cond_val_acc = round(sum(1 for t, p in zip(cond_v_true, cond_v_pred) if t == p) / max(1, len(cond_v_true)), 4)
    else:
        val_acc = None
        val_f1 = None
        raw_val_acc = None
        cond_val_acc = None

    return {
        "model_name": engine.cfg.model_name,
        "parameters": engine.cfg.estimated_param_count(),
        "quantized_disk_bytes": engine.disk_bytes,
        "generate_eval_count": len(gen_samples),
        "classify_validate_eval_count": len(cv_samples),
        "generate_completion_loss": round(avg_nll, 4),
        "generate_completion_perplexity": round(gen_ppl, 3),
        "generate_completion_token_accuracy": round(gen_tok_acc, 4),
        "generate_ast_schema_pass_rate": round(ast_schema_pass / max(1, len(gen_samples)), 4),
        "generate_basic_sql_pass_rate": round(basic_pass / max(1, basic_total), 4),
        "raw_dialect_accuracy": round(d_correct / max(1, d_total), 4),
        "raw_issue_f1": round(issue_f1, 4),
        "validity_head_present": has_validity_head,
        "validity_accuracy": val_acc,
        "validity_f1": val_f1,
        "raw_validity_accuracy": raw_val_acc,
        "conditioned_validate_accuracy": cond_val_acc,
        "avg_analyze_latency_ms": round(sum(analyze_latencies) / max(1, len(analyze_latencies)), 2),
        "avg_generate_latency_ms": round(sum(gen_latencies) / max(1, len(gen_latencies)), 2),
    }


def evaluate_baseline_checkpoint(
    model_dir: str | Path = "models",
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate an existing baseline checkpoint on the frozen held-out benchmark before overwriting."""
    mdir = Path(model_dir)
    cdir = Path(cache_dir)
    bench = build_frozen_heldout_benchmark(cache_dir=cdir)
    engine = MicroSQLInferenceEngine.load(mdir)
    res = evaluate_heldout_benchmark(engine, bench)
    out = Path(output_path) if output_path else (mdir / "baseline_eval.json")
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[MicroSQL-LLM] Baseline held-out eval saved to {out}: {json.dumps(res)}", flush=True)
    return res


def train_micro_sql_llm(
    output_dir: str | Path = "models",
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    num_samples: int = 30000,
    epochs: int = 6,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    max_seq_len: int = 256,
    seed: int = 42,
) -> dict[str, Any]:
    """Train scaled Micro-SQL-LLM in PyTorch, quantize to INT8 .npz, and run frozen held-out evaluation."""
    t_start = time.perf_counter()
    torch.set_num_threads(min(12, os.cpu_count() or 8))
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cdir = Path(cache_dir)

    # Preserve baseline held-out evaluation before overwriting models/ if baseline checkpoint exists
    baseline_eval_path = out_dir / "baseline_eval.json"
    baseline_eval: dict[str, Any] | None = None
    if baseline_eval_path.exists():
        baseline_eval = json.loads(baseline_eval_path.read_text(encoding="utf-8"))
    elif (out_dir / "micro_sql_llm.npz").exists() and (cdir / "heldout_test.jsonl").exists():
        baseline_eval = evaluate_baseline_checkpoint(out_dir, cdir, baseline_eval_path)

    print(f"[MicroSQL-LLM] Building hybrid public + multi-dialect dataset ({num_samples} samples)...", flush=True)
    train_samples, val_samples = build_training_dataset(num_samples=num_samples, seed=seed, cache_dir=cdir)

    cfg = MicroSQLConfig(
        model_name="MicroSQL-LM-4.0M-INT8",
        vocab_size=2560,
        d_model=256,
        n_layers=6,
        n_heads=8,
        n_kv_heads=2,
        d_ff=512,
        max_seq_len=max_seq_len,
        has_validity_head=True,
    )
    tokenizer = MicroSQLTokenizer()
    corpus_texts = [s.prompt_text + " " + s.target_text for s in train_samples]
    tokenizer.train_from_texts(corpus_texts, target_vocab_size=cfg.vocab_size)
    cfg.vocab_size = tokenizer.vocab_size

    train_ds = SQLTorchDataset(train_samples, tokenizer, max_seq_len=cfg.max_seq_len)
    val_ds = SQLTorchDataset(val_samples, tokenizer, max_seq_len=cfg.max_seq_len)
    collate_fn = _make_collate_fn(tokenizer.pad_id)
    train_lengths = [len(item[0]) for item in train_ds.items]
    val_lengths = [len(item[0]) for item in val_ds.items]
    val_batches = [
        sorted(range(len(val_lengths)), key=lambda idx: val_lengths[idx])[i : i + batch_size]
        for i in range(0, len(val_lengths), batch_size)
    ]
    val_loader = DataLoader(val_ds, batch_sampler=val_batches, collate_fn=collate_fn)

    model = MicroSQLTransformerTorch(cfg).to(device)
    param_count = model.count_parameters()
    print(
        f"[MicroSQL-LLM] Initialized {cfg.model_name} ({param_count:,} params, vocab={cfg.vocab_size}) "
        f"on {device} ({torch.get_num_threads()} CPU threads).",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    steps_per_epoch = max(1, math.ceil(len(train_ds) / batch_size))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    issue_pos_weight = torch.full((cfg.num_issues,), 2.0, device=device)
    batch_rng = np.random.default_rng(seed)

    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_lm = 0.0
        steps = 0
        epoch_batches = _make_bucketed_batches(train_lengths, batch_size=batch_size, rng=batch_rng)
        train_loader = DataLoader(train_ds, batch_sampler=epoch_batches, collate_fn=collate_fn)

        for (
            input_ids,
            labels,
            lm_weights,
            _comp_mask,
            _gen_comp_mask,
            aux_mask,
            _aux_valid,
            dialect_ids,
            issue_vecs,
            supervise_di,
            val_labels,
            val_valid,
            _is_raw,
        ) in train_loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            lm_weights = lm_weights.to(device)
            aux_mask = aux_mask.to(device)
            dialect_ids = dialect_ids.to(device)
            issue_vecs = issue_vecs.to(device)
            supervise_di = supervise_di.to(device)
            val_labels = val_labels.to(device)
            val_valid = val_valid.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids, attention_mask=aux_mask)

            lm_loss = _weighted_lm_loss(out["lm_logits"], labels, lm_weights)

            di_mask = supervise_di > 0.5
            if di_mask.any():
                d_loss = F.cross_entropy(out["dialect_logits"][di_mask], dialect_ids[di_mask])
                i_loss = F.binary_cross_entropy_with_logits(
                    out["issue_logits"][di_mask],
                    issue_vecs[di_mask],
                    pos_weight=issue_pos_weight,
                )
            else:
                d_loss = torch.tensor(0.0, device=device)
                i_loss = torch.tensor(0.0, device=device)

            vmask = val_valid > 0.5
            if "validity_logits" in out and vmask.any():
                v_loss = F.binary_cross_entropy_with_logits(out["validity_logits"][vmask], val_labels[vmask])
            else:
                v_loss = torch.tensor(0.0, device=device)

            loss = lm_loss + 0.30 * d_loss + 0.55 * i_loss + 0.40 * v_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            running_lm += float(lm_loss.item())
            steps += 1

        val_stats = evaluate_model(model, val_loader, device)
        ep_stat = {
            "epoch": epoch,
            "train_total_loss": round(running_loss / max(1, steps), 4),
            "train_lm_loss": round(running_lm / max(1, steps), 4),
            **val_stats,
        }
        history.append(ep_stat)
        print(
            f"  Epoch {epoch}/{epochs} | train_lm={ep_stat['train_lm_loss']:.4f} "
            f"| val_comp_lm={ep_stat['val_completion_lm_loss']:.4f} | val_comp_ppl={ep_stat['val_completion_perplexity']:.2f} "
            f"| raw_d_acc={ep_stat['val_raw_dialect_accuracy']:.3f} | raw_i_f1={ep_stat['val_raw_issue_f1']:.3f} "
            f"| val_acc={ep_stat['val_validity_accuracy']:.3f} | val_f1={ep_stat['val_validity_f1']:.3f}",
            flush=True,
        )

    cfg.save(out_dir / "config.json")
    tokenizer.save(out_dir / "tokenizer.json")
    export_stats = export_quantized_npz(model, out_dir / "micro_sql_llm.npz")

    # Verify PyTorch FP32 vs Pure-NumPy INT8 quantized parity
    engine = MicroSQLInferenceEngine.load(out_dir)
    probe_prompt = tokenizer.format_prompt("optimize", "oracle", "SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC")
    probe_ids = tokenizer.encode(probe_prompt, add_bos=True)
    model.eval()
    with torch.no_grad():
        pt_logits = model(torch.tensor([probe_ids], dtype=torch.long, device=device))["lm_logits"][0, -1].cpu().numpy()
    _, np_logits_seq, _ = engine._forward_step(probe_ids)
    np_logits = np_logits_seq[-1]
    cosine_sim = float(
        np.dot(pt_logits, np_logits) / (np.linalg.norm(pt_logits) * np.linalg.norm(np_logits) + 1e-8)
    )
    top1_match = bool(int(np.argmax(pt_logits)) == int(np.argmax(np_logits)))

    # Evaluate retrained INT8 pure-NumPy engine on frozen held-out benchmark
    heldout_eval: dict[str, Any] = {}
    if (cdir / "heldout_test.jsonl").exists():
        print("[MicroSQL-LLM] Evaluating retrained INT8 model on frozen held-out benchmark...", flush=True)
        bench = build_frozen_heldout_benchmark(cache_dir=cdir)
        heldout_eval = evaluate_heldout_benchmark(engine, bench)

    train_seconds = round(time.perf_counter() - t_start, 2)
    metrics: dict[str, Any] = {
        "model_name": cfg.model_name,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "epochs": epochs,
        "train_seconds": train_seconds,
        "param_count": param_count,
        "fp32_bytes": export_stats["fp32_bytes"],
        "quantized_disk_bytes": export_stats["quantized_disk_bytes"],
        "compression_ratio": export_stats["compression_ratio"],
        "final_val_lm_loss": history[-1]["val_lm_loss"],
        "final_val_perplexity": history[-1]["val_perplexity"],
        "final_val_completion_lm_loss": history[-1]["val_completion_lm_loss"],
        "final_val_completion_perplexity": history[-1]["val_completion_perplexity"],
        "final_val_dialect_accuracy": history[-1]["val_dialect_accuracy"],
        "final_val_raw_dialect_accuracy": history[-1]["val_raw_dialect_accuracy"],
        "final_val_issue_accuracy": history[-1]["val_issue_accuracy"],
        "final_val_raw_issue_f1": history[-1]["val_raw_issue_f1"],
        "final_val_validity_accuracy": history[-1]["val_validity_accuracy"],
        "final_val_validity_f1": history[-1]["val_validity_f1"],
        "fp32_vs_int8_cosine_similarity": round(cosine_sim, 5),
        "fp32_vs_int8_top1_match": top1_match,
        "heldout_benchmark": heldout_eval,
        "baseline_heldout_benchmark": baseline_eval,
        "history": history,
    }
    if baseline_eval and heldout_eval:
        metrics["heldout_comparison"] = {
            "baseline_generate_completion_ppl": baseline_eval.get("generate_completion_perplexity"),
            "retrained_generate_completion_ppl": heldout_eval.get("generate_completion_perplexity"),
            "baseline_generate_ast_schema_pass_rate": baseline_eval.get("generate_ast_schema_pass_rate"),
            "retrained_generate_ast_schema_pass_rate": heldout_eval.get("generate_ast_schema_pass_rate"),
            "ast_schema_pass_rate_delta_pp": round(
                (heldout_eval["generate_ast_schema_pass_rate"] - baseline_eval["generate_ast_schema_pass_rate"]) * 100.0,
                2,
            ),
            "baseline_raw_dialect_accuracy": baseline_eval.get("raw_dialect_accuracy"),
            "retrained_raw_dialect_accuracy": heldout_eval.get("raw_dialect_accuracy"),
            "baseline_raw_issue_f1": baseline_eval.get("raw_issue_f1"),
            "retrained_raw_issue_f1": heldout_eval.get("raw_issue_f1"),
            "baseline_validity_accuracy": baseline_eval.get("validity_accuracy"),
            "retrained_validity_accuracy": heldout_eval.get("validity_accuracy"),
            "baseline_validity_f1": baseline_eval.get("validity_f1"),
            "retrained_validity_f1": heldout_eval.get("validity_f1"),
        }

    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"[MicroSQL-LLM] Done in {train_seconds}s! Disk size: {export_stats['quantized_disk_bytes'] / 1024:.1f} KB "
        f"(compression {export_stats['compression_ratio']}x), FP32-vs-INT8 cos={cosine_sim:.5f}, top1_match={top1_match}",
        flush=True,
    )
    if heldout_eval:
        print(f"[MicroSQL-LLM] Held-out benchmark: {json.dumps(heldout_eval)}", flush=True)
    return metrics


def train_multicycle_micro_sql_llm(
    output_dir: str | Path = "models",
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    batch_size: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Run multi-cycle curriculum training on expanded 6-dataset zero-leakage corpus with full metrics logging."""
    t_total_start = time.perf_counter()
    torch.set_num_threads(min(12, os.cpu_count() or 8))
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cdir = Path(cache_dir)

    baseline_087m_path = out_dir / "baseline_eval.json"
    baseline_v1_4m_path = out_dir / "baseline_v1_4m_eval.json"
    baseline_087m = json.loads(baseline_087m_path.read_text(encoding="utf-8")) if baseline_087m_path.exists() else None
    baseline_v1_4m_full = json.loads(baseline_v1_4m_path.read_text(encoding="utf-8")) if baseline_v1_4m_path.exists() else None
    baseline_v1_4m = (baseline_v1_4m_full or {}).get("heldout_benchmark") if baseline_v1_4m_full else None

    # Warm-start from existing 4.0M v1 checkpoint & tokenizer if present
    cfg = MicroSQLConfig.load(out_dir / "config.json")
    cfg.model_name = "MicroSQL-LM-4.0M-INT8-v2"
    cfg.has_validity_head = True
    tokenizer = MicroSQLTokenizer.load(out_dir / "tokenizer.json")
    cfg.vocab_size = tokenizer.vocab_size

    model = MicroSQLTransformerTorch(cfg).to(device)
    npz_path = out_dir / "micro_sql_llm.npz"
    warm_started = False
    if npz_path.exists():
        load_weights_from_npz(model, npz_path)
        warm_started = True
        print(f"[MicroSQL-LLM v2] Warm-started FP32 weights from {npz_path} ({model.count_parameters():,} params).", flush=True)

    param_count = model.count_parameters()
    collate_fn = _make_collate_fn(tokenizer.pad_id)

    # Fixed multi-dataset validation loader for consistent cycle-to-cycle evaluation
    print("[MicroSQL-LLM v2] Building fixed multi-dataset validation split (3,000 samples)...", flush=True)
    val_samples = build_validation_samples(num_samples=3000, seed=seed + 1, cache_dir=cdir)
    val_ds = SQLTorchDataset(val_samples, tokenizer, max_seq_len=cfg.max_seq_len)
    val_lengths = [len(item[0]) for item in val_ds.items]
    val_batches = [
        sorted(range(len(val_lengths)), key=lambda idx: val_lengths[idx])[i : i + batch_size]
        for i in range(0, len(val_lengths), batch_size)
    ]
    val_loader = DataLoader(val_ds, batch_sampler=val_batches, collate_fn=collate_fn)

    pre_val_stats = evaluate_model(model, val_loader, device)
    print(
        f"[MicroSQL-LLM v2] Pre-Cycle-2 Val (4.0M v1 warm-start): "
        f"val_lm={pre_val_stats['val_lm_loss']:.4f}, val_comp_ppl={pre_val_stats['val_completion_perplexity']:.3f}, "
        f"val_gen_ppl={pre_val_stats['val_generate_completion_perplexity']:.3f}, "
        f"raw_d={pre_val_stats['val_raw_dialect_accuracy']:.4f}, raw_i_f1={pre_val_stats['val_raw_issue_f1']:.4f}, "
        f"val_acc={pre_val_stats['val_validity_accuracy']:.4f}",
        flush=True,
    )

    cycle_specs = [
        {
            "cycle": 2,
            "name": "multi_dataset_broad_expansion",
            "samples": 32000,
            "epochs": 3,
            "lr_peak": 6.0e-4,
            "lr_min": 1.0e-4,
            "warmup_ratio": 0.08,
            "slice_index": 0,
            "generate_pub_ratio": 0.58,
            "understand_pub_ratio": 0.06,
            "raw_validity_ratio": 0.05,
            "cond_validate_ratio": 0.09,
            "complex_boost": 0.0,
            "diverse_source_ratio": 0.24,
            "prompt_lm_weight": 0.12,
        },
        {
            "cycle": 3,
            "name": "complex_sql_and_multidialect_curriculum",
            "samples": 32000,
            "epochs": 3,
            "lr_peak": 3.0e-4,
            "lr_min": 4.0e-5,
            "warmup_ratio": 0.08,
            "slice_index": 1,
            "generate_pub_ratio": 0.60,
            "understand_pub_ratio": 0.05,
            "raw_validity_ratio": 0.05,
            "cond_validate_ratio": 0.09,
            "complex_boost": 0.20,
            "diverse_source_ratio": 0.26,
            "prompt_lm_weight": 0.10,
        },
        {
            "cycle": 4,
            "name": "precision_polish_and_calibration",
            "samples": 24000,
            "epochs": 2,
            "lr_peak": 1.0e-4,
            "lr_min": 1.0e-5,
            "warmup_ratio": 0.10,
            "slice_index": 2,
            "generate_pub_ratio": 0.58,
            "understand_pub_ratio": 0.05,
            "raw_validity_ratio": 0.06,
            "cond_validate_ratio": 0.10,
            "complex_boost": 0.10,
            "diverse_source_ratio": 0.22,
            "prompt_lm_weight": 0.08,
        },
    ]

    issue_pos_weight = torch.full((cfg.num_issues,), 2.0, device=device)
    batch_rng = np.random.default_rng(seed + 200)

    # Preserve Cycle 1 summary from v1 snapshot if available
    cycle_summaries: list[dict[str, Any]] = []
    if baseline_v1_4m_full:
        cycle_summaries.append(
            {
                "cycle": 1,
                "name": "v1_baseline_gretelai_bmc2",
                "samples": baseline_v1_4m_full.get("train_samples", 27000),
                "epochs": baseline_v1_4m_full.get("epochs", 6),
                "lr_peak": 1.5e-3,
                "lr_min": 7.5e-5,
                "cycle_seconds": baseline_v1_4m_full.get("train_seconds", 0.0),
                "final_val_lm_loss": baseline_v1_4m_full.get("final_val_lm_loss"),
                "final_val_completion_perplexity": baseline_v1_4m_full.get("final_val_completion_perplexity"),
                "final_val_raw_dialect_accuracy": baseline_v1_4m_full.get("final_val_raw_dialect_accuracy"),
                "final_val_raw_issue_f1": baseline_v1_4m_full.get("final_val_raw_issue_f1"),
                "final_val_validity_accuracy": baseline_v1_4m_full.get("final_val_validity_accuracy"),
                "final_val_validity_f1": baseline_v1_4m_full.get("final_val_validity_f1"),
            }
        )

    history: list[dict[str, Any]] = []
    cumulative_epoch = int((baseline_v1_4m_full or {}).get("epochs", 0)) if warm_started else 0
    total_fresh_train_samples = 0

    best_score = float("inf")
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_epoch_meta: dict[str, Any] = {}

    for spec in cycle_specs:
        c_num = spec["cycle"]
        c_name = spec["name"]
        c_t0 = time.perf_counter()
        print(
            f"\n[MicroSQL-LLM v2] === Starting Cycle {c_num}: {c_name} "
            f"({spec['samples']} fresh samples x {spec['epochs']} epochs, peak_lr={spec['lr_peak']}) ===",
            flush=True,
        )

        train_samples = build_cycle_train_samples(
            num_samples=spec["samples"],
            seed=seed + c_num * 17,
            cache_dir=cdir,
            slice_index=spec["slice_index"],
            generate_pub_ratio=spec["generate_pub_ratio"],
            understand_pub_ratio=spec["understand_pub_ratio"],
            raw_validity_ratio=spec["raw_validity_ratio"],
            cond_validate_ratio=spec["cond_validate_ratio"],
            complex_boost=spec["complex_boost"],
            diverse_source_ratio=spec["diverse_source_ratio"],
        )
        total_fresh_train_samples += len(train_samples)
        train_ds = SQLTorchDataset(
            train_samples,
            tokenizer,
            max_seq_len=cfg.max_seq_len,
            prompt_lm_weight=spec["prompt_lm_weight"],
        )
        train_lengths = [len(item[0]) for item in train_ds.items]

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=spec["lr_peak"],
            weight_decay=0.01,
            betas=(0.9, 0.95),
        )
        steps_per_epoch = max(1, math.ceil(len(train_ds) / batch_size))
        total_steps = max(1, spec["epochs"] * steps_per_epoch)
        warmup_steps = max(1, int(spec["warmup_ratio"] * total_steps))
        min_ratio = spec["lr_min"] / max(1e-12, spec["lr_peak"])

        def make_lr_lambda(w_steps: int, t_steps: int, m_ratio: float):
            def _fn(step: int) -> float:
                if step < w_steps:
                    return float(step + 1) / float(w_steps)
                progress = float(step - w_steps) / float(max(1, t_steps - w_steps))
                return m_ratio + (1.0 - m_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

            return _fn

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=make_lr_lambda(warmup_steps, total_steps, min_ratio)
        )

        cycle_last_stats: dict[str, Any] = {}
        for ep_in_cycle in range(1, spec["epochs"] + 1):
            ep_t0 = time.perf_counter()
            cumulative_epoch += 1
            model.train()
            running_loss = 0.0
            running_lm = 0.0
            steps = 0
            epoch_batches = _make_bucketed_batches(train_lengths, batch_size=batch_size, rng=batch_rng)
            train_loader = DataLoader(train_ds, batch_sampler=epoch_batches, collate_fn=collate_fn)

            for (
                input_ids,
                labels,
                lm_weights,
                _comp_mask,
                _gen_comp_mask,
                aux_mask,
                _aux_valid,
                dialect_ids,
                issue_vecs,
                supervise_di,
                val_labels,
                val_valid,
                _is_raw,
            ) in train_loader:
                input_ids = input_ids.to(device)
                labels = labels.to(device)
                lm_weights = lm_weights.to(device)
                aux_mask = aux_mask.to(device)
                dialect_ids = dialect_ids.to(device)
                issue_vecs = issue_vecs.to(device)
                supervise_di = supervise_di.to(device)
                val_labels = val_labels.to(device)
                val_valid = val_valid.to(device)

                optimizer.zero_grad(set_to_none=True)
                out = model(input_ids, attention_mask=aux_mask)

                lm_loss = _weighted_lm_loss(out["lm_logits"], labels, lm_weights)

                di_mask = supervise_di > 0.5
                if di_mask.any():
                    d_loss = F.cross_entropy(out["dialect_logits"][di_mask], dialect_ids[di_mask])
                    i_loss = F.binary_cross_entropy_with_logits(
                        out["issue_logits"][di_mask],
                        issue_vecs[di_mask],
                        pos_weight=issue_pos_weight,
                    )
                else:
                    d_loss = torch.tensor(0.0, device=device)
                    i_loss = torch.tensor(0.0, device=device)

                vmask = val_valid > 0.5
                if "validity_logits" in out and vmask.any():
                    v_loss = F.binary_cross_entropy_with_logits(out["validity_logits"][vmask], val_labels[vmask])
                else:
                    v_loss = torch.tensor(0.0, device=device)

                loss = lm_loss + 0.30 * d_loss + 0.55 * i_loss + 0.45 * v_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                running_loss += float(loss.item())
                running_lm += float(lm_loss.item())
                steps += 1

            ep_seconds = round(time.perf_counter() - ep_t0, 2)
            lr_end = float(optimizer.param_groups[0]["lr"])
            val_stats = evaluate_model(model, val_loader, device)
            ep_stat: dict[str, Any] = {
                "cycle": c_num,
                "cycle_name": c_name,
                "epoch_in_cycle": ep_in_cycle,
                "epoch": cumulative_epoch,
                "lr_peak": spec["lr_peak"],
                "lr_end": round(lr_end, 7),
                "epoch_seconds": ep_seconds,
                "train_total_loss": round(running_loss / max(1, steps), 4),
                "train_lm_loss": round(running_lm / max(1, steps), 4),
                **val_stats,
            }
            history.append(ep_stat)
            cycle_last_stats = ep_stat
            print(
                f"  [C{c_num} E{ep_in_cycle}/{spec['epochs']} | Cum E{cumulative_epoch}] "
                f"{ep_seconds:.1f}s | lr={lr_end:.2e} | train_lm={ep_stat['train_lm_loss']:.4f} "
                f"| val_comp_ppl={ep_stat['val_completion_perplexity']:.3f} "
                f"| val_gen_ppl={ep_stat['val_generate_completion_perplexity']:.3f} "
                f"| raw_d={ep_stat['val_raw_dialect_accuracy']:.4f} "
                f"| raw_i_f1={ep_stat['val_raw_issue_f1']:.4f} "
                f"| val_acc={ep_stat['val_validity_accuracy']:.4f} | val_f1={ep_stat['val_validity_f1']:.4f}",
                flush=True,
            )

            # Track best validation checkpoint strictly on validation split
            heads_ok = (
                ep_stat["val_raw_dialect_accuracy"] >= 0.995
                and ep_stat["val_raw_issue_f1"] >= 0.995
                and ep_stat["val_validity_accuracy"] >= 0.990
            )
            score = ep_stat["val_generate_completion_lm_loss"]
            if (heads_ok and score < best_score) or best_state_dict is None:
                best_score = score
                best_state_dict = copy.deepcopy(model.state_dict())
                best_epoch_meta = {
                    "cycle": c_num,
                    "epoch_in_cycle": ep_in_cycle,
                    "cumulative_epoch": cumulative_epoch,
                    "val_generate_completion_lm_loss": score,
                    "val_generate_completion_perplexity": ep_stat["val_generate_completion_perplexity"],
                    "val_validity_accuracy": ep_stat["val_validity_accuracy"],
                }

        cycle_seconds = round(time.perf_counter() - c_t0, 2)
        cycle_summaries.append(
            {
                "cycle": c_num,
                "name": c_name,
                "samples": len(train_samples),
                "epochs": spec["epochs"],
                "lr_peak": spec["lr_peak"],
                "lr_min": spec["lr_min"],
                "cycle_seconds": cycle_seconds,
                "final_val_lm_loss": cycle_last_stats["val_lm_loss"],
                "final_val_completion_perplexity": cycle_last_stats["val_completion_perplexity"],
                "final_val_generate_completion_perplexity": cycle_last_stats["val_generate_completion_perplexity"],
                "final_val_raw_dialect_accuracy": cycle_last_stats["val_raw_dialect_accuracy"],
                "final_val_raw_issue_f1": cycle_last_stats["val_raw_issue_f1"],
                "final_val_validity_accuracy": cycle_last_stats["val_validity_accuracy"],
                "final_val_validity_f1": cycle_last_stats["val_validity_f1"],
            }
        )

    # Restore best validation state_dict before final INT8 export
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        print(f"[MicroSQL-LLM v2] Selected best validation checkpoint: {best_epoch_meta}", flush=True)

    final_val_stats = evaluate_model(model, val_loader, device)
    cfg.save(out_dir / "config.json")
    tokenizer.save(out_dir / "tokenizer.json")
    export_stats = export_quantized_npz(model, out_dir / "micro_sql_llm.npz")

    # Verify PyTorch FP32 vs Pure-NumPy INT8 quantized parity
    engine = MicroSQLInferenceEngine.load(out_dir)
    probe_prompt = tokenizer.format_prompt("optimize", "oracle", "SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC")
    probe_ids = tokenizer.encode(probe_prompt, add_bos=True)
    model.eval()
    with torch.no_grad():
        pt_logits = model(torch.tensor([probe_ids], dtype=torch.long, device=device))["lm_logits"][0, -1].cpu().numpy()
    _, np_logits_seq, _ = engine._forward_step(probe_ids)
    np_logits = np_logits_seq[-1]
    cosine_sim = float(
        np.dot(pt_logits, np_logits) / (np.linalg.norm(pt_logits) * np.linalg.norm(np_logits) + 1e-8)
    )
    top1_match = bool(int(np.argmax(pt_logits)) == int(np.argmax(np_logits)))

    # Evaluate enhanced INT8 pure-NumPy engine on exact frozen held-out benchmark
    heldout_eval: dict[str, Any] = {}
    if (cdir / "frozen_eval.json").exists() or (cdir / "heldout_test.jsonl").exists():
        print("[MicroSQL-LLM v2] Evaluating enhanced INT8 model on frozen held-out benchmark...", flush=True)
        bench = build_frozen_heldout_benchmark(cache_dir=cdir)
        heldout_eval = evaluate_heldout_benchmark(engine, bench)

    manifest_path = cdir / "dataset_manifest.json"
    dataset_sources = []
    if manifest_path.exists():
        m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        dataset_sources = sorted({a["repo_id"] for a in m_data.get("artifacts", [])})

    additional_train_seconds = round(time.perf_counter() - t_total_start, 2)
    prior_seconds = float((baseline_v1_4m_full or {}).get("train_seconds", 0.0)) if warm_started else 0.0
    total_cumulative_seconds = round(prior_seconds + additional_train_seconds, 2)

    metrics: dict[str, Any] = {
        "model_name": cfg.model_name,
        "warm_started_from": "MicroSQL-LM-4.0M-INT8" if warm_started else None,
        "dataset_sources": dataset_sources,
        "train_samples": total_fresh_train_samples,
        "cumulative_train_samples": total_fresh_train_samples + int((baseline_v1_4m_full or {}).get("train_samples", 0)),
        "val_samples": len(val_samples),
        "cycles_completed": len(cycle_summaries),
        "additional_epochs": sum(s["epochs"] for s in cycle_specs),
        "epochs": cumulative_epoch,
        "train_seconds": additional_train_seconds,
        "cumulative_train_seconds": total_cumulative_seconds,
        "param_count": param_count,
        "fp32_bytes": export_stats["fp32_bytes"],
        "quantized_disk_bytes": export_stats["quantized_disk_bytes"],
        "compression_ratio": export_stats["compression_ratio"],
        "selected_checkpoint": best_epoch_meta,
        "pre_cycle2_val_metrics": pre_val_stats,
        "final_val_lm_loss": final_val_stats["val_lm_loss"],
        "final_val_perplexity": final_val_stats["val_perplexity"],
        "final_val_completion_lm_loss": final_val_stats["val_completion_lm_loss"],
        "final_val_completion_perplexity": final_val_stats["val_completion_perplexity"],
        "final_val_generate_completion_lm_loss": final_val_stats["val_generate_completion_lm_loss"],
        "final_val_generate_completion_perplexity": final_val_stats["val_generate_completion_perplexity"],
        "final_val_dialect_accuracy": final_val_stats["val_dialect_accuracy"],
        "final_val_raw_dialect_accuracy": final_val_stats["val_raw_dialect_accuracy"],
        "final_val_issue_accuracy": final_val_stats["val_issue_accuracy"],
        "final_val_raw_issue_f1": final_val_stats["val_raw_issue_f1"],
        "final_val_validity_accuracy": final_val_stats["val_validity_accuracy"],
        "final_val_validity_f1": final_val_stats["val_validity_f1"],
        "fp32_vs_int8_cosine_similarity": round(cosine_sim, 5),
        "fp32_vs_int8_top1_match": top1_match,
        "heldout_benchmark": heldout_eval,
        "baseline_heldout_benchmark": baseline_087m,
        "baseline_v1_4m_heldout_benchmark": baseline_v1_4m,
        "cycles": cycle_summaries,
        "history": history,
    }

    if baseline_087m and heldout_eval:
        metrics["heldout_comparison"] = {
            "baseline_generate_completion_ppl": baseline_087m.get("generate_completion_perplexity"),
            "retrained_generate_completion_ppl": heldout_eval.get("generate_completion_perplexity"),
            "baseline_generate_ast_schema_pass_rate": baseline_087m.get("generate_ast_schema_pass_rate"),
            "retrained_generate_ast_schema_pass_rate": heldout_eval.get("generate_ast_schema_pass_rate"),
            "ast_schema_pass_rate_delta_pp": round(
                (heldout_eval["generate_ast_schema_pass_rate"] - baseline_087m["generate_ast_schema_pass_rate"]) * 100.0,
                2,
            ),
            "baseline_raw_dialect_accuracy": baseline_087m.get("raw_dialect_accuracy"),
            "retrained_raw_dialect_accuracy": heldout_eval.get("raw_dialect_accuracy"),
            "baseline_raw_issue_f1": baseline_087m.get("raw_issue_f1"),
            "retrained_raw_issue_f1": heldout_eval.get("raw_issue_f1"),
            "baseline_validity_accuracy": baseline_087m.get("validity_accuracy"),
            "retrained_validity_accuracy": heldout_eval.get("validity_accuracy"),
            "baseline_validity_f1": baseline_087m.get("validity_f1"),
            "retrained_validity_f1": heldout_eval.get("validity_f1"),
        }

    if baseline_v1_4m and heldout_eval:
        metrics["v1_to_v2_comparison"] = {
            "v1_generate_completion_loss": baseline_v1_4m.get("generate_completion_loss"),
            "v2_generate_completion_loss": heldout_eval.get("generate_completion_loss"),
            "v1_generate_completion_ppl": baseline_v1_4m.get("generate_completion_perplexity"),
            "v2_generate_completion_ppl": heldout_eval.get("generate_completion_perplexity"),
            "ppl_delta": round(
                heldout_eval["generate_completion_perplexity"] - baseline_v1_4m["generate_completion_perplexity"],
                3,
            ),
            "v1_generate_completion_token_accuracy": baseline_v1_4m.get("generate_completion_token_accuracy"),
            "v2_generate_completion_token_accuracy": heldout_eval.get("generate_completion_token_accuracy"),
            "token_accuracy_delta_pp": round(
                (heldout_eval["generate_completion_token_accuracy"] - baseline_v1_4m["generate_completion_token_accuracy"]) * 100.0,
                2,
            ),
            "v1_generate_ast_schema_pass_rate": baseline_v1_4m.get("generate_ast_schema_pass_rate"),
            "v2_generate_ast_schema_pass_rate": heldout_eval.get("generate_ast_schema_pass_rate"),
            "ast_schema_pass_rate_delta_pp": round(
                (heldout_eval["generate_ast_schema_pass_rate"] - baseline_v1_4m["generate_ast_schema_pass_rate"]) * 100.0,
                2,
            ),
            "v1_generate_basic_sql_pass_rate": baseline_v1_4m.get("generate_basic_sql_pass_rate"),
            "v2_generate_basic_sql_pass_rate": heldout_eval.get("generate_basic_sql_pass_rate"),
            "basic_sql_pass_rate_delta_pp": round(
                (heldout_eval["generate_basic_sql_pass_rate"] - baseline_v1_4m["generate_basic_sql_pass_rate"]) * 100.0,
                2,
            ),
            "v1_raw_dialect_accuracy": baseline_v1_4m.get("raw_dialect_accuracy"),
            "v2_raw_dialect_accuracy": heldout_eval.get("raw_dialect_accuracy"),
            "v1_raw_issue_f1": baseline_v1_4m.get("raw_issue_f1"),
            "v2_raw_issue_f1": heldout_eval.get("raw_issue_f1"),
            "v1_validity_accuracy": baseline_v1_4m.get("validity_accuracy"),
            "v2_validity_accuracy": heldout_eval.get("validity_accuracy"),
            "validity_accuracy_delta_pp": round(
                (heldout_eval["validity_accuracy"] - baseline_v1_4m["validity_accuracy"]) * 100.0,
                2,
            ),
            "v1_validity_f1": baseline_v1_4m.get("validity_f1"),
            "v2_validity_f1": heldout_eval.get("validity_f1"),
            "validity_f1_delta_pp": round(
                (heldout_eval["validity_f1"] - baseline_v1_4m["validity_f1"]) * 100.0,
                2,
            ),
        }

    if baseline_087m and baseline_v1_4m and heldout_eval:
        metrics["stage_progression"] = [
            {
                "stage": "stage_1_baseline_0.87m",
                "model_name": baseline_087m["model_name"],
                "parameters": baseline_087m["parameters"],
                "quantized_disk_bytes": baseline_087m["quantized_disk_bytes"],
                "generate_completion_perplexity": baseline_087m["generate_completion_perplexity"],
                "generate_completion_token_accuracy": baseline_087m["generate_completion_token_accuracy"],
                "generate_ast_schema_pass_rate": baseline_087m["generate_ast_schema_pass_rate"],
                "generate_basic_sql_pass_rate": baseline_087m["generate_basic_sql_pass_rate"],
                "raw_dialect_accuracy": baseline_087m["raw_dialect_accuracy"],
                "raw_issue_f1": baseline_087m["raw_issue_f1"],
                "validity_accuracy": baseline_087m["validity_accuracy"],
                "validity_f1": baseline_087m["validity_f1"],
            },
            {
                "stage": "stage_2_v1_4.0m",
                "model_name": baseline_v1_4m["model_name"],
                "parameters": baseline_v1_4m["parameters"],
                "quantized_disk_bytes": baseline_v1_4m["quantized_disk_bytes"],
                "generate_completion_perplexity": baseline_v1_4m["generate_completion_perplexity"],
                "generate_completion_token_accuracy": baseline_v1_4m["generate_completion_token_accuracy"],
                "generate_ast_schema_pass_rate": baseline_v1_4m["generate_ast_schema_pass_rate"],
                "generate_basic_sql_pass_rate": baseline_v1_4m["generate_basic_sql_pass_rate"],
                "raw_dialect_accuracy": baseline_v1_4m["raw_dialect_accuracy"],
                "raw_issue_f1": baseline_v1_4m["raw_issue_f1"],
                "validity_accuracy": baseline_v1_4m["validity_accuracy"],
                "validity_f1": baseline_v1_4m["validity_f1"],
            },
            {
                "stage": "stage_3_v2_4.0m_multicycle",
                "model_name": heldout_eval["model_name"],
                "parameters": heldout_eval["parameters"],
                "quantized_disk_bytes": heldout_eval["quantized_disk_bytes"],
                "generate_completion_perplexity": heldout_eval["generate_completion_perplexity"],
                "generate_completion_token_accuracy": heldout_eval["generate_completion_token_accuracy"],
                "generate_ast_schema_pass_rate": heldout_eval["generate_ast_schema_pass_rate"],
                "generate_basic_sql_pass_rate": heldout_eval["generate_basic_sql_pass_rate"],
                "raw_dialect_accuracy": heldout_eval["raw_dialect_accuracy"],
                "raw_issue_f1": heldout_eval["raw_issue_f1"],
                "validity_accuracy": heldout_eval["validity_accuracy"],
                "validity_f1": heldout_eval["validity_f1"],
            },
        ]

    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"\n[MicroSQL-LLM v2] Multi-cycle training finished in {additional_train_seconds}s! "
        f"Disk size: {export_stats['quantized_disk_bytes'] / 1024:.1f} KB "
        f"(compression {export_stats['compression_ratio']}x), FP32-vs-INT8 cos={cosine_sim:.5f}, top1_match={top1_match}",
        flush=True,
    )
    if heldout_eval:
        print(f"[MicroSQL-LLM v2] Frozen held-out benchmark: {json.dumps(heldout_eval)}", flush=True)
    if "v1_to_v2_comparison" in metrics:
        print(f"[MicroSQL-LLM v2] v1 -> v2 delta: {json.dumps(metrics['v1_to_v2_comparison'])}", flush=True)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train, evaluate, and quantize Micro-SQL-LLM")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--samples", type=int, default=30000)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--eval-baseline", action="store_true", help="Only evaluate existing baseline checkpoint")
    parser.add_argument("--multicycle", action="store_true", help="Run multi-cycle curriculum training from v1 checkpoint")
    args = parser.parse_args()
    if args.eval_baseline:
        evaluate_baseline_checkpoint(model_dir=args.output_dir, cache_dir=args.cache_dir)
    elif args.multicycle:
        train_multicycle_micro_sql_llm(
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            batch_size=max(32, args.batch_size),
        )
    else:
        train_micro_sql_llm(
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            num_samples=args.samples,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
