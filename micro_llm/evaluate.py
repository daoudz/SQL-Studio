"""Torch-Free Held-Out Benchmark & Training Evaluation for Micro-SQL-LLM.

Runs held-out evaluation on ``frozen_eval.json`` using only pure-NumPy
inference (``MicroSQLInferenceEngine``) and ``sql_engine`` — zero PyTorch and
zero FastAPI required at import or evaluation time.

Usage:
    python -m micro_llm.evaluate --bench data/hf_cache/frozen_eval.json --model-dir models
    python -m micro_llm.evaluate --bench data/hf_cache/frozen_eval.json --model-dir models --limit 20
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from micro_llm.config import ISSUE_LABELS
from micro_llm.inference import MicroSQLInferenceEngine
from sql_engine.parser import parse_sql
from sql_engine.validator import validate_sql

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader

    from micro_llm.model_torch import MicroSQLTransformerTorch

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = _REPO_ROOT / "data" / "hf_cache"
DEFAULT_BENCH_PATH = DEFAULT_CACHE_DIR / "frozen_eval.json"
DEFAULT_MODEL_DIR = _REPO_ROOT / "models"


def _default_bench_path() -> Path:
    if DEFAULT_BENCH_PATH.is_file():
        return DEFAULT_BENCH_PATH
    root_bench = _REPO_ROOT / "frozen_eval.json"
    if root_bench.is_file():
        return root_bench
    return DEFAULT_BENCH_PATH


def _default_model_dir() -> Path:
    if (DEFAULT_MODEL_DIR / "config.json").is_file():
        return DEFAULT_MODEL_DIR
    if (_REPO_ROOT / "config.json").is_file():
        return _REPO_ROOT
    return DEFAULT_MODEL_DIR


def _weighted_lm_loss(
    lm_logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    import torch.nn.functional as F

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
    """Evaluate a PyTorch MicroSQLTransformerTorch checkpoint on a validation DataLoader.

    Imports ``torch`` lazily inside the function body so importing
    ``micro_llm.evaluate`` remains strictly torch-free.
    """
    import torch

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


def load_benchmark(bench_path: str | Path) -> dict[str, Any]:
    """Load and validate a frozen held-out benchmark JSON file."""
    path = Path(bench_path)
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in benchmark file {path}: {exc}") from exc
    if not isinstance(data, dict) or "generate_samples" not in data or "classify_validate_samples" not in data:
        raise ValueError(
            f"Invalid benchmark format in {path}: expected JSON object with "
            "'generate_samples' and 'classify_validate_samples' lists."
        )
    if not isinstance(data["generate_samples"], list) or not isinstance(data["classify_validate_samples"], list):
        raise ValueError(
            f"Invalid benchmark format in {path}: 'generate_samples' and 'classify_validate_samples' must be lists."
        )
    return data


def _slice_cv_stratified(cv_samples: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Deterministically cap classify/validate samples while preserving representation across sample kinds."""
    if len(cv_samples) <= limit:
        return cv_samples

    buckets: dict[str, list[dict[str, Any]]] = {}
    for sample in cv_samples:
        kind = str(sample.get("kind", ""))
        buckets.setdefault(kind, []).append(sample)

    selected: list[dict[str, Any]] = []
    idx = 0
    bucket_lists = list(buckets.values())
    while len(selected) < limit:
        progressed = False
        for bucket in bucket_lists:
            if idx < len(bucket) and len(selected) < limit:
                selected.append(bucket[idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return selected


def evaluate_heldout_benchmark(
    engine: MicroSQLInferenceEngine,
    bench: dict[str, Any],
    limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate a pure-NumPy MicroSQLInferenceEngine on the frozen stratified held-out benchmark."""
    if limit is not None and (isinstance(limit, bool) or limit <= 0):
        raise ValueError(f"limit must be a positive integer, got {limit!r}")

    gen_samples = bench["generate_samples"]
    cv_samples = bench["classify_validate_samples"]
    if limit is not None:
        gen_samples = gen_samples[:limit]
        cv_samples = _slice_cv_stratified(cv_samples, limit)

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
        raw_val_acc = (
            round(sum(1 for t, p in zip(raw_v_true, raw_v_pred) if t == p) / len(raw_v_true), 4)
            if raw_v_true
            else None
        )
        cond_val_acc = (
            round(sum(1 for t, p in zip(cond_v_true, cond_v_pred) if t == p) / len(cond_v_true), 4)
            if cond_v_true
            else None
        )
    else:
        val_acc = None
        val_f1 = None
        raw_val_acc = None
        cond_val_acc = None

    parses_matches_schema = round(ast_schema_pass / max(1, len(gen_samples)), 4)
    basic_parses_matches_schema = round(basic_pass / max(1, basic_total), 4)
    return {
        "model_name": engine.cfg.model_name,
        "parameters": engine.cfg.estimated_param_count(),
        "quantized_disk_bytes": engine.disk_bytes,
        "generate_eval_count": len(gen_samples),
        "classify_validate_eval_count": len(cv_samples),
        "generate_completion_loss": round(avg_nll, 4),
        "generate_completion_perplexity": round(gen_ppl, 3),
        "generate_completion_token_accuracy": round(gen_tok_acc, 4),
        "Parses & Matches Schema (not execution accuracy)": parses_matches_schema,
        "Basic Parses & Matches Schema (not execution accuracy)": basic_parses_matches_schema,
        "generate_ast_schema_pass_rate": parses_matches_schema,
        "generate_basic_sql_pass_rate": basic_parses_matches_schema,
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
    frozen_path = cdir / "frozen_eval.json"
    if frozen_path.exists():
        bench = load_benchmark(frozen_path)
    else:
        from micro_llm.public_datasets import build_frozen_heldout_benchmark

        bench = build_frozen_heldout_benchmark(cache_dir=cdir)
    engine = MicroSQLInferenceEngine.load(mdir)
    res = evaluate_heldout_benchmark(engine, bench)
    out = Path(output_path) if output_path else (mdir / "baseline_eval.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[MicroSQL-LLM] Baseline held-out eval saved to {out}: {json.dumps(res)}", flush=True)
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate MicroSQL-LM (pure NumPy, zero PyTorch) on the frozen held-out benchmark."
    )
    parser.add_argument(
        "--bench",
        default=str(_default_bench_path()),
        help="Path to frozen_eval.json benchmark file (default: data/hf_cache/frozen_eval.json or repo-root frozen_eval.json)",
    )
    parser.add_argument(
        "--model-dir",
        default=str(_default_model_dir()),
        help="Directory containing config.json, tokenizer.json, and micro_sql_llm.npz (default: models or repo root)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on samples evaluated per split (generate and classify/validate) for quick runs",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional file path to also write the JSON evaluation metrics",
    )
    args = parser.parse_args(argv)

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive integer.")

    bench = load_benchmark(args.bench)
    engine = MicroSQLInferenceEngine.load(args.model_dir)
    res = evaluate_heldout_benchmark(engine, bench, limit=args.limit)
    payload = json.dumps(res, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
