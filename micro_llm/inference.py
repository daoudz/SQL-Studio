"""Zero-PyTorch Pure-NumPy INT8 Quantized Inference Engine for Micro-SQL-LLM with KV-Cache."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from micro_llm.config import DIALECT_LABELS, ISSUE_LABELS, MicroSQLConfig
from micro_llm.tokenizer import MicroSQLTokenizer


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * rms * weight


def _silu(x: np.ndarray) -> np.ndarray:
    # Numerically stable SiLU
    clipped = np.clip(x, -60.0, 60.0)
    return x / (1.0 + np.exp(-clipped))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _precompute_rope(head_dim: int, max_seq_len: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    freqs = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    positions = np.arange(max_seq_len, dtype=np.float32)
    angles = np.outer(positions, freqs)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    # x: (n_heads, T, head_dim); cos/sin: (T, head_dim // 2)
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos[None, :, :]
    s = sin[None, :, :]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


class MicroSQLInferenceEngine:
    """Loads INT8-quantized Micro-SQL-LLM weights and runs fast CPU inference in pure NumPy."""

    def __init__(
        self,
        config: MicroSQLConfig,
        tokenizer: MicroSQLTokenizer,
        weights: dict[str, np.ndarray],
        model_dir: Path | None = None,
        disk_bytes: int = 0,
        training_metrics: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = config
        self.tokenizer = tokenizer
        self.w = weights
        self.model_dir = model_dir
        self.disk_bytes = disk_bytes
        self.training_metrics = training_metrics or {}
        self.rope_cos, self.rope_sin = _precompute_rope(
            config.head_dim, config.max_seq_len, config.rope_theta
        )
        self.n_rep = config.n_heads // config.n_kv_heads
        self.scale = 1.0 / math.sqrt(config.head_dim)

    @classmethod
    def load(cls, model_dir: str | Path) -> MicroSQLInferenceEngine:
        mdir = Path(model_dir)
        if not (mdir / "config.json").exists() and (mdir / "models" / "config.json").exists():
            mdir = mdir / "models"
        cfg = MicroSQLConfig.load(mdir / "config.json")
        tok = MicroSQLTokenizer.load(mdir / "tokenizer.json")
        npz_path = mdir / "micro_sql_llm.npz"
        disk_bytes = npz_path.stat().st_size

        raw = np.load(npz_path)
        weights: dict[str, np.ndarray] = {}
        keys = set(raw.files)
        for k in list(keys):
            if k.endswith(".q"):
                base = k[:-2]
                q = raw[k].astype(np.float32)
                s = raw[f"{base}.s"].astype(np.float32)
                weights[base] = q * s[:, None]
            elif k.endswith(".s"):
                continue
            else:
                weights[k] = raw[k].astype(np.float32)

        metrics_path = mdir / "training_metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        return cls(
            config=cfg,
            tokenizer=tok,
            weights=weights,
            model_dir=mdir,
            disk_bytes=disk_bytes,
            training_metrics=metrics,
        )

    def _forward_step(
        self,
        token_ids: list[int],
        kv_cache: list[tuple[np.ndarray, np.ndarray]] | None = None,
        start_pos: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        """Forward pass returning (final_hidden_states [T, D], lm_logits [T, V], updated_kv_cache)."""
        cfg = self.cfg
        w = self.w
        ids = np.asarray(token_ids, dtype=np.int64)
        seq_len = len(ids)

        if start_pos + seq_len > cfg.max_seq_len:
            keep = cfg.max_seq_len - start_pos
            if keep <= 0:
                ids = ids[-cfg.max_seq_len :]
                start_pos = 0
                kv_cache = None
                seq_len = len(ids)
            else:
                ids = ids[:keep]
                seq_len = keep

        x = w["tok_emb.weight"][ids]  # (T, D)
        cos = self.rope_cos[start_pos : start_pos + seq_len]
        sin = self.rope_sin[start_pos : start_pos + seq_len]

        new_cache: list[tuple[np.ndarray, np.ndarray]] = []
        total_len = start_pos + seq_len

        for layer_idx in range(cfg.n_layers):
            p = f"layers.{layer_idx}"
            h = _rms_norm(x, w[f"{p}.attn_norm.weight"], cfg.rms_norm_eps)

            q = (h @ w[f"{p}.attn.wq.weight"].T).reshape(seq_len, cfg.n_heads, cfg.head_dim).transpose(1, 0, 2)
            k = (h @ w[f"{p}.attn.wk.weight"].T).reshape(seq_len, cfg.n_kv_heads, cfg.head_dim).transpose(1, 0, 2)
            v = (h @ w[f"{p}.attn.wv.weight"].T).reshape(seq_len, cfg.n_kv_heads, cfg.head_dim).transpose(1, 0, 2)

            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

            if kv_cache is not None:
                prev_k, prev_v = kv_cache[layer_idx]
                k = np.concatenate([prev_k, k], axis=1)
                v = np.concatenate([prev_v, v], axis=1)
            new_cache.append((k, v))

            if self.n_rep > 1:
                k_rep = np.repeat(k, self.n_rep, axis=0)
                v_rep = np.repeat(v, self.n_rep, axis=0)
            else:
                k_rep, v_rep = k, v

            scores = np.matmul(q, np.swapaxes(k_rep, -2, -1)) * self.scale  # (n_heads, T, total_len)
            if seq_len > 1:
                q_pos = np.arange(start_pos, total_len)[:, None]
                k_pos = np.arange(total_len)[None, :]
                mask = np.where(k_pos > q_pos, -1e9, 0.0).astype(np.float32)
                scores = scores + mask[None, :, :]

            attn = _softmax(scores, axis=-1)
            out = np.matmul(attn, v_rep)  # (n_heads, T, head_dim)
            out = out.transpose(1, 0, 2).reshape(seq_len, cfg.d_model)
            x = x + (out @ w[f"{p}.attn.wo.weight"].T)

            # SwiGLU FFN
            h_ff = _rms_norm(x, w[f"{p}.ffn_norm.weight"], cfg.rms_norm_eps)
            gate = _silu(h_ff @ w[f"{p}.ffn.w_gate.weight"].T)
            up = h_ff @ w[f"{p}.ffn.w_up.weight"].T
            x = x + ((gate * up) @ w[f"{p}.ffn.w_down.weight"].T)

        final_h = _rms_norm(x, w["final_norm.weight"], cfg.rms_norm_eps)
        lm_logits = final_h @ w["tok_emb.weight"].T
        return final_h, lm_logits, new_cache

    def _pool_sql_hidden(self, h: np.ndarray, token_ids: list[int]) -> np.ndarray:
        """Mean-pool hidden states strictly over the SQL input span (after <|in|> and before <|out|>, or after <|bos|> for raw SQL)."""
        n = len(token_ids)
        if n == 0:
            return np.mean(h, axis=0)
        in_id = self.tokenizer.token_to_id.get("<|in|>")
        out_id = self.tokenizer.token_to_id.get("<|out|>")
        start = 1 if (n > 1 and token_ids[0] == self.cfg.bos_token_id) else 0
        end = n
        if in_id is not None and in_id in token_ids:
            start = token_ids.index(in_id) + 1
            if out_id is not None and out_id in token_ids[start:]:
                end = token_ids.index(out_id, start)
            # Skip translate prefix like "[oracle->teradata] " ONLY on translate prompts
            translate_id = self.tokenizer.token_to_id.get("<|task:translate|>")
            if translate_id is not None and translate_id in token_ids[:start]:
                for idx in range(start, min(end, start + 12)):
                    tok_str = self.tokenizer.id_to_token[token_ids[idx]]
                    if "]" in tok_str:
                        start = idx + 1
                        break
        if end > start:
            return np.mean(h[start:end], axis=0)
        return np.mean(h, axis=0)

    def analyze_sequence(self, text: str) -> dict[str, Any]:
        """Run a single neural forward pass to classify SQL dialect, detect risk flags, and compute perplexity."""
        t0 = time.perf_counter()
        ids = self.tokenizer.encode(text, add_bos=True, add_eos=False, max_length=self.cfg.max_seq_len)
        if not ids:
            ids = [self.cfg.bos_token_id]
        h, lm_logits, _ = self._forward_step(ids)

        # Auxiliary heads on SQL-span mean-pooled hidden representation
        pooled = self._pool_sql_hidden(h, ids)
        d_logits = pooled @ self.w["dialect_head.weight"].T + self.w["dialect_head.bias"]
        d_probs = _softmax(d_logits)
        i_logits = pooled @ self.w["issue_head.weight"].T + self.w["issue_head.bias"]
        i_probs = _sigmoid(i_logits)

        validity_probability: float | None = None
        predicted_valid: bool | None = None
        if "validity_head.weight" in self.w and "validity_head.bias" in self.w:
            v_logit = float(
                np.dot(pooled, self.w["validity_head.weight"].reshape(-1))
                + self.w["validity_head.bias"].reshape(-1)[0]
            )
            v_prob = float(_sigmoid(np.asarray(v_logit, dtype=np.float32)))
            validity_probability = round(v_prob, 4)
            predicted_valid = bool(v_prob >= 0.5)

        # Compute sequence perplexity on input tokens
        ppl = 1.0
        if len(ids) >= 2:
            shift_logits = lm_logits[:-1]
            shift_targets = np.asarray(ids[1:], dtype=np.int64)
            log_probs = shift_logits - np.max(shift_logits, axis=-1, keepdims=True)
            log_probs = log_probs - np.log(np.sum(np.exp(log_probs), axis=-1, keepdims=True))
            nll = -np.mean(log_probs[np.arange(len(shift_targets)), shift_targets])
            ppl = float(math.exp(min(20.0, float(nll))))

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        dialect_scores = {DIALECT_LABELS[i]: round(float(d_probs[i]), 4) for i in range(len(DIALECT_LABELS))}
        top_dialect = max(dialect_scores, key=lambda k: dialect_scores[k])
        issue_scores = {ISSUE_LABELS[i]: round(float(i_probs[i]), 4) for i in range(len(ISSUE_LABELS))}
        flagged_issues = [k for k, v in issue_scores.items() if v >= 0.45]

        return {
            "predicted_dialect": top_dialect,
            "dialect_probabilities": dialect_scores,
            "issue_probabilities": issue_scores,
            "flagged_issues": flagged_issues,
            "validity_probability": validity_probability,
            "predicted_valid": predicted_valid,
            "token_count": len(ids),
            "perplexity": round(ppl, 3),
            "latency_ms": latency_ms,
        }

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 80,
        temperature: float = 0.0,
        top_p: float = 0.9,
        seed: int | None = None,
        constrained_decoder: Any | None = None,
    ) -> dict[str, Any]:
        """Autoregressive KV-cached neural generation with greedy, nucleus, or constrained decoding."""
        t0 = time.perf_counter()
        if constrained_decoder is not None:
            constrained_decoder.reset()
        max_prompt_len = max(8, self.cfg.max_seq_len - 8)
        full_prompt_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        if len(full_prompt_ids) > max_prompt_len:
            out_tok_id = self.tokenizer.token_to_id.get("<|out|>")
            if out_tok_id is not None and full_prompt_ids[-1] == out_tok_id:
                prompt_ids = full_prompt_ids[: max_prompt_len - 1] + [out_tok_id]
            else:
                prompt_ids = full_prompt_ids[:max_prompt_len]
        else:
            prompt_ids = full_prompt_ids
        if not prompt_ids:
            prompt_ids = [self.cfg.bos_token_id]

        # Prefill phase
        h, logits, kv_cache = self._forward_step(prompt_ids, kv_cache=None, start_pos=0)
        pooled = self._pool_sql_hidden(h, prompt_ids)
        d_probs = _softmax(pooled @ self.w["dialect_head.weight"].T + self.w["dialect_head.bias"])
        i_probs = _sigmoid(pooled @ self.w["issue_head.weight"].T + self.w["issue_head.bias"])

        rng = np.random.default_rng(seed)
        generated: list[int] = []
        next_logits = logits[-1]
        cur_pos = len(prompt_ids)
        max_steps = min(max_new_tokens, self.cfg.max_seq_len - cur_pos)

        for step_idx in range(max_steps):
            remaining = max_steps - step_idx
            if constrained_decoder is not None:
                next_id, _ = constrained_decoder.select_next_token(
                    next_logits,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                    remaining_steps=remaining,
                )
            elif temperature <= 1e-5:
                next_id = int(np.argmax(next_logits))
            else:
                scaled = next_logits / temperature
                probs = _softmax(scaled)
                sorted_idx = np.argsort(probs)[::-1]
                cum = np.cumsum(probs[sorted_idx])
                cutoff = int(np.searchsorted(cum, top_p)) + 1
                top_idx = sorted_idx[: max(1, cutoff)]
                top_probs = probs[top_idx]
                top_probs = top_probs / np.sum(top_probs)
                next_id = int(rng.choice(top_idx, p=top_probs))

            if next_id == self.cfg.eos_token_id or next_id == self.cfg.pad_token_id:
                break
            if constrained_decoder is not None:
                constrained_decoder.step_token(next_id, remaining_steps=remaining)
            generated.append(next_id)
            if cur_pos >= self.cfg.max_seq_len - 1:
                break
            _, step_logits, kv_cache = self._forward_step([next_id], kv_cache=kv_cache, start_pos=cur_pos)
            next_logits = step_logits[-1]
            cur_pos += 1

        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        result: dict[str, Any] = {
            "text": text,
            "generated_tokens": len(generated),
            "prompt_tokens": len(prompt_ids),
            "latency_ms": latency_ms,
            "dialect_probabilities": {DIALECT_LABELS[i]: round(float(d_probs[i]), 4) for i in range(len(DIALECT_LABELS))},
            "issue_probabilities": {ISSUE_LABELS[i]: round(float(i_probs[i]), 4) for i in range(len(ISSUE_LABELS))},
            "constrained_decoding": constrained_decoder is not None,
        }
        if constrained_decoder is not None:
            result["constrained_steps"] = int(constrained_decoder.constrained_steps)
            result["mask_time_ms"] = round(float(constrained_decoder.mask_time_ms), 2)
        return result

    def model_info(self) -> dict[str, Any]:
        param_count = self.cfg.estimated_param_count()
        fp32_bytes = param_count * 4
        return {
            "model_name": self.cfg.model_name,
            "architecture": "Llama-style Decoder-Only Micro-Transformer (RMSNorm + RoPE + GQA + SwiGLU + Tied Embeddings + Multi-Task SQL Heads)",
            "parameters": param_count,
            "parameters_millions": round(param_count / 1_000_000, 4),
            "vocab_size": self.cfg.vocab_size,
            "d_model": self.cfg.d_model,
            "n_layers": self.cfg.n_layers,
            "n_heads": self.cfg.n_heads,
            "n_kv_heads": self.cfg.n_kv_heads,
            "d_ff": self.cfg.d_ff,
            "max_seq_len": self.cfg.max_seq_len,
            "quantization": "INT8 per-channel symmetric + compressed .npz",
            "fp32_size_kb": round(fp32_bytes / 1024, 2),
            "quantized_disk_bytes": self.disk_bytes,
            "quantized_disk_kb": round(self.disk_bytes / 1024, 2),
            "quantized_disk_mb": round(self.disk_bytes / (1024 * 1024), 4),
            "compression_ratio": round(fp32_bytes / max(1, self.disk_bytes), 2),
            "inference_runtime": "Pure NumPy (Zero-PyTorch, CPU KV-Cache)",
            "supported_dialects": list(DIALECT_LABELS),
            "supported_issue_detectors": list(ISSUE_LABELS),
            "has_validity_head": bool("validity_head.weight" in self.w),
            "training_metrics": self.training_metrics,
        }
