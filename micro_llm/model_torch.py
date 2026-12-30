"""PyTorch Llama-Style Ultra-Compact Micro-SQL-LLM (RMSNorm, RoPE, GQA, SwiGLU, Tied Weights, INT8 Export)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from micro_llm.config import MicroSQLConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, freqs)  # (max_seq_len, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, n_heads, T, head_dim)
    # cos, sin: (T, head_dim // 2)
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.cat([out1, out2], dim=-1)


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: MicroSQLConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.wo(out)


class SwiGLUFFN(nn.Module):
    def __init__(self, cfg: MicroSQLConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: MicroSQLConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.ffn = SwiGLUFFN(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class MicroSQLTransformerTorch(nn.Module):
    """Ultra-compact decoder-only Transformer with tied embeddings and multi-task SQL heads."""

    def __init__(self, cfg: MicroSQLConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)

        # Auxiliary SQL intelligence heads trained jointly on shared Transformer representations
        self.dialect_head = nn.Linear(cfg.d_model, cfg.num_dialects, bias=True)
        self.issue_head = nn.Linear(cfg.d_model, cfg.num_issues, bias=True)
        self.validity_head = nn.Linear(cfg.d_model, 1, bias=True) if cfg.has_validity_head else None

        cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        x = self.tok_emb(input_ids)
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]

        for layer in self.layers:
            x = layer(x, cos, sin)

        h = self.final_norm(x)
        # Tied LM head
        lm_logits = F.linear(h, self.tok_emb.weight)

        # Masked mean pooling for dialect & anti-pattern heads
        if attention_mask is not None:
            mask_f = attention_mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        else:
            pooled = h.mean(dim=1)

        dialect_logits = self.dialect_head(pooled)
        issue_logits = self.issue_head(pooled)
        out: dict[str, torch.Tensor] = {
            "lm_logits": lm_logits,
            "dialect_logits": dialect_logits,
            "issue_logits": issue_logits,
        }
        if self.validity_head is not None:
            out["validity_logits"] = self.validity_head(pooled).squeeze(-1)
        return out


def quantize_per_channel_int8(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel INT8 quantization."""
    w = weight.astype(np.float32)
    max_abs = np.max(np.abs(w), axis=-1, keepdims=True)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scales), -127, 127).astype(np.int8)
    return q, scales.squeeze(-1)


def export_quantized_npz(model: MicroSQLTransformerTorch, output_path: str | Path) -> dict[str, Any]:
    """Export trained PyTorch model to a compact per-channel INT8 quantized .npz archive."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}

    state = model.state_dict()
    total_fp32_bytes = 0
    for name, tensor in state.items():
        arr = tensor.detach().cpu().numpy().astype(np.float32)
        total_fp32_bytes += arr.nbytes
        if arr.ndim == 2 and arr.size >= 512:
            q, s = quantize_per_channel_int8(arr)
            arrays[f"{name}.q"] = q
            arrays[f"{name}.s"] = s.astype(np.float16)
        else:
            arrays[name] = arr.astype(np.float32)

    np.savez_compressed(output_path, **arrays)
    disk_bytes = output_path.stat().st_size
    return {
        "output_path": str(output_path),
        "param_count": model.count_parameters(),
        "fp32_bytes": total_fp32_bytes,
        "quantized_disk_bytes": disk_bytes,
        "compression_ratio": round(total_fp32_bytes / max(1, disk_bytes), 2),
    }


def load_weights_from_npz(model: MicroSQLTransformerTorch, npz_path: str | Path) -> None:
    """Dequantize a per-channel INT8 .npz checkpoint back into FP32 PyTorch weights for continued training."""
    raw = np.load(Path(npz_path))
    keys = set(raw.files)
    state: dict[str, torch.Tensor] = {}
    for k in keys:
        if k.endswith(".q"):
            base = k[:-2]
            q = raw[k].astype(np.float32)
            s = raw[f"{base}.s"].astype(np.float32)
            arr = q * s[:, None]
            state[base] = torch.from_numpy(arr)
        elif k.endswith(".s"):
            continue
        else:
            state[k] = torch.from_numpy(raw[k].astype(np.float32))
    model.load_state_dict(state, strict=True)
