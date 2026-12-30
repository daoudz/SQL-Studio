"""Configuration for the Ultra-Compact Micro-SQL-LLM Transformer."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


DIALECT_LABELS: tuple[str, ...] = ("oracle", "teradata", "mssql", "mysql", "sqlite")

ISSUE_LABELS: tuple[str, ...] = (
    "select_star",
    "non_sargable",
    "not_in_subquery",
    "oracle_rownum_order",
    "oracle_outer_plus",
    "teradata_sel_or_lock",
    "mssql_nolock",
    "missing_where_dml",
    "leading_wildcard",
    "union_dedup",
)


@dataclass
class MicroSQLConfig:
    model_name: str = "MicroSQL-LM-4.0M-INT8-v2"
    vocab_size: int = 2560
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff: int = 512
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = True
    num_dialects: int = len(DIALECT_LABELS)
    num_issues: int = len(ISSUE_LABELS)
    has_validity_head: bool = False
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    unk_token_id: int = 3

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def estimated_param_count(self) -> int:
        emb = self.vocab_size * self.d_model
        lm_head = 0 if self.tie_embeddings else emb
        per_layer = (
            self.d_model * self.d_model  # wq
            + self.d_model * self.kv_dim  # wk
            + self.d_model * self.kv_dim  # wv
            + self.d_model * self.d_model  # wo
            + 3 * self.d_model * self.d_ff  # SwiGLU w_gate, w_up, w_down
            + 2 * self.d_model  # 2x RMSNorm
        )
        final_norm = self.d_model
        aux_heads = self.d_model * (self.num_dialects + self.num_issues) + self.num_dialects + self.num_issues
        if self.has_validity_head:
            aux_heads += self.d_model + 1
        return emb + lm_head + self.n_layers * per_layer + final_norm + aux_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> MicroSQLConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)
