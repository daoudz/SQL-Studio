"""Ultra-Compact Micro-SQL-LLM Package."""

from __future__ import annotations

from typing import Any

from micro_llm.config import DIALECT_LABELS, ISSUE_LABELS, MicroSQLConfig
from micro_llm.context_pack import (
    ColumnMeta,
    ContextPack,
    ForeignKeyEdge,
    SchemaCatalog,
    TableMeta,
    build_context_pack,
)
from micro_llm.inference import MicroSQLInferenceEngine
from micro_llm.repair import (
    ConfidenceAssessment,
    assess_confidence_and_abstain,
    reconcile_rationale,
    repair_sql_deterministic,
    run_repair_loop,
)
from micro_llm.sdk import MicroSQLClient
from micro_llm.service import MicroSQLLLMService
from micro_llm.tokenizer import MicroSQLTokenizer

_WORKFLOW_EXPORTS = frozenset(
    {"WorkflowAuditLog", "review_pr_sql_files", "migrate_oracle_teradata", "explain_slow_query"}
)


def __getattr__(name: str) -> Any:
    if name in _WORKFLOW_EXPORTS:
        from micro_llm import workflows

        return getattr(workflows, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DIALECT_LABELS",
    "ISSUE_LABELS",
    "MicroSQLConfig",
    "MicroSQLTokenizer",
    "MicroSQLInferenceEngine",
    "MicroSQLLLMService",
    "MicroSQLClient",
    "ColumnMeta",
    "TableMeta",
    "ForeignKeyEdge",
    "SchemaCatalog",
    "ContextPack",
    "build_context_pack",
    "ConfidenceAssessment",
    "repair_sql_deterministic",
    "run_repair_loop",
    "reconcile_rationale",
    "assess_confidence_and_abstain",
    "WorkflowAuditLog",
    "review_pr_sql_files",
    "migrate_oracle_teradata",
    "explain_slow_query",
]
