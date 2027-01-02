"""Execution-verified synthetic SQL training data generator (Phase 2 / Prompt 8)."""

from data_gen.dedupe import EvalLeakageFilter, LeakCheckResult, question_ngrams, schema_fingerprint
from data_gen.pipeline import run_generation_pipeline
from data_gen.real_ingest import (
    DevTestSplitViolationError,
    assert_no_dev_test_files,
    run_real_ingestion_pipeline,
)
from data_gen.schemas import (
    DOMAINS,
    DomainSpec,
    HierarchyInfo,
    create_domain_fixture_db,
    get_domain_catalog,
    sample_domain_schema,
)
from data_gen.templates import SyntheticCandidate, generate_candidates
from data_gen.verifier import VerificationOutcome, is_non_trivial_result, verify_sql_execution

__all__ = [
    "DOMAINS",
    "DevTestSplitViolationError",
    "DomainSpec",
    "EvalLeakageFilter",
    "HierarchyInfo",
    "LeakCheckResult",
    "SyntheticCandidate",
    "VerificationOutcome",
    "assert_no_dev_test_files",
    "create_domain_fixture_db",
    "generate_candidates",
    "get_domain_catalog",
    "is_non_trivial_result",
    "question_ngrams",
    "run_generation_pipeline",
    "run_real_ingestion_pipeline",
    "sample_domain_schema",
    "schema_fingerprint",
    "verify_sql_execution",
]
