"""Team Golden-Query Evaluation Harness & CI Regression Gate for MicroSQL-LLM."""

from evals.fixture_db import FIXTURE_SCHEMA, create_fixture_db
from evals.golden_sets import (
    ALL_GOLDEN_CASES,
    ORACLE_GOLDEN_CASES,
    TERADATA_GOLDEN_CASES,
    GoldenCase,
)

__all__ = [
    "FIXTURE_SCHEMA",
    "create_fixture_db",
    "GoldenCase",
    "ORACLE_GOLDEN_CASES",
    "TERADATA_GOLDEN_CASES",
    "ALL_GOLDEN_CASES",
]
