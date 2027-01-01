"""Enterprise Multi-Dialect SQL Engine (Oracle, Teradata, MSSQL, MySQL, SQLite)."""

from sql_engine.dialects import DIALECT_PROFILES, DialectProfile, SQLDialect, get_dialect_profile
from sql_engine.formatter import format_sql
from sql_engine.generator import DEFAULT_SCHEMA, generate_grounded_sql
from sql_engine.lexer import Token, TokenType, split_statements, strip_identifier_quotes, tokenize_sql
from sql_engine.optimizer import OptimizationChange, OptimizationResult, optimize_sql
from sql_engine.oracle_pack import (
    OracleExplainAnalysis,
    generate_oracle_sql,
    import_oracle_catalog,
    parameterize_oracle_literals,
    parse_oracle_explain_plan,
    review_oracle_sql,
)
from sql_engine.parser import JoinClause, ParsedQuery, TableRef, detect_dialect, parse_sql
from sql_engine.reviewer import ReviewFinding, ReviewReport, review_sql, understand_sql
from sql_engine.teradata_pack import (
    TeradataExplainAnalysis,
    generate_teradata_sql,
    import_teradata_catalog,
    parse_teradata_explain,
    review_teradata_sql,
)
from sql_engine.transpiler import TranspileResult, transpile_sql
from sql_engine.validator import ValidationIssue, ValidationResult, validate_sql

__all__ = [
    "SQLDialect",
    "DialectProfile",
    "DIALECT_PROFILES",
    "get_dialect_profile",
    "Token",
    "TokenType",
    "tokenize_sql",
    "split_statements",
    "strip_identifier_quotes",
    "TableRef",
    "JoinClause",
    "ParsedQuery",
    "parse_sql",
    "detect_dialect",
    "ValidationIssue",
    "ValidationResult",
    "validate_sql",
    "ReviewFinding",
    "ReviewReport",
    "review_sql",
    "understand_sql",
    "OptimizationChange",
    "OptimizationResult",
    "optimize_sql",
    "TranspileResult",
    "transpile_sql",
    "format_sql",
    "DEFAULT_SCHEMA",
    "generate_grounded_sql",
    "OracleExplainAnalysis",
    "import_oracle_catalog",
    "parameterize_oracle_literals",
    "generate_oracle_sql",
    "review_oracle_sql",
    "parse_oracle_explain_plan",
    "TeradataExplainAnalysis",
    "import_teradata_catalog",
    "generate_teradata_sql",
    "review_teradata_sql",
    "parse_teradata_explain",
]
