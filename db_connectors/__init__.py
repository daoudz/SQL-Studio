"""Enterprise Multi-Engine Database Connectivity Layer."""

from db_connectors.base import (
    BaseDBConnector,
    ColumnSchema,
    ConnectionConfig,
    ExplainPlanResult,
    QueryResult,
    SchemaMetadata,
    TableSchema,
)
from db_connectors.drivers import (
    MSSQLConnector,
    MySQLConnector,
    OracleConnector,
    TeradataConnector,
    create_connector,
    get_driver_diagnostics,
)
from db_connectors.manager import ConnectionManager
from db_connectors.pool import ConnectionPool, ConnectionPoolRegistry
from db_connectors.sandbox import SQLiteConnector, ensure_demo_database
from db_connectors.security import (
    ConfigValidationError,
    CredentialVault,
    GuardrailCheck,
    check_execution_guardrails,
    classify_db_error,
    escape_odbc_value,
    sanitize_error_message,
    validate_connection_config,
)

__all__ = [
    "BaseDBConnector",
    "ColumnSchema",
    "ConnectionConfig",
    "ExplainPlanResult",
    "QueryResult",
    "SchemaMetadata",
    "TableSchema",
    "OracleConnector",
    "MSSQLConnector",
    "MySQLConnector",
    "TeradataConnector",
    "create_connector",
    "get_driver_diagnostics",
    "ConnectionManager",
    "ConnectionPool",
    "ConnectionPoolRegistry",
    "SQLiteConnector",
    "ensure_demo_database",
    "ConfigValidationError",
    "CredentialVault",
    "GuardrailCheck",
    "check_execution_guardrails",
    "classify_db_error",
    "escape_odbc_value",
    "sanitize_error_message",
    "validate_connection_config",
]
