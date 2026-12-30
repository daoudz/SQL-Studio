"""Dialect definitions and dialect-specific SQL metadata for Oracle, Teradata, MSSQL, MySQL, and SQLite."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class SQLDialect(str, Enum):
    ORACLE = "oracle"
    TERADATA = "teradata"
    MSSQL = "mssql"
    MYSQL = "mysql"
    SQLITE = "sqlite"

    @classmethod
    def parse(cls, value: str | SQLDialect | None) -> SQLDialect:
        if isinstance(value, cls):
            return value
        if not value:
            return cls.MSSQL
        normalized = value.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
        aliases = {
            "oracle": cls.ORACLE,
            "oracledb": cls.ORACLE,
            "plsql": cls.ORACLE,
            "ora": cls.ORACLE,
            "teradata": cls.TERADATA,
            "td": cls.TERADATA,
            "bteq": cls.TERADATA,
            "mssql": cls.MSSQL,
            "sqlserver": cls.MSSQL,
            "tsql": cls.MSSQL,
            "microsoftsqlserver": cls.MSSQL,
            "mysql": cls.MYSQL,
            "mariadb": cls.MYSQL,
            "sqlite": cls.SQLITE,
            "sqlite3": cls.SQLITE,
        }
        if normalized not in aliases:
            raise ValueError(
                f"Unsupported SQL dialect: {value!r}. Supported: oracle, teradata, mssql, mysql, sqlite."
            )
        return aliases[normalized]


@dataclass(frozen=True)
class DialectProfile:
    dialect: SQLDialect
    display_name: str
    quote_chars: tuple[str, str]
    row_limit_style: str  # "fetch_first", "top", "limit"
    supports_qualify: bool
    supports_cte: bool
    supports_window_functions: bool
    supports_locking_modifier: bool
    current_timestamp_expr: str
    current_date_expr: str
    null_coalesce_fn: str
    string_concat_op: str
    signature_keywords: frozenset[str] = field(default_factory=frozenset)
    signature_functions: frozenset[str] = field(default_factory=frozenset)
    default_port: int = 0


DIALECT_PROFILES: dict[SQLDialect, DialectProfile] = {
    SQLDialect.ORACLE: DialectProfile(
        dialect=SQLDialect.ORACLE,
        display_name="Oracle Database",
        quote_chars=('"', '"'),
        row_limit_style="fetch_first",
        supports_qualify=False,
        supports_cte=True,
        supports_window_functions=True,
        supports_locking_modifier=False,
        current_timestamp_expr="SYSTIMESTAMP",
        current_date_expr="SYSDATE",
        null_coalesce_fn="NVL",
        string_concat_op="||",
        signature_keywords=frozenset(
            {
                "ROWNUM",
                "ROWID",
                "DUAL",
                "CONNECT",
                "PRIOR",
                "START",
                "MINUS",
                "VARCHAR2",
                "NUMBER",
                "PLS_INTEGER",
                "NOCOPY",
                "BULK",
                "SYSDATE",
                "SYSTIMESTAMP",
                "RETURNING",
                "PIVOT",
                "UNPIVOT",
                "FLASHBACK",
            }
        ),
        signature_functions=frozenset(
            {
                "NVL",
                "NVL2",
                "DECODE",
                "TO_DATE",
                "TO_CHAR",
                "TO_NUMBER",
                "LISTAGG",
                "TRUNC",
                "ADD_MONTHS",
                "MONTHS_BETWEEN",
                "REGEXP_LIKE",
                "SYS_CONTEXT",
            }
        ),
        default_port=1521,
    ),
    SQLDialect.TERADATA: DialectProfile(
        dialect=SQLDialect.TERADATA,
        display_name="Teradata Vantage",
        quote_chars=('"', '"'),
        row_limit_style="top",
        supports_qualify=True,
        supports_cte=True,
        supports_window_functions=True,
        supports_locking_modifier=True,
        current_timestamp_expr="CURRENT_TIMESTAMP",
        current_date_expr="CURRENT_DATE",
        null_coalesce_fn="COALESCE",
        string_concat_op="||",
        signature_keywords=frozenset(
            {
                "SEL",
                "QUALIFY",
                "LOCKING",
                "ACCESS",
                "VOLATILE",
                "MULTISET",
                "SAMPLE",
                "COLLECT",
                "STATISTICS",
                "STATS",
                "PRIMARY",
                "NOPI",
                "FALLBACK",
                "JOURNAL",
                "BT",
                "ET",
                "NAMED",
                "TITLE",
                "FORMAT",
            }
        ),
        signature_functions=frozenset(
            {
                "ZEROIFNULL",
                "NULLIFZERO",
                "HASHAMP",
                "HASHBUCKET",
                "HASHROW",
                "OREPLACE",
                "OTRANSLATE",
                "TD_DAY_OF_WEEK",
                "TD_MONTH_BEGIN",
                "STRTOK",
            }
        ),
        default_port=1025,
    ),
    SQLDialect.MSSQL: DialectProfile(
        dialect=SQLDialect.MSSQL,
        display_name="Microsoft SQL Server (T-SQL)",
        quote_chars=("[", "]"),
        row_limit_style="top",
        supports_qualify=False,
        supports_cte=True,
        supports_window_functions=True,
        supports_locking_modifier=False,
        current_timestamp_expr="SYSDATETIME()",
        current_date_expr="CAST(GETDATE() AS DATE)",
        null_coalesce_fn="ISNULL",
        string_concat_op="+",
        signature_keywords=frozenset(
            {
                "TOP",
                "NOLOCK",
                "UPDLOCK",
                "HOLDLOCK",
                "READPAST",
                "APPLY",
                "OPTION",
                "RECOMPILE",
                "MAXDOP",
                "NVARCHAR",
                "DATETIME2",
                "UNIQUEIDENTIFIER",
                "IDENTITY",
                "NOCOUNT",
                "GO",
                "OUTPUT",
                "OPENJSON",
                "FOR",
                "JSON",
            }
        ),
        signature_functions=frozenset(
            {
                "ISNULL",
                "GETDATE",
                "GETUTCDATE",
                "SYSDATETIME",
                "DATEADD",
                "DATEDIFF",
                "DATENAME",
                "DATEPART",
                "EOMONTH",
                "STRING_AGG",
                "TRY_CAST",
                "TRY_CONVERT",
                "CONVERT",
                "LEN",
                "CHARINDEX",
                "PATINDEX",
                "IIF",
                "FORMAT",
            }
        ),
        default_port=1433,
    ),
    SQLDialect.MYSQL: DialectProfile(
        dialect=SQLDialect.MYSQL,
        display_name="MySQL",
        quote_chars=("`", "`"),
        row_limit_style="limit",
        supports_qualify=False,
        supports_cte=True,
        supports_window_functions=True,
        supports_locking_modifier=False,
        current_timestamp_expr="NOW()",
        current_date_expr="CURDATE()",
        null_coalesce_fn="IFNULL",
        string_concat_op="CONCAT",
        signature_keywords=frozenset(
            {
                "LIMIT",
                "AUTO_INCREMENT",
                "UNSIGNED",
                "ENGINE",
                "INNODB",
                "STRAIGHT_JOIN",
                "DUPLICATE",
                "TINYINT",
                "MEDIUMINT",
                "ENUM",
                "SHOW",
                "DESCRIBE",
            }
        ),
        signature_functions=frozenset(
            {
                "IFNULL",
                "NOW",
                "CURDATE",
                "DATE_FORMAT",
                "STR_TO_DATE",
                "GROUP_CONCAT",
                "JSON_EXTRACT",
                "DATE_SUB",
                "DATE_ADD",
                "TIMESTAMPDIFF",
                "IF",
            }
        ),
        default_port=3306,
    ),
    SQLDialect.SQLITE: DialectProfile(
        dialect=SQLDialect.SQLITE,
        display_name="SQLite (Local Sandbox)",
        quote_chars=('"', '"'),
        row_limit_style="limit",
        supports_qualify=False,
        supports_cte=True,
        supports_window_functions=True,
        supports_locking_modifier=False,
        current_timestamp_expr="CURRENT_TIMESTAMP",
        current_date_expr="CURRENT_DATE",
        null_coalesce_fn="COALESCE",
        string_concat_op="||",
        signature_keywords=frozenset({"LIMIT", "AUTOINCREMENT", "PRAGMA", "GLOB", "WITHOUT"}),
        signature_functions=frozenset({"STRFTIME", "IFNULL", "SQLITE_VERSION", "TYPEOF", "GROUP_CONCAT"}),
        default_port=0,
    ),
}


def get_dialect_profile(dialect: str | SQLDialect) -> DialectProfile:
    return DIALECT_PROFILES[SQLDialect.parse(dialect)]
