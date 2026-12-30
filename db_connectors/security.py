"""Credential Encryption Vault (Fernet), Config Validation, Error Classification, and SQL Guardrails."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

from cryptography.fernet import Fernet, InvalidToken

from sql_engine.dialects import SQLDialect
from sql_engine.lexer import split_statements
from sql_engine.parser import parse_sql
from sql_engine.validator import validate_sql

if TYPE_CHECKING:
    from db_connectors.base import ConnectionConfig


VALID_SSL_MODES = frozenset({"disable", "prefer", "require", "verify-ca", "verify-full"})

_PWD_KV_RE = re.compile(
    r"(?i)\b(PWD|PASSWORD)\s*=\s*(?:\{(?:[^}]|\}\})*\}|'[^']*'|\"[^\"]*\"|[^;\s,&]+)"
)
_URL_CRED_RE = re.compile(r"([a-zA-Z0-9_.+-]+:)([^/@\s]+)(@)")
_ORA_CODE_RE = re.compile(r"\b(ORA-\d{4,5})\b", re.IGNORECASE)
_SQLSTATE_RE = re.compile(r"\b([0-9A-Z]{5})\b")
_NUM_CODE_RE = re.compile(r"\((\d{3,6})[,)]")


class ConfigValidationError(ValueError):
    """Raised when a ConnectionConfig fails pre-connection validation."""

    error_category = "CONFIG_ERROR"


def escape_odbc_value(value: str) -> str:
    """Safely escape an ODBC connection string value containing '{', '}', ';', or '='."""
    if value == "":
        return ""
    if any(ch in value for ch in "{};=") or value != value.strip():
        escaped = value.replace("}", "}}")
        return f"{{{escaped}}}"
    return value


def sanitize_error_message(message: str, secrets: Iterable[str] = ()) -> str:
    """Redact literal secrets (length >= 3) and credential patterns from error messages."""
    if not message:
        return ""
    sanitized = str(message)
    unique_secrets = sorted(
        {str(s) for s in secrets if s is not None and len(str(s)) >= 3},
        key=len,
        reverse=True,
    )
    for sec in unique_secrets:
        sanitized = sanitized.replace(sec, "***")
    sanitized = _PWD_KV_RE.sub(lambda m: f"{m.group(1)}=***", sanitized)
    sanitized = _URL_CRED_RE.sub(r"\1***\3", sanitized)
    return sanitized


def _extract_error_code(exc: Exception, message: str) -> str | None:
    ora_m = _ORA_CODE_RE.search(message)
    if ora_m:
        return ora_m.group(1).upper()

    for attr in ("code", "errno", "pgcode"):
        val = getattr(exc, attr, None)
        if val is not None and str(val).strip():
            return str(val).strip()

    args = getattr(exc, "args", ())
    if args:
        first = args[0]
        if isinstance(first, int):
            return str(first)
        if isinstance(first, str) and len(first) <= 12 and _SQLSTATE_RE.fullmatch(first.strip()):
            return first.strip()

    num_m = _NUM_CODE_RE.search(message)
    if num_m:
        return num_m.group(1)
    return None


def classify_db_error(
    exc: Exception,
    engine: str,
    secrets: Iterable[str] = (),
) -> dict[str, Any]:
    """Map a database driver or connection exception into a structured, redacted error descriptor."""
    raw_msg = str(exc) or exc.__class__.__name__
    msg = sanitize_error_message(raw_msg, secrets=secrets)
    low = msg.lower()
    code = _extract_error_code(exc, raw_msg)
    code_up = (code or "").upper()

    if getattr(exc, "error_category", None) == "SAFETY_BLOCKED":
        return {"category": "SAFETY_BLOCKED", "code": code, "retryable": False, "message": msg}

    if isinstance(exc, ImportError) or "is not installed" in low or "no module named" in low:
        return {"category": "MISSING_DRIVER", "code": code, "retryable": False, "message": msg}

    if isinstance(exc, ConfigValidationError) or getattr(exc, "error_category", None) == "CONFIG_ERROR":
        return {"category": "CONFIG_ERROR", "code": code, "retryable": False, "message": msg}

    # Authentication errors
    if (
        code_up in {"ORA-01017", "ORA-01005", "ORA-28000", "18456", "1045", "28000"}
        or any(
            k in low
            for k in (
                "access denied",
                "invalid password",
                "invalid username/password",
                "login failed",
                "authentication failed",
                "logon failed",
                "ora-01017",
                "ora-28000",
            )
        )
    ):
        return {"category": "AUTH_ERROR", "code": code, "retryable": False, "message": msg}

    # Object / column not found
    if (
        code_up in {"ORA-00942", "ORA-00904", "208", "207", "1146", "1054", "42S02", "42S22"}
        or any(
            k in low
            for k in (
                "invalid object name",
                "unknown column",
                "doesn't exist",
                "does not exist",
                "no such table",
                "no such column",
                "table or view does not exist",
                "ora-00942",
                "ora-00904",
            )
        )
    ):
        return {"category": "OBJECT_NOT_FOUND", "code": code, "retryable": False, "message": msg}

    # Permission errors
    if (
        code_up in {"ORA-01031", "229", "1142"}
        or any(k in low for k in ("insufficient privileges", "permission denied", "command denied", "ora-01031"))
    ):
        return {"category": "PERMISSION_ERROR", "code": code, "retryable": False, "message": msg}

    # Syntax errors (including ORA-00900..ORA-00999 other than 942/904)
    ora_syntax = False
    if code_up.startswith("ORA-009") and code_up not in {"ORA-00942", "ORA-00904"}:
        ora_syntax = True
    if (
        ora_syntax
        or code_up in {"1064", "102", "156", "42000"}
        or any(
            k in low
            for k in (
                "syntax error",
                "incorrect syntax",
                "error in your sql syntax",
                "sql syntax",
                "unexpected token",
                "unterminated",
            )
        )
    ):
        return {"category": "SYNTAX_ERROR", "code": code, "retryable": False, "message": msg}

    # Timeout errors (retryable)
    if (
        isinstance(exc, TimeoutError)
        or code_up in {"ORA-01013", "HYT00", "HYT01", "1205"}
        or any(k in low for k in ("timeout", "timed out", "ora-01013", "hyt00", "lock wait timeout"))
    ):
        return {"category": "TIMEOUT_ERROR", "code": code, "retryable": True, "message": msg}

    # Connection / transient transport errors (retryable)
    if (
        isinstance(exc, (ConnectionError, BrokenPipeError, TimeoutError))
        or code_up in {"ORA-12541", "ORA-12514", "ORA-12170", "ORA-03113", "ORA-03114", "08S01", "08001", "2003", "2006", "2013"}
        or any(
            k in low
            for k in (
                "connection refused",
                "could not connect",
                "broken pipe",
                "connection reset",
                "connection lost",
                "lost connection",
                "server has gone away",
                "communication link failure",
                "ora-12541",
                "ora-12514",
                "ora-12170",
                "ora-03113",
                "ora-03114",
                "deadlock",
                "try restarting transaction",
                "transient",
                "network error",
            )
        )
    ):
        return {"category": "CONNECTION_ERROR", "code": code, "retryable": True, "message": msg}

    return {"category": "QUERY_ERROR", "code": code, "retryable": False, "message": msg}


def validate_connection_config(cfg: ConnectionConfig) -> None:
    """Validate ConnectionConfig fields before persisting or opening native driver connections."""
    if cfg.port < 0 or cfg.port > 65535:
        raise ConfigValidationError(f"Invalid port {cfg.port}: port must be between 0 and 65535.")
    if cfg.timeout_seconds < 1:
        raise ConfigValidationError(f"Invalid timeout_seconds {cfg.timeout_seconds}: must be >= 1.")
    if cfg.max_rows < 1:
        raise ConfigValidationError(f"Invalid max_rows {cfg.max_rows}: must be >= 1.")
    if cfg.pool_size < 1:
        raise ConfigValidationError(f"Invalid pool_size {cfg.pool_size}: must be >= 1.")
    if cfg.max_overflow < 0:
        raise ConfigValidationError(f"Invalid max_overflow {cfg.max_overflow}: must be >= 0.")
    if cfg.pool_timeout_seconds <= 0:
        raise ConfigValidationError(f"Invalid pool_timeout_seconds {cfg.pool_timeout_seconds}: must be > 0.")
    if cfg.pool_recycle_seconds < 0:
        raise ConfigValidationError(f"Invalid pool_recycle_seconds {cfg.pool_recycle_seconds}: must be >= 0.")
    if cfg.max_retries < 0:
        raise ConfigValidationError(f"Invalid max_retries {cfg.max_retries}: must be >= 0.")
    if cfg.retry_backoff_ms < 0:
        raise ConfigValidationError(f"Invalid retry_backoff_ms {cfg.retry_backoff_ms}: must be >= 0.")

    ssl_mode = (cfg.ssl_mode or "prefer").strip().lower()
    if ssl_mode not in VALID_SSL_MODES:
        raise ConfigValidationError(
            f"Invalid ssl_mode {cfg.ssl_mode!r}: must be one of {sorted(VALID_SSL_MODES)}."
        )

    for label, val in (
        ("host", cfg.host),
        ("database", cfg.database),
        ("service_name", cfg.service_name),
        ("username", cfg.username),
    ):
        if "\x00" in (val or "") or "\n" in (val or "") or "\r" in (val or ""):
            raise ConfigValidationError(f"Invalid control characters in connection field '{label}'.")

    if not cfg.use_sandbox_emulation and cfg.engine != SQLDialect.SQLITE:
        has_dsn = bool(str(cfg.extra_options.get("dsn", "")).strip())
        if not has_dsn and not (cfg.host and cfg.host.strip()):
            raise ConfigValidationError(
                f"Host is required for native {cfg.engine.value} connections unless extra_options['dsn'] is set."
            )


class CredentialVault:
    """Encrypts and decrypts stored database passwords using Fernet symmetric authenticated encryption."""

    def __init__(self, key_path: str | Path | None = None) -> None:
        env_key = os.environ.get("SQLSTUDIO_VAULT_KEY")
        if env_key:
            key = env_key.encode("utf-8")
        else:
            kpath = Path(key_path) if key_path else (Path(__file__).resolve().parent.parent / "data" / ".vault.key")
            kpath.parent.mkdir(parents=True, exist_ok=True)
            if kpath.exists():
                key = kpath.read_bytes().strip()
            else:
                key = Fernet.generate_key()
                kpath.write_bytes(key)
        self._fernet = Fernet(key)

    def encrypt(self, plaintext: str) -> str:
        if not plaintext:
            return ""
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("utf-8")

    def decrypt(self, ciphertext: str) -> str:
        if not ciphertext:
            return ""
        try:
            return self._fernet.decrypt(ciphertext.encode("utf-8")).decode("utf-8")
        except InvalidToken:
            return ""


@dataclass
class GuardrailCheck:
    allowed: bool
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    statement_type: str = "UNKNOWN"
    is_read_only: bool = True


def check_execution_guardrails(
    sql: str,
    dialect: str | SQLDialect,
    read_only: bool = True,
    allow_destructive: bool = False,
) -> GuardrailCheck:
    """Enforce enterprise execution policies before running SQL against a database."""
    stmts = split_statements(sql)
    if not stmts:
        return GuardrailCheck(allowed=False, reasons=["SQL statement is empty."])

    reasons: list[str] = []
    warnings: list[str] = []
    all_read_only = True
    first_stmt_type = "UNKNOWN"

    if len(stmts) > 1:
        warnings.append(f"Script contains {len(stmts)} statements; only single-statement guarded execution is allowed by default.")
        if read_only:
            # Verify every single statement is read-only
            for s in stmts:
                ps = parse_sql(s)
                if not ps.is_read_only:
                    reasons.append(f"Multi-statement batch contains non-read-only {ps.statement_type} statement.")

    for idx, stmt in enumerate(stmts):
        parsed = parse_sql(stmt)
        if idx == 0:
            first_stmt_type = parsed.statement_type
        if not parsed.is_read_only:
            all_read_only = False

        val = validate_sql(stmt, dialect=dialect, read_only_policy=read_only)
        for issue in val.issues:
            if issue.category == "safety":
                if issue.code == "SAFE004":
                    reasons.append(issue.message)
                elif issue.code in ("SAFE001", "SAFE003"):
                    reasons.append(issue.message)
                elif issue.code == "SAFE002":
                    if not allow_destructive:
                        reasons.append(
                            f"{issue.message} Pass allow_destructive=true to explicitly authorize DDL/TRUNCATE execution."
                        )
                    else:
                        warnings.append(issue.message)

    return GuardrailCheck(
        allowed=len(reasons) == 0,
        reasons=reasons,
        warnings=warnings,
        statement_type=first_stmt_type,
        is_read_only=all_read_only,
    )
