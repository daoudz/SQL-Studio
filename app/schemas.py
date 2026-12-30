"""Pydantic v2 API Schemas for the Enterprise SQL IDE, Micro-SQL-LLM, DB Manager, and SQL Agent."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# ---------- Micro-SQL-LLM Schemas ----------

class LLMUnderstandRequest(BaseModel):
    sql: str = Field(..., min_length=1)
    dialect: str | None = None


class LLMReviewRequest(BaseModel):
    sql: str = Field(..., min_length=1)
    dialect: str = "mssql"
    connection_id: str | None = None


class LLMOptimizeRequest(BaseModel):
    sql: str = Field(..., min_length=1)
    dialect: str = "mssql"
    connection_id: str | None = None
    add_teradata_access_lock: bool = False


class LLMGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    dialect: str = "mssql"
    connection_id: str | None = None


class LLMTranslateRequest(BaseModel):
    sql: str = Field(..., min_length=1)
    source_dialect: str = "oracle"
    target_dialect: str = "teradata"


# ---------- Query Manager & Editor Schemas ----------

class QueryValidateRequest(BaseModel):
    sql: str
    dialect: str = "mssql"
    connection_id: str | None = None
    read_only_policy: bool = False


class QueryFormatRequest(BaseModel):
    sql: str
    uppercase_keywords: bool = True


class SavedQueryCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    sql_text: str = Field(..., min_length=1)
    dialect: str = "mssql"
    folder: str = "General"
    connection_id: str | None = None
    description: str = ""
    tags: list[str] = Field(default_factory=list)


class SavedQueryUpdate(BaseModel):
    name: str | None = None
    sql_text: str | None = None
    dialect: str | None = None
    folder: str | None = None
    connection_id: str | None = None
    description: str | None = None
    tags: list[str] | None = None
    version_note: str = "Updated query"


class RestoreVersionRequest(BaseModel):
    version: int = Field(..., ge=1)


# ---------- DB Connection & Execution Schemas ----------

class ConnectionCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    engine: str = Field(..., description="oracle, teradata, mssql, mysql, or sqlite")
    host: str = ""
    port: int = 0
    database: str = ""
    service_name: str = ""
    username: str = ""
    password: str = ""
    read_only: bool = True
    max_rows: int = Field(default=500, ge=1, le=10000)
    timeout_seconds: int = Field(default=30, ge=1, le=300)
    use_sandbox_emulation: bool = False
    ssl_mode: str = Field(default="prefer", description="disable, prefer, require, verify-ca, or verify-full")
    pool_size: int = Field(default=4, ge=1, le=64)
    max_retries: int = Field(default=2, ge=0, le=5)
    extra_options: dict[str, Any] = Field(default_factory=dict)


class ExecuteQueryRequest(BaseModel):
    connection_id: str
    sql: str = Field(..., min_length=1)
    max_rows: int | None = Field(default=None, ge=1, le=10000)
    allow_destructive: bool = False


class ExplainQueryRequest(BaseModel):
    connection_id: str
    sql: str = Field(..., min_length=1)


# ---------- Autonomous SQL Agent Schemas ----------

class AgentRunRequest(BaseModel):
    connection_id: str
    mode: str = Field(
        default="auto",
        description="auto, generate_and_verify, optimize_and_verify, or run_and_verify",
    )
    prompt: str = ""
    sql: str = ""
    dialect: str | None = None
    max_retries: int = Field(default=2, ge=0, le=5)
    verify_equivalence: bool = True
    allow_destructive: bool = False
