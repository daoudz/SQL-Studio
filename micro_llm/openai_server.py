"""OpenAI-Compatible HTTP Endpoints for MicroSQL-LM.

Exposes ``GET /v1/models``, ``GET /v1/models/{model_id}``,
``POST /v1/chat/completions``, and ``POST /v1/completions`` so external tools
(OpenAI Python/JS SDKs, LangChain, LlamaIndex, Continue, Open WebUI, and
LM Studio / OpenAI-compatible clients) can connect directly over HTTP.

Can be mounted inside the SQL-Studio FastAPI app (``app/main.py``) or run standalone:
    python -m micro_llm.openai_server --host 127.0.0.1 --port 8080
"""

from __future__ import annotations

import argparse
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from micro_llm.service import DEFAULT_MODEL_DIR, MicroSQLLLMService

router = APIRouter(prefix="/v1", tags=["OpenAI-Compatible"])

MODEL_ALIASES: dict[str, dict[str, Any]] = {
    "microsql-lm": {
        "dialect": None,
        "mode": "hybrid",
        "description": "MicroSQL-LM hybrid neuro-symbolic SQL assistant (auto dialect)",
    },
    "microsql-oracle": {
        "dialect": "oracle",
        "mode": "hybrid",
        "description": "MicroSQL-LM pinned to Oracle SQL dialect",
    },
    "microsql-teradata": {
        "dialect": "teradata",
        "mode": "hybrid",
        "description": "MicroSQL-LM pinned to Teradata SQL dialect",
    },
    "microsql-mssql": {
        "dialect": "mssql",
        "mode": "hybrid",
        "description": "MicroSQL-LM pinned to Microsoft SQL Server (T-SQL) dialect",
    },
    "microsql-mysql": {
        "dialect": "mysql",
        "mode": "hybrid",
        "description": "MicroSQL-LM pinned to MySQL dialect",
    },
    "microsql-sqlite": {
        "dialect": "sqlite",
        "mode": "hybrid",
        "description": "MicroSQL-LM pinned to SQLite dialect",
    },
    "microsql-lm-neural": {
        "dialect": None,
        "mode": "neural",
        "description": "MicroSQL-LM raw neural Transformer decoder (pure NumPy INT8)",
    },
}

_DIALECT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("oracle", re.compile(r"\boracle\b|\bpl/sql\b|\boracledb\b", re.IGNORECASE)),
    ("teradata", re.compile(r"\bteradata\b|\btdsql\b", re.IGNORECASE)),
    ("mssql", re.compile(r"\bmssql\b|\bt-?sql\b|\bsql\s*server\b", re.IGNORECASE)),
    ("mysql", re.compile(r"\bmysql\b|\bmariadb\b", re.IGNORECASE)),
    ("sqlite", re.compile(r"\bsqlite\b", re.IGNORECASE)),
)

_EXPLICIT_DIALECT_RE = re.compile(r"\bdialect\s*[:=]\s*(oracle|teradata|mssql|mysql|sqlite)\b", re.IGNORECASE)
_EXPLICIT_TASK_RE = re.compile(
    r"\btask\s*[:=]\s*(generate|understand|explain|review|optimize|translate|validate|analyze)\b",
    re.IGNORECASE,
)
_TRANSLATE_PAIR_RE = re.compile(
    r"\b(?:from\s+)?(oracle|teradata|mssql|mysql|sqlite)\s*(?:->|to|into)\s*(oracle|teradata|mssql|mysql|sqlite)\b",
    re.IGNORECASE,
)
_SQL_STARTERS_RE = re.compile(
    r"^\s*(?:SELECT|SEL|WITH|LOCKING|INSERT|UPDATE|DELETE|MERGE|CREATE|ALTER|DROP|TRUNCATE)\b",
    re.IGNORECASE,
)
_CODE_FENCE_SQL_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


class ChatMessage(BaseModel):
    role: str
    content: str | list[dict[str, Any]] = ""


class ChatCompletionRequest(BaseModel):
    model: str = "microsql-lm"
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    max_tokens: int = Field(default=96, ge=1, le=512)
    stream: bool = False
    stop: str | list[str] | None = None
    seed: int | None = None
    user: str | None = None
    # Optional MicroSQL extensions (ignored by standard clients unless explicitly provided)
    dialect: str | None = None
    task: str | None = None
    source_dialect: str | None = None
    target_dialect: str | None = None
    schema_tables: dict[str, list[str]] | None = None


class CompletionRequest(BaseModel):
    model: str = "microsql-lm"
    prompt: str | list[str]
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    max_tokens: int = Field(default=96, ge=1, le=512)
    stream: bool = False
    stop: str | list[str] | None = None
    seed: int | None = None
    dialect: str | None = None
    task: str | None = None
    schema_tables: dict[str, list[str]] | None = None


def _flatten_content(content: str | list[dict[str, Any]]) -> str:
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "\n".join(parts)


def _resolve_model(model_id: str, service: MicroSQLLLMService) -> tuple[str, dict[str, Any]]:
    key = model_id.strip()
    lower = key.lower()
    if lower in MODEL_ALIASES:
        return lower, MODEL_ALIASES[lower]
    actual_name = service.engine.cfg.model_name
    if lower == actual_name.lower():
        return actual_name, MODEL_ALIASES["microsql-lm"]
    raise HTTPException(
        status_code=404,
        detail=f"Model '{model_id}' not found. Available models: {', '.join(list(MODEL_ALIASES.keys()) + [actual_name])}",
    )


def _detect_dialect(text: str) -> str | None:
    m = _EXPLICIT_DIALECT_RE.search(text)
    if m:
        return m.group(1).lower()
    for name, pat in _DIALECT_PATTERNS:
        if pat.search(text):
            return name
    return None


def _extract_sql_from_text(text: str) -> str:
    m = _CODE_FENCE_SQL_RE.search(text)
    if m:
        return m.group(1).strip()
    stripped = text.strip()
    if _SQL_STARTERS_RE.match(stripped):
        return stripped
    # Look for inline SQL starting after a colon or newline
    inline = re.search(
        r"(?:SELECT|SEL|WITH|LOCKING|INSERT|UPDATE|DELETE|MERGE)\b[\s\S]+",
        stripped,
        re.IGNORECASE,
    )
    if inline:
        return inline.group(0).strip()
    return stripped


def _parse_schema_from_system(system_text: str) -> dict[str, list[str]] | None:
    m = re.search(r"(?:schema\s*[:=]\s*|<\|schema\|>)([^\n]+)", system_text, re.IGNORECASE)
    if not m:
        return None
    raw = m.group(1).strip()
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
            return {str(k): [str(c) for c in v] for k, v in data.items()}
        except Exception:
            return None
    schema: dict[str, list[str]] = {}
    for entry in raw.split(";"):
        entry = entry.strip()
        if "(" in entry and entry.endswith(")"):
            tbl, cols_s = entry.split("(", 1)
            cols = [c.strip() for c in cols_s[:-1].split(",") if c.strip()]
            if tbl.strip() and cols:
                schema[tbl.strip()] = cols
    return schema or None


def _infer_task_and_dialects(
    model_meta: dict[str, Any],
    system_text: str,
    user_text: str,
    explicit_dialect: str | None = None,
    explicit_task: str | None = None,
    explicit_source: str | None = None,
    explicit_target: str | None = None,
) -> tuple[str, str, str | None, str | None]:
    """Determine (task, dialect, source_dialect, target_dialect) from model alias, system prompt, and user text."""
    combined = f"{system_text}\n{user_text}"

    # 1. Task detection
    task: str | None = explicit_task.lower().strip() if explicit_task else None
    if task == "explain":
        task = "understand"

    if task is None:
        m = _EXPLICIT_TASK_RE.search(system_text) or _EXPLICIT_TASK_RE.search(user_text)
        if m:
            task = m.group(1).lower()
            if task == "explain":
                task = "understand"

    src_d = explicit_source.lower().strip() if explicit_source else None
    dst_d = explicit_target.lower().strip() if explicit_target else None
    pair_m = _TRANSLATE_PAIR_RE.search(combined)
    if pair_m:
        src_d = src_d or pair_m.group(1).lower()
        dst_d = dst_d or pair_m.group(2).lower()

    if task is None:
        cue_text = f"{system_text} {user_text}".lower()
        if re.search(r"\b(translate|transpile|convert|migrate)\b", cue_text) and (src_d and dst_d):
            task = "translate"
        elif re.search(r"\b(optimize|rewrite|tune|sargable)\b", cue_text):
            task = "optimize"
        elif re.search(r"\b(review|audit|anti-?pattern|risk|lint)\b", cue_text):
            task = "review"
        elif re.search(r"\b(validate|syntax\s+check|check\s+valid)\b", cue_text):
            task = "validate"
        elif re.search(r"\b(understand|explain|describe|summarize)\b", cue_text):
            task = "understand"
        elif re.search(r"\b(analyze|classify|telemetry|perplexity)\b", cue_text):
            task = "analyze"
        elif _SQL_STARTERS_RE.match(user_text.strip()):
            task = "review"
        else:
            task = "generate"

    # 2. Dialect detection (priority: explicit param > model alias > system prompt > user prompt > mssql)
    dialect = (
        (explicit_dialect.lower().strip() if explicit_dialect else None)
        or model_meta.get("dialect")
        or _detect_dialect(system_text)
        or _detect_dialect(user_text)
        or dst_d
        or "mssql"
    )
    if task == "translate":
        src_d = src_d or dialect
        dst_d = dst_d or model_meta.get("dialect") or "oracle"

    return task, dialect, src_d, dst_d


def _apply_stop_sequences(text: str, stop: str | list[str] | None) -> tuple[str, str]:
    if not stop:
        return text, "stop"
    stops = [stop] if isinstance(stop, str) else list(stop)
    earliest: int | None = None
    for s in stops:
        if not s:
            continue
        idx = text.find(s)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    if earliest is not None:
        return text[:earliest], "stop"
    return text, "stop"


def _format_hybrid_chat_response(task: str, result: dict[str, Any]) -> str:
    if task == "generate":
        sql = result["sql"]
        raw_rationale = result.get("rationale", "")
        rationale = " ".join(str(r) for r in raw_rationale) if isinstance(raw_rationale, list) else str(raw_rationale)
        valid = result.get("validation", {}).get("valid", True)
        status = "valid" if valid else "warning"
        return f"```sql\n{sql}\n```\n\nDialect: `{result['dialect']}` | Validation: `{status}` | {rationale}".strip()

    if task == "optimize":
        opt_sql = result["optimized_sql"]
        changes = result.get("changes", [])
        notes = "; ".join(changes) if changes else "Query already follows best practices."
        return f"```sql\n{opt_sql}\n```\n\nDialect: `{result['dialect']}` | Optimizations: {notes}"

    if task == "translate":
        tr_sql = result["translated_sql"]
        notes = result.get("notes", [])
        note_str = "; ".join(notes) if notes else "Direct dialect translation."
        return (
            f"```sql\n{tr_sql}\n```\n\n"
            f"Translated `{result['source_dialect']}` -> `{result['target_dialect']}` | {note_str}"
        )

    if task == "review":
        findings = result.get("findings", [])
        score = result.get("score", 100)
        lines = [
            f"Dialect: `{result.get('dialect')}` | Review Score: {score}/100 | Findings: {len(findings)}",
        ]
        for fnd in findings:
            lines.append(f"- [{fnd.get('severity', 'info').upper()}] {fnd.get('rule_id')}: {fnd.get('message')}")
        if not findings:
            lines.append("- No dialect or performance anti-patterns detected.")
        if result.get("neural_review_summary"):
            lines.append(f"Neural summary: {result['neural_review_summary']}")
        return "\n".join(lines)

    if task == "understand":
        summary = result.get("summary") or result.get("neural_explanation") or ""
        stmt = result.get("statement_type", "SQL")
        tables = ", ".join(result.get("tables", [])) or "none"
        return f"Dialect: `{result.get('dialect')}` | Statement: `{stmt}` | Tables: `{tables}`\n\n{summary}"

    if task == "validate":
        valid = result.get("valid")
        errs = result.get("errors", [])
        warns = result.get("warnings", [])
        v_score = result.get("neural_validity_score")
        lines = [f"Dialect: `{result.get('dialect')}` | Valid: `{valid}` | Neural Validity Score: `{v_score}`"]
        for e in errs:
            lines.append(f"- [ERROR] {e}")
        for w in warns:
            lines.append(f"- [WARNING] {w}")
        return "\n".join(lines)

    return json.dumps(result, indent=2)


def _execute_microsql_task(
    service: MicroSQLLLMService,
    model_meta: dict[str, Any],
    task: str,
    dialect: str,
    user_text: str,
    source_dialect: str | None = None,
    target_dialect: str | None = None,
    schema_tables: dict[str, list[str]] | None = None,
    max_tokens: int = 96,
    temperature: float = 0.0,
    top_p: float = 0.9,
    seed: int | None = None,
) -> tuple[str, dict[str, Any]]:
    # Raw control-token prompts bypass wrapper formatting and run directly on the neural decoder.
    if user_text.strip().startswith("<|task:") or model_meta.get("mode") == "neural":
        if user_text.strip().startswith("<|task:"):
            prompt = user_text.strip()
        else:
            prompt = service.engine.tokenizer.format_prompt(task, dialect, user_text.strip())
        gen = service.engine.generate(
            prompt=prompt,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
        return gen["text"], {"task": task, "dialect": dialect, "mode": "neural", "telemetry": gen}

    if task == "analyze":
        sql_in = _extract_sql_from_text(user_text)
        res = service.engine.analyze_sequence(sql_in)
        return json.dumps(res, indent=2), {"task": "analyze", "dialect": res["predicted_dialect"], "mode": "neural", "result": res}

    if task == "generate":
        res = service.generate(prompt=user_text.strip(), dialect=dialect, schema_tables=schema_tables)
        return _format_hybrid_chat_response("generate", res), {"task": "generate", "dialect": res["dialect"], "mode": "hybrid", "result": res}

    sql_in = _extract_sql_from_text(user_text)
    if task == "optimize":
        res = service.optimize(sql=sql_in, dialect=dialect, schema_tables=schema_tables)
        return _format_hybrid_chat_response("optimize", res), {"task": "optimize", "dialect": res["dialect"], "mode": "hybrid", "result": res}

    if task == "review":
        res = service.review(sql=sql_in, dialect=dialect, schema_tables=schema_tables)
        return _format_hybrid_chat_response("review", res), {"task": "review", "dialect": res["dialect"], "mode": "hybrid", "result": res}

    if task == "understand":
        res = service.understand(sql=sql_in, dialect=dialect)
        return _format_hybrid_chat_response("understand", res), {"task": "understand", "dialect": res["dialect"], "mode": "hybrid", "result": res}

    if task == "validate":
        res = service.validate(sql=sql_in, dialect=dialect, schema_tables=schema_tables)
        return _format_hybrid_chat_response("validate", res), {"task": "validate", "dialect": res["dialect"], "mode": "hybrid", "result": res}

    if task == "translate":
        res = service.translate(
            sql=sql_in,
            source_dialect=source_dialect or dialect,
            target_dialect=target_dialect or "oracle",
        )
        return _format_hybrid_chat_response("translate", res), {"task": "translate", "dialect": res["target_dialect"], "mode": "hybrid", "result": res}

    res = service.generate(prompt=user_text.strip(), dialect=dialect, schema_tables=schema_tables)
    return _format_hybrid_chat_response("generate", res), {"task": "generate", "dialect": res["dialect"], "mode": "hybrid", "result": res}


def _build_model_object(model_id: str, created_ts: int) -> dict[str, Any]:
    return {
        "id": model_id,
        "object": "model",
        "created": created_ts,
        "owned_by": "microsql-lm",
    }


def _stream_chat_sse(
    completion_id: str,
    created_ts: int,
    model_id: str,
    content: str,
    finish_reason: str,
) -> Iterator[str]:
    first_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created_ts,
        "model": model_id,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
    }
    yield f"data: {json.dumps(first_chunk)}\n\n"

    # Stream in clean whitespace-preserving slices
    chunk_size = 32
    for start in range(0, len(content), chunk_size):
        piece = content[start : start + chunk_size]
        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_ts,
            "model": model_id,
            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(chunk)}\n\n"

    final_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created_ts,
        "model": model_id,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    yield f"data: {json.dumps(final_chunk)}\n\n"
    yield "data: [DONE]\n\n"


def _stream_text_sse(
    completion_id: str,
    created_ts: int,
    model_id: str,
    text: str,
    finish_reason: str,
) -> Iterator[str]:
    chunk_size = 32
    for start in range(0, max(1, len(text)), chunk_size):
        piece = text[start : start + chunk_size]
        chunk = {
            "id": completion_id,
            "object": "text_completion",
            "created": created_ts,
            "model": model_id,
            "choices": [{"text": piece, "index": 0, "logprobs": None, "finish_reason": None}],
        }
        yield f"data: {json.dumps(chunk)}\n\n"

    final_chunk = {
        "id": completion_id,
        "object": "text_completion",
        "created": created_ts,
        "model": model_id,
        "choices": [{"text": "", "index": 0, "logprobs": None, "finish_reason": finish_reason}],
    }
    yield f"data: {json.dumps(final_chunk)}\n\n"
    yield "data: [DONE]\n\n"


@router.get("/models")
def list_models(request: Request) -> dict[str, Any]:
    service: MicroSQLLLMService = request.app.state.llm_service
    created_ts = int(time.time())
    ids = list(MODEL_ALIASES.keys()) + [service.engine.cfg.model_name]
    return {
        "object": "list",
        "data": [_build_model_object(mid, created_ts) for mid in ids],
    }


@router.get("/models/{model_id}")
def get_model(model_id: str, request: Request) -> dict[str, Any]:
    service: MicroSQLLLMService = request.app.state.llm_service
    resolved_id, _ = _resolve_model(model_id, service)
    return _build_model_object(resolved_id, int(time.time()))


@router.post("/chat/completions")
def create_chat_completion(req: ChatCompletionRequest, request: Request) -> Any:
    service: MicroSQLLLMService = request.app.state.llm_service
    resolved_model, model_meta = _resolve_model(req.model, service)

    system_parts = [_flatten_content(m.content) for m in req.messages if m.role == "system"]
    user_parts = [_flatten_content(m.content) for m in req.messages if m.role == "user"]
    if not user_parts:
        raise HTTPException(status_code=400, detail="At least one user message is required.")

    system_text = "\n".join(p for p in system_parts if p).strip()
    user_text = user_parts[-1].strip()
    schema_tables = req.schema_tables or _parse_schema_from_system(system_text)

    task, dialect, src_d, dst_d = _infer_task_and_dialects(
        model_meta=model_meta,
        system_text=system_text,
        user_text=user_text,
        explicit_dialect=req.dialect,
        explicit_task=req.task,
        explicit_source=req.source_dialect,
        explicit_target=req.target_dialect,
    )

    try:
        content, meta = _execute_microsql_task(
            service=service,
            model_meta=model_meta,
            task=task,
            dialect=dialect,
            user_text=user_text,
            source_dialect=src_d,
            target_dialect=dst_d,
            schema_tables=schema_tables,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            seed=req.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    content, finish_reason = _apply_stop_sequences(content, req.stop)
    created_ts = int(time.time())
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"

    if req.stream:
        return StreamingResponse(
            _stream_chat_sse(completion_id, created_ts, resolved_model, content, finish_reason),
            media_type="text/event-stream",
        )

    tok = service.engine.tokenizer
    prompt_tokens = len(tok.encode(f"{system_text}\n{user_text}".strip()))
    completion_tokens = len(tok.encode(content))

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created_ts,
        "model": resolved_model,
        "system_fingerprint": service.engine.cfg.model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "microsql": {
            "task": meta["task"],
            "dialect": meta["dialect"],
            "mode": meta["mode"],
        },
    }


@router.post("/completions")
def create_completion(req: CompletionRequest, request: Request) -> Any:
    service: MicroSQLLLMService = request.app.state.llm_service
    resolved_model, model_meta = _resolve_model(req.model, service)

    prompts = [req.prompt] if isinstance(req.prompt, str) else list(req.prompt)
    if not prompts:
        raise HTTPException(status_code=400, detail="prompt must not be empty.")

    created_ts = int(time.time())
    completion_id = f"cmpl-{uuid.uuid4().hex[:24]}"
    tok = service.engine.tokenizer

    choices: list[dict[str, Any]] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for idx, raw_prompt in enumerate(prompts):
        text_in = raw_prompt.strip()
        if text_in.startswith("<|task:") or model_meta.get("mode") == "neural":
            gen = service.engine.generate(
                prompt=text_in,
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                seed=req.seed,
            )
            out_text = gen["text"]
        else:
            task, dialect, src_d, dst_d = _infer_task_and_dialects(
                model_meta=model_meta,
                system_text="",
                user_text=text_in,
                explicit_dialect=req.dialect,
                explicit_task=req.task,
            )
            try:
                if task == "generate":
                    out_text = service.generate(prompt=text_in, dialect=dialect, schema_tables=req.schema_tables)["sql"]
                elif task == "optimize":
                    out_text = service.optimize(sql=_extract_sql_from_text(text_in), dialect=dialect, schema_tables=req.schema_tables)["optimized_sql"]
                elif task == "translate":
                    out_text = service.translate(
                        sql=_extract_sql_from_text(text_in),
                        source_dialect=src_d or dialect,
                        target_dialect=dst_d or "oracle",
                    )["translated_sql"]
                else:
                    out_text, _ = _execute_microsql_task(
                        service=service,
                        model_meta=model_meta,
                        task=task,
                        dialect=dialect,
                        user_text=text_in,
                        source_dialect=src_d,
                        target_dialect=dst_d,
                        schema_tables=req.schema_tables,
                        max_tokens=req.max_tokens,
                        temperature=req.temperature,
                        top_p=req.top_p,
                        seed=req.seed,
                    )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        out_text, finish_reason = _apply_stop_sequences(out_text, req.stop)
        total_prompt_tokens += len(tok.encode(text_in))
        total_completion_tokens += len(tok.encode(out_text))
        choices.append(
            {
                "text": out_text,
                "index": idx,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        )

    if req.stream:
        return StreamingResponse(
            _stream_text_sse(
                completion_id,
                created_ts,
                resolved_model,
                choices[0]["text"],
                choices[0]["finish_reason"],
            ),
            media_type="text/event-stream",
        )

    return {
        "id": completion_id,
        "object": "text_completion",
        "created": created_ts,
        "model": resolved_model,
        "system_fingerprint": service.engine.cfg.model_name,
        "choices": choices,
        "usage": {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
        },
    }


def create_openai_app(model_dir: str | Path | None = None) -> FastAPI:
    """Create a lightweight standalone FastAPI app serving only the OpenAI-compatible ``/v1`` API."""
    standalone = FastAPI(
        title="MicroSQL-LM OpenAI-Compatible Server",
        description="Local OpenAI-compatible HTTP bridge for MicroSQL-LM (Oracle, Teradata, MSSQL, MySQL, SQLite).",
        version="1.0.0",
    )
    standalone.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    standalone.state.llm_service = MicroSQLLLMService(model_dir=model_dir or DEFAULT_MODEL_DIR)
    standalone.include_router(router)

    @standalone.get("/health", tags=["System"])
    def health() -> dict[str, Any]:
        info = standalone.state.llm_service.model_info()
        return {"status": "ok", "model_name": info["model_name"], "parameters": info["parameters"]}

    return standalone


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m micro_llm.openai_server",
        description="Run MicroSQL-LM as a standalone OpenAI-compatible HTTP server (/v1/models, /v1/chat/completions, /v1/completions).",
    )
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Path to models/ directory")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    args = parser.parse_args(argv)

    import uvicorn

    uvicorn.run(create_openai_app(model_dir=args.model_dir), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
