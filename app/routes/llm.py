"""Micro-SQL-LLM API Endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.schemas import (
    LLMGenerateRequest,
    LLMOptimizeRequest,
    LLMReviewRequest,
    LLMTranslateRequest,
    LLMUnderstandRequest,
)


router = APIRouter(prefix="/api/llm", tags=["Micro-SQL-LLM"])


def _schema_for_connection(request: Request, connection_id: str | None) -> dict[str, list[str]] | None:
    if not connection_id:
        return None
    try:
        meta = request.app.state.conn_manager.introspect_schema(connection_id)
        return meta.as_table_column_map()
    except Exception:
        return None


@router.get("/model-info")
def get_model_info(request: Request) -> dict:
    return request.app.state.llm_service.model_info()


@router.post("/understand")
def understand_query(req: LLMUnderstandRequest, request: Request) -> dict:
    try:
        return request.app.state.llm_service.understand(sql=req.sql, dialect=req.dialect)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/review")
def review_query(req: LLMReviewRequest, request: Request) -> dict:
    try:
        schema = _schema_for_connection(request, req.connection_id)
        return request.app.state.llm_service.review(sql=req.sql, dialect=req.dialect, schema_tables=schema)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/optimize")
def optimize_query(req: LLMOptimizeRequest, request: Request) -> dict:
    try:
        schema = _schema_for_connection(request, req.connection_id)
        return request.app.state.llm_service.optimize(
            sql=req.sql,
            dialect=req.dialect,
            schema_tables=schema,
            add_teradata_access_lock=req.add_teradata_access_lock,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/generate")
def generate_query(req: LLMGenerateRequest, request: Request) -> dict:
    try:
        schema = _schema_for_connection(request, req.connection_id)
        return request.app.state.llm_service.generate(prompt=req.prompt, dialect=req.dialect, schema_tables=schema)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/translate")
def translate_query(req: LLMTranslateRequest, request: Request) -> dict:
    try:
        return request.app.state.llm_service.translate(
            sql=req.sql,
            source_dialect=req.source_dialect,
            target_dialect=req.target_dialect,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
