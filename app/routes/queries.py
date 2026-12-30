"""Query Editor & Enterprise Query Manager API Endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from app.schemas import (
    QueryFormatRequest,
    QueryValidateRequest,
    RestoreVersionRequest,
    SavedQueryCreate,
    SavedQueryUpdate,
)
from sql_engine.dialects import SQLDialect
from sql_engine.formatter import format_sql
from sql_engine.validator import validate_sql


router = APIRouter(prefix="/api/queries", tags=["Query Manager"])


@router.post("/validate")
def validate_endpoint(req: QueryValidateRequest, request: Request) -> dict:
    schema = None
    if req.connection_id:
        try:
            schema = request.app.state.conn_manager.introspect_schema(req.connection_id).as_table_column_map()
        except Exception:
            schema = None
    try:
        return validate_sql(
            req.sql,
            dialect=req.dialect,
            schema_tables=schema,
            read_only_policy=req.read_only_policy,
        ).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/format")
def format_endpoint(req: QueryFormatRequest) -> dict:
    return {"formatted_sql": format_sql(req.sql, uppercase_keywords=req.uppercase_keywords)}


@router.get("")
def list_queries(
    request: Request,
    folder: str | None = Query(default=None),
    search: str | None = Query(default=None),
    dialect: str | None = Query(default=None),
) -> dict:
    items = request.app.state.storage.list_queries(folder=folder, search=search, dialect=dialect)
    return {"count": len(items), "queries": items}


@router.post("", status_code=201)
def create_query(req: SavedQueryCreate, request: Request) -> dict:
    try:
        dialect = SQLDialect.parse(req.dialect).value
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return request.app.state.storage.create_query(
        name=req.name,
        sql_text=req.sql_text,
        dialect=dialect,
        folder=req.folder,
        connection_id=req.connection_id,
        description=req.description,
        tags=req.tags,
    )


@router.get("/{query_id}")
def get_query(query_id: str, request: Request) -> dict:
    item = request.app.state.storage.get_query(query_id)
    if not item:
        raise HTTPException(status_code=404, detail="Saved query not found.")
    return item


@router.put("/{query_id}")
def update_query(query_id: str, req: SavedQueryUpdate, request: Request) -> dict:
    parsed_dialect = None
    if req.dialect is not None:
        try:
            parsed_dialect = SQLDialect.parse(req.dialect).value
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    updated = request.app.state.storage.update_query(
        query_id=query_id,
        name=req.name,
        sql_text=req.sql_text,
        dialect=parsed_dialect,
        folder=req.folder,
        connection_id=req.connection_id,
        description=req.description,
        tags=req.tags,
        version_note=req.version_note,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Saved query not found.")
    return updated


@router.delete("/{query_id}")
def delete_query(query_id: str, request: Request) -> dict:
    deleted = request.app.state.storage.delete_query(query_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Saved query not found.")
    return {"deleted": True, "id": query_id}


@router.get("/{query_id}/versions")
def get_query_versions(query_id: str, request: Request) -> dict:
    if not request.app.state.storage.get_query(query_id):
        raise HTTPException(status_code=404, detail="Saved query not found.")
    versions = request.app.state.storage.list_query_versions(query_id)
    return {"query_id": query_id, "count": len(versions), "versions": versions}


@router.post("/{query_id}/restore")
def restore_query_version(query_id: str, req: RestoreVersionRequest, request: Request) -> dict:
    restored = request.app.state.storage.restore_query_version(query_id, req.version)
    if not restored:
        raise HTTPException(status_code=404, detail="Query or version not found.")
    return restored
