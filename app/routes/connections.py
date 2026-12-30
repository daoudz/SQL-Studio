"""Enterprise DB Connections, Schema Introspection, Guarded Execution, and Audit Trail Endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from app.schemas import ConnectionCreateRequest, ExecuteQueryRequest, ExplainQueryRequest


router = APIRouter(prefix="/api/connections", tags=["Database Connections"])


@router.get("/drivers")
def list_drivers(request: Request) -> dict:
    return {"drivers": request.app.state.conn_manager.driver_diagnostics()}


@router.get("/history")
def execution_history(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    connection_id: str | None = Query(default=None),
) -> dict:
    events = request.app.state.storage.list_audit_events(limit=limit, connection_id=connection_id)
    return {"count": len(events), "events": events}


@router.post("/execute")
def execute_query(req: ExecuteQueryRequest, request: Request) -> dict:
    res = request.app.state.conn_manager.execute_query(
        conn_id=req.connection_id,
        sql=req.sql,
        max_rows=req.max_rows,
        allow_destructive=req.allow_destructive,
        actor="sql_editor",
    )
    return res.to_dict()


@router.post("/explain")
def explain_query(req: ExplainQueryRequest, request: Request) -> dict:
    res = request.app.state.conn_manager.explain_query(
        conn_id=req.connection_id,
        sql=req.sql,
        actor="sql_editor",
    )
    return res.to_dict()


@router.get("")
def list_connections(request: Request) -> dict:
    items = request.app.state.conn_manager.list_connections()
    return {"count": len(items), "connections": items}


@router.post("", status_code=201)
def create_connection(req: ConnectionCreateRequest, request: Request) -> dict:
    try:
        return request.app.state.conn_manager.create_connection(
            name=req.name,
            engine=req.engine,
            host=req.host,
            port=req.port,
            database=req.database,
            service_name=req.service_name,
            username=req.username,
            password=req.password,
            read_only=req.read_only,
            max_rows=req.max_rows,
            timeout_seconds=req.timeout_seconds,
            use_sandbox_emulation=req.use_sandbox_emulation,
            ssl_mode=req.ssl_mode,
            pool_size=req.pool_size,
            max_retries=req.max_retries,
            extra_options=req.extra_options,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/{connection_id}")
def delete_connection(connection_id: str, request: Request) -> dict:
    deleted = request.app.state.conn_manager.delete_connection(connection_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Connection not found.")
    return {"deleted": True, "id": connection_id}


@router.post("/{connection_id}/test")
def test_connection(connection_id: str, request: Request) -> dict:
    return request.app.state.conn_manager.test_connection(connection_id)


@router.get("/{connection_id}/health")
def health_check(connection_id: str, request: Request) -> dict:
    if request.app.state.conn_manager.get_config(connection_id) is None:
        raise HTTPException(status_code=404, detail="Connection not found.")
    return request.app.state.conn_manager.health_check(connection_id)


@router.get("/{connection_id}/schema")
def get_schema(connection_id: str, request: Request) -> dict:
    try:
        return request.app.state.conn_manager.introspect_schema(connection_id).to_dict()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
