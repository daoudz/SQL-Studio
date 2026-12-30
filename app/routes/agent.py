"""Autonomous SQL Agent API Endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.schemas import AgentRunRequest


router = APIRouter(prefix="/api/agent", tags=["Autonomous SQL Agent"])


@router.post("/run")
def run_agent(req: AgentRunRequest, request: Request) -> dict:
    try:
        return request.app.state.sql_agent.run(
            connection_id=req.connection_id,
            mode=req.mode,
            prompt=req.prompt,
            sql=req.sql,
            dialect=req.dialect,
            max_retries=req.max_retries,
            verify_equivalence=req.verify_equivalence,
            allow_destructive=req.allow_destructive,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
