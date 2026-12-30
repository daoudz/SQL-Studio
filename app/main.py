"""FastAPI Entrypoint for Enterprise SQL Studio & Micro-SQL-LLM Backend."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agent.sql_agent import AutonomousSQLAgent
from app.routes import agent as agent_routes
from app.routes import connections as conn_routes
from app.routes import llm as llm_routes
from app.routes import openai_compat as openai_compat_routes
from app.routes import queries as query_routes
from app.storage import WorkspaceStorage
from db_connectors.manager import ConnectionManager
from db_connectors.security import CredentialVault
from micro_llm.service import MicroSQLLLMService


STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    model_dir: str | Path | None = None,
    workspace_db_path: str | Path | None = None,
    sandbox_db_path: str | Path | None = None,
    vault_key_path: str | Path | None = None,
) -> FastAPI:
    app = FastAPI(
        title="MicroSQL Enterprise Studio",
        description="Enterprise SQL Editor, Multi-Engine Query Manager, Autonomous Verification Agent, and Ultra-Compact Micro-SQL-LLM (<1MB INT8) for Oracle, Teradata, MSSQL, and MySQL.",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    storage = WorkspaceStorage(db_path=workspace_db_path)
    storage.seed_starter_queries()

    vault = CredentialVault(key_path=vault_key_path)
    conn_manager = ConnectionManager(storage=storage, vault=vault, sandbox_db_path=sandbox_db_path)
    llm_service = MicroSQLLLMService(model_dir=model_dir)
    sql_agent = AutonomousSQLAgent(llm_service=llm_service, conn_manager=conn_manager)

    app.state.storage = storage
    app.state.conn_manager = conn_manager
    app.state.llm_service = llm_service
    app.state.sql_agent = sql_agent

    app.include_router(llm_routes.router)
    app.include_router(openai_compat_routes.router)
    app.include_router(query_routes.router)
    app.include_router(conn_routes.router)
    app.include_router(agent_routes.router)

    @app.get("/api/health", tags=["System"])
    def health() -> dict:
        info = app.state.llm_service.model_info()
        return {
            "status": "ok",
            "model_name": info["model_name"],
            "model_parameters": info["parameters"],
            "model_disk_kb": info["quantized_disk_kb"],
            "connections_count": len(app.state.conn_manager.list_connections()),
            "saved_queries_count": len(app.state.storage.list_queries()),
        }

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_ide() -> FileResponse:
            return FileResponse(str(STATIC_DIR / "index.html"))

    return app


app = create_app()
