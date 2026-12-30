"""End-to-End FastAPI Integration Tests for MicroSQL Enterprise Studio."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _make_client(tmp_path: Path) -> TestClient:
    app = create_app(
        model_dir=MODELS_DIR,
        workspace_db_path=tmp_path / "workspace.db",
        sandbox_db_path=tmp_path / "demo.db",
        vault_key_path=tmp_path / ".vault.key",
    )
    return TestClient(app)


def test_health_ui_and_model_info(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "MicroSQL Enterprise Studio" in r_ui.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["model_parameters"] <= 5_000_000
    assert body["model_disk_kb"] <= 6 * 1024

    r_info = client.get("/api/llm/model-info")
    assert r_info.status_code == 200
    info = r_info.json()
    assert info["parameters"] <= 5_000_000
    assert info["quantized_disk_mb"] <= 6.0
    assert info["quantization"].startswith("INT8")


def test_llm_endpoints_end_to_end(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    r_und = client.post("/api/llm/understand", json={"sql": "SELECT order_id, total_amount FROM orders WHERE status = 'COMPLETED'", "dialect": "oracle"})
    assert r_und.status_code == 200
    assert r_und.json()["statement_type"] == "SELECT"

    r_rev = client.post("/api/llm/review", json={"sql": "SELECT * FROM orders WHERE YEAR(order_date) = 2025", "dialect": "mssql", "connection_id": "sandbox-mssql"})
    assert r_rev.status_code == 200
    assert r_rev.json()["finding_count"] >= 2

    r_opt = client.post("/api/llm/optimize", json={"sql": "SELECT * FROM orders WHERE YEAR(order_date) = 2025", "dialect": "mssql", "connection_id": "sandbox-mssql"})
    assert r_opt.status_code == 200
    assert "order_id" in r_opt.json()["optimized_sql"]
    assert "2025-01-01" in r_opt.json()["optimized_sql"]

    r_gen = client.post("/api/llm/generate", json={"prompt": "top 5 completed orders in 2025", "dialect": "teradata", "connection_id": "sandbox-teradata"})
    assert r_gen.status_code == 200
    assert "TOP 5" in r_gen.json()["sql"].upper()

    r_tr = client.post("/api/llm/translate", json={"sql": "SELECT TOP (5) order_id FROM orders", "source_dialect": "mssql", "target_dialect": "oracle"})
    assert r_tr.status_code == 200
    assert "FETCH FIRST 5 ROWS ONLY" in r_tr.json()["translated_sql"].upper()

    # Invalid dialect returns 400
    r_bad = client.post("/api/llm/generate", json={"prompt": "orders", "dialect": "bogus_db"})
    assert r_bad.status_code == 400


def test_query_manager_crud_and_version_restore(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # Starter queries seeded automatically
    r_list = client.get("/api/queries")
    assert r_list.status_code == 200
    assert r_list.json()["count"] >= 4

    # Create
    r_create = client.post(
        "/api/queries",
        json={
            "name": "Q1 Revenue Audit",
            "folder": "Finance",
            "dialect": "oracle",
            "sql_text": "SELECT order_id, total_amount FROM orders FETCH FIRST 5 ROWS ONLY",
            "tags": ["finance", "q1"],
        },
    )
    assert r_create.status_code == 201
    qid = r_create.json()["id"]
    assert r_create.json()["version"] == 1

    # Update -> v2
    r_upd = client.put(
        f"/api/queries/{qid}",
        json={"sql_text": "SELECT order_id, total_amount FROM orders ORDER BY total_amount DESC FETCH FIRST 10 ROWS ONLY", "version_note": "Increased limit to 10"},
    )
    assert r_upd.status_code == 200
    assert r_upd.json()["version"] == 2

    # Check versions
    r_vers = client.get(f"/api/queries/{qid}/versions")
    assert r_vers.status_code == 200
    assert r_vers.json()["count"] == 2

    # Restore v1 -> creates v3 with v1 SQL
    r_rest = client.post(f"/api/queries/{qid}/restore", json={"version": 1})
    assert r_rest.status_code == 200
    assert r_rest.json()["version"] == 3
    assert "FETCH FIRST 5 ROWS ONLY" in r_rest.json()["sql_text"]

    # Validate & format endpoints
    r_val = client.post("/api/queries/validate", json={"sql": "SELECT order_id FROM orders LIMIT 5", "dialect": "oracle"})
    assert r_val.status_code == 200 and r_val.json()["valid"] is False

    r_fmt = client.post("/api/queries/format", json={"sql": "select order_id from orders where status='COMPLETED'"})
    assert r_fmt.status_code == 200 and "SELECT order_id" in r_fmt.json()["formatted_sql"]

    # Delete & 404 check
    assert client.delete(f"/api/queries/{qid}").status_code == 200
    assert client.get(f"/api/queries/{qid}").status_code == 404

    # Invalid dialect on saved query create returns 400
    r_bad_q = client.post(
        "/api/queries",
        json={"name": "Bad Dialect", "sql_text": "SELECT 1", "dialect": "unsupported_db"},
    )
    assert r_bad_q.status_code == 400


def test_connections_execution_history_and_agent_api(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    r_conns = client.get("/api/connections")
    assert r_conns.status_code == 200
    assert r_conns.json()["count"] >= 5

    r_drv = client.get("/api/connections/drivers")
    assert r_drv.status_code == 200
    assert "oracle" in r_drv.json()["drivers"]
    assert "teradata" in r_drv.json()["drivers"]

    r_test = client.post("/api/connections/sandbox-teradata/test")
    assert r_test.status_code == 200 and r_test.json()["connected"] is True

    r_schema = client.get("/api/connections/sandbox-teradata/schema")
    assert r_schema.status_code == 200 and r_schema.json()["table_count"] >= 8

    r_exec = client.post(
        "/api/connections/execute",
        json={"connection_id": "sandbox-teradata", "sql": "SELECT TOP 3 order_id, total_amount FROM orders ORDER BY total_amount DESC"},
    )
    assert r_exec.status_code == 200
    assert r_exec.json()["success"] is True
    assert r_exec.json()["row_count"] == 3

    r_hist = client.get("/api/connections/history")
    assert r_hist.status_code == 200 and r_hist.json()["count"] >= 1

    # Explain Plan endpoint
    r_exp = client.post(
        "/api/connections/explain",
        json={
            "connection_id": "sandbox-oracle",
            "sql": "SELECT order_id, total_amount FROM orders WHERE status = 'COMPLETED' ORDER BY total_amount DESC FETCH FIRST 5 ROWS ONLY",
        },
    )
    assert r_exp.status_code == 200
    exp_body = r_exp.json()
    assert exp_body["success"] is True
    assert exp_body["engine"] == "oracle"
    assert len(exp_body["plan_lines"]) >= 1
    assert len(exp_body["plan_rows"]) >= 1

    # Agent API
    r_agent = client.post(
        "/api/agent/run",
        json={
            "connection_id": "sandbox-oracle",
            "mode": "generate_and_verify",
            "prompt": "top 5 orders in 2025 by total_amount",
        },
    )
    assert r_agent.status_code == 200
    assert r_agent.json()["verdict"] == "VERIFIED"
    assert r_agent.json()["query_result"]["row_count"] == 5


def test_web_ide_static_assets_and_enterprise_controls(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    html = client.get("/").text
    js = client.get("/static/app.js").text
    css = client.get("/static/styles.css").text

    assert "btnExplainPlan" in html
    assert "btnDeleteConn" in html
    assert 'data-dock="plan"' in html
    assert "connectionsList" in html
    assert "/api/connections/explain" in js
    assert "getSelectedOrFullSql" in js
    assert 'e.key === "Tab"' in js
    assert "confirmDeleteQuery" in js
    assert "confirmDeleteConnection" in js
    assert "prompt(" not in js
    assert "alert(" not in js
    assert ".btn-danger" in css


def test_api_connections_adapter_options_and_health_endpoint(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # Create connection with R3 adapter config options
    r_create = client.post(
        "/api/connections",
        json={
            "name": "Enterprise Sandbox Oracle",
            "engine": "oracle",
            "host": "ora.sandbox.local",
            "port": 1521,
            "service_name": "ORCLPDB1",
            "username": "erp_ro",
            "read_only": True,
            "use_sandbox_emulation": True,
            "ssl_mode": "verify-full",
            "pool_size": 6,
            "max_retries": 3,
        },
    )
    assert r_create.status_code == 201
    created = r_create.json()
    cid = created["id"]
    assert created["ssl_mode"] == "verify-full"
    assert created["pool_size"] == 6
    assert created["max_retries"] == 3

    # Health check returns sandbox telemetry (12 tables, 39,155 rows)
    r_health = client.get(f"/api/connections/{cid}/health")
    assert r_health.status_code == 200
    h_body = r_health.json()
    assert h_body["connected"] is True
    assert h_body["table_count"] == 12
    assert h_body["total_rows"] == 39155

    # Invalid adapter configuration returns 400
    r_bad = client.post(
        "/api/connections",
        json={
            "name": "Bad SSL",
            "engine": "mysql",
            "host": "mysql.local",
            "ssl_mode": "broken_mode",
            "use_sandbox_emulation": False,
        },
    )
    assert r_bad.status_code == 400

    # Nonexistent connection health check returns 404
    assert client.get("/api/connections/nonexistent-id/health").status_code == 404
