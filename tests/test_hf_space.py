"""Tests for Hugging Face model card widget examples and Static Pyodide demo Space (Fix 4)."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from micro_llm.inference import MicroSQLInferenceEngine
from micro_llm.sdk import MicroSQLClient
from scripts.export_microsql_llm import STANDALONE_README
from scripts.publish_hf_space import verify_hf_space
from scripts.publish_to_huggingface import (
    DEFAULT_SPACE_URL,
    HF_MODEL_CARD,
    prepare_hf_bundle,
    verify_hf_bundle,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
SPACE_DIR = REPO_ROOT / "deploy" / "hf_space"
SPACE_APP_PATH = SPACE_DIR / "app.py"

EXPECTED_WIDGET_ENTRIES = [
    {
        "text": "<|task:generate|><|dialect:mssql|><|schema|>orders(order_id,customer_id,status,total_amount,order_date)<|in|>Top 5 completed orders by total amount, highest first<|out|>",
        "example_title": "MSSQL: top 5 orders",
    },
    {
        "text": "<|task:generate|><|dialect:oracle|><|schema|>orders(order_id,status,order_date)<|in|>Count orders placed in December 2025<|out|>",
        "example_title": "Oracle: date filter",
    },
    {
        "text": "<|task:generate|><|dialect:mysql|><|schema|>orders(order_id,status)<|in|>Number of orders per status<|out|>",
        "example_title": "MySQL: group by",
    },
]


def _load_space_app_module() -> Any:
    prev = os.environ.get("MICROSQL_SPACE_NO_AUTO_INIT")
    prev_bytecode = sys.dont_write_bytecode
    os.environ["MICROSQL_SPACE_NO_AUTO_INIT"] = "1"
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("test_microsql_space_app", SPACE_APP_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = prev_bytecode
        if prev is None:
            os.environ.pop("MICROSQL_SPACE_NO_AUTO_INIT", None)
        else:
            os.environ["MICROSQL_SPACE_NO_AUTO_INIT"] = prev


def test_model_card_widget_yaml_and_direct_sql_outputs(tmp_path: Path) -> None:
    assert HF_MODEL_CARD.startswith("---\n")
    fm_raw = HF_MODEL_CARD[4:].split("\n---\n", 1)[0]
    fm = yaml.safe_load(fm_raw)
    assert isinstance(fm, dict)
    assert fm.get("widget") == EXPECTED_WIDGET_ENTRIES

    engine = MicroSQLInferenceEngine.load(MODELS_DIR)
    for entry in EXPECTED_WIDGET_ENTRIES:
        out = engine.generate(entry["text"], max_new_tokens=96, temperature=0.0)
        sql_text = out["text"].strip()
        assert sql_text.upper().startswith(("SELECT", "WITH")), (
            f"Widget '{entry['example_title']}' returned non-SQL: {sql_text!r}"
        )
        assert "FROM" in sql_text.upper()

    staging = tmp_path / "hf_bundle_widget_check"
    prepare_hf_bundle(staging)
    report = verify_hf_bundle(staging)
    assert report["valid"] is True, report["errors"]
    assert report["widget_count"] == 3
    assert all(item["is_sql"] for item in report["widget_results"])


def test_demo_space_linked_from_model_card_and_both_readmes() -> None:
    assert DEFAULT_SPACE_URL in HF_MODEL_CARD
    assert DEFAULT_SPACE_URL in STANDALONE_README
    root_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert DEFAULT_SPACE_URL in root_readme


def test_verify_hf_space_and_rejects_broken_copy(tmp_path: Path) -> None:
    all_files = ("README.md", "index.html", "worker.js", "space_runner.py", "app.py", "requirements.txt")
    report = verify_hf_space(space_dir=SPACE_DIR, model_dir=MODELS_DIR)
    assert report["valid"] is True, report["errors"]
    assert report["sdk"] == "static"
    assert report["static_upload_files"] == ["README.md", "index.html", "worker.js", "space_runner.py"]
    assert report["requirements"] == ["gradio", "numpy", "huggingface_hub"]
    assert report["smoke"]["sql"].upper().startswith(("SELECT", "WITH"))
    assert "Status: VALID" in report["smoke"]["validity"]
    assert "ms" in report["smoke"]["latency"]

    # Forbidden __pycache__ file should be rejected
    bad_dir = tmp_path / "bad_space"
    bad_dir.mkdir()
    for fname in all_files:
        (bad_dir / fname).write_text((SPACE_DIR / fname).read_text(encoding="utf-8"), encoding="utf-8")
    pycache = bad_dir / "__pycache__"
    pycache.mkdir()
    (pycache / "app.cpython-314.pyc").write_bytes(b"pyc")
    bad_report = verify_hf_space(space_dir=bad_dir, model_dir=MODELS_DIR)
    assert bad_report["valid"] is False
    assert any("Forbidden file" in e for e in bad_report["errors"])

    # Legacy MicroSQl-LLM typo in worker.js or app.py must be rejected
    typo_dir = tmp_path / "typo_space"
    typo_dir.mkdir()
    for fname in all_files:
        content = (SPACE_DIR / fname).read_text(encoding="utf-8")
        if fname == "worker.js":
            content = content.replace("daoud88/MicroSQL-LLM", "daoud88/MicroSQl-LLM", 1)
        if fname == "app.py":
            content = content.replace("daoud88/MicroSQL-LLM", "daoud88/MicroSQl-LLM", 1)
        (typo_dir / fname).write_text(content, encoding="utf-8")
    typo_report = verify_hf_space(space_dir=typo_dir, model_dir=MODELS_DIR)
    assert typo_report["valid"] is False
    assert any("worker.js" in e and "MicroSQl-LLM" in e for e in typo_report["errors"])
    assert any("app.py" in e and "MicroSQl-LLM" in e for e in typo_report["errors"])


def test_space_parse_schema_input_variants_and_errors() -> None:
    mod = _load_space_app_module()

    assert mod.parse_schema_input("") is None
    assert mod.parse_schema_input("   \n  ") is None
    assert mod.parse_schema_input(None) is None

    single = mod.parse_schema_input("orders(order_id, customer_id, status)")
    assert single == {"orders": ["order_id", "customer_id", "status"]}

    multi_semi = mod.parse_schema_input("orders(order_id,status);customers(customer_id,region)")
    assert multi_semi == {
        "orders": ["order_id", "status"],
        "customers": ["customer_id", "region"],
    }

    multi_lines = mod.parse_schema_input(
        "dbo.orders(order_id, total_amount)\ncustomers(customer_id, name)"
    )
    assert multi_lines == {
        "dbo.orders": ["order_id", "total_amount"],
        "customers": ["customer_id", "name"],
    }

    as_json = mod.parse_schema_input('{"orders": ["order_id", "status"]}')
    assert as_json == {"orders": ["order_id", "status"]}

    for bad in (
        "orders without parens",
        "orders()",
        "{bad json",
        "{}",
        '{"orders": []}',
    ):
        with pytest.raises(ValueError):
            mod.parse_schema_input(bad)


def test_space_run_task_all_tasks_and_edge_cases() -> None:
    mod = _load_space_app_module()
    client = MicroSQLClient(model_dir=MODELS_DIR, mode="hybrid")
    schema_full = "orders(order_id,customer_id,status,total_amount,order_date)"

    # All 3 Space headline generation examples must validate AND actually answer the prompt
    mssql_sql, mssql_val, mssql_lat = mod.run_task(
        "mssql", "generate", "Top 5 completed orders by total_amount descending", schema_full, client=client
    )
    mssql_u = " ".join(mssql_sql.upper().split())
    assert "TOP (5)" in mssql_u
    assert "STATUS = 'COMPLETED'" in mssql_u
    assert "ORDER BY TOTAL_AMOUNT DESC" in mssql_u
    assert "GROUP BY" not in mssql_u
    assert "Status: VALID" in mssql_val and "ms" in mssql_lat

    oracle_sql, oracle_val, oracle_lat = mod.run_task(
        "oracle",
        "generate",
        "List completed orders placed in 2025",
        "orders(order_id,status,order_date)",
        client=client,
    )
    oracle_u = " ".join(oracle_sql.upper().split())
    assert "DATE '2025-01-01'" in oracle_u
    assert "DATE '2026-01-01'" in oracle_u
    assert "STATUS = 'COMPLETED'" in oracle_u
    assert "GROUP BY" not in oracle_u
    assert "Status: VALID" in oracle_val and "ms" in oracle_lat

    mysql_sql, mysql_val, mysql_lat = mod.run_task(
        "mysql", "generate", "Count orders grouped by status", "orders(order_id,status)", client=client
    )
    mysql_u = " ".join(mysql_sql.upper().split())
    assert "COUNT(*)" in mysql_u
    assert "GROUP BY STATUS" in mysql_u
    assert "ROW_NUMBER" not in mysql_u
    assert "Status: VALID" in mysql_val and "ms" in mysql_lat

    # Generate with empty optional schema (uses default schema)
    sql_no_schema, val_no_schema, _ = mod.run_task(
        "oracle", "generate", "top 5 completed orders in 2025", "", client=client
    )
    assert "FETCH FIRST 5 ROWS ONLY" in sql_no_schema.upper()
    assert "Status: VALID" in val_no_schema

    # Validate (invalid Oracle LIMIT 5 vs valid Oracle FETCH FIRST)
    _, val_bad, lat_bad = mod.run_task(
        "oracle", "validate", "SELECT order_id FROM orders LIMIT 5", "orders(order_id,status)", client=client
    )
    assert "Status: INVALID" in val_bad
    assert "Neural Validity Head:" in val_bad
    assert "ms" in lat_bad

    _, val_ok, _ = mod.run_task(
        "oracle",
        "validate",
        "SELECT order_id FROM orders FETCH FIRST 5 ROWS ONLY",
        "orders(order_id,status)",
        client=client,
    )
    assert "Status: VALID" in val_ok

    # Review
    _, rev_out, _ = mod.run_task(
        "mssql", "review", "SELECT * FROM orders WHERE YEAR(order_date) = 2025", schema_full, client=client
    )
    assert "Quality Score:" in rev_out
    assert "Neural Validity Head:" in rev_out

    # Optimize
    opt_sql, opt_val, _ = mod.run_task(
        "mssql", "optimize", "SELECT * FROM orders WHERE YEAR(order_date) = 2025", schema_full, client=client
    )
    assert "2025-01-01" in opt_sql
    assert "Status: VALID" in opt_val
    assert "Expanded SELECT *" in opt_val
    assert "YEAR(" in opt_val

    # Understand
    _, und_out, _ = mod.run_task(
        "oracle", "understand", "SELECT order_id FROM orders FETCH FIRST 5 ROWS ONLY", "", client=client
    )
    assert "Summary:" in und_out
    assert "Status: VALID" in und_out

    # Translate (auto-detects MSSQL source -> Oracle target)
    tr_sql, tr_val, _ = mod.run_task(
        "oracle",
        "translate",
        "SELECT TOP (5) order_id, total_amount FROM orders ORDER BY total_amount DESC",
        "orders(order_id,total_amount)",
        client=client,
    )
    assert "FETCH FIRST 5 ROWS ONLY" in tr_sql.upper()
    assert "Status: VALID" in tr_val
    assert "Neural Validity Head:" in tr_val

    # Translate: LIMIT 5 -> Oracle must detect MySQL source syntactically (not misclassify as oracle)
    tr_limit_sql, tr_limit_val, _ = mod.run_task(
        "oracle",
        "translate",
        "SELECT order_id FROM orders LIMIT 5",
        "orders(order_id,status)",
        client=client,
    )
    assert "FETCH FIRST 5 ROWS ONLY" in tr_limit_sql.upper()
    assert "LIMIT" not in tr_limit_sql.upper()
    assert "Translation: mysql -> oracle" in tr_limit_val
    assert "Status: VALID" in tr_limit_val

    # Translate: user-provided schema must be passed to post-translation validation (catches unknown table SCH001)
    _, tr_bad_schema_val, _ = mod.run_task(
        "oracle",
        "translate",
        "SELECT TOP (5) order_id FROM unknown_table",
        "orders(order_id,total_amount)",
        client=client,
    )
    assert "SCH001" in tr_bad_schema_val
    assert "unknown_table" in tr_bad_schema_val
    assert "warnings=1" in tr_bad_schema_val

    # Generate fallback in pure-neural mode must validate via client.validate() instead of printing INVALID (errors=0)
    neural_client = MicroSQLClient(model_dir=MODELS_DIR, mode="neural")
    n_sql, n_val, _ = mod.run_task(
        "oracle",
        "generate",
        "Count orders placed in December 2025",
        "orders(order_id,status,order_date)",
        client=neural_client,
    )
    assert n_sql.upper().startswith(("SELECT", "WITH"))
    assert "Neural Validity Head:" in n_val
    assert "Status: VALID" in n_val

    # Edge cases: empty prompt, invalid dialect, invalid task, malformed schema
    sql_empty, val_empty, _ = mod.run_task("mssql", "generate", "   ", "", client=client)
    assert sql_empty == ""
    assert "INVALID" in val_empty

    _, val_bad_dialect, _ = mod.run_task("postgres", "generate", "top 5 orders", "", client=client)
    assert "Unsupported dialect" in val_bad_dialect

    _, val_bad_task, _ = mod.run_task("mssql", "drop_db", "top 5 orders", "", client=client)
    assert "Unsupported task" in val_bad_task

    _, val_bad_schema, _ = mod.run_task("mssql", "generate", "top 5 orders", "bad schema", client=client)
    assert "INVALID SCHEMA" in val_bad_schema


def test_space_hub_bootstrap_and_from_hub_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify standalone Space bootstrap downloads from Hub snapshot and loads hybrid MicroSQLClient."""
    staging = tmp_path / "hf_snapshot"
    prepare_hf_bundle(staging)

    calls: list[dict[str, Any]] = []

    def _fake_snapshot_download(**kwargs: Any) -> str:
        calls.append(dict(kwargs))
        return str(staging)

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.snapshot_download = _fake_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setenv("MICROSQL_FORCE_HUB_BOOTSTRAP", "1")
    monkeypatch.delenv("MICROSQL_MODEL_DIR", raising=False)

    mod = _load_space_app_module()
    assert mod.MODEL_REPO_ID == "daoud88/MicroSQL-LLM"
    loaded = mod.load_client(repo_id="daoud88/MicroSQL-LLM", mode="hybrid")
    assert loaded.mode == "hybrid"
    assert len(calls) >= 2
    assert calls[0]["repo_id"] == "daoud88/MicroSQL-LLM"
    assert "micro_llm/*" in calls[0]["allow_patterns"]
    assert "sql_engine/*" in calls[0]["allow_patterns"]
    assert calls[1]["repo_id"] == "daoud88/MicroSQL-LLM"

    sql_out, val_out, lat_out = mod.run_task(
        "oracle",
        "generate",
        "top 5 completed orders in 2025",
        "orders(order_id,customer_id,status,total_amount,order_date)",
        client=loaded,
    )
    assert "FETCH FIRST 5 ROWS ONLY" in sql_out.upper()
    assert "Status: VALID" in val_out
    assert "ms" in lat_out


def test_pyodide_worker_runtime_files_isolated_import_and_run(tmp_path: Path) -> None:
    """Prove worker.js RUNTIME_FILES alone can run hybrid MicroSQLClient with zero missing imports."""
    import re
    import shutil
    import subprocess

    worker_text = (SPACE_DIR / "worker.js").read_text(encoding="utf-8")
    m = re.search(r"const RUNTIME_FILES\s*=\s*\[([\s\S]*?)\];", worker_text)
    assert m is not None, "RUNTIME_FILES array not found in worker.js"
    runtime_files = re.findall(r'"([^"]+)"', m.group(1))

    for required in (
        "micro_llm/context_pack.py",
        "micro_llm/repair.py",
        "micro_llm/workflows.py",
        "sql_engine/oracle_pack.py",
        "sql_engine/teradata_pack.py",
    ):
        assert required in runtime_files, f"Missing {required} from worker.js RUNTIME_FILES"

    iso_root = tmp_path / "pyodide_workspace"
    iso_models = iso_root / "models"
    iso_models.mkdir(parents=True)
    for model_name in ("config.json", "tokenizer.json", "micro_sql_llm.npz"):
        shutil.copy2(MODELS_DIR / model_name, iso_models / model_name)
    shutil.copy2(SPACE_DIR / "space_runner.py", iso_root / "space_runner.py")

    for rel in runtime_files:
        src = REPO_ROOT / rel
        assert src.is_file(), f"worker.js lists nonexistent file: {rel}"
        dst = iso_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    probe_code = (
        "import json, space_runner\n"
        "from micro_llm.sdk import MicroSQLClient\n"
        "client = MicroSQLClient(model_dir='models', mode='hybrid')\n"
        "sql, validity, latency = space_runner.run_task(\n"
        "    dialect='teradata', task='generate',\n"
        "    prompt='Total sales by month in 2025',\n"
        "    schema_text='sales(sale_id,sale_date,amount)',\n"
        "    client=client,\n"
        ")\n"
        "print(json.dumps({'sql': sql, 'validity': validity, 'latency': latency}))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(iso_root)}
    cp = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(iso_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp.returncode == 0, f"Isolated Pyodide runtime failed:\nSTDOUT:{cp.stdout}\nSTDERR:{cp.stderr}"
    import json

    out = json.loads(cp.stdout)
    assert "TRUNC(" in out["sql"].upper()
    assert "DATE_FORMAT" not in out["sql"].upper()
    assert "Status: VALID" in out["validity"]
