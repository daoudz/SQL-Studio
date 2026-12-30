"""Gradio Demo Space for MicroSQL-LM-4.0M-INT8-v2 (daoud88/microsql-lm-demo).

Runs on Hugging Face Spaces CPU Basic using only ``gradio``, ``numpy``, and
``huggingface_hub``. At startup it bootstraps the lightweight pure-NumPy
``micro_llm`` and ``sql_engine`` modules from ``daoud88/MicroSQL-LLM`` when not
already present on ``sys.path``, then loads
``MicroSQLClient.from_hub("daoud88/MicroSQL-LLM", mode="hybrid")`` once.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

MODEL_REPO_ID = os.environ.get("MICROSQL_REPO_ID", "daoud88/MicroSQL-LLM")
MODEL_URL = f"https://huggingface.co/{MODEL_REPO_ID}"
GITHUB_MODEL_URL = "https://github.com/daoudz/MicroSQL-LLM"
GITHUB_IDE_URL = "https://github.com/daoudz/SQL-Studio"

SUPPORTED_DIALECTS = ("mssql", "oracle", "teradata", "mysql", "sqlite")
SUPPORTED_TASKS = ("generate", "validate", "review", "optimize", "understand", "translate")

BOOTSTRAP_ALLOW_PATTERNS = [
    "config.json",
    "tokenizer.json",
    "micro_sql_llm.npz",
    "training_metrics.json",
    "micro_llm/*",
    "sql_engine/*",
]

EXAMPLES: list[list[str]] = [
    [
        "mssql",
        "generate",
        "Top 5 completed orders by total amount, highest first",
        "orders(order_id,customer_id,status,total_amount,order_date)",
    ],
    [
        "oracle",
        "generate",
        "Count orders placed in December 2025",
        "orders(order_id,status,order_date)",
    ],
    [
        "mysql",
        "generate",
        "Number of orders per status",
        "orders(order_id,status)",
    ],
    [
        "oracle",
        "validate",
        "SELECT order_id FROM orders LIMIT 5",
        "orders(order_id,status)",
    ],
    [
        "mssql",
        "optimize",
        "SELECT * FROM orders WHERE YEAR(order_date) = 2025",
        "orders(order_id,customer_id,status,total_amount,order_date)",
    ],
    [
        "oracle",
        "translate",
        "SELECT TOP (5) order_id, total_amount FROM orders ORDER BY total_amount DESC",
        "orders(order_id,total_amount)",
    ],
]

_TABLE_SPEC_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)\s*\(([^)]+)\)$")
_CLIENT: Any | None = None


def ensure_runtime_importable(repo_id: str = MODEL_REPO_ID) -> Path | None:
    """Ensure ``micro_llm`` and ``sql_engine`` are importable on ``sys.path``.

    Inside a standalone Hugging Face Space container, only ``app.py`` and
    ``requirements.txt`` exist initially, so we fetch the lightweight pure-NumPy
    runtime packages from the Hub model snapshot before importing ``MicroSQLClient``.
    """
    force_hub = os.environ.get("MICROSQL_FORCE_HUB_BOOTSTRAP") == "1"
    if not force_hub:
        try:
            import micro_llm.sdk  # noqa: F401
            import sql_engine  # noqa: F401

            return None
        except ImportError:
            pass

        # Local checkout fallback when invoked via `python deploy/hf_space/app.py`
        for parent in Path(__file__).resolve().parents:
            if (parent / "micro_llm" / "sdk.py").is_file() and (parent / "sql_engine" / "__init__.py").is_file():
                parent_str = str(parent)
                if parent_str not in sys.path:
                    sys.path.insert(0, parent_str)
                return parent

    from huggingface_hub import snapshot_download

    snapshot_dir = snapshot_download(
        repo_id=repo_id,
        allow_patterns=BOOTSTRAP_ALLOW_PATTERNS,
    )
    if snapshot_dir not in sys.path:
        sys.path.insert(0, snapshot_dir)
    return Path(snapshot_dir)


def load_client(
    repo_id: str = MODEL_REPO_ID,
    mode: str = "hybrid",
    model_dir: str | Path | None = None,
) -> Any:
    """Load ``MicroSQLClient`` once (from Hugging Face Hub by default)."""
    ensure_runtime_importable(repo_id=repo_id)
    from micro_llm.sdk import MicroSQLClient

    explicit_dir = model_dir or os.environ.get("MICROSQL_MODEL_DIR")
    if explicit_dir:
        return MicroSQLClient.from_pretrained(explicit_dir, mode=mode)
    return MicroSQLClient.from_hub(repo_id, mode=mode)


def get_client() -> Any:
    """Return the process-wide cached ``MicroSQLClient`` instance."""
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = load_client(repo_id=MODEL_REPO_ID, mode="hybrid")
    return _CLIENT


def parse_schema_input(raw_schema: str | None) -> dict[str, list[str]] | None:
    """Parse optional schema text in compact or JSON format.

    Accepted formats:
    - Compact semicolon- or newline-separated:
      ``orders(order_id,status,total_amount);customers(customer_id,region)``
    - JSON object:
      ``{"orders": ["order_id", "status", "total_amount"]}``
    """
    if not raw_schema or not raw_schema.strip():
        return None
    text = raw_schema.strip()
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON schema: {exc}") from exc
        if not isinstance(parsed, dict) or not parsed:
            raise ValueError("JSON schema must be a non-empty object mapping table names to column lists.")
        schema: dict[str, list[str]] = {}
        for tbl, cols in parsed.items():
            tbl_name = str(tbl).strip()
            if not tbl_name or not isinstance(cols, list) or not cols:
                raise ValueError(f"Schema entry for '{tbl}' must map to a non-empty list of column names.")
            cleaned_cols = [str(c).strip() for c in cols if str(c).strip()]
            if not cleaned_cols:
                raise ValueError(f"Schema entry for '{tbl}' has no valid column names.")
            schema[tbl_name] = cleaned_cols
        return schema

    schema = {}
    entries = [chunk.strip() for chunk in re.split(r"[;\n]+", text) if chunk.strip()]
    for entry in entries:
        match = _TABLE_SPEC_RE.match(entry)
        if not match:
            raise ValueError(
                f"Could not parse schema entry '{entry}'. "
                "Use format: orders(order_id,customer_id,status,total_amount)"
            )
        tbl_name = match.group(1).strip()
        cols = [c.strip() for c in match.group(2).split(",") if c.strip()]
        if not cols:
            raise ValueError(f"Schema entry '{entry}' must list at least one column.")
        schema[tbl_name] = cols
    return schema or None


def _format_issues(issues: list[dict[str, Any]] | None) -> list[str]:
    if not issues:
        return []
    lines: list[str] = []
    for item in issues[:8]:
        sev = str(item.get("severity", "info")).upper()
        code = str(item.get("code", "")).strip()
        msg = str(item.get("message", "")).strip()
        prefix = f"[{sev}] {code}: " if code else f"[{sev}] "
        lines.append(f"- {prefix}{msg}")
    return lines


def _format_validation_block(
    validation: dict[str, Any],
    *,
    neural_validity_score: float | None = None,
    neural_predicted_valid: bool | None = None,
    extra_lines: list[str] | None = None,
) -> str:
    is_valid = bool(validation.get("valid", False))
    status = "VALID" if is_valid else "INVALID"
    err_cnt = int(validation.get("error_count", 0))
    warn_cnt = int(validation.get("warning_count", 0))
    lines = [f"Status: {status} (errors={err_cnt}, warnings={warn_cnt})"]
    if neural_validity_score is not None:
        pred_txt = "valid" if neural_predicted_valid else "invalid"
        lines.append(f"Neural Validity Head: {neural_validity_score:.4f} (predicted: {pred_txt})")
    if extra_lines:
        lines.extend(extra_lines)
    lines.extend(_format_issues(validation.get("issues")))
    return "\n".join(lines)


def _format_latency(wall_ms: float, result: dict[str, Any]) -> str:
    telemetry = result.get("neural_telemetry") or {}
    neural_ms = telemetry.get("latency_ms")
    gen_tokens = telemetry.get("generated_tokens")
    parts = [f"{wall_ms:.1f} ms total"]
    if isinstance(neural_ms, (int, float)):
        parts.append(f"neural: {float(neural_ms):.1f} ms")
    if isinstance(gen_tokens, int) and gen_tokens > 0:
        parts.append(f"tokens: {gen_tokens}")
    return " | ".join(parts)


def _detect_source_dialect(sql: str, client: Any) -> str:
    """Detect source SQL dialect using AST syntax markers first, falling back to neural analyzer."""
    try:
        from sql_engine.parser import parse_sql

        parsed = parse_sql(sql)
        scores = parsed.dialect_scores or {}
        if scores and max(scores.values()) > 0.2001:
            detected = parsed.detected_dialect.value.lower()
            if detected in SUPPORTED_DIALECTS:
                return detected
    except ImportError:
        pass

    analysis = client.analyze(sql)
    detected = str(analysis.get("predicted_dialect") or "mssql").lower()
    return detected if detected in SUPPORTED_DIALECTS else "mssql"


def run_task(
    dialect: str,
    task: str,
    prompt: str,
    schema_text: str = "",
    *,
    client: Any | None = None,
) -> tuple[str, str, str]:
    """Run a MicroSQL-LM task and return ``(sql_output, validity_summary, latency)``."""
    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        return "", "INVALID: Please enter a natural-language prompt or SQL query.", "0.0 ms"

    clean_dialect = (dialect or "mssql").strip().lower()
    if clean_dialect not in SUPPORTED_DIALECTS:
        return "", f"INVALID: Unsupported dialect '{dialect}'. Choose from {', '.join(SUPPORTED_DIALECTS)}.", "0.0 ms"

    clean_task = (task or "generate").strip().lower()
    if clean_task not in SUPPORTED_TASKS:
        return "", f"INVALID: Unsupported task '{task}'. Choose from {', '.join(SUPPORTED_TASKS)}.", "0.0 ms"

    try:
        schema_tables = parse_schema_input(schema_text)
    except ValueError as exc:
        return "", f"INVALID SCHEMA: {exc}", "0.0 ms"

    active_client = client if client is not None else get_client()

    t0 = time.perf_counter()
    try:
        if clean_task == "generate":
            res = active_client.generate(
                prompt=clean_prompt,
                dialect=clean_dialect,
                schema_tables=schema_tables,
            )
            sql_out = str(res.get("sql", "")).strip()
            validation = res.get("validation")
            if not isinstance(validation, dict) or "valid" not in validation:
                if sql_out:
                    validation = active_client.validate(
                        sql=sql_out,
                        dialect=clean_dialect,
                        schema_tables=schema_tables,
                    )
                else:
                    validation = {
                        "valid": False,
                        "error_count": 1,
                        "warning_count": 0,
                        "issues": [{"severity": "error", "message": "Model returned empty SQL."}],
                    }
            wall_ms = (time.perf_counter() - t0) * 1000.0
            source_mode = "neural direct" if res.get("used_neural_direct") else "hybrid schema-grounded"
            extra = [f"Dialect: {clean_dialect} | Mode: {source_mode}"]
            if res.get("tables_used"):
                extra.append(f"Tables: {', '.join(res['tables_used'])}")
            validity_out = _format_validation_block(
                validation,
                neural_validity_score=validation.get("neural_validity_score"),
                neural_predicted_valid=validation.get("neural_predicted_valid"),
                extra_lines=extra,
            )
            return sql_out, validity_out, _format_latency(wall_ms, res)

        if clean_task == "validate":
            res = active_client.validate(
                sql=clean_prompt,
                dialect=clean_dialect,
                schema_tables=schema_tables,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            validity_out = _format_validation_block(
                res,
                neural_validity_score=res.get("neural_validity_score"),
                neural_predicted_valid=res.get("neural_predicted_valid"),
                extra_lines=[f"Dialect: {clean_dialect}"],
            )
            return clean_prompt, validity_out, _format_latency(wall_ms, res)

        if clean_task == "review":
            res = active_client.review(
                sql=clean_prompt,
                dialect=clean_dialect,
                schema_tables=schema_tables,
            )
            val_check = active_client.validate(
                sql=clean_prompt,
                dialect=clean_dialect,
                schema_tables=schema_tables,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            extra = [
                f"Summary: {res.get('summary', '')}",
                f"Quality Score: {res.get('quality_score', 'N/A')}/100 (Grade {res.get('grade', 'N/A')})",
            ]
            flagged = res.get("neural_flagged_risks") or []
            if flagged:
                extra.append(f"Neural Risk Flags: {', '.join(str(f) for f in flagged)}")
            for finding in (res.get("findings") or [])[:6]:
                sev = str(finding.get("severity", "info")).upper()
                title = str(finding.get("title") or finding.get("message") or finding.get("code", "")).strip()
                extra.append(f"- [{sev}] {title}")
            validity_out = _format_validation_block(
                val_check,
                neural_validity_score=res.get("neural_validity_score"),
                neural_predicted_valid=res.get("neural_predicted_valid"),
                extra_lines=extra,
            )
            return clean_prompt, validity_out, _format_latency(wall_ms, res)

        if clean_task == "optimize":
            res = active_client.optimize(
                sql=clean_prompt,
                dialect=clean_dialect,
                schema_tables=schema_tables,
            )
            optimized_sql = str(res.get("optimized_sql", "")).strip()
            val_check = active_client.validate(
                sql=optimized_sql or clean_prompt,
                dialect=clean_dialect,
                schema_tables=schema_tables,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            extra = [
                f"Dialect: {clean_dialect} | Score: {res.get('before_score', 'N/A')} -> {res.get('after_score', 'N/A')}",
                f"Changed: {bool(res.get('changed', False))}",
            ]
            for change in (res.get("changes") or [])[:5]:
                if isinstance(change, dict):
                    title = str(
                        change.get("title")
                        or change.get("description")
                        or change.get("explanation")
                        or change.get("rule_id")
                        or ""
                    ).strip()
                    impact = str(change.get("impact") or "").strip().upper()
                    desc = f"[{impact}] {title}" if (impact and title) else title
                else:
                    desc = str(change).strip()
                if desc:
                    extra.append(f"- {desc}")
            validity_out = _format_validation_block(
                val_check,
                neural_validity_score=val_check.get("neural_validity_score"),
                neural_predicted_valid=val_check.get("neural_predicted_valid"),
                extra_lines=extra,
            )
            return optimized_sql, validity_out, _format_latency(wall_ms, res)

        if clean_task == "understand":
            res = active_client.understand(sql=clean_prompt, dialect=clean_dialect)
            val_check = active_client.validate(
                sql=clean_prompt,
                dialect=clean_dialect,
                schema_tables=schema_tables,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            extra = [
                f"Summary: {res.get('summary', '')}",
                f"Detected Dialect: {res.get('detected_dialect', clean_dialect)} | Statement: {res.get('statement_type', 'UNKNOWN')}",
            ]
            if res.get("neural_explanation"):
                extra.append(f"Neural Note: {res['neural_explanation']}")
            validity_out = _format_validation_block(
                val_check,
                neural_validity_score=val_check.get("neural_validity_score"),
                neural_predicted_valid=val_check.get("neural_predicted_valid"),
                extra_lines=extra,
            )
            return clean_prompt, validity_out, _format_latency(wall_ms, res)

        # translate: detect source dialect syntactically (falling back to neural analyzer)
        source_dialect = _detect_source_dialect(clean_prompt, active_client)
        res = active_client.translate(
            sql=clean_prompt,
            source_dialect=source_dialect,
            target_dialect=clean_dialect,
        )
        translated_sql = str(res.get("translated_sql", "")).strip()
        val_check = active_client.validate(
            sql=translated_sql or clean_prompt,
            dialect=clean_dialect,
            schema_tables=schema_tables,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        extra = [f"Translation: {source_dialect} -> {clean_dialect}"]
        for tr in (res.get("transformations") or [])[:6]:
            extra.append(f"- {tr}")
        validity_out = _format_validation_block(
            val_check,
            neural_validity_score=val_check.get("neural_validity_score"),
            neural_predicted_valid=val_check.get("neural_predicted_valid"),
            extra_lines=extra,
        )
        return translated_sql, validity_out, _format_latency(wall_ms, res)
    except Exception as exc:
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return "", f"ERROR: {exc}", f"{wall_ms:.1f} ms total"


def build_demo(client: Any | None = None) -> Any:
    """Construct the Gradio Blocks interface."""
    import gradio as gr

    active_client = client if client is not None else get_client()

    def _on_submit(dialect: str, task: str, prompt: str, schema_text: str) -> tuple[str, str, str]:
        return run_task(dialect=dialect, task=task, prompt=prompt, schema_text=schema_text, client=active_client)

    with gr.Blocks(title="MicroSQL-LM-4.0M-INT8-v2 Demo") as blocks:
        gr.Markdown(
            f"""# MicroSQL-LM-4.0M-INT8-v2 — Multi-Dialect SQL Demo
Ultra-compact **4.0M-parameter** SQL model trained from scratch (`3.61 MB` INT8 pure-NumPy, zero PyTorch) running `MicroSQLClient.from_hub("{MODEL_REPO_ID}", mode="hybrid")` on CPU.

[Model Card]({MODEL_URL}) · [MicroSQL-LLM GitHub]({GITHUB_MODEL_URL}) · [SQL-Studio IDE]({GITHUB_IDE_URL}) · Apache-2.0
"""
        )

        with gr.Row():
            dialect_dd = gr.Dropdown(
                choices=list(SUPPORTED_DIALECTS),
                value="mssql",
                label="Target SQL Dialect",
            )
            task_dd = gr.Dropdown(
                choices=list(SUPPORTED_TASKS),
                value="generate",
                label="Task",
            )

        prompt_tb = gr.Textbox(
            label="Prompt or SQL Query",
            placeholder="e.g. Top 5 completed orders by total amount, highest first",
            lines=3,
        )
        schema_tb = gr.Textbox(
            label="Schema (Optional — compact table(col1,col2) or JSON)",
            placeholder="orders(order_id,customer_id,status,total_amount,order_date)",
            lines=2,
        )
        run_btn = gr.Button("Run MicroSQL-LM", variant="primary")

        sql_out = gr.Code(label="SQL Output", language="sql")
        with gr.Row():
            validity_out = gr.Textbox(label="Validity & Diagnostics", lines=6, interactive=False)
            latency_out = gr.Textbox(label="Latency", lines=2, interactive=False)

        run_btn.click(
            fn=_on_submit,
            inputs=[dialect_dd, task_dd, prompt_tb, schema_tb],
            outputs=[sql_out, validity_out, latency_out],
        )
        prompt_tb.submit(
            fn=_on_submit,
            inputs=[dialect_dd, task_dd, prompt_tb, schema_tb],
            outputs=[sql_out, validity_out, latency_out],
        )

        gr.Examples(
            examples=EXAMPLES,
            inputs=[dialect_dd, task_dd, prompt_tb, schema_tb],
            outputs=[sql_out, validity_out, latency_out],
            fn=_on_submit,
            cache_examples=False,
        )

    return blocks


demo: Any | None = None
if os.environ.get("MICROSQL_SPACE_NO_AUTO_INIT") != "1":
    try:
        import gradio as _gr  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "gradio":
            raise
        _gr = None
    if _gr is not None:
        CLIENT = get_client()
        demo = build_demo(CLIENT)


if __name__ == "__main__":
    if demo is None:
        CLIENT = get_client()
        demo = build_demo(CLIENT)
    demo.launch()
