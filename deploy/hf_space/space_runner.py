"""Pure-Python task runner shared by the Pyodide Static Space and local Gradio UI.

Uses only Python standard library modules plus ``micro_llm`` and ``sql_engine``
(zero ``gradio``, zero ``huggingface_hub``, zero ``torch``).
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

SUPPORTED_DIALECTS = ("mssql", "oracle", "teradata", "mysql", "sqlite")
SUPPORTED_TASKS = ("generate", "validate", "review", "optimize", "understand", "translate")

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
    client: Any,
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

    t0 = time.perf_counter()
    try:
        if clean_task == "generate":
            res = client.generate(
                prompt=clean_prompt,
                dialect=clean_dialect,
                schema_tables=schema_tables,
            )
            sql_out = str(res.get("sql", "")).strip()
            validation = res.get("validation")
            if not isinstance(validation, dict) or "valid" not in validation:
                if sql_out:
                    validation = client.validate(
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
            mode_label = "neural direct" if getattr(client, "mode", None) == "neural" else (
                "neural direct" if res.get("used_neural_direct") else "hybrid schema-grounded"
            )
            extra = [f"Dialect: {clean_dialect} | Mode: {mode_label}"]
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
            res = client.validate(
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
            res = client.review(
                sql=clean_prompt,
                dialect=clean_dialect,
                schema_tables=schema_tables,
            )
            val_check = client.validate(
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
            res = client.optimize(
                sql=clean_prompt,
                dialect=clean_dialect,
                schema_tables=schema_tables,
            )
            optimized_sql = str(res.get("optimized_sql", "")).strip()
            val_check = client.validate(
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
            res = client.understand(sql=clean_prompt, dialect=clean_dialect)
            val_check = client.validate(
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
        source_dialect = _detect_source_dialect(clean_prompt, client)
        res = client.translate(
            sql=clean_prompt,
            source_dialect=source_dialect,
            target_dialect=clean_dialect,
        )
        translated_sql = str(res.get("translated_sql", "")).strip()
        val_check = client.validate(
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
