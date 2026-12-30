"""Local Gradio Demo UI for MicroSQL-LM-4.0M-INT8-v2 (daoud88/microsql-lm-demo).

The hosted Hugging Face Space (`daoud88/microsql-lm-demo`) runs as a free
Static Space powered by Pyodide WebAssembly (`index.html` + `worker.js` +
`space_runner.py`). This file provides an equivalent local Python Gradio UI:

    python deploy/hf_space/app.py

It uses only ``gradio``, ``numpy``, and ``huggingface_hub`` and loads
``MicroSQLClient.from_hub("daoud88/MicroSQL-LLM", mode="hybrid")`` once.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

_SPACE_DIR = str(Path(__file__).resolve().parent)
if _SPACE_DIR not in sys.path:
    sys.path.insert(0, _SPACE_DIR)

from space_runner import (  # noqa: E402
    EXAMPLES,
    SUPPORTED_DIALECTS,
    SUPPORTED_TASKS,
    _detect_source_dialect,
    _format_issues,
    _format_latency,
    _format_validation_block,
    parse_schema_input,
)
from space_runner import (  # noqa: E402
    run_task as _runner_run_task,
)

MODEL_REPO_ID = os.environ.get("MICROSQL_REPO_ID", "daoud88/MicroSQL-LLM")
MODEL_URL = f"https://huggingface.co/{MODEL_REPO_ID}"
GITHUB_MODEL_URL = "https://github.com/daoudz/MicroSQL-LLM"
GITHUB_IDE_URL = "https://github.com/daoudz/SQL-Studio"

BOOTSTRAP_ALLOW_PATTERNS = [
    "config.json",
    "tokenizer.json",
    "micro_sql_llm.npz",
    "training_metrics.json",
    "micro_llm/*",
    "sql_engine/*",
]

_CLIENT: Any | None = None

__all__ = [
    "BOOTSTRAP_ALLOW_PATTERNS",
    "EXAMPLES",
    "GITHUB_IDE_URL",
    "GITHUB_MODEL_URL",
    "MODEL_REPO_ID",
    "MODEL_URL",
    "SUPPORTED_DIALECTS",
    "SUPPORTED_TASKS",
    "_detect_source_dialect",
    "_format_issues",
    "_format_latency",
    "_format_validation_block",
    "build_demo",
    "ensure_runtime_importable",
    "get_client",
    "load_client",
    "parse_schema_input",
    "run_task",
]


def ensure_runtime_importable(repo_id: str = MODEL_REPO_ID) -> Path | None:
    """Ensure ``micro_llm`` and ``sql_engine`` are importable on ``sys.path``.

    Inside a standalone environment, fetches the lightweight pure-NumPy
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


def run_task(
    dialect: str,
    task: str,
    prompt: str,
    schema_text: str = "",
    *,
    client: Any | None = None,
) -> tuple[str, str, str]:
    """Run a MicroSQL-LM task and return ``(sql_output, validity_summary, latency)``."""
    active_client = client if client is not None else get_client()
    return _runner_run_task(
        dialect=dialect,
        task=task,
        prompt=prompt,
        schema_text=schema_text,
        client=active_client,
    )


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
