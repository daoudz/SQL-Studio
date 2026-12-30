---
title: MicroSQL-LM Demo
emoji: 🗄️
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
license: apache-2.0
models:
  - daoud88/MicroSQL-LLM
short_description: 4.0M multi-dialect SQL LLM (Oracle/Teradata/MSSQL/MySQL)
pinned: false
---

# MicroSQL-LM-4.0M-INT8-v2 Demo (`daoud88/microsql-lm-demo`)

Interactive **in-browser Pyodide (WebAssembly)** demo of **[`daoud88/MicroSQL-LLM`](https://huggingface.co/daoud88/MicroSQL-LLM)** (`MicroSQL-LM-4.0M-INT8-v2`, `4.0M` parameters trained from scratch, `3.61 MB` INT8 pure-NumPy runtime).

- Runs **100% client-side in your browser** via a Web Worker + Pyodide + NumPy — zero server GPU/CPU cost and zero install.
- Fetches the real `micro_sql_llm.npz`, `config.json`, `tokenizer.json`, `micro_llm/`, and `sql_engine/` directly from [`daoud88/MicroSQL-LLM`](https://huggingface.co/daoud88/MicroSQL-LLM) on startup.
- Supports both **`hybrid`** mode (neural Transformer + deterministic AST grounding/validation) and **`neural`** mode (pure NumPy Transformer weights only) across **MSSQL**, **Oracle**, **Teradata**, **MySQL**, and **SQLite**.
- A local Python Gradio equivalent is also included in the source repositories (`python deploy/hf_space/app.py`).

- **Model Card & Weights (`.npz` + `.gguf`):** [huggingface.co/daoud88/MicroSQL-LLM](https://huggingface.co/daoud88/MicroSQL-LLM)
- **Standalone Model Repository:** [github.com/daoudz/MicroSQL-LLM](https://github.com/daoudz/MicroSQL-LLM)
- **Companion SQL IDE:** [github.com/daoudz/SQL-Studio](https://github.com/daoudz/SQL-Studio)
- **License:** Apache-2.0
