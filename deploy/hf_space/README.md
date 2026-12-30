---
title: MicroSQL-LM Demo
emoji: 🗄️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
suggested_hardware: cpu-basic
license: apache-2.0
models:
  - daoud88/MicroSQL-LLM
short_description: 4.0M multi-dialect SQL LLM (Oracle/Teradata/MSSQL/MySQL)
pinned: false
---

# MicroSQL-LM-4.0M-INT8-v2 Demo (`daoud88/microsql-lm-demo`)

Interactive CPU-only demo of **[`daoud88/MicroSQL-LLM`](https://huggingface.co/daoud88/MicroSQL-LLM)** (`MicroSQL-LM-4.0M-INT8-v2`, `4.0M` parameters, `3.61 MB` INT8 pure-NumPy runtime) running `MicroSQLClient.from_hub("daoud88/MicroSQL-LLM", mode="hybrid")`.

- **Model Card & Weights (`.npz` + `.gguf`):** [huggingface.co/daoud88/MicroSQL-LLM](https://huggingface.co/daoud88/MicroSQL-LLM)
- **Standalone Model Repository:** [github.com/daoudz/MicroSQL-LLM](https://github.com/daoudz/MicroSQL-LLM)
- **Companion SQL IDE:** [github.com/daoudz/SQL-Studio](https://github.com/daoudz/SQL-Studio)
- **License:** Apache-2.0
