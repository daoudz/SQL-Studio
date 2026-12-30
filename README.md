# SQL-Studio (MicroSQL Enterprise Studio)

**Enterprise Multi-Dialect SQL IDE, Query Manager, Autonomous Verification Agent & Local `MicroSQL-LM-4.0M-INT8-v2` LLM** for **Oracle**, **Teradata**, **Microsoft SQL Server (MS SQL / T-SQL)**, **MySQL**, and **SQLite**.

[![Dialects](https://img.shields.io/badge/dialects-Oracle%20%7C%20Teradata%20%7C%20MSSQL%20%7C%20MySQL%20%7C%20SQLite-blue)](#architecture)
[![Model](https://img.shields.io/badge/model-MicroSQL--LM--4.0M--INT8--v2%20(3.61%20MB%20%7C%20GGUF%204.12%20MB)-success)](https://github.com/daoudz/MicroSQL-LLM)
[![Runtime](https://img.shields.io/badge/inference-Pure%20NumPy%20%7C%20Ollama%20%7C%20LM%20Studio-informational)](docs/MODEL_USAGE_AND_LOCAL_DEPLOYMENT_GUIDE.md)
[![License](https://img.shields.io/badge/license-GPLv3%20(Non--Free%20for%20Commercial%20Use)-red)](COMMERCIAL_LICENSE.md)

| Attribute | Details |
| :--- | :--- |
| **Supported Engines** | Oracle, Teradata, Microsoft SQL Server (MSSQL), MySQL, SQLite |
| **Local AI Backend** | **`MicroSQL-LM-4.0M-INT8-v2`** — `4,005,136` params, `3.61 MB` INT8 `.npz` / `4.12 MB` `Q8_0` GGUF v3 |
| **Deployment Modes** | Web IDE + REST API, Pure-NumPy Python SDK/CLI, OpenAI `/v1` server, **Ollama**, **LM Studio** |
| **Demo Database** | Auto-seeded 12-table, `39,155`-row ERP/Finance multi-dialect sandbox (`0` FK errors) |
| **Automated Tests** | `72` pytest tests passing (LLM, SQL engine, DB connectors, autonomous agent, API, portability) |
| **License** | **GPLv3 — Free for Non-Commercial Use Only** ([`LICENSE`](LICENSE) \| [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)) |

> [!TIP]
> **Companion Standalone Model Repository:** The model itself — weights (`.npz` & `.gguf`), pure-NumPy SDK/CLI, standalone OpenAI `/v1` server, Ollama Modelfiles, LM Studio presets, training pipeline, and benchmark reports — is also maintained and published as a standalone sub-project at **[github.com/daoudz/MicroSQL-LLM](https://github.com/daoudz/MicroSQL-LLM)** (and mirrored on the `microsql-llm` branch of this repository). Rebuild it anytime with `python scripts/export_microsql_llm.py --output-dir MicroSQL-LLM`.

---

## Documentation & Guides

- **[Comprehensive Training Log & Benchmark Report](docs/TRAINING_LOG_REPORT.md)** — Full 3-stage progression (`0.87M -> 4.0M v1 -> 4.0M v2`), 7-dataset Hugging Face provenance & SHA-256 zero-leakage audit, Cycle 1–4 / Epoch 1–14 training logs, quantization parity, qualitative SQL probes, and honest limitations.
- **[Model Usage & Local Deployment Guide](docs/MODEL_USAGE_AND_LOCAL_DEPLOYMENT_GUIDE.md)** — Using `MicroSQL-LM` in other Python projects (`MicroSQLClient` / CLI), Node.js / TypeScript / cURL / LangChain / LlamaIndex via `/v1/chat/completions`, and local deployment on **Ollama** and **LM Studio**.
- **[Commercial License Notice](COMMERCIAL_LICENSE.md)** — Dual-licensing terms (free GPLv3 for non-commercial use; separate commercial license required for business/production use).

---

## Architecture

```mermaid
flowchart LR
    UI["Web IDE (app/static)\nTabs · Schema · Library · Agent"] --> API["FastAPI Backend (app/main.py)"]
    EXT["External Clients\nOpenAI SDK · LangChain · cURL"] --> OAI["OpenAI-Compatible /v1\n(micro_llm/openai_server.py)"]
    OLL["Ollama / LM Studio\n(models/micro_sql_llm.gguf)"] --> GGUF["GGUF v3 Q8_0\n(4.12 MB)"]
    API --> OAI
    API --> LLM["MicroSQLLLMService\n(micro_llm/service.py)"]
    OAI --> LLM
    LLM --> NP["Pure-NumPy Transformer\nMicroSQL-LM-4.0M-INT8-v2"]
    LLM --> AST["Multi-Dialect SQL Engine\n(sql_engine/)"]
    API --> AGT["Autonomous SQL Agent\n(agent/sql_agent.py)"]
    AGT --> LLM
    AGT --> DBM["ConnectionManager\nPooling · Vault · Guardrails"]
    API --> DBM
    DBM --> DRV["Native DB-API Drivers\nOracle · MSSQL · MySQL · Teradata"]
    DBM --> SBX["12-Table Sandbox\n(39,155 rows, SQLite)"]
```

1. **Ultra-Compact Micro-SQL-LLM (`micro_llm/`)**: 6-layer Llama-style decoder-only micro-transformer (`RMSNorm`, `RoPE`, Grouped-Query Attention `8Q/2KV`, `SwiGLU`, tied embeddings, plus 3 multi-task heads: dialect classifier, 10-rule anti-pattern detector, and SQL validity head). Runs in **pure NumPy on CPU** with incremental KV-cache (zero PyTorch required at inference time).
2. **Multi-Dialect SQL Engine (`sql_engine/`)**: Lexer, clause-aware AST parser, literal/comment masker, multi-statement syntax/dialect/schema/safety validator, enterprise code reviewer, semantics-preserving optimizer, cross-dialect transpiler (`Oracle <-> Teradata <-> MSSQL <-> MySQL <-> SQLite`), comment-safe formatter, and schema-grounded generator.
3. **Production-Hardened DB Connectivity (`db_connectors/`)**: Native adapters for **Oracle (`oracledb`)**, **MSSQL (`pyodbc`/`pymssql`)**, **MySQL (`pymysql`/`mysql-connector-python`)**, **Teradata (`teradatasql`)**, and **SQLite (`sqlite3`)** with thread-safe connection pooling (`pool.py`), transient retry/backoff, Fernet-encrypted credential vault, error classification & secret redaction, `EXPLAIN PLAN` support, read-only guardrails, and immutable audit trail. Auto-seeds a realistic **12-table ERP/Finance demo database (`39,155` rows, `0` FK errors)** for local multi-dialect sandbox testing.
4. **Autonomous SQL Agent (`agent/sql_agent.py`)**: `generate_and_verify`, `optimize_and_verify`, and `run_and_verify` loops with live schema discovery, guardrail enforcement, auto-transpilation, table-scoped multi-engine column/table self-repair, and semantic row-set equivalence verification.
5. **Enterprise SQL Web IDE, REST API & OpenAI `/v1` Bridge (`app/`)**: Offline multi-tab SQL editor (`Ctrl+Enter` execute / selected-text run, `Tab`/`Shift+Tab` indent), schema explorer, saved query library with version history/restore/delete, `.sql` import/export, CSV/JSON export, `Explain Plan` viewer, LLM Explain/Review/Optimize/Translate dock, Audit Log, Connection Manager, and Autonomous Agent drawer.

---

## Model Benchmark Highlights (`MicroSQL-LM-4.0M-INT8-v2`)

Evaluated on the exact frozen zero-leakage held-out benchmark (`data/hf_cache/frozen_eval.json`: `300` unseen generation queries + `1,500` unseen classification/validation queries; `sql_hash_overlap = 0`, `schema_fingerprint_overlap = 0`):

| Metric | `0.87M` Baseline | `4.0M` v1 | `4.0M` v2 (Final) |
| :--- | ---: | ---: | ---: |
| Parameters | 871,439 | 4,005,136 | **4,005,136** |
| Quantized Disk Size (`.npz` INT8) | 0.81 MB | 3.61 MB | **3.61 MB** (`3,782,960 B`, 4.23x vs FP32) |
| GGUF v3 Export (`Q8_0`) | — | — | **4.12 MB** (`4,318,688 B`, verified on Ollama 0.23.0) |
| Held-Out Completion Loss | 12.4671 | 0.6996 | **0.5274** (-24.6% vs v1) |
| Held-Out Completion Perplexity | 259,657.898 | 2.013 | **1.694** (-0.319 vs v1) |
| Held-Out Completion Token Accuracy | 6.03% | 84.24% | **87.37%** (+3.13 pp vs v1) |
| Held-Out AST + Schema Pass Rate | 0.00% | 90.00% | **91.33%** (+1.33 pp vs v1) |
| Held-Out Basic SQL Pass Rate | 0.00% | 95.41% | **94.90%** (-0.51 pp vs v1) |
| Raw-SQL Dialect Accuracy (5 dialects) | 100.00% | 100.00% | **100.00%** |
| Raw-SQL Anti-Pattern F1 (10 rules) | 100.00% | 100.00% | **100.00%** |
| SQL Validity Accuracy / Macro-F1 | N/A | 98.70% | **99.50%** (+0.80 pp vs v1) |
| FP32-vs-INT8 Cosine Similarity | N/A | 0.99982 | **0.99988** (Top-1 match: `true`) |
| Pure-NumPy CPU Latency (Analyze / Generate) | 4.39 / 27.68 ms | 7.91 / 166.07 ms | **8.06 / 162.60 ms** |

Trained across **4 cycles / 14 cumulative epochs** (`115,000` cumulative training samples) over **7 public Hugging Face SQL datasets** (`276,346` raw -> `180,233` unique AST-validated rows): `gretelai/synthetic_text_to_sql`, `b-mc2/sql-create-context`, `knowrohit07/know_sql`, `richardr1126/spider-context-instruct`, `richardr1126/spider-context-validation`, `xu3kev/BIRD-SQL-data-train`, and `motherduckdb/duckdb-text2sql-25k`.

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt

# Optional: native remote DB drivers (local sandboxes work without these)
pip install -r requirements-db-drivers.txt

# Optional: PyTorch for retraining MicroSQL-LM
pip install -r requirements-train.txt
```

### 2. Run SQL-Studio Web IDE (+ `/api/llm/*` + `/v1/*`)
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
- Web IDE: `http://127.0.0.1:8000`
- OpenAPI Docs: `http://127.0.0.1:8000/docs`
- OpenAI-Compatible Endpoint: `http://127.0.0.1:8000/v1`

### 3. Use `MicroSQL-LM` Standalone (Python SDK/CLI or OpenAI `/v1` Server)
```bash
# Pure-NumPy CLI (zero PyTorch, zero FastAPI)
python -m micro_llm.sdk generate --dialect oracle --schema "orders(order_id,status,total_amount)" --prompt "Show top 5 completed orders by total_amount descending"

# Lightweight standalone OpenAI-compatible HTTP server (/v1/chat/completions)
python -m micro_llm.openai_server --host 127.0.0.1 --port 8080
```

### 4. Run Locally on Ollama or LM Studio
```bash
# Verify exported GGUF v3 binary (or re-export from .npz)
python -m micro_llm.export_gguf --verify-only models/micro_sql_llm.gguf

# Ollama (default MSSQL or dialect-specific Modelfiles)
ollama create microsql-lm -f deploy/Modelfile
ollama create microsql-oracle -f deploy/Modelfile.oracle
ollama create microsql-teradata -f deploy/Modelfile.teradata
ollama create microsql-mysql -f deploy/Modelfile.mysql
ollama run microsql-lm "top 5 completed orders in 2025"
```
For **LM Studio**, copy `models/micro_sql_llm.gguf` into `~/.lmstudio/models/local/microsql-lm/micro_sql_llm.gguf` (`%USERPROFILE%\.lmstudio\models\local\microsql-lm\micro_sql_llm.gguf` on Windows) and apply [`deploy/lmstudio-preset.json`](deploy/lmstudio-preset.json). See [`docs/MODEL_USAGE_AND_LOCAL_DEPLOYMENT_GUIDE.md`](docs/MODEL_USAGE_AND_LOCAL_DEPLOYMENT_GUIDE.md) for full instructions.

### 5. Run Automated Tests & Lint
```bash
python -m pytest -v
python -m ruff check micro_llm sql_engine db_connectors agent app scripts tests
node --check app/static/app.js
```

### 6. Retrain Model or Rebuild Standalone `MicroSQL-LLM` Package
```bash
# Re-download public datasets (excluded from git due to >100 MB raw size)
python -m micro_llm.public_datasets

# Multi-cycle curriculum training
python -m micro_llm.train --multicycle --output-dir models --cache-dir data/hf_cache

# Export standalone MicroSQL-LLM sub-project folder
python scripts/export_microsql_llm.py --output-dir MicroSQL-LLM
```

---

## Repository Structure

```text
SQL-Studio/
├── app/                     # FastAPI backend, REST routes, and offline Web IDE (app/static/)
├── agent/                   # Autonomous SQL verification & self-repair agent
├── db_connectors/           # Oracle, MSSQL, MySQL, Teradata, SQLite adapters, pool, vault & sandbox
├── micro_llm/               # Transformer model, tokenizer, pure-NumPy runtime, SDK, OpenAI /v1 server & GGUF exporter
├── sql_engine/              # Multi-dialect lexer, parser, validator, reviewer, optimizer, transpiler & generator
├── models/                  # Trained checkpoints (.npz, .gguf), config.json, tokenizer.json & metrics JSONs
├── deploy/                  # Ollama Modelfiles (default + per-dialect) & LM Studio preset JSON
├── data/hf_cache/           # dataset_manifest.json & frozen_eval.json (raw downloads gitignored)
├── docs/                    # Training log report & local deployment guide
├── scripts/                 # export_microsql_llm.py standalone sub-project bundler
├── tests/                   # 72+ automated pytest tests
├── LICENSE                  # GPLv3 + Non-Free for Commercial Use dual-license notice
└── COMMERCIAL_LICENSE.md    # Commercial licensing details & contact info
```

---

## License — GPLv3 (Non-Free for Commercial Use)

Copyright (c) 2026 **daoudz** ([https://github.com/daoudz](https://github.com/daoudz)). All rights reserved.

- **Non-Commercial Use (Free):** Licensed under the **GNU General Public License v3.0 (GPLv3)** for personal, educational, academic research, and non-commercial open-source development — see [`LICENSE`](LICENSE).
- **Commercial Use (Non-Free):** Any corporate, internal enterprise production, SaaS/hosted service, commercial bundling/redistribution, paid consulting delivery, or revenue-generating use requires a **separate paid Commercial License** from the copyright holder — see [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).
