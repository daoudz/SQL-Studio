# SQL-Studio (MicroSQL Enterprise Studio)

**Enterprise Multi-Dialect SQL IDE, Query Manager, Autonomous Verification Agent & Local `MicroSQL-LM-4.0M-INT8-v2` LLM** for **Oracle**, **Teradata**, **Microsoft SQL Server (MS SQL / T-SQL)**, **MySQL**, and **SQLite**.

[![Dialects](https://img.shields.io/badge/dialects-Oracle%20%7C%20Teradata%20%7C%20MSSQL%20%7C%20MySQL%20%7C%20SQLite-blue)](#architecture)
[![Model](https://img.shields.io/badge/model-MicroSQL--LM--4.0M--INT8--v2%20(3.61%20MB%20%7C%20GGUF%204.12%20MB)-success)](https://github.com/daoudz/MicroSQL-LLM)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-daoud88%2FMicroSQL--LLM-yellow)](https://huggingface.co/daoud88/MicroSQL-LLM)
[![Demo Space](https://img.shields.io/badge/Hugging%20Face-Demo%20Space-yellow)](https://huggingface.co/spaces/daoud88/microsql-lm-demo)
[![Runtime](https://img.shields.io/badge/inference-Pure%20NumPy%20%7C%20Ollama%20%7C%20LM%20Studio-informational)](docs/MODEL_USAGE_AND_LOCAL_DEPLOYMENT_GUIDE.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

| Attribute | Details |
| :--- | :--- |
| **Supported Engines** | Oracle, Teradata, Microsoft SQL Server (MSSQL), MySQL, SQLite |
| **Local AI Backend** | **`MicroSQL-LM-4.0M-INT8-v2`** *(trained from scratch — no base model)* — `4,005,136` params, `3.61 MB` INT8 `.npz` / `4.12 MB` `Q8_0` GGUF v3 |
| **Hugging Face Model Hub** | [huggingface.co/daoud88/MicroSQL-LLM](https://huggingface.co/daoud88/MicroSQL-LLM) *(repository is `MicroSQL-LLM`; checkpoint is `MicroSQL-LM-4.0M-INT8-v2`)* |
| **Interactive Demo Space** | [huggingface.co/spaces/daoud88/microsql-lm-demo](https://huggingface.co/spaces/daoud88/microsql-lm-demo) *(In-Browser Pyodide Pure-NumPy Static Space — zero install; local Gradio in [`deploy/hf_space/app.py`](deploy/hf_space/app.py))* |
| **Deployment Modes** | Web IDE + REST API, Pure-NumPy Python SDK/CLI, OpenAI `/v1` server, **Ollama**, **LM Studio** |
| **Demo Database** | Auto-seeded 12-table, `39,155`-row ERP/Finance multi-dialect sandbox (`0` FK errors) |
| **Automated Tests** | `128` pytest tests passing (LLM, SQL engine, context pack, repair/abstain, dialect packs, evals, workflows, DB connectors, agent, API, portability) |
| **License** | **Apache-2.0** (code & model weights — [`LICENSE`](LICENSE)) |

> [!TIP]
> **Companion Standalone Model Repository:** The model itself — weights (`.npz` & `.gguf`), pure-NumPy SDK/CLI, standalone OpenAI `/v1` server, Ollama Modelfiles, LM Studio presets, training pipeline, and benchmark reports — is also maintained and published as a standalone sub-project at **[github.com/daoudz/MicroSQL-LLM](https://github.com/daoudz/MicroSQL-LLM)** and on Hugging Face Hub at **[huggingface.co/daoud88/MicroSQL-LLM](https://huggingface.co/daoud88/MicroSQL-LLM)** (mirrored on the `microsql-llm` branch of this repository). Rebuild it anytime with `python scripts/export_microsql_llm.py --output-dir MicroSQL-LLM`. Note: the repository name is **`MicroSQL-LLM`** and the checkpoint name is **`MicroSQL-LM-4.0M-INT8-v2`** (`MicroSQL-LM`, kept unchanged to match GGUF metadata and citations).

---

## Documentation & Guides

- **[Comprehensive Training Log & Benchmark Report](docs/TRAINING_LOG_REPORT.md)** — Full 3-stage progression (`0.87M -> 4.0M v1 -> 4.0M v2`), 7-dataset Hugging Face provenance & SHA-256 zero-leakage audit, Cycle 1–4 / Epoch 1–14 training logs, quantization parity, qualitative SQL probes, and honest limitations.
- **[Model Usage & Local Deployment Guide](docs/MODEL_USAGE_AND_LOCAL_DEPLOYMENT_GUIDE.md)** — Using `MicroSQL-LM` in other Python projects (`MicroSQLClient` / CLI), Node.js / TypeScript / cURL / LangChain / LlamaIndex via `/v1/chat/completions`, and local deployment on **Ollama** and **LM Studio**.
- **[Licensing & Enterprise Support](COMMERCIAL_LICENSE.md)** — Permissive Apache-2.0 license summary and optional enterprise support contact.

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

- **Trained from Scratch:** No base model and no fine-tuned checkpoint behind it — all `4,005,136` parameters, the custom `2,560`-token SQL trie tokenizer, and the 3 auxiliary heads were initialized randomly and trained end-to-end.
- **Intended Use:** Offline SQL drafting, explanation, review, and dialect translation inside an IDE, CLI, or embedded tool; air-gapped and CPU-only environments; a drafting aid whose output is validated before it runs.
- **Out of Scope:** No execution guarantees, `256`-token context window, single- and few-table queries only, no DDL/DCL, English only, and not a substitute for a full-size model on complex enterprise schemas.
- **Training Hardware & Wall-Clock Time:** `AMD Ryzen 7 5800H CPU (CPU-only PyTorch, ~29 GB RAM)` — **`5,584.45s (~93.1 min)`** across 4 cycles / 14 cumulative epochs (`1,987.42s` Cycle 1 + `3,597.03s` Cycles 2–4).

### Frozen Held-Out Evaluation (`data/hf_cache/frozen_eval.json`)

Evaluated on the exact frozen zero-leakage held-out benchmark (`data/hf_cache/frozen_eval.json`: `300` unseen generation queries + `1,500` unseen classification/validation queries; `sql_hash_overlap = 0`, `schema_fingerprint_overlap = 0`):

| Metric | `0.87M` Baseline | `4.0M` v1 | `4.0M` v2 (Final) |
| :--- | ---: | ---: | ---: |
| Parameters | 871,439 | 4,005,136 | **4,005,136** |
| Quantized Disk Size (`.npz` INT8) | 0.81 MB | 3.61 MB | **3.61 MB** (`3,782,960 B`, 4.23x vs FP32) |
| GGUF v3 Export (`Q8_0`) | — | — | **4.12 MB** (`4,318,688 B`, verified on Ollama 0.23.0) |
| Held-Out Completion Loss | 12.4671 | 0.6996 | **0.5274** (-24.6% vs v1) |
| Held-Out Completion Perplexity | 259,657.898 | 2.013 | **1.694** (-0.319 vs v1) |
| Held-Out Completion Token Accuracy | 6.03% | 84.24% | **87.37%** (+3.13 pp vs v1) |
| Held-Out Parses & Matches Schema (not execution accuracy) | 0.00% | 90.00% | **91.33%** (+1.33 pp vs v1) |
| Held-Out Basic Parses & Matches Schema (not execution accuracy) | 0.00% | 95.41% | **94.90%** (-0.51 pp vs v1) |
| FP32-vs-INT8 Cosine Similarity | N/A | 0.99982 | **0.99988** (Top-1 match: `true`) |
| Pure-NumPy CPU Latency (Analyze / Generate) | 4.39 / 27.68 ms | 7.91 / 166.07 ms | **8.06 / 162.60 ms** |

*Checkpoint release note: `MicroSQL-LM-4.0M-INT8` (`v1`) was an intermediate checkpoint that was never released; its metrics are kept in [`models/training_metrics.json`](models/training_metrics.json) and [`models/baseline_v1_4m_eval.json`](models/baseline_v1_4m_eval.json).*

*Definition: **Parses & Matches Schema (not execution accuracy)** checks only whether the generated output parses, passes the schema validator, and names a table that exists in the provided schema — it does not verify semantic correctness or execution equivalence. **Basic Parses & Matches Schema (not execution accuracy)** uses the same check restricted to `complexity == "basic"` (`basic SQL`).*

### Auxiliary Classification & Validation Heads (`1,500` Held-Out Samples)

The two `100.00%` scores below measure **5-way dialect classification** and **10-label anti-pattern detection** over the `1,500`-sample held-out classification/validation slice (`500` raw-SQL dialect/anti-pattern samples + `1,000` validity samples) — keyword-separable classification tasks, not SQL generation quality (notice the `0.87M` baseline reaches `100.00%` on both despite `0.00%` generation pass rate):

| Model / Baseline | Raw-SQL Dialect Accuracy (5-way) | Raw-SQL Anti-Pattern Micro-F1 (10 labels) | SQL Validity Accuracy / Macro-F1 (binary) |
| :--- | ---: | ---: | ---: |
| *Majority-Class Baseline (Floor)* | *20.00%* | *0.00% F1* *(91.80% neg-class label acc)* | *50.00% / 33.33%* |
| `0.87M` Baseline | 100.00% | 100.00% | N/A |
| `4.0M` v1 | 100.00% | 100.00% | 98.70% / 98.70% |
| **`4.0M` v2 (Final)** | **100.00%** | **100.00%** | **99.50% / 99.50%** |

### Execution Accuracy (SQLite, Deduplicated vs. Training Manifest)

Evaluated in pure-neural mode (`MicroSQLInferenceEngine`, greedy `temperature=0.0`, `max_new_tokens=96`) via [`micro_llm/execution_eval.py`](micro_llm/execution_eval.py). Both benchmarks were deduplicated against [`data/hf_cache/dataset_manifest.json`](data/hf_cache/dataset_manifest.json) by normalized SQL hash and normalized question hash (`0` rows dropped on both). **Spider 1.0 dev is intentionally excluded**: `dataset_manifest.json` lists `richardr1126/spider-context-validation` (`1,034` rows = Spider 1.0 dev reformatted), so scoring on Spider dev would measure contaminated training data.

| Dataset | Dropped vs. Manifest | N (after dedupe) | Valid-Execution Rate | Execution Match |
| :--- | ---: | ---: | ---: | ---: |
| `birdsql/bird_mini_dev` *(BIRD dev, disjoint from BIRD train)* | 0 | 500 | **9.80%** (`49/500`) | **0.00%** (`0/500`) |
| `KaggleDBQA` *(unseen source — zero-shot generalization)* | 0 | 185 | **13.51%** (`25/185`) | **0.00%** (`0/185`) |

> Both benchmarks sit deliberately outside this model's stated scope: long multi-table questions and schemas far beyond the 256-token window, which the Out of Scope section above rules out. They are published to keep this page honest about what a 4M-parameter model can and cannot do, not as a production accuracy claim. The in-scope numbers are the held-out generation results above.

*Scope note: This table covers pure-neural mode only; hybrid mode (neural plus AST grounding) is not measured by it.*

*Definitions: **Valid-execution rate** — generated SQL ran without error against the shipped SQLite file. **Execution match** — predicted and gold result sets are equal as multisets, compared order-sensitively only when the gold query has a top-level `ORDER BY`. Reproduce with:*
```bash
python -m micro_llm.execution_eval --dataset birdsql/bird_mini_dev --model-dir models --limit 500
python -m micro_llm.execution_eval --dataset kaggledbqa --model-dir models
```

### Reproduce These Numbers (Torch-Free Pure-NumPy Eval)

Reproduce the frozen held-out benchmark numbers from [`data/hf_cache/frozen_eval.json`](data/hf_cache/frozen_eval.json) in a clean environment with **only `numpy` and `huggingface_hub`** (zero PyTorch, zero FastAPI):

```bash
python -m venv /tmp/v && source /tmp/v/bin/activate
pip install numpy huggingface_hub
python -m micro_llm.evaluate --bench data/hf_cache/frozen_eval.json --model-dir models
```
*(Pass `--limit N`, e.g. `--limit 20`, for a fast smoke check across both splits.)*

Expected output *(exact same JSON keys and deterministic metric values as [`models/training_metrics.json`](models/training_metrics.json) `heldout_benchmark`; CPU latencies vary by host)*:
```json
{
  "model_name": "MicroSQL-LM-4.0M-INT8-v2",
  "parameters": 4005136,
  "quantized_disk_bytes": 3782960,
  "generate_eval_count": 300,
  "classify_validate_eval_count": 1500,
  "generate_completion_loss": 0.5274,
  "generate_completion_perplexity": 1.694,
  "generate_completion_token_accuracy": 0.8737,
  "Parses & Matches Schema (not execution accuracy)": 0.9133,
  "Basic Parses & Matches Schema (not execution accuracy)": 0.949,
  "generate_ast_schema_pass_rate": 0.9133,
  "generate_basic_sql_pass_rate": 0.949,
  "raw_dialect_accuracy": 1.0,
  "raw_issue_f1": 1.0,
  "validity_head_present": true,
  "validity_accuracy": 0.995,
  "validity_f1": 0.995,
  "raw_validity_accuracy": 0.994,
  "conditioned_validate_accuracy": 0.996,
  "avg_analyze_latency_ms": 8.06,
  "avg_generate_latency_ms": 162.6
}
```

Trained across **4 cycles / 14 cumulative epochs** (`115,000` cumulative training samples) over **7 public Hugging Face SQL datasets** (`276,346` raw -> `180,233` unique AST-validated rows): `gretelai/synthetic_text_to_sql`, `b-mc2/sql-create-context`, `knowrohit07/know_sql`, `richardr1126/spider-context-instruct`, `richardr1126/spider-context-validation`, `xu3kev/BIRD-SQL-data-train`, and `motherduckdb/duckdb-text2sql-25k`.

### Team Golden-Query Eval & Guardrails (Hybrid Mode, Fixture DB)

Evaluated in **hybrid mode** (`MicroSQLClient(mode="hybrid")` — Context Pack v1 + pure-NumPy neural inference + hardened validator + deterministic-first repair loop + confidence/abstain gate) via [`evals/runner.py`](evals/runner.py) against the deterministic 8-table SQLite fixture database ([`evals/fixture_db.py`](evals/fixture_db.py)). Oracle and Teradata executable queries (including Oracle CTE + `LEFT JOIN` `MERGE`-staging reads) are transpiled to SQLite via `transpile_sql` for execution comparison; non-SQLite constructs (Oracle `CONNECT BY`, `PIVOT`; Teradata `SAMPLE`, `CREATE VOLATILE TABLE`) are evaluated by strict parse+schema+construct match only.

| Slice | Cases (Exec / Ans) | Execution Match | Valid-Execution Rate | Parse & Schema Match | Abstain Rate | Abstain Precision | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall (`51` cases)** | `43 / 47` | **83.72%** (`36/43`) | **100.00%** (`43/43`) | **100.00%** (`47/47`) | 7.84% (`4/51`) | **100.00%** (`4/4`) | 125.28 ms |
| Oracle (`22` cases) | `18 / 20` | **88.89%** (`16/18`) | 100.00% (`18/18`) | 100.00% (`20/20`) | 9.09% (`2/22`) | 100.00% (`2/2`) | 140.63 ms |
| Teradata (`22` cases) | `18 / 20` | **83.33%** (`15/18`) | 100.00% (`18/18`) | 100.00% (`20/20`) | 9.09% (`2/22`) | 100.00% (`2/2`) | 115.58 ms |
| MSSQL (`3` cases) | `3 / 3` | **66.67%** (`2/3`) | 100.00% (`3/3`) | 100.00% (`3/3`) | 0.00% (`0/3`) | — | 117.06 ms |
| MySQL (`2` cases) | `2 / 2` | **100.00%** (`2/2`) | 100.00% (`2/2`) | 100.00% (`2/2`) | 0.00% (`0/2`) | — | 95.19 ms |
| SQLite (`2` cases) | `2 / 2` | **50.00%** (`1/2`) | 100.00% (`2/2`) | 100.00% (`2/2`) | 0.00% (`0/2`) | — | 105.47 ms |
| *Complexity: `basic`* | `13 / 13` | **92.31%** (`12/13`) | 100.00% | 100.00% | 13.33% (`2/15`) | 100.00% (`2/2`) | 118.62 ms |
| *Complexity: `join`* | `11 / 11` | **81.82%** (`9/11`) | 100.00% | 100.00% | 0.00% (`0/11`) | — | 125.92 ms |
| *Complexity: `date`* | `12 / 12` | **91.67%** (`11/12`) | 100.00% | 100.00% | 14.29% (`2/14`) | 100.00% (`2/2`) | 131.41 ms |
| *Complexity: `analytic`* | `7 / 11` | **57.14%** (`4/7`) | 100.00% | 100.00% | 0.00% (`0/11`) | — | 125.90 ms |

*Definitions & scope note: **Execution Match** measures exact multiset result equality (order-sensitive when gold has a top-level `ORDER BY`) on the in-scope enterprise fixture schema in **hybrid mode** — it does **not** measure open-domain pure-neural BIRD/KaggleDBQA execution accuracy (reported separately above at `0.00%`). Mismatches in hybrid mode above occur primarily when the neural draft projects fewer columns than the gold query while still returning valid SQL. **Abstain Precision** is the fraction of abstained requests that belonged to the unanswerable/ambiguous calibration set (`expect_abstain=True`). **CI Regression Gate** (`evals/baseline_metrics.json`) blocks merges if execution match drops >1.0 percentage point or any Prompt-0 regression returns (`6/6` Prompt-0 checks passing).*

```bash
python -m evals.runner --mode hybrid --ci-gate
```

### Phase 2: Execution-Verified Data, Cycle 5, Constrained Decoding & Hard Mining (Prompts 8–13)

- **Verified training data & licence separation** ([`data/MANIFEST.md`](data/MANIFEST.md)): `20,000` original synthetic SQL rows (Apache-2.0, `data_gen/pipeline.py`, `0` eval leaks) + `14,950` train-only real rows from `BIRD train`, `Spider train`, and `CoSQL train` (CC BY-SA 4.0, `formula_1` excluded as overlapping `bird_mini_dev`; raw JSONLs & DBs stay gitignored).
- **Constrained decoding** (`micro_llm/constrained_decoding.py`, default ON in hybrid, behind `constrained_decoding` flag): pure-NumPy incremental masking for schema allowlist & qualified aliases, dialect function/clause allowlist, strict ISO date/timestamp grammar (leap-year aware), and balanced delimiters (`<+20%` overhead).
- **Hard-example mining loop** (`micro_llm/hard_mining.py`, `data_gen/hard_mine_job.py`): opt-in local logging of abstentions, repairs, validator rejections, and user corrections; weekly conversion to Prompt-8 verified cases; canonical `failure_class_counts` (`date`, `join`, `analytic`, `schema-link`, `dialect`) reported in both `evals.runner` and `micro_llm.execution_eval`.
- **12.6M / 1024-ctx capacity experiment** (`micro_llm/train_capacity12m.py`): `11.23 MB` INT8 (`<25 MB`) and lifted `BIRD mini-dev` grounded window coverage `11.2x` (`22/500 -> 246/500`), but CPU from-scratch training (`14.4k x 3 ep`) left it undertrained (`frozen_eval` PPL `15.942`). Verdict: **`DO_NOT_SHIP`** — **`4.0M / 256` stays the shipped embedded tier** until GPU full-corpus pretraining is run.

| Model / Mode | INT8 Size | `KaggleDBQA` (`N=185`, neural) | `BIRD mini-dev` (`N=500`, neural) | Fixture CI Gate (`hybrid`) | `frozen_eval` PPL / AST |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **`models` (`4.0M` v2)** | `3.61 MB` | valid `13.51%`, match **`0/185` (`0.00%`)** | valid `9.80%`, match `0/500` (`0.00%`) | `36/43` (`83.72%`) | `1.694` / `85.00%` |
| `models/cycle5` (`4.0M` c5, unconstrained) | `3.61 MB` | valid `18.38%`, match **`6/185` (`3.24%`)** | valid `15.00%`, match `0/500` (`0.00%`) | `37/43` (`86.05%`) | `1.983` / `79.33%` |
| **`models/cycle5` (`4.0M` c5 + constrained)** | `3.61 MB` | valid **`38.38%`**, match **`8/185` (`4.32%`)** (`no_such_table 62->1`, `+6.9%` lat) | valid **`34.60%`**, match `0/500` (`no_such_table 60->0`, `+7.9%` lat) | **`38/43` (`88.37%`)** (`+18.9%` lat) | — |
| `12.6M / 1024` exp (`DO_NOT_SHIP`, constrained) | `11.23 MB` | valid `20.54%`, match `1/185` (`0.54%`) | valid `11.60%`, match `0/500` (`0.00%`) | `41/43` (`95.35%`, `415 ms`) | `15.942` / `4.33%` |

*(Full JSON evidence: [`data/generated/cycle5_eval_comparison.json`](data/generated/cycle5_eval_comparison.json), [`data/generated/prompt11_constrained_eval.json`](data/generated/prompt11_constrained_eval.json), [`data/generated/prompt13_capacity_comparison.json`](data/generated/prompt13_capacity_comparison.json). Note: one of the `KaggleDBQA` matches — `TheHistoryofBaseball_15` — is a likely spurious empty-set match and is flagged transparently in the report.)*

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
python -m ruff check micro_llm sql_engine evals db_connectors agent app scripts tests
python -m evals.runner --mode hybrid --ci-gate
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
├── micro_llm/               # Transformer model, tokenizer, pure-NumPy runtime, Context Pack, repair loop, workflows, SDK, OpenAI /v1 server & GGUF exporter
├── sql_engine/              # Multi-dialect lexer, parser, hardened validator, Oracle/Teradata packs, reviewer, optimizer, transpiler & generator
├── evals/                   # Team golden-query eval harness, SQLite fixture DB, baseline metrics & CI regression gate
├── models/                  # Trained checkpoints (.npz, .gguf), config.json, tokenizer.json & metrics JSONs
├── deploy/                  # Ollama Modelfiles (default + per-dialect), LM Studio preset JSON & HF Space (hf_space/)
├── data/hf_cache/           # dataset_manifest.json & frozen_eval.json (raw downloads gitignored)
├── docs/                    # Training log report & local deployment guide
├── scripts/                 # export_microsql_llm.py standalone sub-project bundler
├── tests/                   # 128 automated pytest tests
├── LICENSE                  # Apache License 2.0 (code & model weights)
└── COMMERCIAL_LICENSE.md    # Apache-2.0 commercial use note & enterprise support contact
```

---

## License — Apache-2.0

Copyright 2026 **daoudz** ([https://github.com/daoudz](https://github.com/daoudz)).

Licensed under the **Apache License, Version 2.0** for both source code and trained `MicroSQL-LM` model weights (`.npz`, `.gguf`). Commercial, proprietary, SaaS, academic, and open-source use are permitted under the terms of [`LICENSE`](LICENSE). For optional custom dialect fine-tuning or enterprise support, see [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).
