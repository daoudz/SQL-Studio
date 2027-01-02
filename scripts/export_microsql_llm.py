"""Export the standalone ``MicroSQL-LLM`` sub-project repository.

Assembles a clean, self-contained package containing ``micro_llm/``,
``sql_engine/``, trained model checkpoints (``.npz`` & ``.gguf``), root and
per-dialect Ollama ``Modelfile``s, LM Studio preset, standalone OpenAI ``/v1``
server, Apache-2.0 license files, comprehensive guides,
and standalone pytest suites — with zero dependency on ``app/`` or
``db_connectors/``.

Usage:
    python scripts/export_microsql_llm.py --output-dir MicroSQL-LLM
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from micro_llm.config import MicroSQLConfig  # noqa: E402
from micro_llm.export_gguf import write_ollama_modelfile  # noqa: E402

MODEL_FILES = (
    "config.json",
    "tokenizer.json",
    "micro_sql_llm.npz",
    "micro_sql_llm.gguf",
    "training_metrics.json",
    "baseline_eval.json",
    "baseline_v1_4m_eval.json",
)

DEPLOY_FILES = (
    "Modelfile",
    "Modelfile.oracle",
    "Modelfile.teradata",
    "Modelfile.mssql",
    "Modelfile.mysql",
    "lmstudio-preset.json",
)

HF_METADATA_FILES = (
    "dataset_manifest.json",
    "frozen_eval.json",
    "train_hash_index.jsonl.gz",
)

STANDALONE_GITIGNORE = """# Python bytecode & caches
__pycache__/
*.py[cod]
*$py.class
.pytest_cache/
.ruff_cache/
.mypy_cache/
*.egg-info/
build/
dist/

# Virtual environments & secrets
.venv/
venv/
.env
.env.*

# OS metadata
.DS_Store
Thumbs.db

# Large cached raw/processed Hugging Face datasets (>100 MB exceeds GitHub limits)
# Re-download anytime via: python -m micro_llm.public_datasets
data/hf_cache/raw/
data/hf_cache/*.jsonl
!data/hf_cache/dataset_manifest.json
!data/hf_cache/frozen_eval.json
!data/hf_cache/train_hash_index.jsonl.gz

# Large cached execution evaluation benchmarks & extracted SQLite databases
# Re-download anytime via: python -m micro_llm.execution_eval
data/eval_cache/

# Generated execution-verified training datasets (reproducible via python -m data_gen.pipeline)
data/generated/*.jsonl
data/generated/*.db
!data/generated/manifest.json
!data/generated/real_manifest.json
!data/generated/rft_manifest.json
!data/generated/rft_manifest_v2.json
!data/generated/cycle5_eval_comparison.json
!data/generated/prompt11_constrained_eval.json
!data/generated/prompt13_capacity_comparison.json

# Downloaded real training caches & opt-in local hard-mining logs (never published)
data/real_cache/
data/hard_mining/

# Cycle 5 GGUF & unshipped Prompt 13 experimental weights
models/cycle5/micro_sql_llm.gguf
models/cycle5_sft/
models/exp_12m_1024/
"""

STANDALONE_PYPROJECT = """[build-system]
requires = ["setuptools>=68.0", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "microsql-llm"
version = "2.0.0"
description = "Ultra-Compact 4.0M INT8/GGUF Multi-Dialect SQL Language Model (Oracle, Teradata, MSSQL, MySQL, SQLite) with Pure-NumPy Runtime, Ollama/LM Studio GGUF & OpenAI-Compatible API"
readme = "README.md"
license = { file = "LICENSE" }
authors = [{ name = "daoudz", email = "ahmed.mustafa.daoud@gmail.com" }]
requires-python = ">=3.10"
keywords = ["sql", "llm", "micro-llm", "oracle", "teradata", "mssql", "mysql", "ollama", "lm-studio", "gguf", "numpy"]
classifiers = [
    "Development Status :: 4 - Beta",
    "Intended Audience :: Developers",
    "Intended Audience :: Science/Research",
    "License :: OSI Approved :: Apache Software License",
    "Programming Language :: Python :: 3",
    "Topic :: Database",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
]
dependencies = [
    "numpy>=1.26.0",
]

[project.optional-dependencies]
server = [
    "fastapi>=0.115.0",
    "uvicorn>=0.32.0",
    "pydantic>=2.10.0",
]
train = [
    "torch>=2.4.0",
]
dev = [
    "pytest>=8.0.0",
    "httpx>=0.27.0",
    "ruff>=0.8.0",
]

[project.scripts]
microsql-llm = "micro_llm.sdk:main"
microsql-openai-server = "micro_llm.openai_server:main"
microsql-export-gguf = "micro_llm.export_gguf:main"
microsql-workflows = "micro_llm.workflows:main"
microsql-hard-mine = "data_gen.hard_mine_job:main"

[project.urls]
Homepage = "https://github.com/daoudz/MicroSQL-LLM"
Repository = "https://github.com/daoudz/MicroSQL-LLM"
"Hugging Face" = "https://huggingface.co/daoud88/MicroSQL-LLM"
"Parent IDE" = "https://github.com/daoudz/SQL-Studio"

[tool.setuptools.packages.find]
include = ["micro_llm*", "sql_engine*", "evals*", "data_gen*"]

[tool.ruff.lint]
select = ["E4", "E7", "E9", "F"]
"""

STANDALONE_REQUIREMENTS = """numpy>=1.26.0
fastapi>=0.115.0
uvicorn>=0.32.0
pydantic>=2.10.0
httpx>=0.27.0
pytest>=8.0.0
"""

STANDALONE_REQUIREMENTS_TRAIN = """torch>=2.4.0
numpy>=1.26.0
"""

STANDALONE_PYTEST_INI = """[pytest]
testpaths = tests
python_files = test_*.py
addopts = -v --tb=short
"""

STANDALONE_README = """# MicroSQL-LLM (`MicroSQL-LM-4.0M-INT8-v2`)

**Ultra-compact 4.0M-parameter multi-dialect SQL language model trained from scratch** for **Oracle**, **Teradata**, **Microsoft SQL Server (MSSQL / T-SQL)**, **MySQL**, and **SQLite** — ready for **Ollama**, **LM Studio**, **pure-NumPy Python embedding** (zero PyTorch), and **OpenAI-compatible `/v1` API** serving.

[![Parameters](https://img.shields.io/badge/parameters-4.0M%20(4%2C005%2C136)-blue)](#model-summary--benchmarks)
[![NPZ](https://img.shields.io/badge/INT8%20.npz-3.61%20MB-success)](models/micro_sql_llm.npz)
[![GGUF](https://img.shields.io/badge/GGUF%20v3%20Q8__0-4.12%20MB-success)](models/micro_sql_llm.gguf)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-daoud88%2FMicroSQL--LLM-yellow)](https://huggingface.co/daoud88/MicroSQL-LLM)
[![Demo Space](https://img.shields.io/badge/Hugging%20Face-Demo%20Space-yellow)](https://huggingface.co/spaces/daoud88/microsql-lm-demo)
[![Ollama](https://img.shields.io/badge/Ollama-verified%200.23.0-informational)](#quick-start-ollama)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

> **Naming:** The repository is **`MicroSQL-LLM`** ([`daoudz/MicroSQL-LLM`](https://github.com/daoudz/MicroSQL-LLM) on GitHub, [`daoud88/MicroSQL-LLM`](https://huggingface.co/daoud88/MicroSQL-LLM) on Hugging Face Hub) and the checkpoint is **`MicroSQL-LM`** (`MicroSQL-LM-4.0M-INT8-v2`, kept unchanged to match the GGUF metadata and citation).

> [!TIP]
> **Parent Enterprise SQL IDE:** Looking for the full multi-tab SQL editor, autonomous verification agent, connection pool, Fernet vault, and 12-table sandbox DB? Visit **[github.com/daoudz/SQL-Studio](https://github.com/daoudz/SQL-Studio)**. This repository is the standalone model & runtime sub-project for focused model development and easy integration into any tool.

---

## Documentation & Live Demo

- **[Hugging Face Model Hub (`daoud88/MicroSQL-LLM`)](https://huggingface.co/daoud88/MicroSQL-LLM)** — Published model card, `Q8_0` GGUF v3 weights (`ollama run hf.co/daoud88/MicroSQL-LLM`), INT8 `.npz` weights, frozen held-out eval set, and `MicroSQLClient.from_hub("daoud88/MicroSQL-LLM")` download target.
- **[Interactive Demo Space (Hugging Face)](https://huggingface.co/spaces/daoud88/microsql-lm-demo)** — In-Browser Pyodide Pure-NumPy Static Space (zero install) running `MicroSQL-LM-4.0M-INT8-v2` across Oracle, Teradata, MSSQL, MySQL, and SQLite (source + local Gradio `app.py` in [`deploy/hf_space/`](deploy/hf_space/)).
- **[Usage Guide: Ollama, LM Studio, Python SDK & OpenAI `/v1` Server](docs/USAGE_AND_OLLAMA_LMSTUDIO_GUIDE.md)** — Complete step-by-step instructions, dialect Modelfiles, LM Studio presets, control-token reference, and Node.js / LangChain / LlamaIndex integration.
- **[Comprehensive Training Log & Benchmark Report](docs/TRAINING_LOG_REPORT.md)** — 3-stage progression (`0.87M -> 4.0M v1 -> 4.0M v2`), 7 Hugging Face dataset sources & SHA-256 zero-leakage audit, Cycle 1–4 / Epoch 1–14 logs, quantization parity, and qualitative SQL probes.
- **[Licensing & Enterprise Support](COMMERCIAL_LICENSE.md)** — Permissive Apache-2.0 license summary and optional enterprise support contact.

---

## Model Summary & Benchmarks

- **Trained from Scratch**: There is **no base model** and **no fine-tuned checkpoint** behind `MicroSQL-LM-4.0M-INT8-v2` — all `4,005,136` parameters, the custom `2,560`-token SQL trie tokenizer, and the 3 multi-task heads were initialized randomly and trained end-to-end.
- **Intended Use**: Offline SQL drafting, explanation, review, and dialect translation inside an IDE, CLI, or embedded tool; air-gapped and CPU-only environments; a drafting aid whose output is validated before it runs.
- **Out of Scope**: No execution guarantees, `256`-token context window, single- and few-table queries only, no DDL/DCL, English only, and not a substitute for a full-size model on complex enterprise schemas.
- **Training Hardware & Wall-Clock Time**: `AMD Ryzen 7 5800H CPU (CPU-only PyTorch, ~29 GB RAM)` — **`5,584.45s (~93.1 min)`** across **4 cycles / 14 cumulative epochs** (`115,000` cumulative training samples; `1,987.42s` Cycle 1 + `3,597.03s` Cycles 2–4).
- **Architecture**: 6-layer Llama-style decoder-only micro-transformer (`RMSNorm`, `RoPE`, Grouped-Query Attention `8Q/2KV`, `SwiGLU`, tied embeddings, `vocab=2,560`, `d_model=256`, `d_ff=512`, `max_seq_len=256`) + 3 multi-task heads (`dialect_head`, 10-rule `issue_head`, `validity_head`).
- **Training Data**: **7 public Hugging Face SQL repositories** (`276,346` raw -> `180,233` unique AST-validated rows: `train=148,767`, `val=13,224`, `heldout_test=18,242`; **0** SQL-hash & **0** schema-fingerprint leakage verified in [`data/hf_cache/dataset_manifest.json`](data/hf_cache/dataset_manifest.json)).

| Metric (Frozen Zero-Leakage Held-Out Eval) | `0.87M` Baseline | `4.0M` v1 | `4.0M` v2 (Final) |
| :--- | ---: | ---: | ---: |
| Parameters | 871,439 | 4,005,136 | **4,005,136** |
| Disk Size (INT8 `.npz`) | 0.81 MB | 3.61 MB | **3.61 MB** (`3,782,960 B`, 4.23x vs FP32) |
| GGUF v3 Export (`Q8_0`) | — | — | **4.12 MB** (`4,318,688 B`) |
| Completion Loss | 12.4671 | 0.6996 | **0.5274** (-24.6% vs v1) |
| Completion Perplexity | 259,657.898 | 2.013 | **1.694** (-0.319 vs v1) |
| Completion Token Accuracy | 6.03% | 84.24% | **87.37%** (+3.13 pp vs v1) |
| Parses & Matches Schema (not execution accuracy) | 0.00% | 90.00% | **91.33%** (+1.33 pp vs v1) |
| Basic Parses & Matches Schema (not execution accuracy) | 0.00% | 95.41% | **94.90%** (-0.51 pp vs v1) |
| FP32-vs-INT8 Cosine Similarity | N/A | 0.99982 | **0.99988** (Top-1 match: `true`) |
| Pure-NumPy CPU Latency (Analyze / Generate) | 4.39 / 27.68 ms | 7.91 / 166.07 ms | **8.06 / 162.60 ms** |

*Checkpoint release note: `MicroSQL-LM-4.0M-INT8` (`v1`) was an intermediate checkpoint that was never released; its metrics are kept in [`models/training_metrics.json`](models/training_metrics.json) and [`models/baseline_v1_4m_eval.json`](models/baseline_v1_4m_eval.json).*

*Definition: **Parses & Matches Schema (not execution accuracy)** checks only whether the output parses, passes the schema validator, and names a table that exists in the provided schema — not semantic correctness or execution equivalence. **Basic Parses & Matches Schema (not execution accuracy)** uses the same check restricted to `complexity == "basic"` (`basic SQL`).*

### Auxiliary Classification & Validation Heads (`1,500` Held-Out Samples)

The two `100.00%` scores below measure **5-way dialect classification** and **10-label anti-pattern detection** over the `1,500`-sample held-out classification/validation set (`500` raw-SQL dialect/anti-pattern samples + `1,000` validity samples) — keyword-separable classification tasks, not SQL generation quality (the `0.87M` baseline also hits `100.00%` on both despite `0.00%` generation pass rate):

| Model / Baseline | Raw-SQL Dialect Accuracy (5-way) | Raw-SQL Anti-Pattern Micro-F1 (10 labels) | SQL Validity Accuracy / Macro-F1 (binary) |
| :--- | ---: | ---: | ---: |
| *Majority-Class Baseline (Floor)* | *20.00%* | *0.00% F1* *(91.80% neg-class label acc)* | *50.00% / 33.33%* |
| `0.87M` Baseline | 100.00% | 100.00% | N/A |
| `4.0M` v1 | 100.00% | 100.00% | 98.70% / 98.70% |
| **`4.0M` v2 (Final)** | **100.00%** | **100.00%** | **99.50% / 99.50%** |

### Execution Accuracy (SQLite, Deduplicated vs. Training Manifest)

Evaluated in pure-neural mode (`MicroSQLInferenceEngine`, greedy `temperature=0.0`, `max_new_tokens=96`) via [`micro_llm/execution_eval.py`](micro_llm/execution_eval.py). Both benchmarks were deduplicated against [`data/hf_cache/dataset_manifest.json`](data/hf_cache/dataset_manifest.json) by normalized SQL hash and question hash (`0` rows dropped on both). **Spider 1.0 dev is intentionally excluded**: `dataset_manifest.json` lists `richardr1126/spider-context-validation` (`1,034` rows = Spider 1.0 dev reformatted), so Spider dev is training data here and would be contaminated.

| Dataset | Dropped vs. Manifest | N (after dedupe) | Valid-Execution Rate | Execution Match |
| :--- | ---: | ---: | ---: | ---: |
| `birdsql/bird_mini_dev` *(BIRD dev, disjoint from BIRD train)* | 0 | 500 | **9.80%** (`49/500`) | **0.00%** (`0/500`) |
| `KaggleDBQA` *(unseen source — zero-shot generalization)* | 0 | 185 | **13.51%** (`25/185`) | **0.00%** (`0/185`) |

> Both benchmarks sit deliberately outside this model's stated scope: long multi-table questions and schemas far beyond the 256-token window, which the Out of Scope section above rules out. They are published to keep this page honest about what a 4M-parameter model can and cannot do, not as a production accuracy claim. The in-scope numbers are the held-out generation results above.

*Scope note: This table covers pure-neural mode only; hybrid mode (neural plus AST grounding) is not measured by it.*

*Definitions: **Valid-execution rate** — generated SQL ran without error against the shipped SQLite file. **Execution match** — predicted and gold result sets are equal as multisets, compared order-sensitively only when the gold query has a top-level `ORDER BY`.*

```bash
# Optional on a fresh clone: hydrate data/hf_cache/ first for full manifest deduplication (install pyarrow for raw .parquet files)
python -m micro_llm.public_datasets --cache-dir data/hf_cache
python -m micro_llm.execution_eval --dataset birdsql/bird_mini_dev --model-dir models --limit 500
python -m micro_llm.execution_eval --dataset kaggledbqa --model-dir models
```

### Reproduce These Numbers (Torch-Free Pure-NumPy Eval)

Reproduce the exact frozen held-out benchmark numbers from [`data/hf_cache/frozen_eval.json`](data/hf_cache/frozen_eval.json) in a clean environment with **only `numpy` and `huggingface_hub`** (no PyTorch, no FastAPI):

```bash
python -m venv /tmp/v && source /tmp/v/bin/activate
pip install numpy huggingface_hub
python -m micro_llm.evaluate --bench data/hf_cache/frozen_eval.json --model-dir models
```
*(Pass `--limit N`, e.g. `--limit 20`, for a quick smoke check across both splits.)*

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

---

### Phase 2: Execution-Verified Data, Cycle 5, Constrained Decoding & Hard Mining (Prompts 8–13)

- **Verified data & licence manifest** ([`data/MANIFEST.md`](data/MANIFEST.md)): `20,000` original synthetic SQL rows (Apache-2.0) + `14,950` train-only real rows (`BIRD/Spider/CoSQL train`, CC BY-SA 4.0, `formula_1` excluded, raw JSONLs gitignored).
- **Constrained decoding** (`micro_llm/constrained_decoding.py`, default ON in hybrid): pure-NumPy schema/dialect/date/balance masking (`<+20%` overhead).
- **Hard-example mining loop** (`micro_llm/hard_mining.py`, `data_gen/hard_mine_job.py`): opt-in local logging, weekly verified conversion, `failure_class_counts` in eval output.
- **12.6M / 1024-ctx experiment** (`DO_NOT_SHIP`): `11.23 MB` INT8 (`<25 MB`), CPU-undertrained (`PPL 15.942`); **`4.0M / 256` kept as embedded tier**.

| Model / Mode | INT8 Size | `KaggleDBQA` (`N=185`, neural) | `BIRD mini-dev` (`N=500`, neural) | Fixture CI Gate (`hybrid`) |
| :--- | ---: | :--- | :--- | :--- |
| **`models` (`4.0M` v2)** | `3.61 MB` | valid `13.51%`, match **`0/185` (`0.00%`)** | valid `9.80%`, match `0/500` (`0.00%`) | `36/43` (`83.72%`) |
| `models/cycle5` (`4.0M` c5, unconstrained) | `3.61 MB` | valid `18.38%`, match **`6/185` (`3.24%`)** | valid `15.00%`, match `0/500` (`0.00%`) | `37/43` (`86.05%`) |
| **`models/cycle5` (`4.0M` c5 + constrained)** | `3.61 MB` | valid **`38.38%`**, match **`8/185` (`4.32%`)** | valid **`34.60%`**, match `0/500` (`0.00%`) | **`38/43` (`88.37%`)** |
| `12.6M / 1024` exp (`DO_NOT_SHIP`) | `11.23 MB` | valid `20.54%`, match `1/185` (`0.54%`) | valid `11.60%`, match `0/500` (`0.00%`) | `41/43` (`95.35%`) |

*(Full JSON evidence in `data/generated/`: `cycle5_eval_comparison.json`, `prompt11_constrained_eval.json`, `prompt13_capacity_comparison.json`.)*

---

## Quick Start: Ollama

```bash
# Direct from Hugging Face Hub
ollama run hf.co/daoud88/MicroSQL-LLM "top 5 completed orders in 2025"

# Or build local Modelfiles from repository root
ollama create microsql-lm -f Modelfile
ollama run microsql-lm "top 5 completed orders in 2025"

# Or create dialect-pinned Ollama models
ollama create microsql-oracle -f deploy/Modelfile.oracle
ollama create microsql-teradata -f deploy/Modelfile.teradata
ollama create microsql-mssql -f deploy/Modelfile.mssql
ollama create microsql-mysql -f deploy/Modelfile.mysql
```

Verified live on **Ollama 0.23.0**: `0.32s` CPU load, `4.06 MiB` model buffer, **4/4 exact character-for-character match** vs. native NumPy across Oracle, Teradata, MSSQL, and MySQL.

---

## Quick Start: LM Studio

1. Copy `models/micro_sql_llm.gguf` into LM Studio's models folder:
   - **Windows (PowerShell):**
     ```powershell
     $dest = "$env:USERPROFILE\\.lmstudio\\models\\local\\microsql-lm"
     New-Item -ItemType Directory -Force -Path $dest | Out-Null
     Copy-Item "models\\micro_sql_llm.gguf" "$dest\\micro_sql_llm.gguf"
     ```
   - **macOS / Linux:**
     ```bash
     mkdir -p ~/.lmstudio/models/local/microsql-lm
     cp models/micro_sql_llm.gguf ~/.lmstudio/models/local/microsql-lm/micro_sql_llm.gguf
     ```
2. Load `local/microsql-lm/micro_sql_llm.gguf` in LM Studio using the settings in [`deploy/lmstudio-preset.json`](deploy/lmstudio-preset.json) (`n_ctx=256`, `temperature=0.0`, `stop=["<|eos|>", "<|pad|>"]`, prompt template `<|task:generate|><|dialect:mssql|><|in|>{prompt}<|out|>`).
3. **For full hybrid AST grounding & classification heads (`dialect`, `issue`, `validity`)**, run the local OpenAI-compatible `/v1` server below instead of raw GGUF.

---

## Quick Start: Python SDK / CLI (Pure NumPy — Zero PyTorch)

```bash
pip install .          # numpy only!
# or: pip install -e ".[server,dev]"
```

```python
from micro_llm import MicroSQLClient

# mode="hybrid" (default) combines neural heads with deterministic SQL AST engine;
# mode="neural" runs only the pure-NumPy Transformer weights.
client = MicroSQLClient.from_pretrained("models", mode="hybrid")
# Or download directly from Hugging Face Hub:
# client = MicroSQLClient.from_hub("daoud88/MicroSQL-LLM", mode="hybrid")

res = client.generate(
    prompt="Show top 5 completed orders by total_amount descending",
    dialect="oracle",
    schema_tables={"orders": ["order_id", "customer_id", "status", "total_amount", "order_date"]},
)
print(res["sql"])
```

CLI:
```bash
python -m micro_llm.sdk generate --dialect oracle --schema "orders(order_id,status,total_amount)" --prompt "Show top 5 completed orders by total_amount descending"
python -m micro_llm.sdk --json analyze --sql "SELECT * FROM orders WHERE ROWNUM <= 5 ORDER BY total_amount DESC"
```

---

## Quick Start: Standalone OpenAI-Compatible `/v1` Server

```bash
pip install -r requirements.txt
python -m micro_llm.openai_server --host 127.0.0.1 --port 8080
```

Exposes `GET /v1/models`, `POST /v1/chat/completions` (JSON + SSE `stream=true`), and `POST /v1/completions` with aliases `microsql-lm`, `microsql-oracle`, `microsql-teradata`, `microsql-mssql`, `microsql-mysql`, `microsql-sqlite`, and `microsql-lm-neural`. Works directly with the OpenAI Python/JS SDKs, LangChain, LlamaIndex, Continue, Open WebUI, and cURL.

---

## Control-Token Prompt Format

```text
<|task:TASK|><|dialect:DIALECT|>[<|schema|>table(col1,col2,...)]<|in|>INPUT<|out|>
```

| Field | Supported Values |
| :--- | :--- |
| `TASK` | `generate`, `understand`, `review`, `optimize`, `translate`, `validate` |
| `DIALECT` | `oracle`, `teradata`, `mssql`, `mysql`, `sqlite` |
| `schema` *(optional)* | Compact `orders(order_id,status,total_amount);customers(customer_id,region)` |
| Stop tokens | `<|eos|>`, `<|pad|>` |

---

## Verification & Development

```bash
# Run standalone tests (no app/ or db_connectors/ required)
python -m pytest -v

# Verify GGUF v3 binary header, metadata, tensor shapes & alignment
python -m micro_llm.export_gguf --verify-only models/micro_sql_llm.gguf

# Lint
python -m ruff check micro_llm sql_engine evals tests

# Team golden-query eval & CI regression gate
python -m evals.runner --mode hybrid --ci-gate

# Offline read-only team workflows (PR review, Oracle<->Teradata migration, slow-query explainer)
python -m micro_llm.workflows --help
# Or after `pip install .`: microsql-workflows --help

# Refresh online datasets & continue multi-cycle training (requires PyTorch)
pip install -r requirements-train.txt
python -m micro_llm.public_datasets
python -m micro_llm.train --multicycle --output-dir models --cache-dir data/hf_cache
python -m micro_llm.export_gguf
```

### Roadmap (Sub-Project Development)
- Larger context window (`512`–`1024`) with expanded multi-table Oracle PL/SQL, Teradata BTEQ/FASTLOAD, and T-SQL stored procedure corpora.
- Direct-preference / execution-feedback tuning against sandboxed SQL execution plans.
- Native `Q4_K_M` / `Q8_0` GGUF benchmarks and ONNX Runtime / WebGPU exports for in-browser SQL IDE inference.
- Expanded strict-dialect transpilation and optimizer rewrite rules.

---

## License — Apache-2.0

Copyright 2026 **daoudz** ([https://github.com/daoudz](https://github.com/daoudz)).

Licensed under the **Apache License, Version 2.0** for both source code and trained `MicroSQL-LM` model weights (`.npz`, `.gguf`). Commercial, proprietary, SaaS, academic, and open-source use are permitted under the terms of [`LICENSE`](LICENSE). For optional custom dialect fine-tuning or enterprise support, see [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).
"""

STANDALONE_USAGE_GUIDE = """# MicroSQL-LM Usage Guide: Ollama, LM Studio, Python SDK & OpenAI `/v1` API

Complete guide for running and embedding **`MicroSQL-LM-4.0M-INT8-v2`** (`4,005,136` parameters, `3.61 MB` INT8 `.npz`, `4.12 MB` GGUF v3 `Q8_0`) in **Ollama**, **LM Studio**, **Python**, **Node.js/TypeScript**, **LangChain**, **LlamaIndex**, and **cURL**.

---

## 1. Choosing the Right Runtime Mode

| Deployment Path | Dependencies | Auxiliary Heads (`dialect`, `issue`, `validity`) | Deterministic AST Grounding & Rewrites | Best For |
| :--- | :--- | :---: | :---: | :--- |
| **Ollama Native GGUF** (`Modelfile` / `deploy/Modelfile.*`) | Ollama (`llama.cpp`) | No *(causal LM only)* | No | Zero-Python local CLI/API workflows |
| **LM Studio Native GGUF** (`models/micro_sql_llm.gguf`) | LM Studio (`llama.cpp`) | No *(causal LM only)* | No | Desktop GUI experimentation with raw GGUF |
| **Python SDK (`mode="hybrid"`)** (`micro_llm/sdk.py`) | `numpy` + `micro_llm/` + `sql_engine/` | Yes (`~8 ms` CPU) | Yes | Embedding inside Python apps, ETL, BI & agents |
| **Python SDK (`mode="neural"`)** (`micro_llm/sdk.py`) | **`numpy` only** | Yes (`~8 ms` CPU) | No (raw Transformer) | Minimal-footprint neural classification & drafting |
| **Standalone OpenAI `/v1` Server** (`micro_llm/openai_server.py`) | FastAPI + Uvicorn + NumPy | Yes | Yes (via aliases) | Node.js, Go, Java, LangChain, LlamaIndex, Open WebUI, Continue |

---

## 2. Running Locally on Ollama

### 2.1 Create & Run the Default Model

From the `MicroSQL-LLM` repository root (`Modelfile` references `./models/micro_sql_llm.gguf`):

```bash
# Optional: verify GGUF binary integrity first
python -m micro_llm.export_gguf --verify-only models/micro_sql_llm.gguf

# Register in Ollama (default template: generate / mssql)
ollama create microsql-lm -f Modelfile

# Run single-shot generation
ollama run microsql-lm "top 5 completed orders in 2025"
```

### 2.2 Dialect-Pinned Ollama Models

Pre-built Modelfiles are included in `deploy/` for each major enterprise SQL engine:

```bash
ollama create microsql-oracle   -f deploy/Modelfile.oracle
ollama create microsql-teradata -f deploy/Modelfile.teradata
ollama create microsql-mssql    -f deploy/Modelfile.mssql
ollama create microsql-mysql    -f deploy/Modelfile.mysql

ollama run microsql-oracle   "top 5 completed orders in 2025"
ollama run microsql-teradata "top 5 completed orders in 2025"
ollama run microsql-mysql    "top 5 completed orders in 2025"
```

### 2.3 Passing Schemas & Switching Tasks via Ollama HTTP API (`raw: true`)

To pass compact table schemas (`table(col1,col2,...)`) or switch between `generate`, `understand`, `review`, `optimize`, `translate`, and `validate`, send `raw: true` to `http://127.0.0.1:11434/api/generate`:

```bash
# Generate Oracle SQL with schema context
curl http://127.0.0.1:11434/api/generate -d '{
  "model": "microsql-lm",
  "raw": true,
  "stream": false,
  "prompt": "<|task:generate|><|dialect:oracle|><|schema|>orders(order_id,customer_id,status,total_amount,order_date)<|in|>List top 5 orders by total_amount descending<|out|>",
  "options": {"temperature": 0.0, "num_predict": 96, "num_ctx": 256, "stop": ["<|eos|>", "<|pad|>"]}
}'

# Review an Oracle query for anti-patterns
curl http://127.0.0.1:11434/api/generate -d '{
  "model": "microsql-lm",
  "raw": true,
  "stream": false,
  "prompt": "<|task:review|><|dialect:oracle|><|in|>SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC<|out|>",
  "options": {"temperature": 0.0, "num_predict": 96, "num_ctx": 256, "stop": ["<|eos|>", "<|pad|>"]}
}'

# Optimize an MSSQL query
curl http://127.0.0.1:11434/api/generate -d '{
  "model": "microsql-lm",
  "raw": true,
  "stream": false,
  "prompt": "<|task:optimize|><|dialect:mssql|><|schema|>employees(emp_id,full_name,salary,hire_date)<|in|>SELECT TOP 5 emp_id, salary FROM employees WITH (NOLOCK) WHERE YEAR(hire_date) = 2024<|out|>",
  "options": {"temperature": 0.0, "num_predict": 96, "num_ctx": 256, "stop": ["<|eos|>", "<|pad|>"]}
}'
```

### 2.4 Verified GGUF v3 Binary Specs & Ollama Parity

- **Format**: GGUF v3, `general.architecture = "llama"`, `general.name = "MicroSQL-LM-4.0M-INT8-v2"`
- **Quantization**: `Q8_0` (`general.file_type = 7`) for 2D projection & tied embedding weights; `F32` for 1D `RMSNorm` weights
- **Structure**: `56` tensors, `33` metadata KV entries, `alignment = 32`, `tensor_data_offset = 57824`
- **File Size**: `4,318,688` bytes (`4.12 MB`)
- **SHA-256**: `dcd727a6cd365b3f8062fc5a3cd494fb6bd9743dddefb54aff3b6933f5fcad9a`
- **Ollama 0.23.0 Verification**: `0.32s` CPU load, `4.06 MiB` CPU model buffer, `0.38 MiB` KV buffer, **4/4 exact character-for-character output match** and **14/14 token count parity** vs. native NumPy across Oracle, Teradata, MSSQL, and MySQL.

---

## 3. Running Locally on LM Studio

### Option A: Direct GGUF Import (`models/micro_sql_llm.gguf`)

1. Copy `models/micro_sql_llm.gguf` into LM Studio's `publisher/repo/` directory layout:
   - **Windows (PowerShell):**
     ```powershell
     $dest = "$env:USERPROFILE\\.lmstudio\\models\\local\\microsql-lm"
     New-Item -ItemType Directory -Force -Path $dest | Out-Null
     Copy-Item "models\\micro_sql_llm.gguf" "$dest\\micro_sql_llm.gguf"
     ```
   - **macOS / Linux:**
     ```bash
     mkdir -p ~/.lmstudio/models/local/microsql-lm
     cp models/micro_sql_llm.gguf ~/.lmstudio/models/local/microsql-lm/micro_sql_llm.gguf
     ```
   *(If you configured a custom Models Directory in LM Studio Settings, place `local/microsql-lm/micro_sql_llm.gguf` inside that folder instead.)*
2. Open **LM Studio -> My Models** and load `local/microsql-lm/micro_sql_llm.gguf`.
3. Apply the recommended settings from [`deploy/lmstudio-preset.json`](../deploy/lmstudio-preset.json):
   - **Context Length (`n_ctx`)**: `256`
   - **Temperature**: `0.0`
   - **Top P**: `0.9`
   - **Max Predicted Tokens**: `96`
   - **Stop Strings**: `<|eos|>`, `<|pad|>`
4. Configure the **Prompt Template** (Manual / Custom):
   - **System Prefix / Suffix**: `<|schema|>` / *(empty)*
   - **User Prefix / Suffix**: `<|task:generate|><|dialect:mssql|><|in|>` / `<|out|>`
   - Replace `mssql` with `oracle`, `teradata`, `mysql`, or `sqlite`, and `generate` with `understand`, `review`, `optimize`, `translate`, or `validate`.
5. Or test raw control-token prompts directly in LM Studio's Playground:
   ```text
   <|task:generate|><|dialect:oracle|><|schema|>orders(order_id,customer_id,status,total_amount,order_date)<|in|>List top 5 orders by total_amount descending<|out|>
   ```

### Option B: Connect OpenAI-Compatible Clients to the Hybrid `/v1` Server

For full hybrid neuro-symbolic SQL intelligence (including AST validation, deterministic optimizer rewrites, `dialect_head`, `issue_head`, and `validity_head`):

```bash
python -m micro_llm.openai_server --host 127.0.0.1 --port 8080
```

Configure your client (Open WebUI, Continue, Cline, LangChain, LlamaIndex, or any OpenAI-compatible UI):
- **Base URL**: `http://127.0.0.1:8080/v1`
- **API Key**: `microsql-local` *(any non-empty string)*
- **Model**: `microsql-lm`, `microsql-oracle`, `microsql-teradata`, `microsql-mssql`, `microsql-mysql`, `microsql-sqlite`, or `microsql-lm-neural`

---

## 4. Embedding in Other Python Projects

### 4.1 Pure-NumPy High-Level SDK (`MicroSQLClient`)

```python
from micro_llm.sdk import MicroSQLClient

# mode="hybrid" uses sql_engine + neural model (only requires numpy!)
# mode="neural" uses ONLY the pure-NumPy Transformer weights
client = MicroSQLClient.from_pretrained("models", mode="hybrid")

schema = {
    "orders": ["order_id", "customer_id", "region", "status", "total_amount", "order_date"],
    "employees": ["emp_id", "dept_id", "full_name", "salary", "hire_date"],
}

# Generate dialect-specific SQL
gen = client.generate(
    prompt="Show top 5 completed orders by total_amount descending",
    dialect="oracle",
    schema_tables=schema,
)
print(gen["sql"])

# Review, Optimize, Translate, Validate, Understand & Analyze
rev = client.review("SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC", dialect="oracle", schema_tables=schema)
opt = client.optimize("SELECT TOP 5 emp_id, salary FROM employees WITH (NOLOCK) WHERE YEAR(hire_date) = 2024", dialect="mssql", schema_tables=schema)
tr  = client.translate("SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC", source_dialect="oracle", target_dialect="mssql")
val = client.validate("SELECT region, COUNT(*) AS order_cnt FROM orders WHERE status = 'completed' GROUP BY region LIMIT 10", dialect="mysql", schema_tables=schema)
und = client.understand("LOCKING ROW FOR ACCESS SEL TOP 10 customer_id, total_amount FROM orders ORDER BY total_amount DESC", dialect="teradata")
ana = client.analyze("SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC")
```

### 4.2 Low-Level Engine (`MicroSQLInferenceEngine`)

```python
from micro_llm.inference import MicroSQLInferenceEngine

engine = MicroSQLInferenceEngine.load("models")
prompt = engine.tokenizer.format_prompt(
    task="generate",
    dialect="teradata",
    user_input="Show top 10 accounts by balance descending",
    schema_hint="accounts(account_id,customer_id,balance,region)",
)
out = engine.generate(prompt, max_new_tokens=96, temperature=0.0)
print(out["text"], f"({out['latency_ms']} ms)")
```

### 4.3 Standalone CLI (`python -m micro_llm.sdk`)

```bash
python -m micro_llm.sdk --json info
python -m micro_llm.sdk generate --dialect oracle --schema "orders(order_id,status,total_amount)" --prompt "Show top 5 completed orders by total_amount descending"
python -m micro_llm.sdk optimize --dialect mssql --sql "SELECT TOP 5 emp_id FROM employees WITH (NOLOCK) WHERE YEAR(hire_date) = 2024"
python -m micro_llm.sdk translate --source oracle --target mssql --sql "SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC"
python -m micro_llm.sdk --json analyze --sql "LOCKING ROW FOR ACCESS SEL TOP 10 customer_id FROM orders"
python -m micro_llm.sdk --mode neural --json generate --dialect teradata --schema "accounts(account_id,balance)" --prompt "Show top 10 accounts by balance descending"
```

---

## 5. Using from Any Language via OpenAI-Compatible `/v1` Server

Start the server:
```bash
python -m micro_llm.openai_server --host 127.0.0.1 --port 8080
```

### cURL
```bash
curl -X POST http://127.0.0.1:8080/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "microsql-oracle",
    "temperature": 0.0,
    "messages": [
      {"role": "system", "content": "task: generate\\nschema: orders(order_id,customer_id,status,total_amount,order_date)"},
      {"role": "user", "content": "Show top 5 completed orders by total_amount descending"}
    ]
  }'
```

### Node.js / TypeScript (`npm install openai`)
```typescript
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://127.0.0.1:8080/v1",
  apiKey: "microsql-local",
});

const res = await client.chat.completions.create({
  model: "microsql-oracle",
  temperature: 0,
  messages: [
    { role: "system", content: "task: generate\\nschema: orders(order_id,customer_id,status,total_amount,order_date)" },
    { role: "user", content: "Show top 5 completed orders by total_amount descending" },
  ],
});
console.log(res.choices[0].message.content);
```

### Python `openai` SDK / LangChain / LlamaIndex
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="microsql-local")
resp = client.chat.completions.create(
    model="microsql-mssql",
    temperature=0.0,
    messages=[
        {"role": "system", "content": "task: optimize"},
        {"role": "user", "content": "SELECT TOP 5 emp_id, salary FROM employees WITH (NOLOCK) WHERE YEAR(hire_date) = 2024"},
    ],
)
print(resp.choices[0].message.content)
```

---

## 6. Honest Technical Notes: GGUF / `llama.cpp` / Ollama / LM Studio

1. **RoPE Permutation**: Native `MicroSQL-LM` uses half-split (NeoX-style) RoPE, while `llama.cpp`'s `llama` architecture uses interleaved RoPE. `micro_llm/export_gguf.py` permutes `attn_q.weight` and `attn_k.weight` rows during export (`microsql.rope_permuted_for_llama_cpp = true`), matching native attention logits to `< 1e-5`.
2. **Tokenizer Mapping (`longest_match_trie` -> `t5` UGM Viterbi)**: `MicroSQLTokenizer` is a greedy left-to-right longest-match trie. In GGUF, it is encoded as `tokenizer.ggml.model = "t5"` (`LLAMA_VOCAB_TYPE_UGM`) with `add_space_prefix = false`, spaces mapped to `▁` (`\\u2581`), control tokens marked `CONTROL`, and length-favoring scores. On rare ambiguous overlapping substrings or literal `▁` (U+2581) characters, UGM Viterbi segmentation can differ slightly from greedy longest-match.
3. **Omitted Auxiliary Heads in Raw GGUF**: Standard `llama.cpp` / Ollama / LM Studio GGUF runs the causal LM Transformer backbone only (`microsql.auxiliary_heads_omitted = true`). The 3 auxiliary classification heads (`dialect_head`, `issue_head`, `validity_head`) and deterministic AST grounding/rewriting are only executed via `MicroSQLClient` (`mode="hybrid"`) or `python -m micro_llm.openai_server`.

---

## 7. Retraining & Re-Exporting GGUF (Sub-Project Development)

```bash
pip install -r requirements-train.txt

# 1. Retrieve & deduplicate public Hugging Face SQL datasets (zero leakage vs frozen_eval.json)
python -m micro_llm.public_datasets --cache-dir data/hf_cache

# 2. Continue multi-cycle training from current checkpoint
python -m micro_llm.train --multicycle --output-dir models --cache-dir data/hf_cache

# 3. Re-export & verify GGUF v3 binary + regenerate deploy/Modelfile
python -m micro_llm.export_gguf
python -m micro_llm.export_gguf --verify-only models/micro_sql_llm.gguf
```
"""

STANDALONE_PORTABILITY_TEST = '''"""Standalone Portability Tests for MicroSQL-LLM (zero imports from app/ or db_connectors/)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from micro_llm.config import MicroSQLConfig
from micro_llm.export_gguf import verify_gguf
from micro_llm.openai_server import create_openai_app
from micro_llm.sdk import MicroSQLClient

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"


def test_standalone_sdk_hybrid_and_neural() -> None:
    hybrid = MicroSQLClient.from_pretrained(MODELS_DIR, mode="hybrid")
    assert hybrid.model_info()["sdk_mode"] == "hybrid"

    gen = hybrid.generate(
        "top 5 completed orders in 2025",
        dialect="oracle",
        schema_tables={"orders": ["order_id", "customer_id", "order_date", "status", "total_amount"]},
    )
    assert "FETCH FIRST 5 ROWS ONLY" in gen["sql"].upper()
    assert gen["validation"]["valid"] is True

    val = hybrid.validate("SELECT order_id FROM orders LIMIT 5", dialect="oracle")
    assert val["valid"] is False

    neural = MicroSQLClient.from_pretrained(MODELS_DIR, mode="neural")
    assert neural.model_info()["sdk_mode"] == "neural"
    assert neural._service is None
    ana = neural.analyze("SELECT TOP 5 order_id FROM orders WITH (NOLOCK)")
    assert ana["predicted_dialect"] == "mssql"

    proc = subprocess.run(
        [sys.executable, "-m", "micro_llm.sdk", "--model-dir", str(MODELS_DIR), "--mode", "neural", "--json", "info"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout)["sdk_mode"] == "neural"


def test_standalone_openai_server() -> None:
    client = TestClient(create_openai_app(model_dir=MODELS_DIR))
    assert client.get("/health").status_code == 200

    models = client.get("/v1/models")
    assert models.status_code == 200
    ids = {m["id"] for m in models.json()["data"]}
    assert {"microsql-lm", "microsql-oracle", "microsql-teradata", "microsql-mssql", "microsql-mysql", "microsql-lm-neural"} <= ids

    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "microsql-oracle",
            "messages": [{"role": "user", "content": "top 5 completed orders in 2025"}],
        },
    )
    assert r.status_code == 200
    assert "FETCH FIRST 5 ROWS ONLY" in r.json()["choices"][0]["message"]["content"].upper()

    r_comp = client.post(
        "/v1/completions",
        json={
            "model": "microsql-lm-neural",
            "prompt": "<|task:generate|><|dialect:mysql|><|in|>top 5 orders<|out|>",
            "max_tokens": 32,
        },
    )
    assert r_comp.status_code == 200
    assert len(r_comp.json()["choices"][0]["text"]) > 0


def test_gguf_modelfiles_and_lmstudio_preset() -> None:
    cfg = MicroSQLConfig.load(MODELS_DIR / "config.json")
    insp = verify_gguf(MODELS_DIR / "micro_sql_llm.gguf", expected_config=cfg)
    assert insp.valid is True, insp.errors
    assert insp.metadata.get("general.architecture") == "llama"

    root_mf = (REPO_ROOT / "Modelfile").read_text(encoding="utf-8")
    assert "FROM ./models/micro_sql_llm.gguf" in root_mf

    for dialect in ("oracle", "teradata", "mssql", "mysql"):
        mf_text = (REPO_ROOT / "deploy" / f"Modelfile.{dialect}").read_text(encoding="utf-8")
        assert f"<|dialect:{dialect}|>" in mf_text
        assert "FROM ../models/micro_sql_llm.gguf" in mf_text

    preset = json.loads((REPO_ROOT / "deploy" / "lmstudio-preset.json").read_text(encoding="utf-8"))
    assert preset["context_length"] == cfg.max_seq_len
    assert "<|eos|>" in preset["stop_strings"]
    assert "<|pad|>" in preset["stop_strings"]


def test_standalone_canonical_hub_naming_and_from_hub_default(monkeypatch) -> None:
    import types

    captured: dict[str, object] = {}

    def _fake_snapshot_download(**kwargs: object) -> str:
        captured.update(kwargs)
        return str(MODELS_DIR)

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.snapshot_download = _fake_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    client = MicroSQLClient.from_hub(mode="neural")
    assert captured["repo_id"] == "daoud88/MicroSQL-LLM"
    assert client.model_info()["model_name"] == "MicroSQL-LM-4.0M-INT8-v2"

    for rel in (
        "README.md",
        "pyproject.toml",
        "micro_llm/sdk.py",
        "docs/TRAINING_LOG_REPORT.md",
        "deploy/hf_space/README.md",
        "deploy/hf_space/index.html",
        "deploy/hf_space/worker.js",
        "deploy/hf_space/space_runner.py",
        "deploy/hf_space/app.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "MicroSQl-LLM" not in text, f"Legacy typo found in {rel}"
    assert "https://huggingface.co/daoud88/MicroSQL-LLM" in (REPO_ROOT / "README.md").read_text(encoding="utf-8")
'''


def _copy_py_package(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.is_file() and item.suffix == ".py":
            shutil.copy2(item, dst / item.name)


def _clean_output_preserving_git(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for child in out_dir.iterdir():
        if child.name == ".git":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def export_subproject(output_dir: Path) -> None:
    _clean_output_preserving_git(output_dir)

    # 1. Core Python packages (micro_llm, sql_engine, evals)
    _copy_py_package(REPO_ROOT / "micro_llm", output_dir / "micro_llm")
    _copy_py_package(REPO_ROOT / "sql_engine", output_dir / "sql_engine")
    _copy_py_package(REPO_ROOT / "evals", output_dir / "evals")
    _copy_py_package(REPO_ROOT / "data_gen", output_dir / "data_gen")
    if (REPO_ROOT / "evals" / "baseline_metrics.json").exists():
        shutil.copy2(
            REPO_ROOT / "evals" / "baseline_metrics.json",
            output_dir / "evals" / "baseline_metrics.json",
        )

    # 2. Trained model checkpoints & benchmark JSONs
    models_dst = output_dir / "models"
    models_dst.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        src = REPO_ROOT / "models" / name
        if src.exists():
            shutil.copy2(src, models_dst / name)
    c5_src = REPO_ROOT / "models" / "cycle5"
    if c5_src.is_dir():
        c5_dst = models_dst / "cycle5"
        c5_dst.mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "tokenizer.json", "micro_sql_llm.npz", "cycle5_metrics.json"):
            src = c5_src / name
            if src.exists():
                shutil.copy2(src, c5_dst / name)

    # 3. Root Modelfile + deploy/ dialect Modelfiles & LM Studio preset
    cfg = MicroSQLConfig.load(REPO_ROOT / "models" / "config.json")
    write_ollama_modelfile(
        modelfile_path=output_dir / "Modelfile",
        gguf_rel_path="./models/micro_sql_llm.gguf",
        context_length=cfg.max_seq_len,
        default_task="generate",
        default_dialect="mssql",
    )
    deploy_dst = output_dir / "deploy"
    deploy_dst.mkdir(parents=True, exist_ok=True)
    for name in DEPLOY_FILES:
        shutil.copy2(REPO_ROOT / "deploy" / name, deploy_dst / name)
    space_src = REPO_ROOT / "deploy" / "hf_space"
    if space_src.is_dir():
        space_dst = deploy_dst / "hf_space"
        space_dst.mkdir(parents=True, exist_ok=True)
        for item in space_src.iterdir():
            if item.is_file() and item.suffix not in (".pyc", ".pyo"):
                shutil.copy2(item, space_dst / item.name)

    # 4. Dataset provenance, Phase 2 manifests & frozen held-out eval metadata
    hf_dst = output_dir / "data" / "hf_cache"
    hf_dst.mkdir(parents=True, exist_ok=True)
    for name in HF_METADATA_FILES:
        shutil.copy2(REPO_ROOT / "data" / "hf_cache" / name, hf_dst / name)
    if (REPO_ROOT / "data" / "MANIFEST.md").is_file():
        shutil.copy2(REPO_ROOT / "data" / "MANIFEST.md", output_dir / "data" / "MANIFEST.md")
    gen_dst = output_dir / "data" / "generated"
    gen_dst.mkdir(parents=True, exist_ok=True)
    for name in (
        "manifest.json",
        "real_manifest.json",
        "rft_manifest.json",
        "rft_manifest_v2.json",
        "cycle5_eval_comparison.json",
        "prompt11_constrained_eval.json",
        "prompt13_capacity_comparison.json",
    ):
        src_j = REPO_ROOT / "data" / "generated" / name
        if src_j.is_file():
            shutil.copy2(src_j, gen_dst / name)

    # 5. License, config & docs
    shutil.copy2(REPO_ROOT / "LICENSE", output_dir / "LICENSE")
    shutil.copy2(REPO_ROOT / "COMMERCIAL_LICENSE.md", output_dir / "COMMERCIAL_LICENSE.md")
    (output_dir / ".gitignore").write_text(STANDALONE_GITIGNORE, encoding="utf-8")
    (output_dir / "pyproject.toml").write_text(STANDALONE_PYPROJECT, encoding="utf-8")
    (output_dir / "requirements.txt").write_text(STANDALONE_REQUIREMENTS, encoding="utf-8")
    (output_dir / "requirements-train.txt").write_text(STANDALONE_REQUIREMENTS_TRAIN, encoding="utf-8")
    (output_dir / "pytest.ini").write_text(STANDALONE_PYTEST_INI, encoding="utf-8")
    (output_dir / "README.md").write_text(STANDALONE_README, encoding="utf-8")

    docs_dst = output_dir / "docs"
    docs_dst.mkdir(parents=True, exist_ok=True)
    training_report_standalone = (REPO_ROOT / "docs" / "TRAINING_LOG_REPORT.md").read_text(encoding="utf-8").replace(
        "[`docs/MODEL_USAGE_AND_LOCAL_DEPLOYMENT_GUIDE.md`](MODEL_USAGE_AND_LOCAL_DEPLOYMENT_GUIDE.md)",
        "[`docs/USAGE_AND_OLLAMA_LMSTUDIO_GUIDE.md`](USAGE_AND_OLLAMA_LMSTUDIO_GUIDE.md)",
    )
    (docs_dst / "TRAINING_LOG_REPORT.md").write_text(training_report_standalone, encoding="utf-8")
    (docs_dst / "USAGE_AND_OLLAMA_LMSTUDIO_GUIDE.md").write_text(STANDALONE_USAGE_GUIDE, encoding="utf-8")

    # 6. Standalone tests (zero imports from app/ or db_connectors/)
    tests_dst = output_dir / "tests"
    tests_dst.mkdir(parents=True, exist_ok=True)
    for test_name in (
        "test_micro_llm.py",
        "test_evaluate.py",
        "test_execution_eval.py",
        "test_validator_hardening.py",
        "test_context_pack.py",
        "test_repair_and_abstain.py",
        "test_dialect_packs.py",
        "test_evals_and_workflows.py",
        "test_data_gen.py",
        "test_real_ingest.py",
        "test_rft_and_cycle5.py",
        "test_constrained_decoding.py",
        "test_hard_mining.py",
        "test_capacity_experiment.py",
    ):
        src_test = REPO_ROOT / "tests" / test_name
        if src_test.exists():
            shutil.copy2(src_test, tests_dst / test_name)
    sql_engine_test_src = (REPO_ROOT / "tests" / "test_sql_engine.py").read_text(encoding="utf-8")
    standalone_db_helper = (
        '\n\ndef _standalone_demo_conn():\n'
        '    """In-memory SQLite fixture matching enterprise demo schema for standalone tests."""\n'
        '    import sqlite3\n'
        '\n'
        '    conn = sqlite3.connect(":memory:")\n'
        '    conn.execute("CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, status TEXT)")\n'
        '    conn.execute(\n'
        '        "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, "\n'
        '        "order_date TEXT, status TEXT, total_amount REAL, region TEXT)"\n'
        '    )\n'
        '    customers = [(i, "INACTIVE" if i == 11 else "ACTIVE") for i in range(1, 1005)]\n'
        '    orders = [\n'
        '        (\n'
        '            i,\n'
        '            ((i - 1) % 1004) + 1,\n'
        '            "2025-01-17" if i == 1007 else ("2025-06-15" if i % 2 == 0 else "2024-06-15"),\n'
        '            "COMPLETED" if i % 3 != 0 else "PENDING",\n'
        '            float(100 + (i % 500)),\n'
        '            "NA" if i % 2 == 0 else "EMEA",\n'
        '        )\n'
        '        for i in range(1, 6001)\n'
        '    ]\n'
        '    conn.executemany("INSERT INTO customers VALUES (?, ?)", customers)\n'
        '    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", orders)\n'
        '    return conn\n'
    )
    sql_engine_test_src = sql_engine_test_src.replace(
        "    import sqlite3\n    from db_connectors.sandbox import ensure_demo_database\n\n    conn = sqlite3.connect(str(ensure_demo_database()))",
        "    conn = _standalone_demo_conn()",
    ).replace(
        "    import sqlite3\n    from db_connectors.sandbox import ensure_demo_database\n",
        "",
    ).replace(
        "    conn = sqlite3.connect(str(ensure_demo_database()))",
        "    conn = _standalone_demo_conn()",
    )
    (tests_dst / "test_sql_engine.py").write_text(
        sql_engine_test_src + standalone_db_helper, encoding="utf-8"
    )
    (tests_dst / "test_standalone_portability.py").write_text(STANDALONE_PORTABILITY_TEST, encoding="utf-8")

    print(f"Exported standalone MicroSQL-LLM sub-project to: {output_dir.resolve()}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export standalone MicroSQL-LLM repository package.")
    parser.add_argument("--output-dir", default="MicroSQL-LLM", help="Target output directory")
    args = parser.parse_args()
    export_subproject(Path(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
