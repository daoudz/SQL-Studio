"""Bundle, verify, and publish MicroSQL-LM-4.0M-INT8-v2 to Hugging Face Hub.

Assembles a root-layout Hugging Face model repository compatible with:
- Hugging Face GGUF viewer & model card metadata
- Direct Ollama-on-Hub usage (``ollama run hf.co/daoud88/MicroSQL-LLM``)
- Local Ollama Modelfiles (default + Oracle / Teradata / MSSQL / MySQL)
- LM Studio direct Hub download or local GGUF import + preset JSON
- Pure-NumPy Python SDK (``MicroSQLClient.from_hub("daoud88/MicroSQL-LLM")``)
- Standalone OpenAI-compatible ``/v1`` HTTP server

Usage:
    # Build & verify staging folder without uploading
    python scripts/publish_to_huggingface.py --prepare-only

    # Rename legacy slug and upload using an authenticated Hugging Face write token
    py -3.12 scripts/publish_to_huggingface.py --repo-id daoud88/MicroSQL-LLM --rename-from daoud88/MicroSQl-LLM
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from micro_llm.config import MicroSQLConfig  # noqa: E402
from micro_llm.export_gguf import verify_gguf, write_ollama_modelfile  # noqa: E402
from micro_llm.sdk import MicroSQLClient  # noqa: E402

DEFAULT_REPO_ID = "daoud88/MicroSQL-LLM"
DEFAULT_HUB_URL = f"https://huggingface.co/{DEFAULT_REPO_ID}"
DEFAULT_SPACE_REPO_ID = "daoud88/microsql-lm-demo"
DEFAULT_SPACE_URL = f"https://huggingface.co/spaces/{DEFAULT_SPACE_REPO_ID}"
DEFAULT_STAGING_DIR = REPO_ROOT / "dist" / "hf_hub_MicroSQL_LLM"

MODEL_ARTIFACTS = (
    "config.json",
    "tokenizer.json",
    "micro_sql_llm.npz",
    "micro_sql_llm.gguf",
    "training_metrics.json",
    "baseline_eval.json",
    "baseline_v1_4m_eval.json",
)

OLLAMA_TEMPLATE = (
    "<|task:generate|><|dialect:mssql|>"
    "{{- if .System }}<|schema|>{{ .System }}{{- end }}"
    "<|in|>{{ .Prompt }}<|out|>"
)

OLLAMA_PARAMS: dict[str, Any] = {
    "temperature": 0.0,
    "top_p": 0.9,
    "num_ctx": 256,
    "num_predict": 96,
    "stop": ["<|eos|>", "<|pad|>"],
}

HF_MODEL_CARD = """---
license: apache-2.0
library_name: gguf
pipeline_tag: text-generation
language:
  - en
datasets:
  - gretelai/synthetic_text_to_sql
  - b-mc2/sql-create-context
  - knowrohit07/know_sql
  - richardr1126/spider-context-instruct
  - richardr1126/spider-context-validation
  - xu3kev/BIRD-SQL-data-train
  - motherduckdb/duckdb-text2sql-25k
tags:
  - sql
  - text-to-sql
  - sql-optimizer
  - sql-transpiler
  - oracle
  - teradata
  - mssql
  - tsql
  - mysql
  - sqlite
  - gguf
  - ollama
  - lm-studio
  - micro-llm
  - int8
  - numpy
widget:
  - text: "<|task:generate|><|dialect:mssql|><|schema|>orders(order_id,customer_id,status,total_amount,order_date)<|in|>Top 5 completed orders by total amount, highest first<|out|>"
    example_title: "MSSQL: top 5 orders"
  - text: "<|task:generate|><|dialect:oracle|><|schema|>orders(order_id,status,order_date)<|in|>Count orders placed in December 2025<|out|>"
    example_title: "Oracle: date filter"
  - text: "<|task:generate|><|dialect:mysql|><|schema|>orders(order_id,status)<|in|>Number of orders per status<|out|>"
    example_title: "MySQL: group by"
model-index:
  - name: MicroSQL-LM-4.0M-INT8-v2
    results:
      - task:
          type: text-generation
          name: Multi-Dialect SQL Generation & Verification
        dataset:
          type: frozen_zero_leakage_sql_eval
          name: Frozen Zero-Leakage SQL Held-Out Benchmark (300 gen + 1500 cls/val)
        metrics:
          - type: perplexity
            name: Completion Perplexity
            value: 1.694
          - type: accuracy
            name: Completion Token Accuracy
            value: 0.8737
          - type: parses_and_matches_schema
            name: Parses & Matches Schema (not execution accuracy)
            value: 0.9133
          - type: basic_parses_and_matches_schema
            name: Basic Parses & Matches Schema (not execution accuracy)
            value: 0.949
          - type: accuracy
            name: Raw-SQL Dialect Accuracy (5-way classification, 1,500 held-out eval)
            value: 1.0
          - type: f1
            name: Raw-SQL Anti-Pattern Micro-F1 (10-label detection, 1,500 held-out eval)
            value: 1.0
          - type: accuracy
            name: SQL Validity Accuracy
            value: 0.995
          - type: f1
            name: SQL Validity Macro-F1
            value: 0.995
      - task:
          type: text-generation
          name: SQL Execution Accuracy (SQLite, Pure Neural)
        dataset:
          type: birdsql/bird_mini_dev
          name: BIRD Mini-Dev SQLite (N=500 after dedupe, 0 dropped)
        metrics:
          - type: valid_execution_rate
            name: Valid-Execution Rate
            value: 0.098
          - type: execution_match
            name: Execution Match
            value: 0.0
      - task:
          type: text-generation
          name: SQL Execution Accuracy (SQLite, Pure Neural)
        dataset:
          type: kaggledbqa
          name: KaggleDBQA Test (N=185 after dedupe, 0 dropped, unseen source)
        metrics:
          - type: valid_execution_rate
            name: Valid-Execution Rate
            value: 0.1351
          - type: execution_match
            name: Execution Match
            value: 0.0
---

# MicroSQL-LLM (`MicroSQL-LM-4.0M-INT8-v2`)

**Ultra-compact 4.0M-parameter multi-dialect SQL language model trained from scratch** for **Oracle**, **Teradata**, **Microsoft SQL Server (MSSQL / T-SQL)**, **MySQL**, and **SQLite** — ready to run locally in **Ollama**, **LM Studio**, **pure NumPy (zero PyTorch)**, or as an **OpenAI-compatible `/v1` HTTP server**.

> **Naming:** The repository is **`MicroSQL-LLM`** ([`daoud88/MicroSQL-LLM`](https://huggingface.co/daoud88/MicroSQL-LLM) on Hugging Face Hub, [`daoudz/MicroSQL-LLM`](https://github.com/daoudz/MicroSQL-LLM) on GitHub) and the checkpoint is **`MicroSQL-LM`** (`MicroSQL-LM-4.0M-INT8-v2`, kept unchanged to match the GGUF metadata and citation).

- **Hugging Face Hub Repository:** [huggingface.co/daoud88/MicroSQL-LLM](https://huggingface.co/daoud88/MicroSQL-LLM)
- **Interactive Demo Space:** [huggingface.co/spaces/daoud88/microsql-lm-demo](https://huggingface.co/spaces/daoud88/microsql-lm-demo) *(In-Browser Pyodide Pure-NumPy Static Space — zero install)*
- **Companion IDE Repository:** [github.com/daoudz/SQL-Studio](https://github.com/daoudz/SQL-Studio)
- **Standalone Model Source Repository:** [github.com/daoudz/MicroSQL-LLM](https://github.com/daoudz/MicroSQL-LLM)
- **License:** **Apache-2.0** (code & model weights — [`LICENSE`](LICENSE) | [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md))

---

## Model Overview & Architecture

| Property | Value |
| :--- | :--- |
| **Model Name** | `MicroSQL-LM-4.0M-INT8-v2` |
| **Architecture** | 6-layer Llama-style decoder-only Transformer (`RMSNorm` + `RoPE` + GQA `8Q/2KV` + `SwiGLU` + tied embeddings) |
| **Parameters** | `4,005,136` (`4.01M`) |
| **Hidden / FFN / Vocab / Context** | `d_model=256`, `d_ff=512`, `vocab_size=2,560` (SQL trie tokenizer), `max_seq_len=256` |
| **Multi-Task Heads** *(NPZ/PyTorch runtime)* | `dialect_head` (5 dialects), `issue_head` (10 anti-pattern rules), `validity_head` (binary SQL validity) |
| **INT8 Weights (`.npz`)** | `3,782,960 B` (`3.61 MB`, `4.23x` vs FP32, cosine similarity `0.99988`, top-1 match `true`) |
| **GGUF v3 Weights (`Q8_0`)** | `4,318,688 B` (`4.12 MB`, `56` tensors, SHA-256 `dcd727a6cd365b3f8062fc5a3cd494fb6bd9743dddefb54aff3b6933f5fcad9a`) |
| **Pure-NumPy CPU Latency** | `8.06 ms` analyze / `162.60 ms` generate |

### Trained from Scratch

`MicroSQL-LM-4.0M-INT8-v2` was **trained from scratch** — there is **no base model** and **no fine-tuned checkpoint** behind it. All `4,005,136` parameters, the custom `2,560`-token SQL longest-match trie tokenizer, and all three auxiliary heads (`dialect_head`, `issue_head`, `validity_head`) were randomly initialized and trained end-to-end on the public SQL corpora listed below (Cycle 1 trained the intermediate `v1` checkpoint from random initialization, and Cycles 2–4 continued training that same from-scratch checkpoint into `v2`).

### Intended Use

- Offline SQL drafting, explanation, review, and dialect translation inside an IDE, CLI, or embedded tool.
- Air-gapped and CPU-only environments (pure NumPy with zero PyTorch, or local GGUF via Ollama / LM Studio).
- A drafting aid whose output is validated (against live schema metadata, an AST validator, and read-only guardrails) before it runs.

### Out of Scope

- **No execution guarantees** — do not execute generated SQL without validation; see the SQLite execution accuracy benchmarks below.
- **Prompts or schemas exceeding the `256`-token context window** (`max_seq_len=256`) — prompt, compact schema hint, and generated SQL must all fit within `256` tokens.
- **Complex multi-table joins** — scoped to single- and few-table queries only; wide or heavily joined schemas must be pruned and exceed what a `4.0M` model can reliably track.
- **No DDL / DCL** (`CREATE`, `ALTER`, `DROP`, `GRANT`, `REVOKE`, etc.) — generative training targets read-only `SELECT` / analytics queries.
- **English only** — natural-language prompts are trained in English.
- **Not a substitute for a full-size model** on complex enterprise schemas or high-stakes multi-table analytics.

### Training Hardware & Wall-Clock Time

- **Hardware:** `AMD Ryzen 7 5800H CPU (CPU-only PyTorch, ~29 GB RAM)`
- **Wall-Clock Time:** `5,584.45s (~93.1 min)` across **4 cycles / 14 epochs** (`1,987.42s` Cycle 1 + `3,597.03s` Cycles 2–4, including validation and final INT8 export/benchmarking).

---

## Repository File Manifest

| File / Folder | Purpose |
| :--- | :--- |
| `micro_sql_llm.gguf` | Verified `Q8_0` GGUF v3 binary (`4.12 MB`) for **Ollama** and **LM Studio** |
| `micro_sql_llm.npz` | Per-channel INT8 weights (`3.61 MB`) for pure-NumPy runtime (includes auxiliary heads) |
| `config.json`, `tokenizer.json` | Model architecture config & SQL-specialized longest-match trie tokenizer |
| `template`, `params` | Official Hugging Face Ollama-on-Hub chat template & default inference parameters |
| `Modelfile`, `deploy/Modelfile.*` | Local Ollama Modelfiles (default `mssql` + `oracle`, `teradata`, `mssql`, `mysql`) |
| `deploy/lmstudio-preset.json` | Recommended LM Studio context, sampling, stop-token & prompt template preset |
| `micro_llm/`, `sql_engine/` | Standalone Python SDK (`MicroSQLClient`), Context Pack v1, deterministic repair loop & abstain gate, offline workflows (`PR review`, `Oracle<->Teradata migration`, `EXPLAIN` explainer), torch-free held-out evaluator (`micro_llm.evaluate`), OpenAI `/v1` server, GGUF exporter, hardened validator, Oracle & Teradata packs & AST engine |
| `evals/` | `51`-case multi-dialect team golden-query harness, deterministic 8-table SQLite fixture DB, baseline metrics & CI regression gate |
| `training_metrics.json`, `baseline_*.json`, `dataset_manifest.json`, `frozen_eval.json` | Verified 3-stage benchmarks, 7-repo SHA-256 zero-leakage dataset provenance & frozen held-out eval set (`300` gen + `1,500` cls/val) |
| `docs/TRAINING_LOG_REPORT.md` | Complete Cycle 1–4 / Epoch 1–14 training log & qualitative SQL probes |
| `docs/USAGE_AND_DEPLOYMENT_GUIDE.md` | Full deployment guide for Hugging Face, Ollama, LM Studio, Python, Node.js, LangChain & LlamaIndex |
| `LICENSE`, `COMMERCIAL_LICENSE.md` | Apache License 2.0 (code & weights) and enterprise support contact |

---

## Quick Start 1 — Ollama

### Direct from Hugging Face Hub
```bash
ollama run hf.co/daoud88/MicroSQL-LLM "top 5 completed orders in 2025"
```

### Local Modelfiles (Dialect-Pinned)
After cloning or downloading this repository:
```bash
ollama create microsql-lm       -f Modelfile
ollama create microsql-oracle   -f deploy/Modelfile.oracle
ollama create microsql-teradata -f deploy/Modelfile.teradata
ollama create microsql-mssql    -f deploy/Modelfile.mssql
ollama create microsql-mysql    -f deploy/Modelfile.mysql

ollama run microsql-oracle "top 5 completed orders in 2025"
```

### Raw Control-Token HTTP API (Schema + All Tasks)
```bash
curl http://127.0.0.1:11434/api/generate -d '{
  "model": "hf.co/daoud88/MicroSQL-LLM",
  "raw": true,
  "stream": false,
  "prompt": "<|task:generate|><|dialect:oracle|><|schema|>orders(order_id,customer_id,status,total_amount,order_date)<|in|>List top 5 orders by total_amount descending<|out|>",
  "options": {"temperature": 0.0, "num_predict": 96, "num_ctx": 256, "stop": ["<|eos|>", "<|pad|>"]}
}'
```

Verified live on **Ollama 0.23.0**: `0.32s` CPU load, `4.06 MiB` model buffer, **4/4 exact character-for-character output match** vs. native NumPy across Oracle, Teradata, MSSQL, and MySQL.

---

## Quick Start 2 — LM Studio

1. Open **LM Studio** -> **Discover / Search** -> search `daoud88/MicroSQL-LLM` and download `micro_sql_llm.gguf` (or download it manually and place it in `~/.lmstudio/models/local/microsql-lm/micro_sql_llm.gguf`).
2. Configure inference settings per [`deploy/lmstudio-preset.json`](deploy/lmstudio-preset.json):
   - **Context Length (`n_ctx`):** `256`
   - **Temperature:** `0.0` | **Top P:** `0.9` | **Max Tokens:** `96`
   - **Stop Strings:** `<|eos|>`, `<|pad|>`
3. Set the custom prompt template:
   - **System Prefix / Suffix:** `<|schema|>` / *(empty)*
   - **User Prefix / Suffix:** `<|task:generate|><|dialect:mssql|><|in|>` / `<|out|>` *(swap `mssql` for `oracle`, `teradata`, `mysql`, or `sqlite`)*

---

## Quick Start 3 — Python (`huggingface_hub` + Pure NumPy, Zero PyTorch)

```bash
pip install numpy huggingface_hub
```

```python
from huggingface_hub import snapshot_download
import sys

# Download weights + lightweight Python runtime (zero PyTorch, zero FastAPI)
repo_path = snapshot_download(
    repo_id="daoud88/MicroSQL-LLM",
    allow_patterns=["config.json", "tokenizer.json", "micro_sql_llm.npz", "training_metrics.json", "micro_llm/*", "sql_engine/*"],
)
sys.path.insert(0, repo_path)

from micro_llm.sdk import MicroSQLClient

# mode="hybrid" adds deterministic AST validation & grounding; mode="neural" uses numpy only.
client = MicroSQLClient.from_hub("daoud88/MicroSQL-LLM", mode="hybrid")
res = client.generate(
    prompt="Show top 5 completed orders by total_amount descending",
    dialect="oracle",
    schema_tables={"orders": ["order_id", "customer_id", "status", "total_amount", "order_date"]},
)
print(res["sql"])
```

CLI (from a cloned repo or after adding `repo_path` to `PYTHONPATH`):
```bash
python -m micro_llm.sdk --hub daoud88/MicroSQL-LLM generate \\
  --dialect oracle \\
  --schema "orders(order_id,status,total_amount)" \\
  --prompt "Show top 5 completed orders by total_amount descending"
```

---

## Quick Start 4 — OpenAI-Compatible `/v1` Server

For full hybrid neuro-symbolic SQL intelligence (including `dialect_head`, `issue_head`, `validity_head`, and AST validation) from Node.js/TypeScript, OpenAI SDKs, LangChain, LlamaIndex, Continue, or Open WebUI:

```bash
pip install -r requirements.txt
python -m micro_llm.openai_server --model-dir . --host 127.0.0.1 --port 8080
```

Aliases served at `GET /v1/models` and `POST /v1/chat/completions` (JSON + SSE streaming): `microsql-lm`, `microsql-oracle`, `microsql-teradata`, `microsql-mssql`, `microsql-mysql`, `microsql-sqlite`, and `microsql-lm-neural`.

---

## Control-Token Prompt Format

```text
<|task:TASK|><|dialect:DIALECT|>[<|schema|>table(col1,col2,...)]<|in|>INPUT<|out|>
```

| Field | Values |
| :--- | :--- |
| `TASK` | `generate`, `understand`, `review`, `optimize`, `translate`, `validate` |
| `DIALECT` | `oracle`, `teradata`, `mssql`, `mysql`, `sqlite` |
| `schema` *(optional)* | `orders(order_id,status,total_amount);customers(customer_id,region)` |
| Stop Tokens | `<|eos|>`, `<|pad|>` |

---

## Benchmark Progression (Zero-Leakage Frozen Held-Out Eval)

### Generation Diagnostics (`300` Held-Out Prompts)

| Stage / Model | Params | INT8 `.npz` | Gen Loss | Gen PPL | Token Acc | Parses & Matches Schema (not execution accuracy) | Basic Parses & Matches Schema (not execution accuracy) | CPU Analyze / Gen |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MicroSQL-LM-0.87M-INT8` | 871,439 | 0.81 MB | 12.4671 | 259,657.898 | 6.03% | 0.00% | 0.00% | 4.39 / 27.68 ms |
| `MicroSQL-LM-4.0M-INT8` (v1) | 4,005,136 | 3.61 MB | 0.6996 | 2.013 | 84.24% | 90.00% | 95.41% | 7.91 / 166.07 ms |
| **`MicroSQL-LM-4.0M-INT8-v2` (Final)** | **4,005,136** | **3.61 MB** | **0.5274** | **1.694** | **87.37%** | **91.33%** | **94.90%** | **8.06 / 162.60 ms** |

*Checkpoint release note: `MicroSQL-LM-4.0M-INT8` (`v1`) was an intermediate checkpoint that was never released; its metrics are kept in [`training_metrics.json`](training_metrics.json) and [`baseline_v1_4m_eval.json`](baseline_v1_4m_eval.json).*

*Definition: **Parses & Matches Schema (not execution accuracy)** checks only whether the output parses, passes the schema validator, and names a table that exists in the provided schema — not semantic correctness or execution equivalence. **Basic Parses & Matches Schema (not execution accuracy)** uses the same check restricted to `complexity == "basic"` (`basic SQL`).*

### Auxiliary Classification & Validation Heads (`1,500` Held-Out Samples)

The two `100.00%` scores below are **5-way dialect classification** and **10-label anti-pattern detection** over the `1,500`-sample held-out classification/validation set (`500` raw-SQL dialect/anti-pattern samples + `1,000` validity samples) — keyword-separable classification tasks, not SQL generation quality (even the `0.87M` baseline scores `100.00%` on both while scoring `0.00%` on generation):

| Model / Baseline | Raw-SQL Dialect Acc (5-way) | Raw-SQL Anti-Pattern Micro-F1 (10 labels) | SQL Validity Acc / Macro-F1 (binary) |
| :--- | ---: | ---: | ---: |
| *Majority-Class Baseline (Floor)* | *20.00%* | *0.00% F1* *(91.80% neg-class label acc)* | *50.00% / 33.33%* |
| `MicroSQL-LM-0.87M-INT8` | 100.00% | 100.00% | N/A |
| `MicroSQL-LM-4.0M-INT8` (v1) | 100.00% | 100.00% | 98.70% / 98.70% |
| **`MicroSQL-LM-4.0M-INT8-v2` (Final)** | **100.00%** | **100.00%** | **99.50% / 99.50%** |

### Execution Accuracy (SQLite, Deduplicated vs. Training Manifest)

Evaluated in pure-neural mode (`MicroSQLInferenceEngine`, greedy `temperature=0.0`, `max_new_tokens=96`) using `micro_llm/execution_eval.py`. Both sets were deduplicated against `dataset_manifest.json` by normalized SQL hash and question hash (`0` rows dropped on both). **Spider 1.0 dev is intentionally excluded** because `dataset_manifest.json` lists `richardr1126/spider-context-validation` (`1,034` rows = Spider 1.0 dev reformatted), making Spider dev contaminated training data.

| Dataset | Dropped vs. Manifest | N (after dedupe) | Valid-Execution Rate | Execution Match |
| :--- | ---: | ---: | ---: | ---: |
| `birdsql/bird_mini_dev` *(BIRD dev, disjoint from BIRD train)* | 0 | 500 | **9.80%** (`49/500`) | **0.00%** (`0/500`) |
| `KaggleDBQA` *(unseen source — zero-shot generalization)* | 0 | 185 | **13.51%** (`25/185`) | **0.00%** (`0/185`) |

> Both benchmarks sit deliberately outside this model's stated scope: long multi-table questions and schemas far beyond the 256-token window, which the Out of Scope section above rules out. They are published to keep this page honest about what a 4M-parameter model can and cannot do, not as a production accuracy claim. The in-scope numbers are the held-out generation results above.

*Scope note: This table covers pure-neural mode only; hybrid mode (neural plus AST grounding) is not measured by it.*

*Definitions: **Valid-execution rate** — generated SQL ran without error against the shipped SQLite file. **Execution match** — predicted and gold result sets are equal as multisets, compared order-sensitively only when the gold query has a top-level `ORDER BY`.*

```bash
# Hydrate local training splits/raw cache first for full manifest deduplication (optional: install pyarrow for .parquet raw files)
python -m micro_llm.public_datasets --cache-dir data/hf_cache
python -m micro_llm.execution_eval --dataset birdsql/bird_mini_dev --model-dir . --manifest data/hf_cache/dataset_manifest.json --limit 500
python -m micro_llm.execution_eval --dataset kaggledbqa --model-dir . --manifest data/hf_cache/dataset_manifest.json
```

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

*Definitions & scope note: **Execution Match** measures exact multiset result equality (order-sensitive when gold has a top-level `ORDER BY`) on self-authored, in-scope enterprise fixture queries in **hybrid mode** — it is a regression gate and is **not** comparable to open-domain pure-neural BIRD/KaggleDBQA execution accuracy (reported separately above at `0.00%`). **Abstain Precision** is the fraction of abstained requests that belonged to the unanswerable/ambiguous calibration set (`expect_abstain=True`). **CI Regression Gate** (`evals/baseline_metrics.json`) blocks merges if execution match drops >1.0 percentage point or any Prompt-0 regression returns (`6/6` Prompt-0 checks passing).*

```bash
python -m evals.runner --mode hybrid --ci-gate
```

### Reproduce These Numbers

The frozen held-out benchmark ([`frozen_eval.json`](frozen_eval.json)) and dataset provenance manifest ([`dataset_manifest.json`](dataset_manifest.json)) are published in this repository alongside a torch-free pure-NumPy evaluator (`micro_llm/evaluate.py` — requires only `numpy` and `huggingface_hub`, zero PyTorch and zero FastAPI).

**From this Hugging Face Hub repository (root layout):**
```bash
python -m venv /tmp/v && source /tmp/v/bin/activate
pip install numpy huggingface_hub
REPO_DIR=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('daoud88/MicroSQL-LLM'))")
cd "$REPO_DIR"
python -m micro_llm.evaluate --bench frozen_eval.json --model-dir .
```

**From a GitHub clone (`daoudz/MicroSQL-LLM` or `daoudz/SQL-Studio`):**
```bash
python -m venv /tmp/v && source /tmp/v/bin/activate
pip install numpy huggingface_hub
python -m micro_llm.evaluate --bench data/hf_cache/frozen_eval.json --model-dir models
```
*(Pass `--limit N`, e.g. `--limit 20`, for a fast smoke check across both splits.)*

**Expected output** *(identical JSON keys and deterministic metric values to `training_metrics.json["heldout_benchmark"]`; only CPU latency fields vary by machine)*:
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

### Training Datasets & Zero-Leakage Audit
Trained across **4 cycles / 14 cumulative epochs** (`115,000` cumulative samples) on 7 public Hugging Face datasets (`276,346` raw -> `180,233` unique AST-validated rows: `train=148,767`, `val=13,224`, `heldout_test=18,242`; `sql_hash_overlap=0`, `schema_fingerprint_overlap=0`):
- `gretelai/synthetic_text_to_sql` (`100,000` train + `5,851` test)
- `b-mc2/sql-create-context` (`78,577` rows)
- `knowrohit07/know_sql` (`49,456` rows, deduplicated against `b-mc2`)
- `richardr1126/spider-context-instruct` (`7,000` rows)
- `richardr1126/spider-context-validation` (`1,034` rows)
- `xu3kev/BIRD-SQL-data-train` (`9,428` rows)
- `motherduckdb/duckdb-text2sql-25k` (`25,000` rows)

Full epoch logs and SHA-256 checksums: [`docs/TRAINING_LOG_REPORT.md`](docs/TRAINING_LOG_REPORT.md) and [`dataset_manifest.json`](dataset_manifest.json).

---

## Technical Notes & Limitations

1. **RoPE Permutation (`llama.cpp` / Ollama / LM Studio):** Native weights use half-split (NeoX) RoPE; `micro_sql_llm.gguf` permutes `attn_q.weight` and `attn_k.weight` rows to interleaved RoPE (`microsql.rope_permuted_for_llama_cpp = true`), matching native attention logits to `< 1e-5`.
2. **Tokenizer Mapping:** Native `MicroSQLTokenizer` is a greedy longest-match trie. In GGUF it is encoded as `tokenizer.ggml.model = "t5"` (`UGM`) with `add_space_prefix = false` and spaces mapped to `▁` (`U+2581`). On rare ambiguous overlapping substrings or literal `▁` characters, Viterbi segmentation may differ slightly from greedy trie matching.
3. **Auxiliary Heads Omitted in Raw GGUF:** Standard `llama.cpp` / Ollama / LM Studio runs the causal LM backbone only (`microsql.auxiliary_heads_omitted = true`). Use `MicroSQLClient` (`mode="hybrid"`) or `python -m micro_llm.openai_server` for `dialect_head`, `issue_head`, `validity_head`, and deterministic AST grounding.
4. **Context & Safety:** Context window is `256` tokens. Always validate generated SQL against live schema metadata and run against read-only database roles / enterprise guardrails in production.

---

## License — Apache-2.0

Copyright 2026 **daoudz** ([https://github.com/daoudz](https://github.com/daoudz)).

Licensed under the **Apache License, Version 2.0** for both source code and trained `MicroSQL-LM` model weights (`.npz`, `.gguf`). Commercial, proprietary, SaaS, academic, and open-source use are permitted under the terms of [`LICENSE`](LICENSE). For optional custom dialect fine-tuning or enterprise support, see [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).

## Citation

```bibtex
@misc{daoudz2026microsqllm,
  title  = {MicroSQL-LM-4.0M-INT8-v2: Ultra-Compact Multi-Dialect SQL Language Model},
  author = {daoudz},
  year   = {2026},
  url    = {https://huggingface.co/daoud88/MicroSQL-LLM},
  note   = {Companion IDE: https://github.com/daoudz/SQL-Studio}
}
```
"""

HF_USAGE_GUIDE = """# MicroSQL-LLM Hugging Face, Ollama, LM Studio & SDK Deployment Guide

This guide covers deploying **`daoud88/MicroSQL-LLM`** (`MicroSQL-LM-4.0M-INT8-v2`, `4,005,136` params, `3.61 MB` INT8 `.npz`, `4.12 MB` `Q8_0` GGUF v3) from Hugging Face Hub across **Ollama**, **LM Studio**, **Python**, **Node.js / TypeScript**, **LangChain**, **LlamaIndex**, and **cURL**, or trying it live in the **[MicroSQL-LM Demo Space](https://huggingface.co/spaces/daoud88/microsql-lm-demo)** (In-Browser Pyodide Pure-NumPy Static Space — zero install).

---

## 1. Ollama

### Direct from Hugging Face Hub (Zero Setup)
```bash
ollama run hf.co/daoud88/MicroSQL-LLM "top 5 completed orders in 2025"
```
This automatically uses the repository's `micro_sql_llm.gguf`, `template`, and `params` files.

### Local Modelfiles (Default + Dialect-Pinned)
```bash
# Default MSSQL Modelfile (references ./micro_sql_llm.gguf)
ollama create microsql-lm       -f Modelfile
ollama create microsql-oracle   -f deploy/Modelfile.oracle
ollama create microsql-teradata -f deploy/Modelfile.teradata
ollama create microsql-mssql    -f deploy/Modelfile.mssql
ollama create microsql-mysql    -f deploy/Modelfile.mysql

ollama run microsql-oracle   "top 5 completed orders in 2025"
ollama run microsql-teradata "top 5 completed orders in 2025"
ollama run microsql-mysql    "top 5 completed orders in 2025"
```

### Schema Context & Multi-Task Calls via `/api/generate` (`raw: true`)
```bash
curl http://127.0.0.1:11434/api/generate -d '{
  "model": "hf.co/daoud88/MicroSQL-LLM",
  "raw": true,
  "stream": false,
  "prompt": "<|task:generate|><|dialect:oracle|><|schema|>orders(order_id,customer_id,status,total_amount,order_date)<|in|>List top 5 orders by total_amount descending<|out|>",
  "options": {"temperature": 0.0, "num_predict": 96, "num_ctx": 256, "stop": ["<|eos|>", "<|pad|>"]}
}'
```

---

## 2. LM Studio

### Option A: Download from Hugging Face Inside LM Studio
1. Open **LM Studio** -> **Discover**.
2. Search for `daoud88/MicroSQL-LLM` and download `micro_sql_llm.gguf`.
3. Apply the preset values from [`deploy/lmstudio-preset.json`](../deploy/lmstudio-preset.json):
   - Context Length (`n_ctx`): `256`
   - Temperature: `0.0`, Top P: `0.9`, Max Tokens: `96`
   - Stop Strings: `<|eos|>`, `<|pad|>`
4. Configure the Custom Prompt Template:
   - System Prefix / Suffix: `<|schema|>` / *(empty)*
   - User Prefix / Suffix: `<|task:generate|><|dialect:mssql|><|in|>` / `<|out|>`

### Option B: Manual Local GGUF Copy
- **Windows (PowerShell):**
  ```powershell
  $dest = "$env:USERPROFILE\\.lmstudio\\models\\local\\microsql-lm"
  New-Item -ItemType Directory -Force -Path $dest | Out-Null
  Copy-Item "micro_sql_llm.gguf" "$dest\\micro_sql_llm.gguf"
  ```
- **macOS / Linux:**
  ```bash
  mkdir -p ~/.lmstudio/models/local/microsql-lm
  cp micro_sql_llm.gguf ~/.lmstudio/models/local/microsql-lm/micro_sql_llm.gguf
  ```

---

## 3. Python (`huggingface_hub` + Pure NumPy, Zero PyTorch)

### Load via `MicroSQLClient.from_hub`
```python
from micro_llm.sdk import MicroSQLClient

# hybrid = neural + AST grounding/rewrites; neural = pure numpy Transformer only
client = MicroSQLClient.from_hub("daoud88/MicroSQL-LLM", mode="hybrid")

schema = {"orders": ["order_id", "customer_id", "status", "total_amount", "order_date"]}
gen = client.generate("Show top 5 completed orders by total_amount descending", dialect="oracle", schema_tables=schema)
print(gen["sql"])

rev = client.review("SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC", dialect="oracle", schema_tables=schema)
print(rev["neural_flagged_risks"], rev["neural_validity_score"])
```

### Download Directly with `hf_hub_download`
```python
from pathlib import Path
from huggingface_hub import hf_hub_download
from micro_llm.inference import MicroSQLInferenceEngine

for fname in ("config.json", "tokenizer.json", "micro_sql_llm.npz", "training_metrics.json"):
    local_file = hf_hub_download(repo_id="daoud88/MicroSQL-LLM", filename=fname)

engine = MicroSQLInferenceEngine.load(Path(local_file).parent)
prompt = engine.tokenizer.format_prompt(
    task="generate",
    dialect="teradata",
    user_input="Show top 10 accounts by balance descending",
    schema_hint="accounts(account_id,customer_id,balance,region)",
)
print(engine.generate(prompt, max_new_tokens=96, temperature=0.0)["text"])
```

---

## 4. OpenAI-Compatible `/v1` HTTP Server

Run locally from the downloaded repository root (`--model-dir .`):
```bash
pip install -r requirements.txt
python -m micro_llm.openai_server --model-dir . --host 127.0.0.1 --port 8080
```

Works with cURL, Node.js/TypeScript `openai` SDK, Python `openai` SDK, LangChain (`ChatOpenAI`), LlamaIndex (`OpenAILike`), Open WebUI, and Continue using:
- **Base URL:** `http://127.0.0.1:8080/v1`
- **API Key:** `microsql-local`
- **Models:** `microsql-lm`, `microsql-oracle`, `microsql-teradata`, `microsql-mssql`, `microsql-mysql`, `microsql-sqlite`, `microsql-lm-neural`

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

---

## 5. Architecture & Compatibility Caveats

- **RoPE Layout:** Native weights use half-split (NeoX) RoPE; `micro_sql_llm.gguf` permutes `attn_q.weight` and `attn_k.weight` rows to interleaved RoPE for `llama.cpp` / Ollama / LM Studio.
- **Tokenizer:** Longest-match trie mapped to GGUF `t5` (UGM) with `add_space_prefix = false` and space marker `▁` (`\\u2581`).
- **Auxiliary Heads:** `dialect_head`, `issue_head`, and `validity_head` are only present in `micro_sql_llm.npz` (pure-NumPy SDK and `/v1` server), not in raw GGUF runtimes.
"""


def _copy_py_package(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.is_file() and item.suffix == ".py":
            shutil.copy2(item, dst / item.name)


def prepare_hf_bundle(staging_dir: Path) -> None:
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    # 1. Root model artifacts & frozen eval/manifest metadata
    for name in MODEL_ARTIFACTS:
        shutil.copy2(REPO_ROOT / "models" / name, staging_dir / name)
    shutil.copy2(REPO_ROOT / "data" / "hf_cache" / "dataset_manifest.json", staging_dir / "dataset_manifest.json")
    shutil.copy2(REPO_ROOT / "data" / "hf_cache" / "frozen_eval.json", staging_dir / "frozen_eval.json")
    shutil.copy2(
        REPO_ROOT / "data" / "hf_cache" / "train_hash_index.jsonl.gz",
        staging_dir / "train_hash_index.jsonl.gz",
    )

    # 2. Ollama-on-Hub metadata files (template + params)
    (staging_dir / "template").write_text(OLLAMA_TEMPLATE, encoding="utf-8")
    (staging_dir / "params").write_text(json.dumps(OLLAMA_PARAMS, indent=2) + "\n", encoding="utf-8")

    # 3. Root Modelfile + deploy/ dialect Modelfiles & LM Studio preset
    cfg = MicroSQLConfig.load(REPO_ROOT / "models" / "config.json")
    write_ollama_modelfile(
        modelfile_path=staging_dir / "Modelfile",
        gguf_rel_path="./micro_sql_llm.gguf",
        context_length=cfg.max_seq_len,
        default_task="generate",
        default_dialect="mssql",
    )
    deploy_dst = staging_dir / "deploy"
    deploy_dst.mkdir(parents=True, exist_ok=True)
    write_ollama_modelfile(
        modelfile_path=deploy_dst / "Modelfile",
        gguf_rel_path="../micro_sql_llm.gguf",
        context_length=cfg.max_seq_len,
        default_task="generate",
        default_dialect="mssql",
    )
    for dialect in ("oracle", "teradata", "mssql", "mysql"):
        write_ollama_modelfile(
            modelfile_path=deploy_dst / f"Modelfile.{dialect}",
            gguf_rel_path="../micro_sql_llm.gguf",
            context_length=cfg.max_seq_len,
            default_task="generate",
            default_dialect=dialect,
        )
    shutil.copy2(REPO_ROOT / "deploy" / "lmstudio-preset.json", deploy_dst / "lmstudio-preset.json")

    # 4. Embedded pure-NumPy runtime, SQL engine & team eval harness
    _copy_py_package(REPO_ROOT / "micro_llm", staging_dir / "micro_llm")
    _copy_py_package(REPO_ROOT / "sql_engine", staging_dir / "sql_engine")
    _copy_py_package(REPO_ROOT / "evals", staging_dir / "evals")
    shutil.copy2(REPO_ROOT / "evals" / "baseline_metrics.json", staging_dir / "evals" / "baseline_metrics.json")

    # 5. License, packaging & documentation
    shutil.copy2(REPO_ROOT / "LICENSE", staging_dir / "LICENSE")
    shutil.copy2(REPO_ROOT / "COMMERCIAL_LICENSE.md", staging_dir / "COMMERCIAL_LICENSE.md")
    shutil.copy2(REPO_ROOT / "requirements-train.txt", staging_dir / "requirements-train.txt")
    (staging_dir / "requirements.txt").write_text(
        "numpy>=1.26.0\nhuggingface_hub>=0.24.0\nfastapi>=0.115.0\nuvicorn>=0.32.0\npydantic>=2.10.0\n",
        encoding="utf-8",
    )
    (staging_dir / "pyproject.toml").write_text(
        (REPO_ROOT / "MicroSQL-LLM" / "pyproject.toml").read_text(encoding="utf-8")
        if (REPO_ROOT / "MicroSQL-LLM" / "pyproject.toml").exists()
        else (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (staging_dir / "README.md").write_text(HF_MODEL_CARD, encoding="utf-8")
    docs_dst = staging_dir / "docs"
    docs_dst.mkdir(parents=True, exist_ok=True)
    training_report_text = (REPO_ROOT / "docs" / "TRAINING_LOG_REPORT.md").read_text(encoding="utf-8")
    training_report_hf = (
        training_report_text.replace("](../models/", "](../")
        .replace("](../data/hf_cache/", "](../")
        .replace(
            "[`docs/MODEL_USAGE_AND_LOCAL_DEPLOYMENT_GUIDE.md`](MODEL_USAGE_AND_LOCAL_DEPLOYMENT_GUIDE.md)",
            "[`docs/USAGE_AND_DEPLOYMENT_GUIDE.md`](USAGE_AND_DEPLOYMENT_GUIDE.md)",
        )
    )
    (docs_dst / "TRAINING_LOG_REPORT.md").write_text(training_report_hf, encoding="utf-8")
    (docs_dst / "USAGE_AND_DEPLOYMENT_GUIDE.md").write_text(HF_USAGE_GUIDE, encoding="utf-8")


def _find_broken_markdown_links(staging_dir: Path) -> list[str]:
    broken: list[str] = []
    md_files = [staging_dir / "README.md", *sorted((staging_dir / "docs").glob("*.md"))]
    for md_path in md_files:
        if not md_path.is_file():
            continue
        text = md_path.read_text(encoding="utf-8")
        cleaned = re.sub(r"```.*?```", "", text, flags=re.S)
        for match in re.finditer(r"\[([^\]]*)\]\(([^)]+)\)", cleaned):
            target = match.group(2).strip()
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target_path = target.split("#", 1)[0]
            if not target_path:
                continue
            resolved = (md_path.parent / target_path).resolve()
            if not resolved.exists():
                rel_md = md_path.relative_to(staging_dir).as_posix()
                broken.append(f"{rel_md}: broken relative link '{target}'")
    return broken


def verify_hf_bundle(staging_dir: Path) -> dict[str, Any]:
    errors: list[str] = []

    # 1. Verify README YAML frontmatter
    readme_text = (staging_dir / "README.md").read_text(encoding="utf-8")
    widget_entries: list[dict[str, Any]] = []
    if not readme_text.startswith("---\n") or "\n---\n" not in readme_text[4:]:
        errors.append("README.md missing valid YAML frontmatter delimiters.")
    else:
        fm = readme_text[4:].split("\n---\n", 1)[0]
        for key in ("license:", "library_name:", "pipeline_tag:", "datasets:", "widget:", "model-index:"):
            if key not in fm:
                errors.append(f"README.md frontmatter missing required key: {key}")
        if "license: apache-2.0" not in fm:
            errors.append("README.md frontmatter must declare 'license: apache-2.0'.")
        try:
            import yaml

            parsed_fm = yaml.safe_load(fm)
            if not isinstance(parsed_fm, dict):
                errors.append("README.md YAML frontmatter did not parse to a mapping.")
            else:
                raw_widgets = parsed_fm.get("widget")
                if not isinstance(raw_widgets, list) or len(raw_widgets) < 3:
                    errors.append("README.md frontmatter 'widget' must contain at least 3 entries.")
                else:
                    for idx, item in enumerate(raw_widgets):
                        if not isinstance(item, dict) or not item.get("text") or not item.get("example_title"):
                            errors.append(f"README.md widget[{idx}] must define 'text' and 'example_title'.")
                            continue
                        text = str(item["text"])
                        if not text.startswith("<|task:") or not text.endswith("<|out|>"):
                            errors.append(f"README.md widget[{idx}] must use full control-token format.")
                        widget_entries.append(item)
        except Exception as exc:
            errors.append(f"README.md YAML frontmatter parse failed: {exc}")
    if DEFAULT_SPACE_URL not in readme_text:
        errors.append(f"README.md must link the demo Space ({DEFAULT_SPACE_URL}).")
    if DEFAULT_HUB_URL not in readme_text:
        errors.append(f"README.md must reference canonical Hub URL ({DEFAULT_HUB_URL}).")
    for text_file in staging_dir.rglob("*"):
        if not text_file.is_file() or text_file.suffix.lower() in (".npz", ".gguf", ".pyc", ".pyo"):
            continue
        try:
            content = text_file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if "MicroSQl-LLM" in content:
            rel_path = text_file.relative_to(staging_dir).as_posix()
            errors.append(f"{rel_path} still contains legacy typo 'MicroSQl-LLM'.")

    ordered_markers = [
        "## Model Overview & Architecture",
        "| **Pure-NumPy CPU Latency** |",
        "### Trained from Scratch",
        "### Intended Use",
        "### Out of Scope",
        "### Training Hardware & Wall-Clock Time",
        "## Repository File Manifest",
    ]
    positions = [readme_text.find(h) for h in ordered_markers]
    for h, pos in zip(ordered_markers, positions):
        if pos < 0:
            errors.append(f"README.md missing required section marker: {h}")
    if all(pos >= 0 for pos in positions) and positions != sorted(positions):
        errors.append("README.md card-completeness sections are out of required order.")
    if "never released" not in readme_text or "training_metrics.json" not in readme_text:
        errors.append("README.md must document that v1 was an intermediate checkpoint never released.")
    errors.extend(_find_broken_markdown_links(staging_dir))

    # 2. Verify GGUF binary integrity
    cfg = MicroSQLConfig.load(staging_dir / "config.json")
    insp = verify_gguf(staging_dir / "micro_sql_llm.gguf", expected_config=cfg)
    if not insp.valid:
        errors.append(f"GGUF verification failed: {insp.errors}")

    # 3. Verify JSON metadata files, frozen_eval.json, and dataset_manifest.json
    for jp in (
        staging_dir / "params",
        staging_dir / "deploy" / "lmstudio-preset.json",
        staging_dir / "dataset_manifest.json",
        staging_dir / "frozen_eval.json",
    ):
        if not jp.is_file():
            errors.append(f"Missing required JSON artifact in HF bundle: {jp.name}")
            continue
        try:
            json.loads(jp.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {jp.name}: {exc}")

    frozen_staged = staging_dir / "frozen_eval.json"
    frozen_src = REPO_ROOT / "data" / "hf_cache" / "frozen_eval.json"
    if frozen_staged.is_file() and frozen_src.is_file():
        if hashlib.sha256(frozen_staged.read_bytes()).hexdigest() != hashlib.sha256(frozen_src.read_bytes()).hexdigest():
            errors.append("Staged frozen_eval.json SHA-256 does not match data/hf_cache/frozen_eval.json.")
        else:
            fe = json.loads(frozen_staged.read_text(encoding="utf-8"))
            if len(fe.get("generate_samples", [])) != 300 or len(fe.get("classify_validate_samples", [])) != 1500:
                errors.append("Staged frozen_eval.json does not contain 300 generate + 1500 classify/validate samples.")

    manifest_staged = staging_dir / "dataset_manifest.json"
    manifest_src = REPO_ROOT / "data" / "hf_cache" / "dataset_manifest.json"
    if manifest_staged.is_file() and manifest_src.is_file():
        if hashlib.sha256(manifest_staged.read_bytes()).hexdigest() != hashlib.sha256(manifest_src.read_bytes()).hexdigest():
            errors.append("Staged dataset_manifest.json SHA-256 does not match data/hf_cache/dataset_manifest.json.")

    index_staged = staging_dir / "train_hash_index.jsonl.gz"
    index_src = REPO_ROOT / "data" / "hf_cache" / "train_hash_index.jsonl.gz"
    if not index_staged.is_file():
        errors.append("Missing required dedupe index in HF bundle: train_hash_index.jsonl.gz")
    elif index_src.is_file():
        if hashlib.sha256(index_staged.read_bytes()).hexdigest() != hashlib.sha256(index_src.read_bytes()).hexdigest():
            errors.append("Staged train_hash_index.jsonl.gz SHA-256 does not match data/hf_cache/train_hash_index.jsonl.gz.")

    if not (staging_dir / "micro_llm" / "evaluate.py").is_file():
        errors.append("Missing micro_llm/evaluate.py in HF bundle.")

    # 4. Verify forbidden files & size limits (<20 MB)
    total_bytes = 0
    file_count = 0
    for f in staging_dir.rglob("*"):
        if not f.is_file():
            continue
        file_count += 1
        sz = f.stat().st_size
        total_bytes += sz
        if sz > 20 * 1024 * 1024:
            errors.append(f"File exceeds 20 MB limit: {f} ({sz} bytes)")
        if f.suffix in (".db", ".jsonl", ".pyc", ".pyo") or f.name == ".vault.key" or "__pycache__" in f.parts:
            errors.append(f"Forbidden file in HF bundle: {f}")

    # 5. Verify SDK loads from root layout in both hybrid and neural modes
    schema = {"orders": ["order_id", "customer_id", "order_date", "status", "total_amount"]}
    hybrid = MicroSQLClient.from_pretrained(staging_dir, mode="hybrid")
    h_gen = hybrid.generate("top 5 completed orders in 2025", dialect="oracle", schema_tables=schema)
    if "FETCH FIRST 5 ROWS ONLY" not in h_gen["sql"].upper():
        errors.append(f"Hybrid root-layout generation check failed: {h_gen['sql']}")

    neural = MicroSQLClient.from_pretrained(staging_dir, mode="neural")
    n_ana = neural.analyze("SELECT TOP 5 order_id FROM orders WITH (NOLOCK)")
    if n_ana["predicted_dialect"] != "mssql":
        errors.append(f"Neural root-layout analyze check failed: {n_ana}")

    # 6. Verify every README widget prompt returns SQL (not prose) directly from the neural model
    sql_starters = ("SELECT", "WITH", "INSERT", "UPDATE", "DELETE", "CREATE", "LOCKING")
    widget_results: list[dict[str, Any]] = []
    for entry in widget_entries:
        gen = neural.complete(str(entry["text"]), max_new_tokens=96, temperature=0.0)
        out_text = str(gen.get("text", "")).strip()
        is_sql = bool(out_text) and out_text.upper().startswith(sql_starters)
        widget_results.append(
            {
                "example_title": entry["example_title"],
                "sql": out_text,
                "is_sql": is_sql,
                "latency_ms": gen.get("latency_ms"),
            }
        )
        if not is_sql:
            errors.append(f"Widget example '{entry['example_title']}' did not return SQL: {out_text!r}")

    return {
        "valid": len(errors) == 0,
        "staging_dir": str(staging_dir),
        "file_count": file_count,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "gguf_valid": insp.valid,
        "gguf_bytes": insp.file_size_bytes,
        "widget_count": len(widget_entries),
        "widget_results": widget_results,
        "errors": errors,
    }


def upload_to_hub(
    repo_id: str,
    staging_dir: Path,
    token: str | None,
    *,
    rename_from: str | None = None,
) -> int:
    try:
        from huggingface_hub import HfApi, get_token
    except ImportError:
        print("ERROR: huggingface_hub is not installed in this Python interpreter.", file=sys.stderr)
        print("Run with: py -3.12 scripts/publish_to_huggingface.py --repo-id " + repo_id, file=sys.stderr)
        return 1

    resolved_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or get_token()
    if not resolved_token:
        print(
            "AUTH_REQUIRED: No Hugging Face token found.\n"
            "Authenticate using a Write token from https://huggingface.co/settings/tokens:\n"
            "  py -3.12 -m huggingface_hub.commands.huggingface_cli login\n"
            "Or pass HF_TOKEN in the environment:\n"
            f'  $env:HF_TOKEN="hf_..."; py -3.12 scripts/publish_to_huggingface.py --repo-id {repo_id}',
            file=sys.stderr,
        )
        return 2

    api = HfApi(token=resolved_token)
    renamed = False
    rename_skipped_already_exists = False
    if rename_from and rename_from != repo_id:
        existing_id: str | None = None
        try:
            existing_info = api.model_info(repo_id=repo_id)
            existing_id = getattr(existing_info, "id", None)
        except Exception as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if exc.__class__.__name__ == "RepositoryNotFoundError" or status_code == 404:
                existing_id = None
            else:
                raise

        if existing_id == repo_id:
            rename_skipped_already_exists = True
        else:
            api.move_repo(from_id=rename_from, to_id=repo_id, repo_type="model")
            renamed = True
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(staging_dir),
        repo_type="model",
        ignore_patterns=["**/__pycache__/**", "*.pyc", "*.pyo"],
        commit_message="Update MicroSQL-LM-4.0M-INT8-v2 (Prompts 0-7: validator hardening, Context Pack v1, repair/abstain, Oracle & Teradata packs, eval harness & workflows)",
    )
    info = api.model_info(repo_id=repo_id)
    siblings = sorted(s.rfilename for s in (info.siblings or []))
    print(
        json.dumps(
            {
                "uploaded": True,
                "renamed_from": rename_from if renamed else None,
                "rename_skipped_already_exists": rename_skipped_already_exists,
                "repo_id": info.id,
                "sha": info.sha,
                "remote_file_count": len(siblings),
                "siblings": siblings,
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare and publish MicroSQL-LM to Hugging Face Hub.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face repo ID (e.g. daoud88/MicroSQL-LLM)")
    parser.add_argument(
        "--rename-from",
        default=None,
        help="Optional legacy Hub repo ID to rename via HfApi.move_repo before upload (e.g. daoud88/MicroSQl-LLM)",
    )
    parser.add_argument("--staging-dir", default=str(DEFAULT_STAGING_DIR), help="Local staging directory")
    parser.add_argument("--prepare-only", action="store_true", help="Assemble & verify staging folder without uploading")
    parser.add_argument("--token", default=None, help="Explicit Hugging Face write token (optional)")
    args = parser.parse_args(argv)

    staging = Path(args.staging_dir)
    prepare_hf_bundle(staging)
    report = verify_hf_bundle(staging)
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        return 1
    if args.prepare_only:
        return 0
    return upload_to_hub(args.repo_id, staging, args.token, rename_from=args.rename_from)


if __name__ == "__main__":
    raise SystemExit(main())
