"""Bundle, verify, and publish MicroSQL-LM-4.0M-INT8-v2 to Hugging Face Hub.

Assembles a root-layout Hugging Face model repository compatible with:
- Hugging Face GGUF viewer & model card metadata
- Direct Ollama-on-Hub usage (``ollama run hf.co/daoud88/MicroSQl-LLM``)
- Local Ollama Modelfiles (default + Oracle / Teradata / MSSQL / MySQL)
- LM Studio direct Hub download or local GGUF import + preset JSON
- Pure-NumPy Python SDK (``MicroSQLClient.from_hub("daoud88/MicroSQl-LLM")``)
- Standalone OpenAI-compatible ``/v1`` HTTP server

Usage:
    # Build & verify staging folder without uploading
    python scripts/publish_to_huggingface.py --prepare-only

    # Upload using an authenticated Hugging Face write token
    py -3.12 scripts/publish_to_huggingface.py --repo-id daoud88/MicroSQl-LLM
"""

from __future__ import annotations

import argparse
import json
import os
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

DEFAULT_REPO_ID = "daoud88/MicroSQl-LLM"
DEFAULT_STAGING_DIR = REPO_ROOT / "dist" / "hf_hub_MicroSQl_LLM"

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
license: other
license_name: gpl-3.0-non-commercial
license_link: https://huggingface.co/daoud88/MicroSQl-LLM/blob/main/COMMERCIAL_LICENSE.md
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
          - type: accuracy
            name: AST + Schema Pass Rate
            value: 0.9133
          - type: accuracy
            name: Basic SQL Pass Rate
            value: 0.949
          - type: accuracy
            name: Raw-SQL Dialect Accuracy (5 dialects)
            value: 1.0
          - type: f1
            name: Raw-SQL Anti-Pattern F1 (10 rules)
            value: 1.0
          - type: accuracy
            name: SQL Validity Accuracy
            value: 0.995
          - type: f1
            name: SQL Validity Macro-F1
            value: 0.995
---

# MicroSQL-LM-4.0M-INT8-v2 (`daoud88/MicroSQl-LLM`)

**Ultra-compact 4.0M-parameter multi-dialect SQL language model** built for **Oracle**, **Teradata**, **Microsoft SQL Server (MSSQL / T-SQL)**, **MySQL**, and **SQLite** — ready to run locally in **Ollama**, **LM Studio**, **pure NumPy (zero PyTorch)**, or as an **OpenAI-compatible `/v1` HTTP server**.

- **Companion IDE Repository:** [github.com/daoudz/SQL-Studio](https://github.com/daoudz/SQL-Studio)
- **Standalone Model Source Repository:** [github.com/daoudz/MicroSQL-LLM](https://github.com/daoudz/MicroSQL-LLM)
- **License:** **GPLv3 — Free for Non-Commercial Use Only** ([`LICENSE`](LICENSE) | [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md))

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
| `micro_llm/`, `sql_engine/` | Standalone Python SDK (`MicroSQLClient`), OpenAI `/v1` server, GGUF exporter & AST engine |
| `training_metrics.json`, `baseline_*.json`, `dataset_manifest.json` | Verified 3-stage benchmarks & 7-repo SHA-256 zero-leakage dataset provenance |
| `docs/TRAINING_LOG_REPORT.md` | Complete Cycle 1–4 / Epoch 1–14 training log & qualitative SQL probes |
| `docs/USAGE_AND_DEPLOYMENT_GUIDE.md` | Full deployment guide for Hugging Face, Ollama, LM Studio, Python, Node.js, LangChain & LlamaIndex |
| `LICENSE`, `COMMERCIAL_LICENSE.md` | GPLv3 + Non-Free for Commercial Use dual-licensing documentation |

---

## Quick Start 1 — Ollama

### Direct from Hugging Face Hub
```bash
ollama run hf.co/daoud88/MicroSQl-LLM "top 5 completed orders in 2025"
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
  "model": "hf.co/daoud88/MicroSQl-LLM",
  "raw": true,
  "stream": false,
  "prompt": "<|task:generate|><|dialect:oracle|><|schema|>orders(order_id,customer_id,status,total_amount,order_date)<|in|>List top 5 orders by total_amount descending<|out|>",
  "options": {"temperature": 0.0, "num_predict": 96, "num_ctx": 256, "stop": ["<|eos|>", "<|pad|>"]}
}'
```

Verified live on **Ollama 0.23.0**: `0.32s` CPU load, `4.06 MiB` model buffer, **4/4 exact character-for-character output match** vs. native NumPy across Oracle, Teradata, MSSQL, and MySQL.

---

## Quick Start 2 — LM Studio

1. Open **LM Studio** -> **Discover / Search** -> search `daoud88/MicroSQl-LLM` and download `micro_sql_llm.gguf` (or download it manually and place it in `~/.lmstudio/models/local/microsql-lm/micro_sql_llm.gguf`).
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
    repo_id="daoud88/MicroSQl-LLM",
    allow_patterns=["config.json", "tokenizer.json", "micro_sql_llm.npz", "training_metrics.json", "micro_llm/*", "sql_engine/*"],
)
sys.path.insert(0, repo_path)

from micro_llm.sdk import MicroSQLClient

# mode="hybrid" adds deterministic AST validation & grounding; mode="neural" uses numpy only.
client = MicroSQLClient.from_hub("daoud88/MicroSQl-LLM", mode="hybrid")
res = client.generate(
    prompt="Show top 5 completed orders by total_amount descending",
    dialect="oracle",
    schema_tables={"orders": ["order_id", "customer_id", "status", "total_amount", "order_date"]},
)
print(res["sql"])
```

CLI (from a cloned repo or after adding `repo_path` to `PYTHONPATH`):
```bash
python -m micro_llm.sdk --hub daoud88/MicroSQl-LLM generate \\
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

| Stage / Model | Params | INT8 `.npz` | Gen Loss | Gen PPL | Token Acc | AST+Schema Pass | Basic SQL Pass | Raw Dialect Acc | Raw Issue F1 | Validity Acc / F1 | CPU Analyze / Gen |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MicroSQL-LM-0.87M-INT8` | 871,439 | 0.81 MB | 12.4671 | 259,657.898 | 6.03% | 0.00% | 0.00% | 100.00% | 100.00% | N/A | 4.39 / 27.68 ms |
| `MicroSQL-LM-4.0M-INT8` (v1) | 4,005,136 | 3.61 MB | 0.6996 | 2.013 | 84.24% | 90.00% | 95.41% | 100.00% | 100.00% | 98.70% | 7.91 / 166.07 ms |
| **`MicroSQL-LM-4.0M-INT8-v2` (Final)** | **4,005,136** | **3.61 MB** | **0.5274** | **1.694** | **87.37%** | **91.33%** | **94.90%** | **100.00%** | **100.00%** | **99.50%** | **8.06 / 162.60 ms** |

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

## License — GPLv3 (Non-Free for Commercial Use)

Copyright (c) 2026 **daoudz** ([https://github.com/daoudz](https://github.com/daoudz)). All rights reserved.

- **Non-Commercial Use (Free):** Licensed under **GNU GPLv3** solely for personal, educational, academic research, and non-commercial open-source development — see [`LICENSE`](LICENSE).
- **Commercial Use (Non-Free):** Any commercial, corporate, internal enterprise production, SaaS/hosted offering, bundling/redistribution in proprietary products, or revenue-generating use requires a **separate paid Commercial License** — see [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).

## Citation

```bibtex
@misc{daoudz2026microsqllm,
  title  = {MicroSQL-LM-4.0M-INT8-v2: Ultra-Compact Multi-Dialect SQL Language Model},
  author = {daoudz},
  year   = {2026},
  url    = {https://huggingface.co/daoud88/MicroSQl-LLM},
  note   = {Companion IDE: https://github.com/daoudz/SQL-Studio}
}
```
"""

HF_USAGE_GUIDE = """# MicroSQL-LM Hugging Face, Ollama, LM Studio & SDK Deployment Guide

This guide covers deploying **`daoud88/MicroSQl-LLM`** (`MicroSQL-LM-4.0M-INT8-v2`, `4,005,136` params, `3.61 MB` INT8 `.npz`, `4.12 MB` `Q8_0` GGUF v3) from Hugging Face Hub across **Ollama**, **LM Studio**, **Python**, **Node.js / TypeScript**, **LangChain**, **LlamaIndex**, and **cURL**.

---

## 1. Ollama

### Direct from Hugging Face Hub (Zero Setup)
```bash
ollama run hf.co/daoud88/MicroSQl-LLM "top 5 completed orders in 2025"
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
  "model": "hf.co/daoud88/MicroSQl-LLM",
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
2. Search for `daoud88/MicroSQl-LLM` and download `micro_sql_llm.gguf`.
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
client = MicroSQLClient.from_hub("daoud88/MicroSQl-LLM", mode="hybrid")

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
    local_file = hf_hub_download(repo_id="daoud88/MicroSQl-LLM", filename=fname)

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

    # 1. Root model artifacts
    for name in MODEL_ARTIFACTS:
        shutil.copy2(REPO_ROOT / "models" / name, staging_dir / name)
    shutil.copy2(REPO_ROOT / "data" / "hf_cache" / "dataset_manifest.json", staging_dir / "dataset_manifest.json")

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

    # 4. Embedded pure-NumPy runtime & SQL engine
    _copy_py_package(REPO_ROOT / "micro_llm", staging_dir / "micro_llm")
    _copy_py_package(REPO_ROOT / "sql_engine", staging_dir / "sql_engine")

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
    shutil.copy2(REPO_ROOT / "docs" / "TRAINING_LOG_REPORT.md", docs_dst / "TRAINING_LOG_REPORT.md")
    (docs_dst / "USAGE_AND_DEPLOYMENT_GUIDE.md").write_text(HF_USAGE_GUIDE, encoding="utf-8")


def verify_hf_bundle(staging_dir: Path) -> dict[str, Any]:
    errors: list[str] = []

    # 1. Verify README YAML frontmatter
    readme_text = (staging_dir / "README.md").read_text(encoding="utf-8")
    if not readme_text.startswith("---\n") or "\n---\n" not in readme_text[4:]:
        errors.append("README.md missing valid YAML frontmatter delimiters.")
    else:
        fm = readme_text[4:].split("\n---\n", 1)[0]
        for key in ("license:", "license_name:", "license_link:", "library_name:", "pipeline_tag:", "datasets:", "model-index:"):
            if key not in fm:
                errors.append(f"README.md frontmatter missing required key: {key}")

    # 2. Verify GGUF binary integrity
    cfg = MicroSQLConfig.load(staging_dir / "config.json")
    insp = verify_gguf(staging_dir / "micro_sql_llm.gguf", expected_config=cfg)
    if not insp.valid:
        errors.append(f"GGUF verification failed: {insp.errors}")

    # 3. Verify JSON metadata files
    for jp in (staging_dir / "params", staging_dir / "deploy" / "lmstudio-preset.json"):
        try:
            json.loads(jp.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {jp.name}: {exc}")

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
        if f.suffix in (".db", ".jsonl") or f.name == ".vault.key":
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

    return {
        "valid": len(errors) == 0,
        "staging_dir": str(staging_dir),
        "file_count": file_count,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "gguf_valid": insp.valid,
        "gguf_bytes": insp.file_size_bytes,
        "errors": errors,
    }


def upload_to_hub(repo_id: str, staging_dir: Path, token: str | None) -> int:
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
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(staging_dir),
        repo_type="model",
        commit_message="Publish MicroSQL-LM-4.0M-INT8-v2 (INT8 NumPy + GGUF v3 Q8_0 for Ollama & LM Studio + SDK & docs)",
    )
    info = api.model_info(repo_id=repo_id)
    siblings = sorted(s.rfilename for s in (info.siblings or []))
    print(
        json.dumps(
            {
                "uploaded": True,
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
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face repo ID (e.g. daoud88/MicroSQl-LLM)")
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
    return upload_to_hub(args.repo_id, staging, args.token)


if __name__ == "__main__":
    raise SystemExit(main())
