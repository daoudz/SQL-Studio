# MicroSQL-LM Usage & Local Deployment Guide

This guide explains how to embed and deploy **`MicroSQL-LM-4.0M-INT8-v2`** (`4,005,136` parameters, `3.61 MB` INT8 `.npz`, `4.12 MB` GGUF `Q8_0`) outside of the Studio Web UI — in other Python projects, in Node.js / TypeScript / cURL / LangChain / LlamaIndex applications, and locally via **Ollama** and **LM Studio**.

---

## 1. Choosing the Right Deployment Mode

| Deployment Path | Runtime Dependencies | Auxiliary Heads (`dialect`, `issue`, `validity`) | Deterministic AST Grounding & Rewrites | Best For |
| :--- | :--- | :---: | :---: | :--- |
| **Python SDK (`mode="hybrid"`)** (`micro_llm/sdk.py`) | `numpy` + repo `micro_llm/` & `sql_engine/` (**no PyTorch, no FastAPI**) | Yes (`~8 ms` CPU) | Yes | Embedding inside Python ETL, BI, data engineering, or agent apps |
| **Python SDK (`mode="neural"`)** (`micro_llm/sdk.py`) | **`numpy` only** (zero `sql_engine`, PyTorch, or FastAPI) | Yes (`~8 ms` CPU) | No (raw Transformer) | Minimal-footprint neural classification, validity scoring, or drafting |
| **OpenAI-Compatible `/v1` HTTP Server** (`app/routes/openai_compat.py`) | FastAPI + Uvicorn + NumPy | Yes | Yes (via model aliases) | Node.js, TypeScript, Go, Java, LangChain, LlamaIndex, Open WebUI, Continue, LM Studio remote API |
| **Ollama Native GGUF** (`models/micro_sql_llm.gguf` + `deploy/Modelfile`) | Ollama / `llama.cpp` | No *(causal LM only)* | No | Local Ollama CLI/API workflows & zero-Python inference |
| **LM Studio Native GGUF** (`models/micro_sql_llm.gguf`) | LM Studio / `llama.cpp` | No *(causal LM only)* | No | Local desktop GUI experimentation with raw GGUF weights |

---

## 2. Using MicroSQL-LM in Other Python Projects

### 2.1 Minimal Dependency Footprint

PyTorch is **only** required for retraining (`micro_llm/train.py`). To run inference in another Python project:

- **Pure-Neural Mode (`mode="neural"`)**: Copy `micro_llm/config.py`, `micro_llm/tokenizer.py`, `micro_llm/inference.py`, `micro_llm/sdk.py`, and the `models/` directory (`config.json`, `tokenizer.json`, `micro_sql_llm.npz` — **3.64 MB total**). The only third-party Python dependency is **`numpy>=1.26.0`**.
- **Hybrid Neuro-Symbolic Mode (`mode="hybrid"`, recommended)**: Also include `micro_llm/service.py` and `sql_engine/`. Still requires **only `numpy`** (no PyTorch, no FastAPI, no database drivers).

### 2.2 Copy-Pasteable Python SDK Examples (`MicroSQLClient`)

```python
from micro_llm.sdk import MicroSQLClient

# Load from local models/ directory (zero PyTorch, zero FastAPI)
# Use mode="hybrid" (default) for AST + schema grounding, or mode="neural" for pure NumPy Transformer only.
client = MicroSQLClient.from_pretrained("models", mode="hybrid")

schema = {
    "orders": ["order_id", "customer_id", "region", "status", "total_amount", "order_date"],
    "customers": ["customer_id", "customer_name", "tier", "country"],
    "employees": ["emp_id", "dept_id", "full_name", "salary", "hire_date"],
}

# 1. Generate dialect-specific SQL (oracle, teradata, mssql, mysql, sqlite)
gen = client.generate(
    prompt="Show top 5 completed orders by total_amount descending",
    dialect="oracle",
    schema_tables=schema,
)
print("Generated Oracle SQL:\n", gen["sql"])

# 2. Understand / explain an existing query
und = client.understand(
    sql="LOCKING ROW FOR ACCESS SEL TOP 10 customer_id, total_amount FROM orders ORDER BY total_amount DESC",
    dialect="teradata",
)
print("Summary:", und.get("summary"))
print("Neural explanation:", und.get("neural_explanation"))

# 3. Review SQL for anti-patterns, dialect risks & neural validity score
rev = client.review(
    sql="SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC",
    dialect="oracle",
    schema_tables=schema,
)
print("Review findings:", [f["rule_id"] for f in rev.get("findings", [])])
print("Neural flagged risks:", rev["neural_flagged_risks"])
print("Neural validity score:", rev["neural_validity_score"])

# 4. Optimize SQL into SARGable, dialect-idiomatic form
opt = client.optimize(
    sql="SELECT TOP 5 emp_id, full_name, salary FROM employees WITH (NOLOCK) WHERE YEAR(hire_date) = 2024 ORDER BY salary DESC",
    dialect="mssql",
    schema_tables=schema,
)
print("Optimized MSSQL:\n", opt["optimized_sql"])

# 5. Translate SQL across enterprise dialects
tr = client.translate(
    sql="SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC",
    source_dialect="oracle",
    target_dialect="mssql",
)
print("Oracle -> MSSQL:\n", tr["translated_sql"])

# 6. Validate SQL syntax + schema + neural validity head
val = client.validate(
    sql="SELECT region, COUNT(*) AS order_cnt FROM orders WHERE status = 'completed' GROUP BY region LIMIT 10",
    dialect="mysql",
    schema_tables=schema,
)
print("Valid:", val["valid"], "| Neural validity:", val["neural_validity_score"])

# 7. Fast ~8ms raw SQL neural telemetry (dialect + 10 risk flags + validity + perplexity)
stats = client.analyze("SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC")
print("Predicted dialect:", stats["predicted_dialect"], stats["dialect_probabilities"])
print("Flagged issues:", stats["flagged_issues"], "| Latency:", stats["latency_ms"], "ms")
```

### 2.3 Lower-Level Classes (`MicroSQLInferenceEngine` & `MicroSQLLLMService`)

If you want direct access to KV-cached autoregressive decoding or the full studio service:

```python
from micro_llm.inference import MicroSQLInferenceEngine
from micro_llm.service import MicroSQLLLMService

# Pure-NumPy engine only (zero sql_engine dependency)
engine = MicroSQLInferenceEngine.load("models")
prompt = engine.tokenizer.format_prompt(
    task="generate",
    dialect="teradata",
    user_input="Show top 10 accounts by balance descending",
    schema_hint="accounts(account_id,customer_id,balance,region)",
)
out = engine.generate(prompt, max_new_tokens=96, temperature=0.0)
print(out["text"], f"({out['latency_ms']} ms)")

# Full hybrid service (used internally by FastAPI routes and MicroSQLClient hybrid mode)
service = MicroSQLLLMService(model_dir="models")
print(service.model_info()["model_name"])  # MicroSQL-LM-4.0M-INT8-v2
```

### 2.4 Standalone Python CLI (`python -m micro_llm.sdk`)

Every SDK operation is also available from the command line without starting any HTTP server:

```bash
# Model metadata
python -m micro_llm.sdk --json info

# Generate SQL with compact schema hint
python -m micro_llm.sdk generate \
  --dialect oracle \
  --schema "orders(order_id,customer_id,status,total_amount,order_date)" \
  --prompt "Show top 5 completed orders by total_amount descending"

# Optimize / Review / Translate / Validate / Analyze
python -m micro_llm.sdk optimize --dialect mssql --sql "SELECT TOP 5 emp_id FROM employees WITH (NOLOCK) WHERE YEAR(hire_date) = 2024"
python -m micro_llm.sdk translate --source oracle --target mssql --sql "SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC"
python -m micro_llm.sdk --json analyze --sql "LOCKING ROW FOR ACCESS SEL TOP 10 customer_id FROM orders"
python -m micro_llm.sdk --mode neural --json generate --dialect teradata --schema "accounts(account_id,balance)" --prompt "Show top 10 accounts by balance descending"
```

---

## 3. HTTP APIs: Studio `/api/llm/*` & OpenAI-Compatible `/v1/*`

### 3.1 Starting the Local Server

You can expose the HTTP endpoints in either of two ways:

1. **Full MicroSQL Enterprise Studio** (Web IDE + `/api/llm/*` + `/v1/*` + DB connectors + Autonomous Agent):
   ```bash
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
2. **Lightweight Standalone OpenAI-Compatible Server** (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/health` only):
   ```bash
   python -m app.routes.openai_compat --host 127.0.0.1 --port 8080
   ```

### 3.2 OpenAI-Compatible Model Aliases & Routing

Exposed by `GET /v1/models` and `GET /v1/models/{model_id}` in [`app/routes/openai_compat.py`](../app/routes/openai_compat.py):

| Model ID | Mode | Default Dialect | Behavior |
| :--- | :--- | :--- | :--- |
| `microsql-lm` | `hybrid` | Auto-detected (fallback `mssql`) | Neuro-symbolic SQL assistant across all tasks |
| `microsql-oracle` | `hybrid` | `oracle` | Pinned to Oracle SQL dialect |
| `microsql-teradata` | `hybrid` | `teradata` | Pinned to Teradata SQL dialect |
| `microsql-mssql` | `hybrid` | `mssql` | Pinned to Microsoft SQL Server (T-SQL) |
| `microsql-mysql` | `hybrid` | `mysql` | Pinned to MySQL dialect |
| `microsql-sqlite` | `hybrid` | `sqlite` | Pinned to SQLite dialect |
| `microsql-lm-neural` | `neural` | Auto-detected | Raw pure-NumPy Transformer decoder only |
| `MicroSQL-LM-4.0M-INT8-v2` | `hybrid` | Auto-detected | Canonical model-name alias (`microsql-lm`) |

**Controlling Task, Dialect & Schema in Standard Chat Clients**:
- Pin dialect via model alias (`microsql-oracle`, `microsql-teradata`, etc.), or include directives in the `system` prompt:
  - `dialect: oracle` (or `teradata`, `mssql`, `mysql`, `sqlite`)
  - `task: generate` (or `understand`, `review`, `optimize`, `translate`, `validate`, `analyze`)
  - `schema: orders(order_id,customer_id,status,total_amount);customers(customer_id,region)` (also accepts JSON or `<|schema|>...`)
- Alternatively, pass optional request body fields (`dialect`, `task`, `source_dialect`, `target_dialect`, `schema_tables`) directly in JSON payloads.
- Supports both non-streaming JSON and **Server-Sent Events (`"stream": true`)** on `/v1/chat/completions` and `/v1/completions`.

### 3.3 cURL Examples

```bash
# List OpenAI-compatible models
curl http://127.0.0.1:8080/v1/models

# OpenAI-compatible Chat Completion (Oracle SQL generation with schema in system prompt)
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "microsql-oracle",
    "temperature": 0.0,
    "messages": [
      {"role": "system", "content": "task: generate\nschema: orders(order_id,customer_id,status,total_amount,order_date)"},
      {"role": "user", "content": "Show top 5 completed orders by total_amount descending"}
    ]
  }'

# OpenAI-compatible Streaming Chat Completion (SSE)
curl -N -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "microsql-mssql",
    "stream": true,
    "messages": [
      {"role": "system", "content": "task: optimize"},
      {"role": "user", "content": "SELECT TOP 5 emp_id FROM employees WITH (NOLOCK) WHERE YEAR(hire_date) = 2024"}
    ]
  }'

# OpenAI-compatible Legacy / Raw Control-Token Completion
curl -X POST http://127.0.0.1:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "microsql-lm-neural",
    "prompt": "<|task:generate|><|dialect:teradata|><|schema|>accounts(account_id,customer_id,balance,region)<|in|>Show top 10 accounts by balance descending<|out|>",
    "max_tokens": 96,
    "temperature": 0.0
  }'

# Native Studio REST API (/api/llm/* when running app.main:app on port 8000)
curl -X POST http://127.0.0.1:8000/api/llm/translate \
  -H "Content-Type: application/json" \
  -d '{
    "sql": "SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC",
    "source_dialect": "oracle",
    "target_dialect": "mssql"
  }'
```

### 3.4 Node.js & TypeScript Examples

Using the official `openai` npm package (`npm install openai`):

```typescript
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://127.0.0.1:8080/v1",
  apiKey: "microsql-local", // Any non-empty string; local server requires no external key
});

async function main() {
  // Generate Oracle SQL
  const res = await client.chat.completions.create({
    model: "microsql-oracle",
    temperature: 0,
    messages: [
      {
        role: "system",
        content: "task: generate\nschema: orders(order_id,customer_id,status,total_amount,order_date)",
      },
      { role: "user", content: "Show top 5 completed orders by total_amount descending" },
    ],
  });
  console.log(res.choices[0].message.content);

  // Translate Oracle -> Teradata
  const translated = await client.chat.completions.create({
    model: "microsql-lm",
    temperature: 0,
    messages: [
      { role: "system", content: "task: translate" },
      {
        role: "user",
        content: "Translate from oracle to teradata:\nSELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC",
      },
    ],
  });
  console.log(translated.choices[0].message.content);
}

main();
```

Or calling the native Studio `/api/llm/*` API directly with built-in Node 18+ `fetch`:

```javascript
const response = await fetch("http://127.0.0.1:8000/api/llm/review", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    sql: "SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC",
    dialect: "oracle",
  }),
});
const report = await response.json();
console.log(report.neural_flagged_risks, report.findings);
```

### 3.5 Python `openai` SDK, LangChain & LlamaIndex

**Python `openai` SDK** (`pip install openai`):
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

**LangChain** (`pip install langchain-openai`):
```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

llm = ChatOpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="microsql-local",
    model="microsql-oracle",
    temperature=0.0,
)
msg = llm.invoke([
    SystemMessage(content="task: generate\nschema: orders(order_id,customer_id,status,total_amount,order_date)"),
    HumanMessage(content="Show top 5 completed orders by total_amount descending"),
])
print(msg.content)
```

**LlamaIndex** (`pip install llama-index-llms-openai-like`):
```python
from llama_index.llms.openai_like import OpenAILike
from llama_index.core.llms import ChatMessage

llm = OpenAILike(
    model="microsql-teradata",
    api_base="http://127.0.0.1:8080/v1",
    api_key="microsql-local",
    is_chat_model=True,
    context_window=256,
    temperature=0.0,
)
resp = llm.chat([
    ChatMessage(role="system", content="task: generate\nschema: orders(order_id,customer_id,region,total_amount)"),
    ChatMessage(role="user", content="Show top 10 orders by total_amount descending in EMEA"),
])
print(resp.message.content)
```

---

## 4. Running Locally on Ollama (Native GGUF v3)

### 4.1 Exporting & Verifying `models/micro_sql_llm.gguf`

[`micro_llm/export_gguf.py`](../micro_llm/export_gguf.py) is a pure-Python GGUF v3 writer (requires only `numpy`) that exports `models/micro_sql_llm.npz` + `config.json` + `tokenizer.json` to `models/micro_sql_llm.gguf` and generates [`deploy/Modelfile`](../deploy/Modelfile).

```bash
# Export Q8_0 GGUF v3 (default) + write deploy/Modelfile
python -m micro_llm.export_gguf

# Optional: export F16 or F32 instead of Q8_0
# python -m micro_llm.export_gguf --dtype f16 --output models/micro_sql_llm_f16.gguf

# Programmatically verify binary header, metadata keys, tensor shapes & 32-byte alignment
python -m micro_llm.export_gguf --verify-only models/micro_sql_llm.gguf
```

**Verified GGUF v3 Binary Properties (from final `MicroSQL-LM-4.0M-INT8-v2`)**:
- **Format**: GGUF v3, `general.architecture = "llama"`, `general.name = "MicroSQL-LM-4.0M-INT8-v2"`
- **Quantization**: `Q8_0` (`general.file_type = 7`) for 2D projection & tied embedding weights; `F32` for 1D `RMSNorm` weights
- **Tensors**: `56` (`token_embd.weight` tied, `blk.0..5.{attn_norm,attn_q,attn_k,attn_v,attn_output,ffn_norm,ffn_gate,ffn_up,ffn_down}.weight`, `output_norm.weight`)
- **Metadata KVs**: `33`, `alignment = 32`, `tensor_data_offset = 57824`
- **File Size**: `4,318,688` bytes (`4.12 MB`)
- **SHA-256**: `dcd727a6cd365b3f8062fc5a3cd494fb6bd9743dddefb54aff3b6933f5fcad9a`

### 4.2 Creating & Running the Model in Ollama

Tested live on **Ollama 0.23.0** (CPU runner load time `0.32s`, `CPU model buffer size = 4.06 MiB`, `CPU KV buffer size = 0.38 MiB`, achieving **4/4 exact character-for-character output match** and **14/14 token count parity** vs. the native pure-NumPy engine across Oracle, Teradata, MSSQL, and MySQL):

```bash
# Run from the repository root (deploy/Modelfile references ../models/micro_sql_llm.gguf)
ollama create microsql-lm -f deploy/Modelfile

# Interactive / single-shot CLI run (uses Modelfile default template: generate / mssql)
ollama run microsql-lm "top 5 completed orders in 2025"
```

### 4.3 Prompt Template & Multi-Dialect Invocation in Ollama

[`deploy/Modelfile`](../deploy/Modelfile) uses MicroSQL-LM's exact control-token format:

```dockerfile
FROM ../models/micro_sql_llm.gguf

TEMPLATE """<|task:generate|><|dialect:mssql|>{{- if .System }}<|schema|>{{ .System }}{{- end }}<|in|>{{ .Prompt }}<|out|>"""

PARAMETER num_ctx 256
PARAMETER temperature 0.0
PARAMETER top_p 0.9
PARAMETER num_predict 96
PARAMETER stop "<|eos|>"
PARAMETER stop "<|pad|>"
```

- **Passing a schema with default `deploy/Modelfile`**: Set the Ollama `system` field to compact schema notation, e.g. `orders(order_id,customer_id,status,total_amount,order_date)`.
- **Switching dialect or task via Ollama's HTTP API (`raw: true`)**: Send the complete control-token prompt directly to `http://127.0.0.1:11434/api/generate`:
  ```bash
  curl http://127.0.0.1:11434/api/generate -d '{
    "model": "microsql-lm",
    "raw": true,
    "stream": false,
    "prompt": "<|task:generate|><|dialect:oracle|><|schema|>orders(order_id,customer_id,status,total_amount,order_date)<|in|>List top 5 orders by total_amount descending<|out|>",
    "options": {"temperature": 0.0, "num_predict": 96, "num_ctx": 256, "stop": ["<|eos|>", "<|pad|>"]}
  }'
  ```
- **Supported control tokens**:
  - Tasks: `<|task:generate|>`, `<|task:understand|>`, `<|task:review|>`, `<|task:optimize|>`, `<|task:translate|>`, `<|task:validate|>`
  - Dialects: `<|dialect:oracle|>`, `<|dialect:teradata|>`, `<|dialect:mssql|>`, `<|dialect:mysql|>`, `<|dialect:sqlite|>`
  - Optional schema block: `<|schema|>table1(col1,col2);table2(col3,col4)`
  - Input/output delimiters: `<|in|>...<|out|>`

### 4.4 Honest Technical Notes on GGUF / `llama.cpp` / Ollama

1. **RoPE Permutation**: Native `MicroSQL-LM` uses half-split (NeoX-style) RoPE, whereas `llama.cpp`'s `llama` architecture uses interleaved RoPE. `micro_llm/export_gguf.py` permutes `attn_q.weight` and `attn_k.weight` rows during export (`microsql.rope_permuted_for_llama_cpp = true`), yielding mathematically equivalent attention logits (`< 1e-5` difference).
2. **Tokenizer Mapping (`longest_match_trie` -> `t5` UGM Viterbi)**: Native `MicroSQLTokenizer` is a greedy left-to-right longest-match trie. In GGUF, it is encoded as `tokenizer.ggml.model = "t5"` (`LLAMA_VOCAB_TYPE_UGM`) with `add_space_prefix = false`, literal spaces mapped to `▁` (`\u2581`), control tokens marked `CONTROL`, and length-favoring Viterbi scores (`-2.0` for 1-char tokens, `-(1.0 + 0.05 * len)` for multi-char tokens). Live testing on Ollama 0.23.0 confirmed exact parity across standard SQL prompts; however, on rare ambiguous overlapping substrings or inputs containing a literal `▁` (U+2581) character, UGM Viterbi segmentation can differ slightly from greedy left-to-right longest-match.
3. **Omitted Auxiliary Heads & AST Grounding**: Standard `llama.cpp` / Ollama GGUF runs the causal LM Transformer backbone only (`microsql.auxiliary_heads_omitted = true`). The three auxiliary heads (`dialect_head`, `issue_head`, `validity_head`) and deterministic AST grounding/rewriting are **not** executed by Ollama — use `MicroSQLClient` (`mode="hybrid"`) or the `/v1` OpenAI-compatible HTTP bridge when you need dialect/risk classification, validity scoring, or schema-verified generation.

---

## 5. Running Locally on LM Studio

You can use `MicroSQL-LM-4.0M-INT8-v2` with LM Studio in two ways: **direct GGUF import** (runs inside LM Studio's `llama.cpp` engine) or **OpenAI-compatible `/v1` bridge** (connects LM Studio / OpenAI-compatible clients to MicroSQL-LM's full hybrid engine).

### Option A: Importing `models/micro_sql_llm.gguf` Directly into LM Studio

LM Studio discovers manually added GGUF models under its local models directory using a `publisher/repo/model.gguf` folder hierarchy:

1. **Ensure the GGUF file is exported**:
   ```bash
   python -m micro_llm.export_gguf
   ```
2. **Copy `models/micro_sql_llm.gguf` into LM Studio's models folder**:
   - **Windows (PowerShell)**:
     ```powershell
     $dest = "$env:USERPROFILE\.lmstudio\models\local\microsql-lm"
     New-Item -ItemType Directory -Force -Path $dest | Out-Null
     Copy-Item "models\micro_sql_llm.gguf" "$dest\micro_sql_llm.gguf"
     ```
   - **macOS / Linux**:
     ```bash
     mkdir -p ~/.lmstudio/models/local/microsql-lm
     cp models/micro_sql_llm.gguf ~/.lmstudio/models/local/microsql-lm/micro_sql_llm.gguf
     ```
   *(If you configured a custom Models Directory in LM Studio Settings, place `local/microsql-lm/micro_sql_llm.gguf` inside that directory instead.)*
3. **Load the model in LM Studio**:
   - Open LM Studio -> **My Models** -> select `local/microsql-lm/micro_sql_llm.gguf`.
   - Set **Context Length (`n_ctx`)**: `256` (matches `llama.context_length`).
   - Set **Temperature**: `0.0`, **Top P**: `0.9`, **Max Predicted Tokens**: `96`.
   - Add **Stop Strings**: `<|eos|>` and `<|pad|>`.
4. **Configure the Prompt Template in LM Studio (Prompt Format / Manual)**:
   - Because `MicroSQL-LM` was trained on control tokens rather than ChatML/Llama-3 chat tags, configure a custom prompt template:
     - **System prefix / suffix**: `<|schema|>` / *(empty)*
     - **User prefix / suffix**: `<|task:generate|><|dialect:mssql|><|in|>` / `<|out|>` (or swap `mssql` for `oracle`, `teradata`, `mysql`, `sqlite`)
   - Or send raw control-token prompts directly in LM Studio's Playground / `/v1/completions` tab:
     ```text
     <|task:generate|><|dialect:oracle|><|schema|>orders(order_id,customer_id,status,total_amount,order_date)<|in|>List top 5 orders by total_amount descending<|out|>
     ```
5. **Architecture & Tokenizer Caveats**: Same as Section 4.4 — LM Studio runs the `llama` GGUF causal backbone with the `t5` (UGM) tokenizer mapping and `Q8_0` weights (`~4.12 MB`), without the auxiliary classification heads or deterministic AST grounding layer.

### Option B: Connecting OpenAI-Compatible Clients to MicroSQL-LM's Local `/v1` Bridge (Recommended for Full Hybrid SQL Intelligence)

If you want full hybrid neuro-symbolic SQL generation, AST schema grounding, dialect/risk classification, and validity scoring from OpenAI-compatible tools (Open WebUI, Continue, Cline, LangChain, LlamaIndex, or any custom OpenAI-compatible UI/client):

1. **Start the standalone `/v1` server**:
   ```bash
   python -m app.routes.openai_compat --host 127.0.0.1 --port 8080
   ```
2. **Point your OpenAI-compatible client to**:
   - **Base URL**: `http://127.0.0.1:8080/v1`
   - **API Key**: `microsql-local` *(any placeholder string)*
   - **Model**: `microsql-lm` (or `microsql-oracle`, `microsql-teradata`, `microsql-mssql`, `microsql-mysql`, `microsql-sqlite`, `microsql-lm-neural`)
3. **Verify connectivity**:
   ```bash
   curl http://127.0.0.1:8080/health
   curl http://127.0.0.1:8080/v1/models
   ```

---

## 6. Quick Verification Checklist

```bash
# Verify standalone SDK & OpenAI-compatible API + GGUF binary integrity tests
python -m pytest tests/test_portability.py tests/test_api.py -v

# Verify GGUF binary header, metadata keys, tensor dimensions & alignment
python -m micro_llm.export_gguf --verify-only models/micro_sql_llm.gguf
```
