# MicroSQL-LM Comprehensive Training Log & Benchmark Report

**Model Checkpoint**: `MicroSQL-LM-4.0M-INT8-v2` *(Repository: `MicroSQL-LLM` — [`daoud88/MicroSQL-LLM`](https://huggingface.co/daoud88/MicroSQL-LLM) on Hugging Face Hub, [`daoudz/MicroSQL-LLM`](https://github.com/daoudz/MicroSQL-LLM) on GitHub; the checkpoint name `MicroSQL-LM-4.0M-INT8-v2` is preserved unchanged in GGUF metadata and citations)*  
**Architecture**: Llama-style Decoder-Only Micro-Transformer (`RMSNorm` + `RoPE` + Grouped-Query Attention `8Q/2KV` + `SwiGLU` + Tied Embeddings + 3 Multi-Task SQL Heads)  
**Training Origin**: Trained from scratch (no base model and no fine-tuned checkpoint behind it)  
**Training Hardware & Time**: `AMD Ryzen 7 5800H CPU (CPU-only PyTorch, ~29 GB RAM)` — `5,584.45s (~93.1 min)` across 4 cycles / 14 epochs (`1,987.42s` Cycle 1 + `3,597.03s` Cycles 2–4)  
**Target Dialects**: Oracle, Teradata, Microsoft SQL Server (MSSQL / T-SQL), MySQL, SQLite  
**Report Basis**: Verified exclusively against on-disk artifacts: [`models/baseline_eval.json`](../models/baseline_eval.json), [`models/baseline_v1_4m_eval.json`](../models/baseline_v1_4m_eval.json), [`models/training_metrics.json`](../models/training_metrics.json), [`models/config.json`](../models/config.json), and [`data/hf_cache/dataset_manifest.json`](../data/hf_cache/dataset_manifest.json).

---

## 1. Executive Summary

`MicroSQL-LM-4.0M-INT8-v2` is a **4,005,136-parameter** (`4.01M`) domain-specialized SQL language model **trained from scratch** (no base model and no third-party fine-tuned checkpoint behind it) on **7 public Hugging Face SQL repositories** (`276,346` raw rows filtered and deduplicated to `180,233` unique AST-validated queries with verified zero leakage) across **4 training cycles** (`14` cumulative epochs, `115,000` cumulative training samples, `5,584.45s (~93.1 min)` on an `AMD Ryzen 7 5800H CPU (CPU-only PyTorch, ~29 GB RAM)`). Exported as a per-channel symmetric INT8 compressed `.npz` artifact, the full model occupies **3,782,960 bytes (3.61 MB)** on disk (`4.23x` compression vs. FP32) and runs in **pure NumPy on CPU** with zero PyTorch dependency at inference time.

Evaluated on the exact same frozen held-out benchmark ([`data/hf_cache/frozen_eval.json`](../data/hf_cache/frozen_eval.json): `300` unseen generation prompts + `1,500` unseen classification/validation queries) across all three model generations:

| Stage / Model | Parameters | INT8 Disk Size | Gen Comp. Loss | Gen Comp. PPL | Gen Token Acc | Parses & Matches Schema (not execution accuracy) | Basic Parses & Matches Schema (not execution accuracy) | CPU Analyze | CPU Generate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stage 1: `MicroSQL-LM-0.87M-INT8`** (`models/baseline_eval.json`) | 871,439 | 851,750 B (0.81 MB) | 12.4671 | 259,657.898 | 6.03% | 0.00% | 0.00% | 4.39 ms | 27.68 ms |
| **Stage 2: `MicroSQL-LM-4.0M-INT8` (v1)** (`models/baseline_v1_4m_eval.json`) | 4,005,136 | 3,786,255 B (3.61 MB) | 0.6996 | 2.013 | 84.24% | 90.00% | 95.41% | 7.91 ms | 166.07 ms |
| **Stage 3: `MicroSQL-LM-4.0M-INT8-v2` (Final)** (`models/training_metrics.json`) | 4,005,136 | 3,782,960 B (3.61 MB) | **0.5274** | **1.694** | **87.37%** | **91.33%** | 94.90% | 8.06 ms | **162.60 ms** |
| **Delta: `v1 -> v2`** | 0 | -3,295 B | **-0.1722 (-24.6%)** | **-0.319** | **+3.13 pp** | **+1.33 pp** | -0.51 pp | +0.15 ms | **-3.47 ms** |
| **Delta: `0.87M -> v2`** | +3,133,697 | +2,931,210 B | **-11.9397** | **-259,656.204** | **+81.34 pp** | **+91.33 pp** | **+94.90 pp** | +3.67 ms | +134.92 ms** |

*Checkpoint release note: `MicroSQL-LM-4.0M-INT8` (`v1`) was an intermediate checkpoint that was never released; its metrics are kept in [`models/training_metrics.json`](../models/training_metrics.json) and [`models/baseline_v1_4m_eval.json`](../models/baseline_v1_4m_eval.json).*

*Definition: **Parses & Matches Schema (not execution accuracy)** checks only whether the output parses, passes the schema validator, and names a table that exists in the provided schema — it does not verify semantic correctness or execution equivalence. **Basic Parses & Matches Schema (not execution accuracy)** uses the same check restricted to `complexity == "basic"` (`basic SQL`).*

### Auxiliary Classification & Validation Heads (`1,500` Held-Out Samples)

The two `100.00%` scores below measure **5-way dialect classification** and **10-label anti-pattern detection** over the `1,500`-sample held-out classification/validation set (`500` raw-SQL dialect/anti-pattern samples + `1,000` validity samples) — keyword-separable classification tasks, not SQL generation quality (the `0.87M` baseline also hits `100.00%` on both despite `0.00%` generation pass rate):

| Model / Baseline | Raw-SQL Dialect Acc (5-way) | Raw-SQL Anti-Pattern Micro-F1 (10 labels) | SQL Validity Acc | SQL Validity Macro-F1 |
| :--- | ---: | ---: | ---: | ---: |
| *Majority-Class Baseline (Floor)* | *20.00%* | *0.00% F1* *(91.80% neg-class label acc)* | *50.00%* | *33.33%* |
| **Stage 1: `MicroSQL-LM-0.87M-INT8`** | 100.00% | 100.00% | N/A | N/A |
| **Stage 2: `MicroSQL-LM-4.0M-INT8` (v1)** | 100.00% | 100.00% | 98.70% | 98.70% |
| **Stage 3: `MicroSQL-LM-4.0M-INT8-v2` (Final)** | **100.00%** | **100.00%** | **99.50%** | **99.50%** |

### Key Highlights (`v1 -> v2`)
- **24.6% lower completion loss** (`0.6996 -> 0.5274`) and **-0.319 lower completion perplexity** (`2.013 -> 1.694`) on identical frozen held-out queries.
- **+3.13 percentage points** next-token accuracy on held-out SQL generation completions (`84.24% -> 87.37%`).
- **+1.33 percentage points** on **Parses & Matches Schema (not execution accuracy)** (`90.00% -> 91.33%`), driven by stronger structural adherence on complex multi-clause queries (`JOIN`, `GROUP BY`, subqueries, window functions) introduced from Spider, BIRD, and DuckDB corpora, with a `-0.51 pp` tradeoff on **Basic Parses & Matches Schema (not execution accuracy)** (`95.41% -> 94.90%`). See **Section 6.2** for real SQLite execution accuracy (`0.00%` execution match in pure-neural mode on `birdsql/bird_mini_dev` and `KaggleDBQA`).
- **+0.80 percentage points** SQL validity detection (`98.70% -> 99.50%` accuracy and macro-F1 vs. `50.00% / 33.33%` majority-class floor; raw SQL validity `98.20% -> 99.40%`, schema-conditioned validity `99.20% -> 99.60%`).
- **100.00%** on 5-way raw-SQL dialect classification (vs. `20.00%` majority-class floor) and 10-label anti-pattern detection (vs. `0.00%` micro-F1 / `91.80%` negative-class label accuracy floor) over the `1,500`-sample held-out classification/validation set — reflecting strong keyword separability of those classification tasks, not SQL generation quality.
- **Near-lossless INT8 quantization**: `0.99988` FP32-vs-INT8 final-logit cosine similarity (up from `0.99982` in v1) and `100%` top-1 token agreement (`fp32_vs_int8_top1_match = true`).

---

## 2. Model Architecture & Artifact Footprint

Defined in [`models/config.json`](../models/config.json) and implemented in [`micro_llm/model_torch.py`](../micro_llm/model_torch.py) / [`micro_llm/inference.py`](../micro_llm/inference.py):

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| `model_name` | `MicroSQL-LM-4.0M-INT8-v2` | Warm-started from `MicroSQL-LM-4.0M-INT8` |
| `vocab_size` | `2,560` | SQL-specialized longest-match trie tokenizer ([`models/tokenizer.json`](../models/tokenizer.json)) |
| `d_model` | `256` | Hidden dimension |
| `n_layers` | `6` | Decoder-only Llama-style Transformer blocks |
| `n_heads` / `n_kv_heads` | `8` / `2` | Grouped-Query Attention (GQA 4:1 ratio; `head_dim = 32`, `kv_dim = 64`) |
| `d_ff` | `512` | SwiGLU feed-forward inner dimension (`w_gate`, `w_up`, `w_down`) |
| `max_seq_len` | `256` | Context window (prompt + schema hint + SQL completion) |
| `rope_theta` / `rms_norm_eps` | `10000.0` / `1e-05` | Rotary Positional Embeddings + RMSNorm |
| `tie_embeddings` | `true` | Input embedding matrix tied with LM output projection |
| Auxiliary Multi-Task Heads | `dialect` (5), `issue` (10), `validity` (1) | Mean-pooled strictly over SQL input token span |
| Special Token IDs | `pad=0`, `bos=1`, `eos=2`, `unk=3` | Plus `<\|task:...\|>`, `<\|dialect:...\|>`, `<\|schema\|>`, `<\|in\|>`, `<\|out\|>` |

### On-Disk Model Artifacts & Quantization Parity

| Artifact | Path | Format | Exact Disk Size | Compression / Notes |
| :--- | :--- | :--- | ---: | :--- |
| FP32 Reference Weights (in memory) | — | Float32 | 16,020,544 B (15.28 MB) | `4,005,136` parameters × 4 bytes |
| **Native Pure-NumPy Checkpoint** | [`models/micro_sql_llm.npz`](../models/micro_sql_llm.npz) | Per-channel INT8 + gzip `.npz` | **3,782,960 B (3.61 MB)** | **4.23x** vs FP32; includes all 3 auxiliary heads |
| **GGUF v3 Portable Export** | [`models/micro_sql_llm.gguf`](../models/micro_sql_llm.gguf) | GGUF v3 (`Q8_0` 2D + `F32` 1D) | **4,318,688 B (4.12 MB)** | 56 tensors, 33 KV entries, 32-byte aligned, Llama backbone only |
| Model Config | [`models/config.json`](../models/config.json) | JSON | 424 B | Architecture & token IDs |
| Tokenizer | [`models/tokenizer.json`](../models/tokenizer.json) | JSON | 34,599 B | 2,560-token SQL vocabulary |

**FP32-vs-INT8 Quantization Parity (verified in `micro_llm/train.py` on an Oracle optimization probe)**:
- **v1 (`MicroSQL-LM-4.0M-INT8`)**: Cosine similarity = `0.99982`, Top-1 token match = `true`.
- **v2 (`MicroSQL-LM-4.0M-INT8-v2`)**: Cosine similarity = **`0.99988`**, Top-1 token match = **`true`**.

---

## 3. Online Dataset Provenance & Zero-Leakage Audit

All public datasets were downloaded directly from Hugging Face Hub, cached locally under `data/hf_cache/raw/`, parsed into normalized DDL schemas and AST-validated `SELECT` / `WITH` queries by [`micro_llm/public_datasets.py`](../micro_llm/public_datasets.py), and recorded with cryptographic SHA-256 digests in [`data/hf_cache/dataset_manifest.json`](../data/hf_cache/dataset_manifest.json) (Manifest Version `2`, generated `2026-12-30T08:01:30.704353+00:00`, deterministic seed `42`).

### 3.1 Downloaded Public Dataset Artifacts (7 Repos, 8 Files, 276,346 Raw Rows)

| # | Hugging Face Repository | Remote Artifact | Local Cache File (`data/hf_cache/raw/`) | File Size (Bytes) | Raw Rows | SHA-256 Digest |
| :-: | :--- | :--- | :--- | ---: | ---: | :--- |
| 1 | `gretelai/synthetic_text_to_sql` | `synthetic_text_to_sql_train.snappy.parquet` | `gretelai_train.snappy.parquet` | 32,363,736 | 100,000 | `2bee9ac07cf5057d36b5ea30fb47d948697e882f42bd1cc661185396287c0180` |
| 2 | `gretelai/synthetic_text_to_sql` | `synthetic_text_to_sql_test.snappy.parquet` | `gretelai_test.snappy.parquet` | 1,901,018 | 5,851 | `f2056edcd897db59c89d12bde149a36d4e242ac0d2c6d4d42b1f2bc764318993` |
| 3 | `b-mc2/sql-create-context` | `sql_create_context_v4.json` | `bmc2_sql_create_context_v4.json` | 21,752,418 | 78,577 | `280961458ccb74731104ae9af715797a0332327a33a210120a6884085a5c03f0` |
| 4 | `knowrohit07/know_sql` | `know_sql_val3{ign}.json` | `know_sql_val3.json` | 13,514,003 | 49,456 | `65f0c4356fac4277279b33e0cf0229de00b238cb36567ceb8cf4869677e73bb8` |
| 5 | `richardr1126/spider-context-instruct` | `train_sql.json` | `spider_context_train.json` | 8,688,830 | 7,000 | `af21267f56622d20014ca1c28c875c8eca8426ff40b7eed1a8c22b53b51762ea` |
| 6 | `richardr1126/spider-context-validation` | `validation_sql.json` | `spider_context_val.json` | 879,391 | 1,034 | `05d92b323063bce465e520c2896a03ca1c1f4ed35dd4d89228a45309600acd98` |
| 7 | `xu3kev/BIRD-SQL-data-train` | `data/train-00000-of-00001-fe8894d41b7815be.parquet` | `bird_sql_train.parquet` | 2,331,031 | 9,428 | `c47ccebf3c9168d2a1957882489cfaedaea63a8a2ab7ddb1c57de26c11c0a762` |
| 8 | `motherduckdb/duckdb-text2sql-25k` | `train.jsonl` | `duckdb_text2sql_25k.jsonl` | 35,765,700 | 25,000 | `b4894d2e19b892bfe22439b0bd93d5228e1634dc73029c3373afe04c8afd23d8` |
| **Total** | **7 Public Repositories** | **8 Artifacts** | — | **117,196,127** | **276,346** | — |

### 3.2 Filtering, Deduplication & Per-Source Split Breakdown

Pipeline stages in [`micro_llm/public_datasets.py`](../micro_llm/public_datasets.py):
1. **DDL Parsing & Normalization**: Parses `CREATE TABLE` contexts (including nested `DECIMAL(10,2)` types and table constraints) into canonical `{table: [columns]}` schema maps.
2. **Dialect & Safety Filtering**: Drops non-`SELECT` DDL/DML rows and Postgres/BigQuery-specific syntax (`::`, `ILIKE`, `DATE_TRUNC`, `ARRAY_AGG`, `UNNEST`, `JSONB`, `->>`, `FILTER (WHERE ...)`, `RETURNING`).
3. **AST Validation & Exact SQL Deduplication**: Validates every candidate against the internal SQL AST validator and deduplicates by normalized SQL hash.
4. **Schema-Grouped Zero-Leakage Splitting**: Groups records by canonical schema fingerprint before assigning to `train`, `val`, or `heldout_test`, and excludes any record whose SQL hash or schema fingerprint collides with the test/frozen benchmark (`excluded_test_collisions = 9,043`).

> **Audit Finding on `knowrohit07/know_sql`**: Although `49,456` raw rows were downloaded and cached, **100% of its AST-valid entries duplicated queries already present in `b-mc2/sql-create-context`** (which was ingested first). The deduplicator properly eliminated all duplicates, contributing `0` duplicate rows to the final splits.

| Dataset Source | Train Rows | Val Rows | Held-Out Test Rows | Total Unique Rows |
| :--- | ---: | ---: | ---: | ---: |
| `gretelai/synthetic_text_to_sql` | 69,482 | 6,127 | 11,195 | 86,804 |
| `b-mc2/sql-create-context` | 62,746 | 5,540 | 5,534 | 73,820 |
| `motherduckdb/duckdb-text2sql-25k` | 8,757 | 439 | 625 | 9,821 |
| `xu3kev/BIRD-SQL-data-train` | 5,924 | 894 | 766 | 7,584 |
| `richardr1126/spider-context-instruct` | 1,579 | 205 | 122 | 1,906 |
| `richardr1126/spider-context-validation` | 279 | 19 | 0 | 298 |
| `knowrohit07/know_sql` *(100% deduplicated vs `b-mc2`)* | 0 | 0 | 0 | 0 |
| **Total Filtered Unique Corpus** | **148,767** | **13,224** | **18,242** | **180,233** |
| **Unique Schema Fingerprints per Split** | **109,984** | **9,687** | **14,645** | **134,316** |

### 3.3 Zero-Leakage Verification Proof

Recorded in `data/hf_cache/dataset_manifest.json -> leakage_checks`:

| Check | Measured Overlap | Status |
| :--- | ---: | :--- |
| `sql_hash_overlap` (Train/Val vs Held-Out Test) | `0` | PASS |
| `schema_fingerprint_overlap` (Train/Val vs Held-Out Test) | `0` | PASS |
| `frozen_eval_sql_hash_overlap` (Train/Val vs `frozen_eval.json`) | `0` | PASS |
| `frozen_eval_schema_overlap` (Train/Val vs `frozen_eval.json`) | `0` | PASS |
| `excluded_test_collisions` (removed prior to split) | `9,043` | Enforced |
| `zero_leakage_verified` | `true` | **VERIFIED** |

Because [`data/hf_cache/frozen_eval.json`](../data/hf_cache/frozen_eval.json) (`689,381` bytes) was kept completely untouched across `0.87M`, `4.0M v1`, and `4.0M v2`, all held-out benchmark numbers are strictly apples-to-apples.

---

## 4. Training Methodology, Hyperparameters & Curriculum

Implemented in [`micro_llm/train.py`](../micro_llm/train.py) (`train_micro_sql_llm` for Cycle 1; `train_multicycle_micro_sql_llm` for Cycles 2–4):

### 4.1 Hardware, Optimization & Multi-Task Loss Objective
- **Hardware & Wall-Clock Time**: `AMD Ryzen 7 5800H CPU (CPU-only PyTorch, ~29 GB RAM)` — **`5,584.45s (~93.1 min)`** total across 4 cycles / 14 epochs (`1,987.42s` Cycle 1 + `3,597.03s` Cycles 2–4, including validation and final INT8 export/benchmarking).
- **Optimizer**: `AdamW` (`betas = (0.9, 0.95)`, `weight_decay = 0.01`, gradient norm clipping `1.0`).
- **Batching**: Dynamic length-bucketed batching (`_make_bucketed_batches` with mild length jitter `±6` tokens, padded to multiples of 8) to eliminate CPU padding waste. Batch size `32` (Cycle 1) and `64` (Cycles 2–4).
- **Learning Rate Schedule**: Linear warmup (`8%` of cycle steps in Cycles 2–3; `10%` in Cycle 4) followed by cosine annealing decay down to `lr_min`.
- **Multi-Task Objective**:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LM}} + 0.30\,\mathcal{L}_{\text{dialect}} + 0.55\,\mathcal{L}_{\text{issue}} + \lambda_{\text{val}}\,\mathcal{L}_{\text{validity}}$$
  where $\lambda_{\text{val}} = 0.40$ in Cycle 1 and $0.45$ in Cycles 2–4; $\mathcal{L}_{\text{issue}}$ uses `pos_weight = 2.0` across all 10 binary SQL risk labels; $\mathcal{L}_{\text{LM}}$ weights completion tokens after `<|out|>` at `1.0` and prompt tokens at `prompt_lm_weight` (`0.15` in Cycle 1, stepping down `0.12 -> 0.10 -> 0.08` across Cycles 2–4); invalid SQL samples receive `0.0` LM loss weight so the generative decoder never learns corrupted SQL syntax.
- **Anti-Shortcut Supervision**: Raw SQL classification samples contain zero `<|dialect:...|>` control tags, forcing the Transformer backbone to recognize Oracle/Teradata/MSSQL/MySQL/SQLite solely from SQL syntax.
- **Best-Checkpoint Selection**: Cycles 2–4 tracked the best checkpoint strictly on the fixed 3,000-sample multi-dataset validation set, selecting the lowest `val_generate_completion_lm_loss` subject to `val_raw_dialect_accuracy >= 0.995`, `val_raw_issue_f1 >= 0.995`, and `val_validity_accuracy >= 0.990`. **Selected checkpoint**: **Cycle 4, Epoch 1 (Cumulative Epoch 13)** (`val_generate_completion_lm_loss = 0.4334`, `val_generate_completion_perplexity = 1.543`, `val_validity_accuracy = 1.0`).

### 4.2 Cycle-by-Cycle Curriculum Summary

| Cycle | Curriculum Name | Fresh Samples | Epochs | Peak LR | Min LR | Warmup | `prompt_lm_weight` | Complex Boost | Diverse Source Ratio | Wall-Clock Time | Final Val LM Loss | Final Val Comp PPL | Final Val Gen PPL | Val Raw Dialect / Issue F1 | Val Validity Acc / F1 |
| :-: | :--- | ---: | :-: | ---: | ---: | :-: | :-: | :-: | :-: | ---: | ---: | ---: | ---: | :---: | :---: |
| **1** | `v1_baseline_gretelai_bmc2` | 27,000 | 6 | `1.5e-3` | `7.5e-5` | — | `0.15` | 0.00 | — | 1,987.42 s (33.1 m) | 0.6705 | 1.587 | *(v1 val split)* | 1.0000 / 1.0000 | 0.9966 / 0.9961 |
| *(Pre-C2)* | *v1 warm-start on expanded 3k val* | — | — | — | — | — | — | — | — | — | 0.9129 | 1.943 | 1.997 | 1.0000 / 1.0000 | 0.9950 / 0.9946 |
| **2** | `multi_dataset_broad_expansion` | 32,000 | 3 | `6.0e-4` | `1.0e-4` | 8% | `0.12` | 0.00 | 0.24 | 1,355.32 s (22.6 m) | 0.7416 | 1.624 | 1.610 | 1.0000 / 1.0000 | 0.9983 / 0.9982 |
| **3** | `complex_sql_and_multidialect_curriculum` | 32,000 | 3 | `3.0e-4` | `4.0e-5` | 8% | `0.10` | 0.20 | 0.26 | 1,447.39 s (24.1 m) | 0.7097 | 1.576 | 1.561 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| **4** | `precision_polish_and_calibration` | 24,000 | 2 | `1.0e-4` | `1.0e-5` | 10% | `0.08` | 0.10 | 0.22 | 701.77 s (11.7 m) | 0.7017 | 1.561 | 1.543 | 1.0000 / 1.0000 | 0.9983 / 0.9982 |
| **Totals** | **4 Cycles (Warm-Started)** | **115,000** *(88k new)* | **14** *(+8)* | — | — | — | — | — | — | **5,584.45 s** *(3,597.03 s C2–C4 incl. eval)* | **0.7031*** | **1.563*** | **1.543*** | **1.0000 / 1.0000*** | **1.0000 / 1.0000*** |

*\*Final exported model metrics correspond to the selected best validation checkpoint at Cycle 4, Epoch 1 (Cumulative Epoch 13). Note that Cycle 1 evaluated against the v1 2-dataset validation split (`val_lm_loss = 0.6705`), whereas Pre-C2 and Cycles 2–4 evaluated against the harder 6-source multi-dataset validation split (where v1 started at `val_lm_loss = 0.9129`, `val_gen_ppl = 1.997` and dropped to `val_lm_loss = 0.7031`, `val_gen_ppl = 1.543`).*

---

## 5. Complete Epoch-by-Epoch Training Logs

### 5.1 Cycle 1 — `MicroSQL-LM-4.0M-INT8` (v1 Foundation, Epochs 1–6)

Source: [`models/baseline_v1_4m_eval.json`](../models/baseline_v1_4m_eval.json) (`27,000` train samples, `3,000` v1 val samples, total `1,987.42 s` CPU).

| Cum. Epoch | Train Total Loss | Train LM Loss | Val LM Loss | Val PPL | Val Comp LM Loss | Val Comp PPL | Val Dialect Acc | Val Raw Dialect Acc | Val Issue Acc | Val Raw Issue F1 | Val Validity Acc | Val Validity F1 |
| :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.2549 | 3.0627 | 1.7470 | 5.738 | 1.6354 | 5.132 | 0.9936 | 0.9773 | 0.9974 | 0.9737 | 0.9483 | 0.9403 |
| 2 | 1.4943 | 1.4754 | 1.2614 | 3.530 | 1.1075 | 3.027 | 1.0000 | 1.0000 | 0.9997 | 1.0000 | 0.9897 | 0.9884 |
| 3 | 0.9964 | 0.9910 | 0.8720 | 2.392 | 0.6548 | 1.925 | 0.9962 | 1.0000 | 1.0000 | 1.0000 | 0.9931 | 0.9923 |
| 4 | 0.7194 | 0.7182 | 0.7379 | 2.091 | 0.5255 | 1.691 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9983 | 0.9981 |
| 5 | 0.5785 | 0.5784 | 0.6821 | 1.978 | 0.4725 | 1.604 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9983 | 0.9981 |
| 6 | 0.4930 | 0.4930 | 0.6705 | 1.955 | 0.4620 | 1.587 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9966 | 0.9961 |

### 5.2 Cycles 2–4 — `MicroSQL-LM-4.0M-INT8-v2` (Multi-Dataset Curriculum, Epochs 7–14)

Source: [`models/training_metrics.json`](../models/training_metrics.json) (`88,000` fresh train samples across 3 slices, fixed `3,000`-sample multi-dataset validation split, `3,597.03 s` total CPU wall-clock time including final INT8 export & frozen held-out evaluation).

| Cycle | Ep in Cycle | Cum. Epoch | Peak LR | End LR | Epoch Time | Train Total Loss | Train LM Loss | Val LM Loss | Val PPL | Val Comp LM Loss | Val Comp PPL | Val Gen Comp Loss | Val Gen Comp PPL | Raw Dialect Acc | Raw Issue F1 | Val Validity Acc | Val Validity F1 |
| :-: | :-: | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *(Pre-C2)* | — | *6 (v1)* | — | — | — | — | — | 0.9129 | 2.491 | 0.6640 | 1.943 | 0.6916 | 1.997 | 1.0000 | 1.0000 | 0.9950 | 0.9946 |
| **2** | 1 | 7 | `6.0e-4` | `5.121e-4` | 434.02 s | 0.8557 | 0.8489 | 0.8156 | 2.261 | 0.5529 | 1.738 | 0.5494 | 1.732 | 1.0000 | 1.0000 | 0.9983 | 0.9982 |
| **2** | 2 | 8 | `6.0e-4` | `2.452e-4` | 433.53 s | 0.6903 | 0.6898 | 0.7603 | 2.139 | 0.5020 | 1.652 | 0.4978 | 1.645 | 1.0000 | 1.0000 | 0.9983 | 0.9982 |
| **2** | 3 | 9 | `6.0e-4` | `1.000e-4` | 435.24 s | 0.5887 | 0.5887 | 0.7416 | 2.099 | 0.4852 | 1.624 | 0.4762 | 1.610 | 1.0000 | 1.0000 | 0.9983 | 0.9982 |
| **3** | 1 | 10 | `3.0e-4` | `2.543e-4` | 466.23 s | 0.6857 | 0.6819 | 0.7289 | 2.073 | 0.4718 | 1.603 | 0.4611 | 1.586 | 1.0000 | 1.0000 | 0.9933 | 0.9928 |
| **3** | 2 | 11 | `3.0e-4` | `1.155e-4` | 464.45 s | 0.6034 | 0.6032 | 0.7139 | 2.042 | 0.4577 | 1.581 | 0.4473 | 1.564 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **3** | 3 | 12 | `3.0e-4` | `4.000e-5` | 463.20 s | 0.5430 | 0.5429 | 0.7097 | 2.033 | 0.4548 | 1.576 | 0.4450 | 1.561 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **4 ★** | **1** | **13** | `1.0e-4` | `6.280e-5` | **332.44 s** | **0.5718** | **0.5674** | **0.7031** | **2.020** | **0.4464** | **1.563** | **0.4334** | **1.543** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **4** | 2 | 14 | `1.0e-4` | `1.000e-5` | 332.30 s | 0.5299 | 0.5295 | 0.7017 | 2.017 | 0.4456 | 1.561 | 0.4340 | 1.543 | 1.0000 | 1.0000 | 0.9983 | 0.9982 |

*★ Selected & exported checkpoint: Cycle 4, Epoch 1 (Cumulative Epoch 13) achieved the lowest validation generation completion loss (`0.4334`, PPL `1.543`) alongside `1.0000` on dialect, issue, and validity metrics.*

---

## 6. Detailed Held-Out & Execution Benchmark Breakdown

### 6.1 Frozen Held-Out Benchmark (`data/hf_cache/frozen_eval.json`)

Evaluated with the quantized pure-NumPy INT8 engine (`MicroSQLInferenceEngine`) on `data/hf_cache/frozen_eval.json` (`300` unseen generation queries + `1,500` unseen classification/validation queries):

| Held-Out Metric | Majority-Class Floor | `0.87M` Baseline | `4.0M` v1 | `4.0M` v2 (Final) | `v1 -> v2` Change |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `generate_eval_count` | — | 300 | 300 | 300 | Same frozen set |
| `classify_validate_eval_count` | — | 1,500 | 1,500 | 1,500 | Same frozen set |
| `generate_completion_loss` | — | 12.4671 | 0.6996 | **0.5274** | **-0.1722 (-24.6%)** |
| `generate_completion_perplexity` | — | 259,657.898 | 2.013 | **1.694** | **-0.319** |
| `generate_completion_token_accuracy` | — | 0.0603 (6.03%) | 0.8424 (84.24%) | **0.8737 (87.37%)** | **+3.13 pp** |
| **Parses & Matches Schema (not execution accuracy)** *(legacy key: `generate_ast_schema_pass_rate`)* | — | 0.0000 (0.00%) | 0.9000 (90.00%) | **0.9133 (91.33%)** | **+1.33 pp** |
| **Basic Parses & Matches Schema (not execution accuracy)** *(legacy key: `generate_basic_sql_pass_rate`)* | — | 0.0000 (0.00%) | **0.9541 (95.41%)** | 0.9490 (94.90%) | -0.51 pp |
| `raw_dialect_accuracy` *(5-way classification, 500 of 1,500 samples)* | *0.2000 (20.00%)* | 1.0000 | 1.0000 | **1.0000** | 0.00 pp |
| `raw_issue_f1` *(10-label detection micro-F1, 500 of 1,500 samples)* | *0.0000 F1 (91.80% neg acc)* | 1.0000 | 1.0000 | **1.0000** | 0.00 pp |
| `validity_accuracy` *(binary, 1,000 of 1,500 samples)* | *0.5000 (50.00%)* | `null` | 0.9870 (98.70%) | **0.9950 (99.50%)** | **+0.80 pp** |
| `validity_f1` *(binary macro-F1, 1,000 of 1,500 samples)* | *0.3333 (33.33%)* | `null` | 0.9870 (98.70%) | **0.9950 (99.50%)** | **+0.80 pp** |
| `raw_validity_accuracy` (SQL only, 500 samples) | *0.5000 (50.00%)* | `null` | 0.9820 (98.20%) | **0.9940 (99.40%)** | **+1.20 pp** |
| `conditioned_validate_accuracy` (dialect+schema, 500 samples) | *0.5000 (50.00%)* | `null` | 0.9920 (99.20%) | **0.9960 (99.60%)** | **+0.40 pp** |
| `avg_analyze_latency_ms` (pure-NumPy CPU) | — | 4.39 ms | 7.91 ms | 8.06 ms | +0.15 ms |
| `avg_generate_latency_ms` (pure-NumPy CPU) | — | 27.68 ms | 166.07 ms | **162.60 ms** | **-3.47 ms** |

*Definition: **Parses & Matches Schema (not execution accuracy)** checks only whether the output parses, passes the schema validator, and names a table that exists in the provided schema — not semantic correctness or execution equivalence. **Basic Parses & Matches Schema (not execution accuracy)** uses the same check restricted to `complexity == "basic"` (`basic SQL`). The two `100.00%` scores (`raw_dialect_accuracy` and `raw_issue_f1`) reflect 5-way dialect classification and 10-label anti-pattern detection over `1,500` held-out classification/validation samples (where syntax markers are keyword-separable), not SQL generation quality.*

### 6.2 Real SQLite Execution Accuracy (`micro_llm/execution_eval.py`)

To measure true end-to-end Text-to-SQL execution accuracy rather than structural parsing alone, [`micro_llm/execution_eval.py`](../micro_llm/execution_eval.py) generates SQL in pure-neural mode (`MicroSQLInferenceEngine`, greedy `temperature=0.0`, `max_new_tokens=96`), executes it read-only against shipped SQLite databases with timeout protection, and compares result sets against gold SQL:

- **Valid-execution rate**: fraction of evaluated queries whose generated SQL ran without error against the shipped SQLite file.
- **Execution match**: fraction of evaluated queries whose predicted and gold result sets are equal as multisets, compared order-sensitively only when the gold query has a top-level `ORDER BY`.

**Contamination Exclusion (Why Spider 1.0 dev is NOT used):** [`data/hf_cache/dataset_manifest.json`](../data/hf_cache/dataset_manifest.json) lists `richardr1126/spider-context-validation` at `1,034` rows, which is Spider 1.0's dev split (`1,034` questions) reformatted. Spider dev is therefore training data here; scoring on it would be contaminated, and `micro_llm/execution_eval.py` explicitly rejects Spider dev.

Instead, we evaluate on:
1. `birdsql/bird_mini_dev` — `500` SQLite questions from BIRD's dev split, disjoint from `xu3kev/BIRD-SQL-data-train`.
2. `KaggleDBQA` — `185` real-world Kaggle SQLite test questions from a source never seen during training (genuine zero-shot generalization).

Before scoring, both datasets were deduplicated against `data/hf_cache/dataset_manifest.json` (and all 12 indexed split/raw sources: `216,681` unique normalized SQL hashes and `223,820` unique normalized question hashes) by normalized SQL hash and normalized question hash — **`0` rows dropped on both**.

| Dataset | Source Relation | Dropped vs. Manifest | N (after dedupe) | Valid-Execution Rate | Execution Match | Dominant Error Modes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `birdsql/bird_mini_dev` | BIRD dev (disjoint from BIRD train) | 0 (`sql=0`, `q=0`) | 500 | **9.80%** (`49/500`) | **0.00%** (`0/500`; ordered `0/169`, multiset `0/331`) | `no_such_column` (192), `syntax_error` (140), `no_such_table` (58), other `OperationalError` (53) |
| `KaggleDBQA` | Unseen source (never trained on) | 0 (`sql=0`, `q=0`) | 185 | **13.51%** (`25/185`) | **0.00%** (`0/185`; ordered `0/87`, multiset `0/98`) | `syntax_error` (58), `no_such_column` (46), `no_such_table` (39), other `OperationalError` (12) |

This gap between **91.33% Parses & Matches Schema (not execution accuracy)** on synthetic/clean held-out prompts and **9.80%–13.51% valid-execution / 0.00% execution match** on real multi-table SQLite benchmarks (`birdsql/bird_mini_dev` and `KaggleDBQA`) demonstrates honestly what a `4.0M`-parameter, `256`-token causal model can and cannot do: it learns dialect syntax idioms and keyword-separable classification/validation reliably, but pure-neural execution-accurate Text-to-SQL on complex real-world schemas requires significantly larger capacity, longer context, and/or execution-guided verification.

---

## 7. Live Qualitative SQL Examples Across Dialects

All outputs below were generated directly from the final `MicroSQL-LM-4.0M-INT8-v2` checkpoint via `MicroSQLClient` (pure-NumPy CPU, greedy decoding `temperature=0.0`).

### 7.1 Multi-Dialect Classification, Risk Detection & Optimization (Live Probes)

| Dialect | Input SQL | Neural Dialect (Prob.) | Neural Flagged Risks | Neural Validity | Analyze Latency | Hybrid Optimized / Rewritten Output |
| :--- | :--- | :---: | :--- | :---: | ---: | :--- |
| **Oracle** | `SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC` | `oracle` (`1.0000`) | `select_star`, `oracle_rownum_order` | `1.0000` | `5.11 ms` | `SELECT order_id, customer_id, region, status, total_amount, order_date FROM orders ORDER BY total_amount DESC FETCH FIRST 10 ROWS ONLY` |
| **Teradata** | `LOCKING ROW FOR ACCESS SEL TOP 10 customer_id, total_amount FROM orders ORDER BY total_amount DESC` | `teradata` (`1.0000`) | `teradata_sel_or_lock` | `0.9996` | `5.85 ms` | Preserves Teradata access lock & formatted `SEL TOP 10` (`TD002` surfaced in review) |
| **MSSQL** | `SELECT TOP 5 emp_id, full_name, salary FROM employees WITH (NOLOCK) WHERE YEAR(hire_date) = 2024 ORDER BY salary DESC` | `mssql` (`1.0000`) | `non_sargable`, `mssql_nolock` | `1.0000` | `7.64 ms` | `SELECT TOP 5 emp_id, full_name, salary FROM employees WHERE (hire_date >= '2024-01-01' AND hire_date < '2025-01-01') ORDER BY salary DESC` |
| **MySQL** | `SELECT region, COUNT(*) AS order_cnt FROM orders WHERE status = 'completed' GROUP BY region ORDER BY order_cnt DESC LIMIT 10` | `mysql` (`0.9980`) | `[]` *(clean)* | `1.0000` | `7.15 ms` | Clean formatted MySQL query (zero anti-pattern rules triggered) |

Cross-dialect translation probe (`oracle -> mssql`):
```sql
-- Input (Oracle):
SELECT * FROM orders WHERE ROWNUM <= 10 ORDER BY total_amount DESC

-- Output (MSSQL via MicroSQLClient.translate):
SELECT TOP (10) *
FROM orders
ORDER BY total_amount DESC
```

### 7.2 Text-to-SQL Generation: Hybrid Grounded vs. Pure-Neural Modes

| Dialect | Natural-Language Prompt | Hybrid Mode Output (`MicroSQLClient(mode="hybrid")`) | Pure-Neural Draft Observation (`mode="neural"`) |
| :--- | :--- | :--- | :--- |
| **Oracle** | *"Show top 5 completed orders by total_amount descending"* | `SELECT order_id, customer_id, region, status, total_amount, order_date FROM orders WHERE status = 'COMPLETED' ORDER BY total_amount DESC FETCH FIRST 5 ROWS ONLY` | Natively emitted Oracle `FETCH FIRST 5 ROWS ONLY` and `DATE '2024-01-01'`, but inserted unrequested date-range predicates (`hybrid` caught this and grounded cleanly). |
| **Teradata** | *"Show top 10 customers with highest total_amount in EMEA"* | `SELECT TOP 10 a.order_id, a.customer_id, a.region, a.status, b.customer_name, b.tier FROM orders a INNER JOIN customers b ON a.customer_id = b.customer_id WHERE a.region = 'EMEA' ORDER BY a.total_amount DESC` | Natively used Teradata `SELECT TOP 10 ... ORDER BY ... DESC`; single-table prompt `"Show top 10 accounts by balance descending"` produced `SELECT TOP 10 account_id, customer_id, account_type, balance FROM accounts ORDER BY balance DESC` in `38.93 ms`. |
| **MSSQL** | *"Get top 5 employees ordered by salary descending"* | `SELECT TOP (5) ... FROM employees ORDER BY salary DESC` | Natively used MSSQL `SELECT TOP (5) emp_id, full_name, department_id, title FROM employees ORDER BY salary DESC` in `40.26 ms` (note `department_id` vs schema `dept_id` prior substitution). |
| **MySQL** | *"Count completed orders by region"* | `SELECT region, COUNT(*) AS record_count FROM orders WHERE status = 'COMPLETED' GROUP BY region ORDER BY record_count DESC` | Natively used MySQL `LIMIT`, while `hybrid` guaranteed exact `GROUP BY region` and `WHERE status = 'COMPLETED'` alignment. |

---

## 8. Honest Limitations & Engineering Tradeoffs

1. **4.0M Parameter Capacity & Schema-Prior Hallucination in Pure-Neural Mode**: With only `4.0M` parameters (`d_model=256`, `6` layers), the standalone causal decoder (`mode="neural"` or direct GGUF execution) reliably learns dialect idioms (`FETCH FIRST`, `TOP (N)`, `TOP N`, `LIMIT`, `DATE '...'`) and syntax, but on terse or multi-table prompts it can substitute common column names from its pretraining prior (e.g., `department_id` when the schema uses `dept_id`) or emit common training predicates (e.g., `order_date >= '2024-01-01'`). **Recommendation**: Use `mode="hybrid"` (`MicroSQLClient` / `MicroSQLLLMService` / `/v1` HTTP bridge) for production Text-to-SQL so the deterministic AST validator and schema grounding layer verify every table, column, literal, and row limit.
2. **256-Token Context Window (`max_seq_len = 256`)**: Prompt + compact schema hint + generated SQL must fit inside `256` tokens. Very large enterprise schemas (dozens of tables or wide column lists) should be pruned to the top 2–4 relevant tables before formatting `<|schema|>` (handled automatically by `_compact_schema_hint` in `micro_llm/service.py`).
3. **Basic vs. Complex SQL Tradeoff (Parses & Matches Schema vs. Execution Accuracy)**: Adding BIRD, Spider, and DuckDB multi-clause queries improved held-out **Parses & Matches Schema (not execution accuracy)** (`90.00% -> 91.33%`, `+1.33 pp`), completion token accuracy (`84.24% -> 87.37%`, `+3.13 pp`), and perplexity (`2.013 -> 1.694`), with a minor `-0.51 pp` dip on **Basic Parses & Matches Schema (not execution accuracy)** (`95.41% -> 94.90%`). However, as Section 6.2 shows, parsing and naming a valid schema table is far easier than producing semantically correct SQL: pure-neural execution match on real SQLite benchmarks (`birdsql/bird_mini_dev` and `KaggleDBQA`) is `0.00%` (`9.80%` and `13.51%` valid-execution rates).
4. **SELECT/Analytics Focus**: Public dataset filtering intentionally excludes destructive DDL/DML (`DROP`, `ALTER`, `TRUNCATE`, `INSERT`, `UPDATE`, `DELETE`) from generative training; DML safety detection is handled via the `missing_where_dml` classification head and deterministic guardrails in `sql_engine/` and `db_connectors/`.
5. **GGUF / Ollama / LM Studio Runtime Scope**: Standard `llama.cpp` GGUF files execute the causal Llama Transformer backbone only (`microsql.auxiliary_heads_omitted = true`). The 3 multi-task classification heads (`dialect_head`, `issue_head`, `validity_head`) and deterministic AST grounding run exclusively in the native pure-NumPy runtime (`MicroSQLClient` or the `/v1` OpenAI-compatible HTTP bridge). See [`docs/MODEL_USAGE_AND_LOCAL_DEPLOYMENT_GUIDE.md`](MODEL_USAGE_AND_LOCAL_DEPLOYMENT_GUIDE.md) for details.

---

## 9. Reproducibility Commands

```bash
# 1. Refresh & verify public SQL datasets + zero-leakage manifest (data/hf_cache/)
python -m micro_llm.public_datasets

# 2. Run multi-cycle curriculum training from v1 checkpoint (requires PyTorch)
python -m micro_llm.train --multicycle --output-dir models --cache-dir data/hf_cache

# 3. Export & verify GGUF v3 binary + Ollama Modelfile from final checkpoint
python -m micro_llm.export_gguf
python -m micro_llm.export_gguf --verify-only models/micro_sql_llm.gguf

# 4. Reproduce frozen held-out benchmark (pure NumPy only, zero PyTorch / zero FastAPI)
python -m micro_llm.evaluate --bench data/hf_cache/frozen_eval.json --model-dir models

# 5. Run SQLite execution accuracy evaluation (deduped vs dataset_manifest.json)
python -m micro_llm.execution_eval --dataset birdsql/bird_mini_dev --model-dir models --limit 500
python -m micro_llm.execution_eval --dataset kaggledbqa --model-dir models

# 6. Run full automated verification suite
python -m pytest -v
```
