#!/usr/bin/env bash
# One-command full-corpus 12.6M / 1024-ctx pretraining & evaluation on Apple M5 Pro (24 GB MPS).
set -euo pipefail

PYTHON="${PYTHON:-python3}"

# 1. Verify native arm64 Apple Silicon Python & PyTorch MPS
ARCH="$("$PYTHON" -c 'import platform; print(platform.machine())')"
if [[ "$ARCH" != "arm64" ]]; then
  echo "ERROR: Expected native arm64 Python on Apple Silicon, got '$ARCH' (check Rosetta)." >&2
  exit 1
fi

"$PYTHON" - <<'PY'
import sys, torch
print(f"PyTorch: {torch.__version__} | MPS available: {torch.backends.mps.is_available()}")
if not torch.backends.mps.is_available():
    print("ERROR: PyTorch MPS backend unavailable. Install native arm64 torch>=2.6.", file=sys.stderr)
    sys.exit(1)
PY

# 2. Verify required datasets are extracted
REQUIRED=(
  "data/hf_cache/train.jsonl"
  "data/hf_cache/val.jsonl"
  "data/generated/synthetic_verified_v1.jsonl"
  "data/generated/real_train_verified_v1.jsonl"
  "data/generated/preference_pairs_v2.jsonl"
)
for f in "${REQUIRED[@]}"; do
  if [[ ! -f "$f" ]]; then
    echo "ERROR: Missing $f — extract train_bundle_m5.tar.gz in repo root first." >&2
    exit 1
  fi
done

# 3. Run Chinchilla-optimal full-corpus pretraining under caffeinate (prevents macOS sleep)
echo "=== Starting MicroSQL-LM-12.6M-1024-INT8 on Apple M5 Pro (MPS bf16) ==="
caffeinate -i "$PYTHON" -m micro_llm.train_capacity12m \
  --preset m5-full \
  --device mps \
  --amp bf16 \
  --output-dir models/exp_12m_1024 \
  --save-sft-dir models/exp_12m_1024_sft \
  --resume \
  --no-gguf

# 4. Run full pure-NumPy head-to-head evaluations (zero cherry-picking)
mkdir -p data/eval_cache
echo "=== Evaluating 12.6M/1024 on frozen_eval, fixture CI gate, KaggleDBQA & BIRD mini-dev ==="
"$PYTHON" -m micro_llm.evaluate \
  --bench data/hf_cache/frozen_eval.json \
  --model-dir models/exp_12m_1024 \
  --output data/eval_cache/frozen_eval_12m_m5.json

"$PYTHON" -m evals.runner \
  --mode hybrid \
  --model-dir models/exp_12m_1024 \
  --ci-gate \
  --output data/eval_cache/team_eval_12m_m5.json

"$PYTHON" -m micro_llm.execution_eval \
  --dataset kaggledbqa \
  --model-dir models/exp_12m_1024 \
  --mode neural \
  --no-constrained \
  --max-new-tokens 160 \
  --output data/eval_cache/kaggledbqa_12m_m5_unconstrained.json

"$PYTHON" -m micro_llm.execution_eval \
  --dataset kaggledbqa \
  --model-dir models/exp_12m_1024 \
  --mode neural \
  --constrained \
  --max-new-tokens 160 \
  --output data/eval_cache/kaggledbqa_12m_m5_constrained.json

"$PYTHON" -m micro_llm.execution_eval \
  --dataset birdsql/bird_mini_dev \
  --model-dir models/exp_12m_1024 \
  --mode neural \
  --limit 500 \
  --no-constrained \
  --max-new-tokens 160 \
  --output data/eval_cache/bird_mini_dev_12m_m5_unconstrained.json

"$PYTHON" -m micro_llm.execution_eval \
  --dataset birdsql/bird_mini_dev \
  --model-dir models/exp_12m_1024 \
  --mode neural \
  --limit 500 \
  --constrained \
  --max-new-tokens 160 \
  --output data/eval_cache/bird_mini_dev_12m_m5_constrained.json

echo "=== Done! Results saved under models/exp_12m_1024/ and data/eval_cache/*_m5*.json ==="
