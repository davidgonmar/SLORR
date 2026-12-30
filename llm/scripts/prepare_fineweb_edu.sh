#!/usr/bin/env bash
# Stream and tokenize FineWeb-Edu (sample-100BT) with the t5-base tokenizer into:
#   - train_tokenized/*.npy  (uint16 memmap shards for OLMo training)
#   - val_tokenized/*.npy    (validation shards for in-training eval)
#   - val_hf/                (HF Dataset for post-compression PPL eval)
#   - calib_hf/              (HF Dataset for SVD-LLM whitening calibration)
#
# Usage:
#   FINEWEB_ROOT=/path/to/fineweb-edu bash scripts/prepare_fineweb_edu.sh
#
# Optional env vars:
#   MAX_TRAIN_TOKENS  stop after this many train tokens (default: 40000000000 = 40B;
#                     ~3B is enough for 135M, ~12B for 560M, ~22B for 1B/135M-x8)
#   VAL_DOCS          held-out validation documents (default: 25000)
#   CALIB_DOCS        held-out calibration documents (default: 25000)
#   TOKENIZER         tokenizer id (default: t5-base)
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LLM_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${LLM_ROOT}"
export PYTHONPATH="${LLM_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

OUTPUT_DIR="${FINEWEB_ROOT:?Set FINEWEB_ROOT to the target data directory}"
TOKENIZER="${TOKENIZER:-t5-base}"
VAL_DOCS="${VAL_DOCS:-25000}"
CALIB_DOCS="${CALIB_DOCS:-25000}"
MAX_TRAIN_TOKENS="${MAX_TRAIN_TOKENS:-40000000000}"

python "${SCRIPT_DIR}/prepare_data/stream_and_tokenize_fineweb_edu.py" \
  --output-dir "${OUTPUT_DIR}" \
  --tokenizer "${TOKENIZER}" \
  --val-docs "${VAL_DOCS}" \
  --calib-docs "${CALIB_DOCS}" \
  --max-train-tokens "${MAX_TRAIN_TOKENS}"
