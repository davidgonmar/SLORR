#!/usr/bin/env bash
# Compress an exported hf_olmo model with SVD-LLM (whitening) or plain SVD and evaluate
# FineWeb-Edu perplexity (and optionally lm-eval zero-shot downstream accuracy).
#
# Usage:
#   FINEWEB_ROOT=/path/to/fineweb-edu bash scripts/compress_and_eval.sh <hf_model_dir> <whitening|plain> [ratios...]
#
# If no ratios are given, sweeps: 1.0 0.9 0.8 0.7 0.6 0.5 0.4 0.3 0.2 0.1
#
# Optional env vars:
#   LLM_WORK_DIR                output root for caches and compressed .pt files (default: ./outputs)
#   RESULTS_DIR                 output root for JSON eval results (default: ./results/svdllm/<run_name>)
#   DOWNSTREAM_EVAL             set to 1 to also run lm-eval zero-shot tasks (default: 0)
#   DOWNSTREAM_EVAL_BATCH_SIZE  lm-eval batch size (default: 16)
#   PPL_BATCH_SIZE              perplexity batch size (default: 16)
#   MODEL_SEQ_LEN               sequence length (default: 1024)
#   WHITENING_NSAMPLES          calibration samples for whitening (default: 256)
#   REBUILD_CACHE               set to 1 to force recomputing the whitening cache (default: 0)
set -euo pipefail

if [[ $# -lt 2 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LLM_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SVDLLM_ROOT="${LLM_ROOT}/SVD-LLM"

export FINEWEB_ROOT="${FINEWEB_ROOT:?Set FINEWEB_ROOT to the prepared FineWeb-Edu directory}"
export PYTHONPATH="${SVDLLM_ROOT}:${LLM_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

HF_MODEL_DIR="$(readlink -f "$1")"
COMPRESSION_TYPE="$2"
shift 2

if [[ "${COMPRESSION_TYPE}" != "whitening" && "${COMPRESSION_TYPE}" != "plain" ]]; then
  echo "Error: compression type must be 'whitening' or 'plain', got '${COMPRESSION_TYPE}'." >&2
  exit 1
fi

if [[ $# -gt 0 ]]; then
  RATIOS=("$@")
else
  RATIOS=(1.0 0.9 0.8 0.7 0.6 0.5 0.4 0.3 0.2 0.1)
fi

LLM_WORK_DIR="${LLM_WORK_DIR:-${LLM_ROOT}/outputs}"
RUN_NAME="$(basename "${HF_MODEL_DIR}")"
MODEL_FILE_STEM="$(echo "${HF_MODEL_DIR}" | sed 's|/|_|g; s|-|_|g')"
RESULTS_ROOT="${RESULTS_DIR:-${LLM_ROOT}/results/svdllm/${RUN_NAME}}"
DOWNSTREAM_EVAL="${DOWNSTREAM_EVAL:-0}"
DOWNSTREAM_EVAL_BATCH_SIZE="${DOWNSTREAM_EVAL_BATCH_SIZE:-16}"
PPL_BATCH_SIZE="${PPL_BATCH_SIZE:-16}"
MODEL_SEQ_LEN="${MODEL_SEQ_LEN:-1024}"
WHITENING_NSAMPLES="${WHITENING_NSAMPLES:-256}"
REBUILD_CACHE="${REBUILD_CACHE:-0}"

cd "${SVDLLM_ROOT}"

# Build whitening cache once if needed
if [[ "${COMPRESSION_TYPE}" == "whitening" ]]; then
  CACHE_DIR="${LLM_WORK_DIR}/svdllm/${RUN_NAME}/cache"
  mkdir -p "${CACHE_DIR}"
  WHITENING_PATH="${CACHE_DIR}/${MODEL_FILE_STEM}_whitening_fineweb_edu_${WHITENING_NSAMPLES}.pt"
  if [[ ! -f "${WHITENING_PATH}" || "${REBUILD_CACHE}" == "1" ]]; then
    echo "=== Building whitening cache: ${WHITENING_PATH} ==="
    rm -f "${WHITENING_PATH}"
    python ./SVDLLM.py \
      --model "${HF_MODEL_DIR}" \
      --mode whitening \
      --dataset fineweb_edu \
      --whitening_nsamples "${WHITENING_NSAMPLES}" \
      --model_seq_len "${MODEL_SEQ_LEN}" \
      --save_path "${CACHE_DIR}" \
      --DEV cuda
  else
    echo "=== Reusing whitening cache: ${WHITENING_PATH} ==="
  fi
fi

for KEEP_RATIO in "${RATIOS[@]}"; do
  if [[ "${COMPRESSION_TYPE}" == "whitening" ]]; then
    RATIO_SUBDIR="keep_${KEEP_RATIO}"
    COMPRESSED_FILE="${LLM_WORK_DIR}/svdllm/${RUN_NAME}/${RATIO_SUBDIR}/${MODEL_FILE_STEM}_whitening_only_${KEEP_RATIO}.pt"
  else
    RATIO_SUBDIR="plain_keep_${KEEP_RATIO}"
    COMPRESSED_FILE="${LLM_WORK_DIR}/svdllm/${RUN_NAME}/${RATIO_SUBDIR}/${MODEL_FILE_STEM}_plain_svd_${KEEP_RATIO}.pt"
  fi

  OUTPUT_DIR="${LLM_WORK_DIR}/svdllm/${RUN_NAME}/${RATIO_SUBDIR}"
  RATIO_RESULTS_DIR="${RESULTS_ROOT}/${RATIO_SUBDIR}"
  RESULTS_JSON="${RATIO_RESULTS_DIR}/results.json"
  mkdir -p "${OUTPUT_DIR}" "${RATIO_RESULTS_DIR}"

  rm -f "${COMPRESSED_FILE}" "${OUTPUT_DIR}/compressed.pt"
  echo "=== Compressing ${RUN_NAME} (${COMPRESSION_TYPE}, keep_ratio=${KEEP_RATIO}) ==="
  if [[ "${COMPRESSION_TYPE}" == "whitening" ]]; then
    python ./SVDLLM.py \
      --model "${HF_MODEL_DIR}" \
      --mode svd-llm \
      --ratio "${KEEP_RATIO}" \
      --model_seq_len "${MODEL_SEQ_LEN}" \
      --save_path "${OUTPUT_DIR}" \
      --whitening_mat_path "${WHITENING_PATH}" \
      --DEV cuda
  else
    python ./SVDLLM.py \
      --model "${HF_MODEL_DIR}" \
      --mode svd \
      --ratio "${KEEP_RATIO}" \
      --model_seq_len "${MODEL_SEQ_LEN}" \
      --save_path "${OUTPUT_DIR}" \
      --DEV cuda
  fi

  ln -sfn "$(basename "${COMPRESSED_FILE}")" "${OUTPUT_DIR}/compressed.pt"

  EVAL_CMD=(
    python "${SCRIPT_DIR}/model_eval.py"
    --model-path "${COMPRESSED_FILE}"
    --datasets fineweb_edu
    --model-seq-len "${MODEL_SEQ_LEN}"
    --batch-size "${PPL_BATCH_SIZE}"
    --output-json "${RESULTS_JSON}"
    --device cuda
  )
  if [[ "${DOWNSTREAM_EVAL}" == "1" ]]; then
    EVAL_CMD+=(--run-downstream --downstream-batch-size "${DOWNSTREAM_EVAL_BATCH_SIZE}")
  fi

  echo "=== Evaluating ${COMPRESSED_FILE} ==="
  "${EVAL_CMD[@]}"
done

echo "Done: results written under ${RESULTS_ROOT}"
