#!/usr/bin/env bash
# Pretrain a Llama or Qwen3 model with SLORR (or unregularized with lambda=0).
#
# Usage:
#   FINEWEB_ROOT=/path/to/fineweb-edu bash scripts/train_slorr.sh <model> <lambda> [variant] [optimizer]
#
# Arguments:
#   model      llama-135M | llama-135M-x4 | llama-135M-x8 | llama-560M | llama-1B | qwen3-135M
#   lambda     SLORR regularization strength (0 = unregularized baseline)
#   variant    hoyer | nuc | hoyer_svd | nuc_svd (default: hoyer)
#   optimizer  adamw | muon | soap | kron (default: adamw)
#
# Optional env vars:
#   LLM_WORK_DIR   output root for runs/ (default: ./outputs)
#   NUM_GPUS       GPUs for torchrun (default: 4 for 135M/qwen3-135M, 8 for 560M/1B)
#   MBS            per-device microbatch size (default: 32 for 135M, 12 for 560M, 16 for 1B)
#   PE_STEPS       Polar Express iterations (default: 6)
#   SEED           random seed (default: 6198)
#   COMPILE_MODE   per-block torch.compile mode (default: default; set "" to disable)
#   WANDB_MODE     W&B mode (default: disabled; set "online" to enable)
#   WANDB_PROJECT  W&B project when enabled (default: slorr-llm)
#   RUN_NAME       override run directory name
#   LR             override optimizer learning rate
#   SOAP_PF        SOAP precondition frequency (default: 40)
#   KRON_WD        Kron weight decay (default: 0.3)
set -euo pipefail

if [[ $# -lt 2 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LLM_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${LLM_ROOT}"
export PYTHONPATH="${LLM_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

export FINEWEB_ROOT="${FINEWEB_ROOT:?Set FINEWEB_ROOT to the prepared FineWeb-Edu directory}"
LLM_WORK_DIR="${LLM_WORK_DIR:-${LLM_ROOT}/outputs}"
WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_MODE

MODEL="$1"
SLORR_LAMBDA="$2"
VARIANT="${3:-hoyer}"
OPTIMIZER="${4:-adamw}"

case "${MODEL}" in
  llama-135M|llama-135M-x4|llama-135M-x8|qwen3-135M)
    DEFAULT_GPUS=4
    DEFAULT_MBS=32
    ;;
  llama-560M)
    DEFAULT_GPUS=8
    DEFAULT_MBS=12
    ;;
  llama-1B)
    DEFAULT_GPUS=8
    DEFAULT_MBS=16
    ;;
  *)
    echo "Unsupported model '${MODEL}'. Expected: llama-135M, llama-135M-x4, llama-135M-x8, llama-560M, llama-1B, or qwen3-135M." >&2
    exit 1
    ;;
esac

case "${VARIANT}" in
  hoyer|nuc|hoyer_svd|nuc_svd) ;;
  *)
    echo "Unsupported variant '${VARIANT}'. Expected: hoyer, nuc, hoyer_svd, or nuc_svd." >&2
    exit 1
    ;;
esac

CONFIG_FILE="configs/slorr/${MODEL}.yaml"
NUM_GPUS="${NUM_GPUS:-${DEFAULT_GPUS}}"
MBS="${MBS:-${DEFAULT_MBS}}"
PE_STEPS="${PE_STEPS:-6}"
SEED="${SEED:-6198}"
WANDB_PROJECT="${WANDB_PROJECT:-slorr-llm}"

DATA_PATH="${FINEWEB_ROOT}/train_tokenized"
DATA_FILES="[$(find "${DATA_PATH}" -name "*.npy" -type f | sort | tr '\n' ',' | sed 's/,$//')]"
if [[ "${DATA_FILES}" == "[]" ]]; then
  echo "Error: No .npy files found in ${DATA_PATH}. Run scripts/prepare_fineweb_edu.sh first." >&2
  exit 1
fi

OPTIM_ARGS=()
case "${OPTIMIZER}" in
  adamw)
    if [[ -n "${LR:-}" ]]; then
      OPTIM_ARGS+=("--optimizer.learning_rate=${LR}")
    fi
    ;;
  muon)
    MUON_LR="${LR:-0.01}"
    MUON_AUX_LR="${MUON_AUX_LR:-1e-3}"
    OPTIM_ARGS+=(
      --optimizer.name=muon
      --optimizer.learning_rate="${MUON_LR}"
      --optimizer.muon_aux_learning_rate="${MUON_AUX_LR}"
    )
    ;;
  soap)
    SOAP_LR="${LR:-0.003}"
    SOAP_PF="${SOAP_PF:-40}"
    OPTIM_ARGS+=(
      --optimizer.name=soap
      --optimizer.learning_rate="${SOAP_LR}"
      --optimizer.betas='[0.95,0.95]'
      --optimizer.soap_precondition_frequency="${SOAP_PF}"
    )
    ;;
  kron)
    KRON_LR="${LR:-0.0003}"
    KRON_WD="${KRON_WD:-0.3}"
    OPTIM_ARGS+=(
      --optimizer.name=kron
      --optimizer.learning_rate="${KRON_LR}"
      --optimizer.weight_decay="${KRON_WD}"
    )
    ;;
  *)
    echo "Unsupported optimizer '${OPTIMIZER}'. Expected: adamw, muon, soap, or kron." >&2
    exit 1
    ;;
esac

DEFAULT_RUN_NAME="slorr-${MODEL}-${OPTIMIZER}-${VARIANT}-l${SLORR_LAMBDA}-seed${SEED}"
RUN_NAME="${RUN_NAME:-${DEFAULT_RUN_NAME}}"
SAVE_FOLDER="${LLM_WORK_DIR}/runs/${RUN_NAME}"
mkdir -p "${SAVE_FOLDER}"

WANDB_ARGS=()
if [[ "${WANDB_MODE}" == "disabled" ]]; then
  WANDB_ARGS+=(--wandb=null)
else
  WANDB_ARGS+=(
    --wandb.name="${RUN_NAME}"
    --wandb.project="${WANDB_PROJECT}"
    --wandb.log_interval=10
  )
fi

COMPILE_MODE="${COMPILE_MODE-default}"
COMPILE_ARGS=()
if [[ -n "${COMPILE_MODE}" ]]; then
  COMPILE_ARGS=(--compile.mode="${COMPILE_MODE}")
fi

echo "Config: ${CONFIG_FILE} | Run: ${RUN_NAME} | GPUs: ${NUM_GPUS} | MBS: ${MBS}"
echo "Variant: ${VARIANT} | Lambda: ${SLORR_LAMBDA} | PE steps: ${PE_STEPS} | Optimizer: ${OPTIMIZER} | Seed: ${SEED}"

torchrun \
  --standalone \
  --nproc-per-node="${NUM_GPUS}" \
  ./scripts/train.py \
  "${CONFIG_FILE}" \
  --run_name="${RUN_NAME}" \
  --seed="${SEED}" \
  --save_folder="${SAVE_FOLDER}" \
  --device_train_microbatch_size="${MBS}" \
  --data.paths="${DATA_FILES}" \
  --console_log_interval=10 \
  --slorr.layer_filter='["transformer.blocks"]' \
  --slorr.slorr_lambda="${SLORR_LAMBDA}" \
  --slorr.variant="${VARIANT}" \
  --slorr.steps="${PE_STEPS}" \
  "${WANDB_ARGS[@]}" \
  "${COMPILE_ARGS[@]}" \
  "${OPTIM_ARGS[@]}"

echo "Done: ${SAVE_FOLDER}"
