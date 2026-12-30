#!/usr/bin/env bash
# Pretrain Llama-135M or Llama-560M with Q3R or LoRITa baselines.
#
# Usage:
#   FINEWEB_ROOT=/path/to/fineweb-edu bash scripts/train_baselines.sh <model> q3r <lambda> <target_rank> <refresh_steps>
#   FINEWEB_ROOT=/path/to/fineweb-edu bash scripts/train_baselines.sh <model> lorita <lorita_wd>
#
# Arguments:
#   model  llama-135M | llama-560M
#
# Optional env vars:
#   LLM_WORK_DIR   output root for runs/ (default: ./outputs)
#   NUM_GPUS       GPUs for torchrun (default: 4 for 135M, 8 for 560M)
#   MBS            per-device microbatch size (default: 32 for 135M, 12 for 560M)
#   SEED           random seed (default: 6198)
#   COMPILE_MODE   per-block torch.compile mode (default: default; set "" to disable)
#   WANDB_MODE     W&B mode (default: disabled)
#   WANDB_PROJECT  W&B project when enabled (default: slorr-llm)
#   RUN_NAME       override run directory name
set -euo pipefail

if [[ $# -lt 3 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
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
METHOD="$2"
shift 2

case "${MODEL}" in
  llama-135M) DEFAULT_GPUS=4; DEFAULT_MBS=32 ;;
  llama-560M) DEFAULT_GPUS=8; DEFAULT_MBS=12 ;;
  *)
    echo "Unsupported model '${MODEL}'. Expected: llama-135M or llama-560M." >&2
    exit 1
    ;;
esac

CONFIG_FILE="configs/slorr/${MODEL}.yaml"
NUM_GPUS="${NUM_GPUS:-${DEFAULT_GPUS}}"
MBS="${MBS:-${DEFAULT_MBS}}"
SEED="${SEED:-6198}"
WANDB_PROJECT="${WANDB_PROJECT:-slorr-llm}"

DATA_PATH="${FINEWEB_ROOT}/train_tokenized"
DATA_FILES="[$(find "${DATA_PATH}" -name "*.npy" -type f | sort | tr '\n' ',' | sed 's/,$//')]"
if [[ "${DATA_FILES}" == "[]" ]]; then
  echo "Error: No .npy files found in ${DATA_PATH}. Run scripts/prepare_fineweb_edu.sh first." >&2
  exit 1
fi

METHOD_ARGS=()
case "${METHOD}" in
  q3r)
    Q3R_LAMBDA="${1:?q3r requires <lambda> <target_rank> <refresh_steps>}"
    Q3R_TARGET_RANK="${2:?q3r requires <lambda> <target_rank> <refresh_steps>}"
    Q3R_STEPS="${3:?q3r requires <lambda> <target_rank> <refresh_steps>}"
    DEFAULT_RUN_NAME="q3r-${MODEL}-l${Q3R_LAMBDA}-tr${Q3R_TARGET_RANK}-s${Q3R_STEPS}-seed${SEED}"
    METHOD_ARGS+=(
      --no_pre_train_checkpoint=true
      --optimizer.name=adamq3r
      --optimizer.q3r_layer_filter='["transformer.blocks"]'
      --optimizer.q3r_lambda="${Q3R_LAMBDA}"
      --optimizer.q3r_target_rank="${Q3R_TARGET_RANK}"
      --optimizer.q3r_steps="${Q3R_STEPS}"
    )
    ;;
  lorita)
    LORITA_WD="${1:?lorita requires <lorita_wd>}"
    DEFAULT_RUN_NAME="lorita-${MODEL}-wd${LORITA_WD}-seed${SEED}"
    METHOD_ARGS+=(
      --no_pre_train_checkpoint=true
      --lorita.enabled=true
      --lorita.layer_filter='["transformer.blocks"]'
      --lorita.weight_decay="${LORITA_WD}"
      --lorita.merge_on_save=true
    )
    ;;
  *)
    echo "Unsupported method '${METHOD}'. Expected: q3r or lorita." >&2
    exit 1
    ;;
esac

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

echo "Config: ${CONFIG_FILE} | Run: ${RUN_NAME} | Method: ${METHOD} | GPUs: ${NUM_GPUS} | MBS: ${MBS}"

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
  "${WANDB_ARGS[@]}" \
  "${COMPILE_ARGS[@]}" \
  "${METHOD_ARGS[@]}"

echo "Done: ${SAVE_FOLDER}"
