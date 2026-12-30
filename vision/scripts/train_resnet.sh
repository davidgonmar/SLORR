#!/usr/bin/env bash
# Continued training of pretrained ResNet-50 (30 epochs) or pretraining of ResNet-18 from scratch (110 epochs) on ImageNet-1K.
#
# Usage:
#   IMAGENET_ROOT=/path/to/imagenet bash scripts/train_resnet.sh <model> <method> <strength> [lr] [q3r_target_rank]
#
# Arguments:
#   model           resnet50 (pretrained, 30 epochs, default lr=5e-5)
#                   resnet18 (from scratch, 110 epochs, default lr=1e-3)
#   method          slorr_hoyer | slorr_nuc | slorr_hoyer_d | q3r | lorita
#   strength        regularization lambda (or LoRITa weight decay; use 0 for unregularized)
#   lr              learning rate (optional; uses paper default per model)
#   q3r_target_rank Q3R target rank ratio (required when method=q3r, e.g. 0.05)
#
# Optional env vars:
#   OUTPUT_DIR      output directory (default: ./outputs)
#   PE_STEPS        Polar Express iterations (default: 6)
#   PE_EXACT        set to 1 to use exact SVD instead of Polar Express (default: 0)
#   SEED            random seed (default: 42)
#   EPOCHS          override epochs (default: 30 for resnet50, 110 for resnet18)
#   BATCH_SIZE      override batch size (default: 1024)
#   NUM_WORKERS     dataloader workers (default: 8)
#   WANDB_MODE      W&B mode (default: disabled)
#   WANDB_PROJECT   W&B project name (default: slorr-vision)
set -euo pipefail

if [[ $# -lt 3 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VISION_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VISION_ROOT}"
export PYTHONPATH="${VISION_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

IMAGENET_ROOT="${IMAGENET_ROOT:?Set IMAGENET_ROOT to an ImageNet directory containing train/ and val/}"
MODEL_KEY="$1"
METHOD_RAW="$2"
STRENGTH="$3"
LR="${4:-}"
Q3R_TARGET_RANK="${5:-}"

PRETRAINED_ARGS=()
case "${MODEL_KEY}" in
  resnet50)
    MODEL_NAME="resnet50"
    DEFAULT_EPOCHS=30
    DEFAULT_LR="5e-5"
    PRETRAINED_ARGS+=(--pretrained)
    ;;
  resnet18)
    MODEL_NAME="resnet18"
    DEFAULT_EPOCHS=110
    DEFAULT_LR="1e-3"
    ;;
  *)
    echo "Unsupported model '${MODEL_KEY}'. Expected resnet50 or resnet18." >&2
    exit 1
    ;;
esac

case "${METHOD_RAW}" in
  slorr_hoyer|slorr)           METHOD="slorr" ;;
  slorr_nuc)                   METHOD="slorr_nuc" ;;
  slorr_hoyer_d|slorr_decoup)  METHOD="slorr_decoup" ;;
  q3r)                         METHOD="q3r" ;;
  lorita)                      METHOD="lorita" ;;
  *)
    echo "Unsupported method '${METHOD_RAW}'. Expected slorr_hoyer, slorr_nuc, slorr_hoyer_d, q3r, or lorita." >&2
    exit 1
    ;;
esac

LR="${LR:-${DEFAULT_LR}}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
EPOCHS="${EPOCHS:-${DEFAULT_EPOCHS}}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
PE_STEPS="${PE_STEPS:-6}"
PE_EXACT="${PE_EXACT:-0}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-8}"
OUTPUT_DIR="${OUTPUT_DIR:-${VISION_ROOT}/outputs}"
WANDB_PROJECT="${WANDB_PROJECT:-slorr-vision}"

EXTRA_ARGS=()
RUN_TAG="${MODEL_NAME}_${METHOD_RAW}_s${STRENGTH}_lr${LR}_seed${SEED}"
case "${METHOD}" in
  slorr|slorr_nuc)
    EXTRA_ARGS+=(--slorr_lambda "${STRENGTH}" --pe_steps "${PE_STEPS}")
    if [[ "${PE_EXACT}" == "1" ]]; then
      EXTRA_ARGS+=(--pe_exact)
      RUN_TAG="${RUN_TAG}_exactsvd"
    elif [[ "${PE_STEPS}" != "6" ]]; then
      RUN_TAG="${RUN_TAG}_pe${PE_STEPS}"
    fi
    ;;
  slorr_decoup)
    EXTRA_ARGS+=(--slorr_lambda "${STRENGTH}" --pe_steps "${PE_STEPS}")
    ;;
  q3r)
    if [[ -z "${Q3R_TARGET_RANK}" ]]; then
      echo "Method 'q3r' requires a 5th positional argument: <q3r_target_rank> (e.g. 0.05)." >&2
      exit 1
    fi
    EXTRA_ARGS+=(--q3r_lambda "${STRENGTH}" --q3r_target_rank "${Q3R_TARGET_RANK}")
    RUN_TAG="${MODEL_NAME}_q3r_l${STRENGTH}_r${Q3R_TARGET_RANK}_lr${LR}_seed${SEED}"
    ;;
  lorita)
    EXTRA_ARGS+=(--lorita_wd "${STRENGTH}")
    ;;
esac

SAVE_PATH="${SAVE_PATH:-${OUTPUT_DIR}/${MODEL_NAME}/${RUN_TAG}.pth}"
mkdir -p "$(dirname "${SAVE_PATH}")"

python "${SCRIPT_DIR}/train_reg_resnet.py" \
  --data "${IMAGENET_ROOT}" \
  --model_name "${MODEL_NAME}" \
  --method "${METHOD}" \
  --batch_size "${BATCH_SIZE}" \
  --num_workers "${NUM_WORKERS}" \
  --epochs "${EPOCHS}" \
  --lr "${LR}" \
  --wd "${WEIGHT_DECAY}" \
  --seed "${SEED}" \
  --save_path "${SAVE_PATH}" \
  --wandb_name "${RUN_TAG}" \
  --wandb_project "${WANDB_PROJECT}" \
  "${PRETRAINED_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"
