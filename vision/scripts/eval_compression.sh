#!/usr/bin/env bash
# Evaluate a trained vision checkpoint under uniform (params) or energy truncation.
#
# Usage:
#   IMAGENET_ROOT=/path/to/imagenet bash scripts/eval_compression.sh <model_name> <model_path> <mode> [ratios...]
#
# Arguments:
#   model_name  resnet18 | resnet50 | vit_b_16 | vit_l_16
#   model_path  path to .pth checkpoint, or "original" for the pretrained timm checkpoint
#   mode        params (uniform truncation) | energy (singular-value energy truncation)
#   ratios      optional list of ratios; defaults to the paper's full sweep for the chosen mode
#
# Optional env vars:
#   RESULTS_DIR output directory for JSON files (default: ./results/<model_name>/<tag>/<mode>)
#   REG_METHOD  metadata label (default: custom)
#   REG_TAG     metadata tag (default: basename of model_path)
#   SEED        evaluation/calibration seed (default: 0)
set -euo pipefail

if [[ $# -lt 3 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VISION_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VISION_ROOT}"
export PYTHONPATH="${VISION_ROOT}:${PYTHONPATH:-}"
export TIMM_FUSED_ATTN=0
export PYTHONUNBUFFERED=1

IMAGENET_ROOT="${IMAGENET_ROOT:?Set IMAGENET_ROOT to an ImageNet directory containing train/ and val/}"
MODEL_NAME="$1"
MODEL_PATH="$2"
MODE="$3"
shift 3

if [[ $# -gt 0 ]]; then
  RATIOS=("$@")
elif [[ "${MODE}" == "params" ]]; then
  RATIOS=(1.0 0.95 0.9 0.8 0.7 0.6 0.5 0.4 0.3 0.2 0.1)
elif [[ "${MODE}" == "energy" ]]; then
  RATIOS=(1.0 0.99999 0.99998 0.99997 0.99996 0.99995 0.9999 0.9995 0.999 0.995 0.99 0.975 0.95 0.925 0.9 0.85 0.8 0.75 0.7)
else
  echo "Provide explicit ratios for mode '${MODE}' (or use 'params' or 'energy')." >&2
  exit 1
fi

DEFAULT_TAG="$(basename "${MODEL_PATH}" .pth)"
REG_METHOD="${REG_METHOD:-custom}"
REG_TAG="${REG_TAG:-${DEFAULT_TAG}}"
RESULTS_DIR="${RESULTS_DIR:-${VISION_ROOT}/results/${MODEL_NAME}/${REG_TAG}/${MODE}}"
SEED="${SEED:-0}"

mkdir -p "${RESULTS_DIR}"

for RATIO in "${RATIOS[@]}"; do
  echo "=== Evaluating ${MODEL_NAME} (${REG_TAG}) mode=${MODE} ratio=${RATIO} ==="
  python "${SCRIPT_DIR}/factorize_sweep.py" \
    --model_name "${MODEL_NAME}" \
    --model_path "${MODEL_PATH}" \
    --results_dir "${RESULTS_DIR}" \
    --train_dir "${IMAGENET_ROOT}/train" \
    --val_dir "${IMAGENET_ROOT}/val" \
    --batch_size_eval 256 \
    --batch_size_cache 128 \
    --calib_size 4096 \
    --mode "${MODE}" \
    --ratio "${RATIO}" \
    --seed "${SEED}" \
    --reg_method "${REG_METHOD}" \
    --reg_tag "${REG_TAG}"
done

echo "Results written to ${RESULTS_DIR}"
