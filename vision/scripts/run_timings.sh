#!/usr/bin/env bash
# Per-model vision training overhead benchmark.
# Runs 10 warmup steps + 300 timed steps for Baseline, SLORR-Hoyer (steps=6,8,10),
# SLORR-Hoyer-D (steps=6,8,10), LoRITa, and Q3R (ranks 0.01..0.15, intervals 5..300),
# repeated across REPS (default: 10 reps, 0..9), then prints the aggregated summary table.
#
# Usage:
#   IMAGENET_ROOT=/path/to/imagenet bash scripts/run_timings.sh <vit-b|resnet50|vit-l|resnet18|all>
#
# Optional env vars:
#   REPS         space-separated repetition indices (default: "0 1 2 3 4 5 6 7 8 9")
#   RESULTS_DIR  root output directory (default: ./results/imagenet-timings)
#   SEED         base seed (default: 0)
#   NUM_WORKERS  dataloader workers (default: 8)
set -euo pipefail

if [[ $# -lt 1 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VISION_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VISION_ROOT}"
export PYTHONPATH="${VISION_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

IMAGENET_ROOT="${IMAGENET_ROOT:?Set IMAGENET_ROOT to an ImageNet directory containing train/ and val/}"
RESULTS_DIR="${RESULTS_DIR:-${VISION_ROOT}/results/imagenet-timings}"
REPS="${REPS:-0 1 2 3 4 5 6 7 8 9}"
SEED="${SEED:-0}"
NUM_WORKERS="${NUM_WORKERS:-8}"

TARGET="$1"
case "${TARGET}" in
  all)      MODELS=(vit-b resnet50 vit-l resnet18) ;;
  vit-b|vit_b|vit_base_patch16_224)     MODELS=(vit-b) ;;
  resnet50|resnet50.tv_in1k)            MODELS=(resnet50) ;;
  vit-l|vit_l|vit_large_patch16_224)    MODELS=(vit-l) ;;
  resnet18)                             MODELS=(resnet18) ;;
  *)
    echo "Unsupported model '${TARGET}'. Expected: vit-b, resnet50, vit-l, resnet18, or all." >&2
    exit 1
    ;;
esac

for M in "${MODELS[@]}"; do
  case "${M}" in
    vit-b)    TIMM_NAME="vit_base_patch16_224" ;;
    resnet50) TIMM_NAME="resnet50.tv_in1k" ;;
    vit-l)    TIMM_NAME="vit_large_patch16_224" ;;
    resnet18) TIMM_NAME="resnet18" ;;
  esac
  OUT_DIR="${RESULTS_DIR}/${M}"
  mkdir -p "${OUT_DIR}"

  for REP in ${REPS}; do
    OUT_JSON="${OUT_DIR}/timing_rep${REP}_${M}.json"
    echo "=== [${M}] rep=${REP} -> ${OUT_JSON} ==="
    python "${SCRIPT_DIR}/timing_job.py" \
      --data "${IMAGENET_ROOT}" \
      --model_name "${TIMM_NAME}" \
      --out "${OUT_JSON}" \
      --rep "${REP}" \
      --seed "${SEED}" \
      --num_workers "${NUM_WORKERS}" \
      --pretrained
  done
done

echo
echo "=== Aggregated Overhead Table ==="
python "${SCRIPT_DIR}/timings_table.py" --benchmark models --results-dir "${RESULTS_DIR}" --mode appendix
