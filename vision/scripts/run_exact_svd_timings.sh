#!/usr/bin/env bash
# Exact SVD vs Polar Express step-time benchmark on vision models.
# Benchmarks Baseline, SLORR-Hoyer (Polar Express, 6 steps), and exact SVD across
# ResNet-50, ViT-B/16, and ViT-L/16 for REPS (default: 3 reps, 0..2), then prints the summary.
#
# Usage:
#   IMAGENET_ROOT=/path/to/imagenet bash scripts/run_exact_svd_timings.sh [checkpoints_dir]
#
# Optional env vars:
#   REPS         space-separated repetition indices (default: "0 1 2")
#   RESULTS_DIR  output directory (default: ./results/imagenet-timings/exact-svd)
#   SEED         base seed (default: 0)
#   NUM_WORKERS  dataloader workers (default: 8)
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VISION_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VISION_ROOT}"
export PYTHONPATH="${VISION_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

IMAGENET_ROOT="${IMAGENET_ROOT:?Set IMAGENET_ROOT to an ImageNet directory containing train/ and val/}"
CKPT_DIR="${1:-}"
RESULTS_DIR="${RESULTS_DIR:-${VISION_ROOT}/results/imagenet-timings/exact-svd}"
REPS="${REPS:-0 1 2}"
SEED="${SEED:-0}"
NUM_WORKERS="${NUM_WORKERS:-8}"

mkdir -p "${RESULTS_DIR}"

EXTRA_ARGS=()
if [[ -n "${CKPT_DIR}" ]]; then
  EXTRA_ARGS+=(--checkpoints_dir "${CKPT_DIR}")
fi

for REP in ${REPS}; do
  OUT_JSON="${RESULTS_DIR}/timing_exact_svd_rep${REP}.json"
  echo "=== [exact-svd] rep=${REP} -> ${OUT_JSON} ==="
  python "${SCRIPT_DIR}/exact_svd_timing_job.py" \
    --data "${IMAGENET_ROOT}" \
    --out "${OUT_JSON}" \
    --rep "${REP}" \
    --seed "${SEED}" \
    --num_workers "${NUM_WORKERS}" \
    "${EXTRA_ARGS[@]}"
done

echo
echo "=== Aggregated Exact-SVD vs Polar Express Step Times ==="
python "${SCRIPT_DIR}/timings_table.py" --benchmark exact_svd --results-dir "${RESULTS_DIR}"
