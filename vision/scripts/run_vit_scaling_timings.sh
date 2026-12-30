#!/usr/bin/env bash
# ViT-T to ViT-H scaling overhead benchmark.
# Benchmarks all 10 ViT sizes (5.7M to 632.2M params) for Baseline, SLORR-Hoyer (steps=6),
# LoRITa, and Q3R (intervals 5, 20, 50, 100, 300), repeated across REPS (default: 10 reps, 0..9),
# then prints the aggregated scaling summary table.
#
# Usage:
#   IMAGENET_ROOT=/path/to/imagenet bash scripts/run_vit_scaling_timings.sh
#
# Optional env vars:
#   REPS         space-separated repetition indices (default: "0 1 2 3 4 5 6 7 8 9")
#   RESULTS_DIR  output directory (default: ./results/imagenet-timings/vit-gradual)
#   SEED         base seed (default: 0)
#   NUM_WORKERS  dataloader workers (default: 8)
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VISION_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VISION_ROOT}"
export PYTHONPATH="${VISION_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

IMAGENET_ROOT="${IMAGENET_ROOT:?Set IMAGENET_ROOT to an ImageNet directory containing train/ and val/}"
RESULTS_DIR="${RESULTS_DIR:-${VISION_ROOT}/results/imagenet-timings/vit-gradual}"
REPS="${REPS:-0 1 2 3 4 5 6 7 8 9}"
SEED="${SEED:-0}"
NUM_WORKERS="${NUM_WORKERS:-8}"

mkdir -p "${RESULTS_DIR}"

for REP in ${REPS}; do
  OUT_JSON="${RESULTS_DIR}/timing_gradual_rep${REP}_vit.json"
  echo "=== [vit-gradual] rep=${REP} -> ${OUT_JSON} ==="
  python "${SCRIPT_DIR}/vit_gradual_timing_job.py" \
    --data "${IMAGENET_ROOT}" \
    --out_vit "${OUT_JSON}" \
    --rep "${REP}" \
    --seed "${SEED}" \
    --num_workers "${NUM_WORKERS}"
done

echo
echo "=== Aggregated ViT Scaling Overhead ==="
python "${SCRIPT_DIR}/timings_table.py" --benchmark vit_scaling --results-dir "${RESULTS_DIR}"
