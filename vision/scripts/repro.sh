#!/usr/bin/env bash
# Reproduce the vision training, ablation, compression evaluation, and timing runs from the paper.
#
# Usage:
#   IMAGENET_ROOT=/path/to/imagenet bash scripts/repro.sh [--dry-run] <target>
#
# Targets:
#   vit_b      All ViT-B/16 continued-training runs (66 runs: lr 1e-5 and 5e-5)
#   vit_l      All ViT-L/16 continued-training runs (21 runs)
#   resnet50   All ResNet-50 continued-training runs (44 runs)
#   resnet18   All ResNet-18 from-scratch pretraining runs (38 runs)
#   ablations  Exact-SVD, Polar Express steps, Q3R refresh interval, and seed sweeps
#   eval       Uniform (params) and energy compression eval on saved checkpoints + pretrained models
#   timings    Per-model, ViT-scaling, and exact-SVD overhead benchmarks
#   all        Run all training, ablation, eval, and timing targets sequentially
#
# Options / env vars:
#   --dry-run      Print commands without running them (also DRY_RUN=1)
#   OUTPUT_DIR     Checkpoint root directory (default: ./outputs)
#   IMAGENET_ROOT  ImageNet root containing train/ and val/ (required unless --dry-run)
set -euo pipefail

DRY_RUN="${DRY_RUN:-0}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) break ;;
  esac
done

if [[ $# -lt 1 ]]; then
  sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

TARGET="$1"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VISION_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${VISION_ROOT}"
OUTPUT_DIR="${OUTPUT_DIR:-${VISION_ROOT}/outputs}"

if [[ "${DRY_RUN}" != "1" ]]; then
  : "${IMAGENET_ROOT:?Set IMAGENET_ROOT to an ImageNet directory containing train/ and val/}"
fi

run_cmd() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

run_vit_b() {
  # Unregularized baselines (lr 1e-5 and 5e-5)
  for lr in 1e-5 5e-5; do
    run_cmd bash scripts/train_vit.sh vit_b slorr_hoyer 0 "${lr}"
  done

  # Q3R (lr=1e-5)
  for pair in \
    "1 0.05" "2 0.05" "3 0.05" "5 0.05" \
    "1 0.1" "2 0.1" "3 0.1" "5 0.1" \
    "0.01 0.15" "1 0.15" "3 0.15" \
    "2 0.2" "3 0.2"; do
    read -r lam rank <<< "${pair}"
    run_cmd bash scripts/train_vit.sh vit_b q3r "${lam}" 1e-5 "${rank}"
  done

  # Q3R (lr=5e-5)
  for pair in \
    "3 0.05" "5 0.05" "8 0.05" "10 0.05" \
    "3 0.1" "5 0.1" \
    "3 0.15" "5 0.15" \
    "3 0.2" "5 0.2"; do
    read -r lam rank <<< "${pair}"
    run_cmd bash scripts/train_vit.sh vit_b q3r "${lam}" 5e-5 "${rank}"
  done

  # LoRITa (lr 1e-5 and 5e-5)
  for lr in 1e-5 5e-5; do
    for wd in 0.0001 0.001 0.01 0.05 0.3 0.5 1; do
      run_cmd bash scripts/train_vit.sh vit_b lorita "${wd}" "${lr}"
    done
  done

  # SLORR-Nuc
  for lam in 0.001 0.002 0.003; do
    run_cmd bash scripts/train_vit.sh vit_b slorr_nuc "${lam}" 1e-5
  done
  for lam in 0.0001 0.0002 0.0005 0.001; do
    run_cmd bash scripts/train_vit.sh vit_b slorr_nuc "${lam}" 5e-5
  done

  # SLORR-Hoyer
  for lam in 0.0002 0.0005 0.001 0.002 0.003 0.005; do
    run_cmd bash scripts/train_vit.sh vit_b slorr_hoyer "${lam}" 1e-5
  done
  for lam in 0.0002 0.0005 0.0007 0.001 0.00125; do
    run_cmd bash scripts/train_vit.sh vit_b slorr_hoyer "${lam}" 5e-5
  done

  # SLORR-Hoyer-D
  for lam in 0.25 0.5 1 2; do
    run_cmd bash scripts/train_vit.sh vit_b slorr_hoyer_d "${lam}" 1e-5
  done
  for lam in 0.1 0.25 0.5 1 3; do
    run_cmd bash scripts/train_vit.sh vit_b slorr_hoyer_d "${lam}" 5e-5
  done
}

run_vit_l() {
  # Unregularized baseline
  run_cmd bash scripts/train_vit.sh vit_l slorr_hoyer 0 1e-5

  # LoRITa
  for wd in 0.0001 0.001 0.01 0.05 0.3 1; do
    run_cmd bash scripts/train_vit.sh vit_l lorita "${wd}" 1e-5
  done

  # SLORR-Nuc
  for lam in 0.00002 0.00005 0.0002 0.001; do
    run_cmd bash scripts/train_vit.sh vit_l slorr_nuc "${lam}" 1e-5
  done

  # SLORR-Hoyer
  for lam in 0.00005 0.0002 0.0005 0.001 0.0015; do
    run_cmd bash scripts/train_vit.sh vit_l slorr_hoyer "${lam}" 1e-5
  done

  # SLORR-Hoyer-D
  for lam in 1 2 5 8 10; do
    run_cmd bash scripts/train_vit.sh vit_l slorr_hoyer_d "${lam}" 1e-5
  done
}

run_resnet50() {
  # Unregularized baseline
  run_cmd bash scripts/train_resnet.sh resnet50 slorr_hoyer 0

  # Q3R
  for pair in \
    "8 0.0025" "20 0.0025" \
    "8 0.01" "20 0.01" \
    "5 0.025" "8 0.025" \
    "1 0.05" "2 0.05" "3 0.05" "5 0.05" "8 0.05" "12 0.05" "20 0.05" \
    "1 0.1" "2 0.1" \
    "0.01 0.15" "1 0.15" \
    "2 0.2"; do
    read -r lam rank <<< "${pair}"
    run_cmd bash scripts/train_resnet.sh resnet50 q3r "${lam}" 5e-5 "${rank}"
  done

  # LoRITa
  for wd in 0.00001 0.0001 0.001 0.01 0.05 0.3 0.5; do
    run_cmd bash scripts/train_resnet.sh resnet50 lorita "${wd}"
  done

  # SLORR-Nuc
  for lam in 0.0002 0.0005 0.001 0.002 0.003 0.005; do
    run_cmd bash scripts/train_resnet.sh resnet50 slorr_nuc "${lam}"
  done

  # SLORR-Hoyer
  for lam in 0.0002 0.0005 0.001 0.002 0.003 0.005; do
    run_cmd bash scripts/train_resnet.sh resnet50 slorr_hoyer "${lam}"
  done

  # SLORR-Hoyer-D
  for lam in 0.1 0.25 0.5 1 1.5 2; do
    run_cmd bash scripts/train_resnet.sh resnet50 slorr_hoyer_d "${lam}"
  done
}

run_resnet18() {
  # Unregularized baseline
  run_cmd bash scripts/train_resnet.sh resnet18 slorr_hoyer 0

  # Q3R
  for pair in \
    "1 0.0025" \
    "1 0.01" "5 0.01" \
    "1 0.025" "5 0.025" \
    "1 0.05" "2 0.05" "5 0.05" \
    "2 0.1" \
    "0.01 0.15" \
    "2 0.2"; do
    read -r lam rank <<< "${pair}"
    run_cmd bash scripts/train_resnet.sh resnet18 q3r "${lam}" 1e-3 "${rank}"
  done

  # LoRITa
  for wd in 0.0001 0.001 0.01 0.05 0.3 0.5 1; do
    run_cmd bash scripts/train_resnet.sh resnet18 lorita "${wd}"
  done

  # SLORR-Nuc
  for lam in 0.00001 0.00005 0.0001 0.0005 0.001; do
    run_cmd bash scripts/train_resnet.sh resnet18 slorr_nuc "${lam}"
  done

  # SLORR-Hoyer
  for lam in 0.0002 0.0005 0.001 0.002 0.005 0.007 0.01; do
    run_cmd bash scripts/train_resnet.sh resnet18 slorr_hoyer "${lam}"
  done

  # SLORR-Hoyer-D
  for lam in 0.05 0.1 0.3 0.5 1 5 10; do
    run_cmd bash scripts/train_resnet.sh resnet18 slorr_hoyer_d "${lam}"
  done
}

run_ablations() {
  # Exact SVD vs Polar Express (ResNet-50)
  for lam in 0.002 0.0005; do
    run_cmd env PE_EXACT=1 bash scripts/train_resnet.sh resnet50 slorr_hoyer "${lam}"
  done
  for lam in 0.002 0.001; do
    run_cmd env PE_EXACT=1 bash scripts/train_resnet.sh resnet50 slorr_nuc "${lam}"
  done

  # Polar Express iteration sweep (ViT-B/16, lambda=0.002)
  for t in 1 2 4 6 8 10; do
    run_cmd env PE_STEPS="${t}" bash scripts/train_vit.sh vit_b slorr_hoyer 0.002 1e-5
  done

  # Q3R refresh interval ablation (ViT-B/16)
  for cfg in "8.0 5e-5 0.05" "3.0 5e-5 0.15" "5.0 1e-5 0.1"; do
    read -r lam lr rank <<< "${cfg}"
    for s in 5 20 50 100 300; do
      run_cmd env Q3R_STEPS="${s}" bash scripts/train_vit.sh vit_b q3r "${lam}" "${lr}" "${rank}"
    done
  done

  # Seed sensitivity (ResNet-50, SLORR-Hoyer lambda=0.002)
  for seed in 42 43 44; do
    run_cmd env SEED="${seed}" bash scripts/train_resnet.sh resnet50 slorr_hoyer 0.002
  done
}

run_eval() {
  # Evaluate pretrained models (before continued training)
  for m in vit_b_16 vit_l_16 resnet50; do
    for mode in params energy; do
      run_cmd bash scripts/eval_compression.sh "${m}" original "${mode}"
    done
  done

  # Evaluate all saved checkpoints under OUTPUT_DIR
  for entry in "vit_b vit_b_16" "vit_l vit_l_16" "resnet50 resnet50" "resnet18 resnet18"; do
    read -r subdir model_name <<< "${entry}"
    shopt -s nullglob
    ckpts=("${OUTPUT_DIR}/${subdir}"/*.pth)
    shopt -u nullglob
    for ckpt in "${ckpts[@]}"; do
      for mode in params energy; do
        run_cmd bash scripts/eval_compression.sh "${model_name}" "${ckpt}" "${mode}"
      done
    done
  done
}

run_timings() {
  run_cmd bash scripts/run_timings.sh all
  run_cmd bash scripts/run_vit_scaling_timings.sh
  run_cmd bash scripts/run_exact_svd_timings.sh
}

case "${TARGET}" in
  vit_b)     run_vit_b ;;
  vit_l)     run_vit_l ;;
  resnet50)  run_resnet50 ;;
  resnet18)  run_resnet18 ;;
  ablations) run_ablations ;;
  eval)      run_eval ;;
  timings)   run_timings ;;
  all)
    run_vit_b
    run_vit_l
    run_resnet50
    run_resnet18
    run_ablations
    run_eval
    run_timings
    ;;
  *)
    echo "Unknown target '${TARGET}'. Expected: vit_b, vit_l, resnet50, resnet18, ablations, eval, timings, or all." >&2
    exit 1
    ;;
esac
