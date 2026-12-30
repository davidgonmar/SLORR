#!/usr/bin/env bash
# Reproduce the LLM pretraining, continued training, baseline, ablation, evaluation,
# and overhead runs from the paper.
#
# Usage:
#   FINEWEB_ROOT=/path/to/fineweb-edu bash scripts/repro.sh [--dry-run] <target>
#
# Targets:
#   llama_135m    Llama-135M SLORR-Hoyer, SLORR-Nuc, and unregularized runs
#   llama_560m    Llama-560M SLORR-Hoyer, SLORR-Nuc, and unregularized runs
#   llama_1b      Llama-1B SLORR-Hoyer, SLORR-Nuc, and unregularized runs
#   baselines     Q3R and LoRITa baselines on Llama-135M and Llama-560M
#   overtraining  Llama-135M 4x and 8x token-budget runs
#   optimizers    Llama-135M with Muon, SOAP, and Kron (SLORR-Hoyer, SLORR-Nuc, unregularized)
#   qwen3         Qwen3-135M pretraining runs
#   ablations     Exact-SVD runs, 3-seed sweep, and Polar Express error measurement
#   olmo2         OLMo-2 1B continued training (requires OLMO2_CKPT=/path/to/step1907359-unsharded)
#   eval          Export trained runs under LLM_WORK_DIR/runs/ to HF and run SVD-LLM + plain SVD eval
#   overhead      Matched 2-rep overhead suites (135M..3B) and exact-SVD step-time benchmark
#   all           Run all targets sequentially (except olmo2 unless OLMO2_CKPT is set)
#
# Options / env vars:
#   --dry-run            Print commands without running them (also DRY_RUN=1)
#   FINEWEB_ROOT  Prepared FineWeb-Edu directory (required unless --dry-run)
#   LLM_WORK_DIR         Output root for runs/ and hf/ (default: ./outputs)
#   OLMO2_CKPT           Path to downloaded OLMo-2 step1907359-unsharded dir (for olmo2 target)
set -euo pipefail

DRY_RUN="${DRY_RUN:-0}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) break ;;
  esac
done

if [[ $# -lt 1 ]]; then
  sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

TARGET="$1"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LLM_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${LLM_ROOT}"
LLM_WORK_DIR="${LLM_WORK_DIR:-${LLM_ROOT}/outputs}"

if [[ "${DRY_RUN}" != "1" ]]; then
  : "${FINEWEB_ROOT:?Set FINEWEB_ROOT to the prepared FineWeb-Edu directory}"
fi

run_cmd() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

run_llama_135m() {
  run_cmd bash scripts/train_slorr.sh llama-135M 0
  for lam in 0.000005 0.00001 0.00005; do
    run_cmd bash scripts/train_slorr.sh llama-135M "${lam}" hoyer
  done
  for lam in 0.000001 0.00001 0.00005; do
    run_cmd bash scripts/train_slorr.sh llama-135M "${lam}" nuc
  done
}

run_llama_560m() {
  run_cmd bash scripts/train_slorr.sh llama-560M 0
  for lam in 0.000005 0.00001; do
    run_cmd bash scripts/train_slorr.sh llama-560M "${lam}" hoyer
    run_cmd bash scripts/train_slorr.sh llama-560M "${lam}" nuc
  done
}

run_llama_1b() {
  run_cmd bash scripts/train_slorr.sh llama-1B 0
  for lam in 0.000001 0.000005; do
    run_cmd bash scripts/train_slorr.sh llama-1B "${lam}" hoyer
    run_cmd bash scripts/train_slorr.sh llama-1B "${lam}" nuc
  done
}

run_baselines() {
  # Llama-135M: LoRITa and Q3R
  for wd in 0.05 0.3 1.0 2.0; do
    run_cmd bash scripts/train_baselines.sh llama-135M lorita "${wd}"
  done
  for cfg in "0.5 0.1 300" "3.0 0.05 5" "3.0 0.1 300" "3.0 0.2 5"; do
    read -r lam rank steps <<< "${cfg}"
    run_cmd bash scripts/train_baselines.sh llama-135M q3r "${lam}" "${rank}" "${steps}"
  done

  # Llama-560M: LoRITa and Q3R
  for wd in 0.3 0.5; do
    run_cmd bash scripts/train_baselines.sh llama-560M lorita "${wd}"
  done
  for cfg in "0.5 0.1 300" "3.0 0.1 300"; do
    read -r lam rank steps <<< "${cfg}"
    run_cmd bash scripts/train_baselines.sh llama-560M q3r "${lam}" "${rank}" "${steps}"
  done
}

run_overtraining() {
  for model in llama-135M-x4 llama-135M-x8; do
    run_cmd bash scripts/train_slorr.sh "${model}" 0
    for lam in 0.000005 0.00001 0.00005; do
      run_cmd bash scripts/train_slorr.sh "${model}" "${lam}" hoyer
    done
  done
}

run_optimizers() {
  # Muon
  run_cmd bash scripts/train_slorr.sh llama-135M 0 hoyer muon
  for lam in 0.000005 0.00001 0.000025 0.00005; do
    run_cmd bash scripts/train_slorr.sh llama-135M "${lam}" hoyer muon
  done
  for lam in 0.000001 0.000005 0.00001; do
    run_cmd bash scripts/train_slorr.sh llama-135M "${lam}" nuc muon
  done

  # SOAP
  run_cmd bash scripts/train_slorr.sh llama-135M 0 hoyer soap
  for lam in 0.000005 0.00001 0.00005 0.0001; do
    run_cmd bash scripts/train_slorr.sh llama-135M "${lam}" hoyer soap
  done
  for lam in 0.000001 0.000005 0.00001; do
    run_cmd bash scripts/train_slorr.sh llama-135M "${lam}" nuc soap
  done

  # Kron
  run_cmd bash scripts/train_slorr.sh llama-135M 0 hoyer kron
  for lam in 0.000001 0.0000025 0.00001 0.00005 0.0001; do
    run_cmd bash scripts/train_slorr.sh llama-135M "${lam}" hoyer kron
  done
  for lam in 0.0000001 0.0000005 0.000001 0.000005 0.00001 0.00005; do
    run_cmd bash scripts/train_slorr.sh llama-135M "${lam}" nuc kron
  done
}

run_qwen3() {
  run_cmd bash scripts/train_slorr.sh qwen3-135M 0
  for lam in 0.000005 0.00001 0.00005; do
    run_cmd bash scripts/train_slorr.sh qwen3-135M "${lam}" hoyer
  done
  for lam in 0.000001 0.00001 0.00005; do
    run_cmd bash scripts/train_slorr.sh qwen3-135M "${lam}" nuc
  done
}

run_ablations() {
  # Exact SVD vs Polar Express (Llama-135M)
  for lam in 0.00001 0.00005; do
    run_cmd bash scripts/train_slorr.sh llama-135M "${lam}" hoyer_svd
    run_cmd bash scripts/train_slorr.sh llama-135M "${lam}" nuc_svd
  done

  # Seed sensitivity (Llama-135M, SLORR-Hoyer lambda=5e-5)
  for seed in 6198 6199 6200; do
    run_cmd env SEED="${seed}" bash scripts/train_slorr.sh llama-135M 0.00005 hoyer
  done

  # Polar Express value & gradient approximation error vs exact SVD
  run_cmd python scripts/measure_pe_error.py \
    --checkpoint "${LLM_WORK_DIR}/runs/slorr-llama-135M-adamw-hoyer-l0.00005-seed6198/latest-unsharded/model.pt" \
    --layer transformer.blocks.6.ff_out.weight
}

run_olmo2() {
  local ckpt="${OLMO2_CKPT:-/path/to/step1907359-unsharded}"
  if [[ "${DRY_RUN}" != "1" && -z "${OLMO2_CKPT:-}" ]]; then
    echo "Set OLMO2_CKPT to the downloaded OLMo-2 step1907359-unsharded directory." >&2
    exit 1
  fi
  run_cmd bash scripts/train_olmo2_continue.sh "${ckpt}" 0 hoyer 9600
  run_cmd bash scripts/train_olmo2_continue.sh "${ckpt}" 0.00005 hoyer 9600
  run_cmd bash scripts/train_olmo2_continue.sh "${ckpt}" 0.00002 nuc 9600

  # Export and evaluate the public checkpoint before continued training
  local pub_hf="${LLM_WORK_DIR}/hf/olmo2-1b-public-step1907359"
  run_cmd bash scripts/export_hf.sh "${ckpt}" "${pub_hf}"
  run_cmd env DOWNSTREAM_EVAL=1 bash scripts/compress_and_eval.sh "${pub_hf}" whitening
  run_cmd env DOWNSTREAM_EVAL=1 bash scripts/compress_and_eval.sh "${pub_hf}" plain
}

run_eval() {
  shopt -s nullglob
  local run_dirs=("${LLM_WORK_DIR}/runs"/*)
  shopt -u nullglob
  for run_dir in "${run_dirs[@]}"; do
    [[ -d "${run_dir}" ]] || continue
    local name hf_dir downstream
    name="$(basename "${run_dir}")"
    hf_dir="${LLM_WORK_DIR}/hf/${name}"
    if [[ ! -d "${hf_dir}" ]]; then
      run_cmd bash scripts/export_hf.sh "${run_dir}" "${hf_dir}"
    fi
    downstream=0
    case "${name}" in
      *560M*|*1B*|olmo2-1b*) downstream=1 ;;
    esac
    run_cmd env DOWNSTREAM_EVAL="${downstream}" bash scripts/compress_and_eval.sh "${hf_dir}" whitening
    run_cmd env DOWNSTREAM_EVAL="${downstream}" bash scripts/compress_and_eval.sh "${hf_dir}" plain
  done
}

run_overhead() {
  for size in 135M 560M 1B 3B; do
    run_cmd bash scripts/bench_overhead.sh suite "${size}"
  done
  run_cmd bash scripts/bench_overhead.sh exact_svd 135M
}

case "${TARGET}" in
  llama_135m)   run_llama_135m ;;
  llama_560m)   run_llama_560m ;;
  llama_1b)     run_llama_1b ;;
  baselines)    run_baselines ;;
  overtraining) run_overtraining ;;
  optimizers)   run_optimizers ;;
  qwen3)        run_qwen3 ;;
  ablations)    run_ablations ;;
  olmo2)        run_olmo2 ;;
  eval)         run_eval ;;
  overhead)     run_overhead ;;
  all)
    run_llama_135m
    run_llama_560m
    run_llama_1b
    run_baselines
    run_overtraining
    run_optimizers
    run_qwen3
    run_ablations
    if [[ -n "${OLMO2_CKPT:-}" || "${DRY_RUN}" == "1" ]]; then
      run_olmo2
    fi
    run_eval
    run_overhead
    ;;
  *)
    echo "Unknown target '${TARGET}'." >&2
    exit 1
    ;;
esac
