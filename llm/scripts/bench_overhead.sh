#!/usr/bin/env bash
# Measure LLM training runtime and peak GPU memory overhead (135M, 560M, 1B, or 3B).
#
# Usage:
#   # Run the full matched 2-repetition benchmark suite (auto-fits largest power-of-two MBS per method):
#   FINEWEB_ROOT=/path/to/fineweb-edu bash scripts/bench_overhead.sh suite <135M|560M|1B|3B> [output_dir]
#
#   # Compare exact SVD vs Polar Express step time:
#   FINEWEB_ROOT=/path/to/fineweb-edu bash scripts/bench_overhead.sh exact_svd <135M|560M|1B|3B> [output_dir]
#
#   # Run a single method measurement (steps 11..310 after 10 warmup steps):
#   FINEWEB_ROOT=/path/to/fineweb-edu bash scripts/bench_overhead.sh single <135M|560M|1B|3B> <method> <mbs> [q3r_steps=0] [output_json]
#
# Where <method> is: base | slorr_hoyer | slorr_hoyer_svd | q3r | lorita
#
# Optional env vars:
#   NUM_GPUS            GPUs for torchrun (default: 8 for suite/single; 4 for exact_svd 135M, 8 otherwise)
#   BENCH_COMPILE_MODE  torch.compile mode for transformer blocks (default: default for suite/single, "" for exact_svd)
#   BENCH_START_STEP    first measured step (default: 11 for suite/single, 6 for exact_svd)
#   BENCH_END_STEP      last measured step (default: 310 for suite/single, 25 for exact_svd)
#   SLORR_LAMBDA        SLORR strength during benchmark (default: 0.000005)
#   LORITA_WD           LoRITa weight decay during benchmark (default: 0.3)
#   Q3R_LAMBDA          Q3R strength during benchmark (default: 3.0)
#   Q3R_TARGET_RANK     Q3R target rank during benchmark (default: 0.1)
set -euo pipefail

if [[ $# -lt 2 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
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
DATA_PATH="${FINEWEB_ROOT}/train_tokenized"
DATA_FILES="$(python -c 'import json, pathlib, sys; print(json.dumps(sorted(str(p) for p in pathlib.Path(sys.argv[1]).rglob("*.npy"))))' "${DATA_PATH}")"
if [[ "${DATA_FILES}" == "[]" ]]; then
  echo "Error: No .npy files found in ${DATA_PATH}." >&2
  exit 1
fi

MODE="$1"
MODEL_SIZE="$2"
shift 2

case "${MODEL_SIZE}" in
  135M|560M|1B|3B) ;;
  *) echo "Unsupported model size '${MODEL_SIZE}'. Expected: 135M, 560M, 1B, or 3B." >&2; exit 1 ;;
esac

CONFIG_FILE="configs/slorr/llama-${MODEL_SIZE}.yaml"
if [[ "${MODE}" == "exact_svd" ]]; then
  case "${MODEL_SIZE}" in
    135M) DEFAULT_GPUS=4; EXACT_SVD_MBS=64 ;;
    560M) DEFAULT_GPUS=8; EXACT_SVD_MBS=16 ;;
    1B)   DEFAULT_GPUS=8; EXACT_SVD_MBS=16 ;;
    3B)   DEFAULT_GPUS=8; EXACT_SVD_MBS=2 ;;
  esac
  NUM_GPUS="${NUM_GPUS:-${DEFAULT_GPUS}}"
  BENCH_COMPILE_MODE="${BENCH_COMPILE_MODE-}"
  BENCH_START_STEP="${BENCH_START_STEP:-6}"
  BENCH_END_STEP="${BENCH_END_STEP:-25}"
else
  NUM_GPUS="${NUM_GPUS:-8}"
  BENCH_COMPILE_MODE="${BENCH_COMPILE_MODE-default}"
  BENCH_START_STEP="${BENCH_START_STEP:-11}"
  BENCH_END_STEP="${BENCH_END_STEP:-310}"
fi
STOP_AT=$((BENCH_END_STEP + 1))
SLORR_LAMBDA="${SLORR_LAMBDA:-0.000005}"
LORITA_WD="${LORITA_WD:-0.3}"
Q3R_LAMBDA="${Q3R_LAMBDA:-3.0}"
Q3R_TARGET_RANK="${Q3R_TARGET_RANK:-0.1}"

run_single() {
  local method="$1" mbs="$2" q3r_steps="$3" out_json="$4" save_dir="$5"
  local method_args=()
  case "${method}" in
    base) ;;
    slorr_hoyer)
      method_args+=(--slorr.layer_filter='["transformer.blocks"]' --slorr.slorr_lambda="${SLORR_LAMBDA}" --slorr.variant=hoyer)
      ;;
    slorr_hoyer_svd)
      method_args+=(--slorr.layer_filter='["transformer.blocks"]' --slorr.slorr_lambda="${SLORR_LAMBDA}" --slorr.variant=hoyer_svd)
      ;;
    q3r)
      if [[ "${q3r_steps}" == "0" ]]; then
        echo "Error: method=q3r requires q3r_steps > 0 (e.g. 5, 50, or 300)." >&2
        exit 1
      fi
      method_args+=(
        --optimizer.name=adamq3r
        --optimizer.q3r_layer_filter='["transformer.blocks"]'
        --optimizer.q3r_lambda="${Q3R_LAMBDA}"
        --optimizer.q3r_target_rank="${Q3R_TARGET_RANK}"
        --optimizer.q3r_steps="${q3r_steps}"
      )
      ;;
    lorita)
      method_args+=(
        --lorita.enabled=true
        --lorita.layer_filter='["transformer.blocks"]'
        --lorita.weight_decay="${LORITA_WD}"
        --lorita.merge_on_save=true
      )
      ;;
    *) echo "Unsupported method '${method}'." >&2; exit 1 ;;
  esac

  local compile_args=()
  if [[ -n "${BENCH_COMPILE_MODE}" ]]; then
    compile_args=(--compile.mode="${BENCH_COMPILE_MODE}")
  fi

  mkdir -p "${save_dir}" "$(dirname "${out_json}")"

  torchrun \
    --standalone \
    --nproc-per-node="${NUM_GPUS}" \
    ./scripts/train.py \
    "${CONFIG_FILE}" \
    --run_name="bench-${MODEL_SIZE}-${method}-mbs${mbs}" \
    --wandb=null \
    --save_folder="${save_dir}" \
    --save_overwrite=true \
    --no_pre_train_checkpoint=true \
    --save_interval=100000000 \
    --save_num_unsharded_checkpoints_to_keep=0 \
    --save_num_checkpoints_to_keep=0 \
    --device_train_microbatch_size="${mbs}" \
    --data.paths="${DATA_FILES}" \
    --console_log_interval="${STOP_AT}" \
    --eval_interval=100000000 \
    --evaluators='[]' \
    --speed_monitor.benchmark_wall_timer=true \
    --speed_monitor.benchmark_cuda_peak_memory=true \
    --speed_monitor.benchmark_wall_timer_start_step="${BENCH_START_STEP}" \
    --speed_monitor.benchmark_wall_timer_end_step="${BENCH_END_STEP}" \
    --speed_monitor.benchmark_output_file="${out_json}" \
    --stop_at="${STOP_AT}" \
    "${compile_args[@]}" \
    "${method_args[@]}"
}

if [[ "${MODE}" == "single" ]]; then
  METHOD="${1:?single mode requires <method> <mbs>}"
  MBS="${2:?single mode requires <method> <mbs>}"
  Q3R_STEPS="${3:-0}"
  OUT_JSON="${4:-${LLM_ROOT}/results/overhead/${MODEL_SIZE}_${METHOD}_s${Q3R_STEPS}_mbs${MBS}.json}"
  SAVE_DIR="$(dirname "${OUT_JSON}")/run_${MODEL_SIZE}_${METHOD}_mbs${MBS}"
  run_single "${METHOD}" "${MBS}" "${Q3R_STEPS}" "${OUT_JSON}" "${SAVE_DIR}"
  echo "Measurement written to ${OUT_JSON}"
  exit 0
fi

if [[ "${MODE}" == "exact_svd" ]]; then
  OUTPUT_ROOT="${1:-${LLM_ROOT}/results/overhead-exact-svd}"
  GROUP_DIR="${OUTPUT_ROOT}/${MODEL_SIZE}-$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "${GROUP_DIR}"
  for method in base slorr_hoyer slorr_hoyer_svd; do
    dir="${GROUP_DIR}/rep0/${method}-s0-mbs${EXACT_SVD_MBS}"
    mkdir -p "${dir}"
    printf '%s\n' "${MODEL_SIZE} ${method} ${EXACT_SVD_MBS} 0 0" > "${dir}/setting.txt"
    echo "=== [exact_svd ${MODEL_SIZE}] ${method} (mbs=${EXACT_SVD_MBS}, gpus=${NUM_GPUS}) ==="
    run_single "${method}" "${EXACT_SVD_MBS}" 0 "${dir}/measurement.json" "${dir}/run" > "${dir}/train.log" 2>&1
    [[ -s "${dir}/measurement.json" ]] || { echo "Missing measurement.json in ${dir}" >&2; exit 1; }
    printf 'complete\n' > "${dir}/status.txt"
  done
  python "${SCRIPT_DIR}/summarize_bench.py" --local "${GROUP_DIR}" --output "${GROUP_DIR}/table.md"
  echo "Exact-SVD comparison complete: ${GROUP_DIR}/table.md"
  exit 0
fi

if [[ "${MODE}" != "suite" ]]; then
  echo "Unsupported mode '${MODE}'. Expected 'suite', 'exact_svd', or 'single'." >&2
  exit 1
fi

OUTPUT_ROOT="${1:-${LLM_ROOT}/results/overhead}"
GROUP_DIR="${OUTPUT_ROOT}/${MODEL_SIZE}-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "${GROUP_DIR}"

SETTINGS=(base slorr_hoyer q3r300 q3r50 q3r5 lorita)
declare -A start_mbs=()
case "${MODEL_SIZE}" in
  135M|560M|1B)
    for setting in "${SETTINGS[@]}"; do start_mbs["${setting}"]=64; done
    ;;
  3B)
    for setting in "${SETTINGS[@]}"; do start_mbs["${setting}"]=16; done
    start_mbs[lorita]=8
    ;;
esac

run_one_suite() {
  local method="$1" mbs="$2" refresh="$3" rep="$4"
  local name="${method}-s${refresh}-mbs${mbs}"
  local dir="${GROUP_DIR}/rep${rep}/${name}"
  mkdir -p "${dir}"
  printf '%s\n' "${MODEL_SIZE} ${method} ${mbs} ${refresh} ${rep}" > "${dir}/setting.txt"
  echo "=== [${MODEL_SIZE} rep=${rep}] ${name} ==="
  if run_single "${method}" "${mbs}" "${refresh}" "${dir}/measurement.json" "${dir}/run" > "${dir}/train.log" 2>&1; then
    [[ -s "${dir}/measurement.json" ]] || { echo "Missing measurement.json in ${dir}" >&2; exit 1; }
    printf 'complete\n' > "${dir}/status.txt"
    return 0
  else
    local status=$?
    if grep -Eq "torch.OutOfMemoryError|CUDA out of memory|Cuda failure 2 'out of memory'" "${dir}/train.log"; then
      printf 'oom\n' > "${dir}/status.txt"
      echo "OOM at mbs=${mbs}, halving..."
      sleep 10
      return 10
    fi
    printf 'failed\n' > "${dir}/status.txt"
    tail -n 40 "${dir}/train.log" >&2
    exit "${status}"
  fi
}

declare -A fitted_mbs=()
for rep in 0 1; do
  declare -A completed_baselines=() required_baselines=()
  order=("${SETTINGS[@]}")
  if [[ "${rep}" == 1 ]]; then
    order=(lorita q3r5 q3r50 q3r300 slorr_hoyer base)
  fi
  for setting in "${order[@]}"; do
    method="${setting}"; refresh=0
    case "${setting}" in
      q3r*) method=q3r; refresh="${setting#q3r}" ;;
    esac
    mbs="${fitted_mbs[${setting}]:-${start_mbs[${setting}]}}"
    if [[ -z "${fitted_mbs[${setting}]:-}" && -n "${fitted_mbs[base]:-}" ]] && (( mbs > fitted_mbs[base] )); then
      mbs="${fitted_mbs[base]}"
    fi
    while true; do
      if run_one_suite "${method}" "${mbs}" "${refresh}" "${rep}"; then
        fitted_mbs["${setting}"]="${mbs}"
        required_baselines["${mbs}"]=1
        [[ "${method}" == base ]] && completed_baselines["${mbs}"]=1
        break
      else
        status=$?
        [[ "${status}" == 10 ]] || exit "${status}"
        if (( mbs == 1 )); then
          [[ "${method}" != base ]] || exit 10
          break
        fi
        mbs=$((mbs / 2))
      fi
    done
  done
  for mbs in "${!required_baselines[@]}"; do
    if [[ -z "${completed_baselines[${mbs}]:-}" ]]; then
      run_one_suite base "${mbs}" 0 "${rep}"
    fi
  done
done

python "${SCRIPT_DIR}/summarize_bench.py" --local "${GROUP_DIR}" --output "${GROUP_DIR}/table.md"
echo "Suite complete: ${GROUP_DIR}/table.md"
