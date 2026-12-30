#!/usr/bin/env bash
# Continued training of the public OLMo-2 1B stage-1 checkpoint (step 1907359, ~4T tokens)
# for 9,600 additional steps (~20.1B tokens) with SLORR or unregularized control (lambda=0).
#
# Prerequisites:
#   Download the unsharded OLMo-2-0425-1B stage-1 step1907359 checkpoint directory
#   (config.yaml, model.pt, optim.pt, train.pt) from:
#     https://olmo-checkpoints.org/ai2-llm/peteish1/step1907359-unsharded/
#   Training streams OLMo-2 stage-1 data from the public olmo-data.org URLs in
#   configs/official-0425/OLMo2-1B-stage1.yaml.
#
# Usage:
#   bash scripts/train_olmo2_continue.sh <load_checkpoint_dir> <lambda> [variant=hoyer] [extra_steps=9600]
#
# Paper settings:
#   Unregularized: lambda=0
#   SLORR-Hoyer:   lambda=0.00005, variant=hoyer
#   SLORR-Nuc:     lambda=0.00002, variant=nuc
#
# Optional env vars:
#   LLM_WORK_DIR   output root for runs/ (default: ./outputs)
#   NUM_GPUS       GPUs for torchrun (default: 8)
#   MBS            per-device microbatch size (default: 2)
#   START_STEP     starting step of checkpoint (default: 1907359)
#   SAVE_INTERVAL  unsharded checkpoint save interval (default: 2400)
#   COMPILE_MODE   per-block torch.compile mode (default: default; set "" to disable)
#   WANDB_MODE     W&B mode (default: disabled)
#   WANDB_PROJECT  W&B project when enabled (default: slorr-olmo2-1b)
#   RUN_NAME       override run directory name
set -euo pipefail

if [[ $# -lt 2 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LLM_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${LLM_ROOT}"
export PYTHONPATH="${LLM_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export AWS_EC2_METADATA_DISABLED=true

LOAD_PATH="$1"
SLORR_LAMBDA="$2"
SLORR_VARIANT="${3:-hoyer}"
EXTRA_STEPS="${4:-9600}"

for f in config.yaml model.pt optim.pt train.pt; do
  if [[ ! -f "${LOAD_PATH}/${f}" ]]; then
    echo "Error: Missing ${LOAD_PATH}/${f}" >&2
    exit 1
  fi
done

START_STEP="${START_STEP:-1907359}"
MAX_STEPS=$((START_STEP + EXTRA_STEPS))
NUM_GPUS="${NUM_GPUS:-8}"
MBS="${MBS:-2}"
SAVE_INTERVAL="${SAVE_INTERVAL:-2400}"
LLM_WORK_DIR="${LLM_WORK_DIR:-${LLM_ROOT}/outputs}"
WANDB_MODE="${WANDB_MODE:-disabled}"
WANDB_PROJECT="${WANDB_PROJECT:-slorr-olmo2-1b}"
export WANDB_MODE

VSUF=""
[[ "${SLORR_VARIANT}" == "hoyer" ]] || VSUF="-${SLORR_VARIANT}"
RUN_NAME="${RUN_NAME:-olmo2-1b-cont${EXTRA_STEPS}-l${SLORR_LAMBDA}${VSUF}}"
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

echo "Run: ${RUN_NAME} | Load: ${LOAD_PATH} | Steps: ${START_STEP} -> ${MAX_STEPS}"
echo "Variant: ${SLORR_VARIANT} | Lambda: ${SLORR_LAMBDA} | GPUs: ${NUM_GPUS} | MBS: ${MBS}"

torchrun \
  --standalone \
  --nproc-per-node="${NUM_GPUS}" \
  ./scripts/train.py \
  configs/official-0425/OLMo2-1B-stage1.yaml \
  --run_name="${RUN_NAME}" \
  --save_folder="${SAVE_FOLDER}" \
  --save_overwrite=true \
  --load_path="${LOAD_PATH}" \
  --max_duration="${MAX_STEPS}" \
  --stop_at="${MAX_STEPS}" \
  --save_interval=null \
  --save_interval_unsharded="${SAVE_INTERVAL}" \
  --save_num_unsharded_checkpoints_to_keep=-1 \
  --save_num_checkpoints_to_keep=0 \
  --distributed_strategy=ddp \
  --fsdp=null \
  --ddp.grad_sync_mode=batch \
  --ddp.find_unused_params=false \
  --model.init_device=cuda \
  --fused_loss=false \
  --data.num_workers=8 \
  --data.prefetch_factor=4 \
  --evaluators='[]' \
  --eval_interval=1000000 \
  --console_log_interval=10 \
  --slorr.layer_filter='["transformer.blocks"]' \
  --slorr.slorr_lambda="${SLORR_LAMBDA}" \
  --slorr.variant="${SLORR_VARIANT}" \
  --device_train_microbatch_size="${MBS}" \
  --device_eval_batch_size="${MBS}" \
  "${WANDB_ARGS[@]}" \
  "${COMPILE_ARGS[@]}"

echo "Done: ${SAVE_FOLDER}"
