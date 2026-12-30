#!/usr/bin/env bash
# Convert an OLMo checkpoint (run directory with latest-unsharded, or a step*-unsharded dir)
# into a HuggingFace-compatible hf_olmo directory for compression and evaluation.
#
# Usage:
#   bash scripts/export_hf.sh <run_or_checkpoint_dir> <destination_hf_dir>
#
# Optional env vars:
#   TOKENIZER  override tokenizer id or local .json path (auto-detected from config.yaml if unset)
set -euo pipefail

if [[ $# -lt 2 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LLM_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${LLM_ROOT}"
export PYTHONPATH="${LLM_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

INPUT_PATH="$1"
DEST_DIR="$2"

if [[ -e "${INPUT_PATH}/latest-unsharded" ]]; then
  CHECKPOINT_DIR="$(readlink -f "${INPUT_PATH}/latest-unsharded")"
else
  CHECKPOINT_DIR="$(readlink -f "${INPUT_PATH}")"
fi

if [[ ! -f "${CHECKPOINT_DIR}/config.yaml" ]]; then
  echo "Error: config.yaml not found in checkpoint dir: ${CHECKPOINT_DIR}" >&2
  exit 1
fi

DEST_DIR_CANON="$(readlink -m "${DEST_DIR}")"
if [[ "${CHECKPOINT_DIR}" == "${DEST_DIR_CANON}" ]]; then
  echo "Error: Destination must differ from source checkpoint." >&2
  exit 1
fi
if [[ -e "${DEST_DIR_CANON}" ]]; then
  echo "Error: Destination already exists: ${DEST_DIR_CANON}. Remove it or choose a fresh path." >&2
  exit 1
fi

mkdir -p "${DEST_DIR_CANON}"
cp -a "${CHECKPOINT_DIR}/." "${DEST_DIR_CANON}/"
rm -f "${DEST_DIR_CANON}/optim.pt" "${DEST_DIR_CANON}/train.pt"

if [[ -z "${TOKENIZER:-}" ]]; then
  TOKENIZER="$(python -c '
import os, sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
tok = str(cfg.get("tokenizer", {}).get("identifier") or "t5-base")
candidate = os.path.join(sys.argv[2], "olmo_data", tok)
print(candidate if os.path.isfile(candidate) else tok)
' "${DEST_DIR_CANON}/config.yaml" "${LLM_ROOT}")"
fi

echo "Source:    ${CHECKPOINT_DIR}"
echo "Dest:      ${DEST_DIR_CANON}"
echo "Tokenizer: ${TOKENIZER}"

python ./hf_olmo/convert_olmo_to_hf.py \
  --checkpoint-dir "${DEST_DIR_CANON}" \
  --destination-dir "${DEST_DIR_CANON}" \
  --tokenizer "${TOKENIZER}"

echo "HF checkpoint ready at: ${DEST_DIR_CANON}"
