# LLM Experiments

Code and runnable scripts to reproduce all LLM pretraining, continued training, compression, evaluation, approximation-error, and overhead experiments in **SLORR: Simple and Efficient In-Training Low-Rank Regularization**.

## Layout

- `olmo/`: Adapted [OLMo](https://github.com/allenai/OLMo) training library with DDP-sharded SLORR (`olmo/slorr.py`), Q3R (`olmo/q3r/`), merged-factor LoRITa (`olmo/lorita.py`), Muon (`olmo/optim.py`), SOAP (`olmo/soap.py`), Kron (`olmo/kron.py`), and Qwen3 per-head QK-norm/GQA support (`olmo/model.py`).
- `hf_olmo/`: HuggingFace checkpoint converter and modeling code for OLMo checkpoints.
- `olmo_data/`: Minimal package data helpers and the `allenai_dolma2.json` tokenizer used for OLMo-2 1B continued training.
- `SVD-LLM/`: Adapted [SVD-LLM](https://github.com/AIoT-MLSys-Lab/SVD-LLM) supporting rank-deficient second-moment whitening and plain truncated SVD for OLMo models.
- `configs/slorr/`: Model and training configs (`llama-135M`, `llama-135M-x4`, `llama-135M-x8`, `llama-560M`, `llama-1B`, `llama-3B`, `qwen3-135M`).
- `configs/official-0425/`: Official OLMo-2 1B stage-1 config for continued training.
- `scripts/`: Core Python entry points (`train.py`, `model_eval.py`, `summarize_bench.py`, `measure_pe_error.py`, `prepare_data/`) and runnable shell scripts (`repro.sh` drives all exact paper sweeps).

## Setup

```bash
cd llm
pip install -e ".[train]"
# Optional: for zero-shot downstream accuracy evaluation (560M, 1B, OLMo-2 1B)
pip install lm-eval
# Optional: for faster Kron optimizer tensor contractions
pip install opt-einsum
```

Set the data and output paths before running experiments:

```bash
export FINEWEB_ROOT=/path/to/fineweb-edu
export LLM_WORK_DIR=/path/to/llm-outputs      # optional, defaults to ./outputs
export WANDB_MODE=disabled                     # set "online" to log to W&B
```

## 1. Data Preparation

Streams `HuggingFaceFW/fineweb-edu` (`sample-100BT`) and tokenizes it with `t5-base` into `train_tokenized/`, `val_tokenized/`, `val_hf/`, and `calib_hf/`:

```bash
bash scripts/prepare_fineweb_edu.sh
# For smaller experiments (e.g. 135M uses ~2.7B tokens), you can cap MAX_TRAIN_TOKENS:
# MAX_TRAIN_TOKENS=5000000000 bash scripts/prepare_fineweb_edu.sh
```

## 2. Training

### Main Pretraining: Llama 135M, 560M, 1B

```bash
# Unregularized baseline (lambda=0)
bash scripts/train_slorr.sh llama-135M 0

# SLORR-Hoyer and SLORR-Nuc (Llama-135M, 4 GPUs)
# Paper sweeps: Hoyer {0.000005, 0.00001, 0.00005}, Nuc {0.000001, 0.00001, 0.00005}
bash scripts/train_slorr.sh llama-135M 0.000005 hoyer
bash scripts/train_slorr.sh llama-135M 0.00001 hoyer
bash scripts/train_slorr.sh llama-135M 0.00005 hoyer
bash scripts/train_slorr.sh llama-135M 0.000001 nuc
bash scripts/train_slorr.sh llama-135M 0.00001 nuc
bash scripts/train_slorr.sh llama-135M 0.00005 nuc

# Exact SVD vs Polar Express ablation (Llama-135M)
bash scripts/train_slorr.sh llama-135M 0.00005 hoyer_svd
bash scripts/train_slorr.sh llama-135M 0.00001 hoyer_svd
bash scripts/train_slorr.sh llama-135M 0.00005 nuc_svd
bash scripts/train_slorr.sh llama-135M 0.00001 nuc_svd

# Seed sensitivity (Llama-135M, seeds 6198, 6199, 6200)
for SEED in 6198 6199 6200; do
  SEED=$SEED bash scripts/train_slorr.sh llama-135M 0.00005 hoyer
done

# Llama-560M (8 GPUs; paper sweeps 0.000005 and 0.00001 for both Hoyer and Nuc)
bash scripts/train_slorr.sh llama-560M 0
bash scripts/train_slorr.sh llama-560M 0.000005 hoyer
bash scripts/train_slorr.sh llama-560M 0.00001 hoyer
bash scripts/train_slorr.sh llama-560M 0.000005 nuc
bash scripts/train_slorr.sh llama-560M 0.00001 nuc

# Llama-1B (8 GPUs; paper sweeps 0.000001 and 0.000005 for both Hoyer and Nuc)
bash scripts/train_slorr.sh llama-1B 0
bash scripts/train_slorr.sh llama-1B 0.000001 hoyer
bash scripts/train_slorr.sh llama-1B 0.000005 hoyer
bash scripts/train_slorr.sh llama-1B 0.000001 nuc
bash scripts/train_slorr.sh llama-1B 0.000005 nuc
```

### Baselines: Q3R & LoRITa

```bash
# Llama-135M (args for q3r: lambda target_rank refresh_steps; for lorita: lorita_wd)
# Paper sweeps: Q3R {(0.5, 0.1, 300), (3.0, 0.05, 5), (3.0, 0.1, 300), (3.0, 0.2, 5)};
#               LoRITa {0.05, 0.3, 1.0, 2.0}
bash scripts/train_baselines.sh llama-135M q3r 3.0 0.05 5
bash scripts/train_baselines.sh llama-135M q3r 3.0 0.1 300
bash scripts/train_baselines.sh llama-135M lorita 1.0

# Llama-560M (paper uses refresh interval 300 for Q3R; LoRITa 0.3 and 0.5)
bash scripts/train_baselines.sh llama-560M q3r 0.5 0.1 300
bash scripts/train_baselines.sh llama-560M q3r 3.0 0.1 300
bash scripts/train_baselines.sh llama-560M lorita 0.3
bash scripts/train_baselines.sh llama-560M lorita 0.5
```

### Robustness: Overtraining (4x / 8x), Other Optimizers, and Qwen3-135M

```bash
# Longer training (4x and 8x Chinchilla; paper sweeps 0, 0.000005, 0.00001, 0.00005 for hoyer/nuc)
bash scripts/train_slorr.sh llama-135M-x4 0.00001 hoyer
bash scripts/train_slorr.sh llama-135M-x8 0.00001 hoyer

# Other optimizers on Llama-135M (exact paper defaults: Muon lr=0.01, SOAP lr=0.003, Kron lr=0.0003)
bash scripts/train_slorr.sh llama-135M 0 hoyer muon
bash scripts/train_slorr.sh llama-135M 0.00005 hoyer muon
bash scripts/train_slorr.sh llama-135M 0.00001 nuc muon

bash scripts/train_slorr.sh llama-135M 0 hoyer soap
bash scripts/train_slorr.sh llama-135M 0.0001 hoyer soap
bash scripts/train_slorr.sh llama-135M 0.00001 nuc soap

bash scripts/train_slorr.sh llama-135M 0 hoyer kron
bash scripts/train_slorr.sh llama-135M 0.00005 hoyer kron
bash scripts/train_slorr.sh llama-135M 0.00005 nuc kron

# Qwen3-135M architecture
bash scripts/train_slorr.sh qwen3-135M 0
bash scripts/train_slorr.sh qwen3-135M 0.00005 hoyer
bash scripts/train_slorr.sh qwen3-135M 0.00005 nuc
```

### Continued Training of OLMo-2 1B (~1.5B params, 20.1B tokens)

Download the public OLMo-2 0425 1B stage-1 unsharded checkpoint (`step1907359-unsharded`):

```bash
OLMO2_CKPT="$LLM_WORK_DIR/checkpoints/olmo2-1b-step1907359-unsharded"
mkdir -p "$OLMO2_CKPT"
for f in config.yaml model.pt optim.pt train.pt; do
  curl -fL "https://olmo-checkpoints.org/ai2-llm/peteish1/step1907359-unsharded/${f}" -o "${OLMO2_CKPT}/${f}"
done
```

Then run continued training (9,600 steps $\approx$ 20.1B tokens on the OLMo-2 stage-1 mixture):

```bash
# Unregularized control, SLORR-Hoyer (5e-5), and SLORR-Nuc (2e-5)
bash scripts/train_olmo2_continue.sh "$OLMO2_CKPT" 0 hoyer 9600
bash scripts/train_olmo2_continue.sh "$OLMO2_CKPT" 0.00005 hoyer 9600
bash scripts/train_olmo2_continue.sh "$OLMO2_CKPT" 0.00002 nuc 9600

# To evaluate the public checkpoint before continued training:
bash scripts/export_hf.sh "$OLMO2_CKPT" "$LLM_WORK_DIR/hf/olmo2-1b-public-step1907359"
DOWNSTREAM_EVAL=1 bash scripts/compress_and_eval.sh "$LLM_WORK_DIR/hf/olmo2-1b-public-step1907359" whitening
DOWNSTREAM_EVAL=1 bash scripts/compress_and_eval.sh "$LLM_WORK_DIR/hf/olmo2-1b-public-step1907359" plain
```

## 3. Export, Compression & Evaluation

```bash
# 1. Convert an OLMo run checkpoint to HuggingFace format (auto-detects t5-base or dolma2 tokenizer)
bash scripts/export_hf.sh "$LLM_WORK_DIR/runs/slorr-llama-135M-adamw-hoyer-l0.00005-seed6198" \
  "$LLM_WORK_DIR/hf/slorr-llama-135M-hoyer-l5e-5"

# 2. Compress and evaluate FineWeb-Edu perplexity across ratios 1.0..0.1
bash scripts/compress_and_eval.sh "$LLM_WORK_DIR/hf/slorr-llama-135M-hoyer-l5e-5" whitening
bash scripts/compress_and_eval.sh "$LLM_WORK_DIR/hf/slorr-llama-135M-hoyer-l5e-5" plain

# Include zero-shot lm-eval downstream tasks (ARC-Easy/Challenge, HellaSwag, PIQA, LAMBADA, OpenBookQA):
DOWNSTREAM_EVAL=1 bash scripts/compress_and_eval.sh \
  "$LLM_WORK_DIR/hf/slorr-llama-1B-hoyer-l5e-6" whitening 1.0 0.8 0.7 0.5
```

## 4. Approximation Error & Training Overhead

```bash
# Polar Express value & gradient error vs exact SVD across T
python scripts/measure_pe_error.py \
  --checkpoint "$LLM_WORK_DIR/runs/slorr-llama-135M-adamw-hoyer-l0.00005-seed6198/latest-unsharded/model.pt" \
  --layer transformer.blocks.6.ff_out.weight

# Matched 2-repetition LLM overhead suite (auto-summarizes via summarize_bench.py)
bash scripts/bench_overhead.sh suite 135M
bash scripts/bench_overhead.sh suite 560M
bash scripts/bench_overhead.sh suite 1B
bash scripts/bench_overhead.sh suite 3B

# Exact SVD vs Polar Express step-time comparison (135M)
bash scripts/bench_overhead.sh exact_svd 135M
```

## 5. Full Paper Sweeps (`scripts/repro.sh`)

To run (or inspect with `--dry-run`) every exact setting reported in the paper:

```bash
# Inspect all commands for a target without running
bash scripts/repro.sh --dry-run llama_135m

# Run a specific target:
#   llama_135m | llama_560m | llama_1b | baselines | overtraining |
#   optimizers | qwen3 | ablations | olmo2 | eval | overhead | all
bash scripts/repro.sh llama_135m
```
