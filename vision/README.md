# Vision Experiments

Code and runnable scripts to reproduce all ImageNet-1K vision experiments in **SLORR: Simple and Efficient In-Training Low-Rank Regularization**.

## Layout

- `lib/`: SLORR regularizers (`regularizer.py`), Polar Express (`polar_express.py`), and utilities (`utils.py`).
- `balf/`: SVD-based layer factorization and FLOP counting helpers (adapted from [BALF](https://github.com/davidgonmar/BALF)).
- `q3r/`: Q3R / `AdamQ3R` baseline implementation (adapted from [Q3R](https://github.com/ThatE10/Q3R)).
- `lorita/`: Memory-efficient LoRITa implementation (we only do $N=2$).
- `scripts/`:
  - Training & compression: `train_reg_vit.py`, `train_reg_resnet.py`, `factorize_sweep.py`, with runnable wrappers `train_vit.sh`, `train_resnet.sh`, `eval_compression.sh`.
  - Overhead & timing benchmarks: `timing_job.py`, `vit_gradual_timing_job.py`, `exact_svd_timing_job.py`, `timings_table.py`, with runnable wrappers `run_timings.sh`, `run_vit_scaling_timings.sh`, `run_exact_svd_timings.sh`.
  - Full paper sweep driver: `repro.sh` (runs or `--dry-run` prints all exact runs from the paper by target).

## Setup

```bash
cd vision
pip install -r requirements.txt
export IMAGENET_ROOT=/path/to/imagenet   # must contain train/ and val/
```

Weights & Biases logging is disabled by default (`WANDB_MODE=disabled`). Set `WANDB_MODE=online` to enable tracking.

## 1. Main Training Experiments

All scripts run on a single GPU in `bfloat16` mixed precision and save checkpoints under `OUTPUT_DIR` (default `./outputs`).

### ViT-B/16 and ViT-L/16 (continued training, 30 epochs)

Paper defaults: batch size 1024 (ViT-B/16) or 896 (ViT-L/16), weight decay 0.1, learning rate `1e-5` (and `5e-5` on ViT-B/16).

```bash
# Unregularized baseline
bash scripts/train_vit.sh vit_b slorr_hoyer 0 1e-5
bash scripts/train_vit.sh vit_b slorr_hoyer 0 5e-5

# SLORR-Hoyer / SLORR-Nuc / SLORR-Hoyer-D on ViT-B/16
# Paper sweeps (lr=1e-5): Hoyer {1e-4..2e-3}, Nuc {2e-5..1e-3}, Hoyer-D {0.1..5.0}
bash scripts/train_vit.sh vit_b slorr_hoyer 0.002 1e-5
bash scripts/train_vit.sh vit_b slorr_nuc 0.001 1e-5
bash scripts/train_vit.sh vit_b slorr_hoyer_d 1.0 1e-5

# ViT-L/16 (lr=1e-5)
bash scripts/train_vit.sh vit_l slorr_hoyer 0 1e-5
bash scripts/train_vit.sh vit_l slorr_hoyer 0.001 1e-5
bash scripts/train_vit.sh vit_l slorr_nuc 0.0002 1e-5
bash scripts/train_vit.sh vit_l slorr_hoyer_d 2.0 1e-5

# Baselines: Q3R (args: lambda lr target_rank) and LoRITa (args: lorita_wd lr)
bash scripts/train_vit.sh vit_b q3r 3.0 5e-5 0.15
bash scripts/train_vit.sh vit_b lorita 0.1 1e-5
bash scripts/train_vit.sh vit_l lorita 0.1 1e-5
```

### ResNet-50 (continued training, 30 epochs) and ResNet-18 (from scratch, 110 epochs)

Paper defaults: batch size 1024, weight decay 0.01, learning rate `5e-5` (ResNet-50) or `1e-3` (ResNet-18).

```bash
# ResNet-50 continued training
bash scripts/train_resnet.sh resnet50 slorr_hoyer 0
bash scripts/train_resnet.sh resnet50 slorr_hoyer 0.002
bash scripts/train_resnet.sh resnet50 slorr_nuc 0.002
bash scripts/train_resnet.sh resnet50 slorr_hoyer_d 1.0
bash scripts/train_resnet.sh resnet50 q3r 5.0 5e-5 0.05
bash scripts/train_resnet.sh resnet50 lorita 0.1

# ResNet-18 pretraining from scratch
bash scripts/train_resnet.sh resnet18 slorr_hoyer 0
bash scripts/train_resnet.sh resnet18 slorr_hoyer 0.005
bash scripts/train_resnet.sh resnet18 slorr_nuc 0.0001
bash scripts/train_resnet.sh resnet18 slorr_hoyer_d 5.0
bash scripts/train_resnet.sh resnet18 q3r 5.0 1e-3 0.05
bash scripts/train_resnet.sh resnet18 lorita 0.5
```

## 2. Ablations

```bash
# Exact SVD vs Polar Express (ResNet-50)
PE_EXACT=1 bash scripts/train_resnet.sh resnet50 slorr_hoyer 0.002
PE_EXACT=1 bash scripts/train_resnet.sh resnet50 slorr_hoyer 0.0005
PE_EXACT=1 bash scripts/train_resnet.sh resnet50 slorr_nuc 0.002
PE_EXACT=1 bash scripts/train_resnet.sh resnet50 slorr_nuc 0.001

# Polar Express iteration sweep (ViT-B/16, T in {1, 2, 4, 6, 8, 10})
for T in 1 2 4 6 8 10; do
  PE_STEPS=$T bash scripts/train_vit.sh vit_b slorr_hoyer 0.002 1e-5
done

# Q3R refresh interval ablation (ViT-B/16)
for S in 5 20 50 100 300; do
  Q3R_STEPS=$S bash scripts/train_vit.sh vit_b q3r 8.0 5e-5 0.05
done

# Seed sensitivity (ResNet-50)
for SEED in 42 43 44; do
  SEED=$SEED bash scripts/train_resnet.sh resnet50 slorr_hoyer 0.002
done
```

## 3. Compression & Evaluation

Evaluates a saved checkpoint (or `original` for the pretrained `timm` checkpoint) across uniform parameter retention (`params`) or singular value energy retention (`energy`).

```bash
# Uniform truncation (params) and singular-value energy truncation (energy)
bash scripts/eval_compression.sh resnet50 outputs/resnet50/resnet50_slorr_hoyer_s0.002_lr5e-5_seed42.pth params
bash scripts/eval_compression.sh resnet50 outputs/resnet50/resnet50_slorr_hoyer_s0.002_lr5e-5_seed42.pth energy
bash scripts/eval_compression.sh vit_b_16 outputs/vit_b/vit_b_slorr_hoyer_s0.002_lr1e-5_seed42.pth params
bash scripts/eval_compression.sh vit_l_16 outputs/vit_l/vit_l_slorr_hoyer_s0.001_lr1e-5_seed42.pth params
bash scripts/eval_compression.sh resnet18 outputs/resnet18/resnet18_slorr_hoyer_s0.005_lr1e-3_seed42.pth params

# Pretrained unregularized checkpoint before continued training
bash scripts/eval_compression.sh vit_b_16 original params
```

## 4. Training Overhead Benchmarks

Each timing script runs warmup + timed optimization steps (10 warmup + 300 measured steps for per-model and ViT-scaling benchmarks; 5 warmup + 30 measured steps for exact SVD) across repetitions, and automatically invokes `scripts/timings_table.py` to print the aggregated summary.

Set `REPS="0"` for a single quick repetition (defaults: 10 reps `0..9` for `run_timings.sh` and `run_vit_scaling_timings.sh`, 3 reps `0..2` for `run_exact_svd_timings.sh`).

### Per-model overhead

In our experiments, ViT-B/16 and ResNet-50 were measured on A100-80GB, ViT-L/16 on B200, and ResNet-18 on A100-40GB.

```bash
# Run 10 repetitions for a single model (or pass "all" for all four)
bash scripts/run_timings.sh vit-b
bash scripts/run_timings.sh resnet50
bash scripts/run_timings.sh vit-l
bash scripts/run_timings.sh resnet18

# Quick 1-rep check
REPS="0" bash scripts/run_timings.sh resnet50

# Re-print the aggregated LaTeX table from existing JSONs at any time
python scripts/timings_table.py --benchmark models --results-dir ./results/imagenet-timings --mode appendix
```

### ViT-T to ViT-H scaling

Measures all 10 ViT configurations (5.7M--632.2M params) across Baseline, SLORR-Hoyer, LoRITa, and Q3R (intervals 5, 20, 50, 100, 300) (10 reps by default):

```bash
bash scripts/run_vit_scaling_timings.sh

# Re-print summary from existing JSONs
python scripts/timings_table.py --benchmark vit_scaling --results-dir ./results/imagenet-timings/vit-gradual
```

### Exact SVD vs Polar Express step-time comparison

Measures step-time overhead of exact SVD vs Polar Express on ResNet-50, ViT-B/16, and ViT-L/16 (3 reps by default):

```bash
bash scripts/run_exact_svd_timings.sh
# Optionally also evaluate trained checkpoints by passing their root directory:
# bash scripts/run_exact_svd_timings.sh /path/to/trained-checkpoints

# Re-print summary from existing JSONs
python scripts/timings_table.py --benchmark exact_svd --results-dir ./results/imagenet-timings/exact-svd
```

## 5. Reproing Every Experiment (`scripts/repro.sh`)

To run (or inspect with `--dry-run`) every exact hyperparameter setting reported in the paper:

```bash
# Inspect all commands for a target without running
bash scripts/repro.sh --dry-run vit_b

# Run a specific target: vit_b | vit_l | resnet50 | resnet18 | ablations | eval | timings | all
bash scripts/repro.sh resnet50
```
