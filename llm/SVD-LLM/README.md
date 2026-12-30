# SVD-LLM

Very trimmed down version of SVD-LLM. Instead of their Cholesky-based whitening, we use a more robust BALF-like (https://github.com/davidgonmar/BALF) one.

## Supported workflow

- Compression entrypoint: `SVDLLM.py`
  - `--mode whitening`: collect and save whitening matrix only
  - `--mode svd-llm`: whitening-based compression (requires `--whitening_mat_path` from whitening mode)
  - `--mode svd`: plain SVD compression
- Architecture support: OLMo HF checkpoints only (`config.model_type == "hf_olmo"`)
- Dataset in this fork: `fineweb_edu` / `fineweb-edu`
- Evaluation is outside this folder in `../scripts/model_eval.py`
  - always computes PPL
  - add `--run-downstream` to also include downstream metrics in the same JSON

## Script integration

Primary wrappers in `../scripts/`:

- `compress_and_eval.sh` (whitening cache, compression, and evaluation)
- `model_eval.py` (PPL + downstream eval)
