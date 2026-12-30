<div align="center">

# SLORR: Simple and Efficient In-Training Low-Rank Regularization

**David González-Martínez** &nbsp;&middot;&nbsp; **Shiwei Liu**

Max Planck Institute for Intelligent Systems &nbsp;&middot;&nbsp; ELLIS Institute Tübingen &nbsp;&middot;&nbsp; Tübingen AI Center

[![arXiv](https://img.shields.io/badge/arXiv-2607.08754-b31b1b.svg)](https://arxiv.org/abs/2607.08754)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

---

**SLORR** is an SVD-free, stateless, architecture-preserving framework for direct spectral low-rank regularization during training. Using a GPU-friendly Polar Express approximation of the polar factor $UV^\top$, SLORR computes nuclear norm (`SLORR-Nuc`) and Hoyer spectral sparsity (`SLORR-Hoyer`) values and gradients without any SVDs, cached spectral state or architecture changes -- scaling from ImageNet ResNets and ViTs up to 1.5B-parameter LLM pretraining and continued training.

This repo has the code to reproduce every experiment in the paper, as well as simple standalone code:

| Folder | Description | Guide |
| :--- | :--- | :--- |
| [`standalone/`](standalone/) | Self-contained PyTorch implementations: `SLORRHoyer` / `SLORRNuc` (`torch.autograd.Function`), a memory-efficient implementation, `AdamSLORRHoyerDecoupled`, and DDP layer sharding. | [standalone/README.md](standalone/README.md) |
| [`vision/`](vision/) | ImageNet-1K experiments. | [vision/README.md](vision/README.md) |
| [`llm/`](llm/) | OLMo-based (DDP) LLM experiments. | [llm/README.md](llm/README.md) |

## Quick Start

Add `standalone/` to `PYTHONPATH` (no extra dependencies beyond PyTorch):

```python
import torch.nn.functional as F
from slorr import slorr_hoyer_loss

optimizer.zero_grad(set_to_none=True)
logits = model(x)
loss = F.cross_entropy(logits, y)

# Accumulates SLORR-Hoyer gradients directly into param.grad (memory-efficient)
reg_loss = slorr_hoyer_loss(
    model,
    layer_names=reg_layers,
    reg_lambda=1e-3,
    steps=6,
)

loss.backward()
optimizer.step()
```

Or use the `torch.autograd.Function` interface directly:

```python
from slorr import SLORRHoyer, SLORRNuc

reg = sum(SLORRHoyer.apply(m.weight, 1e-12, 6) for m in reg_modules)
(task_loss + reg_lambda * reg).backward()
```

See [standalone/README.md](standalone/README.md) for `SLORR-Nuc`, decoupled `AdamSLORRHoyerDecoupled` (`SLORR-Hoyer-D`), and DDP layer sharding (`slorr_ddp_reg_loss`).

## Experiments

See the [`llm/`](llm/) and [`vision/`](vision/) folders to reproduce our experiments. Aside from the respective implementations, we provide scripts to run each experiment (usually training / compression / eval as well as secondary ones such as benchmark scripts), as well as launchers that specify the hyperparameters we used. We also have a `repro.sh` for each folder that includes every sweep in the paper. Note that the launchers were translated from our internal cluster setup (e.g., in practice, speed benchmarks were run in different nodes for each repetition, but in our release they are shown as a loop of executions).

## Citation

If you find this code or paper useful, please cite:

```bibtex
@misc{gonzalezmartinez2026slorr,
  title={SLORR: Simple and Efficient In-Training Low-Rank Regularization},
  author={David Gonz{\'a}lez-Mart{\'i}nez and Shiwei Liu},
  year={2026},
  eprint={2607.08754},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  doi={10.48550/arXiv.2607.08754}
}
```

## License

Original SLORR code is released under the [MIT License](LICENSE). Adapted third-party components in `vision/` and `llm/` retain their respective licenses -- see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
