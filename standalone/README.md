# Standalone SLORR Implementations

Self-contained PyTorch implementations of SLORR with no dependency on the vision or LLM experiment frameworks.

## Contents

- `slorr/polar_express.py`: Degree-5 Polar Express iteration (`polar_express`) used to approximate the generalized polar factor $UV^\top$.
- `slorr/regularizers.py`:
  - `SLORRHoyer`, `SLORRNuc`: `torch.autograd.Function` implementations of SLORR-Hoyer and SLORR-Nuc.
  - `slorr_hoyer_loss`, `slorr_nuc_loss`: memory-efficient helpers that accumulate regularizer gradients directly into `param.grad`.
  - `AdamSLORRHoyerDecoupled`: AdamW optimizer with a decoupled `SLORR-Hoyer` update (`SLORR-Hoyer-D`).
  - `slorr_ddp_reg_loss`: DDP helper that shards regularized layers across ranks (`layers[rank::world_size]`) and scales by `world_size` to cancel DDP gradient averaging.

## Usage

Run from `standalone/` (or add `standalone/` to `PYTHONPATH`).

### Memory-efficient gradient accumulation (used in vision experiments)

```python
import torch.nn.functional as F
from slorr import slorr_hoyer_loss

optimizer.zero_grad(set_to_none=True)
logits = model(x)
loss = F.cross_entropy(logits, y)

# Accumulates SLORR-Hoyer gradients directly into param.grad
reg_loss = slorr_hoyer_loss(
    model,
    layer_names=reg_layers,
    reg_lambda=1e-3,
    steps=6,
)

loss.backward()
optimizer.step()
```

Use `slorr_nuc_loss` for `SLORR-Nuc`.

### Autograd `Function` interface

```python
from slorr import SLORRHoyer, SLORRNuc

reg = sum(SLORRHoyer.apply(m.weight, 1e-12, 6) for m in reg_modules)
total_loss = task_loss + reg_lambda * reg
total_loss.backward()
```

### Decoupled AdamW (`SLORR-Hoyer-D`)

```python
from slorr import AdamSLORRHoyerDecoupled

optimizer = AdamSLORRHoyerDecoupled(
    model.parameters(),
    model=model,
    layer_names=reg_layers,
    lr=5e-5,
    weight_decay=0.01,
    slorr_lambda=0.5,
    steps=6,
)
```
