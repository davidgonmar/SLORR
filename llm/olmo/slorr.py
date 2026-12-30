"""
Implementation of our regularizer, compatible with DDP.
Partitions regularized layers across DDP ranks so each rank computes
polar_express only for its 1/world_size (approximately) share of layers. Gradients flow back through the normal DDP bucket all-reduce.
"""
from __future__ import annotations

import logging
from itertools import repeat
from typing import List, Tuple

import torch
import torch._dynamo.config as dynamo_config
import torch.nn as nn

log = logging.getLogger(__name__)

# ==================== Polar Express ========================
# See https://arxiv.org/abs/2505.16932
# This algorithm corresponds to "Algorithm 1", which is the degree = 5 version

TORCH_COMPILE_CACHE_SIZE_LIMIT = 128
TORCH_COMPILE_ACCUMULATED_CACHE_SIZE_LIMIT = 4096

dynamo_config.cache_size_limit = max(
    dynamo_config.cache_size_limit, TORCH_COMPILE_CACHE_SIZE_LIMIT
)
dynamo_config.accumulated_cache_size_limit = max(
    dynamo_config.accumulated_cache_size_limit,
    TORCH_COMPILE_ACCUMULATED_CACHE_SIZE_LIMIT,
)

_coeffs_list = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
]
# safety factor for numerical stability (exclude last polynomial)
_coeffs_list = [
    (a / 1.01, b / 1.01**3, c / 1.01**5) for (a, b, c) in _coeffs_list[:-1]
] + [_coeffs_list[-1]]

_IS_BFLOAT_AVAILABLE = torch.cuda.is_available() and torch.cuda.is_bf16_supported()


@torch.compile(mode="max-autotune", dynamic=False, fullgraph=True)
def polar_express(G: torch.Tensor, steps: int = 6) -> torch.Tensor:
    assert G.ndim >= 2
    X = G if not _IS_BFLOAT_AVAILABLE else G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-7)
    hs = _coeffs_list[:steps] + list(repeat(_coeffs_list[-1], steps - len(_coeffs_list)))
    for a, b, c in hs:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X.to(G.dtype)


def exact_polar(G: torch.Tensor) -> torch.Tensor:
    """Polar factor U V^T from an fp32 SVD (reference for polar_express)."""
    X = G if G.dtype in (torch.float32, torch.float64) else G.float()
    U, _, Vh = torch.linalg.svd(X, full_matrices=False)
    return (U @ Vh).to(G.dtype)


class LowRankRegularizer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, W, eps, steps=6, exact=False):
        frob = torch.linalg.norm(W, ord="fro") + eps
        UV = exact_polar(W) if exact else polar_express(W, steps=steps)
        nuc = torch.sum(W * UV)
        reg = nuc / frob
        G = (UV / frob) - (nuc / (frob**3)) * W
        ctx.save_for_backward(G)
        return reg

    @staticmethod
    def backward(ctx, grad_output):
        G, = ctx.saved_tensors
        return grad_output * G, None, None, None


class NuclearNormRegularizer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, W, steps=6, exact=False):
        UV = exact_polar(W) if exact else polar_express(W, steps=steps)
        nuc = torch.sum(W * UV)
        ctx.save_for_backward(UV.clone()) # clone is needed if using autotune with graphs
        return nuc

    @staticmethod
    def backward(ctx, grad_output):
        UV, = ctx.saved_tensors
        return grad_output * UV, None, None


def build_slorr_params(
    model: nn.Module,
    layer_filter: List[str],
) -> List[Tuple[str, nn.Parameter]]:
    """
    Walk model.named_modules() and return every (name, weight) pair whose module name contains at least one of the substrings in layer_filter.
    Note that the order of returned parameters is deterministic and independent of the rank, so that slicing with rank::world_size correctly partitions layers across ranks.
    """
    result: List[Tuple[str, nn.Parameter]] = []
    for name, m in model.named_modules():
        if not any(f in name for f in layer_filter):
            continue
        W = getattr(m, "weight", None)
        if W is None or not isinstance(W, torch.Tensor):
            continue
        if W.dim() < 2 or not W.requires_grad:
            continue
        result.append((name, W))
    return result


def slorr_reg_loss(
    slorr_params: List[Tuple[str, nn.Parameter]],
    rank: int,
    world_size: int,
    slorr_lambda: float,
    eps: float,
    steps: int,
    variant: str = "hoyer",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the SLORR regularizer scalar for this rank's partition of layers.

    Each rank processes layers[rank::world_size] (stride-based partition),
    which perfectly divides work. Gradients flow normally through param.grad;
    DDP's all-reduce propagates them accross ranks.

    Returns ``(scaled_reg_total, raw_reg_total)`` where:
    - ``scaled_reg_total`` is what gets added to the training loss; multiplied
      by ``world_size`` to cancel DDP's gradient averaging so the effective
      regularization strength is independent of the number of GPUs.
    - ``raw_reg_total`` is the pre-lambda quantity for this rank's layer shard,
      summed across ranks via ``dist.reduce`` in the trainer for logging.
    """
    variant = str(variant)
    if variant not in ("hoyer", "nuc", "hoyer_svd", "nuc_svd"):
        raise ValueError(f"Unknown SLORR variant: {variant}")
    if slorr_lambda == 0:
        device = slorr_params[0][1].device if slorr_params else torch.device("cpu")
        zero = torch.tensor(0.0, device=device, requires_grad=False)
        return zero, zero

    # Determine this rank's slice
    my_params = slorr_params[rank::world_size]

    if not my_params:
        # No layers assigned to this rank, so we return a zero 
        device = slorr_params[0][1].device if slorr_params else torch.device("cpu")
        zero = torch.tensor(0.0, device=device, requires_grad=False)
        return zero, zero

    reg_total: torch.Tensor = None
    raw_reg_total: torch.Tensor = None
    for name, W in my_params:
        W_mat = W.reshape(W.shape[0], -1) if W.ndim == 4 else W
        W_fp32 = W_mat.float()
        if variant == "hoyer":
            raw_reg = LowRankRegularizer.apply(W_fp32, eps, steps) ** 2
        elif variant == "hoyer_svd":
            raw_reg = LowRankRegularizer.apply(W_fp32, eps, steps, True) ** 2
        elif variant == "nuc_svd":
            raw_reg = NuclearNormRegularizer.apply(W_fp32, steps, True)
        else:
            raw_reg = NuclearNormRegularizer.apply(W_fp32, steps)
        reg = raw_reg * slorr_lambda
        if reg_total is None:
            reg_total = reg
            raw_reg_total = raw_reg
        else:
            reg_total = reg_total + reg
            raw_reg_total = raw_reg_total + raw_reg

    # DDP all-reduce averages gradients across world_size ranks, but only this
    # rank computed the SLORR loss for its layer shard. We multiply by world_size
    # to cancel that averaging so the effective gradient magnitude is
    # independent of the number of GPUs.
    return reg_total * world_size, raw_reg_total
