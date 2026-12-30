import torch
from torch.optim import Optimizer
from lib.polar_express import polar_express


def exact_polar(W):
    X = W if W.dtype in (torch.float32, torch.float64) else W.float()
    U, _, Vh = torch.linalg.svd(X, full_matrices=False)
    return (U @ Vh).to(W.dtype)


# This is not actually used, it's just an example of how to integrate SLORR
# with autograd
class LowRankRegularizer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, W, eps, steps=6):
        frob = torch.linalg.norm(W, ord="fro") + eps
        UV = polar_express(W, steps=steps)
        nuc = torch.sum(W * UV)
        reg = nuc / frob
        ctx.save_for_backward(W, UV, frob, nuc, reg)
        return reg ** 2

    @staticmethod
    def backward(ctx, grad_output):
        W, UV, frob, nuc, reg = ctx.saved_tensors
        G = (UV / frob) - (nuc / (frob**3)) * W
        return grad_output * 2 * reg * G, None, None


@torch.no_grad()
def low_rank_reg_squared_value_grad(W, eps, steps=6, exact=False):
    frob = torch.linalg.norm(W, ord="fro") + eps
    UV = exact_polar(W) if exact else polar_express(W, steps=steps)
    nuc = torch.sum(W * UV)
    reg = nuc / frob
    value = reg ** 2
    G = (UV / frob) - (nuc / (frob**3)) * W
    grad = 2 * reg * G
    return value, grad


@torch.no_grad()
def nuc_norm_value_grad(W, eps, steps=6, exact=False):
    UV = exact_polar(W) if exact else polar_express(W, steps=steps)
    nuc = torch.sum(W * UV)
    return nuc, UV


# We call .backward here for memory efficiency
def low_rank_reg_loss(
    model,
    layer_names,
    eps: float = 1e-12,
    reg_lambda=0.01,
    steps=6,
    exact=False,
):
    if reg_lambda == 0:
        return 0.0
    loss = 0.0
    for name, m in model.named_modules():
        W = getattr(m, "weight", None)
        if W is None or not isinstance(W, torch.Tensor) or W.dim() < 2:
            continue

        if name not in layer_names:
            continue

        W_param = W
        if W.ndim == 4:
            W = W.reshape(W.shape[0], -1)

        assert W.ndim == 2, f"Layer {name} weight has ndim {W.ndim}, expected 2"

        if not W.requires_grad:
            raise ValueError(f"Layer {name} weight does not require grad")

        value, grad = low_rank_reg_squared_value_grad(W, eps, steps, exact)
        if W_param.ndim == 4:
            grad = grad.reshape_as(W_param)
        if W_param.grad is None:
            W_param.grad = torch.zeros_like(W_param)
        W_param.grad.add_(grad, alpha=reg_lambda)
        loss += value
    return loss


def nuc_norm_reg_loss(
    model,
    layer_names,
    eps: float = 1e-12,
    reg_lambda=0.01,
    steps=6,
    exact=False,
):
    if reg_lambda == 0:
        return 0.0
    loss = 0.0
    for name, m in model.named_modules():
        W = getattr(m, "weight", None)
        if W is None or not isinstance(W, torch.Tensor) or W.dim() < 2:
            continue

        if name not in layer_names:
            continue

        W_param = W
        if W.ndim == 4:
            W = W.reshape(W.shape[0], -1)

        assert W.ndim == 2, f"Layer {name} weight has ndim {W.ndim}, expected 2"

        if not W.requires_grad:
            raise ValueError(f"Layer {name} weight does not require grad")

        value, grad = nuc_norm_value_grad(W, eps, steps, exact)
        if W_param.ndim == 4:
            grad = grad.reshape_as(W_param)
        if W_param.grad is None:
            W_param.grad = torch.zeros_like(W_param)
        W_param.grad.add_(grad, alpha=reg_lambda)
        loss += value
    return loss


class AdamSLORRDecoup(Optimizer):
    """
    AdamW optimizer with decoupled SLORR update.

    For each weight layer:
      1. Compute the SLORR gradient from the current weight (before any update).
      2. Apply the standard AdamW step (task loss only and wd).
      3. Apply the precomputed SLORR gradient as a separate decoupled update.

    This is similar to Q3R's AdamQ3R in how it applies updates.

    Note: this assumes no weird things like weight tying!

    Args:
        params:           parameter groups (same as AdamW).
        model:            the nn.Module being trained.
        layer_names:      iterable of named_modules keys to regularize.
        lr:               learning rate.
        betas:            Adam beta1, beta2.
        eps:              Adam epsilon.
        weight_decay:     decoupled weight decay coefficient.
        slorr_lambda:     SLORR regularization strength.
        steps:            Polar Express iterations for nuclear norm approximation.
        reg_eps:          small epsilon used inside LowRankRegularizer.
    """

    def __init__(
        self,
        params,
        model,
        layer_names,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        slorr_lambda=0.0,
        steps=6,
        reg_eps=1e-12,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= slorr_lambda:
            raise ValueError(f"Invalid slorr_lambda value: {slorr_lambda}")

        defaults = dict(
            lr=lr,
            beta1=betas[0],
            beta2=betas[1],
            eps=eps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

        self.model = model
        self.layer_names = set(layer_names)
        self.slorr_lambda = float(slorr_lambda)
        self.steps = int(steps)
        self.reg_eps = float(reg_eps)
        self.last_reg_loss = 0.0

        # _param_to_group: resolve per-param optimizer hyperparameters.
        # _reg_params: precomputed regularized weights as (name, param, group).
        self._param_to_group = {}
        for group in self.param_groups:
            for p in group["params"]:
                self._param_to_group[p] = group

        self._reg_params = []
        for name, m in self.model.named_modules():
            if name not in self.layer_names:
                continue
            W = getattr(m, "weight", None)
            if W is None or not isinstance(W, torch.Tensor) or W.dim() < 2:
                continue
            group = self._param_to_group.get(W, None)
            if group is None:
                continue
            self._reg_params.append((name, W, group))

        self._reg_param_ids = {id(p) for _, p, _ in self._reg_params}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.last_reg_loss = 0.0

        if self.slorr_lambda <= 0.0:
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    self._adam_update(p, group)
            return loss

        # Iterate over regularized layers first so we can work with one weight at a time
        # For each such weight: compute SLORR grad (pre-update) -> Adam step -> apply SLORR
        # For all other params: just do the Adam step

        # Note: here even if grad is None, SLORR grad will be computed as long as it is passed
        # to the layer list to regularize.

        # Non-regularized params
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if id(p) in self._reg_param_ids:
                    continue  # handled below
                self._adam_update(p, group)

        # Regularized params
        for name, W, group in self._reg_params:
            if not W.requires_grad:
                continue

            # Compute SLORR gradient from current (pre-update) weight
            W_mat = W.reshape(W.shape[0], -1) if W.ndim == 4 else W
            value, g_slorr = low_rank_reg_squared_value_grad(
                W_mat,
                self.reg_eps,
                self.steps,
            )

            self.last_reg_loss += value.item()

            # Standard AdamW update (task loss and wd)
            if W.grad is not None:
                self._adam_update(W, group)

            # Decoupled SLORR update
            lr = group["lr"]
            if W.ndim == 4:
                g_slorr = g_slorr.reshape_as(W)
            W.add_(g_slorr, alpha=-lr * self.slorr_lambda)

        return loss

    def _adam_update(self, p, group):
        grad = p.grad
        state = self.state[p]
        if len(state) == 0:
            state["step"] = 0
            state["mt"] = torch.zeros_like(p)
            state["vt"] = torch.zeros_like(p)

        state["step"] += 1
        t = state["step"]
        mt, vt = state["mt"], state["vt"]
        beta1, beta2 = group["beta1"], group["beta2"]
        lr = group["lr"]
        eps = group["eps"]
        wd = group["weight_decay"]

        mt.mul_(beta1).add_(grad, alpha=1 - beta1)
        vt.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

        mt_hat = mt / (1 - beta1**t)
        vt_hat = vt / (1 - beta2**t)
        denom = vt_hat.sqrt().add_(eps)

        if wd != 0:
            p.mul_(1 - lr * wd)

        p.addcdiv_(mt_hat, denom, value=-lr)
