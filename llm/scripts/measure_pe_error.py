#!/usr/bin/env python3
"""Measure Polar Express approximation error vs exact SVD across iteration counts T.

Computes:
  - Value relative error: |n_hat - n| / n (Nuc), |n_hat^2 - n^2| / n^2 (Hoyer)
  - Unweighted gradient error: 1 - cos(G_hat, G)
  - Singular-value-weighted gradient error: 1 - cos_w(G_hat, G)
  - Theoretical worst-case bound: delta = (1 - ell^2)^(3^T)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

LLM_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_ROOT))

from olmo.slorr import _coeffs_list  # noqa: E402


DEFAULT_STEPS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32]
DEFAULT_LAYER = "transformer.blocks.6.ff_out.weight"
ELL = 1e-3


def polar_express_eval(W: torch.Tensor, steps: int, dtype: torch.dtype) -> torch.Tensor:
    X = W.to(dtype)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.mT
    X = X / (X.norm() * 1.01 + 1e-7)
    coeffs = _coeffs_list[:steps] + [_coeffs_list[-1]] * max(0, steps - len(_coeffs_list))
    for a, b, c in coeffs:
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return (X.mT if transposed else X).double()


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a * b).sum() / (a.norm() * b.norm())).item()


def evaluate_weight(W: torch.Tensor, steps_list: list[int], ell: float) -> dict:
    W = W.double()
    if W.ndim == 4:
        W = W.reshape(W.shape[0], -1)
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    P = U @ Vh
    f = W.norm().item()
    n = S.sum().item()
    st = S / f
    R = P / f - (n / (f**3)) * W
    h = (n**2) / (f**2)
    RU = U.T @ R @ Vh.T
    PU = torch.eye(len(S), dtype=torch.float64)

    out: dict = {
        "shape": list(W.shape),
        "frac_below_ell": float((st < ell).double().mean().item()),
        "min_sigma_norm": float(st.min().item()),
        "T": steps_list,
        "bound_delta": [(1.0 - ell**2) ** (3**T) for T in steps_list],
    }

    for dtype, tag in [(torch.bfloat16, "bf16"), (torch.float64, "fp64")]:
        metrics: dict[str, list[float]] = {
            "val_nuc": [],
            "val_hoyer": [],
            "grad_err_nuc": [],
            "grad_err_hoyer": [],
            "wgrad_err_nuc": [],
            "wgrad_err_hoyer": [],
        }
        for T in steps_list:
            Ph = polar_express_eval(W, T, dtype)
            nh = (W * Ph).sum().item()
            Rh = Ph / f - (nh / (f**3)) * W
            RhU = U.T @ Rh @ Vh.T
            PhU = U.T @ Ph @ Vh.T
            metrics["val_nuc"].append(abs(nh - n) / n)
            metrics["val_hoyer"].append(abs((nh**2) / (f**2) - h) / h)
            metrics["grad_err_nuc"].append(1.0 - cosine_sim(Ph, P))
            metrics["grad_err_hoyer"].append(1.0 - cosine_sim(Rh, R))
            metrics["wgrad_err_nuc"].append(1.0 - cosine_sim(PhU * st, PU * st))
            metrics["wgrad_err_hoyer"].append(1.0 - cosine_sim(RhU * st, RU * st))
        out[tag] = metrics
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to model.pt / checkpoint state_dict")
    p.add_argument("--layer", type=str, default=DEFAULT_LAYER, help=f"Weight key in state_dict (default: {DEFAULT_LAYER})")
    p.add_argument("--steps", type=int, nargs="+", default=DEFAULT_STEPS, help="Polar Express step counts T")
    p.add_argument("--ell", type=float, default=ELL, help="Lower bound parameter ell (default: 1e-3)")
    p.add_argument("--output-json", type=Path, default=None, help="Optional JSON output path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    if args.layer not in sd:
        raise KeyError(f"Layer '{args.layer}' not found in {args.checkpoint}")

    res = evaluate_weight(sd[args.layer], args.steps, args.ell)
    print(
        f"Layer: {args.layer} | shape={tuple(res['shape'])} | "
        f"frac(sigma/||W||_F < {args.ell:g})={res['frac_below_ell']:.2%}"
    )
    print(f"{'T':>3} | {'Val Hoyer':>10} {'Val Nuc':>10} | {'1-cos Hoyer':>11} {'1-cos Nuc':>10} | {'1-cos_w H':>10} {'1-cos_w N':>10} | {'Bound delta':>11}")
    print("-" * 89)
    bf16 = res["bf16"]
    for i, T in enumerate(res["T"]):
        print(
            f"{T:3d} | {bf16['val_hoyer'][i]:10.2e} {bf16['val_nuc'][i]:10.2e} | "
            f"{bf16['grad_err_hoyer'][i]:11.2e} {bf16['grad_err_nuc'][i]:10.2e} | "
            f"{bf16['wgrad_err_hoyer'][i]:10.2e} {bf16['wgrad_err_nuc'][i]:10.2e} | "
            f"{res['bound_delta'][i]:11.2e}"
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, indent=2) + "\n")
        print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
