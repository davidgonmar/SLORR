import copy
from collections import OrderedDict
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _svd_sqrt_factors(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    dt = w.dtype
    wf = w.float() if dt in (torch.float16, torch.bfloat16) else w
    u, s, vh = torch.linalg.svd(wf, full_matrices=False)
    ss = torch.sqrt(s)
    a = u * ss.unsqueeze(0)
    b = ss.unsqueeze(1) * vh
    return a.to(dt), b.to(dt)


def _set_module(root: nn.Module, name: str, module: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = module
    else:
        setattr(parent, last, module)


class LoRITaLinear2(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None):
        super().__init__()
        r = min(out_features, in_features)
        self.in_features = in_features
        self.out_features = out_features
        self.rank = r
        self.a = nn.Parameter(torch.empty(out_features, r, device=device, dtype=dtype))
        self.b = nn.Parameter(torch.empty(r, in_features, device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, layer: nn.Linear) -> "LoRITaLinear2":
        m = cls(
            layer.in_features,
            layer.out_features,
            bias=layer.bias is not None,
            device=layer.weight.device,
            dtype=layer.weight.dtype,
        )
        with torch.no_grad():
            a, b = _svd_sqrt_factors(layer.weight)
            m.a.copy_(a)
            m.b.copy_(b)
            if layer.bias is not None:
                m.bias.copy_(layer.bias)
        return m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.a @ self.b, self.bias)


def apply_lorita(model: nn.Module, layer_filter: List[str]) -> int:
    repl = []
    for name, module in model.named_modules():
        if not any(f in name for f in layer_filter):
            continue
        if isinstance(module, nn.Linear):
            repl.append((name, LoRITaLinear2.from_linear(module)))
    for name, new_mod in repl:
        _set_module(model, name, new_mod)
    return len(repl)


def merge_lorita(model: nn.Module, inplace: bool = False) -> nn.Module:
    m = model if inplace else copy.deepcopy(model)
    repl = []
    for name, mod in m.named_modules():
        if isinstance(mod, LoRITaLinear2):
            base = nn.Linear(mod.in_features, mod.out_features, bias=mod.bias is not None).to(mod.a.device, mod.a.dtype)
            with torch.no_grad():
                base.weight.copy_(mod.a @ mod.b)
                if mod.bias is not None:
                    base.bias.copy_(mod.bias)
            repl.append((name, base))
    for name, new_mod in repl:
        _set_module(m, name, new_mod)
    return m


def has_lorita(model: nn.Module) -> bool:
    return any(isinstance(module, LoRITaLinear2) for module in model.modules())


def lorita_merged_state_dict(model: nn.Module):
    state_dict = model.state_dict()
    if not has_lorita(model):
        return state_dict

    merged = OrderedDict()
    lorita_names = {
        name
        for name, module in model.named_modules()
        if name and isinstance(module, LoRITaLinear2)
    }

    for key, value in state_dict.items():
        if key.endswith(".a") or key.endswith(".b"):
            module_name = key.rsplit(".", 1)[0]
            if module_name in lorita_names:
                continue
        merged[key] = value

    for name, module in model.named_modules():
        if not isinstance(module, LoRITaLinear2):
            continue
        weight_key = f"{name}.weight"
        merged[weight_key] = (module.a @ module.b).detach()

    if hasattr(state_dict, "_metadata"):
        merged._metadata = state_dict._metadata  # type: ignore[attr-defined]
    return merged
