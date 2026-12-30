import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def _svd_sqrt_factors(w):
    dt = w.dtype
    wf = w.float() if dt in (torch.float16, torch.bfloat16) else w
    u, s, vh = torch.linalg.svd(wf, full_matrices=False)
    ss = torch.sqrt(s)
    a = u * ss.unsqueeze(0)
    b = ss.unsqueeze(1) * vh
    return a.to(dt), b.to(dt)


def _set_module(root, name, module):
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
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
        super().__init__()
        r = min(out_features, in_features)
        self.in_features = in_features
        self.out_features = out_features
        self.rank = r
        self.a = nn.Parameter(torch.empty(out_features, r, device=device, dtype=dtype))
        self.b = nn.Parameter(torch.empty(r, in_features, device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(
                torch.empty(out_features, device=device, dtype=dtype)
            )
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, layer):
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

    def forward(self, x):
        return F.linear(x, self.a @ self.b, self.bias)


class LoRITaConv2d2(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if groups != 1:
            raise NotImplementedError("groups != 1 not supported")
        kh, kw = (
            (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kh, kw)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        flat_in = in_channels * kh * kw
        r = min(out_channels, flat_in)
        self.rank = r
        self.a = nn.Parameter(torch.empty(out_channels, r, device=device, dtype=dtype))
        self.b = nn.Parameter(torch.empty(r, flat_in, device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(
                torch.empty(out_channels, device=device, dtype=dtype)
            )
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_conv2d(cls, layer):
        m = cls(
            layer.in_channels,
            layer.out_channels,
            layer.kernel_size,
            stride=layer.stride,
            padding=layer.padding,
            dilation=layer.dilation,
            groups=layer.groups,
            bias=layer.bias is not None,
            device=layer.weight.device,
            dtype=layer.weight.dtype,
        )
        with torch.no_grad():
            wmat = layer.weight.view(layer.out_channels, -1)
            a, b = _svd_sqrt_factors(wmat)
            m.a.copy_(a)
            m.b.copy_(b)
            if layer.bias is not None:
                m.bias.copy_(layer.bias)
        return m

    def forward(self, x):
        w = (self.a @ self.b).view(
            self.out_channels, self.in_channels, *self.kernel_size
        )
        return F.conv2d(
            x,
            w,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )


def apply_lorita(model, target_layers):
    repl = []
    for name, module in model.named_modules():
        if name not in target_layers:
            continue
        if isinstance(module, nn.Linear):
            repl.append((name, LoRITaLinear2.from_linear(module)))
        elif isinstance(module, nn.Conv2d):
            repl.append((name, LoRITaConv2d2.from_conv2d(module)))
    for name, new_mod in repl:
        _set_module(model, name, new_mod)
    return model


def merge_lorita(model, inplace=False):
    m = model if inplace else copy.deepcopy(model)
    repl = []
    for name, mod in m.named_modules():

        if isinstance(mod, LoRITaLinear2):
            base = nn.Linear(
                mod.in_features, mod.out_features, bias=mod.bias is not None
            ).to(mod.a.device, mod.a.dtype)
            with torch.no_grad():
                base.weight.copy_(mod.a @ mod.b)
                if mod.bias is not None:
                    base.bias.copy_(mod.bias)
            repl.append((name, base))
        elif isinstance(mod, LoRITaConv2d2):
            base = nn.Conv2d(
                mod.in_channels,
                mod.out_channels,
                mod.kernel_size,
                stride=mod.stride,
                padding=mod.padding,
                dilation=mod.dilation,
                groups=mod.groups,
                bias=mod.bias is not None,
            ).to(mod.a.device, mod.a.dtype)
            with torch.no_grad():
                base.weight.copy_(
                    (mod.a @ mod.b).view(
                        mod.out_channels, mod.in_channels, *mod.kernel_size
                    )
                )
                if mod.bias is not None:
                    base.bias.copy_(mod.bias)
            repl.append((name, base))
    for name, new_mod in repl:
        _set_module(m, name, new_mod)
    return m
