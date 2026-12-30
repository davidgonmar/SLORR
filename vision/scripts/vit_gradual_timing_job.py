import argparse
import gc
import json
import random
import re
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets
import timm
from timm.data import create_transform, Mixup
from timm.loss import SoftTargetCrossEntropy
from torch.optim.lr_scheduler import CosineAnnealingLR

from lib.regularizer import low_rank_reg_loss
from lib.utils import seed_everything, get_wd_param_groups
from q3r import AdamQ3R
from lorita import apply_lorita


Q3R_DEFAULT_TARGET_RANK = 0.1
Q3R_STEPS_VARIANTS = [5, 20, 50, 100, 300]
SLORR_PE_STEPS = 6
LORITA_WD = 0.1
WARMUP_ITERS = 10
MEASURE_ITERS = 300


VIT_SIZE_LADDER_10 = [
    dict(
        name="vit_ti",
        patch_size=16,
        embed_dim=192,
        depth=12,
        num_heads=3,
        mlp_ratio=4.0,
        batch_size=1024,
    ),
    dict(
        name="vit_256",
        patch_size=16,
        embed_dim=256,
        depth=12,
        num_heads=4,
        mlp_ratio=4.0,
        batch_size=1024,
    ),
    dict(
        name="vit_s",
        patch_size=16,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        batch_size=1024,
    ),
    dict(
        name="vit_512",
        patch_size=16,
        embed_dim=512,
        depth=12,
        num_heads=8,
        mlp_ratio=4.0,
        batch_size=1024,
    ),
    dict(
        name="vit_b",
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        batch_size=1024,
    ),
    dict(
        name="vit_b24",
        patch_size=16,
        embed_dim=768,
        depth=24,
        num_heads=12,
        mlp_ratio=4.0,
        batch_size=1024,
    ),
    dict(
        name="vit_960_24",
        patch_size=16,
        embed_dim=960,
        depth=24,
        num_heads=12,
        mlp_ratio=4.0,
        batch_size=1024,
    ),
    dict(
        name="vit_l",
        patch_size=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        batch_size=896,
    ),
    dict(
        name="vit_1152_28",
        patch_size=16,
        embed_dim=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        batch_size=720,
    ),
    dict(
        name="vit_h",
        patch_size=16,
        embed_dim=1280,
        depth=32,
        num_heads=16,
        mlp_ratio=4.0,
        batch_size=512,
    ),
]


def get_reg_layers_vit(model):
    exclude = {"patch_embed.proj", "head"}
    layers = []
    for name, module in model.named_modules():
        if (
            isinstance(module, (torch.nn.Linear, torch.nn.Conv2d))
            and name not in exclude
        ):
            layers.append(name)
    return layers


def build_train_dataset(data_root, image_size):
    tf = create_transform(
        input_size=(3, image_size, image_size),
        is_training=True,
        color_jitter=0.3,
        auto_augment="rand-m9-mstd0.5-inc1",
        interpolation="bicubic",
        re_prob=0.25,
        re_mode="pixel",
        re_count=1,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    )
    return datasets.ImageFolder(Path(data_root) / "train", transform=tf)


def make_loader(ds, batch_size, num_workers):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_dummy_vit(cfg, device):
    assert (
        cfg["embed_dim"] % cfg["num_heads"] == 0
    ), f"embed_dim not divisible by num_heads: {cfg}"
    return timm.create_model(
        "vit_base_patch16_224",
        pretrained=False,
        num_classes=1000,
        patch_size=cfg["patch_size"],
        embed_dim=cfg["embed_dim"],
        depth=cfg["depth"],
        num_heads=cfg["num_heads"],
        mlp_ratio=cfg.get("mlp_ratio", 4.0),
        qkv_bias=True,
    ).to(device)


def q3r_steps_from_method(method: str) -> int | None:
    m = re.fullmatch(r"q3r_s(\d+)", method)
    if m:
        return int(m.group(1))
    return None


def build_opt(method, model, reg_layers, lr, wd, q3r_lambda):
    if method == "lorita":
        model = apply_lorita(model, reg_layers)

    param_groups = get_wd_param_groups(
        model,
        weight_decay=wd,
        lorita_wd=LORITA_WD,
        is_lorita=(method == "lorita"),
    )

    q3r_steps = q3r_steps_from_method(method)
    if q3r_steps is not None:
        trainable_modules = {}
        for name, module in model.named_modules():
            if name in reg_layers:
                trainable_modules[module] = None
        opt = AdamQ3R(
            param_groups,
            trainable_modules=trainable_modules,
            lr=lr,
            target_rank=Q3R_DEFAULT_TARGET_RANK,
            lmbda=q3r_lambda,
            steps=q3r_steps,
        )
    else:
        opt = torch.optim.AdamW(param_groups, lr=lr)

    return model, opt


def step_n(
    method,
    model,
    opt,
    sched,
    device,
    slorr_lambda,
    reg_layers,
    it,
    mixup_fn,
    soft_ce,
    n,
):
    for _ in range(n):
        opt.zero_grad(set_to_none=True)
        x, y = next(it)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        x, y = mixup_fn(x, y)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = soft_ce(logits, y)

        if method == "slorr":
            _ = low_rank_reg_loss(
                model,
                layer_names=reg_layers,
                reg_lambda=slorr_lambda,
                steps=SLORR_PE_STEPS,
            )

        loss.backward()
        opt.step()
        sched.step()


def measure_n(
    method,
    model,
    opt,
    sched,
    device,
    slorr_lambda,
    reg_layers,
    it,
    mixup_fn,
    soft_ce,
    n,
):
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(n):
        opt.zero_grad()
        x, y = next(it)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        x, y = mixup_fn(x, y)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = soft_ce(logits, y)

        if method == "slorr":
            _ = low_rank_reg_loss(
                model,
                layer_names=reg_layers,
                reg_lambda=slorr_lambda,
                steps=SLORR_PE_STEPS,
            )

        loss.backward()
        opt.step()
        sched.step()

    torch.cuda.synchronize()
    dt = float(time.perf_counter() - t0)
    peak = float(torch.cuda.max_memory_allocated())
    return dt, peak


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out_vit", required=True)
    p.add_argument("--rep", type=int, required=True)

    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--num_workers", type=int, default=8)

    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--wd", type=float, default=0.1)

    p.add_argument("--slorr_lambda", type=float, default=1e-1)
    p.add_argument("--q3r_lambda", type=float, default=1e-1)

    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    seed_everything(args.seed + args.rep)
    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()
    device = "cuda"

    torch.manual_seed(args.seed + args.rep)
    torch.cuda.manual_seed_all(args.seed + args.rep)

    Path(args.out_vit).parent.mkdir(parents=True, exist_ok=True)

    train_ds = build_train_dataset(args.data, args.image_size)
    soft_ce = SoftTargetCrossEntropy()

    def build_runtime(method, cfg):
        loader = make_loader(train_ds, cfg["batch_size"], args.num_workers)
        mixup_fn = Mixup(
            mixup_alpha=0.8,
            cutmix_alpha=1.0,
            prob=1.0,
            switch_prob=0.5,
            mode="batch",
            label_smoothing=0.1,
            num_classes=1000,
        )

        model = build_dummy_vit(cfg, device)
        reg_layers = get_reg_layers_vit(model)
        model, opt = build_opt(
            method,
            model,
            reg_layers,
            lr=args.lr,
            wd=args.wd,
            q3r_lambda=args.q3r_lambda,
        )
        sched = CosineAnnealingLR(opt, T_max=max(1, 30 * len(loader)))
        model.train()
        it = iter(loader)
        return model, opt, sched, reg_layers, it, loader, mixup_fn

    def run_one(method, cfg):
        model, opt, sched, reg_layers, it, loader, mixup_fn = build_runtime(method, cfg)

        step_n(
            method,
            model,
            opt,
            sched,
            device,
            args.slorr_lambda,
            reg_layers,
            it,
            mixup_fn,
            soft_ce,
            WARMUP_ITERS,
        )

        seconds, peak_bytes = measure_n(
            method,
            model,
            opt,
            sched,
            device,
            args.slorr_lambda,
            reg_layers,
            it,
            mixup_fn,
            soft_ce,
            MEASURE_ITERS,
        )

        del model, opt, sched, it, loader, mixup_fn
        torch.cuda.empty_cache()
        gc.collect()

        return {
            "seconds": seconds,
            "avg_seconds_per_step": seconds / MEASURE_ITERS,
            "measure_iters": MEASURE_ITERS,
            "peak_mem_bytes": peak_bytes,
        }

    vit_models_out = {}
    rng = random.Random(args.rep)

    model_plan = list(reversed(VIT_SIZE_LADDER_10))  # BIG -> SMALL default
    rng.shuffle(model_plan)

    for cfg in model_plan:
        tmp = build_dummy_vit(cfg, device="cpu")
        params = int(count_params(tmp))
        del tmp

        results = {}
        q3r_methods = [f"q3r_s{s}" for s in Q3R_STEPS_VARIANTS]
        methods = ["baseline", "lorita", *q3r_methods, "slorr"]
        rng.shuffle(methods)
        for method in methods:
            results[method] = run_one(method, cfg)

        vit_models_out[cfg["name"]] = {"cfg": cfg, "params": params, "results": results}
        print(
            f"[ViT] done {cfg['name']}  params={params/1e6:.2f}M  batch={cfg['batch_size']}"
        )

    vit_out = {
        "rep": args.rep,
        "warmup_iters": WARMUP_ITERS,
        "measure_iters": MEASURE_ITERS,
        "q3r_target_rank": Q3R_DEFAULT_TARGET_RANK,
        "q3r_steps_variants": Q3R_STEPS_VARIANTS,
        "slorr_lambda": args.slorr_lambda,
        "lorita_wd": LORITA_WD,
        "randomize_order_seed": args.rep,
        "vit_models": vit_models_out,
    }
    Path(args.out_vit).write_text(json.dumps(vit_out))
    print(vit_out)


if __name__ == "__main__":
    main()
