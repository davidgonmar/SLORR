import argparse
import gc
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import timm
from timm.data import create_transform, Mixup
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from lib.regularizer import low_rank_reg_loss
from lib.utils import seed_everything, get_wd_param_groups


PE_STEPS = 6
WARMUP_ITERS = 5
MEASURE_ITERS = 30
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

METHODS = ["baseline", "polar_express", "exact_svd"]

MODELS = [
    dict(
        name="resnet50",
        timm_name="resnet50.tv_in1k",
        recipe="resnet",
        batch_size=1024,
        lr=5e-5,
        wd=0.01,
        slorr_lambda=0.002,
        skip_layers=["conv1", "fc"],
        trained_rel=Path("resnet50-slorr") / "resnet50_lambda_0.002_lr_5e-5.pth",
    ),
    dict(
        name="vit_b",
        timm_name="vit_base_patch16_224",
        recipe="vit",
        batch_size=1024,
        lr=1e-5,
        wd=0.1,
        slorr_lambda=0.001,
        skip_layers=["patch_embed.proj", "head"],
        trained_rel=Path("vit-b-slorr") / "vit_base_lambda_0.001_lr_1e-5.pth",
    ),
    dict(
        name="vit_l",
        timm_name="vit_large_patch16_224",
        recipe="vit",
        batch_size=896,
        lr=1e-5,
        wd=0.1,
        slorr_lambda=0.001,
        skip_layers=["patch_embed.proj", "head"],
        trained_rel=Path("vit-l-slorr") / "vit_large_lambda_0.001_lr_1e-5.pth",
    ),
]


def get_reg_layers(model, skip_layers):
    layers = []
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
            if name not in skip_layers:
                layers.append(name)
    return layers


def build_transform(recipe):
    if recipe == "resnet":
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    IMAGE_SIZE, interpolation=transforms.InterpolationMode.BILINEAR
                ),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return create_transform(
        input_size=(3, IMAGE_SIZE, IMAGE_SIZE),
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


def build_mixup(recipe):
    if recipe == "resnet":
        return None
    return Mixup(
        mixup_alpha=0.8,
        cutmix_alpha=1.0,
        prob=1.0,
        switch_prob=0.5,
        mode="batch",
        label_smoothing=0.1,
        num_classes=1000,
    )


def make_loader(ds, batch_size, num_workers):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )


def build_model(cfg, weights, device, trained_path=None):
    model = timm.create_model(cfg["timm_name"], pretrained=True, num_classes=1000)
    if weights == "trained":
        assert trained_path is not None
        model.load_state_dict(torch.load(trained_path, map_location="cpu"))
    return model.to(device)


def build_opt(model, lr, wd):
    param_groups = get_wd_param_groups(
        model, weight_decay=wd, lorita_wd=0.0, is_lorita=False
    )
    return torch.optim.AdamW(param_groups, lr=lr)


def run_steps(method, model, opt, it, mixup_fn, reg_layers, slorr_lambda, device, n):
    for _ in range(n):
        opt.zero_grad(set_to_none=True)
        x, y = next(it)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if mixup_fn is not None:
            x, y = mixup_fn(x, y)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits, y)

        if method != "baseline":
            _ = low_rank_reg_loss(
                model,
                layer_names=reg_layers,
                reg_lambda=slorr_lambda,
                steps=PE_STEPS,
                exact=(method == "exact_svd"),
            )

        loss.backward()
        opt.step()


def time_steps(*step_args):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    run_steps(*step_args, MEASURE_ITERS)
    torch.cuda.synchronize()
    return float(time.perf_counter() - t0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rep", type=int, required=True)
    p.add_argument("--checkpoints_dir", type=str, default="", help="Optional directory containing trained checkpoints")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    seed_everything(args.seed + args.rep)
    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()
    device = "cuda"

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.rep)

    def run_one(method, cfg, weights, train_ds, trained_path=None):
        loader = make_loader(train_ds, cfg["batch_size"], args.num_workers)
        mixup_fn = build_mixup(cfg["recipe"])
        model = build_model(cfg, weights, device, trained_path=trained_path)
        reg_layers = get_reg_layers(model, cfg["skip_layers"])
        opt = build_opt(model, cfg["lr"], cfg["wd"])
        model.train()
        it = iter(loader)

        step_args = (
            method,
            model,
            opt,
            it,
            mixup_fn,
            reg_layers,
            cfg["slorr_lambda"],
            device,
        )
        run_steps(*step_args, WARMUP_ITERS)
        seconds = time_steps(*step_args)

        del model, opt, it, loader
        torch.cuda.empty_cache()
        gc.collect()

        return {
            "seconds": seconds,
            "avg_seconds_per_step": seconds / MEASURE_ITERS,
            "measure_iters": MEASURE_ITERS,
        }

    models_out = {}
    for cfg in MODELS:
        train_ds = datasets.ImageFolder(
            Path(args.data) / "train", transform=build_transform(cfg["recipe"])
        )
        trained_path = (
            Path(args.checkpoints_dir) / cfg["trained_rel"]
            if args.checkpoints_dir
            else None
        )
        weights_list = ["pretrained"]
        if trained_path is not None and trained_path.is_file():
            weights_list.append("trained")
        results = {}
        for weights in weights_list:
            methods = list(METHODS)
            rng.shuffle(methods)
            results[weights] = {}
            for method in methods:
                results[weights][method] = run_one(
                    method, cfg, weights, train_ds, trained_path=trained_path
                )
                print(cfg["name"], weights, method, results[weights][method])

        models_out[cfg["name"]] = {
            "batch_size": cfg["batch_size"],
            "trained_checkpoint": str(trained_path) if trained_path is not None else None,
            "results": results,
        }
        out = {
            "rep": args.rep,
            "warmup_iters": WARMUP_ITERS,
            "measure_iters": MEASURE_ITERS,
            "pe_steps": PE_STEPS,
            "gpu": torch.cuda.get_device_name(0),
            "models": models_out,
        }
        Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
