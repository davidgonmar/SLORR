import argparse
import gc
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
from timm.data import create_transform
from timm.data.mixup import Mixup
from timm.loss import SoftTargetCrossEntropy
from torch.optim.lr_scheduler import CosineAnnealingLR

from lib.regularizer import low_rank_reg_loss, AdamSLORRDecoup
from lib.utils import seed_everything, get_wd_param_groups
from q3r import AdamQ3R
from lorita import apply_lorita

Q3R_STEPS_SET = [20, 50, 100, 300]  # steps sweep at rank=0.1 (steps=5 covered by rank sweep)
Q3R_RANKS_SET = [0.01, 0.05, 0.1, 0.15]  # rank sweep at steps=5
Q3R_DEFAULT_TARGET_RANK = 0.1
SLORR_PE_STEPS_SET = [6, 8, 10]
LORITA_WD = 0.1
WARMUP_ITERS = 10
MEASURE_ITERS = 300


def get_reg_layers(model, model_name: str):
    if "vit" in model_name:
        exclude = {"patch_embed.proj", "head"}
    elif "resnet" in model_name:
        exclude = {"conv1", "fc"}
    else:
        exclude = set()

    layers = []
    for name, module in model.named_modules():
        if (
            isinstance(module, (torch.nn.Linear, torch.nn.Conv2d))
            and name not in exclude
        ):
            layers.append(name)
    return layers


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_vit_loader(data_root, image_size, batch_size, num_workers):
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
    ds = datasets.ImageFolder(Path(data_root) / "train", transform=tf)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )


def build_resnet_loader(data_root, image_size, batch_size, num_workers):
    tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size, interpolation=transforms.InterpolationMode.BILINEAR
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    ds = datasets.ImageFolder(Path(data_root) / "train", transform=tf)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )


def build_model_opt(
    method,
    model_name,
    lr,
    wd,
    device,
    q3r_target_rank,
    q3r_lambda,
    q3r_steps,
    slorr_pe_steps,
    slorr_lambda,
    pretrained,
):
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=1000).to(
        device
    )

    reg_layers = get_reg_layers(model, model_name)

    if method == "lorita":
        model = apply_lorita(model, reg_layers)

    param_groups = get_wd_param_groups(
        model,
        weight_decay=wd,
        lorita_wd=LORITA_WD,
        is_lorita=(method == "lorita"),
    )

    if method == "q3r":
        trainable_modules = {}
        for name, module in model.named_modules():
            if name in reg_layers:
                trainable_modules[module] = None
        opt = AdamQ3R(
            param_groups,
            trainable_modules=trainable_modules,
            lr=lr,
            target_rank=q3r_target_rank,
            lmbda=q3r_lambda,
            steps=q3r_steps,
        )
    elif method == "slorr_decoup":
        opt = AdamSLORRDecoup(
            param_groups,
            model=model,
            layer_names=reg_layers,
            lr=lr,
            weight_decay=wd,
            slorr_lambda=slorr_lambda,
            steps=slorr_pe_steps,
        )
    else:
        opt = torch.optim.AdamW(param_groups, lr=lr)

    return model, opt, reg_layers


def step_n(
    method,
    model,
    opt,
    sched,
    device,
    slorr_lambda,
    slorr_pe_steps,
    reg_layers,
    it,
    n,
    mixup_fn=None,
    loss_fn=None,
):
    for _ in range(n):
        x, y = next(it)
        x = x.to(device)
        y = y.to(device)

        if mixup_fn is not None:
            x, y = mixup_fn(x, y)

        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            logits = model(x)
            if loss_fn is not None:
                loss = loss_fn(logits, y)
            else:
                loss = F.cross_entropy(logits, y)

        if method == "slorr":
            _ = low_rank_reg_loss(
                model,
                layer_names=reg_layers,
                reg_lambda=slorr_lambda,
                steps=slorr_pe_steps,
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
    slorr_pe_steps,
    reg_layers,
    it,
    n,
    mixup_fn=None,
    loss_fn=None,
):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(n):
        x, y = next(it)
        x = x.to(device)
        y = y.to(device)

        if mixup_fn is not None:
            x, y = mixup_fn(x, y)

        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            logits = model(x)
            if loss_fn is not None:
                loss = loss_fn(logits, y)
            else:
                loss = F.cross_entropy(logits, y)

        if method == "slorr":
            _ = low_rank_reg_loss(
                model,
                layer_names=reg_layers,
                reg_lambda=slorr_lambda,
                steps=slorr_pe_steps,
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
    p.add_argument("--out", required=True, help="Output JSON results")
    p.add_argument(
        "--model_name",
        required=True,
        choices=["resnet18", "resnet50.tv_in1k", "vit_base_patch16_224", "vit_large_patch16_224"],
        help="Specific model to run",
    )

    p.add_argument("--rep", type=int, required=True)
    p.add_argument("--num_workers", type=int, default=8)

    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--wd", type=float, default=0.1)

    p.add_argument("--slorr_lambda", type=float, default=1e-1)
    p.add_argument("--q3r_lambda", type=float, default=1e-1)

    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    # Model Configuration
    model_name = args.model_name
    image_size = 224

    if model_name == "vit_large_patch16_224":
        batch_size = 896
        is_vit = True
    elif model_name == "vit_base_patch16_224":
        batch_size = 1024
        is_vit = True
    elif model_name == "resnet50.tv_in1k":
        batch_size = 1024
        is_vit = False
    elif model_name == "resnet18":
        batch_size = 1024
        is_vit = False
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    seed_everything(args.seed + args.rep)

    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()

    torch.manual_seed(args.seed + args.rep)
    torch.cuda.manual_seed_all(args.seed + args.rep)

    device = "cuda"

    def run_variant(
        method,
        model_name,
        loader,
        params,
        q3r_steps=None,
        q3r_target_rank=None,
        slorr_pe_steps=None,
        mixup_fn=None,
        loss_fn=None,
    ):
        _q3r_steps = q3r_steps or 5
        _q3r_rank = (
            q3r_target_rank
            if q3r_target_rank is not None
            else Q3R_DEFAULT_TARGET_RANK
        )
        _slorr_pe_steps = slorr_pe_steps or 6

        model, opt, reg_layers = build_model_opt(
            method,
            model_name,
            args.lr,
            args.wd,
            device,
            _q3r_rank,
            args.q3r_lambda,
            _q3r_steps,
            _slorr_pe_steps,
            args.slorr_lambda,
            args.pretrained,
        )
        sched = CosineAnnealingLR(opt, T_max=max(1, 30 * len(loader)))
        model.train()
        it = iter(loader)

        step_n(
            method,
            model,
            opt,
            sched,
            device,
            args.slorr_lambda,
            _slorr_pe_steps,
            reg_layers,
            it,
            WARMUP_ITERS,
            mixup_fn=mixup_fn,
            loss_fn=loss_fn,
        )

        seconds, peak_bytes = measure_n(
            method,
            model,
            opt,
            sched,
            device,
            args.slorr_lambda,
            _slorr_pe_steps,
            reg_layers,
            it,
            MEASURE_ITERS,
            mixup_fn=mixup_fn,
            loss_fn=loss_fn,
        )

        del model, opt, reg_layers, sched, it
        torch.cuda.empty_cache()
        gc.collect()

        return {
            "params": params,
            "seconds": seconds,
            "avg_seconds_per_step": seconds / MEASURE_ITERS,
            "measure_iters": MEASURE_ITERS,
            "peak_mem_bytes": peak_bytes,
        }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    results = {}
    if is_vit:
        loader = build_vit_loader(args.data, image_size, batch_size, args.num_workers)
        mixup_fn = Mixup(
            mixup_alpha=0.8,
            cutmix_alpha=1.0,
            prob=1.0,
            switch_prob=0.5,
            mode="batch",
            label_smoothing=0.1,
            num_classes=1000,
        )
        loss_fn = SoftTargetCrossEntropy()
    else:
        loader = build_resnet_loader(
            args.data, image_size, batch_size, args.num_workers
        )
        mixup_fn = None
        loss_fn = None

    # Build experiment plan
    experiment_plan = []

    for method in ["baseline", "lorita"]:
        experiment_plan.append((method, method, {"params": {}}))

    # Q3R rank sweep (steps=5 fixed)
    for rank in Q3R_RANKS_SET:
        key = f"q3r:steps=5,rank={rank}"
        experiment_plan.append(
            (
                key,
                "q3r",
                {
                    "params": {"steps": 5, "rank": rank},
                    "q3r_steps": 5,
                    "q3r_target_rank": rank,
                },
            )
        )

    # Q3R steps sweep (rank=0.1 fixed; steps=5 already covered above)
    for qsteps in Q3R_STEPS_SET:
        key = f"q3r:steps={qsteps},rank=0.1"
        experiment_plan.append(
            (
                key,
                "q3r",
                {
                    "params": {"steps": qsteps, "rank": 0.1},
                    "q3r_steps": qsteps,
                    "q3r_target_rank": 0.1,
                },
            )
        )
    # SLORR pe_steps sweep
    for pesteps in SLORR_PE_STEPS_SET:
        experiment_plan.append(
            (
                f"slorr:pe_steps={pesteps}",
                "slorr",
                {"params": {"pe_steps": pesteps}, "slorr_pe_steps": pesteps},
            )
        )

    # SLORR-decoup pe_steps sweep
    for pesteps in SLORR_PE_STEPS_SET:
        experiment_plan.append(
            (
                f"slorr_decoup:pe_steps={pesteps}",
                "slorr_decoup",
                {"params": {"pe_steps": pesteps}, "slorr_pe_steps": pesteps},
            )
        )

    rng = random.Random(args.rep)
    rng.shuffle(experiment_plan)
    method_order = [key for key, _, _ in experiment_plan]

    # Run experiments
    for key, method, run_kwargs in experiment_plan:
        results[key] = run_variant(
            method,
            model_name,
            loader,
            mixup_fn=mixup_fn,
            loss_fn=loss_fn,
            **run_kwargs,
        )

    out = {
        "rep": args.rep,
        "warmup_iters": WARMUP_ITERS,
        "measure_iters": MEASURE_ITERS,
        "method_order": method_order,
        "results_per_step": results,
        "q3r_target_rank": Q3R_DEFAULT_TARGET_RANK,
        "slorr_lambda": args.slorr_lambda,
        "lorita_wd": LORITA_WD,
        "model_name": model_name,
        "batch_size": batch_size,
    }
    Path(args.out).write_text(json.dumps(out))
    print(args.out)


if __name__ == "__main__":
    main()
