import argparse
import time
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

import wandb

from lib.regularizer import low_rank_reg_loss, nuc_norm_reg_loss, AdamSLORRDecoup
from lib.utils import seed_everything, seed_worker, get_wd_param_groups
from q3r import AdamQ3R
from lorita import merge_lorita, apply_lorita


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224


def get_reg_layers(model):
    layers = []
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
            if name not in ["conv1", "fc"]:
                layers.append(name)
    return layers


def parse_args():
    p = argparse.ArgumentParser("ImageNet post-training (standard + regularization)")
    p.add_argument(
        "--data", type=str, required=True, help="ImageNet root with train/ and val/"
    )
    p.add_argument("--pe_steps", type=int, default=6, help="Steps for SLORR")
    p.add_argument("--pe_exact", action="store_true", help="Polar factor from an exact SVD instead of Polar Express")
    p.add_argument("--model_name", type=str, default="resnet50")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--warmup_epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--lorita_wd", type=float, default=0.0)
    p.add_argument("--slorr_lambda", type=float, default=1e-1)
    p.add_argument(
        "--q3r_target_rank", type=float, default=0.2, help="Target rank for Q3R"
    )
    p.add_argument(
        "--q3r_lambda", type=float, default=1e-1, help="Regularization lambda for Q3R"
    )
    p.add_argument(
        "--method",
        type=str,
        choices=["slorr", "slorr_nuc", "q3r", "lorita", "slorr_decoup"],
        default="slorr",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_path", type=str, default="imagenet_posttrain.pt")
    p.add_argument("--pretrained", action="store_true")
    p.add_argument(
        "--pretrained_path",
        type=str,
        default="",
        help="optional .pt state_dict to load",
    )
    p.add_argument("--wandb_name", type=str, required=True)
    p.add_argument("--wandb_project", type=str, required=True)
    return p.parse_args()


def evaluate(model, loader, device):
    model.eval()
    total, loss_sum = 0, 0.0
    correct1, correct5 = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss_sum += loss.item() * y.size(0)
            total += y.size(0)

            pred1 = logits.argmax(dim=1)
            correct1 += (pred1 == y).sum().item()

            top5 = logits.topk(k=min(5, logits.size(1)), dim=1).indices
            correct5 += top5.eq(y.view(-1, 1)).any(dim=1).sum().item()

    return loss_sum / total, correct1 / total, correct5 / total


def main():
    args = parse_args()
    seed_everything(args.seed)
    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()
    device = "cuda"

    wandb.init(name=args.wandb_name, project=args.wandb_project)
    if args.method == "slorr":
        wandb.config.update({"slorr_lambda": args.slorr_lambda}, allow_val_change=False)
    elif args.method == "slorr_nuc":
        wandb.config.update({"slorr_lambda": args.slorr_lambda}, allow_val_change=False)
    elif args.method == "q3r":
        wandb.config.update(
            {
                "q3r_target_rank": args.q3r_target_rank,
                "q3r_lambda": args.q3r_lambda,
            },
            allow_val_change=False,
        )
    elif args.method == "slorr_decoup":
        wandb.config.update(
            {
                "slorr_lambda": args.slorr_lambda,
            },
            allow_val_change=False,
        )
    elif args.method == "lorita":
        wandb.config.update({"lorita_wd": args.lorita_wd}, allow_val_change=False)

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                IMAGE_SIZE, interpolation=transforms.InterpolationMode.BILINEAR
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    val_resize = 256
    val_tf = transforms.Compose(
        [
            transforms.Resize(
                val_resize, interpolation=transforms.InterpolationMode.BILINEAR
            ),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    train_ds = datasets.ImageFolder(Path(args.data) / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(Path(args.data) / "val", transform=val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=seed_worker,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )

    _model_id = args.model_name
    if _model_id == "resnet50":
        _model_id = "resnet50.tv_in1k"
    model = timm.create_model(
        _model_id, pretrained=args.pretrained, num_classes=1000
    ).to(device)

    if args.pretrained_path:
        state = torch.load(args.pretrained_path, map_location=device)
        model.load_state_dict(state)

    reg_layers = get_reg_layers(model)
    print("Regularizing layers:", reg_layers)

    if args.method == "lorita":
        model = apply_lorita(model, reg_layers)

    param_groups = get_wd_param_groups(
        model,
        weight_decay=args.wd,
        lorita_wd=args.lorita_wd,
        is_lorita=(args.method == "lorita"),
    )
    if args.method == "q3r":
        trainable_modules = {}
        for name, module in model.named_modules():
            if name in reg_layers:
                trainable_modules[module] = None
        optimizer = AdamQ3R(
            param_groups,
            trainable_modules=trainable_modules,
            lr=args.lr,
            target_rank=args.q3r_target_rank,
            lmbda=args.q3r_lambda,
        )
    elif args.method == "slorr_decoup":
        optimizer = AdamSLORRDecoup(
            param_groups,
            model=model,
            layer_names=reg_layers,
            lr=args.lr,
            weight_decay=args.wd,
            slorr_lambda=args.slorr_lambda,
            steps=args.pe_steps,
        )
    else:
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr)

    print("Model:")
    print(model)
    print("Optimizer:")
    print(optimizer)

    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)
    main_steps = max(1, total_steps - warmup_steps)

    cosine = CosineAnnealingLR(optimizer, T_max=main_steps, eta_min=args.lr * 0.1)
    if warmup_steps > 0:
        warmup = LinearLR(
            optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_steps
        )
        scheduler = SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
        )
    else:
        scheduler = cosine

    global_step = 0
    log_every = max(1, len(train_loader) // 50)
    eval_every = max(1, len(train_loader) // 2)

    val_loss, val_top1, val_top5 = evaluate(model, val_loader, device)
    print(
        f"epoch 0 val_loss {val_loss:.4f} val_top1 {val_top1:.4f} val_top5 {val_top5:.4f}"
    )
    wandb.log(
        {
            "val_loss": val_loss,
            "val_top1": val_top1,
            "val_top5": val_top5,
        },
        step=global_step,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum, total = 0.0, 0
        regloss_last = 0.0

        for i, (x, y) in enumerate(train_loader, start=1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits, y)

            if args.method == "slorr":
                regloss = low_rank_reg_loss(
                    model,
                    layer_names=reg_layers,
                    reg_lambda=args.slorr_lambda,
                    steps=args.pe_steps,
                    exact=args.pe_exact,
                )
            elif args.method == "slorr_nuc":
                regloss = nuc_norm_reg_loss(
                    model,
                    layer_names=reg_layers,
                    reg_lambda=args.slorr_lambda,
                    steps=args.pe_steps,
                    exact=args.pe_exact,
                )
            elif args.method in ("q3r", "lorita", "slorr_decoup"):
                regloss = torch.tensor(0.0).to(device)
            else:
                raise ValueError(f"Unknown method {args.method}")

            loss.backward()
            optimizer.step()
            scheduler.step()

            if args.method == "slorr_decoup":
                regloss_last = float(optimizer.last_reg_loss)
            else:
                regloss_last = float(regloss)
            loss_sum += loss.item() * y.size(0)
            total += y.size(0)

            global_step += 1

            if (i % log_every) == 0:
                logdict = {
                    "train_loss_step": float(loss.item()),
                    "epoch": epoch,
                }
                if args.method in ("slorr", "slorr_nuc", "slorr_decoup"):
                    logdict["regloss_step"] = regloss_last
                wandb.log(
                    logdict,
                    step=global_step,
                )

            if (i % eval_every) == 0:
                val_loss_s, val_top1_s, val_top5_s = evaluate(model, val_loader, device)
                wandb.log(
                    {
                        "val_loss": val_loss_s,
                        "val_top1": val_top1_s,
                        "val_top5": val_top5_s,
                        "epoch": epoch,
                    },
                    step=global_step,
                )
                model.train()

        train_loss = loss_sum / total
        val_loss, val_top1, val_top5 = evaluate(model, val_loader, device)
        elapsed = time.time() - t0

        print(
            f"epoch {epoch} train_loss {train_loss:.4f} "
            f"val_loss {val_loss:.4f} val_top1 {val_top1:.4f} val_top5 {val_top5:.4f} "
            f"time {elapsed:.1f}s regloss {regloss_last:.4f}"
        )

        wandb.log(
            {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_top1": val_top1,
                "val_top5": val_top5,
                "regloss": regloss_last,
                "epoch_time": elapsed,
            },
            step=global_step,
        )

        to_save = merge_lorita(model) if args.method == "lorita" else model
        torch.save(to_save.state_dict(), args.save_path)

    details = {
        "wandb_run_id": wandb.run.id,
        "final_val_loss": val_loss,
        "final_val_top1": val_top1,
        "final_val_top5": val_top5,
        **vars(args),
        "reg_layers": reg_layers,
    }
    save_path = Path(args.save_path)
    details_path = save_path.with_name(save_path.stem + "_details.json")
    with open(details_path, "w") as f:
        json.dump(details, f, indent=4)


if __name__ == "__main__":
    main()
