import argparse
import json
import re
from pathlib import Path
import copy
import gc

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import timm

from balf.factorization.factorize import (
    to_low_rank_activation_aware_auto,
    to_low_rank_activation_aware_manual,
    to_low_rank_manual,
)
from balf.utils import (
    count_model_flops,
    get_all_convs_and_linears,
    make_factorization_cache_location,
    maybe_retrieve_activation_cache,
)

from lib.utils import seed_everything


def evaluate_vision_model(model, dataloader):
    model.eval()
    loss_fn = torch.nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    device = next(model.parameters()).device
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            out = model(x)
            loss = loss_fn(out, y)
            total_loss += loss.item() * x.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += x.size(0)
    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
    }


parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("--model_name", required=True)
parser.add_argument("--model_path", default="original")
parser.add_argument("--results_dir", required=True)
parser.add_argument("--train_dir", required=True)
parser.add_argument("--val_dir", required=True)
parser.add_argument(
    "--mode",
    default="flops_auto",
    choices=[
        "flops_auto",
        "params_auto",
        "energy_act_aware",
        "rank",
        "energy",
        "params",
    ],
)
parser.add_argument("--ratio", type=float, required=True)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--batch_size_eval", type=int, default=256)
parser.add_argument("--batch_size_cache", type=int, default=128)
parser.add_argument("--calib_size", type=int, default=8192)
parser.add_argument("--eval_subset_size", type=int, default=-1)
parser.add_argument("--reg_method", default="original")
parser.add_argument("--reg_tag", default="original")
parser.add_argument("--reg_wd", type=float, default=None)
parser.add_argument("--reg_lambda", type=float, default=None)
parser.add_argument("--reg_target_rank", type=float, default=None)
args = parser.parse_args()

base_model_name = args.model_name
base_model_path = args.model_path

reg_params = {}
if args.reg_wd is not None:
    reg_params["wd"] = float(args.reg_wd)
if args.reg_lambda is not None:
    reg_params["lambda"] = float(args.reg_lambda)
if args.reg_target_rank is not None:
    reg_params["target_rank"] = float(args.reg_target_rank)

seed_everything(args.seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda"

model_fns = {
    "resnet18": lambda: timm.create_model(
        "resnet18.tv_in1k", pretrained=True, num_classes=1000
    ),
    "resnet50": lambda: timm.create_model(
        "resnet50.tv_in1k", pretrained=True, num_classes=1000
    ),
    "vit_b_16": lambda: timm.create_model(
        "vit_base_patch16_224", pretrained=True, num_classes=1000
    ),
    "vit_l_16": lambda: timm.create_model(
        "vit_large_patch16_224", pretrained=True, num_classes=1000
    ),
}

print("loading model", args.model_name)

if args.model_path == "original":
    model = model_fns[args.model_name]()
else:
    model = model_fns[args.model_name]()
    ckpt = torch.load(args.model_path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    model.load_state_dict(ckpt, strict=True)

model = model.to(device).eval()

# We use the cfg used in timm
# See also https://huggingface.co/spaces/Roll20/pet_score/blob/b258ef28152ab0d5b377d9142a23346f863c1526/lib/timm/data/transforms_factory.py for computing the resize_size
if args.model_name in ["vit_b_16", "vit_l_16"]:
    imagenet_mean = (0.5, 0.5, 0.5)
    imagenet_std = (0.5, 0.5, 0.5)
    interp_mode = transforms.InterpolationMode.BICUBIC
    resize_size = 248  # 224 / 0.9
elif args.model_name in ["resnet18", "resnet50"]:
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)
    interp_mode = transforms.InterpolationMode.BILINEAR
    resize_size = 256  # 224 / 0.875

tf = transforms.Compose(
    [
        transforms.Resize(resize_size, interpolation=interp_mode),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ]
)

eval_ds = datasets.ImageFolder(args.val_dir, transform=tf)
if args.eval_subset_size > 0 and args.eval_subset_size < len(eval_ds):
    g = torch.Generator().manual_seed(args.seed + 12345)
    perm = torch.randperm(len(eval_ds), generator=g)[: args.eval_subset_size]
    eval_ds = Subset(eval_ds, perm.tolist())

eval_dl = DataLoader(
    eval_ds,
    batch_size=args.batch_size_eval,
    num_workers=8,
    pin_memory=True,
)

params_orig = sum(p.numel() for p in model.parameters())
flops_orig = count_model_flops(model, (1, 3, 224, 224))["total"]

base_dir = Path(args.results_dir)
base_dir.mkdir(parents=True, exist_ok=True)

ratio = float(args.ratio)

if ratio == 1.0:
    eval_orig = evaluate_vision_model(model, eval_dl)
    results = [
        {
            "metric_value": "original",
            "loss": float(eval_orig["loss"]),
            "accuracy": float(eval_orig["accuracy"]),
            "params_ratio": 1.0,
            "flops_ratio": 1.0,
            "mode": args.mode,
            "model_name": base_model_name,
            "model_path": base_model_path,
            "reg_method": args.reg_method,
            "reg_tag": args.reg_tag,
            "reg_params": reg_params,
            "calib_size": int(args.calib_size),
            "seed": int(args.seed),
            "eval_subset_size": int(args.eval_subset_size),
        }
    ]
    out_path = base_dir / f"results_{args.mode}_ratio_1.0.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    raise SystemExit(0)

all_keys = get_all_convs_and_linears(model)
if args.model_name in ["vit_b_16", "vit_l_16"]:
    skip_re = re.compile(r"(patch_embed.proj|head)")
    layer_keys = [k for k in all_keys if not skip_re.search(k)]
    print("layer keys", layer_keys)
elif args.model_name in ["resnet18", "resnet50"]:
    # always skip first and last layer. cant use conv1 regex as it'd skip other mid layers
    # so skip the one that is literally named conv1 and nothing more
    skip_re = re.compile(r"(^conv1$|^fc$)")
    layer_keys = [k for k in all_keys if not skip_re.search(k)]
    print("layer keys", layer_keys)


train_ds_full = datasets.ImageFolder(args.train_dir, transform=tf)
if args.calib_size > 0 and args.calib_size < len(train_ds_full):
    g = torch.Generator().manual_seed(args.seed + 12345)
    perm = torch.randperm(len(train_ds_full), generator=g)[: args.calib_size]
    train_ds = Subset(train_ds_full, perm.tolist())
else:
    train_ds = train_ds_full

train_dl = DataLoader(
    train_ds,
    batch_size=args.batch_size_cache,
    shuffle=False,
    num_workers=8,
    pin_memory=True,
)

args.model_name = (
    args.model_name + "_ckpt_" + args.model_path.replace("/", "_").replace(".", "_")
)

activation_cache = None
if args.mode in ["flops_auto", "params_auto", "energy_act_aware"]:
    activation_cache = maybe_retrieve_activation_cache(
        model_name=args.model_name,
        calib_size=args.calib_size,
        dataset_name="imagenet",
        script_key="factorize_sweep",
        seed=args.seed,
        model=model,
        dataloader=train_dl,
        keys=layer_keys,
    )

model = model.cpu()
model_copy = copy.deepcopy(model).cuda().eval()

if args.mode in ["flops_auto", "params_auto"]:
    model_lr = to_low_rank_activation_aware_auto(
        model_copy,
        activation_cache,
        ratio_to_keep=ratio,
        keys=layer_keys,
        metric="flops" if args.mode == "flops_auto" else "params",
        save_dir=make_factorization_cache_location(
            args.model_name,
            args.calib_size,
            "imagenet",
            "factorize_sweep",
            args.seed,
        ),
    )
elif args.mode == "energy_act_aware":
    model_lr = to_low_rank_activation_aware_manual(
        model_copy,
        activation_cache,
        cfg_dict={
            kk: {"name": "svals_energy_ratio_to_keep", "value": ratio}
            for kk in layer_keys
        },
        save_dir=make_factorization_cache_location(
            args.model_name,
            args.calib_size,
            "imagenet",
            "factorize_sweep",
            args.seed,
        ),
    )
else:
    name = (
        "rank_ratio_to_keep"
        if args.mode == "rank"
        else (
            "svals_energy_ratio_to_keep"
            if args.mode == "energy"
            else "params_ratio_to_keep" if args.mode == "params" else None
        )
    )
    model_lr = to_low_rank_manual(
        model_copy,
        cfg_dict={kk: {"name": name, "value": ratio} for kk in layer_keys},
    )

model_lr = model_lr.to(device).eval()

eval_lr = evaluate_vision_model(model_lr, eval_dl)
params_lr = sum(p.numel() for p in model_lr.parameters())
flops_lr = count_model_flops(model_lr, (1, 3, 224, 224))["total"]

results = [
    {
        "metric_value": float(ratio),
        "loss": float(eval_lr["loss"]),
        "accuracy": float(eval_lr["accuracy"]),
        "params_ratio": float(params_lr / params_orig),
        "flops_ratio": float(flops_lr / flops_orig),
        "mode": args.mode,
        "model_name": base_model_name,
        "model_path": base_model_path,
        "reg_method": args.reg_method,
        "reg_tag": args.reg_tag,
        "reg_params": reg_params,
        "calib_size": int(args.calib_size),
        "seed": int(args.seed),
        "eval_subset_size": int(args.eval_subset_size),
    }
]


out_path = base_dir / f"results_{args.mode}_ratio_{ratio}.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
