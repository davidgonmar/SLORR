import random
import numpy as np
import torch
from lorita import LoRITaConv2d2, LoRITaLinear2


def seed_everything(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(worker_id):
    worker_seed = torch.utils.data.get_worker_info().seed % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_wd_param_groups(model, weight_decay, lorita_wd, is_lorita):
    decay = []
    lorita_decay = []
    no_decay = []

    name_to_module = dict(model.named_modules())

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if param.ndim <= 1:
            no_decay.append(param)
            continue

        if name in ["cls_token", "pos_embed"]:
            no_decay.append(param)
            continue

        use_lorita_wd = False
        if is_lorita and "." in name:
            parent_name = name.rsplit(".", 1)[0]
            if parent_name in name_to_module:
                parent = name_to_module[parent_name]
                if isinstance(parent, (LoRITaLinear2, LoRITaConv2d2)):
                    use_lorita_wd = True

        if use_lorita_wd:
            lorita_decay.append(param)
        else:
            decay.append(param)

    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if lorita_decay:
        groups.append({"params": lorita_decay, "weight_decay": lorita_wd})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})

    print(
        f"Parameter groups: {[(len(g['params']), g['weight_decay']) for g in groups]}"
    )

    return groups
