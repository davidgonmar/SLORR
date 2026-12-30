#coding:utf8
import argparse
import os
from typing import Dict, List

from tqdm import tqdm
import torch
import torch.nn as nn
from datasets import load_from_disk

from component.svd_olmo import SVD_Linear, is_olmo, get_olmo_layers


DATA_ROOT = os.environ.get("FINEWEB_ROOT", "./data/fineweb-edu")


def _is_fineweb(name: str) -> bool:
    return name in ("fineweb_edu", "fineweb-edu")


def _obtain_whitening_matrix(raw_sec_mmt: torch.Tensor, dev: str):
    # BALF whitening, allows low-rank sec mmt
    # sec_mmt = V diag(lambda) V^T
    # whit    = V diag(1/sqrt(lambda))
    # whitinv = diag(sqrt(lambda)) V^T
    sec_mmt = raw_sec_mmt.to(dev, dtype=torch.float32)
    try:
        evals, evecs = torch.linalg.eigh(sec_mmt)
    except RuntimeError:
        # Fallback: SVD on the second-moment matrix.
        # For symmetric PSD sec_mmt, singular values correspond to eigenvalues.
        evecs, evals, _ = torch.linalg.svd(sec_mmt, full_matrices=False)

    evals = torch.clamp(evals, min=0.0)
    svals = torch.sqrt(evals)
    keep = svals > 1e-10
    svals = torch.where(keep, svals, torch.zeros_like(svals))
    svals_inv = torch.where(keep, 1.0 / svals, torch.zeros_like(svals))
    evecs = torch.where(keep.unsqueeze(0), evecs, torch.zeros_like(evecs))

    whit = evecs @ torch.diag(svals_inv)
    whitinv = torch.diag(svals) @ evecs.transpose(-1, -2)
    return whit.cpu(), whitinv.cpu()


def _flatten_first_ids(split_dir: str, needed_tokens: int, tokenizer: object) -> torch.Tensor:
    ds = load_from_disk(split_dir)
    all_ids: List[torch.Tensor] = []
    total = 0
    for i in range(len(ds)):
        enc = tokenizer(ds[i]["text"], return_tensors="pt", add_special_tokens=True)
        ids = enc.input_ids[0]
        all_ids.append(ids)
        total += int(ids.numel())
        if total >= needed_tokens:
            break

    if not all_ids:
        raise RuntimeError(f"No tokens found in calibration split: {split_dir}")

    flat_ids = torch.cat(all_ids, dim=0)
    if flat_ids.shape[0] < needed_tokens:
        raise RuntimeError(
            f"Calibration token stream too short: {flat_ids.shape[0]} < needed_tokens({needed_tokens})"
        )
    return flat_ids


def get_calib_train_data(
    name,
    tokenizer,
    nsamples,
    seqlen=1024,
    batch_size=1,
):
    if not _is_fineweb(name):
        raise NotImplementedError(
            "Only fineweb_edu/fineweb-edu is supported."
        )

    needed_tokens = nsamples * seqlen
    flat_ids = _flatten_first_ids(os.path.join(DATA_ROOT, "calib_hf"), needed_tokens, tokenizer)
    flat_ids = flat_ids[:needed_tokens]

    traindataset: List[Dict[str, torch.Tensor]] = []
    samples = flat_ids.view(nsamples, seqlen)
    for start in range(0, nsamples, batch_size):
        batch_inp = samples[start : start + batch_size]
        attention_mask = torch.ones_like(batch_inp)
        traindataset.append({"input_ids": batch_inp, "attention_mask": attention_mask})

    total_samples = sum(batch["input_ids"].shape[0] for batch in traindataset)
    if total_samples != nsamples:
        raise RuntimeError(f"Expected {nsamples} calibration samples, got {total_samples}")

    return traindataset


def get_model_from_huggingface(model_id):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    try:
        import hf_olmo  # noqa: F401
    except Exception:
        pass

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
    )
    if getattr(getattr(model, "config", None), "model_type", "") != "hf_olmo":
        raise NotImplementedError("Only hf_olmo models are supported.")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    return model, tokenizer


def find_layers(module, layers=(nn.Conv2d, nn.Linear), name=''):
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res



def _model_family(model_name, model):
    del model_name
    if not is_olmo(model):
        raise NotImplementedError("Only OLMo (hf_olmo) models are supported.")
    return "olmo"


def _get_layers(model_name, model):
    _model_family(model_name, model)
    return get_olmo_layers(model)

# BALF divides by 1/N, but algebraically it is the same
@torch.no_grad()
def obtain_whitening_matrices(name, model, calib_loader, dev):
    layers = _get_layers(name, model)
    model = model.to(dev)
    print("Start obtaining the whitening matrix...")
    def hook(module, input, output):
        inp = input[0].detach().float()
        if inp.dim() == 2:
            inp = inp.unsqueeze(0)
        adds = torch.matmul(inp.transpose(1,2), inp)
        adds_sum = torch.sum(adds, dim=0)
        module.raw_scaling_diag_matrix += adds_sum
        del inp, adds, adds_sum
        torch.cuda.empty_cache()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            module.raw_scaling_diag_matrix = 0
            module.register_forward_hook(hook)
    for batch in tqdm(calib_loader):
        batch = {k: v.to(dev) for k, v in batch.items()}
        model(**batch)
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            module._forward_hooks.clear()
    torch.cuda.empty_cache()
    model = model.cpu()
    whitening_mat = {}
    print("Start whitening eigendecomposition...")
    for i in tqdm(range(len(layers))):
        layer_profile = {}
        subset = find_layers(layers[i])
        for name in subset:
            raw_scaling_diag_matrix = subset[name].raw_scaling_diag_matrix
            whit, whitinv = _obtain_whitening_matrix(raw_scaling_diag_matrix, dev)
            layer_profile[name] = {"whit": whit, "whitinv": whitinv}
            raw_scaling_diag_matrix = subset[name].raw_scaling_diag_matrix = None
            del raw_scaling_diag_matrix, subset[name].raw_scaling_diag_matrix
            torch.cuda.empty_cache()
        whitening_mat[i] = layer_profile
    return whitening_mat
        

@torch.no_grad()
def svd(model_name, model, ratio, dev):
    """Plain truncated SVD compression - no activation-based scaling/whitening."""
    model.eval()
    layers = _get_layers(model_name, model)
    print("Start plain SVD decomposition (no whitening)...")
    for i in tqdm(range(len(layers))):
        layer = layers[i]
        subset = find_layers(layer)
        for name in subset:
            W = subset[name].weight.data.float().to(dev)
            dtype = W.dtype
            U, S, VT = torch.linalg.svd(W, full_matrices=False)
            num_s_after_trunc = int(W.shape[0] * W.shape[1] * ratio / (W.shape[0] + W.shape[1]))
            truc_s = S[:num_s_after_trunc]
            truc_u = U[:, :num_s_after_trunc]
            truc_v = VT[:num_s_after_trunc, :]
            truc_sigma = torch.diag(truc_s)
            sqrtSigma = torch.sqrt(truc_sigma)
            svd_u = torch.matmul(truc_u, sqrtSigma).cpu().to(dtype)
            svd_v = torch.matmul(sqrtSigma, truc_v).cpu().to(dtype)
            svd_lin = SVD_Linear(
                in_features=int(W.shape[1]),
                out_features=int(W.shape[0]),
                rank=num_s_after_trunc,
            )
            svd_lin.u_proj.weight.data = svd_u
            svd_lin.v_proj.weight.data = svd_v
            setattr(layer, name, svd_lin)
            W = U = S = VT = truc_s = truc_u = truc_v = sqrtSigma = None
            del W, U, S, VT, truc_s, truc_u, truc_v, sqrtSigma
        del layer
        torch.cuda.empty_cache()


def activation_aware_svd(model_name, model, whitening_mat, ratio, dev):
    model.eval()
    layers = _get_layers(model_name, model)
    print("Start SVD decomposition after whitening...")
    for i in tqdm(range(len(layers))):
        layer = layers[i]
        subset = find_layers(layer)
        for name in subset:
            W = subset[name].weight.data.float().to(dev)
            dtype = W.dtype
            whit = whitening_mat[i][name]["whit"].to(dev).float()
            whitinv = whitening_mat[i][name]["whitinv"].to(dev).float()
            W_scale = torch.matmul(W, whitinv.transpose(-1, -2))
            U, S, VT = torch.linalg.svd(W_scale, full_matrices=False)
            num_s_after_trunc = int(W.shape[0] * W.shape[1] * ratio / (W.shape[0] + W.shape[1]))
            truc_s = S[:num_s_after_trunc]
            truc_u = U[:, :num_s_after_trunc]
            truc_v = torch.matmul(VT[:num_s_after_trunc, :], whit.transpose(-1, -2))
            truc_sigma = torch.diag(truc_s)
            sqrtSigma = torch.sqrt(truc_sigma)
            svd_u = torch.matmul(truc_u, sqrtSigma).cpu().to(dtype)
            svd_v = torch.matmul(sqrtSigma, truc_v).cpu().to(dtype)
            # All OLMoLlamaBlock projections are direct block children.
            # Replace each one with an SVD_Linear; the block's forward is unchanged.
            svd_lin = SVD_Linear(
                in_features=int(W.shape[1]),
                out_features=int(W.shape[0]),
                rank=num_s_after_trunc,
            )
            svd_lin.u_proj.weight.data = svd_u
            svd_lin.v_proj.weight.data = svd_v
            setattr(layer, name, svd_lin)
            W = W_scale = whit = whitinv = U = S = VT  = truc_s = truc_u = truc_v = sqrtSigma = None
            del  W, W_scale, whit, whitinv, U, S, VT, truc_s, truc_u, truc_v, sqrtSigma
        del layer
        torch.cuda.empty_cache()

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--model', type=str, default='jeffwan/llama-7b-hf', help='HF model id or local model dir')
    parser.add_argument('--ratio', type=float, default=0.2, help='Keep ratio in (0,1], e.g. 0.2 keeps ~20%% params in low-rank factors')
    parser.add_argument('--dataset', type=str, default='fineweb_edu', help='Calibration dataset (supported: fineweb_edu)')
    parser.add_argument('--whitening_nsamples', type=int, default=256, help='Number of calibration data samples for whitening.')
    parser.add_argument('--save_path', type=str, default=None, help='the path to save the compressed model checkpoints.`')
    parser.add_argument('--whitening_mat_path', type=str, default=None, help='Local path to load the whitening matrices`')
    parser.add_argument('--DEV', type=str, default="cuda", help='device')
    parser.add_argument('--model_seq_len', type=int, default=1024, help='the default sequence length of the LLM')
    parser.add_argument('--mode', type=str, default='svd-llm', choices=['svd', 'svd-llm', 'whitening'], help='Compression mode: whitening (profile only), svd-llm (requires profile), or svd (plain SVD)')
    
    args = parser.parse_args()
    # args.ratio = keep_ratio: fraction of transformer block parameters to keep
    # e.g. --ratio 0.9 keeps ~90% of the parameters in the low-rank factors after SVD.

    # keep_ratio=1.0 means no compression at all, skip SVD entirely.
    if args.ratio >= 1.0 and args.mode in ('svd-llm', 'svd'):
        print(f"[safeguard] keep_ratio=1.0, skipping compression, saving original model as-is.")
        model, tokenizer = get_model_from_huggingface(model_id=args.model)
        model = model.eval().float()
        if args.save_path is not None:
            suffix = {'svd-llm': '_whitening_only_', 'svd': '_plain_svd_'}[args.mode]
            out_path = args.save_path + "/" + args.model.replace("/", "_").replace("-", "_") + suffix + str(args.ratio) + '.pt'
            torch.save({'model': model, 'tokenizer': tokenizer}, out_path)
            print(f"Saved original model to {out_path}")
        import sys; sys.exit(0)

    if args.mode == 'whitening':
        if args.save_path is None:
            raise ValueError("--save_path is required for mode=whitening")
        model, tokenizer = get_model_from_huggingface(model_id=args.model)
        model = model.eval()
        model.seqlen = args.model_seq_len
        cali_white_data = get_calib_train_data(
            args.dataset,
            tokenizer,
            args.whitening_nsamples,
            seqlen=args.model_seq_len,
        )
        whitening_mat = obtain_whitening_matrices(args.model, model, cali_white_data, args.DEV)
        torch.save(
            whitening_mat,
            args.save_path + "/" + args.model.replace("/", "_").replace("-", "_") + '_whitening_' + args.dataset + '_' + str(args.whitening_nsamples) + '.pt'
        )
        print("Saved whitening matrix.")
    elif args.mode == 'svd-llm':
        if args.whitening_mat_path is None:
            raise ValueError("mode=svd-llm requires --whitening_mat_path (run mode=whitening first)")
        model, tokenizer = get_model_from_huggingface(model_id=args.model)
        model = model.eval()
        model.seqlen = args.model_seq_len
        whitening_mat = torch.load(args.whitening_mat_path)
        activation_aware_svd(args.model, model, whitening_mat, args.ratio, args.DEV)
        if args.save_path is not None:
            torch.save({'model': model, 'tokenizer': tokenizer}, args.save_path + "/" + args.model.replace("/", "_").replace("-", "_") +'_whitening_only_' + str(args.ratio) + '.pt')   # fp32
    elif args.mode == 'svd':
        model, tokenizer = get_model_from_huggingface(model_id=args.model)
        model = model.eval()
        model.seqlen = args.model_seq_len
        svd(args.model, model, args.ratio, args.DEV)
        if args.save_path is not None:
            torch.save({'model': model, 'tokenizer': tokenizer}, args.save_path + "/" + args.model.replace("/", "_").replace("-", "_") + '_plain_svd_' + str(args.ratio) + '.pt')