#!/usr/bin/env python3
"""Unified evaluation entrypoint for SVD-LLM artifacts.

Always computes PPL, and optionally computes downstream lm-eval metrics.
Writes a single JSON payload.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader


DEFAULT_TASKS = [
    "arc_challenge",
    "arc_easy",
    "hellaswag",
    "piqa",
    "lambada_openai",
    "openbookqa",
]

FINEWEB_ROOT = os.environ.get("FINEWEB_ROOT", "./data/fineweb-edu")


def _build_fineweb_test_loader(tokenizer, seq_len: int, batch_size: int, eval_tokens: int):
    val_ds = load_from_disk(os.path.join(FINEWEB_ROOT, "val_hf"))

    if eval_tokens < seq_len:
        raise ValueError(f"eval_tokens({eval_tokens}) must be >= seq_len({seq_len})")

    needed_tokens = (eval_tokens // seq_len) * seq_len
    if needed_tokens == 0:
        raise ValueError(
            f"eval_tokens({eval_tokens}) must allow at least one full seq_len({seq_len}) chunk"
        )

    val_ids = []
    total = 0
    for i in range(len(val_ds)):
        enc = tokenizer(val_ds[i]["text"], return_tensors="pt", add_special_tokens=True)
        ids = enc.input_ids[0]
        val_ids.append(ids)
        total += int(ids.numel())
        if total >= needed_tokens:
            break

    if not val_ids:
        raise RuntimeError("Validation split produced zero tokens.")

    flat_ids = torch.cat(val_ids, dim=0)
    if flat_ids.shape[0] < needed_tokens:
        raise RuntimeError(
            f"Validation token stream too short: {flat_ids.shape[0]} < needed_tokens({needed_tokens})"
        )

    flat_ids = flat_ids[:needed_tokens]
    n_chunks = flat_ids.shape[0] // seq_len
    if n_chunks == 0:
        raise RuntimeError(f"Validation token stream too short: {flat_ids.shape[0]} < seq_len({seq_len})")

    test_ids_batch = torch.stack([flat_ids[i * seq_len : (i + 1) * seq_len] for i in range(n_chunks)])
    return DataLoader(test_ids_batch, batch_size=batch_size, shuffle=False)


def _load_model_and_tokenizer(model_path: Optional[str], model_dir: Optional[str]):
    if model_path is None and model_dir is None:
        raise ValueError("Provide either --model-path or --model-dir")

    if model_dir is not None:
        import hf_olmo  # noqa: F401  # registers OLMo classes
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading HF model from: {model_dir}")
        tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            trust_remote_code=True,
            torch_dtype=torch.float32,
        )
        return model, tokenizer

    print(f"Loading model bundle from: {model_path}")
    pruned = torch.load(model_path, weights_only=False, map_location="cpu")
    model, tokenizer = pruned["model"], pruned["tokenizer"]
    model = model.float()
    return model, tokenizer


@torch.no_grad()
def _run_ppl(
    model,
    tokenizer,
    datasets,
    model_seq_len: int,
    batch_size: int,
    eval_tokens: int,
    device: str,
    max_eval_batches: Optional[int],
):
    loss_fct = torch.nn.CrossEntropyLoss(reduction="sum", ignore_index=-100)
    ppls = {}

    model.to(device)
    model.eval()

    for dataset in datasets:
        if dataset not in ("fineweb_edu", "fineweb-edu"):
            raise NotImplementedError("Only fineweb_edu/fineweb-edu is supported.")
        test_loader = _build_fineweb_test_loader(tokenizer, model_seq_len, batch_size, eval_tokens)

        total_nll = torch.zeros((), dtype=torch.float64, device=device)
        total_tokens = 0

        for i, batch in enumerate(test_loader):
            if max_eval_batches is not None and i >= max_eval_batches:
                break

            if isinstance(batch, dict):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
            else:
                input_ids = batch.to(device)
                attention_mask = None

            if attention_mask is not None:
                output = model(input_ids, attention_mask=attention_mask, use_cache=False)
            else:
                output = model(input_ids, use_cache=False)

            logits = output.logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()

            if attention_mask is not None:
                label_mask = attention_mask[:, 1:].to(dtype=torch.bool).contiguous()
                shift_labels = shift_labels.masked_fill(~label_mask, -100)

            loss = loss_fct(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
            )

            valid_tokens = (shift_labels != -100).sum().item()
            if valid_tokens > 0:
                total_nll += loss.to(dtype=torch.float64)
                total_tokens += int(valid_tokens)

        if total_tokens == 0:
            raise RuntimeError(f"No valid tokens evaluated for dataset '{dataset}'")

        mean_nll = (total_nll / total_tokens).item()
        ppls[dataset] = float(torch.exp(torch.tensor(mean_nll)).item())

    return {"ppl": ppls}


def _run_downstream(model, tokenizer, tasks, batch_size: int, device: str):
    try:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
    except ImportError as exc:
        raise RuntimeError(
            "lm_eval is not installed. Install with: pip install lm-eval"
        ) from exc

    model.to(device)
    model.eval()

    # Note on add_bos_token. In our setup, we do not use add_bos_token. However, by default, our tokenizer adds an EOS token if it is not explicitly told not to do so. Adding an EOS token will break evaluations. lm-eval passes `add_special_tokens=False` to the tokenizer, which prevents adding an EOS token, if `add_bos_token` is passed to HFLM, otherwise it does not pass any value to the tokenizer, which results in the default behavior of adding an EOS token.
    # In our case, preventing BOS tokens does not change anything as we already do not use them. The option is passed just to prevent EOS tokens in a simple way.
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        device=device,
        add_bos_token=False,
    )

    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=0,
        log_samples=False,
    )

    out = {}
    for task, metrics in results["results"].items():
        out[task] = {k: v for k, v in metrics.items() if not k.startswith("alias")}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-downstream", action="store_true")

    parser.add_argument("--batch-size", type=int, default=16, help="PPL batch size")
    parser.add_argument("--downstream-batch-size", type=int, default=8)
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)

    parser.add_argument("--datasets", nargs="+", default=["fineweb_edu"])
    parser.add_argument("--model-seq-len", type=int, default=1024)
    parser.add_argument("--eval-tokens", type=int, default=1024 * 2048, help="Fixed number of validation tokens to build eval chunks from")
    parser.add_argument("--max-eval-batches", type=int, default=None)

    args = parser.parse_args()

    model, tokenizer = _load_model_and_tokenizer(args.model_path, args.model_dir)

    result = _run_ppl(
        model=model,
        tokenizer=tokenizer,
        datasets=args.datasets,
        model_seq_len=args.model_seq_len,
        batch_size=args.batch_size,
        eval_tokens=args.eval_tokens,
        device=args.device,
        max_eval_batches=args.max_eval_batches,
    )

    if args.run_downstream:
        result["downstream"] = _run_downstream(
            model=model,
            tokenizer=tokenizer,
            tasks=args.tasks,
            batch_size=args.downstream_batch_size,
            device=args.device,
        )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"Wrote evaluation results to: {out_path}")


if __name__ == "__main__":
    main()
