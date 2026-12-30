"""
Single-pass stream, split, and tokenize FineWeb-Edu into:
  - train: uint16 memmap .npy part files (no need to save as raw Hf ds)
  - val: HF dataset (save_to_disk) + uint16 memmap .npy
  - calib: HF dataset (save_to_disk) + uint16 memmap .npy

We save to disk the val and calib splits as HuggingFace datasets (save_to_disk) so that we can use them externally outside the training loop.

Split is deterministic tail-based:
  stream = [... train docs ... | calib_docs | val_docs]
"""

import argparse
import logging
import os
import sys
from collections import deque
from pathlib import Path
from typing import List, Optional

import datasets
import numpy as np
from olmo import Tokenizer

log = logging.getLogger(__name__)

# T5 EOS token id is 1 (</s>). OLMo lib tokenizer defaults to vocab_size-1 which is
# wrong for T5. We pass eos_token_id explicitly when constructing the tokenizer.
T5_EOS_TOKEN_ID = 1

DEFAULT_TOKENS_PER_FILE = 512 * 1024 * 1024  # 512Mi tokens, ~1 GiB at uint16
TOKENIZE_BATCH_SIZE = 512  # docs per encode_batch call


# ---------------------------------------------------------------------------
# MemmapFile, logic taken from prepare_memmap_dataset.py
# ---------------------------------------------------------------------------
class MemmapFile:
    """Write a uint16 .npy memmap file, resizing to actual length on close."""

    def __init__(self, path: Path, max_tokens: int):
        self.path = path
        self.max_tokens = max_tokens
        self._written = 0
        self._mm: Optional[np.memmap] = None

    def __len__(self) -> int:
        return self._written

    def __enter__(self) -> "MemmapFile":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._mm = np.memmap(
            mode="w+", filename=str(self.path), dtype=np.uint16, shape=(self.max_tokens,)
        )
        log.info(f"Created {self.path} ({self._mm.nbytes / 1e9:.2f} GB pre-allocated)")
        return self

    def __exit__(self, *_):
        self.close()

    def write(self, ids: List[int], flush: bool = False) -> Optional[List[int]]:
        assert self._mm is not None
        remaining = self.max_tokens - self._written
        if len(ids) > remaining:
            overflow = ids[remaining:]
            ids = ids[:remaining]
        else:
            overflow = None
        self._mm[self._written : self._written + len(ids)] = ids
        self._written += len(ids)
        if flush:
            self._mm.flush()
        return overflow

    def close(self):
        assert self._mm is not None
        self._mm.flush()
        if self._written < self.max_tokens:
            tmp = self.path.with_suffix(".tmp")
            del self._mm
            os.rename(self.path, tmp)
            old = np.memmap(mode="r", filename=str(tmp), dtype=np.uint16, shape=(self.max_tokens,))
            new = np.memmap(mode="w+", filename=str(self.path), dtype=np.uint16, shape=(self._written,))
            new[:] = old[: self._written]
            new.flush()
            os.remove(tmp)
            log.info(f"Resized {self.path}: {self.max_tokens:,} -> {self._written:,} tokens")
        else:
            del self._mm
        self._mm = None


# ---------------------------------------------------------------------------
# Tokenizer loader
# ---------------------------------------------------------------------------
def load_tokenizer(tokenizer_id: str, eos_token_id: int):
    if Path(tokenizer_id).is_file():
        tok = Tokenizer.from_file(tokenizer_id, truncate_to=None, eos_token_id=eos_token_id)
    else:
        tok = Tokenizer.from_pretrained(tokenizer_id, truncate_to=None, eos_token_id=eos_token_id)
    log.info(f"Tokenizer loaded: {tokenizer_id} | eos_token_id={tok.eos_token_id} | vocab_size={tok.vocab_size}")
    assert tok.eos_token_id == eos_token_id, (
        f"EOS mismatch: got {tok.eos_token_id}, expected {eos_token_id}"
    )
    return tok


# ---------------------------------------------------------------------------
# Tokenize a list of docs into a set of .npy part files
# ---------------------------------------------------------------------------
def tokenize_docs_to_parts(
    docs: List[dict],
    tokenizer,
    output_dir: Path,
    tokens_per_file: int,
    prefix: str,
) -> int:
    """Tokenize docs and write to part files. Returns total tokens written."""
    output_dir.mkdir(parents=True, exist_ok=True)
    file_idx = 0
    total_tokens = 0
    leftover: Optional[List[int]] = None

    mm = MemmapFile(output_dir / f"part-{file_idx:05d}.npy", max_tokens=tokens_per_file)
    mm.__enter__()
    try:
        for batch_start in range(0, len(docs), TOKENIZE_BATCH_SIZE):
            batch = docs[batch_start : batch_start + TOKENIZE_BATCH_SIZE]
            batch_ids = tokenizer.encode_batch([d["text"] for d in batch], add_special_tokens=True)
            for ids in batch_ids:
                total_tokens += len(ids)
                pending = (leftover + ids) if leftover else ids
                leftover = None
                overflow = mm.write(pending)
                while overflow is not None:
                    mm.__exit__(None, None, None)
                    file_idx += 1
                    mm = MemmapFile(output_dir / f"part-{file_idx:05d}.npy", max_tokens=tokens_per_file)
                    mm.__enter__()
                    leftover = overflow
                    overflow = mm.write(leftover)
                    leftover = None
    finally:
        mm.__exit__(None, None, None)

    log.info(f"{prefix}: wrote {file_idx + 1} file(s), {total_tokens:,} tokens to {output_dir}")
    return total_tokens


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", required=True, help="Root output directory.")
    p.add_argument("--tokenizer", default="t5-base", help="Tokenizer HF id or local .json path.")
    p.add_argument("--eos-token-id", type=int, default=T5_EOS_TOKEN_ID, help="EOS token id (default: 1 for T5).")
    p.add_argument("--val-docs", type=int, default=25_000)
    p.add_argument("--calib-docs", type=int, default=25_000)
    p.add_argument("--config", default="sample-100BT", help="HF dataset config name.")
    p.add_argument("--tokens-per-file", type=int, default=DEFAULT_TOKENS_PER_FILE,
                   help="Max tokens per train part file.")
    p.add_argument("--max-train-tokens", type=int, default=None,
                   help="Stop training tokenization after this many tokens (e.g. 40_000_000_000).")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    args = parse_args()
    output_dir = Path(args.output_dir)

    tail_size = args.val_docs + args.calib_docs
    assert args.val_docs > 0 and args.calib_docs > 0

    log.info(f"Config: {args.config}")
    log.info(f"Tokenizer: {args.tokenizer}")
    log.info(f"EOS token id: {args.eos_token_id}")
    log.info(f"Val docs: {args.val_docs:,}")
    log.info(f"Calib docs: {args.calib_docs:,}")
    log.info(f"Tokens per train file: {args.tokens_per_file:,}")
    log.info(f"Max train tokens: {args.max_train_tokens or 'unlimited'}")
    log.info(f"Output dir: {output_dir}")

    tok = load_tokenizer(args.tokenizer, args.eos_token_id)

    log.info(f"Streaming HuggingFaceFW/fineweb-edu config={args.config}")
    stream = datasets.load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name=args.config,
        split="train",
        streaming=True,
    )

    # Circular tail buffer holds the last (val_docs + calib_docs) raw docs.
    # Docs evicted from the buffer are train docs, tokenized immediately.
    tail_buffer: deque = deque(maxlen=tail_size)

    train_tok_dir = output_dir / "train_tokenized"
    train_tok_dir.mkdir(parents=True, exist_ok=True)

    # Train tokenization state
    file_idx = 0
    leftover: Optional[List[int]] = None
    mm = MemmapFile(train_tok_dir / f"part-{file_idx:05d}.npy", max_tokens=args.tokens_per_file)
    mm.__enter__()

    total_seen = 0
    train_docs = 0
    train_tokens = 0
    evict_batch = []  # accumulate evicted docs for encode_batch

    def _flush_evict_batch():
        nonlocal leftover, file_idx, train_docs, train_tokens, mm
        if not evict_batch:
            return
        batch_ids = tok.encode_batch([d["text"] for d in evict_batch], add_special_tokens=True)
        for ids in batch_ids:
            train_tokens += len(ids)
            train_docs += 1
            pending = (leftover + ids) if leftover else ids
            leftover = None
            overflow = mm.write(pending, flush=(train_docs % 10_000 == 0))
            while overflow is not None:
                mm.__exit__(None, None, None)
                file_idx += 1
                mm = MemmapFile(
                    train_tok_dir / f"part-{file_idx:05d}.npy",
                    max_tokens=args.tokens_per_file,
                )
                mm.__enter__()
                leftover = overflow
                overflow = mm.write(leftover)
                leftover = None
        evict_batch.clear()

    try:
        for doc in stream:
            total_seen += 1

            if total_seen % 1_000_000 == 0:
                log.info(f"Streamed {total_seen:,} docs | train tokens so far: {train_tokens:,}")

            if len(tail_buffer) == tail_size:
                evict_batch.append(tail_buffer[0])

            tail_buffer.append(doc)

            if len(evict_batch) == TOKENIZE_BATCH_SIZE:
                _flush_evict_batch()
                if args.max_train_tokens is not None and train_tokens >= args.max_train_tokens:
                    log.info(f"Reached --max-train-tokens={args.max_train_tokens:,}, stopping.")
                    break

        # Flush any remaining evicted docs
        _flush_evict_batch()

        # Write any leftover train tokens
        if leftover:
            mm.write(leftover)
    finally:
        mm.__exit__(None, None, None)

    # Split tail buffer: calib = first calib_docs, val = last val_docs
    tail_list = list(tail_buffer)
    calib_docs_list = tail_list[:args.calib_docs]
    val_docs_list = tail_list[args.calib_docs:]

    log.info(f"Tail buffer size: {len(tail_list):,} docs")

    # Save val
    val_hf_dir = output_dir / "val_hf"
    val_tok_dir = output_dir / "val_tokenized"
    log.info(f"Saving val HF dataset ({len(val_docs_list):,} docs) to {val_hf_dir}")
    datasets.Dataset.from_list(val_docs_list).save_to_disk(str(val_hf_dir))
    val_tokens = tokenize_docs_to_parts(val_docs_list, tok, val_tok_dir, tokens_per_file=args.tokens_per_file, prefix="val")

    # Save calib
    calib_hf_dir = output_dir / "calib_hf"
    calib_tok_dir = output_dir / "calib_tokenized"
    log.info(f"Saving calib HF dataset ({len(calib_docs_list):,} docs) to {calib_hf_dir}")
    datasets.Dataset.from_list(calib_docs_list).save_to_disk(str(calib_hf_dir))
    calib_tokens = tokenize_docs_to_parts(calib_docs_list, tok, calib_tok_dir, tokens_per_file=args.tokens_per_file, prefix="calib")

    log.info("=" * 60)
    log.info(f"Total docs streamed: {total_seen:,}")
    log.info(f"Train docs: {train_docs:,} ({file_idx + 1} part files)")
    log.info(f"Train tokens: {train_tokens:,}")
    log.info(f"Val docs: {len(val_docs_list):,}")
    log.info(f"Val tokens: {val_tokens:,}")
    log.info(f"Calib docs: {len(calib_docs_list):,}")
    log.info(f"Calib tokens: {calib_tokens:,}")
    log.info("Done.")


if __name__ == "__main__":
    main()
