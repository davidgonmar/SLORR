#!/usr/bin/env python3
"""Summarize local LLM overhead benchmark runs into Markdown and JSON tables."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

SECONDS_METRIC = "benchmark/device/train_wall_seconds"
TOKENS_METRIC = "benchmark/device/train_wall_tokens"
COMPLETED_METRIC = "benchmark/train_wall_completed"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, nargs="+", required=True, help="Benchmark group directories")
    parser.add_argument("--output", type=Path, required=True, help="Output Markdown table path (also writes .json)")
    return parser.parse_args()


def summarize_local(directories: list[Path], output: Path) -> None:
    rows = []
    for root in directories:
        if (root / "invalid.json").exists():
            raise ValueError(f"Invalid benchmark group: {root / 'invalid.json'}")
        for status_path in sorted(root.glob("rep*/*/status.txt")):
            folder = status_path.parent
            size, method, mbs, refresh, repeat = (folder / "setting.txt").read_text().split()
            row = dict(
                size=size,
                method=method,
                mbs=int(mbs),
                refresh=int(refresh),
                repeat=int(repeat),
                group=str(root.resolve()),
                status=status_path.read_text().strip(),
                source=str(folder.resolve()),
            )
            if row["status"] == "complete":
                measurement = json.loads((folder / "measurement.json").read_text())
                if measurement[COMPLETED_METRIC] != 1:
                    raise ValueError(f"Incomplete benchmark measurement: {folder}")
                seconds = float(measurement[SECONDS_METRIC])
                tokens = int(measurement[TOKENS_METRIC])
                memory = float(measurement["benchmark/device/train_peak_memory_allocated_gb"]) * 1e9 / 2**30
                if not (math.isfinite(seconds) and seconds > 0 and math.isfinite(memory) and memory > 0):
                    raise ValueError(f"Invalid measurement: {folder}")
                row.update(
                    seconds=seconds,
                    memory_gib=memory,
                    tokens_per_second=tokens / seconds,
                    hostname=measurement["hostname"],
                    world_size=measurement["world_size"],
                )
            rows.append(row)

    baselines: dict[tuple[str, int], dict[int, dict]] = {}
    for row in rows:
        if row["method"] == "base" and row["status"] == "complete":
            key = (row["group"], row["repeat"])
            baselines.setdefault(key, {})[row["mbs"]] = row

    for row in rows:
        if row["status"] != "complete":
            continue
        base = baselines.get((row["group"], row["repeat"]), {})
        if row["mbs"] not in base:
            raise ValueError(f"Missing same-MBS baseline: {row['source']}")
        full_base, same_base = base[max(base)], base[row["mbs"]]
        for matched in (full_base, same_base):
            if (row["hostname"], row["world_size"]) != (matched["hostname"], matched["world_size"]):
                raise ValueError(f"Hardware mismatch: {row['source']}")
        row.update(
            runtime_overhead=100 * (row["seconds"] / full_base["seconds"] - 1),
            same_mbs_runtime_overhead=100 * (row["seconds"] / same_base["seconds"] - 1),
            memory_overhead_gib=row["memory_gib"] - same_base["memory_gib"],
            runtime_baseline=full_base["source"],
            memory_baseline=same_base["source"],
        )

    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["size"], row["method"], row["refresh"], row["mbs"], row["status"])
        grouped.setdefault(key, []).append(row)

    lines = [
        "| Model | Method | MBS | N | Peak GiB | Added GiB | Tokens/s/GPU | Runtime overhead |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    size_order = {"135M": 0, "560M": 1, "1B": 2, "3B": 3}
    method_order = {"base": 0, "slorr_hoyer": 1, "slorr_hoyer_svd": 2, "lorita": 3, "q3r": 4}
    labels = {
        "base": "No reg.",
        "slorr_hoyer": "SLORR-Hoyer",
        "slorr_hoyer_svd": "SLORR-Hoyer (exact SVD)",
        "lorita": "LoRITa",
    }
    for key in sorted(
        grouped,
        key=lambda k: (size_order.get(k[0], 99), method_order.get(k[1], 99), -k[2], -k[3], k[4]),
    ):
        size, method, refresh, mbs, status = key
        group = grouped[key]
        label = f"Q3R ({refresh})" if method == "q3r" else labels.get(method, method)
        prefix = f"| {size} | {label} | {mbs} | {len(group)} |"
        if status != "complete":
            lines.append(f"{prefix} {status.upper()} | -- | -- | -- |")
            continue
        mean = lambda name: statistics.fmean(r[name] for r in group)
        sd = statistics.stdev(r["runtime_overhead"] for r in group) if len(group) > 1 else None
        overhead = f"{mean('runtime_overhead'):+.2f}%" + (f" +/- {sd:.2f}%" if sd is not None else "")
        lines.append(
            f"{prefix} {mean('memory_gib'):.2f} | {mean('memory_overhead_gib'):+.2f} | "
            f"{mean('tokens_per_second'):,.0f} | {overhead} |"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")
    output.with_suffix(".json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print("\n".join(lines))


def main() -> None:
    args = parse_args()
    summarize_local(args.local, args.output)


if __name__ == "__main__":
    main()
