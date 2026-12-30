#!/usr/bin/env python3
"""Aggregate vision timing JSON outputs into summary tables.

Supports all three vision overhead benchmarks:
  - models      : Per-model 300-step timing and peak memory table (default)
  - vit_scaling : ViT-T to ViT-H scaling overhead summary
  - exact_svd   : Exact SVD vs Polar Express step-time comparison
"""

import argparse
import glob
import json
import math
import os
import re
import sys

MODEL_SUBDIRS = [
    ("vit-b", "ViT-B/16"),
    ("resnet50", "ResNet-50"),
    ("vit-l", "ViT-L/16"),
    ("resnet18", "ResNet-18"),
]


def fmt_num(x):
    if x is None:
        return None
    if float(x).is_integer():
        return str(int(x))
    return str(x)


def almost_equal(a, b, eps=1e-9):
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= eps


def mean_std(xs):
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    mu = sum(xs) / n
    if n < 2:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in xs) / (n - 1)
    return mu, math.sqrt(var)


def fmt_pm(mu, sd, ndigits=2):
    if mu is None or sd is None or any(map(math.isnan, [mu, sd])):
        return "--"
    return f"{mu:.{ndigits}f} $\\pm$ {sd:.{ndigits}f}"


def fmt_multiplier(mu, sd=None):
    if mu is None or (isinstance(mu, float) and math.isnan(mu)):
        return "--"
    base = f"$\\times{mu:.3f}$"
    if sd is None or (isinstance(sd, float) and math.isnan(sd)):
        return base
    return f"$\\times{mu:.3f}\\pm{sd:.3f}$"


def fmt_times(mu, sd=None):
    return fmt_multiplier(mu, sd)


def get_method(method_key):
    if method_key == "baseline":
        return "baseline"
    if method_key == "lorita":
        return "lorita"
    if method_key.startswith("q3r"):
        return "q3r"
    if method_key.startswith("slorr_decoup"):
        return "slorr_decoup"
    if method_key.startswith("slorr"):
        return "slorr"
    return "other"


def canonicalize_method(method_key, val):
    method = get_method(method_key)
    if not isinstance(val, dict):
        raise TypeError(f"Expected method payload dict for key '{method_key}'")

    params = val.get("params", {})
    if not isinstance(params, dict):
        raise TypeError(f"Expected params dict for key '{method_key}'")

    steps = None
    rank = None

    if method == "q3r":
        steps = params.get("steps")
        rank = params.get("rank")
        if steps is None or rank is None:
            raise KeyError(f"q3r entry missing steps/rank in params for key '{method_key}'")
    elif method in {"slorr", "slorr_decoup"}:
        steps = params.get("pe_steps")
        if steps is None:
            raise KeyError(f"{method} entry missing pe_steps in params for key '{method_key}'")

    if method == "baseline":
        key = "baseline"
    elif method == "lorita":
        key = "lorita"
    elif method == "q3r":
        if steps is not None and rank is not None:
            key = f"q3r:steps={fmt_num(steps)},rank={fmt_num(rank)}"
        elif steps is not None:
            key = f"q3r:steps={fmt_num(steps)}"
        else:
            key = "q3r"
    elif method == "slorr":
        key = f"slorr:steps={fmt_num(steps)}" if steps is not None else "slorr"
    elif method == "slorr_decoup":
        key = (
            f"slorr_decoup:steps={fmt_num(steps)}"
            if steps is not None
            else "slorr_decoup"
        )
    else:
        raise ValueError(f"Unsupported method key: {method_key}")

    meta = {"method": method, "steps": steps, "rank": rank}
    return key, meta


def display_name(method_key, simplify=False, meta=None):
    m = meta or {"method": get_method(method_key), "steps": None, "rank": None}
    method = m.get("method", "other")
    steps = m.get("steps")
    rank = m.get("rank")

    if method == "baseline":
        return "Baseline"
    if method == "lorita":
        return "LoRITa"
    if method == "slorr":
        if simplify:
            return "SLORR"
        if steps is None:
            return "SLORR-Hoyer"
        return f"SLORR-Hoyer (steps={fmt_num(steps)})"
    if method == "slorr_decoup":
        if simplify:
            return "SLORR-Hoyer-D"
        if steps is None:
            return "SLORR-Hoyer-D"
        return f"SLORR-Hoyer-D (steps={fmt_num(steps)})"
    if method == "q3r":
        if simplify:
            if steps is not None:
                return f"Q3R(interval={fmt_num(steps)})"
            return "Q3R"
        if steps is not None and rank is not None:
            return f"Q3R (interval={fmt_num(steps)}, rank={fmt_num(rank)})"
        if steps is not None:
            return f"Q3R (interval={fmt_num(steps)})"
        return "Q3R"
    return method_key


def load_dir(results_dir):
    times = {}
    peaks = {}
    time_ratios = {}
    peak_ratios = {}
    key_meta = {}

    fps = sorted(glob.glob(os.path.join(results_dir, "*.json")))
    if not fps:
        raise FileNotFoundError(f"No JSON files found in {results_dir}")

    for fp in fps:
        with open(fp, "r") as f:
            d = json.load(f)

        res = d.get("results_per_step")
        if res is None:
            raise KeyError(f"Missing 'results_per_step' in {fp}.")

        file_res = {}
        for method_key, val in res.items():
            canon_key, meta = canonicalize_method(method_key, val)
            file_res[canon_key] = val
            key_meta.setdefault(canon_key, meta)

        if "baseline" not in file_res:
            raise KeyError(f"Missing baseline entry in {fp}")
        b_val = file_res["baseline"]

        def to_seconds_per_300(v):
            if "avg_seconds_per_step" not in v:
                raise KeyError(f"Missing avg_seconds_per_step in {fp}")
            return float(v["avg_seconds_per_step"]) * 300.0

        baseline_sec = to_seconds_per_300(b_val)
        baseline_mem = float(b_val["peak_mem_bytes"])

        for key, val in file_res.items():
            sec = to_seconds_per_300(val)
            times.setdefault(key, []).append(sec)
            time_ratios.setdefault(key, []).append(sec / baseline_sec)

            pb = float(val["peak_mem_bytes"])
            peaks.setdefault(key, []).append(pb)
            peak_ratios.setdefault(key, []).append(pb / baseline_mem)

    return times, peaks, time_ratios, peak_ratios, key_meta


def build_rows(
    times,
    peaks,
    time_ratios,
    peak_ratios,
    key_meta,
    filter_fn=None,
    simplify_names=False,
):
    if "baseline" not in times or not times["baseline"]:
        return None, []

    baseline_mem_mu_bytes = float("nan")
    if "baseline" in peaks:
        baseline_mem_mu_bytes, _ = mean_std(peaks["baseline"])
    baseline_mem_gb = baseline_mem_mu_bytes / 1e9

    keys = list(times.keys())
    if filter_fn is not None:
        keys = [k for k in keys if filter_fn(k, key_meta.get(k, {}))]

    def sort_key(k):
        meta = key_meta.get(k, {})
        method = meta.get("method", get_method(k))
        st = meta.get("steps")
        rk = meta.get("rank")

        if method == "baseline":
            return (0, 0, 0, k)
        if method == "slorr":
            return (1, 0 if st is not None else 1, st if st is not None else float("inf"), k)
        if method == "slorr_decoup":
            return (2, 0 if st is not None else 1, st if st is not None else float("inf"), k)
        if method == "lorita":
            return (3, 0, 0, k)
        if method == "q3r":
            return (
                4,
                0 if st is not None else 1,
                st if st is not None else float("inf"),
                rk if rk is not None else float("inf"),
                k,
            )
        return (5, 0, 0, k)

    rows = []
    for k in sorted(keys, key=sort_key):
        mu, sd = mean_std(times[k])
        ov_mu, ov_sd = mean_std(time_ratios[k]) if k in time_ratios else (float("nan"), float("nan"))
        if k in peaks:
            p_mu, p_sd = mean_std(peaks[k])
            mem_gb = (p_mu / 1e9, p_sd / 1e9)
        else:
            mem_gb = (float("nan"), float("nan"))
        mem_ov = mean_std(peak_ratios[k]) if k in peak_ratios else (float("nan"), float("nan"))

        rows.append(
            (
                display_name(k, simplify=simplify_names, meta=key_meta.get(k, {})),
                k,
                mu,
                sd,
                (ov_mu, ov_sd),
                mem_gb,
                mem_ov,
            )
        )
    return baseline_mem_gb, rows


def print_single_tabular(blocks):
    print("\\begin{tabular}{llrrrr}")
    print("\\toprule")
    print("Model & Method & Time/300 steps (s) & Peak Mem (GB) & Norm. Time & Norm. Mem \\\\")
    print("\\midrule")

    for bi, (model_name, rows) in enumerate(blocks):
        if bi > 0:
            print("\\midrule")
        n_rows = len(rows)
        for i, (name, key, mu, sd, (ov_mu, ov_sd), (mem_mu, mem_sd), (mem_ov_mu, mem_ov_sd)) in enumerate(rows):
            t_str = fmt_pm(mu, sd, ndigits=3)
            ov_str = fmt_multiplier(ov_mu, ov_sd)
            m_str = fmt_pm(mem_mu, mem_sd, ndigits=3)
            mem_mult_str = fmt_multiplier(mem_ov_mu, mem_ov_sd)
            model_cell = f"\\multirow{{{n_rows}}}{{*}}{{{model_name}}}" if i == 0 else ""
            print(f"{model_cell} & {name} & {t_str} & {m_str} & {ov_str} & {mem_mult_str} \\\\")

    print("\\bottomrule")
    print("\\end{tabular}")


def print_main_tabular(blocks):
    print("\\begin{tabular}{llrr}")
    print("\\toprule")
    print("Model & Method & Time & Mem (GB) \\\\")
    print("\\midrule")

    for bi, (model_name, rows, base_mem_gb) in enumerate(blocks):
        if bi > 0:
            print("\\midrule")
        visible_rows = [r for r in rows if r[1] != "baseline"]
        n_rows = len(visible_rows)
        if n_rows == 0:
            continue
        for i, (name, key, mu, sd, (ov_mu, ov_sd), (mem_mu, mem_sd), _) in enumerate(visible_rows):
            ov_str = fmt_times(ov_mu)
            extra_mem_str = "--"
            if key != "baseline" and not math.isnan(mem_mu) and not math.isnan(base_mem_gb):
                extra_mem_str = f"$+{mem_mu - base_mem_gb:.2f}$"
            model_cell = f"\\multirow{{{n_rows}}}{{*}}{{{model_name}}}" if i == 0 else ""
            print(f"{model_cell} & {name} & {ov_str} & {extra_mem_str} \\\\")

    print("\\bottomrule")
    print("\\end{tabular}")


def summarize_models(results_root, mode):
    blocks = []
    for subdir, pname in MODEL_SUBDIRS:
        if mode == "main" and subdir == "resnet18":
            continue
        d = os.path.join(results_root, subdir)
        try:
            times, peaks, time_ratios, peak_ratios, key_meta = load_dir(d)
        except FileNotFoundError:
            print(f"[warn] skipping missing/empty dir: {d}", file=sys.stderr)
            continue

        filter_fn = None
        if mode == "main":
            def filter_fn(k, meta):
                method = meta.get("method", get_method(k))
                steps = meta.get("steps")
                rank = meta.get("rank")
                if method in {"baseline", "lorita"}:
                    return True
                if method == "slorr":
                    return almost_equal(steps, 6.0)
                if method == "q3r":
                    return steps in {5.0, 50.0, 300.0} and (rank is None or almost_equal(rank, 0.1))
                return False

        base_mem_gb, rows = build_rows(
            times, peaks, time_ratios, peak_ratios, key_meta,
            filter_fn=filter_fn, simplify_names=(mode == "main"),
        )
        if not rows:
            continue
        if mode == "main":
            blocks.append((pname, rows, base_mem_gb))
        else:
            blocks.append((pname, rows))

    if not blocks:
        raise FileNotFoundError(f"No timing JSONs found under {results_root}")
    if mode == "main":
        print_main_tabular(blocks)
    else:
        print_single_tabular(blocks)


def summarize_vit_scaling(results_dir):
    fps = sorted(glob.glob(os.path.join(results_dir, "*.json")))
    if not fps:
        raise FileNotFoundError(f"No JSON files found in {results_dir}")

    params_map = {}
    time_ov = {}
    mem_ov = {}
    mem_added_gib = {}

    for fp in fps:
        with open(fp, "r") as f:
            d = json.load(f)
        for m_name, m_data in d.get("vit_models", {}).items():
            params_map[m_name] = int(m_data["params"])
            res = m_data["results"]
            base_s = float(res["baseline"]["seconds"])
            base_m = float(res["baseline"]["peak_mem_bytes"])
            for method, vals in res.items():
                if method == "baseline":
                    continue
                key = (m_name, method)
                time_ov.setdefault(key, []).append(float(vals["seconds"]) / base_s)
                mem_ov.setdefault(key, []).append(float(vals["peak_mem_bytes"]) / base_m)
                mem_added_gib.setdefault(key, []).append((float(vals["peak_mem_bytes"]) - base_m) / (2**30))

    def method_sort(m):
        if m == "slorr":
            return (0, 0)
        if m == "lorita":
            return (1, 0)
        match = re.fullmatch(r"q3r_s(\d+)", m)
        if match:
            return (2, -int(match.group(1)))
        return (3, 0)

    def pretty_m(m):
        if m == "slorr":
            return "SLORR-Hoyer"
        if m == "lorita":
            return "LoRITa"
        match = re.fullmatch(r"q3r_s(\d+)", m)
        return f"Q3R ({match.group(1)})" if match else m

    print("| Model | Params (M) | Method | N | Runtime overhead | Added GiB | Norm. Mem |")
    print("|---|---:|---|---:|---:|---:|---:|")
    for m_name, n_params in sorted(params_map.items(), key=lambda x: x[1]):
        methods = sorted({m for (mn, m) in time_ov if mn == m_name}, key=method_sort)
        for method in methods:
            key = (m_name, method)
            t_mu, t_sd = mean_std(time_ov[key])
            g_mu, _ = mean_std(mem_added_gib[key])
            m_mu, _ = mean_std(mem_ov[key])
            ov_pct = (t_mu - 1.0) * 100.0
            sd_pct = t_sd * 100.0
            print(
                f"| {m_name} | {n_params / 1e6:.2f} | {pretty_m(method)} | {len(time_ov[key])} | "
                f"{ov_pct:+.2f}% +/- {sd_pct:.2f}% | {g_mu:+.2f} | x{m_mu:.3f} |"
            )


def summarize_exact_svd(results_dir):
    fps = sorted(glob.glob(os.path.join(results_dir, "*.json")))
    if not fps:
        raise FileNotFoundError(f"No JSON files found in {results_dir}")

    ratios = {}
    step_ms = {}
    for fp in fps:
        with open(fp, "r") as f:
            d = json.load(f)
        for m_name, m_data in d.get("models", {}).items():
            for weights, w_res in m_data.get("results", {}).items():
                base_s = float(w_res["baseline"]["avg_seconds_per_step"])
                for method in ("baseline", "polar_express", "exact_svd"):
                    if method not in w_res:
                        continue
                    s = float(w_res[method]["avg_seconds_per_step"])
                    key = (m_name, weights, method)
                    step_ms.setdefault(key, []).append(s * 1e3)
                    ratios.setdefault(key, []).append(s / base_s)

    print("| Model | Weights | Method | N | ms/step | Ratio vs baseline |")
    print("|---|---|---|---:|---:|---:|")
    for key in sorted(step_ms):
        m_name, weights, method = key
        ms_mu, ms_sd = mean_std(step_ms[key])
        r_mu, r_sd = mean_std(ratios[key])
        print(f"| {m_name} | {weights} | {method} | {len(step_ms[key])} | {ms_mu:.1f} +/- {ms_sd:.1f} | x{r_mu:.2f} +/- {r_sd:.2f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        default="models",
        choices=["models", "vit_scaling", "exact_svd"],
        help="Which timing benchmark to summarize (default: models)",
    )
    parser.add_argument(
        "--results-dir",
        default="./results/imagenet-timings",
        help="Root directory of timing JSONs (for models) or specific dir (for vit_scaling/exact_svd)",
    )
    parser.add_argument("--mode", default="appendix", choices=["appendix", "main"])
    args = parser.parse_args()

    if args.benchmark == "models":
        summarize_models(args.results_dir, args.mode)
    elif args.benchmark == "vit_scaling":
        target = args.results_dir
        if os.path.isdir(os.path.join(target, "vit-gradual")):
            target = os.path.join(target, "vit-gradual")
        summarize_vit_scaling(target)
    elif args.benchmark == "exact_svd":
        target = args.results_dir
        if os.path.isdir(os.path.join(target, "exact-svd")):
            target = os.path.join(target, "exact-svd")
        summarize_exact_svd(target)


if __name__ == "__main__":
    main()
