"""Markdown tables from the multi-seed training runs and the hardware bench.

python -m lowp.report --train results/train --hw results/hw_L4
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def _arm(r):
    return r["recipe"] + (" + RHT" if r["rht"] else "") + (" + SR grads" if r["sr_grad"] else "")


def train_table(folder):
    runs = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(folder, "train_s*.jsonl"))):
        for line in open(path):
            r = json.loads(line)
            runs[_arm(r)].append(r)
    base = np.array([r["final_val"] for r in runs["fp32"]])
    rows = ["| recipe | seeds | val loss (mean ± sd) | Δ vs fp32 (paired) | sim. time, s |",
            "|---|---|---|---|---|"]  # fmt: skip
    for arm, rs in runs.items():
        v = np.array([r["final_val"] for r in rs])
        d = v - base[: len(v)]  # same seed, same init and data order
        rows.append(f"| {arm} | {len(v)} | {v.mean():.4f} ± {v.std(ddof=1):.4f} | "
                    f"{d.mean():+.4f} ± {d.std(ddof=1):.4f} | "
                    f"{np.mean([r['seconds'] for r in rs]):.0f} |")  # fmt: skip
    return "\n".join(rows)


def hw_tables(folder):
    r = json.load(open(os.path.join(folder, "hw.json")))
    out = [f"GPU: {r['gpu']}, torch {r['torch']}", ""]
    out += ["| cast | values | mismatches vs simulated grid |", "|---|---|---|"]
    out += [f"| {k} | {v['values']:,} | {v['mismatches']} |" for k, v in r["grid"].items()]
    paths = ["fp32 GEMM", "fp8 -> fp32", "fp8 -> fp32, fast accum", "fp8 -> bf16"]
    for pos in (False, True):
        kind = "all-positive" if pos else "Gaussian"
        out += ["", f"Relative error, {kind} operands (256 × 256 × K):", ""]
        out += ["| K | " + " | ".join(paths) + " |", "|---" * (len(paths) + 1) + "|"]
        for a in r["accum"]:
            if a["positive"] == pos:
                out.append(f"| {a['K']:,} | " + " | ".join(f"{a[p]:.2e}" for p in paths) + " |")
    cols = ["bf16", "fp8", "fp8 fast accum", "fp8 + quantise (eager)", "fp8 + quantise (compiled)"]
    out += ["", "TFLOP/s (median of 30):", "", "| M × N × K | " + " | ".join(cols) + " |",
            "|---" * (len(cols) + 1) + "|"]  # fmt: skip
    for s in r["speed"]:
        out.append(
            f"| {s['M']}×{s['N']}×{s['K']} | " + " | ".join(f"{s[c]:.1f}" for c in cols) + " |"
        )
    out += [
        "",
        "| arm | params | tokens/s | peak memory, GB | final val loss |",
        "|---|---|---|---|---|",
    ]
    for arm, t in r["train"].items():
        out.append(f"| {arm} | {t['params'] / 1e6:.1f}M | {t['tokens_per_s']:,.0f} | "
                   f"{t['peak_mem_gb']:.2f} | {t['final_val']:.4f} |")  # fmt: skip
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="results/train")
    ap.add_argument("--hw", default="results/hw_L4")
    a = ap.parse_args(argv)
    if os.path.isdir(a.train):
        open(os.path.join(a.train, "summary.md"), "w", encoding="utf-8").write(
            train_table(a.train) + "\n"
        )
    if os.path.exists(os.path.join(a.hw, "hw.json")):
        open(os.path.join(a.hw, "summary.md"), "w", encoding="utf-8").write(hw_tables(a.hw) + "\n")


if __name__ == "__main__":
    main()
