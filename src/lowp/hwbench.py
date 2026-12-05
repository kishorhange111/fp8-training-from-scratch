"""Hardware FP8 benchmark (needs an sm_89+ GPU: L4, RTX 40xx, H100).

    python -m lowp.hwbench --out results/hw

1. **Grid identity.** Hardware casts to E4M3 / E5M2 against the simulated quantiser.
2. **Accumulation error against K.** All paths get the same E4M3 inputs, Gaussian or
   all-positive.
3. **GEMM throughput.** bf16 against FP8 (``use_fast_accum`` off and on), and FP8
   including the amax-and-cast of both operands, eager and ``torch.compile``d.
4. **Training.** A GPT-2-small-shaped byte model (d 768, 12 layers, ctx 512) in bf16
   autocast, then with every projection and MLP GEMM in FP8 on the tensor cores.
   Both start from the same initialisation and see the same batches. The bench
   reports loss curves, tokens/s and peak memory.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

from .formats import E4M3 as SIM_E4M3
from .formats import E5M2 as SIM_E5M2
from .hw import E4M3, E5M2, FP8Linear, accumulation_error, fp8_mm, to_fp8
from .linear import QLinear
from .model import GPT, GPTConfig
from .scaling import tensor
from .train import batches, load_text


def grid_identity(dev, n=20):
    out = {}
    for name, hw, sim in [("E4M3", E4M3, SIM_E4M3), ("E5M2", E5M2, SIM_E5M2)]:
        bad = total = 0
        for i in range(n):
            g = torch.Generator(device=dev).manual_seed(i)
            x = torch.randn(512, 512, device=dev, generator=g) * 10 ** (i % 7 - 3)
            x[0, 0] = 1e4 * x.abs().max()  # an outlier, so most values sit near the subnormals
            q, s = to_fp8(x, hw)
            bad += int((q.float() / s != tensor(x, sim)).sum())
            total += x.numel()
        out[name] = {"mismatches": bad, "values": total}
    return out


def timeit(f, iters=30):
    for _ in range(5):
        f()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        f()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2] / 1e3  # median seconds


def _speed_row(M, N, K, dev, q_compiled):
    a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    b = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
    aq, sa = to_fp8(a)
    bq, sb = to_fp8(b)
    tf = lambda f: 2 * M * N * K / timeit(f) / 1e12

    def with_q(quant):
        x, s1 = quant(a)
        y, s2 = quant(b)
        return fp8_mm(x, s1, y, s2)

    return {
        "M": M, "N": N, "K": K,
        "bf16": tf(lambda: a @ b.t()),
        "fp8": tf(lambda: fp8_mm(aq, sa, bq, sb)),
        "fp8 fast accum": tf(lambda: fp8_mm(aq, sa, bq, sb, fast_accum=True)),
        "fp8 + quantise (eager)": tf(lambda: with_q(to_fp8)),
        "fp8 + quantise (compiled)": tf(lambda: with_q(q_compiled)),
    }  # fmt: skip


def gemm_speed(dev):
    q_compiled = torch.compile(to_fp8)
    rows = []
    shapes = [(4096, 4096, 4096), (8192, 8192, 8192), (8192, 3072, 768), (8192, 768, 3072),
              (16384, 2304, 768)]  # fmt: skip
    for M, N, K in shapes:
        rows.append(_speed_row(M, N, K, dev, q_compiled))
        print(json.dumps(rows[-1]), flush=True)
    return rows


def swap_fp8(model):
    for blk in model.blocks:
        for name in ("qkv", "proj", "fc1", "fc2"):
            old = getattr(blk, name)
            new = FP8Linear(old.in_features, old.out_features, old.bias is not None)
            new.load_state_dict(old.state_dict())
            setattr(blk, name, new.to(old.weight.device))
    return model


def train_arm(arm, a, data, val, dev):
    torch.manual_seed(0)
    c = GPTConfig(d=a.d, layers=a.layers, heads=a.heads, ctx=a.ctx)
    model = GPT(c).to(dev)  # QLinear with no recipe is a plain nn.Linear
    if arm == "fp8":
        swap_fp8(model)
    assert (arm == "fp8") == any(isinstance(m, FP8Linear) for m in model.modules())
    assert arm == "fp8" or all(type(m) is QLinear for b in model.blocks for m in (b.qkv,))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1,
                            fused=True)  # fmt: skip
    sched = lambda s: (
        min(1.0, (s + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    )
    hist, toks, t_meas = [], 0, None
    torch.cuda.reset_peak_memory_stats()
    for step, (x, y) in enumerate(batches(data, a.batch, a.ctx, a.steps, seed=0)):
        if step == 20:
            torch.cuda.synchronize()
            t_meas, toks = time.perf_counter(), 0
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(step)
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        toks += x.numel()
        if step % 50 == 0 or step == a.steps - 1:
            row = {"step": step, "loss": float(loss)}
            if step % 500 == 0 or step == a.steps - 1:
                model.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    vl = [float(model(vx.to(dev), vy.to(dev)))
                          for vx, vy in batches(val, a.batch, a.ctx, 20, seed=123)]  # fmt: skip
                model.train()
                row["val"] = sum(vl) / len(vl)
            hist.append(row)
            print(json.dumps({"arm": arm, **row}), flush=True)
            if not math.isfinite(row["loss"]):
                break
    torch.cuda.synchronize()
    return {"arm": arm, "tokens_per_s": toks / (time.perf_counter() - t_meas),
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
            "params": sum(p.numel() for p in model.parameters()), "history": hist,
            "final_val": hist[-1].get("val")}  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/hw")
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--skip", nargs="*", default=[], help="grid accum speed train")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    res = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    path = os.path.join(a.out, "hw.json")
    if os.path.exists(path):
        res |= json.load(open(path))

    def save():
        json.dump(res, open(path, "w"), indent=1)

    if "grid" not in a.skip:
        res["grid"] = grid_identity(dev)
        print(json.dumps(res["grid"]), flush=True)
        save()
    if "accum" not in a.skip:
        res["accum"] = []
        for positive in (False, True):
            for K in (256, 1024, 4096, 16384, 65536):
                r = {"K": K, "positive": positive, **accumulation_error(256, 256, K, positive, dev)}
                res["accum"].append(r)
                print(json.dumps(r), flush=True)
        save()
    if "speed" not in a.skip:
        res["speed"] = gemm_speed(dev)
        save()
    if "train" not in a.skip:
        data = load_text(None, 8.0)
        n_val = len(data) // 20
        res.setdefault("train", {})
        for arm in ("bf16", "fp8"):
            if arm in res["train"]:
                continue
            res["train"][arm] = train_arm(arm, a, data[:-n_val], data[-n_val:], dev)
            res["train"][arm]["config"] = {k: v for k, v in vars(a).items() if k != "skip"}
            save()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
