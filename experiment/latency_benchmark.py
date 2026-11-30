"""Measure actual single-tick CPU inference latency of A3 and G1 policies.

Profiles 7,409 sequential actor forward passes on pre-generated inputs.
New measurements are written separately from the archived results.
"""
import csv
import json
import os
import platform
import time
from pathlib import Path

for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch
from torch.nn import functional as F

ARCHIVE = Path(os.environ.get("TICPS_ARCHIVE", Path(__file__).resolve().parents[2] / "A3_G1_TaiJi_Final"))
OUT_DIR = Path(__file__).resolve().parent / "rerun"


def load_torch_actor(ckpt_path: Path):
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    norm = st["obs_norm_state_dict"]
    p = st["model_state_dict"]
    mean = norm["_mean"].squeeze(0).float()
    std = norm["_std"].squeeze(0).float() + 0.01
    has_bal = "actor.0.balance_weight" in p
    w0, b0 = p["actor.0.weight"].float(), p["actor.0.bias"].float()
    wb = p["actor.0.balance_weight"].float() if has_bal else None
    w2, b2 = p["actor.2.weight"].float(), p["actor.2.bias"].float()
    w4, b4 = p["actor.4.weight"].float(), p["actor.4.bias"].float()
    w6, b6 = p["actor.6.weight"].float(), p["actor.6.bias"].float()
    in_dim = 164 if has_bal else 160

    def run(obs_t):
        x = (obs_t - mean) / std
        if has_bal:
            h = F.linear(x[:160], w0, b0) + F.linear(x[160:], wb, None)
        else:
            h = F.linear(x, w0, b0)
        h = F.elu(h)
        h = F.elu(F.linear(h, w2, b2))
        h = F.elu(F.linear(h, w4, b4))
        return F.linear(h, w6, b6)

    return run, in_dim


def load_numpy_actor(ckpt_path: Path):
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    norm = st["obs_norm_state_dict"]
    p = st["model_state_dict"]
    mean = norm["_mean"].squeeze(0).numpy().astype(np.float32)
    inv_std = (1.0 / (norm["_std"].squeeze(0).numpy().astype(np.float32) + 0.01)).astype(np.float32)
    has_bal = "actor.0.balance_weight" in p
    w0T = np.ascontiguousarray(p["actor.0.weight"].numpy().astype(np.float32).T)
    b0 = p["actor.0.bias"].numpy().astype(np.float32)
    wbT = np.ascontiguousarray(p["actor.0.balance_weight"].numpy().astype(np.float32).T) if has_bal else None
    w2T = np.ascontiguousarray(p["actor.2.weight"].numpy().astype(np.float32).T)
    b2 = p["actor.2.bias"].numpy().astype(np.float32)
    w4T = np.ascontiguousarray(p["actor.4.weight"].numpy().astype(np.float32).T)
    b4 = p["actor.4.bias"].numpy().astype(np.float32)
    w6T = np.ascontiguousarray(p["actor.6.weight"].numpy().astype(np.float32).T)
    b6 = p["actor.6.bias"].numpy().astype(np.float32)
    in_dim = 164 if has_bal else 160

    def run(obs_np):
        x = (obs_np - mean) * inv_std
        h = (x[:160] @ w0T + b0 + x[160:] @ wbT) if has_bal else (x @ w0T + b0)
        h = np.where(h > 0.0, h, np.expm1(np.minimum(h, 0.0)))
        h = h @ w2T + b2
        h = np.where(h > 0.0, h, np.expm1(np.minimum(h, 0.0)))
        h = h @ w4T + b4
        h = np.where(h > 0.0, h, np.expm1(np.minimum(h, 0.0)))
        return h @ w6T + b6

    return run, in_dim


def bench(fn, inputs, warmup=200):
    for i in range(warmup):
        fn(inputs[i % len(inputs)])
    times_ms = np.empty(len(inputs), dtype=np.float64)
    for i, x in enumerate(inputs):
        t0 = time.perf_counter_ns()
        fn(x)
        times_ms[i] = (time.perf_counter_ns() - t0) * 1e-6
    return times_ms


def main():
    torch.set_num_threads(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    N = 7409
    summary = []
    raw_dict = {}

    configs = [
        ("A3_final", ARCHIVE / "robots/a3/models/final.pt", "PyTorch-CPU-1T", "torch"),
        ("A3_final", ARCHIVE / "robots/a3/models/final.pt", "NumPy-FP32-1T", "numpy"),
        ("G1_final", ARCHIVE / "robots/g1/models/final.pt", "PyTorch-CPU-1T", "torch"),
        ("G1_final", ARCHIVE / "robots/g1/models/final.pt", "NumPy-FP32-1T", "numpy"),
    ]

    with torch.no_grad():
        for model_name, ckpt, backend, kind in configs:
            if kind == "torch":
                fn, dim = load_torch_actor(ckpt)
                inputs = [torch.from_numpy(rng.standard_normal(dim).astype(np.float32)) for _ in range(N)]
            else:
                fn, dim = load_numpy_actor(ckpt)
                inputs = [rng.standard_normal(dim).astype(np.float32) for _ in range(N)]
            t_ms = bench(fn, inputs)
            key = f"{model_name}__{backend}"
            raw_dict[key] = t_ms
            row = {
                "model": model_name,
                "backend": backend,
                "input_dim": dim,
                "n_ticks": N,
                "mean_ms": float(t_ms.mean()),
                "std_ms": float(t_ms.std()),
                "median_ms": float(np.median(t_ms)),
                "p95_ms": float(np.quantile(t_ms, 0.95)),
                "p99_ms": float(np.quantile(t_ms, 0.99)),
                "p999_ms": float(np.quantile(t_ms, 0.999)),
                "max_ms": float(t_ms.max()),
                "budget_20ms_headroom_pct": float(100.0 * (1.0 - np.quantile(t_ms, 0.999) / 20.0)),
                "cpu_info": platform.processor(),
            }
            summary.append(row)
            print(f"{model_name:8s} | {backend:14s} | mean={row['mean_ms']:.4f}ms p95={row['p95_ms']:.4f}ms p99={row['p99_ms']:.4f}ms p99.9={row['p999_ms']:.4f}ms max={row['max_ms']:.4f}ms", flush=True)

    np.savez_compressed(OUT_DIR / "inference_latency_raw.npz", **raw_dict)
    with (OUT_DIR / "inference_latency_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    (OUT_DIR / "inference_latency_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
