#!/usr/bin/env python3
"""fast-hadamard-transform-mars perf baseline (Hadamard kernel latency)."""
import statistics
import time

import torch
from fast_hadamard_transform import hadamard_transform


def had_matrix(N, device):
    H = torch.ones(1, 1, device=device)
    while H.shape[0] < N:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / (N ** 0.5)


def med(fn, iters=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


for DT in (torch.float16, torch.bfloat16, torch.float32):
    for N in (1024, 4096, 16384):
        x = torch.randn(8, N, device="cuda", dtype=DT)
        t = med(lambda: hadamard_transform(x, scale=N ** -0.5))
        ref = hadamard_transform(x, scale=N ** -0.5)
        Hn = had_matrix(N, "cuda").to(DT)
        yref = (Hn @ x.T).T
        diff = (ref.float() - yref.float()).abs().max().item()
        print(f"{DT} N={N}: {t:.3f} ms max_abs_diff_vs_matrix={diff:.2e}")
print("FHT_PERF_OK")
