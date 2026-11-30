import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import bench
from bench_d4tc import layers
from d4tc import Delta4EFast2, ext
ext()
for n in (102, 60):
    a = torch.empty(n * 2 ** 20 // 4, dtype=torch.float32, device="cuda")
    t = bench(lambda: a.sum(), iters=40, warmup=5)
    t2 = bench(lambda: torch.clamp_(a, max=1e30), iters=40, warmup=5)
    print(f"read {n} MB: {t:.1f} us = {n * 2**20 / t / 1e6:.3f} TB/s;  read+write in place: {t2:.1f} us = {2 * n * 2**20 / t2 / 1e6:.3f} TB/s", flush=True)
for name, W in layers("50"):
    if not any(k in name for k in ("gate", "down")):
        continue
    M = Delta4EFast2(W, pair=2)
    R = W.shape[0]
    print(name, f"blob {M.blob.numel() / 2**20:.1f} MB  floor@measured-read = see above", flush=True)
    for B in (32, 64):
        y = torch.empty(B, R, dtype=torch.float32, device="cuda")
        t = bench(lambda: y.zero_(), iters=60, warmup=5)
        t2 = bench(lambda: y.to(torch.bfloat16), iters=60, warmup=5)
        t3 = bench(lambda: (y.zero_(), y.to(torch.bfloat16)), iters=60, warmup=5)
        print(f"  B={B}: zero {t:.1f}  cast {t2:.1f}  both {t3:.1f} us", flush=True)
