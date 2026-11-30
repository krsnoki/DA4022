"""Same-session head-to-head, L2 flushed: cuBLAS, SpInfer (bug-fixed), SpInfer-E, and our DELTA4-E fast2
kernels, on real Wanda layer-17 matrices, N = 8..64. SpInfer numbers come from spinfer_e/bench_spinfer_e
(fp16, its own cuBLAS fp16 baseline); ours from bench_spmv.bench (bf16, cuBLAS bf16 baseline).
  python3 headtohead2.py [50 60]"""
import os, re, subprocess, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import bench
from bench_d4tc import layers
from d4tc import Delta4EFast2, ext
from e2e_tc import cands
SPE = "/home/user/project/spinfer_e/bench_spinfer_e"
NAMES = {"fused qkv": "qkv", "o_proj": "o", "fused gate+up": "gateup", "down_proj": "down"}
ext()
for sp in (sys.argv[1:] or ["50", "60"]):
    for name, W in layers(sp):
        key = " ".join(name.split(" ")[:2]) if name.startswith("fused") else name.split(" ")[0]
        if key not in NAMES:
            continue
        M, K = W.shape
        f = f"/data/tmp/mats/w{sp}_{NAMES[key]}_{M}x{K}.fp16"
        spi = {}
        if os.path.exists(f):
            out = subprocess.run([SPE, f, str(M), str(K), "8,16,32,64", "1,2,3,4,5,6,7"], capture_output=True, text=True,
                                 timeout=3000, env=dict(os.environ, MAX2304="1")).stdout
            for m in re.finditer(r"RESULT M=\d+ K=\d+ N=(\d+) cublas_us=([\d.]+) spinfer_us=([\d.]+)\(sk\d+\) spinferE_us=([\d.]+)", out):
                spi[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
            if not spi:
                print("  SpInfer:", (out.strip().splitlines() or ["no output"])[-1], flush=True)
        MF = Delta4EFast2(W, pair=2)
        print(f"== {sp}% {name}", flush=True)
        for B in (8, 16, 32, 64):
            x = torch.randn(B, K, dtype=torch.bfloat16, device="cuda")
            tc = bench(lambda: F.linear(x, W), iters=100, warmup=10)
            best = None
            for c, k in cands("fast2p", B):
                try:
                    t = bench(lambda: MF.mm(x, cfg=c, ksplit=k), iters=40, warmup=5)
                except RuntimeError:
                    continue
                if best is None or t < best[0]:
                    best = (t, c)
            t = bench(lambda: MF.mm(x, cfg=best[1], ksplit=1), iters=100, warmup=10)
            if B in spi:
                cf, ts, te = spi[B]
                print(f"  N={B:>2}: ours {t:6.1f}us [{best[1]}] (x{tc / t:.2f} vs cuBLAS-bf16 {tc:.1f}) | SpInfer {ts:6.1f}"
                      f" (x{cf / ts:.2f} vs cuBLAS-fp16 {cf:.1f}) | SpInfer-E {te:6.1f} | ours vs SpInfer x{ts / t:.2f}, vs SpInfer-E x{te / t:.2f}", flush=True)
            else:
                print(f"  N={B:>2}: ours {t:6.1f}us [{best[1]}] (x{tc / t:.2f} vs cuBLAS {tc:.1f}) | SpInfer n/a", flush=True)
        del MF, W
        torch.cuda.empty_cache()
