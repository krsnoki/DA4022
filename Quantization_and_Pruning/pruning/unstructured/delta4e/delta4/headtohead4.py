"""Same-session, L2-flushed: Flash-LLM (and SpInfer, cuBLAS-fp16) from SpInfer's spmm_test_flush binary
(random weights at the same sparsity, best split-K of 1/3/5/7) vs our paired DELTA4-E fast2 kernels on the real
Wanda layer-17 matrices (best fast2p candidate). python3 headtohead4.py [50 60]"""
import os, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import bench
from bench_d4tc import layers
from d4tc import Delta4EFast2, ext
from e2e_tc import cands
from headtohead import theirs
ext()
print(torch.cuda.get_device_name(), flush=True)
for sp in (sys.argv[1:] or ["50", "60"]):
    for name, W in layers(sp):
        if not any(k in name for k in ("qkv", "o_proj", "gate", "down")):
            continue
        M, K = W.shape
        MF = Delta4EFast2(W, pair=2)
        print(f"== {sp}% {name}", flush=True)
        for B in (8, 16, 32, 64):
            th = theirs(M, K, B, int(sp))
            x = torch.randn(B, K, dtype=torch.bfloat16, device="cuda")
            tc = bench(lambda: F.linear(x, W), iters=100, warmup=10)
            best = None
            for c, k in cands("fast2p", B):
                t = bench(lambda: MF.mm(x, cfg=c, ksplit=k), iters=40, warmup=5)
                if best is None or t < best[0]:
                    best = (t, c)
            t = bench(lambda: MF.mm(x, cfg=best[1], ksplit=1), iters=100, warmup=10)
            fl = th.get("FlashLLM_v1", (float("nan"),))[0]
            si = th.get("SpInfer", (float("nan"),))[0]
            cf = th.get("CuBlas_TC", (float("nan"),))[0]
            print(f"  N={B:>2}: ours {t:6.1f}us [{best[1]}] | Flash-LLM {fl:6.1f} | SpInfer(rand) {si:6.1f} | cuBLAS bf16 {tc:6.1f} fp16 {cf:6.1f}"
                  f" | ours vs Flash-LLM x{fl / t:.2f}, vs SpInfer x{si / t:.2f}, vs cuBLAS x{tc / t:.2f}", flush=True)
        del MF, W
        torch.cuda.empty_cache()
