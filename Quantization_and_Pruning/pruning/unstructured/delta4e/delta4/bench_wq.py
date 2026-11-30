"""Fast-format kernels only: persistent (80000+), warp-specialized 8P/4C (74000+), tunable groups (90000+),
vs SpInfer (flushed) and cuBLAS.  python3 bench_wq.py [50|60]"""
import os, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import bench
from bench_d4tc import layers
from bench_wp import SPINFER
from d4tc import Delta4EFast, Delta4EFast2, ext
PS = {8: [142, 133], 16: [242, 233], 32: [432, 422], 64: [822, 831]}
WP4 = {8: [142], 16: [242], 32: [442], 64: [841, 832]}
P5 = {8: [142, 133], 16: [242, 233], 32: [432], 64: [822]}
sp = sys.argv[1] if len(sys.argv) > 1 else "50"
ext()
for name, W in layers(sp):
    key = " ".join(name.split(" ")[:2]) if name.startswith("fused") else name.split(" ")[0]
    if key not in SPINFER[sp]:
        continue
    MF = Delta4EFast(W)
    MF2 = Delta4EFast2(W)
    print(f"== {sp}% {name}  effd {MF.effd():.3f}", flush=True)
    for B in (8, 16, 32, 64):
        x = torch.randn(B, W.shape[1], dtype=torch.bfloat16, device="cuda")
        tc = bench(lambda: F.linear(x, W), iters=100, warmup=10)
        res = {}
        for fam, base, lst, MM in (("PS", 80000, PS, MF), ("WP", 74000, WP4, MF), ("P5", 81000, P5, MF2), ("W5", 77000, WP4, MF2)):
            for s_ in lst[B]:
                try:
                    res[f"{fam}{base + s_}"] = bench(lambda: MM.mm(x, cfg=base + s_, ksplit=1), iters=60, warmup=5)
                except RuntimeError as ex:
                    pass
        bk = min(res, key=res.get)
        MB = MF2 if bk[:2] in ("P5", "W5") else MF
        t = bench(lambda: MB.mm(x, cfg=int(bk[2:]), ksplit=1), iters=100, warmup=10)
        si = SPINFER[sp][key][B]
        print(f"  B={B:>2}: cuBLAS {tc:6.1f} | " + " ".join(f"{k}:{v:.1f}" for k, v in res.items())
              + f" | best {bk} {t:.1f}us | x{si / t:.2f} vs SpInfer ({si}) x{tc / t:.2f} vs cuBLAS", flush=True)
    del MF, MF2, W
    torch.cuda.empty_cache()
