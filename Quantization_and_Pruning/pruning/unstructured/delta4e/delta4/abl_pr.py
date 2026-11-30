import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import bench
from bench_d4tc import layers
from d4tc import Delta4EFast2, ext
ext()
# abl bits: 1 = skip decode, 2 = skip mma, 4 = skip x loads
for name, W in layers("50"):
    if not any(k in name for k in ("gate", "down")):
        continue
    M = Delta4EFast2(W, pair=2)
    for B, c in ((32, 78442), (64, 230841)):
        x = torch.randn(B, W.shape[1], dtype=torch.bfloat16, device="cuda")
        r = {a: bench(lambda: M.mm(x, cfg=c, ksplit=1, abl=a), iters=60, warmup=5) for a in (0, 1, 2, 4, 3, 6, 7)}
        print(f"{name} B={B} {c}: full {r[0]:.1f}  -decode {r[1]:.1f}  -mma {r[2]:.1f}  -x {r[4]:.1f}  "
              f"loads+x only {r[3]:.1f}  decode only {r[6]:.1f}  W loads only {r[7]:.1f}", flush=True)
