"""Quick sanity check that the default build still gives v2's speed: gate+up / down 50 %, B = 8, 32, 64, best fast2p cfg."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from d4tc import Delta4EFast2, ext
from bench_spmv import bench
from bench_d4tc import layers
from e2e_tc import cands
ext()
print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).multi_processor_count, "SMs", flush=True)
for name, W in layers("50"):
    if not any(k in name for k in ("gate", "down")):
        continue
    M = Delta4EFast2(W, pair=2)
    for B in (8, 32, 64):
        x = torch.randn(B, W.shape[1], dtype=torch.bfloat16, device="cuda")
        best = min((bench(lambda: M.mm(x, cfg=c, ksplit=k), iters=40, warmup=5), c) for c, k in cands("fast2p", B))
        print(f"{name:<26} B={B:>2}: {best[0]:6.1f} us [{best[1]}]", flush=True)
