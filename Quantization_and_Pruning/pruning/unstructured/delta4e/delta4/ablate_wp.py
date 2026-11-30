import os, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import QWEN_LAYER, bench, load_tensor
from d4tc import Delta4EFast, ext
D = "/data/models/Qwen3-8B-wanda-50"
ext()
W = torch.cat([load_tensor(D, f"model.layers.{QWEN_LAYER}.mlp.{p}.weight") for p in ("gate_proj", "up_proj")]).bfloat16()
ME = Delta4EFast(W)
for B, cfgs in ((8, (80142, 74142)), (32, (80432, 74442)), (64, (74841, 80822, 74832))):
    x = torch.randn(B, W.shape[1], dtype=torch.bfloat16, device="cuda")
    print(f"gate+up B={B}: cuBLAS {bench(lambda: F.linear(x, W)):.0f}", flush=True)
    for c in cfgs:
        r = [bench(lambda: ME.mm(x, cfg=c, ksplit=1, abl=a), iters=50) for a in (0, 1, 2, 4, 3, 7)]
        print(f"  {c}: full {r[0]:.0f} | no expand {r[1]:.0f} | no mma {r[2]:.0f} | no X {r[3]:.0f} | loads only {r[4]:.0f} | W only {r[5]:.0f}", flush=True)
