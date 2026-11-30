import os, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import QWEN_LAYER, bench, load_tensor
from d4tc import Delta4ETiled, ext
D = "/data/models/Qwen3-8B-wanda-50"
ext()
W = torch.cat([load_tensor(D, f"model.layers.{QWEN_LAYER}.mlp.{p}.weight") for p in ("gate_proj", "up_proj")]).bfloat16()
ME = Delta4ETiled(W)
for B, cfgs in ((32, (30432, 30422)), (64, (30822, 30831, 30432))):
    x = torch.randn(B, W.shape[1], dtype=torch.bfloat16, device="cuda")
    print(f"B={B} cuBLAS {bench(lambda: F.linear(x, W)):.1f}", flush=True)
    for c in cfgs:
        r = [bench(lambda: ME.mm(x, cfg=c, ksplit=1, abl=a), iters=50) for a in (0, 4, 1, 2, 3, 7)]
        print(f"  {c}: full {r[0]:.0f} | no X {r[1]:.0f} | no expand {r[2]:.0f} | no mma {r[3]:.0f} | loads only {r[4]:.0f} | W only {r[5]:.0f}", flush=True)
