import os, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import QWEN_LAYER, bench, load_tensor
from d4tc import Delta4EBanded, Delta4ETiled, ext
D = "/data/models/Qwen3-8B-wanda-50"
ext()
W = torch.cat([load_tensor(D, f"model.layers.{QWEN_LAYER}.mlp.{p}.weight") for p in ("gate_proj", "up_proj")]).bfloat16()
ME, MR = Delta4ETiled(W), Delta4EBanded(W)
for B, ce, crs in ((8, 30142, (40134, 40143)), (32, 30432, (40432, 41432)), (64, 30822, (40822, 41822))):
    x = torch.randn(B, W.shape[1], dtype=torch.bfloat16, device="cuda")
    print(f"gate+up B={B}: cuBLAS {bench(lambda: F.linear(x, W)):.0f}us", flush=True)
    for M, c in [(ME, ce)] + [(MR, cr) for cr in crs]:
        r = [bench(lambda: M.mm(x, cfg=c, ksplit=1, abl=a), iters=50) for a in (0, 1, 2, 3, 7, 8)]
        print(f"  {c}: full {r[0]:.0f} | no decode {r[1]:.0f} | no mma {r[2]:.0f} | loads only {r[3]:.0f} | W only {r[4]:.0f} | bitmap build, no gather {r[5]:.0f}", flush=True)
