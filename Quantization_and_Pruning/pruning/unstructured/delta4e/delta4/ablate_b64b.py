import os, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import QWEN_LAYER, bench, load_tensor
from d4tc import Delta4Tiled, Delta4ETiled, ext
D = "/data/models/Qwen3-8B-wanda-50"
ext()
W = torch.cat([load_tensor(D, f"model.layers.{QWEN_LAYER}.mlp.{p}.weight") for p in ("gate_proj", "up_proj")]).bfloat16()
M4, ME = Delta4Tiled(W), Delta4ETiled(W)
x = torch.randn(64, W.shape[1], dtype=torch.bfloat16, device="cuda")
print(f"B=64 cuBLAS {bench(lambda: F.linear(x, W)):.1f}", flush=True)
for M, c, ks in ((M4, 821, 6), (M4, 821, 1), (M4, 831, 6), (M4, 20822, 1), (M4, 20831, 1), (ME, 30822, 1), (ME, 30831, 1)):
    r = [bench(lambda: M.mm(x, cfg=c, ksplit=ks, abl=a), iters=50) for a in (0, 1, 2, 3, 4)]
    print(f"  {c}/k{ks}: full {r[0]:.0f} | no expand {r[1]:.0f} | no mma {r[2]:.0f} | loads only {r[3]:.0f} | no X {r[4]:.0f}", flush=True)
