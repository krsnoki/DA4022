"""v3 decoder vs v2 (needs the full build: D4TC_ALL=1), flushed, layer-17 Qwen3-8B. v2 = Delta4EFast2(pair=2) cfgs; F7 = split chains only (4xxxxx,
same encoding); F3 = split chains + XOR coding order (Delta4EFast3, 3xxxxx).  python3 bench_v3.py [50 60]"""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d4tc import Delta4EFast2, Delta4EFast3, ext
from bench_spmv import bench
from bench_d4tc import layers
ext()
CF = {8: [271142, 271133, 471142, 471133, 371142, 371133], 16: [271242, 78242, 471242, 478242, 371242, 371233, 378242],
      32: [78442, 271432, 478442, 471432, 378442, 378432, 371432], 64: [230841, 230861, 430841, 430861, 330841, 330831, 330861, 378841]}
for sp in sys.argv[1:] or ["50"]:
    for name, W in layers(sp):
        if not any(k in name for k in ("qkv", "gate", "down", "o_proj")):
            continue
        v2, v3 = Delta4EFast2(W, pair=2), Delta4EFast3(W)
        K = W.shape[1]
        print(f"== {sp}% {name}", flush=True)
        for B in (8, 16, 32, 64):
            x = torch.randn(B, K, dtype=torch.bfloat16, device="cuda")
            ref = v2.mm(x, cfg=CF[B][0], ksplit=1).float()
            out = []
            for c in CF[B]:
                M = v3 if 300000 <= c < 400000 else v2
                y = M.mm(x, cfg=c, ksplit=1).float()
                err = ((y - ref).abs().max() / (ref.abs().max() + 1e-6)).item()
                t = bench(lambda: M.mm(x, cfg=c, ksplit=1), iters=60, warmup=5)
                out.append(f"{c}:{t:.1f}" + ("" if err < 1e-2 else f"(ERR {err:.1e})"))
            print(f"  B={B}: " + "  ".join(out), flush=True)
        del v2, v3
        torch.cuda.empty_cache()
