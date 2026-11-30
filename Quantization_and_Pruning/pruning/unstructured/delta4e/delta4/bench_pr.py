"""Row-block grouping (PH) and register-cap (MB) families vs current best fast2, flushed, layer-17 matrices."""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import bench
from bench_d4tc import layers
from d4tc import Delta4EFast2, ext
ext()
CF = {8: [81142, 81133, 271142, 271133], 16: [81242, 81233, 271242, 271233, 78242], 32: [77442, 78442, 81432, 271432], 64: [230841]}
ph = lambda c: 2 if 78000 <= c < 80000 or 200000 <= c < 210000 or 230000 <= c < 280000 else 1
for sp in sys.argv[1:] or ["50"]:
    for name, W in layers(sp):
        if not any(k in name for k in ("qkv", "gate", "down", "o_proj")):
            continue
        Ms = {p: Delta4EFast2(W, pair=p) for p in (1, 2)}
        K = W.shape[1]
        print(f"== {sp}% {name}", flush=True)
        for B in (8, 16, 32, 64):
            x = torch.randn(B, K, dtype=torch.bfloat16, device="cuda")
            ref = Ms[1].mm(x, cfg=77442, ksplit=1).float()
            out = []
            for c in CF[B]:
                M = Ms[ph(c)]
                try:
                    y = M.mm(x, cfg=c, ksplit=1).float()
                    err = ((y - ref).abs().max() / (ref.abs().max() + 1e-6)).item()
                    out.append(f"{c}:{bench(lambda: M.mm(x, cfg=c, ksplit=1), iters=60, warmup=5):.1f}" + ("" if err < 1e-2 else f"(ERR {err:.1e})"))
                except RuntimeError as e:
                    out.append(f"{c}:fail {str(e)[:40]}")
            print(f"  B={B}: " + "  ".join(out), flush=True)
        del Ms
        torch.cuda.empty_cache()
