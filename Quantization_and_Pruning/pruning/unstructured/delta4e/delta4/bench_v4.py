"""v2 vs v4 (balanced partition, Delta4EBal), v5 (dual-tile consumer, 63xxxx on Delta4EFast2(pair=2)) and v4+v5 (73xxxx),
flushed, layer-17 Qwen3-8B (DELTA4E.md 5.17-5.18). v4 families need the full build: D4TC_ALL=1 python3 bench_v4.py [50 60]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MAIN = False
import torch
import d4tc
from bench_spmv import bench
from bench_d4tc import layers
d4tc.ext()
V2 = {8: [271142, 271133], 16: [271242, 78242], 32: [78442, 271432], 64: [230841, 230861]}
V4 = {8: [571142, 571133], 16: [571242, 578242], 32: [578442, 571432, 578432], 64: [530841, 530861, 530831, 578841]}
V5 = {8: [], 16: [], 32: [634442, 633442], 64: [633841, 634841, 634861, 633831]}
V45 = {8: [], 16: [], 32: [734442, 733442], 64: [733841, 734841, 734861]}
print(torch.cuda.get_device_name(), flush=True)
for sp in sys.argv[1:] or ["50"]:
    for name, W in layers(sp):
        if not any(k in name for k in ("qkv", "gate", "down", "o_proj")):
            continue
        v2 = d4tc.Delta4EFast2(W, pair=2)
        v4 = None if MAIN else d4tc.Delta4EBal(W)
        K = W.shape[1]
        print(f"== {sp}% {name}", flush=True)
        for B in (8, 16, 32, 64):
            x = torch.randn(B, K, dtype=torch.bfloat16, device="cuda")
            ref = v2.mm(x, cfg=V2[B][0], ksplit=1).float()
            out = []
            for M, cfgs in ((v2, V2[B]), (v4, V4[B]), (v2, V5[B]), (v4, V45[B])):
                if M is None:
                    continue
                for c in cfgs:
                    y = M.mm(x, cfg=c, ksplit=1).float()
                    err = ((y - ref).abs().max() / (ref.abs().max() + 1e-6)).item()
                    t = bench(lambda: M.mm(x, cfg=c, ksplit=1), iters=100, warmup=10)
                    out.append(f"{c}:{t:.1f}" + ("" if err < 1e-2 else f"(ERR {err:.1e})"))
            print(f"  B={B}: " + "  ".join(out), flush=True)
        del v2, v4
        torch.cuda.empty_cache()
