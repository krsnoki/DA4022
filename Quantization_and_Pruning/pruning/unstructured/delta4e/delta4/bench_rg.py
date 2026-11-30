"""cuBLAS vs DELTA4-E (dense-tile kernel, cfg 30000+) vs a second format/kernel (default: DELTA4-E2, cfg 50000+;
"rg" argument: register-decode banded DELTA4-E, cfg 40000+),
real Wanda Qwen3-8B layer-17 weights, batch 1-64, L2 flushed, median.

  python3 bench_rg.py [50|60|70]
"""
import json, os, sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import bench
from bench_d4tc import layers
from d4tc import Delta4E2Tiled, Delta4EBanded, Delta4ETiled, ext

OUT = "/data/delta4/results"
BATCHES = [1, 2, 4, 8, 16, 32, 64]
PS = [142, 133, 242, 233, 432, 422, 822, 831]
RG = [40143, 40134, 40243, 41232, 40432, 41432, 40822, 40832, 41822]


def fits(cfg, B):
    nf = (cfg % 1000) // 100
    return nf * 8 <= max(B, 8) and nf * 8 * 4 >= B


def best(M, x, cfgs):
    out = None
    for c in cfgs:
        try:
            t = bench(lambda: M.mm(x, cfg=c, ksplit=1), iters=50, warmup=5)
        except RuntimeError:
            continue
        if out is None or t < out[0]:
            out = (t, c)
    t = bench(lambda: M.mm(x, cfg=out[1], ksplit=1), iters=100, warmup=10)
    return t, out[1]


def main():
    sp = sys.argv[1] if len(sys.argv) > 1 else "50"
    ext()
    print(f"{torch.cuda.get_device_name()} wanda-{sp}", flush=True)
    res = []
    for name, W in layers(sp):
        R, C = W.shape
        ME = Delta4ETiled(W)
        MR = Delta4EBanded(W) if 'rg' in sys.argv else Delta4E2Tiled(W)
        cands2 = RG if 'rg' in sys.argv else [50000 + s for s in PS]
        print(f"{name}: effd DELTA4-E {ME.effd():.3f} | other {MR.effd():.3f}", flush=True)
        for B in BATCHES:
            x = torch.randn(B, C, dtype=torch.bfloat16, device="cuda")
            td = bench(lambda: F.linear(x, W), iters=100, warmup=10)
            ref = F.linear(x, W).float()
            te, ce = best(ME, x, [30000 + s for s in PS if fits(30000 + s, B)])
            tr, cr = best(MR, x, [c for c in cands2 if fits(c, B)])
            err = ((MR.mm(x, cfg=cr, ksplit=1).float() - ref).norm() / ref.norm()).item()
            res.append(dict(layer=name, B=B, us_cublas=td, us_d4e=te, cfg_d4e=ce, us_rg=tr, cfg_rg=cr, err=err))
            print(f"  B={B:>3}: cuBLAS {td:7.1f}us | DELTA4-E {te:7.1f}us x{td / te:4.2f} [{ce}]"
                  f" | NEW {tr:7.1f}us x{td / tr:4.2f} [{cr}] ({te / tr:4.2f}x vs DELTA4-E) err {err:.1e}", flush=True)
        del ME, MR, W
        torch.cuda.empty_cache()
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/{'rg' if 'rg' in sys.argv else 'e2'}_wanda{sp}.json", "w"), indent=1)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
