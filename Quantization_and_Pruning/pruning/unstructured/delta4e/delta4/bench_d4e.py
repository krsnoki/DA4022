"""cuBLAS (dense) vs tiled DELTA4 vs DELTA4-E (lossless exponent codebook) on tensor cores,
batch 1-64, real Wanda-pruned Qwen3-8B layer-17 weights. L2 flushed, median of runs.

  python3 bench_d4e.py [50|60|70]
"""
import json, os, sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import bench
from bench_d4tc import layers
from d4tc import Delta4ETiled, Delta4Tiled, ext

OUT = "/data/delta4/results"
BATCHES = [1, 2, 4, 8, 16, 32, 64]
# per batch: (non-persistent DELTA4 cfgs [ksplit swept], persistent cfg suffixes: 20000/30000 + s)
OLD = {1: [130, 141], 2: [230, 241], 4: [430, 431, 421], 8: [830, 831, 821], 16: [821, 830, 831],
       32: [821, 831], 64: [821, 831]}
_ALL = [142, 133, 242, 233, 432, 422, 822, 831]
PS = {B: [s for s in _ALL if (s // 100) * 8 <= max(B, 8) and (s // 100) * 8 * 4 >= B] for B in (1, 2, 4, 8, 16, 32, 64)}
NF = {1: 1, 2: 1, 4: 1, 8: 1, 16: 2, 32: 4, 64: 8}


def best(fn_cfgs):
    out = None
    for lab, fn in fn_cfgs:
        try:
            t = bench(fn, iters=50, warmup=5)
        except RuntimeError:
            continue
        if out is None or t < out[0]:
            out = (t, lab)
    return out


def main():
    sp = sys.argv[1] if len(sys.argv) > 1 else "50"
    ext()
    print(f"{torch.cuda.get_device_name()} wanda-{sp}", flush=True)
    res = []
    for name, W in layers(sp):
        R, C = W.shape
        M4, ME = Delta4Tiled(W), Delta4ETiled(W)
        print(f"{name}: effd DELTA4 {M4.effd():.3f} (ideal x{1 / M4.effd():.2f}) | DELTA4-E {ME.effd():.3f}"
              f" (ideal x{1 / ME.effd():.2f}), {ME.nexp} exponents", flush=True)
        for B in BATCHES:
            x = torch.randn(B, C, dtype=torch.bfloat16, device="cuda")
            td = bench(lambda: F.linear(x, W), iters=100, warmup=10)
            ref = F.linear(x, W).float()
            nf = NF[B]
            c4 = [(f"{c}/k{k}", (lambda c=c, k=k: M4.mm(x, cfg=c, ksplit=k))) for c in OLD[B] if c // 100 >= nf
                  for k in (1, 2, 4, 6, 8)]
            c4 += [(f"{20000 + s}", (lambda s=s: M4.mm(x, cfg=20000 + s, ksplit=1))) for s in PS[B]]
            ce = [(f"{30000 + s}", (lambda s=s: ME.mm(x, cfg=30000 + s, ksplit=1))) for s in PS[B]]
            t4, l4 = best(c4)
            te, le = best(ce)
            te = bench(lambda: ME.mm(x, cfg=int(le), ksplit=1), iters=100, warmup=10)
            y = ME.mm(x, cfg=int(le), ksplit=1).float()
            err = ((y - ref).norm() / ref.norm()).item()
            r = dict(layer=name, B=B, us_cublas=td, us_d4=t4, cfg_d4=l4, us_d4e=te, cfg_d4e=le,
                     sp_d4=td / t4, sp_d4e=td / te, ideal_d4=1 / M4.effd(), ideal_d4e=1 / ME.effd(), err=err)
            res.append(r)
            print(f"  B={B:>3}: cuBLAS {td:7.1f}us | DELTA4 {t4:7.1f}us x{td / t4:4.2f} [{l4}]"
                  f" | DELTA4-E {te:7.1f}us x{td / te:4.2f} [{le}] err {err:.1e}", flush=True)
        del M4, ME, W
        torch.cuda.empty_cache()
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/d4e_wanda{sp}.json", "w") as f:
        json.dump(dict(gpu=torch.cuda.get_device_name(), results=res), f, indent=1)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
