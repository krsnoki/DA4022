"""Warp-specialized persistent kernel (cfg 70000/71000+) vs current best (DELTA4 / DELTA4-E) vs cuBLAS,
L2 flushed, real Wanda layer-17 weights. SpInfer reference = flushed numbers from headtohead_flushed.log.
  python3 bench_wp.py [50|60]
"""
import os, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import bench
from bench_d4tc import layers
from d4tc import Delta4EFast, Delta4ETiled, Delta4Tiled, ext
from e2e_tc import cands

SPINFER = {"50": {"fused qkv": {8: 73, 16: 73, 32: 75, 64: 81}, "o_proj": {8: 53, 16: 53, 32: 54, 64: 63},
                  "fused gate+up": {8: 224, 16: 227, 32: 233, 64: 246}, "down_proj": {8: 126, 16: 126, 32: 128, 64: 143}},
           "60": {"fused qkv": {8: 65, 16: 66, 32: 67, 64: 75}, "o_proj": {8: 48, 16: 49, 32: 50, 64: 60},
                  "fused gate+up": {8: 198, 16: 200, 32: 206, 64: 224}, "down_proj": {8: 106, 16: 108, 32: 110, 64: 126}}}
WP = {8: [142], 16: [242], 32: [442], 64: [841, 832]}


def best(M, x, cl):
    out = None
    for c, k in cl:
        try:
            t = bench(lambda: M.mm(x, cfg=c, ksplit=k), iters=40, warmup=5)
        except RuntimeError:
            continue
        if out is None or t < out[0]:
            out = (t, c, k)
    t = bench(lambda: M.mm(x, cfg=out[1], ksplit=out[2]), iters=100, warmup=10)
    return t, out[1]


def main():
    sp = sys.argv[1] if len(sys.argv) > 1 else "50"
    ext()
    for name, W in layers(sp):
        key = name.split(" ")[0] if not name.startswith("fused") else " ".join(name.split(" ")[:2])
        if key not in SPINFER[sp]:
            continue
        M4, ME, MF = Delta4Tiled(W), Delta4ETiled(W), Delta4EFast(W)
        print(f"== {sp}% {name}", flush=True)
        for B in (8, 16, 32, 64):
            x = torch.randn(B, W.shape[1], dtype=torch.bfloat16, device="cuda")
            tc = bench(lambda: F.linear(x, W), iters=100, warmup=10)
            t4, c4 = best(M4, x, cands("d4", B))
            te, ce = best(ME, x, cands("d4e", B))
            w4, cw4 = best(M4, x, [(70000 + s, 1) for s in WP[B]])
            we, cwe = best(ME, x, [(71000 + s, 1) for s in WP[B]])
            tf, cf = best(MF, x, [(80000 + s, 1) for s in (142, 133, 242, 233, 432, 422, 822, 831)
                                  if (s // 100) * 8 <= max(B, 8) and (s // 100) * 32 >= B] + [(74000 + s, 1) for s in WP[B]])
            ref = F.linear(x, W).float()
            err = ((MF.mm(x, cfg=cf, ksplit=1).float() - ref).norm() / ref.norm()).item()
            si = SPINFER[sp][key][B]
            bestours = min(t4, te, w4, we, tf)
            print(f"  B={B:>2}: cuBLAS {tc:6.1f} | D4 {t4:6.1f} [{c4}] D4E {te:6.1f} [{ce}] | WP-D4 {w4:6.1f} WP-D4E {we:6.1f}"
                  f" | FAST {tf:6.1f} [{cf}] | SpInfer {si} | best ours x{si / bestours:.2f} vs SpInfer, x{tc / bestours:.2f} vs cuBLAS  err {err:.1e}", flush=True)
        del M4, ME, MF, W
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
