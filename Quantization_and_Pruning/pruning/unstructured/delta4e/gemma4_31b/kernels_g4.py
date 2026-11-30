"""DELTA4-E v2 kernels on real Gemma 4 31B Wanda matrices: correctness of every paired (fast2p) config
(as test_d4tc.py FP) and per-layer flushed timing vs cuBLAS (F.linear) at batch 1/8/16/32/64 with the
autotuned e2e_tc.cands("fast2p", B) candidates.

Matrices: layer 28 (sliding attention: fused q/k/v 16384x5376, o 5376x8192, fused gate/up 43008x5376,
down 5376x21504) and layer 29 (full attention: fused q/k 18432x5376 (k = v), o 5376x16384).

  python3 kernels_g4.py [50 60]   -> results/kernels_<sp>.json
"""
import json, sys, time

import torch
import torch.nn.functional as F

from g4 import DEV, RESULTS, Ckpt, fused_groups, load_fused, log, model_dir, text_config
from bench_spmv import bench
from d4tc import Delta4EFast2, ext
from e2e_tc import cands

FP_CFGS = (78242, 78442, 78841, 79841, 78461, 78481, 78861, 78881, 78462, 78862, 79861, 79881, 230841, 230831,
           230861, 230442, 244841, 245861, 246861, 244442, 262041, 266041, 262141, 266141, 266241, 262241,
           271142, 271133, 271242, 271233, 271432)          # test_d4tc.py suite FP
SLIDING, GLOBAL = 28, 29
BATCHES = (1, 8, 16, 32, 64)


def matrices(sp, cfg):
    ck = Ckpt(model_dir(sp))
    for li in (SLIDING, GLOBAL):
        for g, parts in fused_groups(cfg, li):
            if li == GLOBAL and g in ("gateup", "down"):
                continue                                        # same shapes as layer 28
            W = load_fused(ck, li, parts)
            yield f"L{li} {g} {W.shape[0]}x{W.shape[1]}", W


@torch.no_grad()
def main():
    ext()
    cfg = text_config()
    print(torch.cuda.get_device_name(), flush=True)
    for sp in sys.argv[1:] or ["50", "60"]:
        out = []
        for name, W in matrices(sp, cfg):
            R, C = W.shape
            M = Delta4EFast2(W, pair=2)
            # correctness: every paired config, B in {1,3,8,17,64}, vs fp32 reference
            bad, ran = [], 0
            for B in (1, 3, 8, 17, 64):
                x = torch.randn(B, C, dtype=torch.bfloat16, device=DEV)
                ref = x.float() @ W.float().T
                scale = ref.abs().max().item() + 1e-6
                for c in FP_CFGS:
                    try:
                        y = M.mm(x, cfg=c, ksplit=1, out_dtype=torch.float32)
                    except Exception as ex:
                        if "too large" in str(ex):
                            continue
                        bad.append(f"B{B}/c{c}:{type(ex).__name__}")
                        continue
                    ran += 1
                    err = (y - ref).abs().max().item() / scale
                    if not (err < 1e-2 and bool(torch.isfinite(y).all())):
                        bad.append(f"B{B}/c{c}:err{err:.1e}")
            print(f"== {sp}% {name}: effd={M.effd():.3f} exps={M.nexp} patched={M.nexc} | correctness: {ran} runs, "
                  + ("all ok" if not bad else f"{len(bad)} FAIL " + " ".join(bad[:6])), flush=True)
            r = dict(name=name, shape=[R, C], effd=M.effd(), nexp=M.nexp, nexc=M.nexc, runs=ran, fails=bad, t={})
            for B in BATCHES:
                x = torch.randn(B, C, dtype=torch.bfloat16, device=DEV)
                tc = bench(lambda: F.linear(x, W), iters=100, warmup=10)
                best = None
                for c, k in cands("fast2p", B):
                    try:
                        t = bench(lambda: M.mm(x, cfg=c, ksplit=k), iters=40, warmup=5)
                    except RuntimeError:
                        continue
                    if best is None or t < best[0]:
                        best = (t, c)
                t = bench(lambda: M.mm(x, cfg=best[1], ksplit=1), iters=100, warmup=10)
                r["t"][B] = dict(ours=t, cfg=best[1], cublas=tc, speedup=tc / t)
                print(f"  B={B:>2}: ours {t:7.1f} us [{best[1]}]  cuBLAS {tc:7.1f} us  x{tc / t:.2f}", flush=True)
            out.append(r)
            del M, W
            torch.cuda.empty_cache()
        json.dump(out, open(f"{RESULTS}/kernels_{sp}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
