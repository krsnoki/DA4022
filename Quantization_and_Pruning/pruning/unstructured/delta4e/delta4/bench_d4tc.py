"""Tiled DELTA4 on tensor cores vs dense cuBLAS (F.linear) across batch sizes, on real
Wanda-pruned Qwen3-8B layer-17 weights. L2 flushed before every timed run, median of runs.

  python3 bench_d4tc.py [50|60|70] [quick]
"""
import json, os, sys, time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import QWEN_LAYER, bench, load_tensor
from d4tc import Delta4Tiled, ext, pick

OUT = "/data/delta4/results"
BATCHES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
CFGS = {1: [130, 141, 20142, 20161], 2: [230, 241, 20242, 20261], 4: [430, 431, 421, 20441, 20432],
        8: [830, 831, 821, 10832, 20831, 20841],
        16: [1621, 1631, 821, 10822, 11622, 11621], 32: [1621, 1631, 10822, 11622, 11621]}


def layers(sp):
    d = f"/data/models/Qwen3-8B-wanda-{sp}"
    t = lambda p: load_tensor(d, f"model.layers.{QWEN_LAYER}.{p}.weight").bfloat16()
    yield "q_proj 4096x4096", t("self_attn.q_proj")
    yield "k_proj 1024x4096", t("self_attn.k_proj")
    yield "fused qkv 6144x4096", torch.cat([t(f"self_attn.{p}_proj") for p in "qkv"])
    yield "o_proj 4096x4096", t("self_attn.o_proj")
    yield "fused gate+up 24576x4096", torch.cat([t("mlp.gate_proj"), t("mlp.up_proj")])
    yield "down_proj 4096x12288", t("mlp.down_proj")


def nf_for(B):
    for nf in (1, 2, 4, 8, 16):
        if nf * 8 >= B:
            return nf
    return 32


def main():
    sp = sys.argv[1] if len(sys.argv) > 1 else "50"
    quick = "quick" in sys.argv
    ext()
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    print(f"{torch.cuda.get_device_name()} SMs={nsm} wanda-{sp}", flush=True)
    res = []
    for name, W in layers(sp):
        R, C = W.shape
        M = Delta4Tiled(W)
        print(f"{name}: effd {M.effd():.3f} (ideal speedup x{1 / M.effd():.2f}), max tile {M.maxt} B", flush=True)
        for B in (BATCHES[:9] if quick else BATCHES):
            x = torch.randn(B, C, dtype=torch.bfloat16, device="cuda")
            t_dense = bench(lambda: F.linear(x, W), iters=100, warmup=10)
            ref = F.linear(x, W).float()
            # sweep configs and split-K, keep the best (autotune)
            nf = nf_for(B)
            cands = CFGS[min(nf, 32)]
            base_cfg, base_ks = pick(M.RB, M.KC, B)
            best = None
            for cfg in cands:
                for ks in sorted({1, 2, 3, 4, 6, 8, base_ks}):
                    if ks > M.KC:
                        continue
                    try:
                        t = bench(lambda: M.mm(x, cfg=cfg, ksplit=ks), iters=50, warmup=5)
                    except RuntimeError as ex:
                        continue
                    if best is None or t < best[0]:
                        best = (t, cfg, ks)
            t, cfg, ks = best
            y = M.mm(x, cfg=cfg, ksplit=ks).float()
            err = ((y - ref).norm() / ref.norm()).item()
            t = bench(lambda: M.mm(x, cfg=cfg, ksplit=ks), iters=100, warmup=10)
            r = dict(layer=name, R=R, C=C, B=B, us_cublas=t_dense, us_d4tc=t, cfg=cfg, ksplit=ks,
                     speedup=t_dense / t, ideal=1 / M.effd(), err=err, effd=M.effd())
            res.append(r)
            print(f"  B={B:>5}: cuBLAS {t_dense:8.1f}us  d4tc {t:8.1f}us  x{t_dense / t:5.2f}"
                  f"  (cfg {cfg}, ksplit {ks}, err {err:.1e})", flush=True)
        del M, W
        torch.cuda.empty_cache()
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/d4tc_wanda{sp}.json", "w") as f:
        json.dump(dict(gpu=torch.cuda.get_device_name(), sms=nsm, results=res), f, indent=1)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
