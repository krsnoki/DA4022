"""Where does the tiled-DELTA4 tensor-core kernel spend its time? (ncu is not permitted here,
so: switch pipeline stages off one at a time and time what is left.)

  abl bit 0: skip expansion (CUDA cores)   bit 1: skip mma (tensor cores)   bit 2: skip X loads
  python3 ablate_d4tc.py
"""
import os, sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import QWEN_LAYER, bench, load_tensor
from d4tc import Delta4Tiled, ext

D = "/data/models/Qwen3-8B-wanda-50"
MODES = [(0, "full"), (1, "no expand"), (2, "no mma"), (4, "no X load"), (3, "no expand+mma (loads only)"),
         (7, "W tile loads only")]
# (batch, configs to try) -- best configs from bench_d4tc_50_v4.log plus the warp-specialized ones
RUNS = [(1, [141, 10131]), (16, [230, 10231]), (64, [821, 10832, 10822]), (128, [821, 1631, 11622, 11621]),
        (256, [1631, 11622, 11621])]


def main():
    ext()
    for name, W in (("fused gate+up 24576x4096", torch.cat([load_tensor(D, f"model.layers.{QWEN_LAYER}.mlp.{p}.weight") for p in ("gate_proj", "up_proj")]).bfloat16()),
                    ("q_proj 4096x4096", load_tensor(D, f"model.layers.{QWEN_LAYER}.self_attn.q_proj.weight").bfloat16())):
        M = Delta4Tiled(W)
        R, C = W.shape
        wbytes = M.bytes
        print(f"== {name}: DELTA4 tiles {wbytes / 1e6:.1f} MB (dense {R * C * 2 / 1e6:.1f} MB)", flush=True)
        for B, cfgs in RUNS:
            x = torch.randn(B, C, dtype=torch.bfloat16, device="cuda")
            td = bench(lambda: F.linear(x, W), iters=100, warmup=10)
            print(f"  B={B}: cuBLAS {td:.1f}us ({R * C * 2 / td / 1e3:.0f} GB/s)", flush=True)
            for cfg in cfgs:
                best_ks, best_t = None, 1e9
                for ks in (1, 2, 3, 4, 6, 8):
                    try:
                        t = bench(lambda: M.mm(x, cfg=cfg, ksplit=ks), iters=30, warmup=5)
                    except RuntimeError:
                        continue
                    if t < best_t:
                        best_ks, best_t = ks, t
                if best_ks is None:
                    continue
                line = []
                for abl, lab in MODES:
                    t = bench(lambda: M.mm(x, cfg=cfg, ksplit=best_ks, abl=abl), iters=100, warmup=10)
                    line.append(f"{lab} {t:.1f}")
                print(f"    cfg {cfg} ks {best_ks}: " + " | ".join(line)
                      + f"  [W-only {wbytes / float(line[-1].split()[-1]) / 1e3:.0f} GB/s]", flush=True)
        del M, W
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
