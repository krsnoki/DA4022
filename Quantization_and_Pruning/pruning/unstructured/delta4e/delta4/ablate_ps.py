"""Persistent TMA kernel: stream-only vs full, DELTA4 vs DELTA4-E (gate+up and q_proj, wanda-50)."""
import os, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import QWEN_LAYER, bench, load_tensor
from d4tc import Delta4Tiled, Delta4ETiled, ext
D = "/data/models/Qwen3-8B-wanda-50"
ext()
for name, W in (("gate+up", torch.cat([load_tensor(D, f"model.layers.{QWEN_LAYER}.mlp.{p}.weight") for p in ("gate_proj", "up_proj")]).bfloat16()),
                ("q_proj", load_tensor(D, f"model.layers.{QWEN_LAYER}.self_attn.q_proj.weight").bfloat16())):
    M4, ME = Delta4Tiled(W), Delta4ETiled(W)
    for B, sfx in ((1, (142, 161)), (8, (831, 841)), (32, (831, 841))):
        x = torch.randn(B, W.shape[1], dtype=torch.bfloat16, device="cuda")
        td = bench(lambda: F.linear(x, W), iters=100, warmup=10)
        print(f"{name} B={B}: cuBLAS {td:.1f}us", flush=True)
        for M, base, lab in ((M4, 20000, "D4"), (ME, 30000, "D4E")):
            for s in sfx:
                r = []
                for abl in (0, 1, 2, 3, 7):
                    t = bench(lambda: M.mm(x, cfg=base + s, ksplit=1, abl=abl), iters=100, warmup=10)
                    r.append(t)
                print(f"   {lab} cfg {base + s}: full {r[0]:.1f} | no expand {r[1]:.1f} | no mma {r[2]:.1f} | stream only {r[3]:.1f}"
                      f" | W only {r[4]:.1f} ({M.bytes / r[4] / 1e3:.0f} GB/s)", flush=True)
