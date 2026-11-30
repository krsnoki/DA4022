"""Exponent statistics of Wanda-surviving bf16 weights: can a per-tile exponent codebook store
values losslessly in fewer bits?  python3 exp_stats.py [50|60|70]"""
import sys, os
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import load_tensor

sp = sys.argv[1] if len(sys.argv) > 1 else "50"
d = f"/data/models/Qwen3-8B-wanda-{sp}"
for p in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"):
    from safetensors import safe_open
    import json
    idx = f"{d}/model.safetensors.index.json"
    f = json.load(open(idx))["weight_map"][f"model.layers.17.{p}.weight"] if os.path.exists(idx) else "model.safetensors"
    with safe_open(f"{d}/{f}", framework="pt", device="cpu") as fh:
        W = fh.get_tensor(f"model.layers.17.{p}.weight").bfloat16()
    R, C = W.shape
    bits = W.view(torch.int16).to(torch.int32) & 0xffff
    nz = W != 0
    e = (bits >> 7) & 0xff
    ev = e[nz]
    h = torch.bincount(ev, minlength=256).double()
    pr = h[h > 0] / h.sum()
    ent = -(pr * pr.log2()).sum().item()
    # per 64x64 tile: distinct exponents, and coverage of the tile's top-8 / top-16
    E = e.view(R // 64, 64, C // 64, 64).permute(0, 2, 1, 3).reshape(-1, 4096)
    N = nz.view(R // 64, 64, C // 64, 64).permute(0, 2, 1, 3).reshape(-1, 4096)
    oh = torch.zeros(E.shape[0], 256, dtype=torch.int32)
    oh.scatter_add_(1, E.long(), N.int())
    distinct = (oh > 0).sum(1).float()
    srt = oh.sort(1, descending=True).values
    tot = srt.sum(1).clamp_min(1).double()
    cov8 = (srt[:, :8].sum(1) / tot).mean().item()
    cov16 = (srt[:, :16].sum(1) / tot).mean().item()
    full16 = ((oh > 0).sum(1) <= 16).float().mean().item()
    full32 = ((oh > 0).sum(1) <= 32).float().mean().item()
    print(f"wanda-{sp} {p:<18} {R}x{C}: global exponent entropy {ent:.2f} bits, used {int((h>0).sum())} exps | "
          f"per tile distinct mean {distinct.mean():.1f} max {int(distinct.max())} | tiles fully covered by 16: {full16*100:.1f}%  by 32: {full32*100:.1f}% | "
          f"top-8 cover {cov8*100:.2f}%  top-16 cover {cov16*100:.3f}%", flush=True)
