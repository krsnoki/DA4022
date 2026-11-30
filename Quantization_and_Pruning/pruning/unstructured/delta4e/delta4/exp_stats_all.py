"""Exponent counts for every decoder matrix of a Wanda model: per matrix and per 64x64 tile."""
import sys, os, json, collections
import torch
from safetensors import safe_open
sp = sys.argv[1] if len(sys.argv) > 1 else "50"
d = f"/data/models/Qwen3-8B-wanda-{sp}"
idx = f"{d}/model.safetensors.index.json"
wm = json.load(open(idx))["weight_map"] if os.path.exists(idx) else None
def get(n):
    f = wm[n] if wm else "model.safetensors"
    with safe_open(f"{d}/{f}", framework="pt", device="cpu") as fh:
        return fh.get_tensor(n)
over = []
hist_mat = collections.Counter(); hist_tile = collections.Counter()
for li in range(36):
    for p in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        W = get(f"model.layers.{li}.{p}.weight").bfloat16()
        R, C = W.shape
        e = (W.view(torch.int16).to(torch.int32) >> 7) & 0xFF
        nz = W != 0
        ev = e[nz]
        cnt = torch.bincount(ev, minlength=256)
        used = int((cnt > 0).sum())
        E = e.view(R // 64, 64, C // 64, 64).permute(0, 2, 1, 3).reshape(-1, 4096)
        N = nz.view(R // 64, 64, C // 64, 64).permute(0, 2, 1, 3).reshape(-1, 4096)
        oh = torch.zeros(E.shape[0], 256, dtype=torch.int32).scatter_add_(1, E.long(), N.int())
        pt = (oh > 0).sum(1)
        hist_mat[used] += 1
        for v, c in zip(*torch.unique(pt, return_counts=True)):
            hist_tile[int(v)] += int(c)
        if used > 15:
            srt = cnt[cnt > 0].sort(descending=True).values
            over.append(f"L{li} {p}: {used} exps, top15 cover {srt[:15].sum().item() / srt.sum().item() * 100:.5f}%, rare values {srt[15:].sum().item()}, max per tile {int(pt.max())}")
print(f"wanda-{sp}: matrices by distinct exponents: {dict(sorted(hist_mat.items()))}")
print(f"tiles by distinct exponents: {dict(sorted(hist_tile.items()))}")
print(f"{len(over)} matrices over 15:")
for o in over: print("  ", o)
