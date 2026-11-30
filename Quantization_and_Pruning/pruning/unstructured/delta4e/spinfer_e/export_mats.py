"""Export Wanda Qwen3-8B layer-17 matrices (q/k/v fused, o, gate/up fused, down) as raw fp16 for the
SpInfer harness, and report whether every value is a bf16 that converts exactly to normal fp16."""
import json, os, sys
import torch
from safetensors import safe_open
OUT = "/data/tmp/mats"
SHAPES = [("qkv", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]), ("o", ["self_attn.o_proj"]),
          ("gateup", ["mlp.gate_proj", "mlp.up_proj"]), ("down", ["mlp.down_proj"])]
for sp in sys.argv[1:] or ["50", "60"]:
    d = f"/data/models/Qwen3-8B-wanda-{sp}"
    wm = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"] if os.path.exists(f"{d}/model.safetensors.index.json") else None
    def get(n):
        with safe_open(f"{d}/{wm[n] if wm else 'model.safetensors'}", framework="pt", device="cpu") as fh:
            return fh.get_tensor(n)
    for name, parts in SHAPES:
        W = torch.cat([get(f"model.layers.17.{p}.weight") for p in parts]).bfloat16()
        H = W.half()
        exact = bool((H.bfloat16() == W).all())
        hb = H.view(torch.int16).to(torch.int32) & 0xFFFF
        nz = H != 0
        sub = int(((hb & 0x7C00) == 0)[nz].sum())
        low = int(((hb & 7) != 0)[nz].sum())
        exps = int(torch.unique(((hb >> 10) & 31)[nz]).numel())
        f = f"{OUT}/w{sp}_{name}_{W.shape[0]}x{W.shape[1]}.fp16"
        H.contiguous().numpy().tofile(f)
        print(f"{f}: bf16->fp16 exact {exact}, fp16 subnormal nonzeros {sub}, low-3-bit nonzero {low}, fp16 exponents {exps}", flush=True)
