"""Export dense (unpruned) Qwen3-8B layer-17 matrices as raw row-major bf16 for ZipGEMM's harness."""
import os, sys
sys.path.insert(0, "/home/user/project/delta4")
import torch
import json
from safetensors import safe_open
from bench_spmv import QWEN_LAYER
d = "/data/models/Qwen3-8B"
wm = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]
def t(p):
    n = f"model.layers.{QWEN_LAYER}.{p}.weight"
    with safe_open(f"{d}/{wm[n]}", framework="pt", device="cpu") as fh:
        return fh.get_tensor(n).bfloat16()
mats = {"qkv": torch.cat([t(f"self_attn.{p}_proj") for p in "qkv"]), "o": t("self_attn.o_proj"),
        "gateup": torch.cat([t("mlp.gate_proj"), t("mlp.up_proj")]), "down": t("mlp.down_proj")}
os.makedirs("/data/tmp/mats", exist_ok=True)
for k, W in mats.items():
    M, K = W.shape
    f = f"/data/tmp/mats/dense_{k}_{M}x{K}.bf16"
    W.contiguous().cpu().view(torch.int16).numpy().tofile(f)
    print(f, M, K, "zeros", int((W == 0).sum()))
