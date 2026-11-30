"""Export the DENSE (unpruned) Gemma 4 31B layer-28 (sliding) / layer-29 (full attention) matrices, fused as the
kernels see them, as raw row-major bf16 for ZipGEMM's real-weights harness (Gemma variant of
baselines/zipserv/export_dense.py). CPU only.
  python3 export_dense_g4.py   -> /data/tmp/mats_gemma4/dense_L{28,29}_<g>_<M>x<K>.bf16
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from g4 import DENSE, PFX, Ckpt, fused_groups, text_config
from kernels_g4 import GLOBAL, SLIDING

OUT = "/data/tmp/mats_gemma4"


def dense_path(li, g, M, K):
    return f"{OUT}/dense_L{li}_{g}_{M}x{K}.bf16"


if __name__ == "__main__":
    cfg, ck = text_config(), Ckpt(DENSE)
    os.makedirs(OUT, exist_ok=True)
    for li in (SLIDING, GLOBAL):
        for g, parts in fused_groups(cfg, li):
            if li == GLOBAL and g in ("gateup", "down"):
                continue
            W = torch.cat([ck.get(f"{PFX}layers.{li}.{p}.weight") for p in parts]).bfloat16().contiguous()
            M, K = W.shape
            f = dense_path(li, g, M, K)
            W.view(torch.int16).numpy().tofile(f)
            print(f, M, K, "zeros", int((W == 0).sum()), flush=True)
