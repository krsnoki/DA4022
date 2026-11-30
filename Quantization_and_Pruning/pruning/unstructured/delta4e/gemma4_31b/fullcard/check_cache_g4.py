"""Bit-exact check of the cached encodings (encode_g4.py cache, restored as in e2e_full_g4.py) with the CURRENT
d4tc kernels: encode_g4.exact() reconstructs every value of W (cfg 230841, one-hot x) plus a v5 config (633841)
on random x vs fp32 reference.   python3 check_cache_g4.py 50 60  -> prints mismatches per matrix"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from g4 import DEV, Ckpt, enc_path, enc_restore, fused_groups, load_fused, model_dir, text_config
from encode_g4 import exact
from d4tc import ext
ext()
cfg = text_config()
for sp in sys.argv[1:] or ["50", "60"]:
    ck = Ckpt(model_dir(sp))
    for li in (0, 5, 28, 29, 59):
        enc = torch.load(enc_path(sp, li))
        for g, parts in fused_groups(cfg, li):
            m = enc_restore(enc[g]); m.xq, m.bal = False, False
            W = load_fused(ck, li, parts)
            r = exact(m, W)
            x = torch.randn(64, W.shape[1], dtype=torch.bfloat16, device=DEV)
            ref = x.float() @ W.float().T
            e = ((m.mm(x, cfg=633841, ksplit=1, out_dtype=torch.float32) - ref).abs().max() / ref.abs().max()).item()
            print(f"{sp}% L{li} {g} {tuple(W.shape)}: exact() -> {r} | v5 633841 B=64 rel err {e:.1e}", flush=True)
            del m, W
        torch.cuda.empty_cache()
print("DONE", flush=True)
