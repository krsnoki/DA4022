import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import QWEN_LAYER, bench, load_tensor
from d4tc import Delta4EFast, ext
D = "/data/models/Qwen3-8B-wanda-50"
ext()
for nm, parts in (("gate+up", ("mlp.gate_proj", "mlp.up_proj")), ("down", ("mlp.down_proj",))):
    W = torch.cat([load_tensor(D, f"model.layers.{QWEN_LAYER}.{p}.weight") for p in parts]).bfloat16()
    M = Delta4EFast(W)
    R = W.shape[0]
    for B, cfg in ((8, 80142), (64, 74841)):
        x = torch.randn(B, W.shape[1], dtype=torch.bfloat16, device="cuda")
        y = torch.empty(B, R, device="cuda")
        t_bf16 = bench(lambda: M.mm(x, cfg=cfg, ksplit=1), iters=100)
        t_f32 = bench(lambda: M.mm(x, cfg=cfg, ksplit=1, out_dtype=torch.float32), iters=100)
        t_zero = bench(lambda: y.zero_(), iters=100)
        t_cast = bench(lambda: y.to(torch.bfloat16), iters=100)
        print(f"{nm} B={B}: kernel+zero+cast {t_bf16:.1f} | kernel+zero {t_f32:.1f} | zero alone {t_zero:.1f} | cast alone {t_cast:.1f} us", flush=True)
