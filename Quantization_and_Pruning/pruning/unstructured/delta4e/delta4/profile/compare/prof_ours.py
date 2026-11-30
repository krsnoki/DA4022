"""ncu target: our kernel on Qwen3-8B layer-17 gate+up (3 launches; profile the 3rd).
  python3 prof_ours.py SP B CFG      (PROF_SO=1: import the built extension read-only, e.g. when run as root)"""
import os, sys, importlib.machinery, importlib.util
D4 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # .../delta4
sys.path.insert(0, D4)
import torch
p_ours = True
import d4tc
if os.environ.get("PROF_SO") == "1":
    so = "/data/tmp/torch_ext/d4tc/d4tc_ext.so"
    l = importlib.machinery.ExtensionFileLoader("d4tc_ext", so)
    d4tc._ext = importlib.util.module_from_spec(importlib.util.spec_from_loader("d4tc_ext", l)); l.exec_module(d4tc._ext)
from bench_d4tc import layers
sp, B, cfg = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
MAT = {"gateup": "fused gate+up 24576x4096", "qkv": "fused qkv 6144x4096", "o": "o_proj 4096x4096", "down": "down_proj 4096x12288"}
mat = sys.argv[4 if p_ours else 3] if len(sys.argv) > (4 if p_ours else 3) else "gateup"
W = dict(layers(sp))[MAT[mat]]
M = d4tc.Delta4EFast2(W, pair=2)
x = torch.randn(B, W.shape[1], dtype=torch.bfloat16, device="cuda")
for i in range(3):
    if i == 2 and os.environ.get("PROF_RANGE") == "1":   # profile exactly one call (zero-fill, kernel, cast):
        torch.cuda.synchronize(); torch.cuda.profiler.start()   # use with `ncu --profile-from-start off`
    M.mm(x, cfg=cfg, ksplit=1)
torch.cuda.synchronize()
if os.environ.get("PROF_RANGE") == "1":
    torch.cuda.profiler.stop()
print("ran ours", sp, B, cfg)
