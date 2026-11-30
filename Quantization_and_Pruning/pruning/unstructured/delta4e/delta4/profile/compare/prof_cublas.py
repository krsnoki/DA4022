"""ncu target: cuBLAS bf16 F.linear on Qwen3-8B layer-17 gate+up (3 launches; profile the 3rd). python3 prof_cublas.py SP B"""
import os, sys
D4 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, D4)
import torch, torch.nn.functional as F
p_ours = False
from bench_d4tc import layers
sp, B = sys.argv[1], int(sys.argv[2])
MAT = {"gateup": "fused gate+up 24576x4096", "qkv": "fused qkv 6144x4096", "o": "o_proj 4096x4096", "down": "down_proj 4096x12288"}
mat = sys.argv[4 if p_ours else 3] if len(sys.argv) > (4 if p_ours else 3) else "gateup"
W = dict(layers(sp))[MAT[mat]]
x = torch.randn(B, W.shape[1], dtype=torch.bfloat16, device="cuda")
for _ in range(3):
    F.linear(x, W)
torch.cuda.synchronize()
print("ran cublas", sp, B)
