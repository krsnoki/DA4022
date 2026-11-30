"""GPU-only time per call for ours (DELTA4-E, best fast2p config) and cuBLAS bf16 (F.linear), all four Qwen3-8B
layer-17 matrices, Wanda 50 / 60 %, batch 1 / 8 / 16 / 32 / 64. Each call sits in an NVTX range `lib|sp|matrix|B`;
the L2 flush (memset) runs outside the range. Run under nsys and read the per-range kernel sums:
  nsys profile --trace=cuda,nvtx -o out/percall_py python3 percall_py.py
  nsys stats -r nvtx_kern_sum --format csv -o out/percall_py out/percall_py.nsys-rep"""
import os, re, sys
D4 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, D4)
import torch, torch.nn.functional as F
from d4tc import Delta4EFast2, ext
from bench_d4tc import layers
KEY = {"fused qkv": "qkv", "o_proj": "o", "fused gate+up": "gateup", "down_proj": "down"}
CALLS = int(os.environ.get("CALLS", "60"))
# best config per (sp, matrix, B) from the final same-session comparison
best = {}
for line in open(os.path.join(D4, "logs/2_tensorcore/final_compare.log")):
    m = re.match(r"R (\d+) (\w+) (\d+) ours [\d.]+ cfg=(\d+)", line)
    if m:
        best[(m.group(1), m.group(2), int(m.group(3)))] = int(m.group(4))
ext()
flush = torch.empty(512 * 2 ** 20, dtype=torch.uint8, device="cuda")
rng = torch.cuda.nvtx.range_push, torch.cuda.nvtx.range_pop
for sp in ("50", "60"):
    for name, W in layers(sp):
        key = " ".join(name.split(" ")[:2]) if name.startswith("fused") else name.split(" ")[0]
        if key not in KEY:
            continue
        k = KEY[key]
        M = Delta4EFast2(W, pair=2)
        for B in (1, 8, 16, 32, 64):
            x = torch.randn(B, W.shape[1], dtype=torch.bfloat16, device="cuda")
            cfg = best[(sp, k, B)]
            for lib, fn in (("ours", lambda: M.mm(x, cfg=cfg, ksplit=1)), ("cublas", lambda: F.linear(x, W))):
                for _ in range(5):
                    fn()
                for _ in range(CALLS):
                    flush.zero_()
                    rng[0](f"{lib}|{sp}|{k}|{B}"); fn(); rng[1]()
                torch.cuda.synchronize()
            print(f"done {sp} {k} B={B} cfg={cfg}", flush=True)
        del M, W
        torch.cuda.empty_cache()
