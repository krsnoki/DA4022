"""ncu target (needs GPU performance-counter access): imports the built extension .so read-only (no writes to the build cache).
  python3 prof_cfg.py B CFG   (gate+up 50 %, 3 launches; profile with --launch-skip 2 --launch-count 1)"""
import os, sys, importlib.machinery, importlib.util
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # ~/project/delta4
import torch
import d4tc
SO = "/data/tmp/torch_ext/d4tc" + ("_all" if os.environ.get("D4TC_ALL") == "1" else "") + "/d4tc_ext.so"
l = importlib.machinery.ExtensionFileLoader("d4tc_ext", SO)
d4tc._ext = importlib.util.module_from_spec(importlib.util.spec_from_loader("d4tc_ext", l)); l.exec_module(d4tc._ext)
from bench_d4tc import layers
B, cfg = int(sys.argv[1]), int(sys.argv[2])
W = dict(layers("50"))["fused gate+up 24576x4096"]
M = d4tc.Delta4EBal(W) if (500000 <= cfg < 600000 or 700000 <= cfg < 800000) else d4tc.Delta4EFast2(W, pair=2)
x = torch.randn(B, W.shape[1], dtype=torch.bfloat16, device="cuda")
for _ in range(3):
    M.mm(x, cfg=cfg, ksplit=1)
torch.cuda.synchronize()
print("ran", B, cfg)
