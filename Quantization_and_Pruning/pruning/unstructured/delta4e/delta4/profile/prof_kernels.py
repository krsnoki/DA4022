"""Profile / time DELTA4-E v2 kernels on a full (non-MIG) RTX PRO 6000 card.

ncu needs GPU performance-counter access (often admin-only). With PROF_SO=1 it imports the already-compiled
extension (.so) from the shared build cache read-only, so no root-owned file is written there and nothing is
rebuilt. Without it (normal user runs) it uses d4tc.ext() as usual.

  python3 prof_kernels.py ncu B CFG   # 3 launches of one kernel (profile the 3rd: --launch-skip 2 --launch-count 1)
  python3 prof_kernels.py time   # flushed timing vs cuBLAS on this card, B = 1..64, all layer-17 shapes
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))           # ~/project/delta4
import torch, torch.nn.functional as F
import d4tc

SO = "/data/tmp/torch_ext/d4tc/d4tc_ext.so"


def ext_private():
    if os.environ.get("PROF_SO") != "1":
        return ORIG_EXT()
    if d4tc._ext is None:
        import importlib.machinery, importlib.util
        loader = importlib.machinery.ExtensionFileLoader("d4tc_ext", SO)
        spec = importlib.util.spec_from_loader("d4tc_ext", loader)
        d4tc._ext = importlib.util.module_from_spec(spec)
        loader.exec_module(d4tc._ext)
    return d4tc._ext


ORIG_EXT = d4tc.ext
d4tc.ext = ext_private
from bench_spmv import bench          # noqa: E402
from bench_d4tc import layers         # noqa: E402
from e2e_tc import cands              # noqa: E402

mode = sys.argv[1] if len(sys.argv) > 1 else "ncu"
ext_private()
print(torch.cuda.get_device_name(), "SMs", torch.cuda.get_device_properties(0).multi_processor_count, flush=True)

if mode == "ncu":
    B, cfg = int(sys.argv[2]), int(sys.argv[3])
    W = dict(layers("50"))["fused gate+up 24576x4096"]       # gate+up, Wanda 50 %
    M = d4tc.Delta4EFast2(W, pair=2)
    x = torch.randn(B, W.shape[1], dtype=torch.bfloat16, device="cuda")
    for _ in range(3):
        M.mm(x, cfg=cfg, ksplit=1)
    torch.cuda.synchronize()
    print(f"ran B={B} cfg={cfg}", flush=True)
else:
    for sp in ("50", "60"):
        for name, W in layers(sp):
            if not any(k in name for k in ("qkv", "o_proj", "gate", "down")):
                continue
            M = d4tc.Delta4EFast2(W, pair=2)
            K = W.shape[1]
            for B in (1, 8, 16, 32, 64):
                x = torch.randn(B, K, dtype=torch.bfloat16, device="cuda")
                tc = bench(lambda: F.linear(x, W), iters=100, warmup=10)
                best = None
                for c, k in cands("fast2p", B):
                    try:
                        t = bench(lambda: M.mm(x, cfg=c, ksplit=k), iters=40, warmup=5)
                    except RuntimeError:
                        continue
                    if best is None or t < best[0]:
                        best = (t, c)
                t = bench(lambda: M.mm(x, cfg=best[1], ksplit=1), iters=100, warmup=10)
                print(f"{sp}% {name:<26} B={B:>2}: ours {t:6.1f} us [{best[1]}]  cuBLAS {tc:6.1f} us  x{tc / t:.2f}", flush=True)
            del M, W
            torch.cuda.empty_cache()
