"""Final same-session comparison, L2 flushed, batch 1 / 8 / 16 / 32 / 64, Qwen3-8B layer 17:
  ours       DELTA4-E v2 paired encoding, best `fast2p` config (incl. v5 dual-tile consumer), real Wanda weights
  cuBLAS     F.linear bf16 (dense compute on the same weights)
  SpInfer    bug-fixed (MAX2304), real Wanda weights, fp16 (spinfer_e/bench_spinfer_e), N >= 8
  SpInfer-E  SpInfer + our exponent codebook (same harness), N >= 8
  Flash-LLM  SpInfer's spmm_test_flush (random weights at the same sparsity), best split-K of 1/3/5/7, N >= 8
  ZipGEMM    lossless dense BF16 (ZipServ ASPLOS'26) on the *dense* layer-17 weights, best split-K of 1/2/4
             (baselines/zipserv/test_mm_real), with its own cuBLAS-TC reference
Batch sizes a library does not support start at its smallest supported size (SpInfer / Flash-LLM: N = 8).
  python3 final_compare.py            (prints parseable lines: SP name B method us)
"""
import os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F
from bench_spmv import bench
from bench_d4tc import layers
from d4tc import Delta4EFast2, ext
from e2e_tc import cands
from headtohead import theirs

SPE = "/home/user/project/spinfer_e/bench_spinfer_e"
ZIP = "/home/user/project/baselines/zipserv/test_mm_real"
KEY = {"fused qkv": "qkv", "o_proj": "o", "fused gate+up": "gateup", "down_proj": "down"}
BS = (1, 8, 16, 32, 64)
ext()
print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).multi_processor_count, "SMs", flush=True)


def out(sp, name, B, meth, us, extra=""):
    print(f"R {sp} {name} {B} {meth} {us:.1f} {extra}", flush=True)


# ZipGEMM on dense weights (sparsity-independent)
for k, (M, K) in {"qkv": (6144, 4096), "o": (4096, 4096), "gateup": (24576, 4096), "down": (4096, 12288)}.items():
    f = f"/data/tmp/mats/dense_{k}_{M}x{K}.bf16"
    for B in BS:
        best = None
        for sk in (1, 2, 4):
            try:
                o = subprocess.run([ZIP, str(M), str(K), str(B), str(sk), "--weights", f], capture_output=True, text=True,
                                   timeout=900, cwd="/data/tmp").stdout
            except subprocess.TimeoutExpired:
                continue
            m = re.search(r"RESULT .*zipgemm_us=([\d.]+) cublas_tc_us=([\d.]+) ratio=([\d.]+) err=(\S+)", o)
            if m and (best is None or float(m.group(1)) < best[0]):
                best = (float(m.group(1)), float(m.group(2)), m.group(3), m.group(4), sk)
        if best:
            out("dense", k, B, "zipgemm", best[0], f"sk={best[4]} ratio={best[2]} err={best[3]}")
            out("dense", k, B, "cublas_tc_zipharness", best[1])
        else:
            print(f"R dense {k} {B} zipgemm nan unsupported", flush=True)

for sp in ("50", "60"):
    for name, W in layers(sp):
        key = " ".join(name.split(" ")[:2]) if name.startswith("fused") else name.split(" ")[0]
        if key not in KEY:
            continue
        k = KEY[key]
        M, K = W.shape
        # SpInfer (fixed) + SpInfer-E on real weights, N >= 8
        f = f"/data/tmp/mats/w{sp}_{k}_{M}x{K}.fp16"
        o = subprocess.run([SPE, f, str(M), str(K), "8,16,32,64", "1,2,3,4,5,6,7"], capture_output=True, text=True,
                           timeout=3000, env=dict(os.environ, MAX2304="1")).stdout
        got = False
        for m in re.finditer(r"RESULT M=\d+ K=\d+ N=(\d+) cublas_us=([\d.]+) spinfer_us=([\d.]+)\(sk\d+\) spinferE_us=([\d.]+)", o):
            got = True
            out(sp, k, int(m.group(1)), "spinfer", float(m.group(3)))
            out(sp, k, int(m.group(1)), "spinferE", float(m.group(4)))
            out(sp, k, int(m.group(1)), "cublas_fp16", float(m.group(2)))
        if not got:
            print(f"R {sp} {k} 8 spinfer nan {(o.strip().splitlines() or ['no output'])[-1]}", flush=True)
        # Flash-LLM (random weights at this sparsity), N >= 8
        for B in BS[1:]:
            th = theirs(M, K, B, int(sp))
            if "FlashLLM_v1" in th:
                out(sp, k, B, "flashllm", th["FlashLLM_v1"][0])
        # ours + cuBLAS bf16
        MF = Delta4EFast2(W, pair=2)
        for B in BS:
            x = torch.randn(B, K, dtype=torch.bfloat16, device="cuda")
            out(sp, k, B, "cublas_bf16", bench(lambda: F.linear(x, W), iters=100, warmup=10))
            best = min((bench(lambda: MF.mm(x, cfg=c, ksplit=kk), iters=40, warmup=5), c) for c, kk in cands("fast2p", B))
            out(sp, k, B, "ours", bench(lambda: MF.mm(x, cfg=best[1], ksplit=1), iters=100, warmup=10), f"cfg={best[1]}")
        del MF, W
        torch.cuda.empty_cache()
print("DONE", flush=True)
