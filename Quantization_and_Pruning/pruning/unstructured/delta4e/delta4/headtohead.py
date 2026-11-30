"""Head-to-head: SpInfer (EuroSys'25) and Flash-LLM (VLDB'24) vs tiled DELTA4 / DELTA4-E, same GPU,
same shapes, same timing method as SpInfer's own harness (1000 back-to-back launches, warm L2, mean).
Every kernel's speedup is over the cuBLAS tensor-core GEMM measured in the same process.

FLUSHED mode (default): L2 flushed before every timed call, median (their harness patched copy
spmm_test_flush.cu; ours via bench_spmv.bench). WARM mode (--warm): their original harness method.

SpInfer / Flash-LLM: their spmm_test binary (fp16, random weights at the given sparsity), split-K
swept {1, 3, 5, 7}, best kept per kernel. Ours: real Wanda Qwen3-8B layer-17 weights (bf16).

  python3 headtohead.py
"""
import json, os, re, subprocess, sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import QWEN_LAYER, bench, load_tensor
from d4tc import Delta4ETiled, Delta4Tiled, ext
from e2e_tc import cands

SPI = "/data/baselines/SpInfer"
OUT = "/data/delta4/results"
SHAPES = [("fused qkv", 6144, 4096, ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
          ("o_proj", 4096, 4096, ["self_attn.o_proj"]),
          ("fused gate+up", 24576, 4096, ["mlp.gate_proj", "mlp.up_proj"]),
          ("down_proj", 4096, 12288, ["mlp.down_proj"])]
NS = [8, 16, 32, 64]
SPS = [50, 60]


WARM = "--warm" in sys.argv
BIN = "spmm_test" if WARM else "spmm_test_flush"


def timeit(fn, iters=1000, warm=20):
    if not WARM:
        return bench(fn, iters=min(iters, 200), warmup=10)
    for _ in range(warm):
        fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) / iters * 1000  # us


def theirs(M, K, N, sp):
    env = dict(os.environ, LD_LIBRARY_PATH=f"{SPI}/build:" + os.environ.get("LD_LIBRARY_PATH", ""))
    best = {}
    for sk in (1, 3, 5, 7):
        try:
            out = subprocess.run([f"{SPI}/kernel_benchmark/{BIN}", str(M), str(K), str(N), str(sp), str(sk)],
                                 capture_output=True, text=True, timeout=900, env=env).stdout
        except subprocess.TimeoutExpired:
            continue
        for name in ("FlashLLM_v1", "SpInfer", "CuBlas_TC"):
            m = re.search(rf"{name}\s.*?Time/ms:\s*([\d.]+).*?TotalError:\s*([\d.naninf]+)", out)
            if m:
                t = float(m.group(1)) * 1000
                if name not in best or t < best[name][0]:
                    best[name] = (t, sk, m.group(2))
    return best


def main():
    ext()
    res = []
    print(torch.cuda.get_device_name(), flush=True)
    for sp in SPS:
        d = f"/data/models/Qwen3-8B-wanda-{sp}"
        for name, M, K, parts in SHAPES:
            W = torch.cat([load_tensor(d, f"model.layers.{QWEN_LAYER}.{p}.weight") for p in parts]).bfloat16()
            assert W.shape == (M, K)
            mats = {"d4": Delta4Tiled(W), "d4e": Delta4ETiled(W)}
            for N in NS:
                x = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
                t_cublas = timeit(lambda: F.linear(x, W))
                ours = {}
                for fmt, M_ in mats.items():
                    bt = None
                    for c, k in cands(fmt, N):
                        try:
                            t = timeit(lambda: M_.mm(x, cfg=c, ksplit=k), iters=50)
                        except RuntimeError:
                            continue
                        if bt is None or t < bt[0]:
                            bt = (t, c, k)
                    t = timeit(lambda: M_.mm(x, cfg=bt[1], ksplit=bt[2]))
                    ours[fmt] = t
                th = theirs(M, K, N, sp)
                r = dict(sp=sp, layer=name, M=M, K=K, N=N, our_cublas_us=t_cublas, d4_us=ours["d4"], d4e_us=ours["d4e"],
                         their_cublas_us=th.get("CuBlas_TC", (None,))[0], flashllm_us=th.get("FlashLLM_v1", (None,))[0],
                         spinfer_us=th.get("SpInfer", (None,))[0], their_raw=th)
                res.append(r)
                sx = lambda a, b: f"x{a / b:4.2f}" if a and b else "  -  "
                print(f"{sp}% {name:<14} N={N:>2} | ours: cuBLAS {t_cublas:7.1f}us  DELTA4 {sx(t_cublas, ours['d4'])}"
                      f"  DELTA4-E {sx(t_cublas, ours['d4e'])} | theirs: cuBLAS {r['their_cublas_us'] or 0:7.1f}us"
                      f"  Flash-LLM {sx(r['their_cublas_us'], r['flashllm_us'])}  SpInfer {sx(r['their_cublas_us'], r['spinfer_us'])}"
                      f" | abs us: D4E {ours['d4e']:.1f} SpInfer {r['spinfer_us'] or 0:.1f} FlashLLM {r['flashllm_us'] or 0:.1f}", flush=True)
            del mats, W
            torch.cuda.empty_cache()
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/headtohead{'_warm' if WARM else '_flushed'}.json", "w"), indent=1)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
