"""Final same-session comparison on the full bare-metal card, L2 flushed, B = 1 / 8 / 16 / 32 / 64, Gemma 4 31B
layer 28 (sliding: qkv, o, gateup, down) and layer 29 (full attention: qk, o) — the Gemma counterpart of
delta4/final_compare.py (same methods, same harnesses, imported, not copied):
  ours       DELTA4-E v2 paired encoding, best e2e_tc.cands("fast2p", B) (incl. v5 63xxxx), real Wanda weights
  cuBLAS     F.linear bf16 on the same weights
  SpInfer    bug-fixed (MAX2304), real Wanda weights in fp16 (spinfer_e/bench_spinfer_e), N >= 8
  SpInfer-E  SpInfer + our exponent codebook (same binary), N >= 8
  Flash-LLM  SpInfer's spmm_test_flush via delta4/headtohead.theirs (random weights, same sparsity), N >= 8
  ZipGEMM    lossless dense BF16 (ZipServ ASPLOS'26) on the DENSE layer weights (export_dense_g4.py),
             baselines/zipserv/test_mm_real --weights, best split-K of 1/2/4, with its own cuBLAS-TC reference
  python3 final_compare_g4.py   (parseable lines: R <sp|dense> <L28_qkv ...> <B> <method> <us> [extra])
"""
import os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch, torch.nn.functional as F
from g4 import text_config
from kernels_g4 import matrices
from h2h_g4 import MATS, export
from export_dense_g4 import dense_path
from bench_spmv import bench
from d4tc import Delta4EFast2, ext
from e2e_tc import cands
from headtohead import theirs

SPE = "/home/user/project/spinfer_e/bench_spinfer_e"
ZIP = "/home/user/project/baselines/zipserv/test_mm_real"
BS = (1, 8, 16, 32, 64)
SHAPES = {"L28_qkv": (16384, 5376), "L28_o": (5376, 8192), "L28_gateup": (43008, 5376), "L28_down": (5376, 21504),
          "L29_qk": (18432, 5376), "L29_o": (5376, 16384)}
ext()
print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).multi_processor_count, "SMs", flush=True)


def out(sp, name, B, meth, us, extra=""):
    print(f"R {sp} {name} {B} {meth} {us:.1f} {extra}", flush=True)


# ZipGEMM on the dense weights (sparsity-independent)
for k, (M, K) in SHAPES.items():
    li, g = k.split("_")
    f = dense_path(li[1:], g, M, K)
    for B in BS:
        best, last = None, ""
        for sk in (1, 2, 4):
            try:
                o = subprocess.run([ZIP, str(M), str(K), str(B), str(sk), "--weights", f], capture_output=True,
                                   text=True, timeout=900, cwd="/data/tmp").stdout
            except subprocess.TimeoutExpired:
                continue
            last = (o.strip().splitlines() or ["no output"])[-1]
            m = re.search(r"RESULT .*zipgemm_us=([\d.]+) cublas_tc_us=([\d.]+) ratio=([\d.]+) err=(\S+)", o)
            if m and (best is None or float(m.group(1)) < best[0]):
                best = (float(m.group(1)), float(m.group(2)), m.group(3), m.group(4), sk)
        if best:
            out("dense", k, B, "zipgemm", best[0], f"sk={best[4]} ratio={best[2]} err={best[3]}")
            out("dense", k, B, "cublas_tc_zipharness", best[1])
        else:
            print(f"R dense {k} {B} zipgemm nan unsupported: {last}", flush=True)

cfg = text_config()
for sp in ("50", "60"):
    for name, W in matrices(sp, cfg):
        li, g, shp = name.split()
        k = f"{li}_{g}"
        M, K = W.shape
        assert (M, K) == SHAPES[k], name
        # SpInfer (fixed) + SpInfer-E on real weights in fp16, N >= 8
        f = f"{MATS}/w{sp}_{li}_{g}_{M}x{K}.fp16"
        info = export(W, f)
        o = subprocess.run([SPE, f, str(M), str(K), "8,16,32,64", "1,2,3,4,5,6,7"], capture_output=True, text=True,
                           timeout=3000, env=dict(os.environ, MAX2304="1")).stdout
        head = next((l for l in o.splitlines() if l.startswith("M=") or l.startswith("SKIP")), "no output")
        print(f"I {sp} {k} export={info} spinfer_head={head}", flush=True)
        got = False
        for m in re.finditer(r"RESULT M=\d+ K=\d+ N=(\d+) cublas_us=([\d.]+) spinfer_us=([\d.]+)\(sk\d+\) spinferE_us=([\d.]+|nan|inf)", o):
            got = True
            out(sp, k, int(m.group(1)), "spinfer", float(m.group(3)))
            if m.group(4) not in ("nan", "inf"):
                out(sp, k, int(m.group(1)), "spinferE", float(m.group(4)))
            out(sp, k, int(m.group(1)), "cublas_fp16", float(m.group(2)))
        if not got:
            print(f"R {sp} {k} 8 spinfer nan cannot run: {(o.strip().splitlines() or ['no output'])[-1]}", flush=True)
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
            best = None
            for c, kk in cands("fast2p", B):
                try:
                    t = bench(lambda: MF.mm(x, cfg=c, ksplit=kk), iters=40, warmup=5)
                except RuntimeError:
                    continue
                if best is None or t < best[0]:
                    best = (t, c)
            out(sp, k, B, "ours", bench(lambda: MF.mm(x, cfg=best[1], ksplit=1), iters=100, warmup=10), f"cfg={best[1]}")
        del MF, W
        torch.cuda.empty_cache()
print("DONE", flush=True)
