"""Same-session, L2-flushed head-to-head on Gemma 4 31B shapes (as delta4/headtohead2.py + headtohead4.py):
  ours        DELTA4-E v2 (Delta4EFast2 pair=2), best e2e_tc.cands("fast2p", N) config, real Wanda matrices, bf16
  SpInfer     bug-fixed (MAX2304=1), real matrices exported as fp16, spinfer_e/bench_spinfer_e, best split-K 1..7
  SpInfer-E   SpInfer + our exponent codec, same binary (only if the fp16 exponent span is < 16)
  Flash-LLM   SpInfer's spmm_test_flush (random weights at the same sparsity), best split-K of 1/3/5/7
  cuBLAS      bf16 F.linear (ours) and fp16 cublasGemmEx (their harnesses)

  python3 h2h_g4.py [50 60]   -> results/h2h_<sp>.json
"""
import json, os, re, subprocess, sys

import torch
import torch.nn.functional as F

from g4 import DEV, RESULTS, text_config
from kernels_g4 import matrices
from bench_spmv import bench
from d4tc import Delta4EFast2, ext
from e2e_tc import cands
from headtohead import theirs

SPE = "/home/user/project/spinfer_e/bench_spinfer_e"
MATS = "/data/tmp/mats_gemma4"
NS = (8, 16, 32, 64)


def export(W, f):
    H = W.half()
    exact = bool((H.bfloat16() == W).all())
    hb = H.view(torch.int16).to(torch.int32) & 0xFFFF
    nz = H != 0
    info = dict(bf16_to_fp16_exact=exact, fp16_subnormal=int(((hb & 0x7C00) == 0)[nz].sum()),
                lost_to_zero=int(((W != 0) & (H == 0)).sum()), fp16_exps=int(torch.unique(((hb >> 10) & 31)[nz]).numel()))
    H.contiguous().cpu().numpy().tofile(f)
    return info


@torch.no_grad()
def main():
    ext()
    cfg = text_config()
    os.makedirs(MATS, exist_ok=True)
    print(torch.cuda.get_device_name(), flush=True)
    for sp in sys.argv[1:] or ["50", "60"]:
        out = []
        for name, W in matrices(sp, cfg):
            M_, K = W.shape
            f = f"{MATS}/w{sp}_{name.split()[0]}_{name.split()[1]}_{M_}x{K}.fp16"
            info = export(W, f)
            r = subprocess.run([SPE, f, str(M_), str(K), ",".join(map(str, NS)), "1,2,3,4,5,6,7"], capture_output=True,
                               text=True, timeout=3000, env=dict(os.environ, MAX2304="1")).stdout
            head = next((l for l in r.splitlines() if l.startswith("M=") or l.startswith("SKIP")), "no output")
            spi = {}
            for m in re.finditer(r"RESULT M=\d+ K=\d+ N=(\d+) cublas_us=([\d.]+) spinfer_us=([\d.]+)\(sk\d+\) spinferE_us=([\d.]+|nan|inf)[^\n]*", r):
                spi[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)), m.group(0))
            MF = Delta4EFast2(W, pair=2)
            print(f"== {sp}% {name}: export {info} | SpInfer harness: {head}", flush=True)
            rec = dict(name=name, shape=[M_, K], export=info, spinfer_head=head, t={})
            for N in NS:
                th = theirs(M_, K, N, int(sp))
                x = torch.randn(N, K, dtype=torch.bfloat16, device=DEV)
                tc = bench(lambda: F.linear(x, W), iters=100, warmup=10)
                best = None
                for c, k in cands("fast2p", N):
                    try:
                        t = bench(lambda: MF.mm(x, cfg=c, ksplit=k), iters=40, warmup=5)
                    except RuntimeError:
                        continue
                    if best is None or t < best[0]:
                        best = (t, c)
                t = bench(lambda: MF.mm(x, cfg=best[1], ksplit=1), iters=100, warmup=10)
                fl = th.get("FlashLLM_v1", (float("nan"),))[0]
                sr = th.get("SpInfer", (float("nan"),))[0]
                cf = th.get("CuBlas_TC", (float("nan"),))[0]
                cf2, ts, te, line = spi.get(N, (float("nan"),) * 3 + ("",))
                rec["t"][N] = dict(ours=t, cfg=best[1], cublas_bf16=tc, cublas_fp16=cf, spinfer=ts, spinfer_e=te,
                                   cublas_fp16_spe=cf2, flashllm_rand=fl, spinfer_rand=sr, spe_line=line)
                print(f"  N={N:>2}: ours {t:6.1f} [{best[1]}] | SpInfer {ts:6.1f} | SpInfer-E {te:6.1f} | Flash-LLM {fl:6.1f}"
                      f" | SpInfer(rand) {sr:6.1f} | cuBLAS bf16 {tc:6.1f} fp16 {cf:6.1f}"
                      f" || ours vs SpInfer x{ts / t:.2f}, SpInfer-E x{te / t:.2f}, Flash-LLM x{fl / t:.2f}, cuBLAS x{tc / t:.2f}",
                      flush=True)
            out.append(rec)
            del MF, W
            torch.cuda.empty_cache()
        json.dump(out, open(f"{RESULTS}/h2h_{sp}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
