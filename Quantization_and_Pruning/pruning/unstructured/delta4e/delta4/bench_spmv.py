"""Correctness, effective density and SpMV runtime of DELTA4 vs cuBLAS (and cuSPARSE).

  python3 bench_spmv.py random   # random i.i.d. sparse matrices, paper shapes, 0-95% sparsity
  python3 bench_spmv.py qwen     # real Wanda-pruned Qwen3-8B weights (one decoder layer)

Like the paper, the L2 cache is flushed before every timed run, so the weights come from DRAM
as they do in real decoding.
"""
import json, os, sys, time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delta4 import VARIANTS, DenseTma, Delta4Matrix, expected_effd, ext

OUT = "/data/delta4/results"
SPARSITIES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
# Shapes from the paper's Figures 5, 7-10 (R x C, y = M x)
PAPER_SHAPES = [(4096, 4096), (4096, 11008), (11008, 4096), (12288, 12288)]
QWEN_MODELS = {s: f"/data/models/Qwen3-8B-wanda-{s}" for s in ("50", "60", "70")}
QWEN_LAYER = 17
QWEN_PROJ = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
             "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

_flush = None


def bench(fn, iters=200, warmup=20):
    """Median runtime in microseconds, L2 flushed before each run."""
    global _flush
    if _flush is None:
        _flush = torch.empty(512 * 2 ** 20, dtype=torch.uint8, device="cuda")
    for _ in range(warmup):
        fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t = []
    for _ in range(iters):
        _flush.zero_()
        s.record()
        fn()
        e.record()
        e.synchronize()
        t.append(s.elapsed_time(e) * 1000)
    t.sort()
    return t[len(t) // 2]


def check(M, W, x, variant):
    ref = (W.float() @ x.float())
    y = M.matvec(x, variant).float()
    return ((y - ref).norm() / ref.norm().clamp_min(1e-12)).item()


def cusparse_fn(W, x):
    """cuSPARSE SpMV through PyTorch, CSR with 32-bit indices (as in the paper's baselines)."""
    try:
        c = W.to_sparse_csr()
        Wc = torch.sparse_csr_tensor(c.crow_indices().int(), c.col_indices().int(), c.values(), W.shape)
        Wc @ x
        return lambda: Wc @ x
    except Exception as ex:  # bf16 CSR SpMV may not be supported
        print("  cuSPARSE unavailable:", type(ex).__name__, str(ex)[:80], flush=True)
        return None


def measure(W, label, extra):
    R, C = W.shape
    x = torch.randn(C, dtype=torch.bfloat16, device="cuda")
    M = Delta4Matrix(W)
    d = M.nnz / (R * C)
    x2 = x.view(1, C)
    t_linear = bench(lambda: F.linear(x2, W))
    t_mv = bench(lambda: torch.mv(W, x))
    t_dense = min(t_linear, t_mv)
    t_var, err = {}, {}
    for v in VARIANTS:
        err[v] = check(M, W, x, v)
        t_var[v] = bench(lambda: M.matvec(x, v))
    best = min(t_var, key=t_var.get)
    # decoupling ablations on the best TMA config: same pipeline, one thing changed
    tma = {v: t for v, t in t_var.items() if 10 <= v < 20}
    cfg = min(tma, key=tma.get) - 10
    D = DenseTma(W)
    yd = D.matvec(x, cfg).float()
    rd = W.float() @ x.float()
    err["dense_tma"] = ((yd - rd).norm() / rd.norm().clamp_min(1e-12)).item()
    t_dense_tma = bench(lambda: D.matvec(x, cfg))
    del D
    t_nodecode = bench(lambda: M.matvec(x, 30 + cfg))
    t_nogather = bench(lambda: M.matvec(x, 40 + cfg))
    cs = cusparse_fn(W, x) if extra.pop("cusparse", False) else None
    t_cs = bench(cs, iters=50, warmup=5) if cs else None
    dense_bw = R * C * 2 / t_dense / 1e3  # GB/s
    r = dict(label=label, R=R, C=C, sparsity=1 - d, effd=M.effd(),
             effd_expected=expected_effd(d) if d < 1 else None, pad_frac=M.pad_values / max(M.nnz, 1),
             rel_err_max=max(err.values()), us_linear=t_linear, us_mv=t_mv, us_cublas=t_dense,
             us_variants={VARIANTS[v]: t for v, t in t_var.items()}, us_paper=t_var[0],
             best_variant=VARIANTS[best], us_best=t_var[best],
             speedup_paper=t_dense / t_var[0], speedup_best=t_dense / t_var[best],
             speedup_ideal=1 / M.effd(), us_cusparse=t_cs,
             gbps_cublas=dense_bw, gbps_best=M.storage_bytes() / t_var[best] / 1e3,
             tma_cfg=VARIANTS[10 + cfg], us_tma=t_var[10 + cfg], us_dense_tma=t_dense_tma,
             us_nodecode=t_nodecode, us_nogather=t_nogather,
             # decomposition: total = format x implementation
             format_effect=1 / M.effd(),
             same_pipeline_speedup=t_dense_tma / t_var[10 + cfg],   # format effect, engineering held equal
             pipeline_vs_cublas=t_dense / t_dense_tma,               # >1: our dense pipeline beats cuBLAS
             decode_cost=t_var[10 + cfg] / t_nodecode - 1,           # extra time from index decode
             gather_cost=t_var[10 + cfg] / t_nogather - 1, **extra)  # extra time from x[col] gather
    r["bw_efficiency"] = r["gbps_best"] / dense_bw
    print(f"  {label:<26} {R:>6}x{C:<6} sp={r['sparsity']:.2f} effd={r['effd']:.3f}"
          f" (exp {r['effd_expected'] or 0:.3f}) err={r['rel_err_max']:.1e} cuBLAS={t_dense:7.1f}us"
          f" ({dense_bw:.0f}GB/s) paper-kernel x{r['speedup_paper']:.2f} best x{r['speedup_best']:.2f}"
          f" [{VARIANTS[best]}] ideal x{r['speedup_ideal']:.2f} bw-eff {r['bw_efficiency']:.2f}"
          + (f" cuSPARSE x{t_dense / t_cs:.2f}" if t_cs else ""), flush=True)
    print(f"      decoupled: format x{r['format_effect']:.2f} | same-pipeline x{r['same_pipeline_speedup']:.2f}"
          f" | our dense pipeline vs cuBLAS x{r['pipeline_vs_cublas']:.2f} | decode +{r['decode_cost'] * 100:.0f}%"
          f" gather +{r['gather_cost'] * 100:.0f}%", flush=True)
    del M
    torch.cuda.empty_cache()
    return r


def bandwidth_ceiling():
    """Peak achievable DRAM read bandwidth (GB/s) on this GPU / MIG slice, for a few sizes."""
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    res = {}
    for mb in (8, 32, 100, 400):
        buf = torch.ones(mb * 2 ** 20 // 2, dtype=torch.bfloat16, device="cuda")
        t = bench(lambda: ext().stream_read(buf, out))
        res[mb] = buf.numel() * 2 / t / 1e3
        del buf
    big = torch.randn(16384, 16384, dtype=torch.bfloat16, device="cuda")
    xv = torch.randn(16384, dtype=torch.bfloat16, device="cuda")
    res["cublas_gemv_16k"] = big.numel() * 2 / bench(lambda: torch.mv(big, xv)) / 1e3
    del big
    print("bandwidth ceiling GB/s (stream read by size MB, cuBLAS GEMV 16k^2):",
          {k: round(v) for k, v in res.items()}, flush=True)
    return res


def run_random():
    g = torch.Generator(device="cuda").manual_seed(0)
    res = []
    for R, C in PAPER_SHAPES:
        print(f"shape {R}x{C}", flush=True)
        for s in SPARSITIES:
            W = torch.randn(R, C, dtype=torch.bfloat16, device="cuda", generator=g)
            W[torch.rand(R, C, device="cuda", generator=g) < s] = 0
            res.append(measure(W, f"random", {"cusparse": R * C <= 4096 * 11008}))
            del W
    return res


def load_tensor(model_dir, name):
    from safetensors import safe_open
    index = f"{model_dir}/model.safetensors.index.json"
    file = json.load(open(index))["weight_map"][name] if os.path.exists(index) else "model.safetensors"
    with safe_open(f"{model_dir}/{file}", framework="pt", device="cuda") as f:
        return f.get_tensor(name)


def run_qwen():
    res = []
    for s, d in QWEN_MODELS.items():
        if not os.path.isdir(d):
            print("missing", d)
            continue
        print(f"Qwen3-8B wanda-{s}, layer {QWEN_LAYER}", flush=True)
        for p in QWEN_PROJ:
            W = load_tensor(d, f"model.layers.{QWEN_LAYER}.{p}.weight").to(torch.bfloat16)
            res.append(measure(W, f"wanda{s}.{p}", {"model": f"wanda-{s}", "proj": p}))
            del W
    return res


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "random"
    tag = f"_{sys.argv[2]}" if len(sys.argv) > 2 else ""  # e.g. rep1, for repeated runs
    t0 = time.time()
    ext()
    print(f"extension built/loaded in {time.time() - t0:.0f}s on {torch.cuda.get_device_name()}", flush=True)
    ceiling = bandwidth_ceiling()
    peak = max(v for k, v in ceiling.items() if k != "cublas_gemv_16k")
    res = run_random() if mode == "random" else run_qwen()
    for r in res:  # fraction of the hardware read ceiling each kernel reaches
        r["peak_gbps"] = peak
        r["eff_cublas"] = r["gbps_cublas"] / peak
        r["eff_delta4"] = r["gbps_best"] / peak
        r["eff_delta4_paper"] = (r["gbps_best"] * r["us_best"] / r["us_paper"]) / peak
        r["us_lower_bound"] = r["effd"] * r["R"] * r["C"] * 2 / peak / 1e3
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/spmv_{mode}{tag}.json", "w") as f:
        json.dump(dict(ceiling=ceiling, results=res), f, indent=1)
    print(f"saved {OUT}/spmv_{mode}{tag}.json ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
