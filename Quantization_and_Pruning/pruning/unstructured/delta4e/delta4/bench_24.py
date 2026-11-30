"""Real 2:4 (NVIDIA sparse tensor cores via cuSPARSELt) vs DELTA4 vs dense cuBLAS, and a
counter-free latency analysis (ncu is not permitted on this cluster).

  python3 bench_24.py layers     # Qwen3-8B wanda-2of4 / wanda-50 layer 17, batch 1 / 8 / 16
  python3 bench_24.py overhead   # time vs size sweep, fit  t = t0 + bytes / BW  per kernel

The paper (Appendix F) did not run 2:4 at batch 1; it assumed a 1.6x speedup. Here it is measured.
"""
import json, os, sys, warnings

import torch
import torch.nn.functional as F
from torch.sparse import SparseSemiStructuredTensor, to_sparse_semi_structured

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import QWEN_LAYER, QWEN_PROJ, bench, load_tensor
from delta4 import Delta4Matrix, ext

warnings.filterwarnings("ignore", message=".*prototype stage.*")
SparseSemiStructuredTensor._FORCE_CUTLASS = False  # CUTLASS path is sm_8x only; cuSPARSELt works on sm_120
OUT = "/data/delta4/results"
M24 = "/data/models/Qwen3-8B-wanda-2of4"
M50 = "/data/models/Qwen3-8B-wanda-50"


def nbytes_24(Ws):
    """Bytes a cuSPARSELt 2:4 weight needs for inference (compressed values + metadata). The
    transposed copy PyTorch also keeps (packed_t, for backward) is not counted."""
    b = 0
    for name in ("packed", "meta"):
        t = getattr(Ws, name, None)
        if t is not None:
            b += t.numel() * t.element_size()
    return b


def ktime(fn, iters=50):
    """GPU kernel time only (us per call), from CUPTI kernel traces via torch.profiler: excludes
    host-side overhead such as cuSPARSELt plan setup. L2 flushed before each call; the flush
    kernel itself is excluded. Also returns the kernel names seen."""
    from torch.profiler import ProfilerActivity, profile
    import bench_spmv
    bench(fn, iters=3, warmup=3)  # allocates the flush buffer, warms up
    flush = bench_spmv._flush
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            flush.zero_()
            fn()
        torch.cuda.synchronize()
    tot, names = 0.0, set()
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA and "fill" not in e.name.lower() and "memset" not in e.name.lower():
            tot += e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
            names.add(e.name[:60])
    return tot / iters, sorted(names)


def time_layer(W24, W50, label):
    R, C = W24.shape
    res = dict(label=label, R=R, C=C)
    Ws = to_sparse_semi_structured(W24)
    res["bytes_dense"] = R * C * 2
    res["bytes_24"] = nbytes_24(Ws)
    M24d = Delta4Matrix(W24)   # DELTA4 on the 2:4-pruned weights
    M50d = Delta4Matrix(W50)   # DELTA4 on unstructured 50 % weights (same density)
    res["bytes_delta4"] = M50d.storage_bytes()
    for b in (1, 8, 16):
        x = torch.randn(b, C, dtype=torch.bfloat16, device="cuda")
        res[f"us_dense_b{b}"] = bench(lambda: F.linear(x, W24))
        res[f"us_24_b{b}"] = bench(lambda: F.linear(x, Ws))
        if b == 1:
            res["k_dense_b1"], nd = ktime(lambda: F.linear(x, W24))
            res["k_24_b1"], n24 = ktime(lambda: F.linear(x, Ws))
            res["kernels_dense"], res["kernels_24"] = nd, n24
            ref = F.linear(x, W24).float()
            res["err_24"] = ((F.linear(x, Ws).float() - ref).norm() / ref.norm()).item()
            xv = x[0]
            res["us_dense_mv"] = bench(lambda: torch.mv(W24, xv))
            res["us_delta4_on24"] = bench(lambda: M24d @ xv)
            res["us_delta4_unstr50"] = bench(lambda: M50d @ xv)
            res["k_delta4_unstr50"], _ = ktime(lambda: M50d @ xv)
        if b == 16:
            res["k_dense_b16"], _ = ktime(lambda: F.linear(x, W24))
            res["k_24_b16"], _ = ktime(lambda: F.linear(x, Ws))
        if b > 1:  # DELTA4 is a GEMV kernel: batch b = b launches
            xs = [x[i] for i in range(b)]
            res[f"us_delta4_b{b}"] = bench(lambda: [M50d @ xi for xi in xs])
    d1 = min(res["us_dense_b1"], res["us_dense_mv"])
    print(f"  {label:<20} {R:>6}x{C:<6} batch1: dense {d1:6.1f}us | 2:4 cuSPARSELt {res['us_24_b1']:6.1f}us"
          f" (x{d1 / res['us_24_b1']:.2f}) | DELTA4 unstr-50% {res['us_delta4_unstr50']:6.1f}us (x{d1 / res['us_delta4_unstr50']:.2f})"
          f" | bytes 2:4 {res['bytes_24'] / res['bytes_dense']:.3f} D4 {res['bytes_delta4'] / res['bytes_dense']:.3f}"
          f" || batch16: dense {res['us_dense_b16']:.1f} 2:4 {res['us_24_b16']:.1f} (x{res['us_dense_b16'] / res['us_24_b16']:.2f})"
          f" D4 {res['us_delta4_b16']:.1f} (x{res['us_dense_b16'] / res['us_delta4_b16']:.2f})", flush=True)
    print(f"      GPU kernel time only, batch1: dense {res['k_dense_b1']:6.1f}us | 2:4 {res['k_24_b1']:6.1f}us"
          f" (x{res['k_dense_b1'] / res['k_24_b1']:.2f}) | DELTA4 {res['k_delta4_unstr50']:6.1f}us"
          f" (x{res['k_dense_b1'] / res['k_delta4_unstr50']:.2f}) || batch16: dense {res['k_dense_b16']:.1f}"
          f" 2:4 {res['k_24_b16']:.1f} (x{res['k_dense_b16'] / res['k_24_b16']:.2f}); 2:4 kernels: {res['kernels_24']}", flush=True)
    return res


def run_layers():
    res = []
    for p in QWEN_PROJ:
        n = f"model.layers.{QWEN_LAYER}.{p}.weight"
        res.append(time_layer(load_tensor(M24, n).bfloat16(), load_tensor(M50, n).bfloat16(), p))
    # fused shapes as used end to end (q/k/v -> 6144x4096, gate/up -> 24576x4096)
    for name, parts in (("fused qkv", QWEN_PROJ[:3]), ("fused gate+up", QWEN_PROJ[4:6])):
        W24 = torch.cat([load_tensor(M24, f"model.layers.{QWEN_LAYER}.{p}.weight") for p in parts]).bfloat16()
        W50 = torch.cat([load_tensor(M50, f"model.layers.{QWEN_LAYER}.{p}.weight") for p in parts]).bfloat16()
        res.append(time_layer(W24, W50, name))
    return res


def fit(points):
    """Least squares t = t0 + bytes / bw; returns (t0 us, bw GB/s)."""
    n = len(points)
    xs = [b for b, _ in points]
    ys = [t for _, t in points]
    mx, my = sum(xs) / n, sum(ys) / n
    k = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - k * mx, 1 / k / 1e3


def run_overhead():
    """C = 4096, 50 % unstructured / 2:4, rows from 256 to 32768."""
    C = 4096
    g = torch.Generator(device="cuda").manual_seed(0)
    pts = {k: [] for k in ("cuBLAS dense", "DELTA4 v0 (paper)", "DELTA4 v1 (stream)", "DELTA4 tma", "2:4 cuSPARSELt")}
    rows = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    for R in rows:
        W = torch.randn(R, C, dtype=torch.bfloat16, device="cuda", generator=g)
        W24 = (W.view(R, -1, 4) * torch.tensor([1, 0, 1, 0], device="cuda", dtype=torch.bfloat16)).view(R, C)
        W[torch.rand(R, C, device="cuda", generator=g) < 0.5] = 0
        M = Delta4Matrix(W)
        Ws = to_sparse_semi_structured(W24)
        x = torch.randn(C, dtype=torch.bfloat16, device="cuda")
        x2 = x.view(1, C)
        bd, b4, b24 = R * C * 2, M.storage_bytes(), nbytes_24(Ws)
        pts["cuBLAS dense"].append((bd, min(bench(lambda: F.linear(x2, W)), bench(lambda: torch.mv(W, x)))))
        pts["DELTA4 v0 (paper)"].append((b4, bench(lambda: M.matvec(x, 0))))
        pts["DELTA4 v1 (stream)"].append((b4, bench(lambda: M.matvec(x, 1))))
        pts["DELTA4 tma"].append((b4, min(bench(lambda: M.matvec(x, v)) for v in (10, 13))))
        pts["2:4 cuSPARSELt"].append((b24, bench(lambda: F.linear(x2, Ws))))
        pts.setdefault("2:4 cuSPARSELt (kernel only)", []).append((b24, ktime(lambda: F.linear(x2, Ws))[0]))
        pts.setdefault("cuBLAS dense (kernel only)", []).append((bd, ktime(lambda: F.linear(x2, W))[0]))
        pts.setdefault("DELTA4 v0 (kernel only)", []).append((b4, ktime(lambda: M.matvec(x, 0))[0]))
        print(f"  R={R:>6}: " + " | ".join(f"{k} {v[-1][1]:7.1f}us" for k, v in pts.items()), flush=True)
        del W, W24, M, Ws
        torch.cuda.empty_cache()
    res = {}
    for k, v in pts.items():
        t0, bw = fit(v[2:])  # fit on the larger sizes, where t grows linearly with bytes
        res[k] = dict(points=v, t0_us=t0, bw_gbps=bw)
        print(f"  fit {k:<20} fixed overhead t0 = {t0:5.1f} us, streaming bandwidth = {bw:5.0f} GB/s", flush=True)
    res["rows"] = rows
    return res


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "layers"
    ext()
    print(f"{mode} on {torch.cuda.get_device_name()}, cuSPARSELt {torch.backends.cusparselt.version()}", flush=True)
    res = run_layers() if mode == "layers" else run_overhead()
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/bench24_{mode}.json", "w") as f:
        json.dump(res, f, indent=1)
    print("saved", f"{OUT}/bench24_{mode}.json", flush=True)


if __name__ == "__main__":
    main()
