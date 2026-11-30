"""Raw FLOP/s, bytes moved, GB/s and arithmetic intensity (FLOP/byte) for every experiment,
computed from the saved result JSONs. Writes FLOPS.md.

FLOP conventions (one multiply-add = 2 FLOPs):
  dense-equivalent  2*R*C*b        work a dense GEMV/GEMM does (what users usually quote)
  useful            2*nnz*b        multiply-adds on nonzero weights only
  executed (DELTA4) 2*(nnz+pad)*b  includes the explicit padding zeros DELTA4 multiplies
Bytes moved = stored weight bytes (format-specific, incl. indices / deltas / row pointers /
metadata) + x (2*C*b) + y (2*R*b). Times are medians with the L2 flushed, so every weight byte
comes from DRAM; for repeated runs the mean of the medians is used.

  python3 flops_report.py > ~/project/docs/1_delta4_batch1/FLOPS.md
"""
import glob, json, os, statistics as st

D = "/data/delta4/results"
info = json.load(open(f"{D}/gpu_info.json"))
CLOCK_GHZ = float(info["nvidia_smi"].split(",")[1].split()[0]) / 1000
SMS = info["sms"]
PEAK_FP32 = SMS * 128 * 2 * CLOCK_GHZ * 1e9          # CUDA-core FP32 FMA peak
SPMV = json.load(open(f"{D}/spmv_random.json"))
PEAK_BW = max(v for k, v in SPMV["ceiling"].items() if k.isdigit()) * 1e9
BALANCE = PEAK_FP32 / PEAK_BW


def avg_runs(mode):
    """Mean over the original run and repeats, per matrix, of every numeric field."""
    files = sorted(glob.glob(f"{D}/spmv_{mode}.json") + glob.glob(f"{D}/spmv_{mode}_rep*.json"))
    rows = {}
    for f in files:
        for r in json.load(open(f))["results"]:
            key = (r.get("model", "random"), r.get("proj", ""), r["R"], r["C"], round(r["sparsity"], 3))
            rows.setdefault(key, []).append(r)
    out = []
    for key, rs in rows.items():
        m = dict(rs[0])
        for k, v in rs[0].items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                vals = [r[k] for r in rs if r.get(k) is not None]
                m[k] = st.mean(vals) if vals else None
        m["nruns"] = len(rs)
        out.append(m)
    return out, len(files)


def gemv_bytes(R, C, b=1):
    return 2 * C * b + 2 * R * b


def nnz_pad(r):
    """nnz and stored (padded) element count of a DELTA4 matrix from the saved fields."""
    R, C = r["R"], r["C"]
    nnz = round((1 - r["sparsity"]) * R * C)
    stored = (r["effd"] * R * C * 2 - 4 * (R + 1)) / 2.5
    return nnz, max(stored, nnz)


def fmt(x, nd=1):
    return "–" if x is None else f"{x:,.{nd}f}"


def kernel_row(name, us, wbytes, R, C, nnz, executed=None, b=1):
    """One row: time, bytes, GB/s, FLOP/s (dense-eq / useful / executed), FLOP/B, % of peaks."""
    t = us * 1e-6
    by = wbytes + gemv_bytes(R, C, b)
    fd, fu = 2 * R * C * b, 2 * nnz * b
    fe = 2 * executed * b if executed else fu
    return (f"| {name} | {fmt(us)} | {fmt(by / 1e6, 2)} | {fmt(by / t / 1e9, 0)} | {fmt(fd / t / 1e9, 0)} | "
            f"{fmt(fu / t / 1e9, 0)} | {fmt(fe / t / 1e9, 0)} | {fu / by:.3f} | {fd / by:.3f} | "
            f"{by / t / PEAK_BW * 100:.0f} % | {fe / t / PEAK_FP32 * 100:.2f} % |")


HDR = ("| kernel | time µs | bytes MB | GB/s | dense-eq GFLOP/s | useful GFLOP/s | executed GFLOP/s | "
       "useful FLOP/B | dense-eq FLOP/B | % peak BW | % peak FP32 |\n"
       "|---|---|---|---|---|---|---|---|---|---|---|")


def spmv_block(r, label):
    R, C = r["R"], r["C"]
    nnz, stored = nnz_pad(r)
    d4bytes = r["effd"] * R * C * 2
    lines = [f"**{label}**: {R}×{C}, sparsity {r['sparsity'] * 100:.0f} %, nnz {nnz / 1e6:.2f} M, "
             f"DELTA4 stored elements {stored / 1e6:.2f} M (padding {max(stored - nnz, 0) / max(nnz, 1) * 100:.3f} %), "
             f"runs averaged: {r['nruns']}", "", HDR]
    lines.append(kernel_row("cuBLAS dense (best of linear / mv)", r["us_cublas"], 2 * R * C, R, C, R * C))
    lines.append(kernel_row("DELTA4 v0 (paper-faithful)", r["us_paper"], d4bytes, R, C, nnz, stored))
    lines.append(kernel_row(f"DELTA4 best ({r['best_variant']})", r["us_best"], d4bytes, R, C, nnz, stored))
    lines.append(kernel_row(f"DELTA4 TMA ({r['tma_cfg']})", r["us_tma"], d4bytes, R, C, nnz, stored))
    lines.append(kernel_row("ablation: our dense GEMV, same pipeline", r["us_dense_tma"], 2 * R * C, R, C, R * C))
    lines.append(kernel_row("ablation: DELTA4 no index decode", r["us_nodecode"], d4bytes, R, C, nnz, stored))
    lines.append(kernel_row("ablation: DELTA4 no x gather", r["us_nogather"], d4bytes, R, C, nnz, stored))
    if r.get("us_cusparse"):
        lines.append(kernel_row("cuSPARSE CSR32", r["us_cusparse"], nnz * 6 + 4 * (R + 1), R, C, nnz))
    return "\n".join(lines) + "\n"


def compact_spmv(rows, title):
    """One line per matrix: AI and FLOP/s for cuBLAS vs DELTA4 best."""
    out = [f"### {title}", "",
           "| matrix | sparsity | cuBLAS µs | cuBLAS GB/s | cuBLAS GFLOP/s | cuBLAS FLOP/B | DELTA4 µs | DELTA4 GB/s | "
           "DELTA4 useful GFLOP/s | DELTA4 dense-eq GFLOP/s | DELTA4 useful FLOP/B | cuSPARSE useful GFLOP/s | cuSPARSE FLOP/B |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        R, C = r["R"], r["C"]
        nnz, stored = nnz_pad(r)
        bd = 2 * R * C + gemv_bytes(R, C)
        b4 = r["effd"] * R * C * 2 + gemv_bytes(R, C)
        bc = nnz * 6 + 4 * (R + 1) + gemv_bytes(R, C)
        td, t4 = r["us_cublas"] * 1e-6, r["us_best"] * 1e-6
        tc = r["us_cusparse"] * 1e-6 if r.get("us_cusparse") else None
        name = f"{r.get('model', '')} {r.get('proj', '')}".strip() if r.get("proj") else f"{R}×{C}"
        out.append(f"| {name} | {r['sparsity'] * 100:.0f} % | {fmt(r['us_cublas'])} | {fmt(bd / td / 1e9, 0)} | "
                   f"{fmt(2 * R * C / td / 1e9, 0)} | {2 * R * C / bd:.3f} | {fmt(r['us_best'])} | {fmt(b4 / t4 / 1e9, 0)} | "
                   f"{fmt(2 * nnz / t4 / 1e9, 0)} | {fmt(2 * R * C / t4 / 1e9, 0)} | {2 * nnz / b4:.3f} | "
                   f"{fmt(2 * nnz / tc / 1e9, 0) if tc else '–'} | {(2 * nnz / bc) if tc else 0:.3f} |".replace("| 0.000 |", "| – |"))
    return "\n".join(out) + "\n"


def main():
    p = print
    p("# Raw FLOP/s and arithmetic intensity for all experiments\n")
    p("Generated by `delta4/flops_report.py` from the saved result files in `/data/delta4/results`.\n")
    p("## Hardware reference (MIG 1g.24gb slice)\n")
    p("| quantity | value |\n|---|---|")
    p(f"| SMs | {SMS} (full card: 188) |")
    p(f"| max SM clock | {CLOCK_GHZ * 1000:.0f} MHz |")
    p(f"| L2 cache | {info['l2_mb']:.0f} MB |")
    p(f"| peak FP32 (CUDA cores, FMA) | {PEAK_FP32 / 1e12:.1f} TFLOP/s = {SMS} SMs × 128 lanes × 2 × {CLOCK_GHZ:.2f} GHz |")
    p(f"| peak read bandwidth (measured, stream read 400 MB) | {PEAK_BW / 1e9:.0f} GB/s |")
    p(f"| machine balance (FP32 peak / bandwidth) | **{BALANCE:.0f} FLOP/byte** |")
    p("\nAll kernels here (cuBLAS GEMV, DELTA4, cuSPARSE) run on FP32 CUDA cores with bf16 inputs; only the 2:4"
      " kernel uses tensor cores. The FP32 peak assumes the maximum clock; the sustained clock under load was not"
      " measurable (no counters), so '% of peak FP32' is a lower bound on utilisation.\n")
    p("**Definitions.** *dense-eq* FLOP = 2·R·C·b (work of a dense product, the number usually quoted);"
      " *useful* FLOP = 2·nnz·b (multiply-adds on nonzero weights); *executed* FLOP = 2·(nnz + padding)·b for DELTA4."
      " Bytes = stored weight bytes for that format + x + y. FLOP/B = arithmetic intensity."
      " Byte budgets: dense 2 B/weight; DELTA4 2.5 B/stored element + 4 B/row; CSR32 6 B/nonzero + 4 B/row;"
      " 2:4 = packed values + metadata (cuSPARSELt buffer).\n")

    p("## Bandwidth ceiling (stream read, no FLOPs)\n")
    p("| transfer | GB/s | % of peak |\n|---|---|---|")
    for k, v in SPMV["ceiling"].items():
        lab = f"{k} MB stream read" if k.isdigit() else "cuBLAS GEMV 16384×16384 bf16"
        p(f"| {lab} | {v:.0f} | {v * 1e9 / PEAK_BW * 100:.0f} % |")
    p("")

    rnd, nr = avg_runs("random")
    qwn, nq = avg_runs("qwen")
    p("## 1. SpMV summary tables\n")
    p(f"Random matrices: mean over {nr} runs. Qwen3-8B layer 17: mean over {nq} runs. DELTA4 = best variant.\n")
    p(compact_spmv(rnd, "1.1 Random matrices, paper shapes, 0–95 % sparsity"))
    p(compact_spmv(qwn, "1.2 Real Qwen3-8B Wanda weights (layer 17)"))

    p("## 2. SpMV per-kernel detail (all kernels incl. ablations)\n")
    p("Selected points: every paper shape at 0 / 50 / 70 / 90 % and every Qwen projection at 50 / 70 %.\n")
    for r in rnd:
        if round(r["sparsity"], 2) in (0.0, 0.5, 0.7, 0.9):
            p(spmv_block(r, "random"))
    for r in qwn:
        if round(r["sparsity"], 2) in (0.5, 0.7):
            p(spmv_block(r, f"Qwen3-8B {r['model']} {r['proj']}"))

    p("## 3. Real 2:4 (cuSPARSELt) vs DELTA4 vs dense, GPU kernel time only\n")
    L = json.load(open(f"{D}/bench24_layers.json"))
    p("2:4 runs on tensor cores; its useful FLOPs are 2·(R·C/2)·b. DELTA4 = unstructured 50 % (wanda-50),"
      " batch 1 only (GEMV kernel). Kernel-only times from CUPTI traces.\n")
    p("| layer | batch | kernel | time µs | bytes MB | GB/s | dense-eq GFLOP/s | useful GFLOP/s | useful FLOP/B |")
    p("|---|---|---|---|---|---|---|---|---|")
    for r in L:
        R, C = r["R"], r["C"]
        for b in (1, 16):
            for name, us, wb, nz in (("cuBLAS dense", r[f"k_dense_b{b}"], r["bytes_dense"], R * C),
                                     ("2:4 cuSPARSELt", r[f"k_24_b{b}"], r["bytes_24"], R * C // 2)):
                t = us * 1e-6
                by = wb + gemv_bytes(R, C, b)
                p(f"| {r['label']} {R}×{C} | {b} | {name} | {fmt(us)} | {fmt(by / 1e6, 2)} | {fmt(by / t / 1e9, 0)} | "
                  f"{fmt(2 * R * C * b / t / 1e9, 0)} | {fmt(2 * nz * b / t / 1e9, 0)} | {2 * nz * b / by:.3f} |")
            if b == 1:
                t = r["k_delta4_unstr50"] * 1e-6
                by = r["bytes_delta4"] + gemv_bytes(R, C)
                nz = R * C // 2
                p(f"| {r['label']} {R}×{C} | 1 | DELTA4 (unstr. 50 %) | {fmt(r['k_delta4_unstr50'])} | {fmt(by / 1e6, 2)} | "
                  f"{fmt(by / t / 1e9, 0)} | {fmt(2 * R * C / t / 1e9, 0)} | {fmt(2 * nz / t / 1e9, 0)} | {2 * nz / by:.3f} |")
            else:
                t = r["us_delta4_b16"] * 1e-6
                by = r["bytes_delta4"] + gemv_bytes(R, C, 16)
                nz = R * C // 2
                p(f"| {r['label']} {R}×{C} | 16 | DELTA4 (16 GEMV launches, event-timed) | {fmt(r['us_delta4_b16'])} | "
                  f"{fmt(by / 1e6, 2)} | {fmt(by / t / 1e9, 0)} | {fmt(2 * R * C * 16 / t / 1e9, 0)} | "
                  f"{fmt(2 * nz * 16 / t / 1e9, 0)} | {2 * nz * 16 / by:.3f} |")
    p("\nNote: at batch 16 the weight bytes are read once (dense, 2:4) but 16 times by DELTA4 (16 separate GEMV"
      " launches); the table counts the weights once, so DELTA4's batch-16 GB/s is understated by 16× and its"
      " FLOP/B is not comparable. 2:4 event-timed (with ~1.3 ms host overhead per call) is in `bench24_layers.json`.\n")

    p("## 4. Size sweep (C = 4096, 50 %, rows 256 → 32768)\n")
    O = json.load(open(f"{D}/bench24_overhead.json"))
    kern = [k for k in O if k != "rows"]
    p("| rows | " + " | ".join(f"{k}: GB/s / useful GFLOP/s" for k in kern) + " |")
    p("|---|" + "---|" * len(kern))
    for i, R in enumerate(O["rows"]):
        cells = []
        for k in kern:
            wb, us = O[k]["points"][i]
            t = us * 1e-6
            nz = R * 4096 if "dense" in k else R * 4096 // 2
            by = wb + gemv_bytes(R, 4096)
            cells.append(f"{by / t / 1e9:.0f} / {2 * nz / t / 1e9:.0f}")
        p(f"| {R} | " + " | ".join(cells) + " |")
    p("\n| kernel | fitted fixed overhead µs | fitted streaming GB/s |\n|---|---|---|")
    for k in kern:
        p(f"| {k} | {O[k]['t0_us']:.1f} | {O[k]['bw_gbps']:.0f} |")
    p("")

    p("## 5. End-to-end decoding (Qwen3-8B, batch 1, 100 tokens)\n")
    LM = 151936 * 4096   # LM head weights (dense, read every token); embedding is a lookup (8 KB/token)
    LIN = 6_945_767_424  # decoder linear weights (36 layers)
    p("Per-token FLOPs = 2 × (decoder-linear weights + LM-head weights); attention over ≤ 100 cached tokens adds"
      " < 0.2 % and is ignored. Per-token bytes = decoder-linear storage (dense or DELTA4) + LM head (1.245 GB, dense"
      " in both); KV-cache reads (≤ 15 MB/token) and the embedding lookup are ignored. Useful FLOPs count only"
      " nonzero decoder weights.\n")
    p("| model | mode | tok/s | bytes/token GB | GB/s | dense-eq GFLOP/token | useful GFLOP/token | dense-eq GFLOP/s | "
      "useful GFLOP/s | useful FLOP/B | % peak BW | % peak FP32 (useful) |")
    p("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for f in sorted(glob.glob(f"{D}/e2e_Qwen3-8B-wanda-*.json")):
        r = json.load(open(f))
        s = int(r["model"].split("wanda-")[1].split("-")[0]) / 100
        fused = "fused" in r["model"]
        rep = r.get("repeats", 1)
        lin_d, lin_4 = r["linear_dense_gib"] * 2 ** 30, r["linear_delta4_gib"] * 2 ** 30
        fd = 2 * (LIN + LM)
        fu = 2 * ((1 - s) * LIN + LM)
        modes = [("dense, HF eager", r["tps_dense"], lin_d, fd), ("dense, CUDA graph", r["graph_tps_dense"], lin_d, fd),
                 (f"DELTA4{' fused' if fused else ''}, HF eager", r["tps_delta4"], lin_4, fu),
                 (f"DELTA4{' fused' if fused else ''}, CUDA graph", r["graph_tps_delta4"], lin_4, fu)]
        for name, tps, linb, fl in modes:
            by = linb + LM * 2
            fu_m = fu if "DELTA4" in name else fd
            p(f"| wanda-{int(s * 100)} ({'fused' if fused else 'unfused'}, {rep} run{'s' if rep > 1 else ''}) | {name} | {tps:.2f} | {by / 1e9:.2f} | "
              f"{by * tps / 1e9:.0f} | {fd / 1e9:.2f} | {fu_m / 1e9:.2f} | {fd * tps / 1e9:.0f} | {fu_m * tps / 1e9:.0f} | "
              f"{fu_m / by:.3f} | {by * tps / PEAK_BW * 100:.0f} % | {fu_m * tps / PEAK_FP32 * 100:.2f} % |")
    p("")

    p("## 6. Roofline reading\n")
    p(f"* Machine balance is **{BALANCE:.0f} FLOP/byte**. Every batch-1 experiment sits at **0.33–1.0 useful FLOP/byte**:"
      " dense GEMV 1.0, 2:4 0.89, DELTA4 0.80 (flat from 0 to 70 % sparsity; 0.65 at 90 %, 0.45 at 95 % as padding"
      " grows), cuSPARSE CSR32 0.33. That is 77–230× below the ridge point, so all are bandwidth-bound:"
      " attainable FLOP/s = intensity × bandwidth ≤ ~0.37 TFLOP/s, about 1.3 % of the FP32 peak.")
    p("* Sparse formats have *lower* useful FLOP/byte than dense (each nonzero carries index bytes: DELTA4 2.5 B,"
      " CSR32 6 B, 2:4 2.25 B, vs 2 B dense), yet run faster, because time is set by total bytes, not FLOPs. The"
      " right metric for these kernels is **GB/s** (or dense-equivalent GFLOP/s, which shows the user-visible"
      " speedup), not useful FLOP/s.")
    p("* Dense-equivalent GFLOP/s of DELTA4 exceeds what a dense kernel can physically reach at this bandwidth"
      f" (≈ {PEAK_BW / 1e9:.0f} GFLOP/s at 1 FLOP/B); that excess is exactly the format's byte saving.")
    p("* Useful GFLOP/s of DELTA4 is *below* cuBLAS's GFLOP/s at the same bandwidth because each nonzero costs"
      " 2.5 bytes instead of 2 (value + 4-bit delta); the executed-FLOP column shows the extra work on padding"
      " zeros is negligible (≤ 0.003 % on real weights, visible only at ≥ 90 % sparsity on random matrices).")
    p("* End to end, dense decoding moves 15.14 GB/token at 350 GB/s (94 % of peak); DELTA4 fused reaches"
      " 309–316 GB/s (83–84 %). The DELTA4 kernels themselves stream at 91 % of cuBLAS; the rest is the many"
      " small per-layer kernels (norms, attention, k/v-size matrices) that run below peak bandwidth.")
    p("* Batch 16 raises intensity ~16× for dense and 2:4 (weights read once), which is why 2:4 gains with batch"
      " while the GEMV-based DELTA4 does not.")


if __name__ == "__main__":
    main()
