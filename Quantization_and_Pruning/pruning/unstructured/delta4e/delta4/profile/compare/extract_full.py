"""Full Nsight Compute comparison (all sections beyond extract.py) from reports/<lib>_<tag>.ncu-rep.
Sections: memory hierarchy, instruction mix, full warp-stall breakdown, occupancy limiters, roofline position,
per-instruction (SASS) hotspots.   python3 extract_full.py [reports_dir] [--no-sass] > results_full.md
Default matrix: gate+up (shape 24576 x 4096); pass MATRIX=qkv|o|down to read <lib>_<matrix>_<tag> reports."""
import csv, glob, io, os, subprocess, sys
from collections import Counter

R = next((a for a in sys.argv[1:] if not a.startswith("--")), os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports"))
NO_SASS = "--no-sass" in sys.argv
NCU = "/usr/local/cuda-13.3/bin/ncu"
SHAPES = {"gateup": (24576, 4096), "qkv": (6144, 4096), "o": (4096, 4096), "down": (4096, 12288)}
MAT = os.environ.get("MATRIX", "gateup")
LIBS = [("ours", "ours (DELTA4-E)"), ("spinfer", "SpInfer"), ("spinferE", "SpInfer-E"), ("flashllm", "Flash-LLM"),
        ("cublas", "cuBLAS bf16"), ("zipgemm", "ZipGEMM (dense)")]
STALLS = ["barrier", "wait", "short_scoreboard", "long_scoreboard", "math_pipe_throttle", "mio_throttle", "lg_throttle",
          "tex_throttle", "not_selected", "selected", "branch_resolving", "no_instructions", "dispatch_stall", "drain",
          "membar", "sleeping", "misc"]
PIPES = ["alu", "fma", "fmaheavy", "fp16", "lsu", "tensor", "xu", "adu", "cbu", "uniform"]
MET = (["gpu__time_duration.sum", "dram__bytes_op_read.sum", "dram__bytes_op_write.sum", "l1tex__t_sector_hit_rate.pct",
        "lts__t_sector_hit_rate.pct", "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
        "l1tex__throughput.avg.pct_of_peak_sustained_elapsed", "lts__throughput.avg.pct_of_peak_sustained_elapsed",
        "dram__bytes_op_read.sum.pct_of_peak_sustained_elapsed", "sass__inst_executed_register_spilling_mem_local",
        "smsp__inst_executed_op_tma_ld.sum", "smsp__inst_executed_op_ldgsts.sum", "smsp__inst_executed_op_ldsm.sum",
        "smsp__sass_inst_executed_op_global_ld.sum", "smsp__sass_inst_executed_op_global_st.sum", "smsp__inst_executed_op_global_red.sum",
        "smsp__sass_inst_executed_op_shared_ld.sum", "smsp__sass_inst_executed_op_shared_st.sum", "smsp__inst_executed_op_branch.sum",
        "smsp__inst_executed.sum", "smsp__thread_inst_executed_per_inst_executed.ratio",
        "launch__occupancy_limit_registers", "launch__occupancy_limit_shared_mem", "launch__occupancy_limit_warps",
        "launch__occupancy_limit_blocks", "launch__occupancy_limit_barriers", "launch__waves_per_multiprocessor",
        "sm__warps_active.avg.per_cycle_active", "launch__registers_per_thread", "launch__block_size", "launch__grid_size",
        "smsp__pcsamp_sample_count"]
       + [f"sm__inst_executed_pipe_{p}.sum" for p in PIPES]
       + [f"smsp__pcsamp_warps_issue_stalled_{s}" for s in STALLS])
UNIT = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "us": 1, "ms": 1e3, "ns": 1e-3}


def read(rep):
    out = subprocess.run([NCU, "-i", rep, "--page", "raw", "--csv", "--metrics", ",".join(MET)], capture_output=True, text=True).stdout
    rows = list(csv.reader(io.StringIO(out)))
    if len(rows) < 3:
        return {}
    d = {}
    for h, u, v in zip(rows[0], rows[1], rows[2]):
        try:
            d[h] = float(v.replace(",", "")) * UNIT.get(u, 1)
        except ValueError:
            pass
    return d


def reports():
    out = {}
    for sp in ("50", "60"):
        for B in (1, 8, 16, 32, 64):
            for lib, _ in LIBS:
                pre = f"{lib}_" if MAT == "gateup" else f"{lib}_{MAT}_"
                tag = f"dense_B{B}" if lib == "zipgemm" else f"{sp}_B{B}"
                f = os.path.join(R, f"{pre}{tag}.ncu-rep")
                if os.path.exists(f):
                    out[(sp, B, lib)] = f
    return out


g = lambda d, k, s=1: d.get(k, 0) / s
fmt = lambda v, n=1: f"{v:.{n}f}"
REPS = reports()
DATA = {k: read(f) for k, f in REPS.items()}
CONFIGS = sorted({(sp, B) for sp, B, _ in REPS}, key=lambda x: (x[0], x[1]))
M_, K_ = SHAPES[MAT]


def table(title, header, rowfn):
    print(f"\n### {title}\n")
    for sp, B in CONFIGS:
        rows = [(lab, DATA[(sp, B, lib)]) for lib, lab in LIBS if (sp, B, lib) in DATA and DATA[(sp, B, lib)]]
        if not rows:
            continue
        print(f"**Wanda {sp} %, batch {B}**\n")
        print("| Library | " + " | ".join(header) + " |")
        print("|" + "---|" * (len(header) + 1))
        for lab, d in rows:
            print(f"| {lab} | " + " | ".join(rowfn(d, B)) + " |")
        print()


print(f"## Full Nsight Compute comparison, Qwen3-8B {MAT} {M_}×{K_}")
table("Memory hierarchy", ["DRAM read MB", "DRAM write MB", "DRAM % peak", "L1 hit %", "L2 hit %", "L1 thr. %", "L2 thr. %",
                           "global ld instr. K", "sectors / request", "TMA / cp.async / ldmatrix instr. K", "spill instr."],
      lambda d, B: [fmt(g(d, "dram__bytes_op_read.sum", 1e6)), fmt(g(d, "dram__bytes_op_write.sum", 1e6), 2),
                    fmt(g(d, "dram__bytes_op_read.sum.pct_of_peak_sustained_elapsed")), fmt(g(d, "l1tex__t_sector_hit_rate.pct")),
                    fmt(g(d, "lts__t_sector_hit_rate.pct")), fmt(g(d, "l1tex__throughput.avg.pct_of_peak_sustained_elapsed")),
                    fmt(g(d, "lts__throughput.avg.pct_of_peak_sustained_elapsed")),
                    fmt(g(d, "smsp__sass_inst_executed_op_global_ld.sum", 1e3)),
                    fmt(g(d, "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum") / max(1, g(d, "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum")), 2),
                    f"{fmt(g(d, 'smsp__inst_executed_op_tma_ld.sum', 1e3))} / {fmt(g(d, 'smsp__inst_executed_op_ldgsts.sum', 1e3))} / {fmt(g(d, 'smsp__inst_executed_op_ldsm.sum', 1e3))}",
                    fmt(g(d, "sass__inst_executed_register_spilling_mem_local"), 0)])
table("Instruction mix (share of executed warp instructions, by pipe; plus selected operation counts)",
      ["total M", "ALU %", "FMA %", "LSU %", "tensor %", "XU %", "ADU %", "CBU/uniform %", "branch %", "shared ld/st M", "threads / instr."],
      lambda d, B: (lambda t: [fmt(t / 1e6), *[fmt(100 * g(d, f"sm__inst_executed_pipe_{p}.sum") / t) for p in ("alu", "fma", "lsu", "tensor", "xu", "adu")],
                               fmt(100 * (g(d, "sm__inst_executed_pipe_cbu.sum") + g(d, "sm__inst_executed_pipe_uniform.sum")) / t),
                               fmt(100 * g(d, "smsp__inst_executed_op_branch.sum") / t),
                               f"{fmt(g(d, 'smsp__sass_inst_executed_op_shared_ld.sum', 1e6), 2)} / {fmt(g(d, 'smsp__sass_inst_executed_op_shared_st.sum', 1e6), 2)}",
                               fmt(g(d, "smsp__thread_inst_executed_per_inst_executed.ratio"))])(max(1, g(d, "smsp__inst_executed.sum"))))
table("Warp-stall breakdown (share of sampled warp states, all reasons ≥ 1 %)", ["stall reasons"],
      lambda d, B: [", ".join(f"{s} {100 * v / max(1, g(d, 'smsp__pcsamp_sample_count')):.0f}%"
                              for s, v in sorted(((s, g(d, f"smsp__pcsamp_warps_issue_stalled_{s}")) for s in STALLS), key=lambda x: -x[1])
                              if v / max(1, g(d, 'smsp__pcsamp_sample_count')) >= 0.01)])
table("Occupancy limiters (max blocks per SM allowed by each resource; the minimum is the limit)",
      ["regs/thr", "block", "grid", "by registers", "by shared mem", "by warps", "by barriers", "waves / SM", "active warps / cycle"],
      lambda d, B: [fmt(g(d, "launch__registers_per_thread"), 0), fmt(g(d, "launch__block_size"), 0), fmt(g(d, "launch__grid_size"), 0),
                    fmt(g(d, "launch__occupancy_limit_registers"), 0), fmt(g(d, "launch__occupancy_limit_shared_mem"), 0),
                    fmt(g(d, "launch__occupancy_limit_warps"), 0), fmt(g(d, "launch__occupancy_limit_barriers"), 0),
                    fmt(g(d, "launch__waves_per_multiprocessor"), 1), fmt(g(d, "sm__warps_active.avg.per_cycle_active"), 1)])
table("Roofline position (dense-equivalent work 2·M·K·N; all six multiply full dense tiles on tensor cores)",
      ["time µs", "DRAM bytes MB", "arith. intensity FLOP/B", "achieved TFLOP/s", "achieved TB/s"],
      lambda d, B: (lambda t, by: [fmt(t), fmt(by / 1e6), fmt(2 * M_ * K_ * B / max(1, by), 2), fmt(2 * M_ * K_ * B / max(1e-9, t) / 1e6, 2),
                                   fmt(by / max(1e-9, t) / 1e6, 3)])(g(d, "gpu__time_duration.sum"), g(d, "dram__bytes_op_read.sum") + g(d, "dram__bytes_op_write.sum")))

if not NO_SASS:
    print("\n### Per-instruction hotspots (top 6 SASS instructions by sampled warp states; dominant stall reason)\n")
    for (sp, B, lib), f in sorted(REPS.items(), key=lambda x: (x[0][0], x[0][1], [l for l, _ in LIBS].index(x[0][2]))):
        out = subprocess.run([NCU, "-i", f, "--page", "source", "--print-source", "sass", "--csv"], capture_output=True, text=True).stdout
        rows = list(csv.reader(io.StringIO(out)))
        hi = next((i for i, r in enumerate(rows) if "Address" in r and "Source" in r), None)
        if hi is None:
            continue
        hdr = rows[hi]; data = rows[hi + 1:]
        ix = {h: i for i, h in enumerate(hdr)}
        num = lambda r, h: float((r[ix[h]] if h in ix and ix[h] < len(r) else "0").replace(",", "") or 0)
        sk = [h for h in hdr if h.startswith("stall_") and "Not Issued" not in h]
        tot = sum(num(r, "# Samples") for r in data) or 1
        lab = dict(LIBS)[lib]
        print(f"**{lab}, Wanda {sp} %, batch {B}** ({len(data)} SASS instructions)\n")
        print("| share | instruction | dominant stall |\n|---|---|---|")
        for r in sorted(data, key=lambda r: -num(r, "# Samples"))[:6]:
            s = num(r, "# Samples")
            dom = max(sk, key=lambda h: num(r, h)) if sk else ""
            print(f"| {100 * s / tot:.1f} % | `{r[ix['Source']].strip()[:58]}` | {dom.replace('stall_', '')} |")
        print()
