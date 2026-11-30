"""Comparison table from the comparative ncu reports (reports/<lib>_<tag>.ncu-rep).
  python3 extract.py [reports_dir] > results.md
Metrics: kernel time (ncu, base clocks), DRAM bytes / throughput, occupancy, registers, shared memory, pipe
utilisation (tensor / ALU / FMA), instructions, issue rate, L2 hit rate, shared-memory bank conflicts, top stalls."""
import csv, glob, io, os, subprocess, sys

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
NCU = "/usr/local/cuda-13.3/bin/ncu"
M = {
    "time_us": "gpu__time_duration.sum",
    "dram_rd": "dram__bytes_op_read.sum",
    "dram_pct": "dram__bytes_op_read.sum.pct_of_peak_sustained_elapsed",
    "regs": "launch__registers_per_thread",
    "smem": "launch__shared_mem_per_block_allocated",
    "grid": "launch__grid_size",
    "block": "launch__block_size",
    "occ_th": "sm__maximum_warps_per_active_cycle_pct",
    "occ_ach": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "tensor": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "tensor_inst": "sm__inst_executed_pipe_tensor.sum",
    "alu": "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
    "fma": "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
    "inst": "smsp__inst_executed.sum",
    "issue": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "l2hit": "lts__t_sector_hit_rate.pct",
    "bc_ld": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "bc_st": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "samples": "smsp__pcsamp_sample_count",
}
STALLS = ["barrier", "wait", "short_scoreboard", "long_scoreboard", "math_pipe_throttle", "mio_throttle",
          "lg_throttle", "not_selected", "selected", "branch_resolving", "no_instructions", "dispatch_stall", "sleeping"]


def num(v):
    try:
        return float(v.replace(",", ""))
    except (ValueError, AttributeError):
        return None


def read(rep):
    names = list(M.values()) + [f"smsp__pcsamp_warps_issue_stalled_{s}" for s in STALLS]
    out = subprocess.run([NCU, "-i", rep, "--page", "raw", "--csv", "--metrics", ",".join(names)],
                         capture_output=True, text=True).stdout
    rows = list(csv.reader(io.StringIO(out)))
    if len(rows) < 3:
        return None
    hdr, units, data = rows[0], rows[1], rows[2]
    d = {h: (num(v), u) for h, v, u in zip(hdr, data, units)}
    r = {k: d.get(n, (None, ""))[0] for k, n in M.items()}
    if r["dram_rd"] is not None and d.get(M["dram_rd"], (0, ""))[1].lower().startswith("kbyte"):
        r["dram_rd"] *= 1e3
    elif r["dram_rd"] is not None and d.get(M["dram_rd"], (0, ""))[1].lower().startswith("mbyte"):
        r["dram_rd"] *= 1e6
    elif r["dram_rd"] is not None and d.get(M["dram_rd"], (0, ""))[1].lower().startswith("gbyte"):
        r["dram_rd"] *= 1e9
    if r["time_us"] is not None and d.get(M["time_us"], (0, ""))[1] == "ms":
        r["time_us"] *= 1e3
    elif r["time_us"] is not None and d.get(M["time_us"], (0, ""))[1] == "ns":
        r["time_us"] /= 1e3
    st = {s: d.get(f"smsp__pcsamp_warps_issue_stalled_{s}", (None, ""))[0] or 0 for s in STALLS}
    tot = r["samples"] or sum(st.values()) or 1
    r["stalls"] = ", ".join(f"{s.replace('_scoreboard', '_sb').replace('_throttle', '')} {100 * v / tot:.0f}%"
                            for s, v in sorted(st.items(), key=lambda x: -x[1])[:3] if v)
    return r


f1 = lambda v, d=1: "—" if v is None else f"{v:.{d}f}"
LIBS = [("ours", "ours (DELTA4-E)"), ("spinfer", "SpInfer"), ("spinferE", "SpInfer-E"), ("flashllm", "Flash-LLM"),
        ("cublas", "cuBLAS bf16"), ("zipgemm", "ZipGEMM (dense)")]
for sp in ("50", "60"):
    for B in (8, 64):
        print(f"\n#### Qwen3-8B gate+up 24576×4096, Wanda {sp} %, batch {B}\n")
        print("| Library | time µs | DRAM read MB | DRAM % peak | regs/thr | smem/block KB | grid × block | occ. theor. / achieved % | tensor pipe % | ALU / FMA pipe % | instr. M | issue active % | L2 hit % | smem bank confl. M (ld/st) | top stalls |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for lib, label in LIBS:
            tag = f"dense_B{B}" if lib == "zipgemm" else f"{sp}_B{B}"
            reps = glob.glob(os.path.join(R, f"{lib}_{tag}.ncu-rep"))
            if not reps:
                continue
            r = read(reps[0])
            if not r:
                print(f"| {label} | (no data) |")
                continue
            smem = r["smem"] or 0
            print(f"| {label} | {f1(r['time_us'])} | {f1((r['dram_rd'] or 0) / 1e6)} | {f1(r['dram_pct'])} | {f1(r['regs'], 0)} | "
                  f"{smem:.1f} | {f1(r['grid'], 0)} × {f1(r['block'], 0)} | {f1(r['occ_th'], 0)} / {f1(r['occ_ach'], 0)} | "
                  f"{f1(r['tensor'])} | {f1(r['alu'])} / {f1(r['fma'])} | {f1((r['inst'] or 0) / 1e6)} | {f1(r['issue'])} | "
                  f"{f1(r['l2hit'])} | {f1((r['bc_ld'] or 0) / 1e6, 2)} / {f1((r['bc_st'] or 0) / 1e6, 2)} | {r['stalls']} |")
