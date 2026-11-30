"""GPU-only time per call = sum of all kernels one call launches (ncu gpu__time_duration, base clocks), gate+up 50 %.
main kernel from reports/<lib>_50_B<B>.ncu-rep; auxiliary kernels from reports/aux_<lib>_*.csv."""
import csv, io, os, subprocess
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
NCU = "/usr/local/cuda-13.3/bin/ncu"
def scale(v, u):
    v = float(v.replace(",", ""))
    return v * {"ms": 1e3, "ns": 1e-3, "us": 1}.get(u, 1)
def main_us(rep):
    out = subprocess.run([NCU, "-i", rep, "--page", "raw", "--csv", "--metrics", "gpu__time_duration.sum"], capture_output=True, text=True).stdout
    rows = list(csv.reader(io.StringIO(out))); i = rows[0].index("gpu__time_duration.sum")
    return scale(rows[2][i], rows[1][i])
def aux(f):
    lines = [l for l in open(f) if l.startswith('"')]
    rows = list(csv.reader(io.StringIO("".join(lines))))
    hdr = rows[0]; units = rows[1]
    ki, ti = hdr.index("Kernel Name"), hdr.index("gpu__time_duration.sum")
    return [(r[ki].split("(")[0].split("<")[0].replace("void ", ""), scale(r[ti], units[ti])) for r in rows[2:] if len(r) > ti and r[ti]]
print("| B | library | main kernel µs | auxiliary kernels (µs) | GPU time per call µs |")
print("|---|---|---|---|---|")
res = {}
for B in (8, 64):
    for lib, auxf, rep in (("ours", f"aux_ours_50_B{B}.csv", None), ("SpInfer", f"aux_spinfer_50_B{B}.csv", f"spinfer_50_B{B}"),
                           ("Flash-LLM", f"aux_flashllm_50_B{B}.csv", f"flashllm_50_B{B}"), ("ZipGEMM (dense)", f"aux_zipgemm_B{B}.csv", f"zipgemm_dense_B{B}")):
        try:
            ks = aux(os.path.join(R, auxf))
        except Exception as e:
            print(f"| {B} | {lib} | parse error {e} | | |"); continue
        if lib == "ours":          # profiler range covers the whole call: fill + d4 kernel + cast
            m = sum(t for k, t in ks if k.startswith("d4"))
            a = [(k, t) for k, t in ks if not k.startswith("d4")]
        else:
            m = main_us(os.path.join(R, rep + ".ncu-rep")); a = ks
        tot = m + sum(t for _, t in a); res[(B, lib)] = tot
        print(f"| {B} | {lib} | {m:.1f} | " + ", ".join(f"{k} {t:.1f}" for k, t in a) + f" | **{tot:.1f}** |")
print()
for B in (8, 64):
    o = res.get((B, "ours"))
    if o:
        print(f"B={B}: ours {o:.1f} µs; " + "; ".join(f"{l} {res[(B, l)]:.1f} µs = {res[(B, l)] / o:.2f}× ours" for l in ("SpInfer", "Flash-LLM", "ZipGEMM (dense)") if (B, l) in res))
