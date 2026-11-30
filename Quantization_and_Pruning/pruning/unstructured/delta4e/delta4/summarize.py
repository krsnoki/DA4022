"""Summarize SpMV benchmark JSONs: best direct vs best TMA kernel, and efficiency vs a
size-matched bandwidth ceiling (stream-read bandwidth interpolated at the bytes moved)."""
import json, math, sys

D = "/data/delta4/results"


def ceil_at(ceiling, nbytes):
    pts = sorted((int(k) * 2 ** 20, v) for k, v in ceiling.items() if k.isdigit())
    if nbytes <= pts[0][0]:
        return pts[0][1]
    for (b0, v0), (b1, v1) in zip(pts, pts[1:]):
        if nbytes <= b1:
            f = (math.log(nbytes) - math.log(b0)) / (math.log(b1) - math.log(b0))
            return v0 + f * (v1 - v0)
    return pts[-1][1]


for f in ("spmv_random.json", "spmv_qwen.json"):
    d = json.load(open(f"{D}/{f}"))
    print("==", f)
    print(f"{'matrix':<34}{'sp':>5}{'cuBLAS':>9}{'paper':>8}{'direct':>8}{'tma':>8}{'best x':>8}{'ideal':>7}{'eff@size D4':>12}{'eff@size cuBLAS':>16}")
    for r in d["results"]:
        if f == "spmv_random.json" and round(r["sparsity"], 2) not in (0.3, 0.5, 0.7, 0.9):
            continue
        v = r["us_variants"]
        tma = min(t for k, t in v.items() if k.startswith("tma"))
        direct = min(t for k, t in v.items() if not k.startswith("tma"))
        b4 = r["effd"] * r["R"] * r["C"] * 2
        bd = r["R"] * r["C"] * 2
        e4 = b4 / r["us_best"] / 1e3 / ceil_at(d["ceiling"], b4)
        ed = bd / r["us_cublas"] / 1e3 / ceil_at(d["ceiling"], bd)
        name = r.get("proj") and f"{r['model']} {r['proj']}" or f"random {r['R']}x{r['C']}"
        print(f"{name:<34}{r['sparsity']:>5.2f}{r['us_cublas']:>9.1f}{r['us_paper']:>8.1f}{direct:>8.1f}{tma:>8.1f}"
              f"{r['speedup_best']:>8.2f}{r['speedup_ideal']:>7.2f}{e4:>12.2f}{ed:>16.2f}")
