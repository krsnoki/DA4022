"""Mean +- std over repeated runs: SpMV speedups (spmv_{qwen,random}[_repN].json) and
end-to-end CUDA-graph decode (e2e_*_rep5.json)."""
import glob, json, os, statistics as st

D = "/data/delta4/results"


def ms(v):
    return f"{st.mean(v):.2f} +- {st.stdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"


for mode in ("random", "qwen"):
    files = sorted(glob.glob(f"{D}/spmv_{mode}.json") + glob.glob(f"{D}/spmv_{mode}_rep*.json"))
    rows = {}
    for f in files:
        for r in json.load(open(f))["results"]:
            if mode == "random" and round(r["sparsity"], 2) not in (0.5, 0.7, 0.9):
                continue
            key = (r.get("model", "random"), r.get("proj", ""), r["R"], r["C"], round(r["sparsity"], 2))
            rows.setdefault(key, {"best": [], "paper": [], "cublas": []})
            rows[key]["best"].append(r["speedup_best"])
            rows[key]["paper"].append(r["speedup_paper"])
            rows[key]["cublas"].append(r["us_cublas"])
    print(f"== SpMV {mode}: {len(files)} runs; speedup over cuBLAS, mean +- std")
    print(f"{'matrix':<38}{'sp':>5}{'best kernel':>18}{'paper kernel':>18}{'cuBLAS us':>18}")
    for (m, p, R, C, s), v in rows.items():
        print(f"{(m + ' ' + p if p else f'random {R}x{C}'):<38}{s:>5.2f}{ms(v['best']):>18}{ms(v['paper']):>18}{ms(v['cublas']):>18}")

print("== end-to-end decode, CUDA graph, 100 tokens")
for f in sorted(glob.glob(f"{D}/e2e_*_rep*.json")):
    r = json.load(open(f))
    d, s = r["graph_tps_dense_all"], r["graph_tps_delta4_all"]
    sp = [b / a for a, b in zip(d, s)]
    print(f"{r['model']:<26} dense {ms(d)} tok/s | DELTA4 {ms(s)} tok/s | speedup {ms(sp)} | "
          f"memory x{r['dense_gib'] / r['delta4_gib']:.2f} | same tokens {r['same_tokens'] * 100:.0f}% | n={r['repeats']}")
