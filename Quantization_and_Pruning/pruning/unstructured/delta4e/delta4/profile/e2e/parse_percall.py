"""GPU-only time per call (sum of the median duration of every kernel one call launches), nsys, real clocks.
Ours / cuBLAS from out/percall_py_nvtx_kern_sum_base.csv (NVTX range per call);
SpInfer / SpInfer-E / Flash-LLM / ZipGEMM from out/<lib>_<sp>_<k>_N<n>_sk<s>_cuda_gpu_kern_sum_base.csv.
  python3 parse_percall.py > out/percall.md        (also writes out/percall.json)"""
import csv, glob, json, os, re, collections
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
CALLS = 60
res = collections.defaultdict(dict)   # (sp, k, B) -> lib -> us

# ours / cuBLAS: kernels inside each NVTX range; per call = sum(median * instances / NVTX instances)
for r in csv.DictReader(open(os.path.join(O, "percall_py_nvtx_kern_sum_base.csv"))):
    rng = (r["NVTX Range"] or "").lstrip(":")
    if "|" not in rng:
        continue
    lib, sp, k, B = rng.split("|")
    n_rng = float(r["NVTX Inst"]) or CALLS
    us = float(r["Med (ns)"]) / 1e3 * float(r["Kern Inst"]) / n_rng
    res[(sp, k, int(B))][lib] = res[(sp, k, int(B))].get(lib, 0) + us

# C++ libraries: flushed per-call times from the full traces (flushed_percall.py -> out/percall_cpp.json)
cpp = json.load(open(os.path.join(O, "percall_cpp.json"))) if os.path.exists(os.path.join(O, "percall_cpp.json")) else {}
for key, v in cpp.items():
    lib, sp, k, N = key.split("|")
    res[(sp, k, int(N))][lib] = v["us"]

json.dump({"|".join(map(str, k)): v for k, v in res.items()}, open(os.path.join(O, "percall.json"), "w"), indent=1)
f1 = lambda v: "—" if v is None else f"{v:.1f}"
r_ = lambda a, b: "—" if not a or not b else f"{b / a:.2f}×"
for sp in ("50", "60"):
    print(f"\n#### Wanda {sp} %: GPU-only time per call (µs; ratio = theirs / ours)\n")
    print("| matrix | B | ours | cuBLAS | SpInfer | SpInfer-E | Flash-LLM | ZipGEMM (dense) | vs cuBLAS | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs ZipGEMM |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in ("qkv", "o", "gateup", "down"):
        for B in (1, 8, 16, 32, 64):
            d = res.get((sp, k, B), {}); z = res.get(("dense", k, B), {}).get("zipgemm")
            o = d.get("ours")
            print(f"| {k} | {B} | {f1(o)} | {f1(d.get('cublas'))} | {f1(d.get('spinfer'))} | {f1(d.get('spinferE'))} | {f1(d.get('flashllm'))} | {f1(z)} | "
                  f"{r_(o, d.get('cublas'))} | {r_(o, d.get('spinfer'))} | {r_(o, d.get('spinferE'))} | {r_(o, d.get('flashllm'))} | {r_(o, z)} |")
    print(f"\n**Whole decoder layer (sum of qkv + o + gate+up + down), Wanda {sp} %** (libraries that cannot run a matrix: that matrix excluded on both sides)\n")
    print("| B | ours µs | vs cuBLAS | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs ZipGEMM |\n|---|---|---|---|---|---|---|")
    for B in (1, 8, 16, 32, 64):
        cells = []
        for lib in ("cublas", "spinfer", "spinferE", "flashllm", "zipgemm"):
            o = t = 0.0; n = 0
            for k in ("qkv", "o", "gateup", "down"):
                ours = res.get((sp, k, B), {}).get("ours")
                th = res.get(("dense", k, B), {}).get("zipgemm") if lib == "zipgemm" else res.get((sp, k, B), {}).get(lib)
                if ours and th:
                    o += ours; t += th; n += 1
            cells.append("—" if not n else f"{t / o:.2f}×" + ("" if n == 4 else f" ({n}/4)"))
        ot = sum(res.get((sp, k, B), {}).get("ours", 0) for k in ("qkv", "o", "gateup", "down"))
        print(f"| {B} | {ot:.1f} | " + " | ".join(cells) + " |")
