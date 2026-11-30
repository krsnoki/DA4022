"""Flushed per-call GPU time of the C++ libraries from nsys `cuda_gpu_trace` CSVs (out/<lib>_..._cuda_gpu_trace_base.csv).
A call = the kernels between one large cache-flush memset (>= 100 MB) and the next; per call we sum the library's
main kernel + its split-K reduction; the result is the median over calls that contain the main kernel. Warm-cache
launches of the harness (warm-up, unflushed loops) are therefore excluded.
  python3 flushed_percall.py      -> out/percall_cpp.json  {"lib|sp|k|N": {"us": .., "sk": .., "calls": ..}}"""
import csv, glob, json, os, re, statistics
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
MAIN = {"spinfer": r"^SpMM_Kernel_bitmap_v3$", "spinferE": r"^SpMM_Kernel_bitmap_v3E$", "flashllm": r"^SpMM_Kernel$",
        "zipgemm": r"^BF16TripleBitmap_MM_Kernel"}
RED = {"spinfer": r"^SplitK_Reduction$", "spinferE": r"^SplitK_Reduction$", "flashllm": r"^SplitK_Reduction$",
       "zipgemm": r"^SplitK_Reduction_BF16$"}
res = {}
for f in sorted(glob.glob(os.path.join(O, "*_cuda_gpu_trace_base.csv"))):
    m = re.match(r"(spinferE|spinfer|flashllm|zipgemm)_(\w+?)_(qkv|o|gateup|down)_N(\d+)_sk(\d+)_cuda", os.path.basename(f))
    if not m:
        continue
    flib, sp, k, N, sk = m.group(1), m.group(2), m.group(3), int(m.group(4)), int(m.group(5))
    rows = []
    for r in csv.DictReader(open(f)):
        try:
            rows.append((int(r["Start (ns)"]), int(r["Duration (ns)"]), r["Name"], float(r["Bytes (MB)"] or 0)))
        except (ValueError, KeyError):
            pass
    rows.sort()
    libs = ["spinfer", "spinferE"] if flib == "spinfer" else [flib]
    for lib in libs:
        calls, cur = [], None
        for st, du, nm, mb in rows:
            if nm == "[CUDA memset]" and mb >= 100:          # cache flush: a new flushed call starts
                if cur and cur["main"]:
                    calls.append(cur["t"])
                cur = {"t": 0, "main": False}
            elif cur is not None:
                if re.search(MAIN[lib], nm):
                    if cur["main"]:                          # a second main kernel before the next flush: not a single call
                        cur = None
                        continue
                    cur["main"] = True; cur["t"] += du
                elif re.search(RED[lib], nm) and cur["main"]:
                    cur["t"] += du
                elif cur["main"] and not nm.startswith("["):
                    # another library's kernel after ours in the same flush window: close this call
                    calls.append(cur["t"]); cur = None
        if cur and cur["main"]:
            calls.append(cur["t"])
        if not calls:
            continue
        key_sp = "dense" if lib == "zipgemm" else sp
        # SpInfer-E: prefer the run made with its own best split-K when it exists
        if lib == "spinferE" and flib == "spinfer" and glob.glob(os.path.join(O, f"spinferE_{sp}_{k}_N{N}_sk*_cuda_gpu_trace*")):
            continue
        res[f"{lib}|{key_sp}|{k}|{N}"] = {"us": statistics.median(calls) / 1e3, "sk": sk, "calls": len(calls)}
json.dump(res, open(os.path.join(O, "percall_cpp.json"), "w"), indent=1)
for key in sorted(res):
    print(f"{key:<28} {res[key]['us']:8.1f} us  sk={res[key]['sk']}  flushed calls={res[key]['calls']}")
