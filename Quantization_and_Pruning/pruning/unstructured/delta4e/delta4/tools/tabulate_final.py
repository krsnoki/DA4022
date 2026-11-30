"""Tables from logs/2_tensorcore/final_compare.log (markdown)."""
import collections, sys
L = sys.argv[1] if len(sys.argv) > 1 else "/home/user/project/delta4/logs/2_tensorcore/final_compare.log"
d = collections.defaultdict(dict)
for line in open(L):
    if line.startswith("R ") and " nan " not in line:
        p = line.split()
        d[(p[1], p[2], int(p[3]))][p[4]] = float(p[5])
BS = (1, 8, 16, 32, 64)
f = lambda v: f"{v:.1f}" if v else "—"
r = lambda a, b: f"**{b / a:.2f}×**" if a and b else "—"
for sp in ("50", "60"):
    print(f"\n#### Wanda {sp} % (µs; ratio = their time / ours)\n")
    print("| Layer | B | **ours** | SpInfer | SpInfer-E | Flash-LLM | cuBLAS bf16 | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs cuBLAS |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in ("qkv", "o", "gateup", "down"):
        for B in BS:
            m = d.get((sp, k, B), {})
            o = m.get("ours")
            print(f"| {k} | {B} | **{f(o)}** | {f(m.get('spinfer'))} | {f(m.get('spinferE'))} | {f(m.get('flashllm'))} | {f(m.get('cublas_bf16'))} | "
                  f"{r(o, m.get('spinfer'))} | {r(o, m.get('spinferE'))} | {r(o, m.get('flashllm'))} | {r(o, m.get('cublas_bf16'))} |")
print("\n#### ZipGEMM (lossless dense, on the dense weights) vs cuBLAS bf16, and ours on 50 % / 60 % pruned weights (µs)\n")
print("| Layer | B | ZipGEMM (dense) | cuBLAS bf16 | ZipGEMM vs cuBLAS | ours 50 % | ours 60 % | ours 50 % vs ZipGEMM | ours 60 % vs ZipGEMM |")
print("|---|---|---|---|---|---|---|---|---|")
for k in ("qkv", "o", "gateup", "down"):
    for B in BS:
        z = d.get(("dense", k, B), {}).get("zipgemm")
        cb = d.get(("50", k, B), {}).get("cublas_bf16")
        o5, o6 = d.get(("50", k, B), {}).get("ours"), d.get(("60", k, B), {}).get("ours")
        print(f"| {k} | {B} | {f(z)} | {f(cb)} | {r(z, cb)} | {f(o5)} | {f(o6)} | {r(o5, z)} | {r(o6, z)} |")
