"""Markdown tables from logs/final_compare.log (Gemma counterpart of delta4/tools/tabulate_final.py),
plus whole-decoder-layer totals for a sliding layer (qkv+o+gateup+down) and a full-attention layer (qk+o+gateup+down)."""
import collections, os, sys
L = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs/final_compare.log")
d = collections.defaultdict(dict)
for line in open(L):
    if line.startswith("R ") and " nan " not in line:
        p = line.split()
        d[(p[1], p[2], int(p[3]))][p[4]] = float(p[5])
BS = (1, 8, 16, 32, 64)
KS = ("L28_qkv", "L28_o", "L28_gateup", "L28_down", "L29_qk", "L29_o")
NM = {"L28_qkv": "qkv (L28)", "L28_o": "o (L28)", "L28_gateup": "gate+up", "L28_down": "down", "L29_qk": "qk (L29 full)", "L29_o": "o (L29 full)"}
f = lambda v: f"{v:.1f}" if v else "—"
r = lambda a, b: f"**{b / a:.2f}×**" if a and b else "—"
for sp in ("50", "60"):
    print(f"\n##### Wanda {sp} % (µs; ratio = their time / ours)\n")
    print("| Matrix | B | **ours** | SpInfer | SpInfer-E | Flash-LLM | cuBLAS bf16 | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs cuBLAS |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in KS:
        for B in BS:
            m = d.get((sp, k, B), {}); o = m.get("ours")
            print(f"| {NM[k]} | {B} | **{f(o)}** | {f(m.get('spinfer'))} | {f(m.get('spinferE'))} | {f(m.get('flashllm'))} | {f(m.get('cublas_bf16'))} | "
                  f"{r(o, m.get('spinfer'))} | {r(o, m.get('spinferE'))} | {r(o, m.get('flashllm'))} | {r(o, m.get('cublas_bf16'))} |")
print("\n##### ZipGEMM (lossless dense, on the dense weights) vs cuBLAS bf16, and ours on 50 % / 60 % pruned weights (µs)\n")
print("| Matrix | B | ZipGEMM (dense) | cuBLAS bf16 | ZipGEMM vs cuBLAS | ours 50 % | ours 60 % | ours 50 % vs ZipGEMM | ours 60 % vs ZipGEMM |")
print("|---|---|---|---|---|---|---|---|---|")
for k in KS:
    for B in BS:
        z = d.get(("dense", k, B), {}).get("zipgemm"); cb = d.get(("50", k, B), {}).get("cublas_bf16")
        o5, o6 = d.get(("50", k, B), {}).get("ours"), d.get(("60", k, B), {}).get("ours")
        print(f"| {NM[k]} | {B} | {f(z)} | {f(cb)} | {r(z, cb)} | {f(o5)} | {f(o6)} | {r(o5, z)} | {r(o6, z)} |")
# whole decoder layer
LAY = {"sliding": ("L28_qkv", "L28_o", "L28_gateup", "L28_down"), "full": ("L29_qk", "L29_o", "L28_gateup", "L28_down")}
METH = (("cublas_bf16", "cuBLAS"), ("spinfer", "SpInfer"), ("spinferE", "SpInfer-E"), ("flashllm", "Flash-LLM"), ("zipgemm", "ZipGEMM (dense)"))
print("\n##### Whole decoder layer (sum of its four matmuls), their total / our total\n")
print("| Wanda | Layer | B | ours total µs | " + " | ".join(f"vs {n}" for _, n in METH) + " |")
print("|---" * (4 + len(METH)) + "|")
for sp in ("50", "60"):
    for lay, ks in LAY.items():
        for B in BS:
            ours = [d.get((sp, k, B), {}).get("ours") for k in ks]
            if None in ours:
                continue
            cells = []
            for meth, _ in METH:
                src = "dense" if meth == "zipgemm" else sp
                th = [d.get((src, k, B), {}).get(meth) for k in ks]
                ok = [i for i, t in enumerate(th) if t]
                if not ok:
                    cells.append("—"); continue
                star = "*" if len(ok) < len(ks) else ""
                cells.append(f"{sum(th[i] for i in ok) / sum(ours[i] for i in ok):.2f}×{star}" + (f" ({len(ok)}/4)" if star else ""))
            print(f"| {sp} % | {lay} | {B} | {sum(ours):.1f} | " + " | ".join(cells) + " |")
print("\n\\* only the matrices that library can run, on both sides (count in parentheses).")
