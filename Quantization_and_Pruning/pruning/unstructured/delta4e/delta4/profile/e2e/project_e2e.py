"""Projected decode-step time per library (Qwen3-8B, 36 layers): measured dense step (e2e_tc, CUDA graphs)
minus 36 x the dense (cuBLAS) per-call GPU time of the four layer matrices plus 36 x the library's per-call time.
A matrix the library cannot run (or not measured) falls back to cuBLAS and is marked with *.
Ours is also projected, as a check against its measured step.   python3 project_e2e.py > out/projection.md"""
import json, os, re
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
pc = {tuple(k.split("|")): v for k, v in json.load(open(os.path.join(O, "percall.json"))).items()}
MATS, L = ("qkv", "o", "gateup", "down"), 36
def steps(sp, lab):
    d = {}
    for ln in open(os.path.join(O, f"e2e_tc_{sp}.log")):
        m = re.match(rf"\s+{lab}\s+B=\s*(\d+):\s+([\d.]+) ms", ln)
        if m: d[int(m.group(1))] = float(m.group(2))
    return d
for sp in ("50", "60"):
    dense, ours_meas = steps(sp, "dense"), steps(sp, "fast2p")
    print(f"\n#### Wanda {sp} %: projected decode step (ms) and speed-up over dense\n")
    print("| B | dense (measured) | ours (measured) | ours (projected) | SpInfer | SpInfer-E | Flash-LLM |\n|---|---|---|---|---|---|---|")
    for B in (16, 32, 64):
        base = dense[B] - L * sum(pc[(sp, k, str(B))]["cublas"] for k in MATS) / 1e3
        cells = []
        for lib in ("ours", "spinfer", "spinferE", "flashllm"):
            t, fb = base, []
            for k in MATS:
                v = pc[(sp, k, str(B))].get(lib)
                if v is None: v = pc[(sp, k, str(B))]["cublas"]; fb.append(k)
                t += L * v / 1e3
            cells.append(f"{t:.2f} (×{dense[B] / t:.2f})" + (f" *{'+'.join(fb)}" if fb else ""))
        print(f"| {B} | {dense[B]:.2f} | {ours_meas[B]:.2f} (×{dense[B] / ours_meas[B]:.2f}) | " + " | ".join(cells) + " |")
