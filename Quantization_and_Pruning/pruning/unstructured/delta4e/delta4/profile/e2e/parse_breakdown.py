"""Per-operation GPU time per decode step from `nsys stats -r nvtx_kern_sum` of e2e_breakdown.py.
  python3 parse_breakdown.py out/breakdown_50   (reads out/breakdown_50_nvtx_kern_sum_base.csv; 8 timed steps)"""
import csv, collections, sys
STEPS = 8
OPS = ["embed", "norm", "qkv", "qk_norm", "o_proj", "gateup", "act", "down", "final_norm", "lm_head"]
rows = list(csv.DictReader(open(sys.argv[1] + "_nvtx_kern_sum_base.csv")))
tot = collections.Counter()
for r in rows:
    rng = (r.get("NVTX Range") or r.get("Range") or "").lstrip(":")
    tot[rng] += float(r["Total Time (ns)"])
labels = sorted({k.split("|")[0] for k in tot}, key=lambda l: l != "dense")
batches = sorted({int(k.split("|")[2][1:]) for k in tot})
for lab in labels:
    print(f"\n#### {lab} (ms of GPU kernel time per decode step; share of the step)\n")
    print("| op | " + " | ".join(f"B={b}" for b in batches) + " |")
    print("|---|" + "---|" * len(batches))
    res = {}
    for b in batches:
        step = tot.get(f"{lab}|step|B{b}", 0) / STEPS / 1e6
        ops = {o: tot.get(f"{lab}|{o}|B{b}", 0) / STEPS / 1e6 for o in OPS}
        leaf = sum(ops.values())
        ops["rest (attention, RoPE, KV cache, residual, argmax)"] = step - leaf if step >= 0.99 * leaf else step
        res[b] = (step if step >= 0.99 * leaf else step + leaf, ops)
    for o in OPS + ["rest (attention, RoPE, KV cache, residual, argmax)"]:
        print(f"| {o} | " + " | ".join(f"{res[b][1][o]:.3f} ({100 * res[b][1][o] / res[b][0]:.0f}%)" for b in batches) + " |")
    print("| **total** | " + " | ".join(f"**{res[b][0]:.3f}**" for b in batches) + " |")
