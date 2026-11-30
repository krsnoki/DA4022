"""Exact per-operation GPU time per decode step from an nsys SQLite export of e2e_breakdown.py.
Each kernel is matched to its launch API call (correlationId), and the launch to the innermost NVTX range open on
the launching thread at that moment. Kernels whose innermost range is a "<label>|step|B<b>" range belong to no leaf
operation: attention (RoPE, KV-cache update, SDPA), residual adds and argmax ("rest").
  nsys export --type sqlite -o out/breakdown_50.sqlite out/breakdown_50.nsys-rep
  python3 breakdown_sqlite.py out/breakdown_50.sqlite [--json out/breakdown_50.json]
"""
import bisect, collections, json, sqlite3, sys

STEPS = 8
OPS = ["embed", "norm", "qkv", "qk_norm", "o_proj", "gateup", "act", "down", "final_norm", "lm_head", "rest"]
db = sqlite3.connect(sys.argv[1])
cur = db.cursor()
tables = {r[0] for r in cur.execute("select name from sqlite_master where type='table'")}
strings = dict(cur.execute("select id, value from StringIds"))

# NVTX push/pop ranges (eventType 59 = push/pop range); text inline or via textId
ranges = collections.defaultdict(list)          # globalTid -> [(start, end, text)]
for start, end, text, tid, gtid in cur.execute("select start, end, text, textId, globalTid from NVTX_EVENTS where end is not null"):
    t = text if text else strings.get(tid, "")
    if "|" in (t or ""):
        ranges[gtid].append((start, end, t))
for g in ranges:
    ranges[g].sort()

launch = {}                                     # correlationId -> (globalTid, start)
rt = "CUPTI_ACTIVITY_KIND_RUNTIME"
for corr, gtid, start in cur.execute(f"select correlationId, globalTid, start from {rt}"):
    launch[corr] = (gtid, start)


def innermost(gtid, t):
    rs = ranges.get(gtid)
    if not rs:
        return None
    i = bisect.bisect_right(rs, (t, float("inf"), "")) - 1
    best = None
    while i >= 0:                                # walk back over ranges that started before t
        s, e, txt = rs[i]
        if s <= t <= e and (best is None or s >= best[0]):
            best = (s, txt)
        if t - s > 5e9:                          # ranges are short; stop after 5 s
            break
        i -= 1
    return best[1] if best else None


acc = collections.Counter()
kname = collections.defaultdict(collections.Counter)
for corr, ks, ke, nm in cur.execute("select correlationId, start, end, demangledName from CUPTI_ACTIVITY_KIND_KERNEL"):
    if corr not in launch:
        continue
    gtid, t = launch[corr]
    txt = innermost(gtid, t)
    if not txt:
        continue
    lab, op, b = txt.split("|")
    op = "rest" if op == "step" else op
    acc[(lab, int(b[1:]), op)] += (ke - ks)
    kname[(lab, int(b[1:]), op)][strings.get(nm, str(nm))[:70]] += (ke - ks)
for mt in ("CUPTI_ACTIVITY_KIND_MEMSET", "CUPTI_ACTIVITY_KIND_MEMCPY"):
    if mt in tables:
        for corr, ks, ke in cur.execute(f"select correlationId, start, end from {mt}"):
            if corr in launch:
                txt = innermost(*launch[corr])
                if txt:
                    lab, op, b = txt.split("|")
                    acc[(lab, int(b[1:]), "rest" if op == "step" else op)] += (ke - ks)

labels = sorted({k[0] for k in acc}, key=lambda l: l != "dense")
batches = sorted({k[1] for k in acc})
out = {}
for lab in labels:
    print(f"\n#### {lab}: GPU time per decode step by operation (ms; share of the step)\n")
    print("| operation | " + " | ".join(f"B={b}" for b in batches) + " |")
    print("|---|" + "---|" * len(batches))
    tot = {b: sum(acc[(lab, b, o)] for o in OPS) / STEPS / 1e6 for b in batches}
    for o in OPS:
        print(f"| {o} | " + " | ".join(f"{acc[(lab, b, o)] / STEPS / 1e6:.3f} ({100 * acc[(lab, b, o)] / STEPS / 1e6 / max(tot[b], 1e-9):.0f}%)" for b in batches) + " |")
    print("| **total GPU time** | " + " | ".join(f"**{tot[b]:.3f}**" for b in batches) + " |")
    out[lab] = {b: {o: acc[(lab, b, o)] / STEPS / 1e6 for o in OPS} for b in batches}
print("\nTop kernels of the 'rest' (B=1 and B=64), dense:")
for b in (batches[0], batches[-1]):
    for n, v in kname[("dense", b, "rest")].most_common(6):
        print(f"  B={b}  {v / STEPS / 1e6:.3f} ms  {n}")
if "--json" in sys.argv:
    json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
