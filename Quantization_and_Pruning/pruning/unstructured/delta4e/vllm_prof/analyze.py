# Analyse nsys GPU-metrics time series: are CUDA-core pipes (FMA/ALU) idle while the tensor pipe works?
# usage: python analyze.py out/nsys_bs.sqlite  -> prints tables, writes out/*.png and out/summary.csv
import sys, re, sqlite3, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

db = sys.argv[1] if len(sys.argv) > 1 else "out/nsys_bs.sqlite"
outdir = db.rsplit("/", 1)[0]
c = sqlite3.connect(db)

WANT = {  # short name -> metric name in TARGET_INFO_GPU_METRICS (custom set cc_noalu.config)
    "tensor": "Tensor Active [Pct]",
    "fma": "FMA Inst [Pct]",
    "fmaH": "FMAHeavy Active [Pct]",
    "fmaL": "FMALite Active [Pct]",
    "xu": "XU Inst [Pct]",
    "issue": "SM Issue [Pct]",
    "regs": "CS Registers [Pct]",
    "warps": "CS Warps [Pct]",
    "sm_act": "SMs Active [Pct]",
}
names = dict(c.execute("select distinct metricName, metricId from TARGET_INFO_GPU_METRICS").fetchall())
ids = {k: names[v] for k, v in WANT.items() if v in names}
missing = [k for k in WANT if k not in ids]
if missing: print("missing metrics:", missing)
q = "select timestamp, metricId, value from GPU_METRICS where metricId in (%s)" % ",".join(map(str, ids.values()))
m = pd.read_sql(q, c).pivot_table(index="timestamp", columns="metricId", values="value", aggfunc="first")
m = m.rename(columns={v: k for k, v in ids.items()}).sort_index().dropna()
cols = [k for k in WANT if k in m.columns]
dt_us = np.median(np.diff(m.index.values)) / 1e3
print(f"{len(m)} samples, period {dt_us:.1f} us")

# kernels + categories
k = pd.read_sql("""select k.start, k.end, s.value as name, k.registersPerThread as regs,
                   k.blockX*k.blockY*k.blockZ as threads, k.gridX*k.gridY*k.gridZ as ctas
                   from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.demangledName order by k.start""", c)
def short(n):
    mm = re.search(r"(cutlass_\w+)", n) or re.search(r"(gemvx::kernel<[^>]{0,0}|splitKreduce_kernel|\w+)\s*[<(]", n)
    if "gemvx" in n: return "cublas_gemvx" + ("_" + re.search(r"\(int\)(\d+)", n).group(1) if re.search(r"\(int\)(\d+)", n) else "")
    return mm.group(1) if mm else n[:60]
k["name"] = k["name"].map(short)
def cat(n):
    n = n.lower()
    if re.search(r"attn|attention|flash|fmha|paged|mha|decode_kernel|prefill_kernel|batchprefill|batchdecode", n): return "attention"
    if "gemv" in n: return "gemv_cudacore"
    if re.search(r"gemm|nvjet|cutlass|xmma|matmul|wgmma|hmma|splitk", n): return "gemm_tc"
    if re.search(r"norm", n): return "norm"
    return "other"
k["cat"] = k["name"].map(cat)
nv = pd.read_sql("select start, end, text from NVTX_EVENTS where text like 'bs=%' order by start", c)

# assign each sample to the kernel running at its timestamp (samples cover [t-dt, t]; use midpoint)
ts = m.index.values - int(dt_us * 500)
i = np.searchsorted(k["start"].values, ts, side="right") - 1
ok = (i >= 0) & (ts < k["end"].values[np.clip(i, 0, None)])
m["cat"] = np.where(ok, k["cat"].values[np.clip(i, 0, None)], "idle")
m["kern"] = np.where(ok, k["name"].values[np.clip(i, 0, None)], "")
m["bs"] = None
first = nv.start.min()
if not (nv.text == "bs=1").any():  # bs=1 NVTX range was lost at capture start: everything before bs=4 minus the 0.5 s gap
    nv = pd.concat([pd.DataFrame([dict(start=k.start.min(), end=first - 400_000_000, text="bs=1")]), nv])
for _, r in nv.iterrows():
    m.loc[(m.index >= r.start) & (m.index <= r.end), "bs"] = r.text
m = m[m["bs"].notna()]

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
# 1) time share + mean metrics per batch size x category
g = m.groupby(["bs", "cat"], sort=False)
tab = g[cols].mean().round(1)
tab.insert(0, "time%", (g.size() / m.groupby("bs").size().reindex(tab.index.get_level_values(0)).values * 100).round(1))
print("\n=== mean metric (% of peak) per batch size and kernel category ==="); print(tab)
tab.to_csv(f"{outdir}/summary.csv")

# 2) correlation in time (busy samples only) and "tensor busy while CUDA cores idle"
rows = []
for bs, d in m.groupby("bs", sort=False):
    a = d[d["sm_act"] > 5] if "sm_act" in d else d
    tb = a[a["tensor"] >= 30]
    rows.append(dict(bs=bs, samples=len(a),
        r_tensor_fma=a["tensor"].corr(a["fma"]), r_tensor_fmaH=a["tensor"].corr(a["fmaH"]),
        r_tensor_issue=a["tensor"].corr(a["issue"]), r_tensor_regs=a["tensor"].corr(a["regs"]) if "regs" in a else np.nan,
        tensor_busy_pct=100 * len(tb) / max(len(a), 1),
        fma_when_tensor_busy=tb["fma"].mean(), fmaH_when_tensor_busy=tb["fmaH"].mean(),
        fma_lt5_when_tensor_busy_pct=100 * (tb["fma"] < 5).mean() if len(tb) else np.nan,
        regs_when_tensor_busy=tb["regs"].mean() if "regs" in tb else np.nan))
corr = pd.DataFrame(rows).round(2)
print("\n=== correlation over time (samples with SMs active) ==="); print(corr.to_string(index=False))
corr.to_csv(f"{outdir}/correlation.csv", index=False)

# 3) top kernels per batch size: registers/thread and mean pipe usage during them
print("\n=== top GEMM/attention kernels per batch size ===")
for bs, d in m.groupby("bs", sort=False):
    t = d[d.cat.isin(["gemm_tc", "gemv_cudacore", "attention"])].groupby("kern")[cols].agg("mean").round(1)
    t.insert(0, "time%", (d[d.cat.isin(["gemm_tc", "gemv_cudacore", "attention"])].groupby("kern").size() / len(d) * 100).round(1))
    kr = k.groupby("name").agg(regs_thr=("regs", "max"), thr_blk=("threads", "max"))
    t = t.join(kr).sort_values("time%", ascending=False).head(6)
    t.index = [s[:60] for s in t.index]
    print(f"-- {bs}"); print(t)

# 4) plots: time series window (middle of each batch range, ~30 decode-step-sized slice) + scatter
order = list(dict.fromkeys(m["bs"]))
fig, axs = plt.subplots(len(order), 1, figsize=(14, 2.6 * len(order)), squeeze=False)
for ax, bs in zip(axs[:, 0], order):
    d = m[m.bs == bs]; mid = d.index[len(d) // 2]; w = d[(d.index >= mid) & (d.index < mid + 60e6)]  # 60 ms
    x = (w.index - w.index[0]) / 1e6
    for col, lab, st in [("tensor", "Tensor pipe active", "-"), ("fma", "FMA pipe", "-"), ("fmaH", "FMA-heavy pipe active", "-"),
                         ("issue", "SM issue", ":"), ("regs", "CS regs allocated", "--")]:
        if col in w: ax.plot(x, w[col], st, lw=1, label=lab)
    for cc, colr in [("gemm_tc", "#cfe8cf"), ("gemv_cudacore", "#d6dcf5"), ("attention", "#f5d5c8")]:
        ax.fill_between(x, 0, 100, where=(w.cat == cc).values, color=colr, step="mid", lw=0)
    ax.set_ylim(0, 100); ax.set_ylabel("% of peak"); ax.set_title(f"{bs}: 60 ms mid-run (green = tensor-core GEMM, blue = CUDA-core GEMV, orange = attention)", fontsize=9)
axs[0, 0].legend(ncol=5, fontsize=8, loc="upper right"); axs[-1, 0].set_xlabel("ms")
fig.tight_layout(); fig.savefig(f"{outdir}/timeseries.png", dpi=110)

fig, axs = plt.subplots(1, len(order), figsize=(3.2 * len(order), 3.2), squeeze=False, sharey=True)
for ax, bs in zip(axs[0], order):
    d = m[(m.bs == bs) & (m.sm_act > 5)]
    ax.scatter(d["tensor"], d["fma"], s=2, alpha=.3, label="FMA"); ax.scatter(d["tensor"], d["fmaH"], s=2, alpha=.3, label="FMA-heavy")
    ax.set_title(bs, fontsize=9); ax.set_xlabel("tensor pipe %"); ax.set_xlim(0, 100)
axs[0, 0].set_ylabel("CUDA-core pipe %"); axs[0, 0].legend(fontsize=8, markerscale=4)
fig.tight_layout(); fig.savefig(f"{outdir}/scatter.png", dpi=110)
print(f"\nwrote {outdir}/summary.csv correlation.csv timeseries.png scatter.png")
