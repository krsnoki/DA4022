# Find "decompression windows": tensor pipe working, CUDA-core (FMA) pipes idle, register file / warp slots partly free.
# usage: python find_windows.py out/nsys_bs.sqlite  -> out/windows.csv, out/windows_*.png, printed summary
import sys, re, sqlite3, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

db = sys.argv[1] if len(sys.argv) > 1 else "out/nsys_bs.sqlite"
outdir = db.rsplit("/", 1)[0]
T_MIN, FMA_MAX, REG_MAX = 10.0, 5.0, 50.0  # tensor >= 10 %, FMA & FMA-heavy <= 5 %, registers allocated <= 50 %
c = sqlite3.connect(db)
W = {"tensor": "Tensor Active [Pct]", "fma": "FMA Inst [Pct]", "fmaH": "FMAHeavy Active [Pct]",
     "regs": "CS Registers [Pct]", "warps": "CS Warps [Pct]", "issue": "SM Issue [Pct]", "sm_act": "SMs Active [Pct]"}
names = dict(c.execute("select distinct metricName, metricId from TARGET_INFO_GPU_METRICS").fetchall())
ids = {k: names[v] for k, v in W.items()}
m = pd.read_sql("select timestamp, metricId, value from GPU_METRICS where metricId in (%s)" % ",".join(map(str, ids.values())), c)
m = m.pivot_table(index="timestamp", columns="metricId", values="value", aggfunc="first").rename(columns={v: k for k, v in ids.items()}).sort_index().dropna()
dt = int(np.median(np.diff(m.index.values)))

k = pd.read_sql("""select k.start, k.end, d.value as name, k.registersPerThread as rpt, k.blockX*k.blockY*k.blockZ as thr,
                   k.staticSharedMemory + k.dynamicSharedMemory as smem, k.gridX*k.gridY*k.gridZ as ctas
                   from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds d on d.id = k.demangledName order by k.start""", c)
def short(n):
    if "gemvx" in n: return "cublas_gemvx"
    mm = re.search(r"(cutlass_\w+)", n) or re.search(r"(\w+)\s*[<(]", n)
    return mm.group(1) if mm else n[:50]
k["name"] = k["name"].map(short)
nv = pd.read_sql("select start, end, text from NVTX_EVENTS where text like 'bs=%' order by start", c)
if not (nv.text == "bs=1").any():
    nv = pd.concat([pd.DataFrame([dict(start=k.start.min(), end=nv.start.min() - 400_000_000, text="bs=1")]), nv])

ts = m.index.values - dt // 2
i = np.searchsorted(k.start.values, ts, side="right") - 1
ok = (i >= 0) & (ts < k.end.values[np.clip(i, 0, None)])
ii = np.clip(i, 0, None)
for col in ["name", "rpt", "thr", "smem", "ctas"]:
    m[col] = np.where(ok, k[col].values[ii], None)
m["bs"] = None
for _, r in nv.iterrows():
    m.loc[(m.index >= r.start) & (m.index <= r.end), "bs"] = r.text
m = m[m.bs.notna()].copy()
m["win"] = (m.tensor >= T_MIN) & (m.fma <= FMA_MAX) & (m.fmaH <= FMA_MAX) & (m.regs <= REG_MAX)

# contiguous runs of window samples (same batch size, consecutive samples)
idx = m.index.values
brk = (~m.win.values) | np.r_[True, np.diff(idx) > 1.5 * dt] | np.r_[True, m.bs.values[1:] != m.bs.values[:-1]]
run_id = np.cumsum(brk)
runs = m[m.win].assign(run=run_id[m.win.values]).groupby("run").agg(
    bs=("bs", "first"), t0=("tensor", lambda s: s.index[0]), n=("tensor", "size"),
    tensor=("tensor", "mean"), fma=("fma", "mean"), fmaH=("fmaH", "mean"), regs=("regs", "mean"), warps=("warps", "mean"),
    kernels=("name", lambda s: ",".join(sorted(set(x[:40] for x in s if isinstance(x, str))))))
runs["dur_us"] = runs.n * dt / 1e3

rows = []
for bs, d in m.groupby("bs", sort=False):
    busy = d[d.sm_act > 5]; gem = d[d.name.fillna("").str.contains("cutlass")]
    r = runs[runs.bs == bs]
    rows.append(dict(bs=bs, window_pct_of_busy=100 * d.win.sum() / max(len(busy), 1),
                     window_pct_of_tc_gemm=100 * gem.win.sum() / max(len(gem), 1),
                     n_windows=len(r), median_us=r.dur_us.median(), longest_us=r.dur_us.max(),
                     tensor=d[d.win].tensor.mean(), fma=d[d.win].fma.mean(), regs_alloc=d[d.win].regs.mean(),
                     free_regs_per_SM=(100 - d[d.win].regs.mean()) / 100 * 65536, warps=d[d.win].warps.mean()))
summ = pd.DataFrame(rows).round(1)
pd.set_option("display.width", 250)
print(f"window = tensor >= {T_MIN}%, FMA & FMA-heavy <= {FMA_MAX}%, registers allocated <= {REG_MAX}%  (sample {dt/1e3:.0f} us)")
print(summ.to_string(index=False))

# kernels inside windows: how much of each kernel's time is a window + its static resources
kt = m[m.name.notna()].groupby(["bs", "name"]).agg(samples=("win", "size"), win_pct=("win", "mean"), tensor=("tensor", "mean"),
        fma=("fma", "mean"), regs=("regs", "mean"), rpt=("rpt", "max"), thr=("thr", "max"), smem_B=("smem", "max"))
kt["win_pct"] *= 100
kt = kt[kt.samples >= 20].sort_values(["bs", "samples"], ascending=[True, False]).round(1)
print("\n=== per kernel (>= 20 samples): % of its time that is a window, regs/thread, threads/block, shared mem/block ===")
for bs, d in kt.groupby(level=0, sort=False):
    print(f"-- {bs}"); print(d.droplevel(0).head(8).to_string())
summ.to_csv(f"{outdir}/windows_summary.csv", index=False); kt.to_csv(f"{outdir}/windows_kernels.csv")
runs.sort_values("dur_us", ascending=False).to_csv(f"{outdir}/windows_list.csv")

# zoomed plot: one decode step slice (~3 ms) per batch size, windows shaded
order = list(dict.fromkeys(m.bs))
fig, axs = plt.subplots(len(order), 1, figsize=(14, 2.5 * len(order)), squeeze=False)
for ax, bs in zip(axs[:, 0], order):
    d = m[m.bs == bs]; r = runs[(runs.bs == bs)]
    t0 = r.sort_values("dur_us").iloc[len(r) // 2].t0 if len(r) else d.index[len(d) // 2]  # around a median window
    w = d[(d.index >= t0 - 1.5e6) & (d.index < t0 + 1.5e6)]; x = (w.index - t0) / 1e3
    ax.fill_between(x, 0, 100, where=w.win.values, color="#ffe9a8", step="mid", lw=0, label="decompression window")
    ax.plot(x, w.tensor, lw=1.2, label="tensor pipe"); ax.plot(x, w.fma, lw=1, label="FMA pipe"); ax.plot(x, w.fmaH, lw=1, label="FMA-heavy")
    ax.plot(x, w.regs, "--", lw=1, label="registers allocated"); ax.plot(x, w.warps, ":", lw=1, label="warp slots used")
    ax.set_ylim(0, 100); ax.set_title(f"{bs}: 3 ms around a typical window", fontsize=9); ax.set_ylabel("% of peak")
axs[0, 0].legend(ncol=6, fontsize=8, loc="upper right"); axs[-1, 0].set_xlabel("µs")
fig.tight_layout(); fig.savefig(f"{outdir}/windows_zoom.png", dpi=110)
print(f"\nwrote {outdir}/windows_summary.csv windows_kernels.csv windows_list.csv windows_zoom.png")
