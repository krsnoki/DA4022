# Registers / warp slots free vs tensor-pipe activity (from nsys GPU metrics), per batch size.
import sqlite3, numpy as np, pandas as pd
c = sqlite3.connect("out/nsys_bs.sqlite")
W = {"tensor": "Tensor Active [Pct]", "fma": "FMA Inst [Pct]", "regs": "CS Registers [Pct]", "warps": "CS Warps [Pct]", "sm": "SMs Active [Pct]"}
names = dict(c.execute("select distinct metricName, metricId from TARGET_INFO_GPU_METRICS").fetchall())
ids = {k: names[v] for k, v in W.items()}
m = pd.read_sql("select timestamp, metricId, value from GPU_METRICS where metricId in (%s)" % ",".join(map(str, ids.values())), c)
m = m.pivot_table(index="timestamp", columns="metricId", values="value", aggfunc="first").rename(columns={v: k for k, v in ids.items()}).dropna()
nv = pd.read_sql("select start, end, text from NVTX_EVENTS where text like 'bs=%' order by start", c)
kmin = c.execute("select min(start) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
nv = pd.concat([pd.DataFrame([dict(start=kmin, end=nv.start.min() - 400_000_000, text="bs=1")]), nv])
m["bs"] = None
for _, r in nv.iterrows(): m.loc[(m.index >= r.start) & (m.index <= r.end), "bs"] = r.text
m = m[m.bs.notna() & (m.sm > 5)]
m["state"] = pd.cut(m.tensor, [-1, 2, 10, 40, 70, 101], labels=["tensor idle (<2%)", "tensor 2-10%", "waiting (10-40%)", "40-70%", "churning (>70%)"])
g = m.groupby(["bs", "state"], observed=True, sort=False)
t = pd.DataFrame({"time%": g.size() / m.groupby("bs").size() * 100, "tensor": g.tensor.mean(), "fma": g.fma.mean(),
                  "regs_alloc%": g.regs.mean(), "free_regs/SM": (100 - g.regs.mean()) / 100 * 65536,
                  "free_KB/SM": (100 - g.regs.mean()) / 100 * 256, "warps_used%": g.warps.mean(),
                  "free_warp_slots/SM": (100 - g.warps.mean()) / 100 * 48}).round(1)
order = ["tensor idle (<2%)", "tensor 2-10%", "waiting (10-40%)", "40-70%", "churning (>70%)"]
t = t.reset_index(); t["state"] = pd.Categorical(t.state, order); t = t.sort_values(["bs", "state"], key=lambda s: s.str.extract(r"(\d+)")[0].astype(int) if s.name == "bs" else s)
pd.set_option("display.width", 250); print(t.to_string(index=False))
