#!/bin/bash
# usage: cfgtest.sh <metric-set> [freq]   -> runs a bf16 GEMM loop under nsys GPU metrics, prints per-metric avg/max
export CUDA_VISIBLE_DEVICES=GPU-6bffa730-a2f4-8f63-f468-12f56ef57193
cd /tmp
/usr/local/cuda-13.3/bin/nsys profile -o /tmp/cfgtest --force-overwrite=true -t cuda --sample=none --cpuctxsw=none \
  --gpu-metrics-devices=cuda-visible --gpu-metrics-set=$1 --gpu-metrics-frequency=${2:-10000} \
  /data/vllm-latest/venv/bin/python -c "import torch;a=torch.randn(8192,8192,device='cuda',dtype=torch.bfloat16);[a@a for _ in range(300)];torch.cuda.synchronize()" >/dev/null 2>&1
/usr/local/cuda-13.3/bin/nsys export --type sqlite --force-overwrite=true -o /tmp/cfgtest.sqlite /tmp/cfgtest.nsys-rep >/dev/null 2>&1
python3 - <<'PY'
import sqlite3;c=sqlite3.connect("/tmp/cfgtest.sqlite")
print(c.execute("select count(*),(max(timestamp)-min(timestamp))/1e9 from GPU_METRICS").fetchall())
for r in c.execute("select m.metricName, round(avg(g.value),2), max(g.value) from GPU_METRICS g join (select distinct metricId,metricName from TARGET_INFO_GPU_METRICS) m using(metricId) group by m.metricName"):
    print(r)
for r in c.execute("select substr(text,1,90) from DIAGNOSTIC_EVENT where text like '%Metric%'"): print(r)
PY
