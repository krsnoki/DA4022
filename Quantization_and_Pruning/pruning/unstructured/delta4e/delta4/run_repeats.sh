#!/bin/bash
# Repeat runs for variance: SpMV benchmarks (2 more runs each = 3 with the first) and
# end-to-end CUDA-graph decode (5 repeats per model, fused DELTA4).
cd ~/project/delta4
for i in 1 2; do
  run -t 3000 bench_spmv.py qwen rep$i  > bench_qwen_rep$i.log 2>&1
  run -t 3000 bench_spmv.py random rep$i > bench_random_rep$i.log 2>&1
done
for s in 50 60 70; do
  run -t 2400 e2e.py /data/models/Qwen3-8B-wanda-$s 100 --fused --repeats=5
done
echo REPEATS_DONE
