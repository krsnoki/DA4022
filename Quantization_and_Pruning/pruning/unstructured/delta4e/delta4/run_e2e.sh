#!/bin/bash
# End-to-end decode: dense vs DELTA4 (unfused and fused) for each pruned model.
M=/data/models
for s in 50 60 70; do
  run -t 1800 ~/project/delta4/e2e.py $M/Qwen3-8B-wanda-$s 100
  run -t 1800 ~/project/delta4/e2e.py $M/Qwen3-8B-wanda-$s 100 --fused
done
echo E2E_DONE
