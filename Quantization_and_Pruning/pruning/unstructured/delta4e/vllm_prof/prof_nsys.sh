#!/bin/bash
# Run as root on gpu01. nsys timeline + GPU metrics (gb20x-top: tensor / FMA / ALU pipes, registers, warps, DRAM).
set -x
export PATH=/data/vllm-latest/venv/bin:/usr/local/cuda-13.3/bin:$PATH
export CUDA_VISIBLE_DEVICES=GPU-6bffa730-a2f4-8f63-f468-12f56ef57193
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
cd /home/user/project/vllm_prof
mkdir -p out
nsys profile -o out/${TAG:-nsys_bs} --force-overwrite=true \
  -t cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop \
  --gpu-metrics-devices=cuda-visible --gpu-metrics-set=${MSET:-file:/home/user/project/vllm_prof/cc_vs_tc.config} --gpu-metrics-frequency=${FREQ:-50000} \
  python run_batches.py ${BSS:-1,4,16,32,64} ${IN:-128} ${OUT:-128}
echo EXIT $?
