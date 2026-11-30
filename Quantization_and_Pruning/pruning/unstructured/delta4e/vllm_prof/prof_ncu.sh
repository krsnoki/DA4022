#!/bin/bash
# Run as root on gpu01. ncu per-kernel metrics for the GEMM / GEMV / attention kernels of Gemma 4 31B in vLLM.
# One vLLM process per batch size; NVTX range "bs=N" + launch-skip lands in decode steps (past the prefill).
# Extra job "prefill32": first matching launches of bs=32 = prefill GEMMs.
export PATH=/data/vllm-latest/venv/bin:/usr/local/cuda-13.3/bin:$PATH
export CUDA_VISIBLE_DEVICES=GPU-6bffa730-a2f4-8f63-f468-12f56ef57193
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
cd /home/user/project/vllm_prof; mkdir -p out/ncu
P="pipe_alu pipe_aluheavy pipe_fma pipe_fmaheavy pipe_fmalite pipe_tensor pipe_tensor_subpipe_hmma pipe_shared pipe_lsu pipe_uniform pipe_xu"
M=""; for p in alu fma fmaheavy fmalite tensor tensor_subpipe_hmma aluheavy; do M="$M,sm__pipe_${p}_cycles_active.avg.pct_of_peak_sustained_active"; done
for p in alu fma fmaheavy fmalite tensor lsu uniform xu; do M="$M,sm__inst_executed_pipe_${p}.sum"; done
M="${M#,},sm__inst_executed.sum,launch__registers_per_thread,launch__occupancy_limit_registers,sm__warps_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum"
for st in long_scoreboard math_pipe_throttle mio_throttle short_scoreboard wait barrier; do M="$M,smsp__warp_issue_stalled_${st}_per_warp_active.pct"; done
run(){ tag=$1 bs=$2 skip=$3 cnt=$4
  echo "=== $tag bs=$bs skip=$skip count=$cnt $(date +%T)"
  ncu -o out/ncu/$tag -f --target-processes all --nvtx --nvtx-include "bs=$bs/" \
      -k "regex:cutlass|gemv|gemm|unified_attention|splitK" --launch-skip $skip --launch-count $cnt \
      --clock-control none --graph-profiling node \
      --section SpeedOfLight --section ComputeWorkloadAnalysis --section Occupancy --section LaunchStats \
      --section WarpStateStats --metrics "$M" \
      python run_batches.py $bs 128 8 2>&1 | grep -E "==PROF==|==ERROR==|==WARNING==|bs=|Error|Traceback" | grep -v "Profiling \"" | tail -8
}
# trimmed 2026-11-22: decode only, bs 16/32/64, 20 kernels each, no PM sampling
run decode_bs16 16 700 20
run decode_bs32 32 700 20
run decode_bs64 64 700 20
echo ALLDONE $(date +%T)
