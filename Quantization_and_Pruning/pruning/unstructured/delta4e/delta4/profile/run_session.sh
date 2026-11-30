#!/bin/bash
# Full-card measurement session: correctness tests, the v2/v4/v5 benchmark, and targeted Nsight Compute counters.
#   TAG=<name> SPECS="B cfg kernelregex;..." [CUDA_VISIBLE_DEVICES=<gpu>] delta4/profile/run_session.sh
#   e.g. TAG=v5 SPECS="64 633841 d4wp;32 634442 d4wp" delta4/profile/run_session.sh
# Run on the machine with the GPU (a bare-metal card, not a MIG slice, for full-card numbers).
# ncu needs access to GPU performance counters (root, or the driver option NVreg_RestrictProfilingToAdminUsers=0).
# Logs: delta4/logs/2_tensorcore/{test_F,bench,ncu}_$TAG.log
set -u
: "${TAG:?}" "${SPECS:?}"
D="$(cd "$(dirname "$0")/.." && pwd)"
cd "$D"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
python3 test_d4tc.py F > logs/2_tensorcore/test_F_$TAG.log 2>&1
D4TC_ALL=1 python3 bench_v4.py 50 60 > logs/2_tensorcore/bench_$TAG.log 2>&1
M=gpu__time_duration.sum,smsp__inst_executed.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,smsp__pcsamp_warps_issue_stalled_barrier,smsp__pcsamp_warps_issue_stalled_wait,smsp__pcsamp_warps_issue_stalled_short_scoreboard,smsp__pcsamp_sample_count,dram__throughput.avg.pct_of_peak_sustained_elapsed
IFS=';' read -ra SP <<< "$SPECS"
for spec in "${SP[@]}"; do
  set -- $spec
  echo "== cfg $2 B=$1"
  ncu --kernel-name "regex:$3" --launch-skip 2 --launch-count 1 --metrics $M python3 profile/prof_cfg.py $1 $2 2>&1 \
    | grep -E "gpu__|smsp__|l1tex__|dram__|sm__"
done > logs/2_tensorcore/ncu_$TAG.log 2>&1
echo done
