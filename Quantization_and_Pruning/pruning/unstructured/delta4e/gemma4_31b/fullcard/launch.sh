#!/bin/bash
# Run one full-card Gemma job in the background; writes logs/<name>.log and the marker logs/done_<name>.
#   [CUDA_VISIBLE_DEVICES=<gpu>] gemma4_31b/fullcard/launch.sh NAME script.py args...
# Run on the machine with the GPU (bare-metal card: the dense 31B model needs ~57 GiB).
N=$1; shift
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D"
rm -f logs/done_$N
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
setsid nohup bash -c "python3 $* > logs/$N.log 2>&1; touch logs/done_$N" < /dev/null > /dev/null 2>&1 &
echo "started $N (log: $D/logs/$N.log)"
