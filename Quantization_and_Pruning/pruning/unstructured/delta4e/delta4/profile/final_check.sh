#!/bin/bash
# Default-build check: correctness tests + quick speed check of the best fast2p configs.
#   [CUDA_VISIBLE_DEVICES=<gpu>] delta4/profile/final_check.sh
D="$(cd "$(dirname "$0")/.." && pwd)"
cd "$D"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
python3 test_d4tc.py F > logs/2_tensorcore/test_F_main_v5.log 2>&1
python3 tools/check_v2_speed.py > logs/2_tensorcore/check_speed_main_v5.log 2>&1
echo done
