#!/bin/bash
# Full-card timing vs cuBLAS + Nsight Compute "--set full" profiles of the gate+up kernels (B = 8 / 32 / 64).
#   [CUDA_VISIBLE_DEVICES=<gpu>] delta4/profile/run_fullcard.sh
# ncu needs GPU performance-counter access (root, or NVreg_RestrictProfilingToAdminUsers=0). When ncu runs as a
# different user than the one that built the extension, set PROF_SO=1: prof_kernels.py then imports the compiled
# .so read-only and never writes to the build cache.
set -uo pipefail
P="$(cd "$(dirname "$0")" && pwd)"; R=$P/reports; mkdir -p "$R"; cd "$P"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
python3 prof_kernels.py time > "$R/time_fullcard.log" 2>&1 || echo "timing failed (see log)"
for spec in "8 271142 d4ps" "32 78442 d4wp" "64 230841 d4wp"; do
  set -- $spec
  ncu --kernel-name "regex:$3" --launch-skip 2 --launch-count 1 --set full --import-source yes \
      -f -o "$R/gateup50_B$1_$2" python3 prof_kernels.py ncu $1 $2 > "$R/ncu_B$1_$2.log" 2>&1 || echo "ncu B=$1 failed (see log)"
done
echo done
