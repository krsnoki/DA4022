#!/bin/bash
# Profile the auxiliary kernels each library launches per call (gate+up, 50 %, batch 8 and 64), so per-call totals
# can be compared: ours = output zero-fill + fp32->bf16 cast; SpInfer / SpInfer-E / Flash-LLM / ZipGEMM = split-K reduction.
#   ROLE=ours|spinfer|flashllm|zipgemm [CUDA_VISIBLE_DEVICES=<gpu>] run_aux.sh   (same environment as run_role.sh)
set -u
: "${ROLE:?}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=${OUT:-$HERE/reports}; mkdir -p "$OUT"
MATS=${MATS:-/data/tmp/mats}
SPI=${SPI:-/data/baselines/SpInfer}
SPE=${SPE:-$HERE/../../../spinfer_e/bench_spinfer_e}
ZIP=${ZIP:-$HERE/../../../baselines/zipserv/test_mm_real}
export LD_LIBRARY_PATH=$SPI/build:${LD_LIBRARY_PATH:-}
Q="ncu --metrics gpu__time_duration.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum -f --csv --page raw"
sk_of() { grep -oE "$2 sk=[0-9]+" "$OUT/$1" 2>/dev/null | grep -oE "[0-9]+$" | head -1; }
for B in 8 64; do
  tag=50_B$B
  case $ROLE in
  ours)
    cfg=271133; [ $B = 64 ] && cfg=633841
    PROF_RANGE=1 $Q --profile-from-start off python3 "$HERE/prof_ours.py" 50 $B $cfg > "$OUT/aux_ours_$tag.csv" 2>&1 ;;
  spinfer)
    f=$MATS/w50_gateup_24576x4096.fp16
    s1=$(sk_of spinfer_$tag.log spinfer); sE=$(sk_of spinfer_$tag.log spinferE)
    MAX2304=1 $Q --kernel-name "regex:SplitK_Reduction" --launch-skip 2 --launch-count 1 $SPE $f 24576 4096 $B ${s1:-1} > "$OUT/aux_spinfer_$tag.csv" 2>&1
    echo "sk=${s1:-1} (spinfer), ${sE:-1} (spinferE)" >> "$OUT/aux_spinfer_$tag.csv" ;;
  flashllm)
    s=$(sk_of flashllm_$tag.log flashllm)
    $Q --kernel-name "regex:SplitK_Reduction" --launch-skip 2 --launch-count 1 $SPI/kernel_benchmark/spmm_test_flush 24576 4096 $B 50 ${s:-1} \
       > "$OUT/aux_flashllm_$tag.csv" 2>&1
    echo "sk=${s:-1}" >> "$OUT/aux_flashllm_$tag.csv" ;;
  zipgemm)
    s=$(sk_of zipgemm_dense_B$B.log zipgemm)
    (cd /tmp && $Q --kernel-name "regex:SplitK_Reduction_BF16" --launch-skip 2 --launch-count 1 $ZIP 24576 4096 $B ${s:-1} \
       --weights $MATS/dense_gateup_24576x4096.bf16) > "$OUT/aux_zipgemm_B$B.csv" 2>&1
    echo "sk=${s:-1}" >> "$OUT/aux_zipgemm_B$B.csv" ;;
  esac
done
echo "aux done $ROLE" > "$OUT/done_aux_$ROLE"
