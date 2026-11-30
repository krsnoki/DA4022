#!/bin/bash
# Comparative Nsight Compute profiling of one library ("role") on one bare-metal GPU.
#   ROLE=ours|cublas|spinfer|flashllm|zipgemm [MATRIX=gateup|qkv|o|down] [BATCHES="8 64"] [CUDA_VISIBLE_DEVICES=<gpu>] run_role.sh
# Profiles Qwen3-8B layer-17 gate+up (24576 x 4096) at Wanda 50 / 60 %, batch 8 and 64, with `--set full` plus the
# tensor-pipe metrics. ncu needs GPU performance-counter access (run as root, or NVreg_RestrictProfilingToAdminUsers=0).
# Reports go to $OUT (default ./reports); role "flashllm" also profiles cuBLAS bf16, role "spinfer" also SpInfer-E.
set -u
: "${ROLE:?}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=${OUT:-$HERE/reports}; mkdir -p "$OUT"
MATS=${MATS:-/data/tmp/mats}
SPI=${SPI:-/data/baselines/SpInfer}
SPE=${SPE:-$HERE/../../../spinfer_e/bench_spinfer_e}
ZIP=${ZIP:-$HERE/../../../baselines/zipserv/test_mm_real}
export LD_LIBRARY_PATH=$SPI/build:${LD_LIBRARY_PATH:-}
EXTRA=sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_subpipe_hmma_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_tensor.sum,sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_lsu.sum,dram__bytes_read.sum,dram__bytes_write.sum
NCU="ncu --set full --metrics $EXTRA --import-source yes -f"
MATRIX=${MATRIX:-gateup}; BATCHES=${BATCHES:-"8 64"}
declare -A SHP=( [gateup]="24576 4096" [qkv]="6144 4096" [o]="4096 4096" [down]="4096 12288" )
set -- ${SHP[$MATRIX]}; M=$1; K=$2
PRE=""; [ $MATRIX != gateup ] && PRE=${MATRIX}_
LOG=$HERE/../../logs/2_tensorcore/final_compare.log
cfg_of() { grep -E "^R $1 $MATRIX $2 ours " "$LOG" | grep -oE "cfg=[0-9]+" | cut -d= -f2; }
for SP in 50 60; do for B in $BATCHES; do
  tag=${PRE}${SP}_B${B}
  case $ROLE in
  ours)
    k="d4ps|d4wp"
    $NCU --kernel-name "regex:$k" --launch-skip 2 --launch-count 1 -o "$OUT/ours_$tag" \
      python3 "$HERE/prof_ours.py" $SP $B $(cfg_of $SP $B) $MATRIX > "$OUT/ours_$tag.log" 2>&1 ;;
  cublas)
    $NCU --kernel-name "regex:gemm|gemv|xmma|cutlass|nvjet|Kernel" --launch-skip 2 --launch-count 1 \
      -o "$OUT/cublas_$tag" python3 "$HERE/prof_cublas.py" $SP $B $MATRIX > "$OUT/cublas_$tag.log" 2>&1 ;;
  spinfer)
    [ $B -lt 8 ] && continue
    f=$MATS/w${SP}_${MATRIX}_${M}x${K}.fp16
    r=$(MAX2304=1 $SPE $f $M $K $B 1,2,3,4,5,6,7 2>/dev/null | grep -oE "spinfer_us=[0-9.]+\(sk[0-9]+\) spinferE_us=[0-9.]+\(sk[0-9]+\)")
    sk1=$(echo "$r" | sed -E 's/.*spinfer_us=[0-9.]+\(sk([0-9]+)\).*/\1/'); skE=$(echo "$r" | sed -E 's/.*spinferE_us=[0-9.]+\(sk([0-9]+)\).*/\1/')
    MAX2304=1 $NCU --kernel-name "regex:^SpMM_Kernel_bitmap_v3$" --kernel-name-base function --launch-skip 2 --launch-count 1 \
      -o "$OUT/spinfer_$tag" $SPE $f $M $K $B $sk1 > "$OUT/spinfer_$tag.log" 2>&1
    MAX2304=1 $NCU --kernel-name "regex:^SpMM_Kernel_bitmap_v3E$" --kernel-name-base function --launch-skip 2 --launch-count 1 \
      -o "$OUT/spinferE_$tag" $SPE $f $M $K $B $skE > "$OUT/spinferE_$tag.log" 2>&1
    echo "spinfer sk=$sk1 spinferE sk=$skE" >> "$OUT/spinfer_$tag.log" ;;
  flashllm)
    [ $B -lt 8 ] && continue
    best=""; bt=1e9
    for sk in 1 3 5 7; do
      t=$($SPI/kernel_benchmark/spmm_test_flush $M $K $B $SP $sk 2>/dev/null | grep -oE "FlashLLM_v1.*Time/ms: *[0-9.]+" | grep -oE "[0-9.]+$")
      [ -n "$t" ] && awk "BEGIN{exit !($t < $bt)}" && { bt=$t; best=$sk; }
    done
    $NCU --kernel-name "regex:^SpMM_Kernel$" --kernel-name-base function --launch-skip 2 --launch-count 1 \
      -o "$OUT/flashllm_$tag" $SPI/kernel_benchmark/spmm_test_flush $M $K $B $SP $best > "$OUT/flashllm_$tag.log" 2>&1
    echo "flashllm sk=$best" >> "$OUT/flashllm_$tag.log" ;;
  zipgemm)
    [ $SP = 60 ] && continue          # dense method: one run per batch on the dense weights
    f=${MATS}/dense_${MATRIX}_${M}x${K}.bf16; tag=${PRE}dense_B$B; best=""; bt=1e9
    for sk in 1 2 4; do
      t=$(cd /tmp && $ZIP $M $K $B $sk --weights $f 2>/dev/null | grep -oE "zipgemm_us=[0-9.]+" | cut -d= -f2)
      [ -n "$t" ] && awk "BEGIN{exit !($t < $bt)}" && { bt=$t; best=$sk; }
    done
    (cd /tmp && $NCU --kernel-name "regex:BF16TripleBitmap_MM_Kernel" --kernel-name-base function --launch-skip 2 --launch-count 1 \
      -o "$OUT/zipgemm_$tag" $ZIP $M $K $B $best --weights $f) > "$OUT/zipgemm_$tag.log" 2>&1
    echo "zipgemm sk=$best" >> "$OUT/zipgemm_$tag.log" ;;
  esac
done; done
echo "done $ROLE $MATRIX $BATCHES" > "$OUT/done_${ROLE}_${MATRIX}"
