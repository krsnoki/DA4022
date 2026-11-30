#!/bin/bash
# GPU-only time per call for SpInfer, SpInfer-E, Flash-LLM and ZipGEMM with nsys (real clocks, kernels only, no host
# overhead), all four Qwen3-8B layer-17 matrices, batch 1 (ZipGEMM only) / 8 / 16 / 32 / 64, best split-K per shape.
#   LIB=spinfer|flashllm|zipgemm [CUDA_VISIBLE_DEVICES=<gpu>] percall_cpp.sh      -> out/<lib>_<sp>_<k>_N<n>.csv
set -u
: "${LIB:?}"
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT=$HERE/out; mkdir -p "$OUT"
MATS=${MATS:-/data/tmp/mats}
SPI=${SPI:-/data/baselines/SpInfer}
SPE=$HERE/../../../spinfer_e/bench_spinfer_e
ZIP=$HERE/../../../baselines/zipserv/test_mm_real
export LD_LIBRARY_PATH=$SPI/build:${LD_LIBRARY_PATH:-}
NSYS=nsys
declare -A SHAPE=( [qkv]="6144 4096" [o]="4096 4096" [gateup]="24576 4096" [down]="4096 12288" )
# keep the full kernel + memset trace: flushed_percall.py later keeps only calls that directly follow a cache flush
stats() { $NSYS stats -r cuda_gpu_trace:base --format csv -o "$2" "$1.nsys-rep" > /dev/null 2>&1; rm -f "$1.nsys-rep" "$1.sqlite"; }
# reuse a split-K found by an earlier run of this shape (file name ..._sk<n>_...), else search
known_sk() { ls "$OUT"/$1_sk*_cuda_gpu_* 2>/dev/null | head -1 | sed -E 's/.*_sk([0-9]+)_cuda.*/\1/'; }
for k in qkv o gateup down; do
  set -- ${SHAPE[$k]}; M=$1; K=$2
  case $LIB in
  spinfer)
    for sp in 50 60; do for N in 8 16 32 64; do
      f=$MATS/w${sp}_${k}_${M}x${K}.fp16; tag=${sp}_${k}_N$N
      [ -f "$OUT/spinfer_$tag.skip" ] && continue
      s1=$(known_sk spinfer_$tag); sE=$(known_sk spinferE_$tag); [ -n "$s1" ] && [ -z "$sE" ] && sE=$s1
      if [ -z "$s1" ]; then
        r=$(MAX2304=1 $SPE $f $M $K $N 1,2,3,4,5,6,7 2>/dev/null | grep RESULT)
        [ -z "$r" ] && { echo "cannot run" > "$OUT/spinfer_$tag.skip"; continue; }
        s1=$(echo "$r" | sed -E 's/.*spinfer_us=[0-9.]+\(sk([0-9]+)\).*/\1/'); sE=$(echo "$r" | sed -E 's/.*spinferE_us=[0-9.]+\(sk([0-9]+)\).*/\1/')
      fi
      MAX2304=1 $NSYS profile --trace=cuda -f true -o "$OUT/tmp_s_$tag" $SPE $f $M $K $N $s1 > /dev/null 2>&1; stats "$OUT/tmp_s_$tag" "$OUT/spinfer_${tag}_sk$s1"
      if [ "$sE" != "$s1" ]; then
        MAX2304=1 $NSYS profile --trace=cuda -f true -o "$OUT/tmp_e_$tag" $SPE $f $M $K $N $sE > /dev/null 2>&1; stats "$OUT/tmp_e_$tag" "$OUT/spinferE_${tag}_sk$sE"
      fi
    done; done ;;
  flashllm)
    for sp in 50 60; do for N in 8 16 32 64; do
      tag=${sp}_${k}_N$N; best=$(known_sk flashllm_$tag); bt=1e9
      [ -z "$best" ] && for sk in 1 3 5 7; do
        t=$($SPI/kernel_benchmark/spmm_test_flush $M $K $N $sp $sk 2>/dev/null | grep -oE "FlashLLM_v1.*Time/ms: *[0-9.]+" | grep -oE "[0-9.]+$")
        [ -n "$t" ] && awk "BEGIN{exit !($t < $bt)}" && { bt=$t; best=$sk; }
      done
      $NSYS profile --trace=cuda -f true -o "$OUT/tmp_f_$tag" $SPI/kernel_benchmark/spmm_test_flush $M $K $N $sp $best > /dev/null 2>&1
      stats "$OUT/tmp_f_$tag" "$OUT/flashllm_${tag}_sk$best"
    done; done ;;
  zipgemm)
    for N in 1 8 16 32 64; do
      f=$MATS/dense_${k}_${M}x${K}.bf16; tag=dense_${k}_N$N; best=$(known_sk zipgemm_$tag); bt=1e9
      [ -z "$best" ] && for sk in 1 2 4; do
        t=$(cd /tmp && $ZIP $M $K $N $sk --weights $f 2>/dev/null | grep -oE "zipgemm_us=[0-9.]+" | cut -d= -f2)
        [ -n "$t" ] && awk "BEGIN{exit !($t < $bt)}" && { bt=$t; best=$sk; }
      done
      (cd /tmp && $NSYS profile --trace=cuda -f true -o "$OUT/tmp_z_$tag" $ZIP $M $K $N $best --weights $f > /dev/null 2>&1)
      stats "$OUT/tmp_z_$tag" "$OUT/zipgemm_${tag}_sk$best"
    done ;;
  esac
done
echo "done $LIB" > "$OUT/done_cpp_$LIB"
