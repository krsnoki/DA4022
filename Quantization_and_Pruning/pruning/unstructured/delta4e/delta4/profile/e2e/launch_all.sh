#!/bin/bash
# Run the end-to-end study on 4 bare-metal GPUs in parallel (run as the project owner on the GPU node):
#   GPUS="uuid_A uuid_B uuid_C uuid_D" launch_all.sh
#   A: per-call GPU time, ours + cuBLAS (nsys + NVTX)    B: SpInfer + SpInfer-E (nsys)
#   C: Flash-LLM, then ZipGEMM (nsys)                    D: end to end: tokens/s (CUDA graphs) + per-operation breakdown
set -u
: "${GPUS:?}"
H="$(cd "$(dirname "$0")" && pwd)"; O=$H/out; mkdir -p "$O"; D4="$(cd "$H/../.." && pwd)"
set -- $GPUS
export OMP_NUM_THREADS=8 PATH=/usr/local/cuda-13.3/bin:$PATH
run() { G=$1; shift; setsid nohup env CUDA_VISIBLE_DEVICES=$G bash -c "$*" < /dev/null > /dev/null 2>&1 & }
run $1 "cd $H && nsys profile --trace=cuda,nvtx -f true -o $O/percall_py python3 percall_py.py > $O/percall_py.log 2>&1; \
        nsys stats -r nvtx_kern_sum:base --format csv -o $O/percall_py $O/percall_py.nsys-rep >> $O/percall_py.log 2>&1; touch $O/done_A"
run $2 "cd $H && LIB=spinfer ./percall_cpp.sh > $O/cpp_spinfer.log 2>&1; touch $O/done_B"
run $3 "cd $H && LIB=flashllm ./percall_cpp.sh > $O/cpp_flashllm.log 2>&1; LIB=zipgemm ./percall_cpp.sh > $O/cpp_zipgemm.log 2>&1; touch $O/done_C"
run $4 "cd $D4 && for sp in 50 60; do python3 e2e_tc.py /data/models/Qwen3-8B-wanda-\$sp --fmt fast2p > $O/e2e_tc_\$sp.log 2>&1; \
        python3 $H/e2e_breakdown.py /data/models/Qwen3-8B-wanda-\$sp --json $O/breakdown_\$sp.json > $O/breakdown_\$sp.log 2>&1; done; touch $O/done_D"
echo "launched 4 job lists; markers: $O/done_{A,B,C,D}"
