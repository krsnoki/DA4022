#!/bin/bash
# Build our real-weights copy of ZipServ's test_mm against the ZipServ clone (built with SMS=120).
#   ZipServ: git clone https://github.com/HPMLL/ZipServ_ASPLOS26 /data/baselines/ZipServ
#            cd build && make SMS=120 CUDA_PATH=/usr/local/cuda-13.3
set -e
Z=/data/baselines/ZipServ
cd "$(dirname "$0")"
/usr/local/cuda-13.3/bin/nvcc -O3 -std=c++14 --use_fast_math -maxrregcount=255 -gencode arch=compute_120,code=sm_120 \
  -I$Z/build -I/usr/local/cuda-13.3/include test_mm_real.cu -o test_mm_real -L$Z/build -lL_API -lcublas -lcusparse \
  -Xlinker -rpath=$Z/build
echo built
