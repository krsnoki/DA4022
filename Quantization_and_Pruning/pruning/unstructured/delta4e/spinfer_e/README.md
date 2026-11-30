# SpInfer-E: SpInfer + DELTA4-E's lossless exponent codebook

SpInfer's TCA-BME SpMM kernel (EuroSys'25, https://github.com/xxyux/SpInfer, Apache License 2.0, see `LICENSE`)
with its 16-bit values replaced by our 12-bit exponent-codebook values (DELTA4E.md §5.10). The files
`SpMM_Kernel.cuh`, `SpMM_API.cu`, `MatMulUtilities.cuh`, `MMA_PTX.cuh`, `AsyncCopy_PTX.cuh`, `Reduction_Kernel.cuh`,
`TilingConfig.h` and `spmm_test_utils.h` are SpInfer's (Copyright 2025 The SpInfer Authors; modified where marked).
`SpMM_E.cuh` (the SpInfer-E kernel) and `bench_spinfer_e.cu` (harness: encoder, flushed timing, exactness check) are ours,
built on SpInfer's code.

Build: `nvcc -O3 -std=c++17 -maxrregcount=255 --use_fast_math -gencode arch=compute_120,code=sm_120 bench_spinfer_e.cu -o bench_spinfer_e -lcublas -lcusparse`
Run: `python3 export_mats.py` (exports real pruned layer-17 matrices as fp16), then `python3 run_spinfer_e.py`.
`MAX2304=1` applies our fix for SpInfer's shared-memory overlap bug on real weights (DELTA4E.md §9).
