Our additions to the SpInfer clone at `/data/baselines/SpInfer` (upstream unmodified otherwise).

- `spmm_test_flush.cu`: copy of SpInfer's `kernel_benchmark/spmm_test.cu` that zeroes a 512 MB buffer
  before every timed call (L2 flushed), median timing. Used by `delta4/headtohead*.py`.
- `build_flush.sh`: builds it. Copy both into `SpInfer/kernel_benchmark/` and run `build_flush.sh`
  after building SpInfer (`make SMS=120 CUDA_PATH=/usr/local/cuda-13.3`).

Third-party code: derived from SpInfer (Copyright 2025 The SpInfer Authors, Apache License 2.0, see `LICENSE`);
the modification is marked at the top of `spmm_test_flush.cu`.
