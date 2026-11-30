ZipGEMM (ZipServ, ASPLOS'26, https://github.com/HPMLL/ZipServ_ASPLOS26) baseline.
- `test_mm_real.cu`: copy of ZipServ's `kernel_benchmark/test_mm.cu` with one change: `--weights FILE` loads real
  row-major bf16 M x K weights instead of the synthetic matrix (whose 7 "high-frequency" exponents favour ZipGEMM),
  plus a one-line `RESULT` summary. Timing unchanged (their L2 flush before every call).
- `build.sh`: builds it against the clone at /data/baselines/ZipServ (library built with SMS=120).
- Usage: `./test_mm_real M K N SPLIT_K --weights /data/tmp/mats/dense_gateup_24576x4096.bf16`

Third-party code: `test_mm_real.cu` and `utils.h` derive from ZipServ (Copyright 2025 The ZipServ Authors,
Apache License 2.0, see `LICENSE`); modifications are marked at the top of `test_mm_real.cu`.
