
#### dense: GPU time per decode step by operation (ms; share of the step)

| operation | B=1 | B=4 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| embed | 0.002 (0%) | 0.002 (0%) | 0.005 (0%) | 0.002 (0%) | 0.002 (0%) |
| norm | 0.721 (5%) | 0.948 (7%) | 1.235 (8%) | 1.245 (7%) | 1.328 (6%) |
| qkv | 1.483 (11%) | 1.603 (11%) | 1.650 (10%) | 1.808 (10%) | 1.862 (9%) |
| qk_norm | 0.705 (5%) | 0.721 (5%) | 0.747 (5%) | 0.762 (4%) | 0.797 (4%) |
| o_proj | 0.923 (7%) | 0.920 (6%) | 0.923 (6%) | 1.052 (6%) | 0.990 (5%) |
| gateup | 4.971 (36%) | 5.234 (36%) | 5.481 (34%) | 6.118 (33%) | 6.275 (29%) |
| act | 0.048 (0%) | 0.049 (0%) | 0.049 (0%) | 0.058 (0%) | 0.064 (0%) |
| down | 2.563 (19%) | 2.564 (18%) | 2.579 (16%) | 2.701 (15%) | 3.117 (14%) |
| final_norm | 0.010 (0%) | 0.014 (0%) | 0.017 (0%) | 0.018 (0%) | 0.019 (0%) |
| lm_head | 0.844 (6%) | 0.828 (6%) | 0.835 (5%) | 0.833 (5%) | 0.871 (4%) |
| rest | 1.548 (11%) | 1.659 (11%) | 2.620 (16%) | 3.914 (21%) | 6.547 (30%) |
| **total GPU time** | **13.818** | **14.542** | **16.144** | **18.510** | **21.872** |

#### delta4e: GPU time per decode step by operation (ms; share of the step)

| operation | B=1 | B=4 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| embed | 0.002 (0%) | 0.002 (0%) | 0.005 (0%) | 0.001 (0%) | 0.002 (0%) |
| norm | 0.685 (7%) | 0.913 (8%) | 1.165 (10%) | 1.179 (9%) | 1.244 (7%) |
| qkv | 0.941 (9%) | 0.964 (9%) | 0.961 (8%) | 0.997 (7%) | 1.100 (6%) |
| qk_norm | 0.683 (7%) | 0.755 (7%) | 0.749 (6%) | 0.751 (6%) | 0.791 (5%) |
| o_proj | 0.701 (7%) | 0.724 (7%) | 0.719 (6%) | 0.748 (6%) | 0.884 (5%) |
| gateup | 3.199 (31%) | 3.251 (30%) | 3.276 (27%) | 3.357 (25%) | 3.738 (21%) |
| act | 0.044 (0%) | 0.079 (1%) | 0.077 (1%) | 0.079 (1%) | 0.093 (1%) |
| down | 1.678 (16%) | 1.705 (16%) | 1.700 (14%) | 1.811 (13%) | 1.978 (11%) |
| final_norm | 0.010 (0%) | 0.013 (0%) | 0.016 (0%) | 0.016 (0%) | 0.017 (0%) |
| lm_head | 0.845 (8%) | 0.839 (8%) | 0.862 (7%) | 0.864 (6%) | 0.898 (5%) |
| rest | 1.403 (14%) | 1.626 (15%) | 2.475 (21%) | 3.727 (28%) | 6.700 (38%) |
| **total GPU time** | **10.188** | **10.871** | **12.005** | **13.531** | **17.445** |

Top kernels of the 'rest' (B=1 and B=64), dense:
  B=1  0.620 ms  void at::native::elementwise_kernel<(int)128, (int)4, void at::native:
  B=1  0.275 ms  fmha_cutlassF_bf16_aligned_64x128_rf_sm80(PyTorchMemEffAttention::Atte
  B=1  0.146 ms  void at::native::index_elementwise_kernel<(int)128, (int)4, void at::n
  B=1  0.142 ms  void at::native::<unnamed>::CatArrayBatchedCopy<at::native::<unnamed>:
  B=1  0.126 ms  void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUD
  B=1  0.077 ms  void at::native::vectorized_elementwise_kernel<(int)2, at::native::CUD
  B=64  3.042 ms  void at::native::elementwise_kernel<(int)128, (int)4, void at::native:
  B=64  2.730 ms  fmha_cutlassF_bf16_aligned_64x128_rf_sm80(PyTorchMemEffAttention::Atte
  B=64  0.171 ms  void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUD
  B=64  0.166 ms  void at::native::<unnamed>::CatArrayBatchedCopy<at::native::<unnamed>:
  B=64  0.159 ms  void at::native::index_elementwise_kernel<(int)128, (int)4, void at::n
  B=64  0.077 ms  void at::native::vectorized_elementwise_kernel<(int)2, at::native::CUD

[exited with code 0]
