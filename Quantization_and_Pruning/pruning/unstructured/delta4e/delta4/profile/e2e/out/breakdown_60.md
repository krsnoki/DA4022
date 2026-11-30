
#### dense: GPU time per decode step by operation (ms; share of the step)

| operation | B=1 | B=4 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| embed | 0.002 (0%) | 0.002 (0%) | 0.005 (0%) | 0.001 (0%) | 0.002 (0%) |
| norm | 0.721 (5%) | 0.947 (7%) | 1.233 (8%) | 1.242 (7%) | 1.326 (6%) |
| qkv | 1.484 (11%) | 1.604 (11%) | 1.652 (10%) | 1.808 (10%) | 1.861 (9%) |
| qk_norm | 0.705 (5%) | 0.720 (5%) | 0.747 (5%) | 0.761 (4%) | 0.797 (4%) |
| o_proj | 0.924 (7%) | 0.920 (6%) | 0.923 (6%) | 1.052 (6%) | 0.989 (5%) |
| gateup | 4.971 (36%) | 5.234 (36%) | 5.478 (34%) | 6.117 (33%) | 6.275 (29%) |
| act | 0.048 (0%) | 0.049 (0%) | 0.049 (0%) | 0.058 (0%) | 0.064 (0%) |
| down | 2.563 (19%) | 2.563 (18%) | 2.578 (16%) | 2.701 (15%) | 3.115 (14%) |
| final_norm | 0.010 (0%) | 0.014 (0%) | 0.017 (0%) | 0.018 (0%) | 0.019 (0%) |
| lm_head | 0.843 (6%) | 0.827 (6%) | 0.836 (5%) | 0.833 (5%) | 0.871 (4%) |
| rest | 1.546 (11%) | 1.660 (11%) | 2.621 (16%) | 3.912 (21%) | 6.545 (30%) |
| **total GPU time** | **13.818** | **14.541** | **16.141** | **18.503** | **21.864** |

#### delta4e: GPU time per decode step by operation (ms; share of the step)

| operation | B=1 | B=4 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| embed | 0.001 (0%) | 0.002 (0%) | 0.006 (0%) | 0.001 (0%) | 0.002 (0%) |
| norm | 0.681 (7%) | 0.920 (9%) | 1.213 (10%) | 1.221 (9%) | 1.297 (7%) |
| qkv | 0.733 (8%) | 0.764 (8%) | 0.934 (8%) | 0.992 (7%) | 1.067 (6%) |
| qk_norm | 0.681 (7%) | 0.752 (7%) | 0.782 (7%) | 0.789 (6%) | 0.822 (5%) |
| o_proj | 0.645 (7%) | 0.667 (7%) | 0.702 (6%) | 0.752 (6%) | 0.820 (5%) |
| gateup | 2.999 (32%) | 3.027 (30%) | 3.053 (26%) | 3.309 (24%) | 3.591 (21%) |
| act | 0.043 (0%) | 0.079 (1%) | 0.080 (1%) | 0.082 (1%) | 0.098 (1%) |
| down | 1.312 (14%) | 1.340 (13%) | 1.658 (14%) | 1.729 (13%) | 1.870 (11%) |
| final_norm | 0.009 (0%) | 0.013 (0%) | 0.017 (0%) | 0.017 (0%) | 0.018 (0%) |
| lm_head | 0.845 (9%) | 0.838 (8%) | 0.862 (7%) | 0.866 (6%) | 0.902 (5%) |
| rest | 1.405 (15%) | 1.628 (16%) | 2.581 (22%) | 3.883 (28%) | 6.935 (40%) |
| **total GPU time** | **9.354** | **10.029** | **11.887** | **13.641** | **17.422** |

Top kernels of the 'rest' (B=1 and B=64), dense:
  B=1  0.619 ms  void at::native::elementwise_kernel<(int)128, (int)4, void at::native:
  B=1  0.274 ms  fmha_cutlassF_bf16_aligned_64x128_rf_sm80(PyTorchMemEffAttention::Atte
  B=1  0.146 ms  void at::native::index_elementwise_kernel<(int)128, (int)4, void at::n
  B=1  0.141 ms  void at::native::<unnamed>::CatArrayBatchedCopy<at::native::<unnamed>:
  B=1  0.126 ms  void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUD
  B=1  0.077 ms  void at::native::vectorized_elementwise_kernel<(int)2, at::native::CUD
  B=64  3.042 ms  void at::native::elementwise_kernel<(int)128, (int)4, void at::native:
  B=64  2.729 ms  fmha_cutlassF_bf16_aligned_64x128_rf_sm80(PyTorchMemEffAttention::Atte
  B=64  0.170 ms  void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUD
  B=64  0.166 ms  void at::native::<unnamed>::CatArrayBatchedCopy<at::native::<unnamed>:
  B=64  0.159 ms  void at::native::index_elementwise_kernel<(int)128, (int)4, void at::n
  B=64  0.077 ms  void at::native::vectorized_elementwise_kernel<(int)2, at::native::CUD
