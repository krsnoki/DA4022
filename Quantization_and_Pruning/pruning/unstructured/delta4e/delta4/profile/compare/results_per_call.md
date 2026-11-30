| B | library | main kernel µs | auxiliary kernels (µs) | GPU time per call µs |
|---|---|---|---|---|
| 8 | ours | 89.5 | at::vectorized_elementwise_kernel 2.3, at::vectorized_elementwise_kernel 2.7 | **94.5** |
| 8 | SpInfer | 86.7 | SplitK_Reduction 4.4 | **91.0** |
| 8 | Flash-LLM | 146.8 | SplitK_Reduction 4.4 | **151.2** |
| 8 | ZipGEMM (dense) | 122.8 | SplitK_Reduction_BF16 3.9 | **126.7** |
| 64 | ours | 105.2 | at::vectorized_elementwise_kernel 3.8, at::vectorized_elementwise_kernel 6.7 | **115.7** |
| 64 | SpInfer | 97.4 | SplitK_Reduction 11.1 | **108.5** |
| 64 | Flash-LLM | 149.0 | SplitK_Reduction 9.1 | **158.1** |
| 64 | ZipGEMM (dense) | 136.9 | SplitK_Reduction_BF16 11.2 | **148.1** |

B=8: ours 94.5 µs; SpInfer 91.0 µs = 0.96× ours; Flash-LLM 151.2 µs = 1.60× ours; ZipGEMM (dense) 126.7 µs = 1.34× ours
B=64: ours 115.7 µs; SpInfer 108.5 µs = 0.94× ours; Flash-LLM 158.1 µs = 1.37× ours; ZipGEMM (dense) 148.1 µs = 1.28× ours
