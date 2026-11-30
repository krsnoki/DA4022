# DELTA4 on Blackwell: Results

## 1. Setup

| Item | Value |
|---|---|
| GPU | RTX PRO 6000 Blackwell, MIG 1g.24gb slice (46 SMs, sm_120) |
| Peak bandwidth (measured) | 374 GB/s |
| Peak FP32 compute | 28.6 TFLOP/s (calculated: 46 SMs × 128 lanes × 2 × 2.43 GHz max clock) |
| Model | Qwen3-8B, bf16, 36 layers |
| Pruning | Wanda, unstructured 50 / 60 / 70 % |
| Operation | y = W·x (batch 1), bf16 in, FP32 accumulate |
| Timing | median of 200 runs, L2 flushed before each run |

## 2. Layer dimensions (one decoder layer)

| Layer | R × C | Params | Dense size | FLOPs (2·R·C) |
|---|---|---|---|---|
| q_proj | 4096 × 4096 | 16.8 M | 33.6 MB | 33.6 M |
| k_proj | 1024 × 4096 | 4.2 M | 8.4 MB | 8.4 M |
| v_proj | 1024 × 4096 | 4.2 M | 8.4 MB | 8.4 M |
| o_proj | 4096 × 4096 | 16.8 M | 33.6 MB | 33.6 M |
| gate_proj | 12288 × 4096 | 50.3 M | 100.7 MB | 100.7 M |
| up_proj | 12288 × 4096 | 50.3 M | 100.7 MB | 100.7 M |
| down_proj | 4096 × 12288 | 50.3 M | 100.7 MB | 100.7 M |

## 3. Format size (effective density = stored bytes ÷ dense bytes)

| Sparsity | DELTA4 effd | Ideal speedup | 2:4 effd |
|---|---|---|---|
| 0 % | 1.250 | 0.80× | – |
| 50 % | 0.625 | 1.60× | 0.5625 |
| 60 % | 0.501 | 2.00× | – |
| 70 % | 0.376 | 2.66× | – |

## 4. Kernel speedup over cuBLAS (random matrices)

| Shape | 50 % ours | 50 % paper | 70 % ours | 70 % paper | 90 % ours | 90 % paper |
|---|---|---|---|---|---|---|
| 4096 × 4096 | 1.40× | 1.59× | 2.09× | 2.36× | 4.15× | 4.00× |
| 4096 × 11008 | 1.50× | 1.39× | 2.20× | 2.18× | 4.28× | 4.36× |
| 11008 × 4096 | 1.39× | 1.33× | 2.11× | 2.07× | 4.18× | 3.87× |
| 12288 × 12288 | 1.50× | 1.30× | 2.36× | 1.96× | 5.10× | 4.36× |

## 5. Kernel speedup over cuBLAS (real Qwen3-8B layers)

| Layer | 50 % | 60 % | 70 % |
|---|---|---|---|
| q_proj | 1.38× | 1.67× | 2.12× |
| k_proj | 1.59× | 1.80× | 2.18× |
| v_proj | 1.58× | 1.76× | 2.14× |
| o_proj | 1.40× | 1.68× | 2.13× |
| gate_proj | 1.38× | 1.68× | 2.19× |
| up_proj | 1.37× | 1.68× | 2.19× |
| down_proj | 1.43× | 1.70× | 2.14× |

## 6. Bandwidth and FLOPs (12288 × 12288)

| Kernel | Sparsity | Time (µs) | GB/s | Useful GFLOP/s | FLOP/byte |
|---|---|---|---|---|---|
| cuBLAS dense | 0 % | 819 | 369 | 369 | 1.00 |
| DELTA4 | 50 % | 546 | 346 | 276 | 0.80 |
| DELTA4 | 70 % | 347 | 327 | 261 | 0.80 |
| DELTA4 | 90 % | 161 | 288 | 188 | 0.65 |

All kernels run at about 1 FLOP/byte, far below the GPU's 77 FLOP/byte balance point, so they are limited by memory bandwidth and use about 1 % of peak compute.

## 7. Is our kernel optimal?

| Test | Result |
|---|---|
| Our dense kernel vs cuBLAS | 0.93–1.00× |
| DELTA4 streaming bandwidth vs cuBLAS | 343–353 vs 380 GB/s (91 %) |
| Cost of index decoding | +1 to 3 % |
| Cost of x[col] gather | ≈ 0 % |
| TMA pipeline vs simple kernel | never faster |

## 8. vs cuSPARSE and real 2:4 (50 %, batch 1)

Real Qwen3-8B layers (2:4 uses the 2:4-pruned weights, DELTA4 the 50 % unstructured weights; GPU kernel time only):

| Layer | 2:4 (cuSPARSELt) | DELTA4 |
|---|---|---|
| q_proj 4096 × 4096 | 1.57× | 1.44× |
| k_proj 1024 × 4096 | 1.00× | 1.34× |
| gate_proj 12288 × 4096 | 1.34× | 1.38× |
| down_proj 4096 × 12288 | 1.33× | 1.42× |
| fused gate+up 24576 × 4096 | 1.52× | 1.41× |

cuSPARSE (CSR, int32 indices), random matrices at 50 % sparsity (not run on Qwen layers):

| Shape | cuSPARSE | DELTA4 |
|---|---|---|
| 4096 × 4096 | 0.72× | 1.40× |
| 4096 × 11008 | 0.72× | 1.50× |
| 11008 × 4096 | 0.69× | 1.39× |

All values are speedups over dense cuBLAS.

## 9. End-to-end decoding (100 tokens, batch 1, CUDA graph)

| Sparsity | Memory | Memory saving | tok/s dense → DELTA4 | Speedup | Paper (memory / speed) |
|---|---|---|---|---|---|
| 50 % | 15.26 → 10.41 GiB | 1.47× | 23.1 → 31.8 | 1.37× | 1.53× / 1.48× |
| 60 % | 15.26 → 8.80 GiB | 1.73× | 23.1 → 38.1 | 1.65× | 1.90× / 1.79× |
| 70 % | 15.26 → 7.20 GiB | 2.12× | 23.1 → 47.6 | 2.06× | 2.42× / 2.27× |

Output tokens are 100 % identical to the dense model. Across 5 repeats the speed varied by ±0.01 tok/s.

## 10. End-to-end bandwidth and FLOPs per token

Bytes/token and GFLOP/token are calculated (each weight read once per token; KV-cache, attention and embedding traffic ignored). GB/s and GFLOP/s are those values × the measured tok/s.

| Model | Bytes/token | GB/s | % peak BW | Useful GFLOP/token | Useful GFLOP/s |
|---|---|---|---|---|---|
| Dense | 15.14 GB | 350 | 94 % | 15.14 | 350 |
| DELTA4 50 % | 9.93 GB | 315 | 84 % | 8.19 | 260 |
| DELTA4 60 % | 8.20 GB | 312 | 84 % | 6.80 | 259 |
| DELTA4 70 % | 6.48 GB | 309 | 83 % | 5.41 | 258 |

## 11. Model quality (WikiText-2 perplexity)

| Model | Perplexity |
|---|---|
| Dense | 9.73 |
| 50 % | 11.37 |
| 60 % | 16.05 |
| 70 % | 64.75 |
| 2:4 | 16.39 |
