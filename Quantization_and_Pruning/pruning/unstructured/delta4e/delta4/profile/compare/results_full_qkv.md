## Full Nsight Compute comparison, Qwen3-8B qkv 6144×4096

### Memory hierarchy

**Wanda 50 %, batch 1**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 25.6 | 0.00 | 60.8 | 60.1 | 6.2 | 30.5 | 24.1 | 49.5 | 1.34 | 6.1 / 12.3 / 196.6 | 0 |
| cuBLAS bf16 | 50.4 | 0.00 | 83.9 | 3.0 | 3.8 | 14.6 | 33.1 | 110.6 | 15.11 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 35.9 | 0.00 | 55.2 | 10.7 | 43.8 | 39.7 | 21.9 | 159.7 | 5.94 | 0.0 / 182.8 / 98.3 | 0 |

**Wanda 50 %, batch 8**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 25.8 | 0.00 | 63.9 | 16.3 | 24.7 | 30.0 | 25.5 | 49.5 | 3.99 | 6.1 / 12.3 / 196.6 | 0 |
| SpInfer | 28.6 | 0.00 | 72.2 | 7.1 | 40.0 | 36.0 | 29.0 | 87.6 | 8.03 | 0.0 / 132.9 / 98.3 | 0 |
| SpInfer-E | 22.4 | 0.00 | 57.9 | 8.6 | 41.7 | 35.1 | 23.2 | 87.6 | 7.21 | 0.0 / 120.6 / 98.3 | 0 |
| Flash-LLM | 50.5 | 0.00 | 78.9 | 4.9 | 13.2 | 17.5 | 31.1 | 140.7 | 13.08 | 0.0 / 122.7 / 122.9 | 0 |
| cuBLAS bf16 | 50.4 | 0.00 | 83.1 | 16.7 | 20.3 | 14.6 | 32.8 | 147.5 | 16.00 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 35.9 | 0.00 | 56.5 | 9.8 | 47.9 | 40.9 | 22.5 | 159.7 | 6.49 | 0.0 / 182.8 / 98.3 | 0 |

**Wanda 50 %, batch 16**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 26.1 | 0.00 | 60.6 | 8.9 | 38.4 | 35.3 | 24.2 | 49.5 | 5.98 | 6.1 / 24.6 / 393.2 | 0 |
| SpInfer | 28.6 | 0.00 | 71.3 | 6.7 | 46.4 | 35.8 | 28.7 | 87.6 | 8.60 | 0.0 / 132.9 / 98.3 | 0 |
| SpInfer-E | 22.4 | 0.00 | 57.9 | 8.2 | 49.0 | 35.8 | 24.1 | 89.9 | 7.80 | 0.0 / 121.8 / 98.3 | 0 |
| Flash-LLM | 50.5 | 0.00 | 80.5 | 5.2 | 15.4 | 18.0 | 31.8 | 140.7 | 13.14 | 0.0 / 122.7 / 122.9 | 0 |
| cuBLAS bf16 | 50.5 | 0.00 | 76.0 | 25.3 | 33.4 | 13.6 | 29.9 | 196.6 | 16.00 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 36.0 | 0.00 | 55.7 | 9.0 | 51.9 | 40.5 | 23.5 | 159.7 | 6.94 | 0.0 / 182.8 / 98.3 | 0 |

**Wanda 50 %, batch 32**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 26.7 | 0.00 | 56.6 | 8.6 | 38.8 | 31.8 | 22.5 | 49.5 | 6.08 | 6.1 / 25.3 / 294.9 | 0 |
| SpInfer | 28.8 | 0.00 | 71.4 | 6.2 | 55.4 | 38.7 | 34.9 | 87.6 | 9.53 | 0.0 / 132.9 / 196.6 | 0 |
| SpInfer-E | 22.6 | 0.00 | 56.6 | 7.4 | 58.5 | 38.1 | 30.6 | 89.9 | 8.88 | 0.0 / 121.8 / 196.6 | 0 |
| Flash-LLM | 50.7 | 0.00 | 78.8 | 5.9 | 18.7 | 18.4 | 31.1 | 140.7 | 13.25 | 0.0 / 122.7 / 147.5 | 0 |
| cuBLAS bf16 | 50.6 | 0.00 | 85.3 | 0.0 | 19.7 | 12.2 | 33.7 | 0.0 | 16.00 | 0.0 / 175.1 / 301.8 | 0 |
| ZipGEMM (dense) | 36.1 | 0.00 | 53.3 | 7.9 | 58.1 | 40.3 | 26.4 | 159.7 | 7.73 | 0.0 / 182.8 / 196.6 | 0 |

**Wanda 50 %, batch 64**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 27.7 | 0.00 | 54.2 | 4.5 | 53.8 | 34.1 | 23.4 | 49.5 | 8.59 | 6.1 / 50.6 / 393.2 | 0 |
| SpInfer | 29.0 | 0.00 | 65.4 | 5.1 | 66.0 | 40.8 | 43.9 | 85.2 | 10.93 | 0.0 / 184.8 / 393.2 | 0 |
| SpInfer-E | 22.8 | 0.00 | 47.7 | 5.6 | 69.5 | 36.5 | 36.5 | 85.2 | 10.57 | 0.0 / 172.5 / 393.2 | 0 |
| Flash-LLM | 50.9 | 0.00 | 80.7 | 6.0 | 35.9 | 23.8 | 32.0 | 139.3 | 13.88 | 0.0 / 163.6 / 294.9 | 0 |
| cuBLAS bf16 | 50.9 | 0.00 | 84.3 | 0.0 | 49.3 | 19.5 | 33.7 | 0.0 | 16.00 | 0.0 / 212.0 / 394.8 | 0 |
| ZipGEMM (dense) | 36.4 | 0.00 | 52.2 | 6.5 | 66.3 | 40.8 | 33.5 | 159.7 | 8.96 | 0.0 / 231.9 / 393.2 | 0 |

**Wanda 60 %, batch 1**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 20.6 | 0.00 | 62.1 | 55.3 | 10.1 | 33.6 | 24.8 | 49.7 | 1.41 | 6.1 / 12.3 / 196.6 | 0 |
| cuBLAS bf16 | 50.4 | 0.00 | 85.4 | 3.0 | 3.8 | 15.1 | 33.7 | 110.6 | 15.11 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 35.9 | 0.00 | 55.2 | 10.7 | 43.8 | 39.7 | 21.9 | 159.7 | 5.94 | 0.0 / 182.8 / 98.3 | 0 |

**Wanda 60 %, batch 8**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 20.8 | 0.00 | 62.6 | 13.8 | 38.9 | 34.2 | 25.3 | 49.7 | 4.49 | 6.1 / 12.3 / 196.6 | 0 |
| SpInfer | 23.5 | 0.00 | 67.8 | 8.6 | 41.6 | 40.5 | 27.4 | 89.9 | 7.27 | 0.0 / 124.4 / 98.3 | 0 |
| SpInfer-E | 18.6 | 0.00 | 50.8 | 9.8 | 43.1 | 35.9 | 20.3 | 87.6 | 6.67 | 0.0 / 112.5 / 98.3 | 0 |
| cuBLAS bf16 | 50.4 | 0.00 | 83.2 | 16.8 | 20.4 | 14.7 | 32.8 | 147.5 | 16.00 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 35.9 | 0.00 | 56.5 | 9.8 | 47.9 | 40.9 | 22.5 | 159.7 | 6.49 | 0.0 / 182.8 / 98.3 | 0 |

**Wanda 60 %, batch 16**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 21.1 | 0.00 | 50.8 | 15.7 | 30.0 | 28.2 | 20.1 | 49.5 | 4.06 | 6.1 / 12.7 / 196.6 | 0 |
| SpInfer | 23.6 | 0.00 | 64.9 | 8.0 | 48.7 | 39.1 | 26.9 | 89.9 | 7.93 | 0.0 / 124.4 / 98.3 | 0 |
| SpInfer-E | 18.7 | 0.00 | 51.4 | 8.7 | 51.3 | 36.6 | 22.4 | 87.6 | 7.44 | 0.0 / 112.5 / 98.3 | 0 |
| cuBLAS bf16 | 50.5 | 0.00 | 78.6 | 25.1 | 33.7 | 14.0 | 31.0 | 196.6 | 16.00 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 36.0 | 0.00 | 55.7 | 9.0 | 51.9 | 40.5 | 23.5 | 159.7 | 6.94 | 0.0 / 182.8 / 98.3 | 0 |

**Wanda 60 %, batch 32**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 21.6 | 0.00 | 46.4 | 8.6 | 43.8 | 30.0 | 18.4 | 49.5 | 6.08 | 6.1 / 25.3 / 294.9 | 0 |
| SpInfer | 23.7 | 0.00 | 64.4 | 7.2 | 58.0 | 42.1 | 34.4 | 89.9 | 8.99 | 0.0 / 124.4 / 196.6 | 0 |
| SpInfer-E | 18.8 | 0.00 | 49.0 | 8.0 | 61.0 | 38.4 | 28.8 | 89.9 | 8.54 | 0.0 / 113.7 / 196.6 | 0 |
| cuBLAS bf16 | 50.6 | 0.00 | 84.9 | 0.0 | 19.7 | 12.2 | 33.6 | 0.0 | 16.00 | 0.0 / 175.1 / 301.8 | 0 |
| ZipGEMM (dense) | 36.1 | 0.00 | 53.3 | 7.9 | 58.1 | 40.3 | 26.4 | 159.7 | 7.73 | 0.0 / 182.8 / 196.6 | 0 |

**Wanda 60 %, batch 64**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 22.6 | 0.00 | 48.3 | 4.5 | 58.7 | 31.8 | 24.6 | 49.5 | 8.59 | 6.1 / 50.6 / 393.2 | 0 |
| SpInfer | 24.0 | 0.00 | 57.4 | 5.5 | 68.9 | 42.5 | 43.2 | 85.2 | 10.63 | 0.0 / 175.1 / 393.2 | 0 |
| SpInfer-E | 19.1 | 0.00 | 42.0 | 5.9 | 72.0 | 37.4 | 36.0 | 85.2 | 10.35 | 0.0 / 164.4 / 393.2 | 0 |
| cuBLAS bf16 | 50.9 | 0.00 | 83.1 | 0.0 | 49.3 | 19.1 | 33.1 | 0.0 | 16.00 | 0.0 / 212.0 / 394.8 | 0 |
| ZipGEMM (dense) | 36.4 | 0.00 | 52.2 | 6.5 | 66.3 | 40.8 | 33.5 | 159.7 | 8.96 | 0.0 / 231.9 / 393.2 | 0 |


### Instruction mix (share of executed warp instructions, by pipe; plus selected operation counts)

**Wanda 50 %, batch 1**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 17.3 | 0.0 | 0.0 | 7.8 | 0.6 | 0.0 | 0.0 | 0.0 | 9.7 | 0.20 / 0.55 | 30.6 |
| cuBLAS bf16 | 2.8 | 0.0 | 0.0 | 42.3 | 6.9 | 0.0 | 0.0 | 0.0 | 0.6 | 0.79 / 0.20 | 32.0 |
| ZipGEMM (dense) | 27.3 | 0.0 | 0.0 | 12.5 | 0.4 | 0.0 | 0.0 | 0.0 | 1.0 | 1.90 / 0.02 | 31.9 |

**Wanda 50 %, batch 8**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 17.2 | 0.0 | 0.0 | 7.9 | 0.6 | 0.0 | 0.0 | 0.0 | 9.7 | 0.20 / 0.55 | 30.7 |
| SpInfer | 12.4 | 0.0 | 0.0 | 15.4 | 0.8 | 0.0 | 0.0 | 0.0 | 1.6 | 1.19 / 0.02 | 31.9 |
| SpInfer-E | 16.3 | 0.0 | 0.0 | 11.2 | 0.6 | 0.0 | 0.0 | 0.0 | 1.9 | 1.10 / 0.07 | 31.5 |
| Flash-LLM | 3.7 | 0.0 | 0.0 | 25.0 | 2.7 | 0.0 | 0.0 | 0.0 | 10.1 | 0.01 / 0.46 | 31.6 |
| cuBLAS bf16 | 2.8 | 0.0 | 0.0 | 42.3 | 6.9 | 0.0 | 0.0 | 0.0 | 0.6 | 0.79 / 0.20 | 32.0 |
| ZipGEMM (dense) | 26.8 | 0.0 | 0.0 | 12.8 | 0.4 | 0.0 | 0.0 | 0.0 | 1.0 | 1.91 / 0.01 | 31.9 |

**Wanda 50 %, batch 16**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 19.7 | 0.0 | 0.0 | 8.2 | 1.0 | 0.0 | 0.0 | 0.0 | 8.7 | 0.20 / 0.55 | 30.9 |
| SpInfer | 12.5 | 0.0 | 0.0 | 15.4 | 1.6 | 0.0 | 0.0 | 0.0 | 1.6 | 1.20 / 0.02 | 31.9 |
| SpInfer-E | 16.6 | 0.0 | 0.0 | 11.2 | 1.2 | 0.0 | 0.0 | 0.0 | 2.0 | 1.11 / 0.07 | 31.5 |
| Flash-LLM | 3.9 | 0.0 | 0.0 | 24.2 | 5.0 | 0.0 | 0.0 | 0.0 | 9.6 | 0.02 / 0.46 | 31.6 |
| cuBLAS bf16 | 2.8 | 0.0 | 0.0 | 42.3 | 6.9 | 0.0 | 0.0 | 0.0 | 0.6 | 0.79 / 0.20 | 32.0 |
| ZipGEMM (dense) | 26.9 | 0.0 | 0.0 | 12.7 | 0.7 | 0.0 | 0.0 | 0.0 | 1.0 | 1.92 / 0.01 | 31.9 |

**Wanda 50 %, batch 32**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 15.4 | 0.0 | 0.0 | 9.5 | 2.6 | 0.0 | 0.0 | 0.0 | 10.0 | 0.21 / 0.54 | 30.6 |
| SpInfer | 12.9 | 0.0 | 0.0 | 16.1 | 3.0 | 0.0 | 0.0 | 0.0 | 1.6 | 1.22 / 0.04 | 31.9 |
| SpInfer-E | 17.0 | 0.0 | 0.0 | 11.9 | 2.3 | 0.0 | 0.0 | 0.0 | 2.0 | 1.13 / 0.10 | 31.5 |
| Flash-LLM | 4.3 | 0.0 | 0.0 | 24.3 | 9.2 | 0.0 | 0.0 | 0.0 | 8.9 | 0.04 / 0.49 | 31.6 |
| cuBLAS bf16 | 3.5 | 0.0 | 0.0 | 19.4 | 22.2 | 0.0 | 0.0 | 0.0 | 0.9 | 0.02 / 0.04 | 32.0 |
| ZipGEMM (dense) | 27.3 | 0.0 | 0.0 | 13.0 | 1.4 | 0.0 | 0.0 | 0.0 | 1.0 | 1.93 / 0.02 | 31.9 |

**Wanda 50 %, batch 64**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 16.6 | 0.0 | 0.0 | 10.2 | 4.7 | 0.0 | 0.0 | 0.0 | 10.5 | 0.21 / 0.54 | 30.7 |
| SpInfer | 13.7 | 0.0 | 0.0 | 17.5 | 5.7 | 0.0 | 0.0 | 0.0 | 1.5 | 1.24 / 0.06 | 31.9 |
| SpInfer-E | 17.7 | 0.0 | 0.0 | 13.1 | 4.5 | 0.0 | 0.0 | 0.0 | 1.8 | 1.15 / 0.11 | 31.5 |
| Flash-LLM | 5.2 | 0.0 | 0.0 | 27.2 | 15.2 | 0.0 | 0.0 | 0.0 | 5.9 | 0.09 / 0.53 | 31.8 |
| cuBLAS bf16 | 3.5 | 0.0 | 0.0 | 27.2 | 22.6 | 0.0 | 0.0 | 0.0 | 0.8 | 0.00 / 0.01 | 32.0 |
| ZipGEMM (dense) | 28.3 | 0.0 | 0.0 | 13.8 | 2.8 | 0.0 | 0.0 | 0.0 | 1.0 | 1.95 / 0.05 | 31.9 |

**Wanda 60 %, batch 1**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 16.7 | 0.0 | 0.0 | 7.7 | 0.6 | 0.0 | 0.0 | 0.0 | 10.1 | 0.19 / 0.46 | 31.0 |
| cuBLAS bf16 | 2.8 | 0.0 | 0.0 | 42.3 | 6.9 | 0.0 | 0.0 | 0.0 | 0.6 | 0.79 / 0.20 | 32.0 |
| ZipGEMM (dense) | 27.3 | 0.0 | 0.0 | 12.5 | 0.4 | 0.0 | 0.0 | 0.0 | 1.0 | 1.90 / 0.02 | 31.9 |

**Wanda 60 %, batch 8**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 16.6 | 0.0 | 0.0 | 7.7 | 0.6 | 0.0 | 0.0 | 0.0 | 10.3 | 0.19 / 0.46 | 31.0 |
| SpInfer | 12.3 | 0.0 | 0.0 | 15.3 | 0.8 | 0.0 | 0.0 | 0.0 | 1.5 | 1.19 / 0.02 | 31.9 |
| SpInfer-E | 15.4 | 0.0 | 0.0 | 11.4 | 0.6 | 0.0 | 0.0 | 0.0 | 1.9 | 1.08 / 0.06 | 31.4 |
| cuBLAS bf16 | 2.8 | 0.0 | 0.0 | 42.3 | 6.9 | 0.0 | 0.0 | 0.0 | 0.6 | 0.79 / 0.20 | 32.0 |
| ZipGEMM (dense) | 26.8 | 0.0 | 0.0 | 12.8 | 0.4 | 0.0 | 0.0 | 0.0 | 1.0 | 1.91 / 0.01 | 31.9 |

**Wanda 60 %, batch 16**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 13.4 | 0.0 | 0.0 | 9.1 | 1.5 | 0.0 | 0.0 | 0.0 | 10.7 | 0.20 / 0.44 | 30.8 |
| SpInfer | 12.5 | 0.0 | 0.0 | 15.2 | 1.6 | 0.0 | 0.0 | 0.0 | 1.6 | 1.20 / 0.02 | 31.9 |
| SpInfer-E | 15.6 | 0.0 | 0.0 | 11.4 | 1.3 | 0.0 | 0.0 | 0.0 | 1.9 | 1.09 / 0.06 | 31.4 |
| cuBLAS bf16 | 2.8 | 0.0 | 0.0 | 42.3 | 6.9 | 0.0 | 0.0 | 0.0 | 0.6 | 0.79 / 0.20 | 32.0 |
| ZipGEMM (dense) | 26.9 | 0.0 | 0.0 | 12.7 | 0.7 | 0.0 | 0.0 | 0.0 | 1.0 | 1.92 / 0.01 | 31.9 |

**Wanda 60 %, batch 32**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 14.4 | 0.0 | 0.0 | 9.6 | 2.7 | 0.0 | 0.0 | 0.0 | 10.3 | 0.20 / 0.44 | 30.9 |
| SpInfer | 12.9 | 0.0 | 0.0 | 16.0 | 3.0 | 0.0 | 0.0 | 0.0 | 1.6 | 1.22 / 0.04 | 31.9 |
| SpInfer-E | 16.1 | 0.0 | 0.0 | 12.1 | 2.4 | 0.0 | 0.0 | 0.0 | 2.0 | 1.11 / 0.09 | 31.5 |
| cuBLAS bf16 | 3.5 | 0.0 | 0.0 | 19.4 | 22.2 | 0.0 | 0.0 | 0.0 | 0.9 | 0.02 / 0.04 | 32.0 |
| ZipGEMM (dense) | 27.3 | 0.0 | 0.0 | 13.0 | 1.4 | 0.0 | 0.0 | 0.0 | 1.0 | 1.93 / 0.02 | 31.9 |

**Wanda 60 %, batch 64**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 15.5 | 0.0 | 0.0 | 10.3 | 5.1 | 0.0 | 0.0 | 0.0 | 10.9 | 0.20 / 0.44 | 31.0 |
| SpInfer | 13.6 | 0.0 | 0.0 | 17.4 | 5.8 | 0.0 | 0.0 | 0.0 | 1.4 | 1.24 / 0.06 | 31.9 |
| SpInfer-E | 16.8 | 0.0 | 0.0 | 13.4 | 4.7 | 0.0 | 0.0 | 0.0 | 1.8 | 1.13 / 0.10 | 31.5 |
| cuBLAS bf16 | 3.5 | 0.0 | 0.0 | 27.2 | 22.6 | 0.0 | 0.0 | 0.0 | 0.8 | 0.00 / 0.01 | 32.0 |
| ZipGEMM (dense) | 28.3 | 0.0 | 0.0 | 13.8 | 2.8 | 0.0 | 0.0 | 0.0 | 1.0 | 1.95 / 0.05 | 31.9 |


### Warp-stall breakdown (share of sampled warp states, all reasons ≥ 1 %)

**Wanda 50 %, batch 1**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 28%, wait 22%, selected 12%, short_scoreboard 11%, long_scoreboard 8%, not_selected 6%, branch_resolving 5%, no_instructions 4%, math_pipe_throttle 3% |
| cuBLAS bf16 | long_scoreboard 70%, wait 14%, selected 9%, mio_throttle 3%, short_scoreboard 3% |
| ZipGEMM (dense) | long_scoreboard 30%, selected 24%, wait 19%, short_scoreboard 7%, not_selected 7%, math_pipe_throttle 6%, barrier 3%, no_instructions 2%, dispatch_stall 1% |

**Wanda 50 %, batch 8**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 29%, wait 21%, selected 12%, short_scoreboard 12%, long_scoreboard 7%, not_selected 6%, no_instructions 5%, branch_resolving 5%, math_pipe_throttle 3% |
| SpInfer | long_scoreboard 53%, selected 11%, wait 10%, short_scoreboard 6%, barrier 6%, mio_throttle 5%, not_selected 3%, math_pipe_throttle 2%, no_instructions 1% |
| SpInfer-E | long_scoreboard 37%, selected 16%, wait 14%, short_scoreboard 8%, barrier 8%, not_selected 6%, mio_throttle 4%, math_pipe_throttle 3%, no_instructions 1%, dispatch_stall 1% |
| Flash-LLM | long_scoreboard 37%, mio_throttle 29%, wait 14%, selected 8%, short_scoreboard 5%, barrier 2%, branch_resolving 2%, no_instructions 2% |
| cuBLAS bf16 | long_scoreboard 70%, wait 14%, selected 9%, mio_throttle 3%, short_scoreboard 3% |
| ZipGEMM (dense) | long_scoreboard 26%, selected 25%, wait 19%, not_selected 8%, math_pipe_throttle 7%, short_scoreboard 5%, barrier 4%, dispatch_stall 2%, no_instructions 2%, mio_throttle 1% |

**Wanda 50 %, batch 16**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 24%, barrier 17%, short_scoreboard 15%, selected 13%, not_selected 8%, long_scoreboard 8%, branch_resolving 4%, no_instructions 4%, math_pipe_throttle 4%, dispatch_stall 1% |
| SpInfer | long_scoreboard 54%, selected 12%, wait 9%, barrier 6%, mio_throttle 6%, short_scoreboard 6%, not_selected 3%, math_pipe_throttle 2% |
| SpInfer-E | long_scoreboard 34%, selected 15%, wait 14%, short_scoreboard 10%, barrier 9%, not_selected 7%, math_pipe_throttle 4%, mio_throttle 4%, no_instructions 2%, dispatch_stall 1%, branch_resolving 1% |
| Flash-LLM | long_scoreboard 36%, mio_throttle 27%, wait 17%, selected 8%, barrier 4%, branch_resolving 3%, short_scoreboard 2%, math_pipe_throttle 2%, no_instructions 1% |
| cuBLAS bf16 | long_scoreboard 72%, wait 13%, selected 8%, short_scoreboard 3%, mio_throttle 2% |
| ZipGEMM (dense) | long_scoreboard 25%, selected 24%, wait 20%, not_selected 8%, short_scoreboard 8%, math_pipe_throttle 7%, barrier 3%, dispatch_stall 1%, mio_throttle 1%, no_instructions 1% |

**Wanda 50 %, batch 32**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 27%, barrier 19%, short_scoreboard 13%, selected 12%, no_instructions 7%, branch_resolving 7%, long_scoreboard 6%, not_selected 4%, math_pipe_throttle 3%, drain 2% |
| SpInfer | long_scoreboard 48%, selected 13%, wait 12%, barrier 6%, short_scoreboard 6%, mio_throttle 6%, not_selected 4%, math_pipe_throttle 3%, no_instructions 1% |
| SpInfer-E | long_scoreboard 29%, wait 17%, selected 16%, not_selected 8%, short_scoreboard 8%, barrier 8%, math_pipe_throttle 6%, mio_throttle 4%, no_instructions 1%, dispatch_stall 1% |
| Flash-LLM | long_scoreboard 31%, mio_throttle 29%, wait 20%, selected 7%, math_pipe_throttle 4%, barrier 3%, branch_resolving 2%, no_instructions 2%, short_scoreboard 2% |
| cuBLAS bf16 | long_scoreboard 60%, wait 20%, barrier 8%, selected 7%, short_scoreboard 3% |
| ZipGEMM (dense) | selected 25%, long_scoreboard 24%, wait 20%, not_selected 9%, math_pipe_throttle 7%, short_scoreboard 6%, dispatch_stall 2%, barrier 2%, no_instructions 1% |

**Wanda 50 %, batch 64**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 28%, barrier 19%, short_scoreboard 11%, selected 11%, long_scoreboard 9%, branch_resolving 7%, math_pipe_throttle 5%, no_instructions 4%, not_selected 3%, lg_throttle 2% |
| SpInfer | long_scoreboard 34%, wait 17%, selected 14%, mio_throttle 8%, short_scoreboard 8%, math_pipe_throttle 6%, barrier 5%, not_selected 4%, no_instructions 2%, dispatch_stall 1% |
| SpInfer-E | long_scoreboard 25%, wait 20%, selected 16%, short_scoreboard 9%, math_pipe_throttle 7%, barrier 6%, mio_throttle 6%, not_selected 6%, dispatch_stall 2%, no_instructions 2% |
| Flash-LLM | long_scoreboard 50%, wait 15%, mio_throttle 14%, selected 6%, barrier 4%, math_pipe_throttle 4%, short_scoreboard 4%, no_instructions 2% |
| cuBLAS bf16 | wait 29%, long_scoreboard 27%, barrier 24%, selected 11%, mio_throttle 6%, short_scoreboard 1% |
| ZipGEMM (dense) | selected 24%, long_scoreboard 23%, wait 22%, math_pipe_throttle 9%, not_selected 7%, short_scoreboard 7%, dispatch_stall 3%, mio_throttle 2%, barrier 2%, no_instructions 1% |

**Wanda 60 %, batch 1**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 25%, wait 17%, not_selected 11%, short_scoreboard 11%, long_scoreboard 10%, selected 9%, no_instructions 5%, math_pipe_throttle 5%, branch_resolving 4% |
| cuBLAS bf16 | long_scoreboard 70%, wait 14%, selected 9%, mio_throttle 3%, short_scoreboard 2% |
| ZipGEMM (dense) | long_scoreboard 30%, selected 24%, wait 19%, short_scoreboard 7%, not_selected 7%, math_pipe_throttle 6%, barrier 3%, no_instructions 2%, dispatch_stall 1% |

**Wanda 60 %, batch 8**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 27%, wait 18%, long_scoreboard 11%, selected 10%, not_selected 9%, short_scoreboard 9%, math_pipe_throttle 5%, branch_resolving 5%, no_instructions 4%, dispatch_stall 1% |
| SpInfer | long_scoreboard 47%, selected 12%, wait 10%, barrier 8%, short_scoreboard 8%, mio_throttle 6%, not_selected 4%, math_pipe_throttle 2%, no_instructions 1%, dispatch_stall 1% |
| SpInfer-E | long_scoreboard 36%, selected 16%, wait 15%, short_scoreboard 8%, barrier 7%, not_selected 6%, mio_throttle 5%, math_pipe_throttle 4%, no_instructions 2%, dispatch_stall 1% |
| cuBLAS bf16 | long_scoreboard 71%, wait 14%, selected 8%, short_scoreboard 3%, mio_throttle 3% |
| ZipGEMM (dense) | long_scoreboard 26%, selected 25%, wait 19%, not_selected 8%, math_pipe_throttle 7%, short_scoreboard 5%, barrier 4%, dispatch_stall 2%, no_instructions 2%, mio_throttle 1% |

**Wanda 60 %, batch 16**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 23%, barrier 21%, short_scoreboard 13%, selected 12%, long_scoreboard 7%, no_instructions 7%, branch_resolving 6%, not_selected 5%, math_pipe_throttle 2%, drain 2% |
| SpInfer | long_scoreboard 46%, selected 13%, wait 11%, short_scoreboard 7%, barrier 7%, mio_throttle 7%, not_selected 4%, math_pipe_throttle 2%, dispatch_stall 1%, no_instructions 1% |
| SpInfer-E | long_scoreboard 31%, selected 18%, wait 14%, short_scoreboard 9%, barrier 8%, not_selected 8%, mio_throttle 5%, math_pipe_throttle 4%, no_instructions 2%, dispatch_stall 1% |
| cuBLAS bf16 | long_scoreboard 72%, wait 13%, selected 9%, mio_throttle 3%, short_scoreboard 2% |
| ZipGEMM (dense) | long_scoreboard 25%, selected 24%, wait 20%, not_selected 8%, short_scoreboard 8%, math_pipe_throttle 7%, barrier 3%, dispatch_stall 1%, mio_throttle 1%, no_instructions 1% |

**Wanda 60 %, batch 32**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 27%, barrier 15%, short_scoreboard 13%, selected 13%, no_instructions 7%, branch_resolving 7%, long_scoreboard 6%, not_selected 4%, math_pipe_throttle 4% |
| SpInfer | long_scoreboard 40%, wait 13%, selected 13%, mio_throttle 8%, short_scoreboard 7%, barrier 6%, not_selected 5%, math_pipe_throttle 5%, no_instructions 2%, dispatch_stall 1% |
| SpInfer-E | long_scoreboard 27%, wait 17%, selected 16%, short_scoreboard 10%, not_selected 9%, barrier 7%, math_pipe_throttle 6%, mio_throttle 5%, dispatch_stall 2% |
| cuBLAS bf16 | long_scoreboard 58%, wait 22%, barrier 9%, selected 6%, short_scoreboard 2% |
| ZipGEMM (dense) | selected 25%, long_scoreboard 24%, wait 20%, not_selected 9%, math_pipe_throttle 7%, short_scoreboard 6%, dispatch_stall 2%, barrier 2%, no_instructions 1% |

**Wanda 60 %, batch 64**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 29%, short_scoreboard 14%, barrier 14%, selected 12%, long_scoreboard 8%, branch_resolving 6%, math_pipe_throttle 5%, no_instructions 4%, not_selected 3%, lg_throttle 2%, dispatch_stall 1% |
| SpInfer | long_scoreboard 29%, wait 19%, selected 15%, mio_throttle 9%, short_scoreboard 8%, math_pipe_throttle 7%, barrier 5%, not_selected 5%, dispatch_stall 1%, no_instructions 1% |
| SpInfer-E | long_scoreboard 23%, wait 22%, selected 17%, short_scoreboard 9%, math_pipe_throttle 9%, barrier 7%, not_selected 5%, mio_throttle 5%, dispatch_stall 2%, no_instructions 1% |
| cuBLAS bf16 | wait 31%, long_scoreboard 25%, barrier 23%, selected 11%, mio_throttle 6%, short_scoreboard 1% |
| ZipGEMM (dense) | selected 24%, long_scoreboard 23%, wait 22%, math_pipe_throttle 9%, not_selected 7%, short_scoreboard 7%, dispatch_stall 3%, mio_throttle 2%, barrier 2%, no_instructions 1% |


### Occupancy limiters (max blocks per SM allowed by each resource; the minimum is the limit)

**Wanda 50 %, batch 1**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 52 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.5 |
| cuBLAS bf16 | 124 | 32 | 384 | 16 | 5 | 48 | 24 | 0.4 | 2.2 |
| ZipGEMM (dense) | 128 | 128 | 384 | 4 | 5 | 12 | 24 | 0.5 | 8.1 |

**Wanda 50 %, batch 8**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.3 |
| SpInfer | 111 | 128 | 576 | 4 | 10 | 12 | 24 | 0.8 | 11.9 |
| SpInfer-E | 112 | 128 | 576 | 4 | 7 | 12 | 24 | 0.8 | 11.6 |
| Flash-LLM | 208 | 128 | 168 | 2 | 1 | 12 | 24 | 0.9 | 4.0 |
| cuBLAS bf16 | 124 | 32 | 384 | 16 | 5 | 48 | 24 | 0.4 | 2.0 |
| ZipGEMM (dense) | 128 | 128 | 384 | 4 | 5 | 12 | 24 | 0.5 | 8.0 |

**Wanda 50 %, batch 16**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.7 |
| SpInfer | 115 | 128 | 576 | 4 | 10 | 12 | 24 | 0.8 | 11.6 |
| SpInfer-E | 115 | 128 | 672 | 4 | 7 | 12 | 24 | 0.9 | 12.8 |
| Flash-LLM | 214 | 128 | 168 | 2 | 1 | 12 | 24 | 0.9 | 4.1 |
| cuBLAS bf16 | 124 | 32 | 384 | 16 | 5 | 48 | 24 | 0.4 | 2.0 |
| ZipGEMM (dense) | 128 | 128 | 384 | 4 | 5 | 12 | 24 | 0.5 | 8.1 |

**Wanda 50 %, batch 32**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 151 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.6 |
| SpInfer | 124 | 128 | 576 | 4 | 7 | 12 | 24 | 0.8 | 11.7 |
| SpInfer-E | 123 | 128 | 672 | 4 | 5 | 12 | 24 | 0.9 | 12.9 |
| Flash-LLM | 233 | 128 | 168 | 2 | 1 | 12 | 24 | 0.9 | 4.0 |
| cuBLAS bf16 | 158 | 128 | 288 | 3 | 1 | 12 | 24 | 1.5 | 4.0 |
| ZipGEMM (dense) | 130 | 128 | 384 | 3 | 4 | 12 | 24 | 0.7 | 8.1 |

**Wanda 50 %, batch 64**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 133 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.3 |
| SpInfer | 140 | 128 | 480 | 3 | 4 | 12 | 24 | 0.8 | 10.0 |
| SpInfer-E | 140 | 128 | 480 | 3 | 3 | 12 | 24 | 0.8 | 10.2 |
| Flash-LLM | 225 | 128 | 336 | 2 | 2 | 12 | 24 | 0.9 | 6.8 |
| cuBLAS bf16 | 96 | 128 | 96 | 5 | 1 | 12 | 24 | 0.5 | 4.0 |
| ZipGEMM (dense) | 168 | 128 | 384 | 3 | 3 | 12 | 24 | 0.7 | 8.0 |

**Wanda 60 %, batch 1**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 52 | 256 | 564 | 4 | 3 | 6 | 24 | 1.0 | 22.0 |
| cuBLAS bf16 | 124 | 32 | 384 | 16 | 5 | 48 | 24 | 0.4 | 2.1 |
| ZipGEMM (dense) | 128 | 128 | 384 | 4 | 5 | 12 | 24 | 0.5 | 8.1 |

**Wanda 60 %, batch 8**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 52 | 256 | 564 | 4 | 3 | 6 | 24 | 1.0 | 22.5 |
| SpInfer | 111 | 128 | 672 | 4 | 10 | 12 | 24 | 0.9 | 12.9 |
| SpInfer-E | 112 | 128 | 576 | 4 | 7 | 12 | 24 | 0.8 | 11.8 |
| cuBLAS bf16 | 124 | 32 | 384 | 16 | 5 | 48 | 24 | 0.4 | 2.0 |
| ZipGEMM (dense) | 128 | 128 | 384 | 4 | 5 | 12 | 24 | 0.5 | 8.0 |

**Wanda 60 %, batch 16**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 108 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.5 |
| SpInfer | 115 | 128 | 672 | 4 | 10 | 12 | 24 | 0.9 | 13.0 |
| SpInfer-E | 115 | 128 | 576 | 4 | 7 | 12 | 24 | 0.8 | 11.8 |
| cuBLAS bf16 | 124 | 32 | 384 | 16 | 5 | 48 | 24 | 0.4 | 2.0 |
| ZipGEMM (dense) | 128 | 128 | 384 | 4 | 5 | 12 | 24 | 0.5 | 8.1 |

**Wanda 60 %, batch 32**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 151 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.3 |
| SpInfer | 124 | 128 | 672 | 4 | 7 | 12 | 24 | 0.9 | 12.9 |
| SpInfer-E | 123 | 128 | 672 | 4 | 5 | 12 | 24 | 0.9 | 12.8 |
| cuBLAS bf16 | 158 | 128 | 288 | 3 | 1 | 12 | 24 | 1.5 | 4.0 |
| ZipGEMM (dense) | 130 | 128 | 384 | 3 | 4 | 12 | 24 | 0.7 | 8.1 |

**Wanda 60 %, batch 64**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 133 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.2 |
| SpInfer | 140 | 128 | 480 | 3 | 4 | 12 | 24 | 0.8 | 10.1 |
| SpInfer-E | 140 | 128 | 480 | 3 | 3 | 12 | 24 | 0.8 | 10.0 |
| cuBLAS bf16 | 96 | 128 | 96 | 5 | 1 | 12 | 24 | 0.5 | 3.9 |
| ZipGEMM (dense) | 168 | 128 | 384 | 3 | 3 | 12 | 24 | 0.7 | 8.0 |


### Roofline position (dense-equivalent work 2·M·K·N; all six multiply full dense tiles on tensor cores)

**Wanda 50 %, batch 1**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 26.4 | 25.6 | 1.97 | 1.91 | 0.970 |
| cuBLAS bf16 | 37.7 | 50.4 | 1.00 | 1.34 | 1.337 |
| ZipGEMM (dense) | 40.8 | 35.9 | 1.40 | 1.23 | 0.880 |

**Wanda 50 %, batch 8**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 25.4 | 25.8 | 15.59 | 15.87 | 1.018 |
| SpInfer | 24.8 | 28.6 | 14.10 | 16.22 | 1.150 |
| SpInfer-E | 24.3 | 22.4 | 18.00 | 16.60 | 0.922 |
| Flash-LLM | 40.1 | 50.5 | 7.98 | 10.04 | 1.259 |
| cuBLAS bf16 | 38.0 | 50.4 | 7.99 | 10.58 | 1.325 |
| ZipGEMM (dense) | 39.9 | 35.9 | 11.21 | 10.10 | 0.901 |

**Wanda 50 %, batch 16**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 27.0 | 26.1 | 30.87 | 29.82 | 0.966 |
| SpInfer | 25.2 | 28.6 | 28.13 | 31.94 | 1.135 |
| SpInfer-E | 24.4 | 22.4 | 35.88 | 33.07 | 0.922 |
| Flash-LLM | 39.4 | 50.5 | 15.93 | 20.46 | 1.284 |
| cuBLAS bf16 | 41.6 | 50.5 | 15.95 | 19.34 | 1.212 |
| ZipGEMM (dense) | 40.5 | 36.0 | 22.38 | 19.89 | 0.889 |

**Wanda 50 %, batch 32**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 29.6 | 26.7 | 60.43 | 54.41 | 0.900 |
| SpInfer | 25.2 | 28.8 | 56.00 | 63.79 | 1.139 |
| SpInfer-E | 25.0 | 22.6 | 71.35 | 64.36 | 0.902 |
| Flash-LLM | 40.3 | 50.7 | 31.78 | 39.95 | 1.257 |
| cuBLAS bf16 | 37.2 | 50.6 | 31.81 | 43.24 | 1.359 |
| ZipGEMM (dense) | 42.5 | 36.1 | 44.60 | 37.87 | 0.849 |

**Wanda 50 %, batch 64**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 32.1 | 27.7 | 116.46 | 100.46 | 0.863 |
| SpInfer | 27.8 | 29.0 | 110.97 | 115.70 | 1.043 |
| SpInfer-E | 30.0 | 22.8 | 141.04 | 107.20 | 0.760 |
| Flash-LLM | 39.6 | 50.9 | 63.25 | 81.31 | 1.286 |
| cuBLAS bf16 | 37.9 | 50.9 | 63.30 | 85.09 | 1.344 |
| ZipGEMM (dense) | 43.7 | 36.4 | 88.55 | 73.69 | 0.832 |

**Wanda 60 %, batch 1**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 20.8 | 20.6 | 2.45 | 2.42 | 0.989 |
| cuBLAS bf16 | 37.0 | 50.4 | 1.00 | 1.36 | 1.361 |
| ZipGEMM (dense) | 40.8 | 35.9 | 1.40 | 1.23 | 0.880 |

**Wanda 60 %, batch 8**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 20.8 | 20.8 | 19.35 | 19.33 | 0.999 |
| SpInfer | 21.8 | 23.5 | 17.11 | 18.45 | 1.079 |
| SpInfer-E | 23.0 | 18.6 | 21.64 | 17.50 | 0.809 |
| cuBLAS bf16 | 38.0 | 50.4 | 7.99 | 10.60 | 1.327 |
| ZipGEMM (dense) | 39.9 | 35.9 | 11.21 | 10.10 | 0.901 |

**Wanda 60 %, batch 16**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 26.1 | 21.1 | 38.16 | 30.84 | 0.808 |
| SpInfer | 22.8 | 23.6 | 34.12 | 35.30 | 1.035 |
| SpInfer-E | 22.8 | 18.7 | 43.13 | 35.30 | 0.818 |
| cuBLAS bf16 | 40.3 | 50.5 | 15.95 | 19.99 | 1.253 |
| ZipGEMM (dense) | 40.5 | 36.0 | 22.38 | 19.89 | 0.889 |

**Wanda 60 %, batch 32**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 29.3 | 21.6 | 74.45 | 55.01 | 0.739 |
| SpInfer | 23.1 | 23.7 | 67.85 | 69.62 | 1.026 |
| SpInfer-E | 24.1 | 18.8 | 85.65 | 66.84 | 0.780 |
| cuBLAS bf16 | 37.4 | 50.6 | 31.81 | 43.02 | 1.352 |
| ZipGEMM (dense) | 42.5 | 36.1 | 44.60 | 37.87 | 0.849 |

**Wanda 60 %, batch 64**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 29.4 | 22.6 | 142.28 | 109.54 | 0.770 |
| SpInfer | 26.2 | 24.0 | 134.21 | 122.76 | 0.915 |
| SpInfer-E | 28.5 | 19.1 | 168.93 | 112.98 | 0.669 |
| cuBLAS bf16 | 38.4 | 50.9 | 63.30 | 83.89 | 1.325 |
| ZipGEMM (dense) | 43.7 | 36.4 | 88.55 | 73.69 | 0.832 |

