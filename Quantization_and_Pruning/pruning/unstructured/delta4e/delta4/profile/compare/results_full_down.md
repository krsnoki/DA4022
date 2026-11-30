## Full Nsight Compute comparison, Qwen3-8B down 4096×12288

### Memory hierarchy

**Wanda 50 %, batch 1**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 51.1 | 0.00 | 67.7 | 63.1 | 4.9 | 33.6 | 26.6 | 99.1 | 1.34 | 12.3 / 24.6 / 393.2 | 0 |
| cuBLAS bf16 | 100.7 | 0.01 | 89.2 | 1.7 | 4.7 | 16.5 | 35.0 | 221.2 | 15.11 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 71.5 | 0.00 | 52.5 | 10.2 | 43.1 | 38.1 | 20.8 | 303.1 | 6.09 | 0.0 / 359.4 / 196.6 | 0 |

**Wanda 50 %, batch 8**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 51.4 | 0.00 | 67.2 | 18.1 | 22.3 | 33.2 | 26.4 | 99.1 | 3.99 | 12.3 / 24.6 / 393.2 | 0 |
| SpInfer | 57.2 | 0.00 | 72.6 | 6.2 | 39.7 | 35.8 | 28.6 | 158.2 | 8.42 | 0.0 / 257.2 / 196.6 | 0 |
| SpInfer-E | 44.8 | 0.00 | 53.4 | 7.5 | 41.2 | 32.2 | 21.0 | 158.2 | 7.59 | 0.0 / 232.6 / 196.6 | 0 |
| cuBLAS bf16 | 100.9 | 0.06 | 88.9 | 0.0 | 20.0 | 26.3 | 35.0 | 245.8 | 16.00 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 71.7 | 0.00 | 51.3 | 9.2 | 47.4 | 37.1 | 20.2 | 303.1 | 6.65 | 0.0 / 359.4 / 196.6 | 0 |

**Wanda 50 %, batch 16**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 51.7 | 0.00 | 64.4 | 10.0 | 35.6 | 37.9 | 25.4 | 99.1 | 5.98 | 12.3 / 49.2 / 786.4 | 0 |
| SpInfer | 57.4 | 0.00 | 72.5 | 5.6 | 46.4 | 36.1 | 28.7 | 158.2 | 8.99 | 0.0 / 257.2 / 196.6 | 0 |
| SpInfer-E | 45.0 | 0.00 | 53.6 | 6.5 | 49.0 | 32.5 | 21.1 | 158.2 | 8.28 | 0.0 / 232.6 / 196.6 | 0 |
| cuBLAS bf16 | 101.1 | 0.12 | 88.8 | 0.0 | 33.0 | 26.2 | 35.0 | 294.9 | 16.00 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 71.9 | 0.00 | 52.7 | 8.3 | 51.6 | 36.2 | 21.7 | 303.1 | 7.11 | 0.0 / 359.4 / 196.6 | 0 |

**Wanda 50 %, batch 32**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 52.4 | 0.00 | 61.7 | 9.8 | 35.7 | 36.5 | 24.3 | 98.9 | 6.04 | 12.3 / 49.9 / 589.8 | 0 |
| SpInfer | 57.8 | 0.00 | 70.7 | 4.7 | 55.8 | 37.4 | 32.7 | 158.2 | 9.92 | 0.0 / 257.2 / 393.2 | 0 |
| SpInfer-E | 45.4 | 0.00 | 53.0 | 5.4 | 59.4 | 34.3 | 26.8 | 158.2 | 9.36 | 0.0 / 232.6 / 393.2 | 0 |
| cuBLAS bf16 | 101.5 | 0.00 | 84.9 | 0.0 | 19.4 | 12.3 | 33.4 | 0.0 | 16.00 | 0.0 / 345.6 / 598.3 | 0 |
| ZipGEMM (dense) | 72.3 | 0.00 | 51.4 | 6.9 | 58.2 | 36.5 | 24.7 | 303.1 | 7.91 | 0.0 / 359.4 / 393.2 | 0 |

**Wanda 50 %, batch 64**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 53.7 | 0.00 | 61.5 | 5.1 | 51.3 | 34.2 | 25.0 | 98.9 | 8.54 | 12.3 / 99.8 / 592.8 | 0 |
| SpInfer | 58.6 | 0.00 | 66.8 | 3.8 | 66.9 | 40.8 | 42.6 | 158.2 | 11.18 | 0.0 / 359.1 / 786.4 | 0 |
| SpInfer-E | 46.2 | 0.00 | 48.6 | 4.2 | 70.5 | 36.4 | 35.2 | 158.2 | 10.82 | 0.0 / 334.5 / 786.4 | 0 |
| cuBLAS bf16 | 102.3 | 0.08 | 75.4 | 0.0 | 31.9 | 13.0 | 29.7 | 0.0 | 16.00 | 0.0 / 322.6 / 594.4 | 0 |
| ZipGEMM (dense) | 73.1 | 0.00 | 49.4 | 5.4 | 66.9 | 37.6 | 30.6 | 303.1 | 9.14 | 0.0 / 457.7 / 786.4 | 0 |

**Wanda 60 %, batch 1**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 41.1 | 0.00 | 73.9 | 61.7 | 6.1 | 38.0 | 29.3 | 98.9 | 1.35 | 12.3 / 24.6 / 393.2 | 0 |
| cuBLAS bf16 | 100.7 | 0.02 | 89.0 | 1.5 | 4.7 | 16.5 | 34.9 | 221.2 | 15.11 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 71.5 | 0.00 | 52.5 | 10.2 | 43.1 | 38.1 | 20.8 | 303.1 | 6.09 | 0.0 / 359.4 / 196.6 | 0 |

**Wanda 60 %, batch 8**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 41.4 | 0.00 | 70.6 | 17.2 | 27.3 | 37.7 | 28.0 | 98.9 | 4.00 | 12.3 / 24.6 / 393.2 | 0 |
| SpInfer | 47.1 | 0.00 | 65.2 | 7.2 | 41.4 | 38.1 | 25.7 | 158.2 | 7.74 | 0.0 / 238.4 / 196.6 | 0 |
| SpInfer-E | 37.2 | 0.00 | 47.2 | 8.5 | 42.8 | 32.9 | 18.6 | 158.2 | 7.04 | 0.0 / 216.4 / 196.6 | 0 |
| cuBLAS bf16 | 100.9 | 0.11 | 89.1 | 0.0 | 20.0 | 26.2 | 35.0 | 245.8 | 16.00 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 71.7 | 0.00 | 51.3 | 9.2 | 47.4 | 37.1 | 20.2 | 303.1 | 6.65 | 0.0 / 359.4 / 196.6 | 0 |

**Wanda 60 %, batch 16**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 41.7 | 0.00 | 56.0 | 10.0 | 40.8 | 36.2 | 22.1 | 99.1 | 5.98 | 12.3 / 49.2 / 786.4 | 0 |
| SpInfer | 47.3 | 0.00 | 61.5 | 6.3 | 48.9 | 36.2 | 24.3 | 158.2 | 8.41 | 0.0 / 238.4 / 196.6 | 0 |
| SpInfer-E | 37.4 | 0.00 | 47.7 | 7.3 | 51.5 | 33.4 | 19.8 | 158.2 | 7.82 | 0.0 / 216.4 / 196.6 | 0 |
| cuBLAS bf16 | 101.1 | 0.10 | 88.5 | 0.0 | 33.0 | 26.0 | 34.9 | 294.9 | 16.00 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 71.9 | 0.00 | 52.7 | 8.3 | 51.6 | 36.2 | 21.7 | 303.1 | 7.11 | 0.0 / 359.4 / 196.6 | 0 |

**Wanda 60 %, batch 32**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 42.4 | 0.00 | 52.8 | 9.8 | 40.7 | 34.4 | 20.8 | 98.9 | 6.04 | 12.3 / 49.9 / 589.8 | 0 |
| SpInfer | 47.7 | 0.00 | 62.2 | 5.2 | 58.9 | 39.0 | 31.1 | 158.2 | 9.46 | 0.0 / 238.4 / 393.2 | 0 |
| SpInfer-E | 37.8 | 0.00 | 46.9 | 5.8 | 62.3 | 35.0 | 25.7 | 158.2 | 9.03 | 0.0 / 216.4 / 393.2 | 0 |
| cuBLAS bf16 | 101.5 | 0.19 | 85.8 | 0.0 | 19.4 | 11.8 | 33.7 | 0.0 | 16.00 | 0.0 / 345.6 / 598.3 | 0 |
| ZipGEMM (dense) | 72.3 | 0.00 | 51.4 | 6.9 | 58.2 | 36.5 | 24.7 | 303.1 | 7.91 | 0.0 / 359.4 / 393.2 | 0 |

**Wanda 60 %, batch 64**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 43.7 | 0.00 | 52.6 | 5.1 | 56.4 | 33.7 | 23.9 | 98.9 | 8.54 | 12.3 / 99.8 / 592.8 | 0 |
| SpInfer | 48.5 | 0.00 | 57.0 | 4.1 | 69.9 | 41.3 | 40.4 | 158.2 | 10.88 | 0.0 / 340.3 / 786.4 | 0 |
| SpInfer-E | 38.6 | 0.00 | 42.6 | 4.4 | 73.3 | 36.9 | 34.4 | 158.2 | 10.62 | 0.0 / 318.3 / 786.4 | 0 |
| cuBLAS bf16 | 102.3 | 0.08 | 76.1 | 0.0 | 31.9 | 13.2 | 30.0 | 0.0 | 16.00 | 0.0 / 322.6 / 594.4 | 0 |
| ZipGEMM (dense) | 73.1 | 0.00 | 49.4 | 5.4 | 66.9 | 37.6 | 30.6 | 303.1 | 9.14 | 0.0 / 457.7 / 786.4 | 0 |


### Instruction mix (share of executed warp instructions, by pipe; plus selected operation counts)

**Wanda 50 %, batch 1**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 33.7 | 0.0 | 0.0 | 8.0 | 0.6 | 0.0 | 0.0 | 0.0 | 9.4 | 0.41 / 1.08 | 30.7 |
| cuBLAS bf16 | 6.4 | 0.0 | 0.0 | 38.9 | 6.1 | 0.0 | 0.0 | 0.0 | 0.9 | 1.60 / 0.44 | 32.0 |
| ZipGEMM (dense) | 53.9 | 0.0 | 0.0 | 12.5 | 0.4 | 0.0 | 0.0 | 0.0 | 1.0 | 3.75 / 0.01 | 31.9 |

**Wanda 50 %, batch 8**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 33.7 | 0.0 | 0.0 | 8.0 | 0.6 | 0.0 | 0.0 | 0.0 | 9.5 | 0.41 / 1.08 | 30.7 |
| SpInfer | 24.0 | 0.0 | 0.0 | 15.5 | 0.8 | 0.0 | 0.0 | 0.0 | 1.6 | 2.37 / 0.01 | 31.9 |
| SpInfer-E | 31.8 | 0.0 | 0.0 | 11.2 | 0.6 | 0.0 | 0.0 | 0.0 | 1.9 | 2.18 / 0.12 | 31.5 |
| cuBLAS bf16 | 6.5 | 0.0 | 0.0 | 61.1 | 12.1 | 0.0 | 0.0 | 0.0 | 1.1 | 3.15 / 0.40 | 32.0 |
| ZipGEMM (dense) | 53.0 | 0.0 | 0.0 | 12.8 | 0.4 | 0.0 | 0.0 | 0.0 | 1.0 | 3.76 / 0.01 | 31.9 |

**Wanda 50 %, batch 16**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 38.7 | 0.0 | 0.0 | 8.3 | 1.0 | 0.0 | 0.0 | 0.0 | 8.4 | 0.41 / 1.08 | 30.9 |
| SpInfer | 24.3 | 0.0 | 0.0 | 15.4 | 1.6 | 0.0 | 0.0 | 0.0 | 1.6 | 2.37 / 0.01 | 31.9 |
| SpInfer-E | 32.0 | 0.0 | 0.0 | 11.1 | 1.2 | 0.0 | 0.0 | 0.0 | 1.9 | 2.19 / 0.12 | 31.5 |
| cuBLAS bf16 | 6.5 | 0.0 | 0.0 | 61.1 | 12.1 | 0.0 | 0.0 | 0.0 | 1.1 | 3.15 / 0.40 | 32.0 |
| ZipGEMM (dense) | 53.3 | 0.0 | 0.0 | 12.7 | 0.7 | 0.0 | 0.0 | 0.0 | 1.0 | 3.76 / 0.01 | 31.9 |

**Wanda 50 %, batch 32**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 29.9 | 0.0 | 0.0 | 9.7 | 2.6 | 0.0 | 0.0 | 0.0 | 9.8 | 0.41 / 1.07 | 30.6 |
| SpInfer | 24.8 | 0.0 | 0.0 | 16.0 | 3.2 | 0.0 | 0.0 | 0.0 | 1.5 | 2.39 / 0.03 | 31.9 |
| SpInfer-E | 32.6 | 0.0 | 0.0 | 11.6 | 2.4 | 0.0 | 0.0 | 0.0 | 1.9 | 2.20 / 0.13 | 31.5 |
| cuBLAS bf16 | 6.3 | 0.0 | 0.0 | 20.6 | 25.1 | 0.0 | 0.0 | 0.0 | 0.8 | 0.02 / 0.05 | 32.0 |
| ZipGEMM (dense) | 53.9 | 0.0 | 0.0 | 13.0 | 1.5 | 0.0 | 0.0 | 0.0 | 1.0 | 3.77 / 0.02 | 31.9 |

**Wanda 50 %, batch 64**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 29.8 | 0.0 | 0.0 | 10.5 | 5.3 | 0.0 | 0.0 | 0.0 | 9.6 | 0.41 / 1.07 | 30.5 |
| SpInfer | 26.5 | 0.0 | 0.0 | 17.2 | 5.9 | 0.0 | 0.0 | 0.0 | 1.4 | 2.42 / 0.06 | 31.9 |
| SpInfer-E | 34.3 | 0.0 | 0.0 | 12.8 | 4.6 | 0.0 | 0.0 | 0.0 | 1.8 | 2.23 / 0.16 | 31.5 |
| cuBLAS bf16 | 5.7 | 0.0 | 0.0 | 21.3 | 27.4 | 0.0 | 0.0 | 0.0 | 0.7 | 0.01 / 0.02 | 32.0 |
| ZipGEMM (dense) | 55.5 | 0.0 | 0.0 | 13.6 | 2.8 | 0.0 | 0.0 | 0.0 | 1.0 | 3.79 / 0.03 | 31.9 |

**Wanda 60 %, batch 1**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 32.4 | 0.0 | 0.0 | 7.8 | 0.6 | 0.0 | 0.0 | 0.0 | 9.8 | 0.39 / 0.90 | 31.0 |
| cuBLAS bf16 | 6.4 | 0.0 | 0.0 | 38.9 | 6.1 | 0.0 | 0.0 | 0.0 | 0.9 | 1.60 / 0.44 | 32.0 |
| ZipGEMM (dense) | 53.9 | 0.0 | 0.0 | 12.5 | 0.4 | 0.0 | 0.0 | 0.0 | 1.0 | 3.75 / 0.01 | 31.9 |

**Wanda 60 %, batch 8**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 32.4 | 0.0 | 0.0 | 7.8 | 0.6 | 0.0 | 0.0 | 0.0 | 9.7 | 0.39 / 0.90 | 31.0 |
| SpInfer | 23.7 | 0.0 | 0.0 | 15.4 | 0.8 | 0.0 | 0.0 | 0.0 | 1.5 | 2.37 / 0.01 | 31.8 |
| SpInfer-E | 30.1 | 0.0 | 0.0 | 11.4 | 0.7 | 0.0 | 0.0 | 0.0 | 1.9 | 2.14 / 0.10 | 31.4 |
| cuBLAS bf16 | 6.5 | 0.0 | 0.0 | 61.1 | 12.1 | 0.0 | 0.0 | 0.0 | 1.1 | 3.15 / 0.40 | 32.0 |
| ZipGEMM (dense) | 53.0 | 0.0 | 0.0 | 12.8 | 0.4 | 0.0 | 0.0 | 0.0 | 1.0 | 3.76 / 0.01 | 31.9 |

**Wanda 60 %, batch 16**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 36.9 | 0.0 | 0.0 | 8.2 | 1.1 | 0.0 | 0.0 | 0.0 | 8.5 | 0.39 / 0.89 | 31.1 |
| SpInfer | 24.0 | 0.0 | 0.0 | 15.3 | 1.6 | 0.0 | 0.0 | 0.0 | 1.5 | 2.37 / 0.01 | 31.8 |
| SpInfer-E | 30.4 | 0.0 | 0.0 | 11.3 | 1.3 | 0.0 | 0.0 | 0.0 | 1.9 | 2.15 / 0.10 | 31.4 |
| cuBLAS bf16 | 6.5 | 0.0 | 0.0 | 61.1 | 12.1 | 0.0 | 0.0 | 0.0 | 1.1 | 3.15 / 0.40 | 32.0 |
| ZipGEMM (dense) | 53.3 | 0.0 | 0.0 | 12.7 | 0.7 | 0.0 | 0.0 | 0.0 | 1.0 | 3.76 / 0.01 | 31.9 |

**Wanda 60 %, batch 32**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 27.9 | 0.0 | 0.0 | 9.7 | 2.8 | 0.0 | 0.0 | 0.0 | 10.1 | 0.39 / 0.88 | 30.9 |
| SpInfer | 24.5 | 0.0 | 0.0 | 15.9 | 3.2 | 0.0 | 0.0 | 0.0 | 1.5 | 2.39 / 0.03 | 31.8 |
| SpInfer-E | 31.0 | 0.0 | 0.0 | 11.9 | 2.5 | 0.0 | 0.0 | 0.0 | 1.9 | 2.17 / 0.11 | 31.4 |
| cuBLAS bf16 | 6.3 | 0.0 | 0.0 | 20.6 | 25.1 | 0.0 | 0.0 | 0.0 | 0.8 | 0.02 / 0.05 | 32.0 |
| ZipGEMM (dense) | 53.9 | 0.0 | 0.0 | 13.0 | 1.5 | 0.0 | 0.0 | 0.0 | 1.0 | 3.77 / 0.02 | 31.9 |

**Wanda 60 %, batch 64**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 27.5 | 0.0 | 0.0 | 10.7 | 5.7 | 0.0 | 0.0 | 0.0 | 10.0 | 0.39 / 0.88 | 30.8 |
| SpInfer | 26.2 | 0.0 | 0.0 | 17.1 | 6.0 | 0.0 | 0.0 | 0.0 | 1.4 | 2.42 / 0.06 | 31.9 |
| SpInfer-E | 32.7 | 0.0 | 0.0 | 13.0 | 4.8 | 0.0 | 0.0 | 0.0 | 1.8 | 2.19 / 0.14 | 31.4 |
| cuBLAS bf16 | 5.7 | 0.0 | 0.0 | 21.3 | 27.4 | 0.0 | 0.0 | 0.0 | 0.7 | 0.01 / 0.02 | 32.0 |
| ZipGEMM (dense) | 55.5 | 0.0 | 0.0 | 13.6 | 2.8 | 0.0 | 0.0 | 0.0 | 1.0 | 3.79 / 0.03 | 31.9 |


### Warp-stall breakdown (share of sampled warp states, all reasons ≥ 1 %)

**Wanda 50 %, batch 1**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 31%, wait 21%, short_scoreboard 12%, selected 12%, not_selected 6%, no_instructions 5%, branch_resolving 5%, long_scoreboard 4%, math_pipe_throttle 3% |
| cuBLAS bf16 | long_scoreboard 82%, wait 8%, selected 5%, mio_throttle 2%, short_scoreboard 2% |
| ZipGEMM (dense) | selected 32%, wait 23%, long_scoreboard 23%, short_scoreboard 9%, not_selected 4%, math_pipe_throttle 3%, barrier 2%, no_instructions 2% |

**Wanda 50 %, batch 8**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 30%, wait 21%, selected 12%, short_scoreboard 12%, not_selected 7%, branch_resolving 5%, long_scoreboard 5%, no_instructions 4%, math_pipe_throttle 3% |
| SpInfer | long_scoreboard 49%, selected 13%, wait 12%, short_scoreboard 8%, barrier 6%, mio_throttle 5%, not_selected 3%, math_pipe_throttle 1%, no_instructions 1% |
| SpInfer-E | long_scoreboard 36%, selected 18%, wait 16%, short_scoreboard 9%, barrier 7%, not_selected 4%, mio_throttle 3%, math_pipe_throttle 3%, no_instructions 2%, dispatch_stall 1% |
| cuBLAS bf16 | long_scoreboard 76%, barrier 13%, wait 5%, selected 2%, lg_throttle 2% |
| ZipGEMM (dense) | selected 32%, wait 25%, long_scoreboard 22%, short_scoreboard 6%, not_selected 4%, math_pipe_throttle 4%, barrier 2%, no_instructions 1%, mio_throttle 1% |

**Wanda 50 %, batch 16**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 25%, barrier 20%, short_scoreboard 15%, selected 14%, not_selected 9%, long_scoreboard 4%, branch_resolving 4%, no_instructions 4%, math_pipe_throttle 4%, dispatch_stall 1% |
| SpInfer | long_scoreboard 48%, selected 14%, wait 12%, short_scoreboard 7%, barrier 6%, mio_throttle 6%, not_selected 3%, math_pipe_throttle 2%, no_instructions 1% |
| SpInfer-E | long_scoreboard 32%, selected 19%, wait 15%, short_scoreboard 11%, barrier 7%, not_selected 5%, mio_throttle 4%, math_pipe_throttle 4%, no_instructions 1%, dispatch_stall 1% |
| cuBLAS bf16 | long_scoreboard 73%, barrier 15%, wait 6%, selected 3%, lg_throttle 1% |
| ZipGEMM (dense) | selected 30%, wait 24%, long_scoreboard 23%, short_scoreboard 9%, not_selected 4%, math_pipe_throttle 4%, barrier 2%, no_instructions 2%, mio_throttle 1%, dispatch_stall 1% |

**Wanda 50 %, batch 32**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 27%, barrier 22%, short_scoreboard 14%, selected 11%, branch_resolving 6%, no_instructions 6%, long_scoreboard 5%, not_selected 4%, math_pipe_throttle 3%, dispatch_stall 1% |
| SpInfer | long_scoreboard 42%, selected 14%, wait 13%, short_scoreboard 8%, barrier 6%, mio_throttle 6%, math_pipe_throttle 3%, not_selected 3%, no_instructions 1% |
| SpInfer-E | long_scoreboard 29%, selected 18%, wait 18%, short_scoreboard 10%, barrier 7%, math_pipe_throttle 5%, not_selected 5%, mio_throttle 4%, dispatch_stall 1%, no_instructions 1% |
| cuBLAS bf16 | long_scoreboard 53%, barrier 20%, wait 18%, selected 6%, short_scoreboard 1% |
| ZipGEMM (dense) | selected 30%, wait 26%, long_scoreboard 21%, short_scoreboard 8%, math_pipe_throttle 4%, not_selected 4%, dispatch_stall 2%, no_instructions 1%, barrier 1% |

**Wanda 50 %, batch 64**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 27%, barrier 26%, selected 11%, short_scoreboard 11%, long_scoreboard 7%, branch_resolving 5%, math_pipe_throttle 5%, not_selected 3%, no_instructions 3%, dispatch_stall 1% |
| SpInfer | long_scoreboard 32%, wait 19%, selected 15%, mio_throttle 8%, short_scoreboard 7%, math_pipe_throttle 7%, barrier 6%, not_selected 4%, no_instructions 1%, dispatch_stall 1% |
| SpInfer-E | long_scoreboard 24%, wait 21%, selected 18%, short_scoreboard 10%, math_pipe_throttle 7%, barrier 7%, not_selected 6%, mio_throttle 4%, dispatch_stall 2% |
| cuBLAS bf16 | long_scoreboard 58%, wait 20%, barrier 15%, selected 5% |
| ZipGEMM (dense) | selected 31%, wait 27%, long_scoreboard 20%, short_scoreboard 8%, math_pipe_throttle 5%, not_selected 3%, dispatch_stall 2%, mio_throttle 1%, no_instructions 1% |

**Wanda 60 %, batch 1**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 27%, wait 21%, short_scoreboard 11%, selected 11%, not_selected 9%, long_scoreboard 6%, branch_resolving 5%, math_pipe_throttle 4%, no_instructions 4% |
| cuBLAS bf16 | long_scoreboard 83%, wait 7%, selected 5%, short_scoreboard 2%, mio_throttle 1% |
| ZipGEMM (dense) | selected 32%, wait 23%, long_scoreboard 23%, short_scoreboard 9%, not_selected 4%, math_pipe_throttle 3%, barrier 2%, no_instructions 2% |

**Wanda 60 %, batch 8**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 27%, wait 21%, short_scoreboard 12%, selected 11%, not_selected 9%, long_scoreboard 5%, branch_resolving 5%, no_instructions 4%, math_pipe_throttle 4% |
| SpInfer | long_scoreboard 45%, selected 16%, wait 12%, short_scoreboard 8%, barrier 6%, mio_throttle 5%, not_selected 3%, math_pipe_throttle 1%, dispatch_stall 1% |
| SpInfer-E | long_scoreboard 37%, selected 18%, wait 16%, short_scoreboard 9%, barrier 6%, not_selected 5%, mio_throttle 3%, math_pipe_throttle 3%, no_instructions 1%, dispatch_stall 1% |
| cuBLAS bf16 | long_scoreboard 75%, barrier 14%, wait 5%, selected 2%, lg_throttle 2% |
| ZipGEMM (dense) | selected 32%, wait 25%, long_scoreboard 22%, short_scoreboard 6%, not_selected 4%, math_pipe_throttle 4%, barrier 2%, no_instructions 1%, mio_throttle 1% |

**Wanda 60 %, batch 16**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 25%, barrier 19%, short_scoreboard 17%, selected 13%, not_selected 9%, branch_resolving 4%, no_instructions 4%, math_pipe_throttle 4%, long_scoreboard 4%, dispatch_stall 1% |
| SpInfer | long_scoreboard 45%, selected 16%, wait 12%, short_scoreboard 8%, barrier 6%, mio_throttle 6%, not_selected 4%, math_pipe_throttle 2%, dispatch_stall 1%, no_instructions 1% |
| SpInfer-E | long_scoreboard 32%, selected 18%, wait 16%, short_scoreboard 11%, barrier 7%, not_selected 5%, mio_throttle 3%, math_pipe_throttle 3%, dispatch_stall 1%, no_instructions 1% |
| cuBLAS bf16 | long_scoreboard 75%, barrier 13%, wait 5%, selected 2%, lg_throttle 1% |
| ZipGEMM (dense) | selected 30%, wait 24%, long_scoreboard 23%, short_scoreboard 9%, not_selected 4%, math_pipe_throttle 4%, barrier 2%, no_instructions 2%, mio_throttle 1%, dispatch_stall 1% |

**Wanda 60 %, batch 32**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 27%, barrier 19%, short_scoreboard 13%, selected 13%, branch_resolving 6%, long_scoreboard 5%, no_instructions 5%, not_selected 5%, math_pipe_throttle 4% |
| SpInfer | long_scoreboard 37%, selected 17%, wait 14%, short_scoreboard 9%, barrier 7%, mio_throttle 7%, math_pipe_throttle 4%, not_selected 3%, no_instructions 1% |
| SpInfer-E | long_scoreboard 28%, selected 19%, wait 19%, short_scoreboard 10%, barrier 7%, not_selected 6%, math_pipe_throttle 5%, mio_throttle 4%, dispatch_stall 1%, no_instructions 1% |
| cuBLAS bf16 | long_scoreboard 55%, wait 19%, barrier 17%, selected 5%, short_scoreboard 1% |
| ZipGEMM (dense) | selected 30%, wait 26%, long_scoreboard 21%, short_scoreboard 8%, math_pipe_throttle 4%, not_selected 4%, dispatch_stall 2%, no_instructions 1%, barrier 1% |

**Wanda 60 %, batch 64**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 27%, barrier 23%, short_scoreboard 12%, selected 11%, long_scoreboard 6%, branch_resolving 6%, math_pipe_throttle 5%, no_instructions 3%, not_selected 3%, lg_throttle 2%, dispatch_stall 1% |
| SpInfer | long_scoreboard 27%, wait 20%, selected 15%, mio_throttle 9%, short_scoreboard 8%, math_pipe_throttle 8%, barrier 6%, not_selected 4%, no_instructions 2%, dispatch_stall 2% |
| SpInfer-E | wait 22%, long_scoreboard 22%, selected 17%, short_scoreboard 9%, math_pipe_throttle 8%, barrier 7%, not_selected 6%, mio_throttle 5%, dispatch_stall 2%, no_instructions 1% |
| cuBLAS bf16 | long_scoreboard 59%, wait 18%, barrier 15%, selected 5% |
| ZipGEMM (dense) | selected 31%, wait 27%, long_scoreboard 20%, short_scoreboard 8%, math_pipe_throttle 5%, not_selected 3%, dispatch_stall 2%, mio_throttle 1%, no_instructions 1% |


### Occupancy limiters (max blocks per SM allowed by each resource; the minimum is the limit)

**Wanda 50 %, batch 1**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.6 |
| cuBLAS bf16 | 124 | 32 | 2560 | 16 | 5 | 48 | 24 | 2.7 | 4.6 |
| ZipGEMM (dense) | 128 | 128 | 256 | 4 | 6 | 12 | 24 | 0.3 | 5.6 |

**Wanda 50 %, batch 8**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.5 |
| SpInfer | 111 | 128 | 448 | 4 | 10 | 12 | 24 | 0.6 | 9.4 |
| SpInfer-E | 112 | 128 | 448 | 4 | 7 | 12 | 24 | 0.6 | 9.4 |
| cuBLAS bf16 | 72 | 128 | 512 | 7 | 5 | 12 | 24 | 0.5 | 10.8 |
| ZipGEMM (dense) | 128 | 128 | 256 | 4 | 6 | 12 | 24 | 0.3 | 5.6 |

**Wanda 50 %, batch 16**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.4 |
| SpInfer | 115 | 128 | 448 | 4 | 10 | 12 | 24 | 0.6 | 9.3 |
| SpInfer-E | 115 | 128 | 448 | 4 | 7 | 12 | 24 | 0.6 | 9.4 |
| cuBLAS bf16 | 72 | 128 | 512 | 7 | 5 | 12 | 24 | 0.5 | 10.8 |
| ZipGEMM (dense) | 128 | 128 | 256 | 4 | 6 | 12 | 24 | 0.3 | 5.6 |

**Wanda 50 %, batch 32**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 151 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.9 |
| SpInfer | 124 | 128 | 448 | 4 | 7 | 12 | 24 | 0.6 | 9.4 |
| SpInfer-E | 123 | 128 | 448 | 4 | 5 | 12 | 24 | 0.6 | 9.4 |
| cuBLAS bf16 | 156 | 128 | 352 | 3 | 1 | 12 | 24 | 1.9 | 4.0 |
| ZipGEMM (dense) | 130 | 128 | 256 | 3 | 4 | 12 | 24 | 0.5 | 5.6 |

**Wanda 50 %, batch 64**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 150 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.8 |
| SpInfer | 140 | 128 | 448 | 3 | 4 | 12 | 24 | 0.8 | 9.5 |
| SpInfer-E | 140 | 128 | 448 | 3 | 3 | 12 | 24 | 0.8 | 9.4 |
| cuBLAS bf16 | 156 | 128 | 192 | 3 | 1 | 12 | 24 | 1.0 | 4.0 |
| ZipGEMM (dense) | 168 | 128 | 256 | 3 | 3 | 12 | 24 | 0.5 | 5.6 |

**Wanda 60 %, batch 1**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 52 | 256 | 564 | 4 | 3 | 6 | 24 | 1.0 | 22.6 |
| cuBLAS bf16 | 124 | 32 | 2560 | 16 | 5 | 48 | 24 | 2.7 | 4.6 |
| ZipGEMM (dense) | 128 | 128 | 256 | 4 | 6 | 12 | 24 | 0.3 | 5.6 |

**Wanda 60 %, batch 8**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 52 | 256 | 564 | 4 | 3 | 6 | 24 | 1.0 | 22.1 |
| SpInfer | 111 | 128 | 448 | 4 | 10 | 12 | 24 | 0.6 | 9.2 |
| SpInfer-E | 112 | 128 | 448 | 4 | 7 | 12 | 24 | 0.6 | 9.3 |
| cuBLAS bf16 | 72 | 128 | 512 | 7 | 5 | 12 | 24 | 0.5 | 10.7 |
| ZipGEMM (dense) | 128 | 128 | 256 | 4 | 6 | 12 | 24 | 0.3 | 5.6 |

**Wanda 60 %, batch 16**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.4 |
| SpInfer | 115 | 128 | 448 | 4 | 10 | 12 | 24 | 0.6 | 9.3 |
| SpInfer-E | 115 | 128 | 448 | 4 | 7 | 12 | 24 | 0.6 | 9.4 |
| cuBLAS bf16 | 72 | 128 | 512 | 7 | 5 | 12 | 24 | 0.5 | 10.8 |
| ZipGEMM (dense) | 128 | 128 | 256 | 4 | 6 | 12 | 24 | 0.3 | 5.6 |

**Wanda 60 %, batch 32**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 151 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.6 |
| SpInfer | 124 | 128 | 448 | 4 | 7 | 12 | 24 | 0.6 | 9.3 |
| SpInfer-E | 123 | 128 | 448 | 4 | 5 | 12 | 24 | 0.6 | 9.3 |
| cuBLAS bf16 | 156 | 128 | 352 | 3 | 1 | 12 | 24 | 1.9 | 4.0 |
| ZipGEMM (dense) | 130 | 128 | 256 | 3 | 4 | 12 | 24 | 0.5 | 5.6 |

**Wanda 60 %, batch 64**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 150 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.6 |
| SpInfer | 140 | 128 | 448 | 3 | 4 | 12 | 24 | 0.8 | 9.4 |
| SpInfer-E | 140 | 128 | 448 | 3 | 3 | 12 | 24 | 0.8 | 9.3 |
| cuBLAS bf16 | 156 | 128 | 192 | 3 | 1 | 12 | 24 | 1.0 | 4.0 |
| ZipGEMM (dense) | 168 | 128 | 256 | 3 | 3 | 12 | 24 | 0.5 | 5.6 |


### Roofline position (dense-equivalent work 2·M·K·N; all six multiply full dense tiles on tensor cores)

**Wanda 50 %, batch 1**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 47.4 | 51.1 | 1.97 | 2.12 | 1.079 |
| cuBLAS bf16 | 70.8 | 100.7 | 1.00 | 1.42 | 1.422 |
| ZipGEMM (dense) | 85.4 | 71.5 | 1.41 | 1.18 | 0.837 |

**Wanda 50 %, batch 8**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 48.0 | 51.4 | 15.66 | 16.78 | 1.071 |
| SpInfer | 49.4 | 57.2 | 14.09 | 16.30 | 1.157 |
| SpInfer-E | 52.6 | 44.8 | 17.98 | 15.31 | 0.852 |
| cuBLAS bf16 | 71.1 | 100.9 | 7.98 | 11.32 | 1.419 |
| ZipGEMM (dense) | 87.6 | 71.7 | 11.24 | 9.19 | 0.818 |

**Wanda 50 %, batch 16**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 50.4 | 51.7 | 31.12 | 31.98 | 1.027 |
| SpInfer | 49.7 | 57.4 | 28.07 | 32.43 | 1.155 |
| SpInfer-E | 52.6 | 45.0 | 35.80 | 30.63 | 0.856 |
| cuBLAS bf16 | 71.3 | 101.2 | 15.92 | 22.58 | 1.419 |
| ZipGEMM (dense) | 85.5 | 71.9 | 22.41 | 18.83 | 0.840 |

**Wanda 50 %, batch 32**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 53.3 | 52.4 | 61.42 | 60.42 | 0.984 |
| SpInfer | 51.2 | 57.8 | 55.76 | 62.88 | 1.128 |
| SpInfer-E | 53.7 | 45.4 | 70.98 | 60.03 | 0.846 |
| cuBLAS bf16 | 74.9 | 101.5 | 31.74 | 43.00 | 1.355 |
| ZipGEMM (dense) | 88.1 | 72.3 | 44.57 | 36.56 | 0.820 |

**Wanda 50 %, batch 64**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 54.8 | 53.7 | 119.91 | 117.60 | 0.981 |
| SpInfer | 54.9 | 58.6 | 110.03 | 117.25 | 1.066 |
| SpInfer-E | 59.6 | 46.2 | 139.53 | 108.18 | 0.775 |
| cuBLAS bf16 | 85.0 | 102.4 | 62.94 | 75.83 | 1.205 |
| ZipGEMM (dense) | 92.7 | 73.1 | 88.19 | 69.52 | 0.788 |

**Wanda 60 %, batch 1**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 34.8 | 41.1 | 2.45 | 2.89 | 1.179 |
| cuBLAS bf16 | 70.9 | 100.7 | 1.00 | 1.42 | 1.420 |
| ZipGEMM (dense) | 85.4 | 71.5 | 1.41 | 1.18 | 0.837 |

**Wanda 60 %, batch 8**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 36.8 | 41.4 | 19.47 | 21.90 | 1.125 |
| SpInfer | 45.3 | 47.1 | 17.09 | 17.77 | 1.040 |
| SpInfer-E | 49.5 | 37.2 | 21.62 | 16.28 | 0.753 |
| cuBLAS bf16 | 70.9 | 101.0 | 7.97 | 11.35 | 1.423 |
| ZipGEMM (dense) | 87.6 | 71.7 | 11.24 | 9.19 | 0.818 |

**Wanda 60 %, batch 16**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 46.7 | 41.7 | 38.62 | 34.52 | 0.894 |
| SpInfer | 48.2 | 47.3 | 34.04 | 33.40 | 0.981 |
| SpInfer-E | 49.3 | 37.4 | 43.01 | 32.68 | 0.760 |
| cuBLAS bf16 | 71.6 | 101.2 | 15.92 | 22.48 | 1.412 |
| ZipGEMM (dense) | 85.5 | 71.9 | 22.41 | 18.83 | 0.840 |

**Wanda 60 %, batch 32**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 50.4 | 42.4 | 75.98 | 63.95 | 0.842 |
| SpInfer | 48.0 | 47.7 | 67.52 | 67.06 | 0.993 |
| SpInfer-E | 50.6 | 37.8 | 85.13 | 63.63 | 0.747 |
| cuBLAS bf16 | 74.1 | 101.7 | 31.68 | 43.45 | 1.371 |
| ZipGEMM (dense) | 88.1 | 72.3 | 44.57 | 36.56 | 0.820 |

**Wanda 60 %, batch 64**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 52.1 | 43.7 | 147.50 | 123.74 | 0.839 |
| SpInfer | 53.3 | 48.5 | 132.85 | 120.84 | 0.910 |
| SpInfer-E | 56.9 | 38.6 | 166.78 | 113.23 | 0.679 |
| cuBLAS bf16 | 84.3 | 102.4 | 62.94 | 76.40 | 1.214 |
| ZipGEMM (dense) | 92.7 | 73.1 | 88.19 | 69.52 | 0.788 |

