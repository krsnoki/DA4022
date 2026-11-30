## Full Nsight Compute comparison, Qwen3-8B o 4096×4096

### Memory hierarchy

**Wanda 50 %, batch 1**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 17.1 | 0.00 | 53.8 | 55.2 | 9.2 | 26.3 | 21.5 | 33.1 | 1.41 | 4.1 / 8.2 / 131.1 | 0 |
| ZipGEMM (dense) | 23.9 | 0.00 | 47.3 | 10.7 | 43.9 | 33.7 | 18.7 | 106.5 | 5.93 | 0.0 / 121.9 / 65.5 | 0 |

**Wanda 50 %, batch 8**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 17.3 | 0.00 | 56.1 | 13.9 | 33.3 | 27.7 | 22.6 | 33.1 | 4.41 | 4.1 / 8.2 / 131.1 | 0 |
| cuBLAS bf16 | 33.6 | 0.00 | 82.7 | 0.0 | 20.3 | 24.6 | 33.1 | 81.9 | 16.00 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 23.9 | 0.00 | 46.6 | 9.8 | 48.0 | 33.3 | 18.5 | 106.5 | 6.48 | 0.0 / 121.9 / 65.5 | 0 |

**Wanda 50 %, batch 16**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 17.5 | 0.00 | 52.2 | 7.5 | 48.6 | 30.5 | 21.1 | 33.1 | 6.69 | 4.1 / 16.4 / 262.1 | 0 |
| cuBLAS bf16 | 33.7 | 0.00 | 80.7 | 0.0 | 32.8 | 24.1 | 32.3 | 98.3 | 16.00 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 24.0 | 0.00 | 46.9 | 9.0 | 51.9 | 33.5 | 19.7 | 106.5 | 6.93 | 0.0 / 121.9 / 65.5 | 0 |

**Wanda 50 %, batch 32**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 17.8 | 0.00 | 52.3 | 7.8 | 40.7 | 28.2 | 21.0 | 33.0 | 6.14 | 4.1 / 17.1 / 165.3 | 0 |
| cuBLAS bf16 | 33.9 | 0.00 | 77.8 | 0.0 | 19.4 | 11.3 | 31.0 | 0.0 | 16.00 | 0.0 / 149.0 / 205.1 | 0 |
| ZipGEMM (dense) | 24.1 | 0.00 | 46.0 | 7.9 | 58.0 | 34.1 | 22.7 | 106.5 | 7.72 | 0.0 / 121.9 / 131.1 | 0 |

**Wanda 50 %, batch 64**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 18.6 | 0.00 | 48.0 | 4.1 | 56.0 | 29.9 | 24.5 | 33.0 | 8.65 | 4.1 / 34.2 / 262.1 | 0 |
| cuBLAS bf16 | 34.1 | 0.00 | 82.1 | 0.0 | 48.0 | 15.5 | 34.3 | 0.0 | 16.00 | 0.0 / 117.5 / 200.4 | 0 |
| ZipGEMM (dense) | 24.4 | 0.00 | 43.9 | 6.5 | 66.1 | 35.1 | 27.9 | 106.5 | 8.95 | 0.0 / 154.6 / 262.1 | 0 |

**Wanda 60 %, batch 1**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 13.8 | 0.00 | 49.9 | 57.7 | 9.3 | 26.6 | 20.0 | 33.1 | 1.34 | 4.1 / 8.2 / 131.1 | 0 |
| ZipGEMM (dense) | 23.9 | 0.00 | 47.3 | 10.7 | 43.9 | 33.7 | 18.7 | 106.5 | 5.93 | 0.0 / 121.9 / 65.5 | 0 |

**Wanda 60 %, batch 8**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 13.9 | 0.00 | 49.4 | 15.1 | 31.2 | 26.8 | 19.8 | 33.1 | 3.99 | 4.1 / 8.2 / 131.1 | 0 |
| SpInfer | 15.7 | 0.00 | 53.6 | 8.2 | 41.8 | 31.7 | 21.5 | 58.4 | 7.38 | 0.0 / 82.0 / 65.5 | 0 |
| SpInfer-E | 12.4 | 0.00 | 39.1 | 10.1 | 43.2 | 27.7 | 15.6 | 59.9 | 6.55 | 0.0 / 76.2 / 65.5 | 0 |
| cuBLAS bf16 | 33.6 | 0.00 | 81.8 | 0.0 | 20.3 | 24.1 | 32.7 | 81.9 | 16.00 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 23.9 | 0.00 | 46.6 | 9.8 | 48.0 | 33.3 | 18.5 | 106.5 | 6.48 | 0.0 / 121.9 / 65.5 | 0 |

**Wanda 60 %, batch 16**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 14.2 | 0.00 | 44.3 | 14.4 | 32.7 | 25.1 | 17.7 | 33.0 | 4.11 | 4.1 / 8.6 / 131.1 | 0 |
| SpInfer | 15.8 | 0.00 | 52.2 | 7.6 | 48.8 | 30.9 | 21.4 | 58.4 | 8.04 | 0.0 / 82.0 / 65.5 | 0 |
| SpInfer-E | 12.5 | 0.00 | 39.2 | 8.7 | 51.3 | 27.7 | 17.0 | 58.4 | 7.41 | 0.0 / 75.4 / 65.5 | 0 |
| cuBLAS bf16 | 33.7 | 0.00 | 83.2 | 0.0 | 32.9 | 24.7 | 33.4 | 98.3 | 16.00 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 24.0 | 0.00 | 46.9 | 9.0 | 51.9 | 33.5 | 19.7 | 106.5 | 6.93 | 0.0 / 121.9 / 65.5 | 0 |

**Wanda 60 %, batch 32**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 14.6 | 0.00 | 41.7 | 7.8 | 46.5 | 26.2 | 16.6 | 33.0 | 6.14 | 4.1 / 17.1 / 196.6 | 0 |
| SpInfer | 15.9 | 0.00 | 51.8 | 7.2 | 57.8 | 33.5 | 27.5 | 59.9 | 9.00 | 0.0 / 82.8 / 131.1 | 0 |
| SpInfer-E | 12.6 | 0.00 | 38.6 | 7.5 | 61.2 | 29.3 | 22.3 | 58.4 | 8.61 | 0.0 / 75.4 / 131.1 | 0 |
| cuBLAS bf16 | 33.9 | 0.00 | 78.3 | 0.0 | 19.4 | 11.3 | 31.2 | 0.0 | 16.00 | 0.0 / 149.0 / 205.1 | 0 |
| ZipGEMM (dense) | 24.1 | 0.00 | 46.0 | 7.9 | 58.0 | 34.1 | 22.7 | 106.5 | 7.72 | 0.0 / 121.9 / 131.1 | 0 |

**Wanda 60 %, batch 64**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 15.3 | 0.00 | 42.0 | 4.1 | 60.8 | 29.5 | 23.5 | 33.0 | 8.65 | 4.1 / 34.2 / 262.1 | 0 |
| SpInfer | 16.2 | 0.00 | 47.9 | 5.9 | 68.0 | 35.5 | 36.1 | 58.4 | 10.55 | 0.0 / 117.9 / 262.1 | 0 |
| SpInfer-E | 12.9 | 0.00 | 35.4 | 6.4 | 71.0 | 31.4 | 30.3 | 58.4 | 10.23 | 0.0 / 111.2 / 262.1 | 0 |
| cuBLAS bf16 | 34.1 | 0.00 | 81.7 | 0.0 | 48.0 | 15.4 | 34.1 | 0.0 | 16.00 | 0.0 / 117.5 / 200.4 | 0 |
| ZipGEMM (dense) | 24.4 | 0.00 | 43.9 | 6.5 | 66.1 | 35.1 | 27.9 | 106.5 | 8.95 | 0.0 / 154.6 / 262.1 | 0 |


### Instruction mix (share of executed warp instructions, by pipe; plus selected operation counts)

**Wanda 50 %, batch 1**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 11.6 | 0.0 | 0.0 | 7.7 | 0.6 | 0.0 | 0.0 | 0.0 | 10.2 | 0.13 / 0.36 | 30.9 |
| ZipGEMM (dense) | 18.2 | 0.0 | 0.0 | 12.5 | 0.4 | 0.0 | 0.0 | 0.0 | 1.0 | 1.26 / 0.01 | 31.9 |

**Wanda 50 %, batch 8**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 11.5 | 0.0 | 0.0 | 7.8 | 0.6 | 0.0 | 0.0 | 0.0 | 10.3 | 0.13 / 0.36 | 30.9 |
| cuBLAS bf16 | 2.6 | 0.0 | 0.0 | 51.3 | 9.9 | 0.0 | 0.0 | 0.0 | 1.5 | 1.05 / 0.14 | 32.0 |
| ZipGEMM (dense) | 17.9 | 0.0 | 0.0 | 12.8 | 0.4 | 0.0 | 0.0 | 0.0 | 1.0 | 1.27 / 0.01 | 31.9 |

**Wanda 50 %, batch 16**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 13.2 | 0.0 | 0.0 | 8.1 | 1.0 | 0.0 | 0.0 | 0.0 | 9.1 | 0.13 / 0.36 | 31.1 |
| cuBLAS bf16 | 2.6 | 0.0 | 0.0 | 51.3 | 9.9 | 0.0 | 0.0 | 0.0 | 1.5 | 1.05 / 0.14 | 32.0 |
| ZipGEMM (dense) | 18.0 | 0.0 | 0.0 | 12.7 | 0.7 | 0.0 | 0.0 | 0.0 | 1.0 | 1.27 / 0.01 | 31.9 |

**Wanda 50 %, batch 32**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 9.4 | 0.0 | 0.0 | 10.0 | 2.8 | 0.0 | 0.0 | 0.0 | 10.7 | 0.13 / 0.35 | 30.6 |
| cuBLAS bf16 | 2.9 | 0.0 | 0.0 | 18.8 | 18.2 | 0.0 | 0.0 | 0.0 | 1.1 | 0.02 / 0.05 | 32.0 |
| ZipGEMM (dense) | 18.2 | 0.0 | 0.0 | 13.0 | 1.4 | 0.0 | 0.0 | 0.0 | 1.0 | 1.28 / 0.02 | 31.9 |

**Wanda 50 %, batch 64**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 11.2 | 0.0 | 0.0 | 10.0 | 4.7 | 0.0 | 0.0 | 0.0 | 10.8 | 0.13 / 0.35 | 30.9 |
| cuBLAS bf16 | 2.4 | 0.0 | 0.0 | 17.8 | 21.6 | 0.0 | 0.0 | 0.0 | 1.1 | 0.01 / 0.02 | 32.0 |
| ZipGEMM (dense) | 18.8 | 0.0 | 0.0 | 13.8 | 2.8 | 0.0 | 0.0 | 0.0 | 1.0 | 1.29 / 0.03 | 31.9 |

**Wanda 60 %, batch 1**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 11.0 | 0.0 | 0.0 | 7.7 | 0.6 | 0.0 | 0.0 | 0.0 | 10.2 | 0.13 / 0.31 | 31.0 |
| ZipGEMM (dense) | 18.2 | 0.0 | 0.0 | 12.5 | 0.4 | 0.0 | 0.0 | 0.0 | 1.0 | 1.26 / 0.01 | 31.9 |

**Wanda 60 %, batch 8**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 11.0 | 0.0 | 0.0 | 7.7 | 0.6 | 0.0 | 0.0 | 0.0 | 10.3 | 0.13 / 0.31 | 31.0 |
| SpInfer | 8.1 | 0.0 | 0.0 | 15.3 | 0.8 | 0.0 | 0.0 | 0.0 | 1.5 | 0.79 / 0.01 | 31.9 |
| SpInfer-E | 10.3 | 0.0 | 0.0 | 11.4 | 0.6 | 0.0 | 0.0 | 0.0 | 1.9 | 0.72 / 0.04 | 31.4 |
| cuBLAS bf16 | 2.6 | 0.0 | 0.0 | 51.3 | 9.9 | 0.0 | 0.0 | 0.0 | 1.5 | 1.05 / 0.14 | 32.0 |
| ZipGEMM (dense) | 17.9 | 0.0 | 0.0 | 12.8 | 0.4 | 0.0 | 0.0 | 0.0 | 1.0 | 1.27 / 0.01 | 31.9 |

**Wanda 60 %, batch 16**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 9.1 | 0.0 | 0.0 | 8.9 | 1.4 | 0.0 | 0.0 | 0.0 | 10.9 | 0.13 / 0.30 | 30.7 |
| SpInfer | 8.3 | 0.0 | 0.0 | 15.2 | 1.6 | 0.0 | 0.0 | 0.0 | 1.5 | 0.80 / 0.01 | 31.9 |
| SpInfer-E | 10.4 | 0.0 | 0.0 | 11.4 | 1.3 | 0.0 | 0.0 | 0.0 | 1.9 | 0.72 / 0.04 | 31.4 |
| cuBLAS bf16 | 2.6 | 0.0 | 0.0 | 51.3 | 9.9 | 0.0 | 0.0 | 0.0 | 1.5 | 1.05 / 0.14 | 32.0 |
| ZipGEMM (dense) | 18.0 | 0.0 | 0.0 | 12.7 | 0.7 | 0.0 | 0.0 | 0.0 | 1.0 | 1.27 / 0.01 | 31.9 |

**Wanda 60 %, batch 32**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 9.8 | 0.0 | 0.0 | 9.4 | 2.7 | 0.0 | 0.0 | 0.0 | 10.5 | 0.13 / 0.30 | 30.8 |
| SpInfer | 8.6 | 0.0 | 0.0 | 16.0 | 3.0 | 0.0 | 0.0 | 0.0 | 1.6 | 0.82 / 0.03 | 31.9 |
| SpInfer-E | 10.7 | 0.0 | 0.0 | 12.1 | 2.5 | 0.0 | 0.0 | 0.0 | 1.9 | 0.74 / 0.05 | 31.5 |
| cuBLAS bf16 | 2.9 | 0.0 | 0.0 | 18.8 | 18.2 | 0.0 | 0.0 | 0.0 | 1.1 | 0.02 / 0.05 | 32.0 |
| ZipGEMM (dense) | 18.2 | 0.0 | 0.0 | 13.0 | 1.4 | 0.0 | 0.0 | 0.0 | 1.0 | 1.28 / 0.02 | 31.9 |

**Wanda 60 %, batch 64**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 10.6 | 0.0 | 0.0 | 10.2 | 5.0 | 0.0 | 0.0 | 0.0 | 11.2 | 0.13 / 0.30 | 30.9 |
| SpInfer | 9.2 | 0.0 | 0.0 | 17.5 | 5.7 | 0.0 | 0.0 | 0.0 | 1.4 | 0.84 / 0.05 | 31.9 |
| SpInfer-E | 11.3 | 0.0 | 0.0 | 13.5 | 4.6 | 0.0 | 0.0 | 0.0 | 1.8 | 0.76 / 0.08 | 31.5 |
| cuBLAS bf16 | 2.4 | 0.0 | 0.0 | 17.8 | 21.6 | 0.0 | 0.0 | 0.0 | 1.1 | 0.01 / 0.02 | 32.0 |
| ZipGEMM (dense) | 18.8 | 0.0 | 0.0 | 13.8 | 2.8 | 0.0 | 0.0 | 0.0 | 1.0 | 1.29 / 0.03 | 31.9 |


### Warp-stall breakdown (share of sampled warp states, all reasons ≥ 1 %)

**Wanda 50 %, batch 1**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 29%, wait 19%, long_scoreboard 14%, selected 11%, short_scoreboard 9%, no_instructions 6%, branch_resolving 5%, not_selected 4%, math_pipe_throttle 3% |
| ZipGEMM (dense) | selected 30%, long_scoreboard 24%, wait 23%, short_scoreboard 8%, math_pipe_throttle 4%, not_selected 4%, barrier 2%, no_instructions 2%, dispatch_stall 1% |

**Wanda 50 %, batch 8**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 29%, wait 19%, long_scoreboard 13%, short_scoreboard 11%, selected 8%, no_instructions 6%, branch_resolving 6%, not_selected 5%, math_pipe_throttle 3% |
| cuBLAS bf16 | long_scoreboard 76%, barrier 9%, wait 6%, selected 3%, short_scoreboard 2%, lg_throttle 1%, no_instructions 1% |
| ZipGEMM (dense) | selected 31%, wait 24%, long_scoreboard 24%, short_scoreboard 6%, not_selected 4%, math_pipe_throttle 3%, barrier 3%, no_instructions 1%, branch_resolving 1%, mio_throttle 1% |

**Wanda 50 %, batch 16**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 24%, barrier 22%, short_scoreboard 12%, selected 11%, long_scoreboard 10%, not_selected 7%, branch_resolving 5%, no_instructions 4%, math_pipe_throttle 3% |
| cuBLAS bf16 | long_scoreboard 82%, wait 6%, barrier 5%, selected 3%, short_scoreboard 1%, lg_throttle 1% |
| ZipGEMM (dense) | selected 28%, long_scoreboard 25%, wait 23%, short_scoreboard 10%, not_selected 3%, math_pipe_throttle 3%, barrier 3%, no_instructions 2%, mio_throttle 1%, branch_resolving 1% |

**Wanda 50 %, batch 32**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 31%, wait 20%, long_scoreboard 12%, short_scoreboard 11%, selected 11%, branch_resolving 6%, no_instructions 4%, not_selected 3%, math_pipe_throttle 2% |
| cuBLAS bf16 | long_scoreboard 53%, wait 20%, barrier 13%, selected 7%, short_scoreboard 5%, no_instructions 2% |
| ZipGEMM (dense) | selected 29%, wait 26%, long_scoreboard 23%, short_scoreboard 8%, math_pipe_throttle 4%, not_selected 4%, barrier 2%, no_instructions 2%, dispatch_stall 1% |

**Wanda 50 %, batch 64**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 24%, barrier 22%, long_scoreboard 12%, selected 11%, short_scoreboard 11%, branch_resolving 7%, math_pipe_throttle 4%, not_selected 3%, no_instructions 3%, lg_throttle 2% |
| cuBLAS bf16 | long_scoreboard 49%, wait 19%, barrier 13%, short_scoreboard 7%, selected 7%, mio_throttle 2%, lg_throttle 1% |
| ZipGEMM (dense) | selected 29%, wait 27%, long_scoreboard 22%, short_scoreboard 7%, math_pipe_throttle 5%, not_selected 3%, dispatch_stall 2%, mio_throttle 1%, no_instructions 1%, barrier 1% |

**Wanda 60 %, batch 1**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 28%, wait 20%, short_scoreboard 12%, selected 11%, long_scoreboard 8%, branch_resolving 6%, not_selected 6%, no_instructions 5%, math_pipe_throttle 4% |
| ZipGEMM (dense) | selected 30%, long_scoreboard 24%, wait 23%, short_scoreboard 8%, math_pipe_throttle 4%, not_selected 4%, barrier 2%, no_instructions 2%, dispatch_stall 1% |

**Wanda 60 %, batch 8**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 26%, wait 21%, short_scoreboard 12%, selected 10%, long_scoreboard 9%, not_selected 7%, no_instructions 6%, branch_resolving 6%, math_pipe_throttle 3% |
| SpInfer | long_scoreboard 44%, selected 15%, wait 13%, short_scoreboard 9%, mio_throttle 5%, barrier 5%, not_selected 3%, no_instructions 2%, math_pipe_throttle 1%, dispatch_stall 1% |
| SpInfer-E | long_scoreboard 35%, selected 18%, wait 15%, short_scoreboard 9%, barrier 7%, not_selected 4%, mio_throttle 3%, math_pipe_throttle 3%, no_instructions 2%, dispatch_stall 2% |
| cuBLAS bf16 | long_scoreboard 76%, barrier 8%, wait 7%, selected 3%, short_scoreboard 2%, lg_throttle 2% |
| ZipGEMM (dense) | selected 31%, wait 24%, long_scoreboard 24%, short_scoreboard 6%, not_selected 4%, math_pipe_throttle 3%, barrier 3%, no_instructions 1%, branch_resolving 1%, mio_throttle 1% |

**Wanda 60 %, batch 16**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 25%, wait 18%, short_scoreboard 12%, selected 11%, long_scoreboard 10%, no_instructions 8%, branch_resolving 7%, not_selected 4%, math_pipe_throttle 2%, drain 2% |
| SpInfer | long_scoreboard 45%, selected 15%, wait 15%, short_scoreboard 8%, mio_throttle 5%, barrier 4%, not_selected 3%, math_pipe_throttle 2%, no_instructions 2%, dispatch_stall 1% |
| SpInfer-E | long_scoreboard 33%, selected 17%, wait 16%, short_scoreboard 12%, barrier 7%, mio_throttle 4%, not_selected 4%, math_pipe_throttle 3%, no_instructions 2% |
| cuBLAS bf16 | long_scoreboard 79%, wait 6%, barrier 5%, selected 3%, short_scoreboard 2%, lg_throttle 1% |
| ZipGEMM (dense) | selected 28%, long_scoreboard 25%, wait 23%, short_scoreboard 10%, not_selected 3%, math_pipe_throttle 3%, barrier 3%, no_instructions 2%, mio_throttle 1%, branch_resolving 1% |

**Wanda 60 %, batch 32**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 23%, wait 22%, long_scoreboard 12%, short_scoreboard 11%, selected 11%, no_instructions 7%, branch_resolving 6%, math_pipe_throttle 3%, not_selected 3%, drain 2% |
| SpInfer | long_scoreboard 39%, wait 18%, selected 15%, short_scoreboard 8%, mio_throttle 6%, barrier 5%, not_selected 4%, math_pipe_throttle 3%, no_instructions 1% |
| SpInfer-E | long_scoreboard 29%, selected 19%, wait 19%, short_scoreboard 10%, barrier 6%, math_pipe_throttle 5%, mio_throttle 4%, not_selected 4%, no_instructions 3% |
| cuBLAS bf16 | long_scoreboard 52%, wait 21%, barrier 12%, selected 7%, short_scoreboard 4%, no_instructions 2% |
| ZipGEMM (dense) | selected 29%, wait 26%, long_scoreboard 23%, short_scoreboard 8%, math_pipe_throttle 4%, not_selected 4%, barrier 2%, no_instructions 2%, dispatch_stall 1% |

**Wanda 60 %, batch 64**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 24%, barrier 20%, short_scoreboard 12%, selected 10%, long_scoreboard 9%, branch_resolving 8%, no_instructions 5%, lg_throttle 4%, math_pipe_throttle 3%, not_selected 3%, dispatch_stall 1% |
| SpInfer | long_scoreboard 31%, wait 19%, selected 16%, short_scoreboard 8%, math_pipe_throttle 7%, mio_throttle 6%, barrier 5%, not_selected 4%, dispatch_stall 2%, no_instructions 1% |
| SpInfer-E | long_scoreboard 27%, wait 20%, selected 19%, short_scoreboard 9%, math_pipe_throttle 7%, barrier 5%, mio_throttle 5%, not_selected 3%, no_instructions 2%, dispatch_stall 1% |
| cuBLAS bf16 | long_scoreboard 52%, wait 18%, barrier 13%, selected 7%, short_scoreboard 5%, mio_throttle 2%, no_instructions 1% |
| ZipGEMM (dense) | selected 29%, wait 27%, long_scoreboard 22%, short_scoreboard 7%, math_pipe_throttle 5%, not_selected 3%, dispatch_stall 2%, mio_throttle 1%, no_instructions 1%, barrier 1% |


### Occupancy limiters (max blocks per SM allowed by each resource; the minimum is the limit)

**Wanda 50 %, batch 1**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 52 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.6 |
| ZipGEMM (dense) | 128 | 128 | 256 | 4 | 5 | 12 | 24 | 0.3 | 5.6 |

**Wanda 50 %, batch 8**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.6 |
| cuBLAS bf16 | 72 | 128 | 512 | 7 | 5 | 12 | 24 | 0.5 | 10.9 |
| ZipGEMM (dense) | 128 | 128 | 256 | 4 | 5 | 12 | 24 | 0.3 | 5.6 |

**Wanda 50 %, batch 16**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.3 |
| cuBLAS bf16 | 72 | 128 | 512 | 7 | 5 | 12 | 24 | 0.5 | 10.8 |
| ZipGEMM (dense) | 128 | 128 | 256 | 4 | 5 | 12 | 24 | 0.3 | 5.6 |

**Wanda 50 %, batch 32**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 107 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.5 |
| cuBLAS bf16 | 156 | 128 | 352 | 3 | 1 | 12 | 24 | 1.9 | 4.0 |
| ZipGEMM (dense) | 130 | 128 | 256 | 3 | 4 | 12 | 24 | 0.5 | 5.6 |

**Wanda 50 %, batch 64**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 133 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.4 |
| cuBLAS bf16 | 140 | 128 | 160 | 3 | 1 | 12 | 24 | 0.8 | 3.9 |
| ZipGEMM (dense) | 168 | 128 | 256 | 3 | 3 | 12 | 24 | 0.5 | 5.6 |

**Wanda 60 %, batch 1**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.7 |
| ZipGEMM (dense) | 128 | 128 | 256 | 4 | 5 | 12 | 24 | 0.3 | 5.6 |

**Wanda 60 %, batch 8**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 52 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.3 |
| SpInfer | 111 | 128 | 384 | 4 | 10 | 12 | 24 | 0.5 | 7.9 |
| SpInfer-E | 112 | 128 | 448 | 4 | 7 | 12 | 24 | 0.6 | 8.7 |
| cuBLAS bf16 | 72 | 128 | 512 | 7 | 5 | 12 | 24 | 0.5 | 10.6 |
| ZipGEMM (dense) | 128 | 128 | 256 | 4 | 5 | 12 | 24 | 0.3 | 5.6 |

**Wanda 60 %, batch 16**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 108 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.5 |
| SpInfer | 115 | 128 | 384 | 4 | 10 | 12 | 24 | 0.5 | 7.8 |
| SpInfer-E | 115 | 128 | 384 | 4 | 7 | 12 | 24 | 0.5 | 7.9 |
| cuBLAS bf16 | 72 | 128 | 512 | 7 | 5 | 12 | 24 | 0.5 | 10.6 |
| ZipGEMM (dense) | 128 | 128 | 256 | 4 | 5 | 12 | 24 | 0.3 | 5.6 |

**Wanda 60 %, batch 32**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 151 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.1 |
| SpInfer | 124 | 128 | 448 | 4 | 7 | 12 | 24 | 0.6 | 8.8 |
| SpInfer-E | 123 | 128 | 384 | 4 | 5 | 12 | 24 | 0.5 | 7.9 |
| cuBLAS bf16 | 156 | 128 | 352 | 3 | 1 | 12 | 24 | 1.9 | 4.0 |
| ZipGEMM (dense) | 130 | 128 | 256 | 3 | 4 | 12 | 24 | 0.5 | 5.6 |

**Wanda 60 %, batch 64**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 133 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.1 |
| SpInfer | 140 | 128 | 384 | 3 | 4 | 12 | 24 | 0.7 | 7.8 |
| SpInfer-E | 140 | 128 | 384 | 3 | 3 | 12 | 24 | 0.7 | 7.8 |
| cuBLAS bf16 | 140 | 128 | 160 | 3 | 1 | 12 | 24 | 0.8 | 4.0 |
| ZipGEMM (dense) | 168 | 128 | 256 | 3 | 3 | 12 | 24 | 0.5 | 5.6 |


### Roofline position (dense-equivalent work 2·M·K·N; all six multiply full dense tiles on tensor cores)

**Wanda 50 %, batch 1**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 19.9 | 17.1 | 1.96 | 1.68 | 0.857 |
| ZipGEMM (dense) | 31.7 | 23.9 | 1.40 | 1.06 | 0.753 |

**Wanda 50 %, batch 8**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 19.3 | 17.3 | 15.56 | 13.91 | 0.894 |
| cuBLAS bf16 | 25.5 | 33.6 | 7.98 | 10.51 | 1.317 |
| ZipGEMM (dense) | 32.3 | 23.9 | 11.21 | 8.32 | 0.742 |

**Wanda 50 %, batch 16**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 21.0 | 17.5 | 30.76 | 25.61 | 0.833 |
| cuBLAS bf16 | 26.2 | 33.7 | 15.93 | 20.49 | 1.286 |
| ZipGEMM (dense) | 32.1 | 24.0 | 22.36 | 16.71 | 0.747 |

**Wanda 50 %, batch 32**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 21.4 | 17.8 | 60.16 | 50.16 | 0.834 |
| cuBLAS bf16 | 27.3 | 33.9 | 31.71 | 39.29 | 1.239 |
| ZipGEMM (dense) | 33.0 | 24.1 | 44.48 | 32.58 | 0.732 |

**Wanda 50 %, batch 64**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 24.4 | 18.6 | 115.26 | 88.07 | 0.764 |
| cuBLAS bf16 | 26.0 | 34.1 | 62.94 | 82.44 | 1.310 |
| ZipGEMM (dense) | 34.9 | 24.4 | 87.99 | 61.57 | 0.700 |

**Wanda 60 %, batch 1**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 17.3 | 13.8 | 2.44 | 1.94 | 0.794 |
| ZipGEMM (dense) | 31.7 | 23.9 | 1.40 | 1.06 | 0.753 |

**Wanda 60 %, batch 8**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 17.7 | 13.9 | 19.28 | 15.14 | 0.785 |
| SpInfer | 18.4 | 15.7 | 17.07 | 14.59 | 0.854 |
| SpInfer-E | 20.0 | 12.4 | 21.59 | 13.44 | 0.623 |
| cuBLAS bf16 | 25.8 | 33.6 | 7.98 | 10.41 | 1.304 |
| ZipGEMM (dense) | 32.3 | 23.9 | 11.21 | 8.32 | 0.742 |

**Wanda 60 %, batch 16**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 20.1 | 14.2 | 37.91 | 26.76 | 0.706 |
| SpInfer | 19.0 | 15.8 | 34.01 | 28.29 | 0.832 |
| SpInfer-E | 20.0 | 12.5 | 42.95 | 26.84 | 0.625 |
| cuBLAS bf16 | 25.4 | 33.7 | 15.93 | 21.13 | 1.326 |
| ZipGEMM (dense) | 32.1 | 24.0 | 22.36 | 16.71 | 0.747 |

**Wanda 60 %, batch 32**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 21.9 | 14.6 | 73.77 | 48.98 | 0.664 |
| SpInfer | 19.3 | 15.9 | 67.45 | 55.74 | 0.826 |
| SpInfer-E | 20.5 | 12.6 | 85.00 | 52.27 | 0.615 |
| cuBLAS bf16 | 27.1 | 33.9 | 31.71 | 39.57 | 1.248 |
| ZipGEMM (dense) | 33.0 | 24.1 | 44.48 | 32.58 | 0.732 |

**Wanda 60 %, batch 64**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 22.9 | 15.3 | 140.36 | 93.86 | 0.669 |
| SpInfer | 21.2 | 16.2 | 132.69 | 101.22 | 0.763 |
| SpInfer-E | 22.8 | 12.9 | 166.51 | 93.99 | 0.564 |
| cuBLAS bf16 | 26.2 | 34.1 | 62.94 | 81.84 | 1.300 |
| ZipGEMM (dense) | 34.9 | 24.4 | 87.99 | 61.57 | 0.700 |

