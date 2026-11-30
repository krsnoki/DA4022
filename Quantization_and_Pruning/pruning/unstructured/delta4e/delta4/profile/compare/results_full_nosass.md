## Full Nsight Compute comparison, Qwen3-8B gateup 24576×4096

### Memory hierarchy

**Wanda 50 %, batch 8**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 103.0 | 0.08 | 72.7 | 18.6 | 21.2 | 36.3 | 28.9 | 197.7 | 4.00 | 24.6 / 49.2 / 786.4 | 0 |
| SpInfer | 114.0 | 0.86 | 82.4 | 6.9 | 39.8 | 42.3 | 32.8 | 341.0 | 8.14 | 0.0 / 526.5 / 393.2 | 0 |
| SpInfer-E | 89.2 | 0.00 | 70.2 | 8.3 | 41.2 | 44.4 | 28.0 | 341.0 | 7.31 | 0.0 / 477.4 / 393.2 | 0 |
| Flash-LLM | 204.7 | 5.09 | 87.4 | 4.7 | 8.8 | 18.3 | 33.7 | 544.1 | 13.14 | 0.0 / 476.9 / 491.5 | 0 |
| cuBLAS bf16 | 201.4 | 4.75 | 89.4 | 22.5 | 14.0 | 15.7 | 34.6 | 589.8 | 16.00 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 143.0 | 4.99 | 73.0 | 9.8 | 47.6 | 55.5 | 29.6 | 639.0 | 6.47 | 0.0 / 731.1 / 393.2 | 0 |

**Wanda 50 %, batch 64**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 109.0 | 1.27 | 65.4 | 5.2 | 49.8 | 38.3 | 26.4 | 197.5 | 8.52 | 24.6 / 198.1 / 1182.6 | 0 |
| SpInfer | 114.5 | 2.88 | 73.6 | 4.6 | 67.0 | 48.7 | 50.2 | 331.8 | 11.03 | 0.0 / 730.8 / 1572.9 | 0 |
| SpInfer-E | 89.7 | 0.11 | 54.8 | 5.0 | 70.5 | 44.4 | 42.8 | 331.8 | 10.66 | 0.0 / 681.6 / 1572.9 | 0 |
| Flash-LLM | 207.9 | 5.17 | 87.4 | 4.3 | 32.8 | 23.2 | 34.1 | 523.2 | 13.96 | 0.0 / 617.5 / 1179.6 | 0 |
| cuBLAS bf16 | 201.9 | 4.69 | 87.1 | 4.4 | 46.5 | 13.8 | 33.9 | 31.2 | 15.97 | 0.0 / 549.1 / 801.8 | 0 |
| ZipGEMM (dense) | 143.5 | 5.18 | 65.7 | 6.5 | 66.7 | 58.4 | 44.0 | 639.0 | 8.94 | 0.0 / 927.7 / 1572.9 | 0 |

**Wanda 60 %, batch 8**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 82.9 | 0.00 | 62.1 | 18.6 | 25.0 | 33.2 | 24.5 | 197.7 | 4.00 | 24.6 / 49.2 / 786.4 | 0 |
| SpInfer | 93.9 | 0.02 | 79.5 | 8.0 | 41.1 | 48.8 | 31.6 | 341.0 | 7.44 | 0.0 / 489.9 / 393.2 | 0 |
| SpInfer-E | 74.2 | 0.00 | 64.3 | 10.1 | 42.5 | 48.2 | 25.6 | 359.4 | 6.61 | 0.0 / 452.2 / 393.2 | 0 |
| Flash-LLM | 163.8 | 4.88 | 85.0 | 5.1 | 9.5 | 18.9 | 30.7 | 459.2 | 12.54 | 0.0 / 476.9 / 491.5 | 0 |
| cuBLAS bf16 | 201.4 | 4.71 | 90.4 | 22.4 | 14.7 | 15.2 | 32.6 | 589.8 | 16.00 | 0.0 / 0.0 / 0.0 | 0 |
| ZipGEMM (dense) | 143.0 | 4.99 | 73.0 | 9.8 | 47.6 | 55.5 | 29.6 | 639.0 | 6.47 | 0.0 / 731.1 / 393.2 | 0 |

**Wanda 60 %, batch 64**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K | spill instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 88.9 | 0.00 | 57.2 | 5.2 | 54.9 | 36.4 | 25.5 | 197.5 | 8.52 | 24.6 / 198.1 / 1182.6 | 0 |
| SpInfer | 94.4 | 0.03 | 65.5 | 4.9 | 69.9 | 51.9 | 49.8 | 331.8 | 10.70 | 0.0 / 694.2 / 1572.9 | 0 |
| SpInfer-E | 74.6 | 0.01 | 47.0 | 5.8 | 72.6 | 45.4 | 41.5 | 341.0 | 10.38 | 0.0 / 655.0 / 1572.9 | 0 |
| Flash-LLM | 164.3 | 7.54 | 85.1 | 5.5 | 38.7 | 26.2 | 33.4 | 455.4 | 13.59 | 0.0 / 635.9 / 1179.6 | 0 |
| cuBLAS bf16 | 201.9 | 4.74 | 87.4 | 4.4 | 46.5 | 13.7 | 31.6 | 31.0 | 15.97 | 0.0 / 549.1 / 801.8 | 0 |
| ZipGEMM (dense) | 143.5 | 5.18 | 65.7 | 6.5 | 66.7 | 58.4 | 44.0 | 639.0 | 8.94 | 0.0 / 927.7 / 1572.9 | 0 |


### Instruction mix (share of executed warp instructions, by pipe; plus selected operation counts)

**Wanda 50 %, batch 8**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 67.0 | 0.0 | 0.0 | 8.0 | 0.6 | 0.0 | 0.0 | 0.0 | 9.3 | 0.82 / 2.14 | 30.7 |
| SpInfer | 49.0 | 0.0 | 0.0 | 15.5 | 0.8 | 0.0 | 0.0 | 0.0 | 1.6 | 4.75 / 0.06 | 31.9 |
| SpInfer-E | 64.6 | 0.0 | 0.0 | 11.2 | 0.6 | 0.0 | 0.0 | 0.0 | 1.9 | 4.38 / 0.27 | 31.5 |
| Flash-LLM | 14.3 | 0.0 | 0.0 | 25.0 | 2.8 | 0.0 | 0.0 | 0.0 | 10.2 | 0.03 / 1.78 | 31.6 |
| cuBLAS bf16 | 11.3 | 0.0 | 0.0 | 42.3 | 6.9 | 0.0 | 0.0 | 0.0 | 0.6 | 3.16 / 0.82 | 32.0 |
| ZipGEMM (dense) | 107.2 | 0.0 | 0.0 | 12.8 | 0.4 | 0.0 | 0.0 | 0.0 | 1.0 | 7.52 / 0.05 | 31.9 |

**Wanda 50 %, batch 64**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 58.8 | 0.0 | 0.0 | 10.6 | 5.3 | 0.0 | 0.0 | 0.0 | 9.5 | 0.82 / 2.13 | 30.6 |
| SpInfer | 54.1 | 0.0 | 0.0 | 17.4 | 5.8 | 0.0 | 0.0 | 0.0 | 1.5 | 4.92 / 0.20 | 31.9 |
| SpInfer-E | 69.8 | 0.0 | 0.0 | 13.0 | 4.5 | 0.0 | 0.0 | 0.0 | 1.8 | 4.55 / 0.41 | 31.5 |
| Flash-LLM | 18.4 | 0.0 | 0.0 | 26.4 | 17.1 | 0.0 | 0.0 | 0.0 | 6.2 | 0.15 / 1.82 | 31.7 |
| cuBLAS bf16 | 12.2 | 0.0 | 0.0 | 15.2 | 25.8 | 0.0 | 0.0 | 0.0 | 0.8 | 0.06 / 0.12 | 32.0 |
| ZipGEMM (dense) | 113.0 | 0.0 | 0.0 | 13.8 | 2.8 | 0.0 | 0.0 | 0.0 | 1.0 | 7.69 / 0.20 | 31.9 |

**Wanda 60 %, batch 8**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 63.4 | 0.0 | 0.0 | 7.9 | 0.6 | 0.0 | 0.0 | 0.0 | 9.4 | 0.78 / 1.78 | 30.9 |
| SpInfer | 48.5 | 0.0 | 0.0 | 15.3 | 0.8 | 0.0 | 0.0 | 0.0 | 1.5 | 4.75 / 0.06 | 31.8 |
| SpInfer-E | 62.2 | 0.0 | 0.0 | 11.4 | 0.6 | 0.0 | 0.0 | 0.0 | 1.9 | 4.32 / 0.26 | 31.4 |
| Flash-LLM | 12.5 | 0.0 | 0.0 | 25.2 | 3.2 | 0.0 | 0.0 | 0.0 | 9.6 | 0.03 / 1.44 | 31.6 |
| cuBLAS bf16 | 11.3 | 0.0 | 0.0 | 42.3 | 6.9 | 0.0 | 0.0 | 0.0 | 0.6 | 3.16 / 0.82 | 32.0 |
| ZipGEMM (dense) | 107.2 | 0.0 | 0.0 | 12.8 | 0.4 | 0.0 | 0.0 | 0.0 | 1.0 | 7.52 / 0.05 | 31.9 |

**Wanda 60 %, batch 64**

| Library | total M | ALU % | FMA % | LSU % | tensor % | XU % | ADU % | CBU/uniform % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54.5 | 0.0 | 0.0 | 10.8 | 5.8 | 0.0 | 0.0 | 0.0 | 9.9 | 0.79 / 1.77 | 30.8 |
| SpInfer | 53.6 | 0.0 | 0.0 | 17.3 | 5.9 | 0.0 | 0.0 | 0.0 | 1.4 | 4.92 / 0.20 | 31.9 |
| SpInfer-E | 67.4 | 0.0 | 0.0 | 13.3 | 4.7 | 0.0 | 0.0 | 0.0 | 1.8 | 4.52 / 0.42 | 31.4 |
| Flash-LLM | 18.1 | 0.0 | 0.0 | 26.6 | 17.4 | 0.0 | 0.0 | 0.0 | 5.6 | 0.25 / 1.63 | 31.7 |
| cuBLAS bf16 | 12.2 | 0.0 | 0.0 | 15.2 | 25.8 | 0.0 | 0.0 | 0.0 | 0.8 | 0.06 / 0.12 | 32.0 |
| ZipGEMM (dense) | 113.0 | 0.0 | 0.0 | 13.8 | 2.8 | 0.0 | 0.0 | 0.0 | 1.0 | 7.69 / 0.20 | 31.9 |


### Warp-stall breakdown (share of sampled warp states, all reasons ≥ 1 %)

**Wanda 50 %, batch 8**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 31%, wait 22%, selected 12%, short_scoreboard 12%, not_selected 7%, no_instructions 5%, branch_resolving 4%, math_pipe_throttle 4%, long_scoreboard 3% |
| SpInfer | long_scoreboard 56%, selected 10%, wait 9%, barrier 6%, short_scoreboard 6%, mio_throttle 5%, not_selected 4%, math_pipe_throttle 2% |
| SpInfer-E | long_scoreboard 34%, selected 16%, wait 13%, not_selected 8%, barrier 8%, short_scoreboard 7%, mio_throttle 5%, math_pipe_throttle 5%, no_instructions 1%, dispatch_stall 1% |
| Flash-LLM | long_scoreboard 39%, mio_throttle 32%, wait 12%, selected 7%, short_scoreboard 4%, barrier 3%, branch_resolving 2%, no_instructions 1% |
| cuBLAS bf16 | long_scoreboard 84%, wait 7%, selected 5%, mio_throttle 2%, short_scoreboard 1% |
| ZipGEMM (dense) | long_scoreboard 27%, selected 18%, not_selected 16%, wait 14%, math_pipe_throttle 12%, barrier 6%, short_scoreboard 3%, mio_throttle 2%, dispatch_stall 1%, no_instructions 1% |

**Wanda 50 %, batch 64**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 29%, wait 26%, selected 12%, short_scoreboard 12%, branch_resolving 5%, math_pipe_throttle 5%, long_scoreboard 4%, not_selected 3%, no_instructions 3% |
| SpInfer | long_scoreboard 31%, wait 18%, selected 14%, mio_throttle 8%, short_scoreboard 8%, math_pipe_throttle 7%, barrier 6%, not_selected 5%, dispatch_stall 2% |
| SpInfer-E | long_scoreboard 21%, wait 21%, selected 17%, math_pipe_throttle 8%, short_scoreboard 8%, barrier 7%, not_selected 7%, mio_throttle 6%, dispatch_stall 3%, no_instructions 1% |
| Flash-LLM | long_scoreboard 56%, wait 14%, mio_throttle 12%, barrier 5%, selected 5%, math_pipe_throttle 4%, short_scoreboard 3% |
| cuBLAS bf16 | long_scoreboard 49%, wait 18%, barrier 13%, selected 5%, lg_throttle 5%, mio_throttle 4%, short_scoreboard 3%, membar 2% |
| ZipGEMM (dense) | selected 21%, wait 20%, long_scoreboard 17%, not_selected 12%, math_pipe_throttle 12%, short_scoreboard 6%, dispatch_stall 3%, mio_throttle 3%, barrier 3% |

**Wanda 60 %, batch 8**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 28%, wait 22%, short_scoreboard 14%, selected 12%, not_selected 7%, no_instructions 4%, branch_resolving 4%, math_pipe_throttle 4%, long_scoreboard 3% |
| SpInfer | long_scoreboard 46%, selected 13%, wait 11%, mio_throttle 8%, short_scoreboard 6%, not_selected 6%, barrier 6%, math_pipe_throttle 2%, dispatch_stall 1% |
| SpInfer-E | long_scoreboard 32%, selected 16%, wait 14%, not_selected 10%, barrier 8%, short_scoreboard 7%, mio_throttle 6%, math_pipe_throttle 4%, dispatch_stall 2%, no_instructions 1% |
| Flash-LLM | long_scoreboard 38%, short_scoreboard 20%, wait 12%, barrier 12%, mio_throttle 7%, selected 6%, branch_resolving 2%, no_instructions 1% |
| cuBLAS bf16 | long_scoreboard 85%, wait 7%, selected 5%, mio_throttle 2%, short_scoreboard 1% |
| ZipGEMM (dense) | long_scoreboard 27%, selected 18%, not_selected 16%, wait 14%, math_pipe_throttle 12%, barrier 6%, short_scoreboard 3%, mio_throttle 2%, dispatch_stall 1%, no_instructions 1% |

**Wanda 60 %, batch 64**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 28%, barrier 24%, short_scoreboard 12%, selected 12%, branch_resolving 6%, math_pipe_throttle 6%, long_scoreboard 4%, not_selected 3%, no_instructions 3% |
| SpInfer | long_scoreboard 24%, wait 19%, selected 15%, mio_throttle 10%, short_scoreboard 8%, math_pipe_throttle 8%, barrier 6%, not_selected 6%, dispatch_stall 2%, no_instructions 1% |
| SpInfer-E | wait 21%, long_scoreboard 20%, selected 16%, short_scoreboard 9%, math_pipe_throttle 8%, barrier 7%, mio_throttle 7%, not_selected 6%, dispatch_stall 2%, no_instructions 1% |
| Flash-LLM | long_scoreboard 51%, wait 14%, mio_throttle 13%, barrier 7%, math_pipe_throttle 5%, selected 5%, short_scoreboard 3% |
| cuBLAS bf16 | long_scoreboard 50%, wait 18%, barrier 13%, selected 5%, lg_throttle 4%, mio_throttle 4%, short_scoreboard 3%, membar 2% |
| ZipGEMM (dense) | selected 21%, wait 20%, long_scoreboard 17%, not_selected 12%, math_pipe_throttle 12%, short_scoreboard 6%, dispatch_stall 3%, mio_throttle 3%, barrier 3% |


### Occupancy limiters (max blocks per SM allowed by each resource; the minimum is the limit)

**Wanda 50 %, batch 8**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 52 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.3 |
| SpInfer | 111 | 128 | 1920 | 4 | 10 | 12 | 24 | 2.5 | 14.6 |
| SpInfer-E | 112 | 128 | 1920 | 4 | 7 | 12 | 24 | 2.5 | 14.4 |
| Flash-LLM | 208 | 128 | 480 | 2 | 1 | 12 | 24 | 2.5 | 4.0 |
| cuBLAS bf16 | 124 | 32 | 1536 | 16 | 5 | 48 | 24 | 1.6 | 4.5 |
| ZipGEMM (dense) | 128 | 128 | 1536 | 4 | 6 | 12 | 24 | 2.0 | 14.9 |

**Wanda 50 %, batch 64**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 150 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.9 |
| SpInfer | 140 | 128 | 1536 | 3 | 4 | 12 | 24 | 2.7 | 11.2 |
| SpInfer-E | 140 | 128 | 1536 | 3 | 3 | 12 | 24 | 2.7 | 11.0 |
| Flash-LLM | 225 | 128 | 576 | 2 | 2 | 12 | 24 | 1.5 | 7.3 |
| cuBLAS bf16 | 230 | 128 | 480 | 2 | 1 | 12 | 24 | 2.5 | 3.9 |
| ZipGEMM (dense) | 168 | 128 | 1536 | 3 | 3 | 12 | 24 | 2.7 | 11.1 |

**Wanda 60 %, batch 8**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.4 |
| SpInfer | 111 | 128 | 1920 | 4 | 10 | 12 | 24 | 2.5 | 14.4 |
| SpInfer-E | 112 | 128 | 2688 | 4 | 7 | 12 | 24 | 3.6 | 15.3 |
| Flash-LLM | 208 | 128 | 480 | 2 | 1 | 12 | 24 | 2.5 | 4.0 |
| cuBLAS bf16 | 124 | 32 | 1536 | 16 | 5 | 48 | 24 | 1.6 | 4.5 |
| ZipGEMM (dense) | 128 | 128 | 1536 | 4 | 6 | 12 | 24 | 2.0 | 14.9 |

**Wanda 60 %, batch 64**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 150 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.8 |
| SpInfer | 140 | 128 | 1536 | 3 | 4 | 12 | 24 | 2.7 | 11.0 |
| SpInfer-E | 140 | 128 | 1920 | 3 | 3 | 12 | 24 | 3.4 | 10.9 |
| Flash-LLM | 225 | 128 | 960 | 2 | 2 | 12 | 24 | 2.5 | 7.4 |
| cuBLAS bf16 | 230 | 128 | 480 | 2 | 1 | 12 | 24 | 2.5 | 3.9 |
| ZipGEMM (dense) | 168 | 128 | 1536 | 3 | 3 | 12 | 24 | 2.7 | 11.1 |


### Roofline position (dense-equivalent work 2·M·K·N; all six multiply full dense tiles on tensor cores)

**Wanda 50 %, batch 8**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 88.9 | 103.1 | 15.63 | 18.12 | 1.160 |
| SpInfer | 86.7 | 114.9 | 14.02 | 18.58 | 1.325 |
| SpInfer-E | 79.7 | 89.2 | 18.05 | 20.21 | 1.120 |
| Flash-LLM | 146.8 | 209.8 | 7.68 | 10.97 | 1.429 |
| cuBLAS bf16 | 141.2 | 206.2 | 7.81 | 11.41 | 1.460 |
| ZipGEMM (dense) | 122.8 | 148.0 | 10.88 | 13.12 | 1.206 |

**Wanda 50 %, batch 64**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 104.4 | 110.3 | 116.87 | 123.40 | 1.056 |
| SpInfer | 97.4 | 117.3 | 109.81 | 132.23 | 1.204 |
| SpInfer-E | 102.6 | 89.8 | 143.48 | 125.59 | 0.875 |
| Flash-LLM | 149.0 | 213.0 | 60.49 | 86.46 | 1.429 |
| cuBLAS bf16 | 145.4 | 206.6 | 62.36 | 88.63 | 1.421 |
| ZipGEMM (dense) | 136.9 | 148.7 | 86.66 | 94.12 | 1.086 |

**Wanda 60 %, batch 8**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 83.7 | 82.9 | 19.42 | 19.25 | 0.991 |
| SpInfer | 74.0 | 93.9 | 17.15 | 21.77 | 1.269 |
| SpInfer-E | 72.3 | 74.2 | 21.72 | 22.27 | 1.025 |
| Flash-LLM | 120.8 | 168.7 | 9.55 | 13.34 | 1.397 |
| cuBLAS bf16 | 139.6 | 206.1 | 7.81 | 11.54 | 1.476 |
| ZipGEMM (dense) | 122.8 | 148.0 | 10.88 | 13.12 | 1.206 |

**Wanda 60 %, batch 64**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 97.4 | 88.9 | 144.94 | 132.23 | 0.912 |
| SpInfer | 90.3 | 94.4 | 136.52 | 142.73 | 1.046 |
| SpInfer-E | 99.5 | 74.6 | 172.66 | 129.47 | 0.750 |
| Flash-LLM | 121.0 | 171.8 | 74.99 | 106.49 | 1.420 |
| cuBLAS bf16 | 144.7 | 206.7 | 62.35 | 89.02 | 1.428 |
| ZipGEMM (dense) | 136.9 | 148.7 | 86.66 | 94.12 | 1.086 |

