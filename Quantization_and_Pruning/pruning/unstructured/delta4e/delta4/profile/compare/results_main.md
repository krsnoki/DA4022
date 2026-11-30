
#### Qwen3-8B gate+up 24576×4096, Wanda 50 %, batch 8

| Library | time µs | DRAM read MB | DRAM % peak | regs/thr | smem/block KB | grid × block | occ. theor. / achieved % | tensor pipe % | ALU / FMA pipe % | instr. M | issue active % | L2 hit % | smem bank confl. M (ld/st) | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 88.9 | 103.0 | 72.7 | 52 | 34.7 | 376 × 256 | 33 / 32 | 4.4 | 27.2 / 5.8 | 67.0 | 47.2 | 21.2 | 0.39 / 4.13 | barrier 31%, wait 22%, selected 12% |
| SpInfer | 86.7 | 114.0 | 82.4 | 111 | 10.2 | 1920 × 128 | 33 / 30 | 4.7 | 20.3 / 4.9 | 49.0 | 36.6 | 39.8 | 0.01 / 0.00 | long_sb 56%, selected 10%, wait 9% |
| SpInfer-E | 79.7 | 89.2 | 70.2 | 112 | 13.8 | 1920 × 128 | 33 / 30 | 5.2 | 31.8 / 8.6 | 64.6 | 53.2 | 41.2 | 0.00 / 0.08 | long_sb 34%, selected 16%, wait 13% |
| Flash-LLM | 146.8 | 204.7 | 87.4 | 208 | 70.7 | 480 × 128 | 8 / 8 | 2.9 | 2.8 / 1.0 | 14.3 | 6.5 | 8.8 | 0.00 / 3.47 | long_sb 39%, mio 32%, wait 12% |
| cuBLAS bf16 | 141.2 | 201.4 | 89.4 | 124 | 17.9 | 1536 × 32 | 10 / 9 | 5.7 | 3.2 / 0.0 | 11.3 | 5.6 | 14.0 | 0.01 / 0.08 | long_sb 84%, wait 7%, selected 5% |
| ZipGEMM (dense) | 122.8 | 143.0 | 73.0 | 128 | 17.0 | 1536 × 128 | 33 / 31 | 3.8 | 42.7 / 11.1 | 107.2 | 64.6 | 47.6 | 0.00 / 0.00 | long_sb 27%, selected 18%, not_selected 16% |

#### Qwen3-8B gate+up 24576×4096, Wanda 50 %, batch 64

| Library | time µs | DRAM read MB | DRAM % peak | regs/thr | smem/block KB | grid × block | occ. theor. / achieved % | tensor pipe % | ALU / FMA pipe % | instr. M | issue active % | L2 hit % | smem bank confl. M (ld/st) | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 104.4 | 109.0 | 65.4 | 150 | 60.8 | 188 × 384 | 25 / 25 | 30.0 | 18.7 / 4.8 | 58.8 | 35.2 | 49.8 | 0.39 / 4.23 | barrier 29%, wait 26%, selected 12% |
| SpInfer | 97.4 | 114.5 | 73.6 | 140 | 22.5 | 1536 × 128 | 25 / 23 | 35.5 | 19.8 / 4.9 | 54.1 | 38.0 | 67.0 | 0.03 / 0.02 | long_sb 31%, wait 18%, selected 14% |
| SpInfer-E | 102.6 | 89.7 | 54.8 | 140 | 26.1 | 1536 × 128 | 25 / 23 | 33.4 | 26.3 / 7.2 | 69.8 | 46.2 | 70.5 | 0.05 / 0.12 | long_sb 21%, wait 21%, selected 17% |
| Flash-LLM | 149.0 | 207.9 | 87.4 | 225 | 50.2 | 576 × 128 | 17 / 15 | 22.0 | 3.1 / 1.0 | 18.4 | 8.0 | 32.8 | 0.02 / 3.46 | long_sb 56%, wait 14%, mio 12% |
| cuBLAS bf16 | 145.4 | 201.9 | 87.1 | 230 | 82.9 | 480 × 128 | 8 / 8 | 22.0 | 1.4 / 0.4 | 12.2 | 5.4 | 46.5 | 0.25 / 0.00 | long_sb 49%, wait 18%, barrier 13% |
| ZipGEMM (dense) | 136.9 | 143.5 | 65.7 | 168 | 29.3 | 1536 × 128 | 25 / 23 | 26.3 | 37.7 / 10.0 | 113.0 | 58.7 | 66.7 | 0.03 / 0.01 | selected 21%, wait 20%, long_sb 17% |

#### Qwen3-8B gate+up 24576×4096, Wanda 60 %, batch 8

| Library | time µs | DRAM read MB | DRAM % peak | regs/thr | smem/block KB | grid × block | occ. theor. / achieved % | tensor pipe % | ALU / FMA pipe % | instr. M | issue active % | L2 hit % | smem bank confl. M (ld/st) | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 83.7 | 82.9 | 62.1 | 54 | 37.0 | 376 × 256 | 33 / 32 | 4.7 | 27.4 / 5.3 | 63.4 | 47.1 | 25.0 | 0.00 / 3.14 | barrier 28%, wait 22%, short_sb 14% |
| SpInfer | 74.0 | 93.9 | 79.5 | 111 | 10.2 | 1920 × 128 | 33 / 30 | 5.6 | 23.7 / 5.8 | 48.5 | 42.8 | 41.1 | 0.01 / 0.00 | long_sb 46%, selected 13%, wait 11% |
| SpInfer-E | 72.3 | 74.2 | 64.3 | 112 | 13.8 | 2688 × 128 | 33 / 32 | 5.8 | 34.0 / 9.1 | 62.2 | 57.7 | 42.5 | 0.01 / 0.06 | long_sb 32%, selected 16%, wait 14% |
| Flash-LLM | 120.8 | 163.8 | 85.0 | 208 | 70.7 | 480 × 128 | 8 / 8 | 3.4 | 3.0 / 0.9 | 12.5 | 6.8 | 9.5 | 0.00 / 2.91 | long_sb 38%, short_sb 20%, wait 12% |
| cuBLAS bf16 | 139.6 | 201.4 | 90.4 | 124 | 17.9 | 1536 × 32 | 10 / 9 | 5.5 | 3.1 / 0.0 | 11.3 | 5.3 | 14.7 | 0.01 / 0.07 | long_sb 85%, wait 7%, selected 5% |
| ZipGEMM (dense) | 122.8 | 143.0 | 73.0 | 128 | 17.0 | 1536 × 128 | 33 / 31 | 3.8 | 42.7 / 11.1 | 107.2 | 64.6 | 47.6 | 0.00 / 0.00 | long_sb 27%, selected 18%, not_selected 16% |

#### Qwen3-8B gate+up 24576×4096, Wanda 60 %, batch 64

| Library | time µs | DRAM read MB | DRAM % peak | regs/thr | smem/block KB | grid × block | occ. theor. / achieved % | tensor pipe % | ALU / FMA pipe % | instr. M | issue active % | L2 hit % | smem bank confl. M (ld/st) | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 97.4 | 88.9 | 57.2 | 150 | 57.5 | 188 × 384 | 25 / 24 | 32.2 | 18.2 / 4.7 | 54.5 | 35.1 | 54.9 | 0.00 / 3.10 | wait 28%, barrier 24%, short_sb 12% |
| SpInfer | 90.3 | 94.4 | 65.5 | 140 | 22.5 | 1536 × 128 | 25 / 23 | 38.2 | 21.1 / 5.2 | 53.6 | 40.6 | 69.9 | 0.04 / 0.03 | long_sb 24%, wait 19%, selected 15% |
| SpInfer-E | 99.5 | 74.6 | 47.0 | 140 | 26.1 | 1920 × 128 | 25 / 23 | 33.9 | 25.4 / 6.9 | 67.4 | 45.5 | 72.6 | 0.04 / 0.11 | wait 21%, long_sb 20%, selected 16% |
| Flash-LLM | 121.0 | 164.3 | 85.1 | 225 | 50.2 | 960 × 128 | 17 / 15 | 25.9 | 3.7 / 1.1 | 18.1 | 9.5 | 38.7 | 0.04 / 3.00 | long_sb 51%, wait 14%, mio 13% |
| cuBLAS bf16 | 144.7 | 201.9 | 87.4 | 230 | 82.9 | 480 × 128 | 8 / 8 | 22.0 | 1.5 / 0.4 | 12.2 | 5.4 | 46.5 | 0.25 / 0.00 | long_sb 50%, wait 18%, barrier 13% |
| ZipGEMM (dense) | 136.9 | 143.5 | 65.7 | 168 | 29.3 | 1536 × 128 | 25 / 23 | 26.3 | 37.7 / 10.0 | 113.0 | 58.7 | 66.7 | 0.03 / 0.01 | selected 21%, wait 20%, long_sb 17% |
