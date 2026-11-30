# Kernel-level profiling: DELTA4-E vs SpInfer, SpInfer-E, Flash-LLM, cuBLAS and ZipGEMM

Nsight Compute (ncu) and Nsight Systems (nsys) comparison of six GEMM kernels on the four weight matrices of a Qwen3-8B
decoder layer, plus the same kernels' time inside the running model. Written 2026-11-25. Complements the timed benchmarks
(`2_delta4e_tensorcore/DELTA4E.md` §8.14, `FINAL_RESULTS.md`) and our own-kernel deep profiles (DELTA4E.md §8.12–8.13),
and **corrects** the SpInfer conclusion of the timed benchmarks (§7). Why decompression is affordable at all (idle
CUDA cores, registers and warp slots during decode): `DECODE_IDLE_RESOURCES.md`.

**Summary**
- **vs cuBLAS (dense bf16):** ours is faster on every matrix and batch. Inside the model: 1.1–2.1× per matrix,
  1.53–1.78× on the four matrices together (§6).
- **vs ZipGEMM (dense weights) and Flash-LLM:** ours is faster everywhere: ncu layer sum 1.41–1.81× vs ZipGEMM;
  1.3–1.9× vs Flash-LLM per call.
- **vs SpInfer and SpInfer-E:**
  - **ncu (closest to the in-model regime, §7):** close to a tie. SpInfer is 0–12 % faster than ours per layer at B ≥ 16
    (ncu 0.88–1.00×); at B = 8 it is a tie (0.99–1.04×).
  - **Flushed micro-benchmarks (nsys):** ours is 1.11–1.18× faster, but that number is inflated by the cache-flush
    method (§7).
  - **What only ours does:** run batch 1 and the 50 % o_proj matrix (SpInfer fails on it), while reading fewer bytes
    than SpInfer.
- **Where our kernel loses:** streaming efficiency (DRAM 42–74 % of peak vs SpInfer 48–82 %). Our warps stall on
  barriers and dependencies in the decode → tensor-core hand-off, not on memory (§8).

## 1. Setup
| Item | Value |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell, full bare-metal cards (MIG off, 188 SMs, 1.79 TB/s peak, 96 GB); one library per GPU, 4 GPUs in parallel |
| Profilers | Nsight Compute 2026.2.0 (`--set full` + tensor/ALU/FMA pipe and DRAM byte metrics, root because counters are admin-only); Nsight Systems 2026.1.3 (`--trace=cuda,nvtx`) |
| Matrices | Qwen3-8B layer 17: qkv 6144×4096, o_proj 4096×4096, gate+up 24576×4096, down 4096×12288 |
| Sparsity / batch | Wanda 50 % and 60 %; batch (N) 1, 8, 16, 32, 64 (SpInfer, SpInfer-E and Flash-LLM from 8: their kernels need N ≥ 8) |
| Inputs | ours: real weights, bf16; SpInfer / SpInfer-E: real weights, fp16 (bf16 → fp16 exact), bug-fixed (`MAX2304`); Flash-LLM: its own harness (random weights at the same sparsity); cuBLAS: `F.linear` bf16 on the pruned weights (dense compute); ZipGEMM: the dense (unpruned) weights, bf16 |
| Configuration | each library at its fastest setting per shape (ours: tuned config, e.g. 271xxx at B ≤ 16, 78442 / 63xxxx at B = 32–64; others: best split-K) |

**Three measurement regimes** (§7 compares them):
1. **ncu**: each kernel replayed in isolation with clocks locked to base and caches invalidated by the profiler.
   Gives the hardware counters (§3, §4, §8, Appendix).
2. **nsys, flushed micro-benchmark**: real clocks; each call follows a 512 MB memset that evicts L2. Per call =
   main kernel + split-K reduction (or our zero-fill + cast); median of 60 (ours / cuBLAS) or 200 (C++ libraries) calls (§5).
3. **In the model**: nsys of a real Qwen3-8B decode step. Every kernel is attributed to the operation that launched it
   (NVTX range per op, kernel → launch correlation id → innermost range); divided by 36 layers (§6).

Kernels: ours `d4ps_kernel` (persistent) / `d4wp_kernel` (warp-specialized, B ≥ 32); SpInfer `SpMM_Kernel_bitmap_v3`;
SpInfer-E `SpMM_Kernel_bitmap_v3E`; Flash-LLM `SpMM_Kernel`; cuBLAS (whatever `F.linear` launches); ZipGEMM
`BF16TripleBitmap_MM_Kernel_Fast`.

## 2. Metrics
| Column | Nsight Compute metric | Meaning |
|---|---|---|
| time µs | `gpu__time_duration.sum` | kernel duration at base clocks |
| DRAM read MB, DRAM % peak | `dram__bytes_op_read.sum`, `…pct_of_peak_sustained_elapsed` | bytes streamed from GPU memory, and how close to peak bandwidth |
| regs/thr | `launch__registers_per_thread` | register pressure (limits blocks per SM) |
| smem/block KB | `launch__shared_mem_per_block_allocated` | shared memory per block |
| occ. theor. / achieved | `sm__maximum_warps_per_active_cycle_pct`, `sm__warps_active.avg.pct_of_peak_sustained_active` | CUDA occupancy: possible vs actually resident warps |
| tensor pipe % | `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active` | tensor-core utilisation |
| ALU / FMA pipe % | `sm__pipe_alu_cycles_active…`, `sm__pipe_fma_cycles_active…` | CUDA-core integer / FP utilisation (decode work) |
| instr. M, issue active % | `smsp__inst_executed.sum`, `smsp__issue_active…` | instructions executed; fraction of cycles an instruction issues |
| L1 / L2 hit %, throughput % | `l1tex__t_sector_hit_rate.pct`, `lts__t_sector_hit_rate.pct`, `…throughput.avg.pct_of_peak_sustained_elapsed` | cache hit rates and load |
| sectors / request | `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` / `…requests…` | global-load coalescing (4 = perfect for 16 B/thread) |
| TMA / cp.async / ldmatrix | `smsp__inst_executed_op_{tma_ld,ldgsts,ldsm}.sum` | asynchronous copy and tensor-fragment load instructions |
| smem bank confl. | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum` | extra shared-memory wavefronts from bank conflicts |
| stalls | `smsp__pcsamp_warps_issue_stalled_*` / `smsp__pcsamp_sample_count` | where warps wait (sampled): long_scoreboard = global memory, barrier = `bar.sync`, wait = fixed-latency dependency, short_scoreboard = shared memory / MUFU, mio = shared-memory queue, selected = issuing |
| occupancy limiters | `launch__occupancy_limit_{registers,shared_mem,warps,barriers}` | blocks per SM each resource allows; the smallest is the limit |
| roofline | 2·M·K·N / time and / DRAM bytes | dense-equivalent TFLOP/s and arithmetic intensity (all six multiply full dense tiles) |

## 3. Detailed comparison on gate+up (ncu)
### Qwen3-8B gate+up 24576×4096, Wanda 50 %, batch 8

| Library | time µs | DRAM read MB | DRAM % peak | regs/thr | smem/block KB | grid × block | occ. theor. / achieved % | tensor pipe % | ALU / FMA pipe % | instr. M | issue active % | L2 hit % | smem bank confl. M (ld/st) | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 88.9 | 103.0 | 72.7 | 52 | 34.7 | 376 × 256 | 33 / 32 | 4.4 | 27.2 / 5.8 | 67.0 | 47.2 | 21.2 | 0.39 / 4.13 | barrier 31%, wait 22%, selected 12% |
| SpInfer | 86.7 | 114.0 | 82.4 | 111 | 10.2 | 1920 × 128 | 33 / 30 | 4.7 | 20.3 / 4.9 | 49.0 | 36.6 | 39.8 | 0.01 / 0.00 | long_sb 56%, selected 10%, wait 9% |
| SpInfer-E | 79.7 | 89.2 | 70.2 | 112 | 13.8 | 1920 × 128 | 33 / 30 | 5.2 | 31.8 / 8.6 | 64.6 | 53.2 | 41.2 | 0.00 / 0.08 | long_sb 34%, selected 16%, wait 13% |
| Flash-LLM | 146.8 | 204.7 | 87.4 | 208 | 70.7 | 480 × 128 | 8 / 8 | 2.9 | 2.8 / 1.0 | 14.3 | 6.5 | 8.8 | 0.00 / 3.47 | long_sb 39%, mio 32%, wait 12% |
| cuBLAS bf16 | 141.2 | 201.4 | 89.4 | 124 | 17.9 | 1536 × 32 | 10 / 9 | 5.7 | 3.2 / 0.0 | 11.3 | 5.6 | 14.0 | 0.01 / 0.08 | long_sb 84%, wait 7%, selected 5% |
| ZipGEMM (dense) | 122.8 | 143.0 | 73.0 | 128 | 17.0 | 1536 × 128 | 33 / 31 | 3.8 | 42.7 / 11.1 | 107.2 | 64.6 | 47.6 | 0.00 / 0.00 | long_sb 27%, selected 18%, not_selected 16% |

### Qwen3-8B gate+up 24576×4096, Wanda 50 %, batch 64

| Library | time µs | DRAM read MB | DRAM % peak | regs/thr | smem/block KB | grid × block | occ. theor. / achieved % | tensor pipe % | ALU / FMA pipe % | instr. M | issue active % | L2 hit % | smem bank confl. M (ld/st) | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 104.4 | 109.0 | 65.4 | 150 | 60.8 | 188 × 384 | 25 / 25 | 30.0 | 18.7 / 4.8 | 58.8 | 35.2 | 49.8 | 0.39 / 4.23 | barrier 29%, wait 26%, selected 12% |
| SpInfer | 97.4 | 114.5 | 73.6 | 140 | 22.5 | 1536 × 128 | 25 / 23 | 35.5 | 19.8 / 4.9 | 54.1 | 38.0 | 67.0 | 0.03 / 0.02 | long_sb 31%, wait 18%, selected 14% |
| SpInfer-E | 102.6 | 89.7 | 54.8 | 140 | 26.1 | 1536 × 128 | 25 / 23 | 33.4 | 26.3 / 7.2 | 69.8 | 46.2 | 70.5 | 0.05 / 0.12 | long_sb 21%, wait 21%, selected 17% |
| Flash-LLM | 149.0 | 207.9 | 87.4 | 225 | 50.2 | 576 × 128 | 17 / 15 | 22.0 | 3.1 / 1.0 | 18.4 | 8.0 | 32.8 | 0.02 / 3.46 | long_sb 56%, wait 14%, mio 12% |
| cuBLAS bf16 | 145.4 | 201.9 | 87.1 | 230 | 82.9 | 480 × 128 | 8 / 8 | 22.0 | 1.4 / 0.4 | 12.2 | 5.4 | 46.5 | 0.25 / 0.00 | long_sb 49%, wait 18%, barrier 13% |
| ZipGEMM (dense) | 136.9 | 143.5 | 65.7 | 168 | 29.3 | 1536 × 128 | 25 / 23 | 26.3 | 37.7 / 10.0 | 113.0 | 58.7 | 66.7 | 0.03 / 0.01 | selected 21%, wait 20%, long_sb 17% |

### Qwen3-8B gate+up 24576×4096, Wanda 60 %, batch 8

| Library | time µs | DRAM read MB | DRAM % peak | regs/thr | smem/block KB | grid × block | occ. theor. / achieved % | tensor pipe % | ALU / FMA pipe % | instr. M | issue active % | L2 hit % | smem bank confl. M (ld/st) | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 83.7 | 82.9 | 62.1 | 54 | 37.0 | 376 × 256 | 33 / 32 | 4.7 | 27.4 / 5.3 | 63.4 | 47.1 | 25.0 | 0.00 / 3.14 | barrier 28%, wait 22%, short_sb 14% |
| SpInfer | 74.0 | 93.9 | 79.5 | 111 | 10.2 | 1920 × 128 | 33 / 30 | 5.6 | 23.7 / 5.8 | 48.5 | 42.8 | 41.1 | 0.01 / 0.00 | long_sb 46%, selected 13%, wait 11% |
| SpInfer-E | 72.3 | 74.2 | 64.3 | 112 | 13.8 | 2688 × 128 | 33 / 32 | 5.8 | 34.0 / 9.1 | 62.2 | 57.7 | 42.5 | 0.01 / 0.06 | long_sb 32%, selected 16%, wait 14% |
| Flash-LLM | 120.8 | 163.8 | 85.0 | 208 | 70.7 | 480 × 128 | 8 / 8 | 3.4 | 3.0 / 0.9 | 12.5 | 6.8 | 9.5 | 0.00 / 2.91 | long_sb 38%, short_sb 20%, wait 12% |
| cuBLAS bf16 | 139.6 | 201.4 | 90.4 | 124 | 17.9 | 1536 × 32 | 10 / 9 | 5.5 | 3.1 / 0.0 | 11.3 | 5.3 | 14.7 | 0.01 / 0.07 | long_sb 85%, wait 7%, selected 5% |
| ZipGEMM (dense) | 122.8 | 143.0 | 73.0 | 128 | 17.0 | 1536 × 128 | 33 / 31 | 3.8 | 42.7 / 11.1 | 107.2 | 64.6 | 47.6 | 0.00 / 0.00 | long_sb 27%, selected 18%, not_selected 16% |

### Qwen3-8B gate+up 24576×4096, Wanda 60 %, batch 64

| Library | time µs | DRAM read MB | DRAM % peak | regs/thr | smem/block KB | grid × block | occ. theor. / achieved % | tensor pipe % | ALU / FMA pipe % | instr. M | issue active % | L2 hit % | smem bank confl. M (ld/st) | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 97.4 | 88.9 | 57.2 | 150 | 57.5 | 188 × 384 | 25 / 24 | 32.2 | 18.2 / 4.7 | 54.5 | 35.1 | 54.9 | 0.00 / 3.10 | wait 28%, barrier 24%, short_sb 12% |
| SpInfer | 90.3 | 94.4 | 65.5 | 140 | 22.5 | 1536 × 128 | 25 / 23 | 38.2 | 21.1 / 5.2 | 53.6 | 40.6 | 69.9 | 0.04 / 0.03 | long_sb 24%, wait 19%, selected 15% |
| SpInfer-E | 99.5 | 74.6 | 47.0 | 140 | 26.1 | 1920 × 128 | 25 / 23 | 33.9 | 25.4 / 6.9 | 67.4 | 45.5 | 72.6 | 0.04 / 0.11 | wait 21%, long_sb 20%, selected 16% |
| Flash-LLM | 121.0 | 164.3 | 85.1 | 225 | 50.2 | 960 × 128 | 17 / 15 | 25.9 | 3.7 / 1.1 | 18.1 | 9.5 | 38.7 | 0.04 / 3.00 | long_sb 51%, wait 14%, mio 13% |
| cuBLAS bf16 | 144.7 | 201.9 | 87.4 | 230 | 82.9 | 480 × 128 | 8 / 8 | 22.0 | 1.5 / 0.4 | 12.2 | 5.4 | 46.5 | 0.25 / 0.00 | long_sb 50%, wait 18%, barrier 13% |
| ZipGEMM (dense) | 136.9 | 143.5 | 65.7 | 168 | 29.3 | 1536 × 128 | 25 / 23 | 26.3 | 37.7 / 10.0 | 113.0 | 58.7 | 66.7 | 0.03 / 0.01 | selected 21%, wait 20%, long_sb 17% |

### 3.5 ncu GPU time per call (all kernels one call launches, gate+up 50 %)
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

Auxiliary kernels are small for everyone (4–11 µs). cuBLAS launches a single kernel (141.2 / 145.4 µs at B = 8 / 64).

Auxiliary kernels are small for everyone (4–11 µs). cuBLAS launches a single kernel.

## 4. All four matrices, all batches (ncu, main kernel)
Cells are main-kernel time µs · DRAM read MB · DRAM % of peak; base clocks, cold caches. "—" = not runnable or not
measured: SpInfer / SpInfer-E fail on the 50 % o_proj matrix and need N ≥ 8; Flash-LLM's ncu runs stopped after gate+up
and qkv 50 % (its per-call times in §5 are complete except down); cuBLAS B = 1 on gate+up / o_proj has no report.

#### qkv 6144×4096: main-kernel time µs (ncu, base clocks) · DRAM read MB · DRAM % of peak

| Wanda | B | ours (DELTA4-E) | SpInfer | SpInfer-E | Flash-LLM | cuBLAS bf16 | ZipGEMM (dense) |
|---|---|---|---|---|---|---|---|
| 50 % | 1 | 26.4 · 25.6 · 61% | — | — | — | 37.7 · 50.4 · 84% | 40.8 · 35.9 · 55% |
| 50 % | 8 | 25.4 · 25.8 · 64% | 24.8 · 28.6 · 72% | 24.3 · 22.4 · 58% | 40.1 · 50.5 · 79% | 38.0 · 50.4 · 83% | 39.9 · 35.9 · 56% |
| 50 % | 16 | 27.0 · 26.1 · 61% | 25.2 · 28.6 · 71% | 24.4 · 22.4 · 58% | 39.4 · 50.5 · 80% | 41.6 · 50.5 · 76% | 40.5 · 36.0 · 56% |
| 50 % | 32 | 29.6 · 26.7 · 57% | 25.2 · 28.8 · 71% | 25.0 · 22.6 · 57% | 40.3 · 50.7 · 79% | 37.2 · 50.6 · 85% | 42.5 · 36.1 · 53% |
| 50 % | 64 | 32.1 · 27.7 · 54% | 27.8 · 29.0 · 65% | 30.0 · 22.8 · 48% | 39.6 · 50.9 · 81% | 37.9 · 50.9 · 84% | 43.7 · 36.4 · 52% |
| 60 % | 1 | 20.8 · 20.6 · 62% | — | — | — | 37.0 · 50.4 · 85% | 40.8 · 35.9 · 55% |
| 60 % | 8 | 20.8 · 20.8 · 63% | 21.8 · 23.5 · 68% | 23.0 · 18.6 · 51% | — | 38.0 · 50.4 · 83% | 39.9 · 35.9 · 56% |
| 60 % | 16 | 26.1 · 21.1 · 51% | 22.8 · 23.6 · 65% | 22.8 · 18.7 · 51% | — | 40.3 · 50.5 · 79% | 40.5 · 36.0 · 56% |
| 60 % | 32 | 29.3 · 21.6 · 46% | 23.1 · 23.7 · 64% | 24.1 · 18.8 · 49% | — | 37.4 · 50.6 · 85% | 42.5 · 36.1 · 53% |
| 60 % | 64 | 29.4 · 22.6 · 48% | 26.2 · 24.0 · 57% | 28.5 · 19.1 · 42% | — | 38.4 · 50.9 · 83% | 43.7 · 36.4 · 52% |

#### o_proj 4096×4096: main-kernel time µs (ncu, base clocks) · DRAM read MB · DRAM % of peak

| Wanda | B | ours (DELTA4-E) | SpInfer | SpInfer-E | Flash-LLM | cuBLAS bf16 | ZipGEMM (dense) |
|---|---|---|---|---|---|---|---|
| 50 % | 1 | 19.9 · 17.1 · 54% | — | — | — | — | 31.7 · 23.9 · 47% |
| 50 % | 8 | 19.3 · 17.3 · 56% | — | — | — | 25.5 · 33.6 · 83% | 32.3 · 23.9 · 47% |
| 50 % | 16 | 21.0 · 17.5 · 52% | — | — | — | 26.2 · 33.7 · 81% | 32.1 · 24.0 · 47% |
| 50 % | 32 | 21.4 · 17.8 · 52% | — | — | — | 27.3 · 33.9 · 78% | 33.0 · 24.1 · 46% |
| 50 % | 64 | 24.4 · 18.6 · 48% | — | — | — | 26.0 · 34.1 · 82% | 34.9 · 24.4 · 44% |
| 60 % | 1 | 17.3 · 13.8 · 50% | — | — | — | — | 31.7 · 23.9 · 47% |
| 60 % | 8 | 17.7 · 13.9 · 49% | 18.4 · 15.7 · 54% | 20.0 · 12.4 · 39% | — | 25.8 · 33.6 · 82% | 32.3 · 23.9 · 47% |
| 60 % | 16 | 20.1 · 14.2 · 44% | 19.0 · 15.8 · 52% | 20.0 · 12.5 · 39% | — | 25.4 · 33.7 · 83% | 32.1 · 24.0 · 47% |
| 60 % | 32 | 21.9 · 14.6 · 42% | 19.3 · 15.9 · 52% | 20.5 · 12.6 · 39% | — | 27.1 · 33.9 · 78% | 33.0 · 24.1 · 46% |
| 60 % | 64 | 22.9 · 15.3 · 42% | 21.2 · 16.2 · 48% | 22.8 · 12.9 · 35% | — | 26.2 · 34.1 · 82% | 34.9 · 24.4 · 44% |

#### gate+up 24576×4096: main-kernel time µs (ncu, base clocks) · DRAM read MB · DRAM % of peak

| Wanda | B | ours (DELTA4-E) | SpInfer | SpInfer-E | Flash-LLM | cuBLAS bf16 | ZipGEMM (dense) |
|---|---|---|---|---|---|---|---|
| 50 % | 1 | 88.6 · 102.3 · 72% | — | — | — | — | 123.8 · 148.1 · 72% |
| 50 % | 8 | 88.9 · 103.1 · 73% | 86.7 · 114.9 · 82% | 79.7 · 89.2 · 70% | 146.8 · 209.8 · 87% | 141.2 · 206.2 · 89% | 122.8 · 148.0 · 73% |
| 50 % | 16 | 93.9 · 103.9 · 69% | 88.3 · 115.7 · 81% | 80.3 · 89.3 · 70% | 146.6 · 210.5 · 88% | 140.8 · 206.3 · 90% | 123.6 · 148.0 · 73% |
| 50 % | 32 | 98.3 · 107.1 · 67% | 88.6 · 115.9 · 81% | 83.0 · 89.6 · 68% | 147.9 · 211.2 · 87% | 143.5 · 206.4 · 88% | 122.1 · 148.7 · 74% |
| 50 % | 64 | 104.4 · 110.3 · 65% | 97.4 · 117.3 · 74% | 102.6 · 89.8 · 55% | 149.0 · 213.0 · 87% | 145.4 · 206.6 · 87% | 136.9 · 148.7 · 66% |
| 60 % | 1 | 82.7 · 82.2 · 62% | — | — | — | — | 123.8 · 148.1 · 72% |
| 60 % | 8 | 83.7 · 82.9 · 62% | 74.0 · 93.9 · 80% | 72.3 · 74.2 · 64% | 120.8 · 168.7 · 85% | 139.6 · 206.1 · 90% | 122.8 · 148.0 · 73% |
| 60 % | 16 | 88.1 · 83.8 · 60% | 74.9 · 94.0 · 79% | 72.6 · 74.2 · 64% | 122.4 · 169.5 · 84% | 141.7 · 206.7 · 89% | 123.6 · 148.0 · 73% |
| 60 % | 32 | 88.4 · 85.5 · 61% | 75.9 · 94.3 · 78% | 77.3 · 74.4 · 60% | 123.9 · 169.5 · 83% | 143.7 · 206.4 · 88% | 122.1 · 148.7 · 74% |
| 60 % | 64 | 97.4 · 88.9 · 57% | 90.3 · 94.4 · 66% | 99.5 · 74.6 · 47% | 121.0 · 171.8 · 85% | 144.7 · 206.7 · 87% | 136.9 · 148.7 · 66% |

#### down 4096×12288: main-kernel time µs (ncu, base clocks) · DRAM read MB · DRAM % of peak

| Wanda | B | ours (DELTA4-E) | SpInfer | SpInfer-E | Flash-LLM | cuBLAS bf16 | ZipGEMM (dense) |
|---|---|---|---|---|---|---|---|
| 50 % | 1 | 47.4 · 51.1 · 68% | — | — | — | 70.8 · 100.7 · 89% | 85.4 · 71.5 · 52% |
| 50 % | 8 | 48.0 · 51.4 · 67% | 49.4 · 57.2 · 73% | 52.6 · 44.8 · 53% | — | 71.1 · 100.9 · 89% | 87.6 · 71.7 · 51% |
| 50 % | 16 | 50.4 · 51.7 · 64% | 49.7 · 57.4 · 72% | 52.6 · 45.0 · 54% | — | 71.3 · 101.2 · 89% | 85.5 · 71.9 · 53% |
| 50 % | 32 | 53.3 · 52.4 · 62% | 51.2 · 57.8 · 71% | 53.7 · 45.4 · 53% | — | 74.9 · 101.5 · 85% | 88.1 · 72.3 · 51% |
| 50 % | 64 | 54.8 · 53.7 · 62% | 54.9 · 58.6 · 67% | 59.6 · 46.2 · 49% | — | 85.0 · 102.4 · 75% | 92.7 · 73.1 · 49% |
| 60 % | 1 | 34.8 · 41.1 · 74% | — | — | — | 70.9 · 100.7 · 89% | 85.4 · 71.5 · 52% |
| 60 % | 8 | 36.8 · 41.4 · 71% | 45.3 · 47.1 · 65% | 49.5 · 37.2 · 47% | — | 70.9 · 101.0 · 89% | 87.6 · 71.7 · 51% |
| 60 % | 16 | 46.7 · 41.7 · 56% | 48.2 · 47.3 · 62% | 49.3 · 37.4 · 48% | — | 71.6 · 101.2 · 88% | 85.5 · 71.9 · 53% |
| 60 % | 32 | 50.4 · 42.4 · 53% | 48.0 · 47.7 · 62% | 50.6 · 37.8 · 47% | — | 74.1 · 101.7 · 86% | 88.1 · 72.3 · 51% |
| 60 % | 64 | 52.1 · 43.7 · 53% | 53.3 · 48.5 · 57% | 56.9 · 38.6 · 43% | — | 84.3 · 102.4 · 76% | 92.7 · 73.1 · 49% |

**Whole layer on ncu** (sum of the main kernels over the matrices both libraries ran; ratio = theirs / ours, > 1 means ours is faster):

| Wanda | B | ours µs (4 matrices) | vs SpInfer | vs SpInfer-E | vs cuBLAS | vs ZipGEMM (dense) |
|---|---|---|---|---|---|---|
| 50 % | 1 | 182.3 | — | — | 1.47× (2/4) | 1.55× |
| 50 % | 8 | 181.6 | 0.99× (3/4) | 0.96× (3/4) | 1.52× | 1.56× |
| 50 % | 16 | 192.3 | 0.95× (3/4) | 0.92× (3/4) | 1.46× | 1.46× |
| 50 % | 32 | 202.6 | 0.91× (3/4) | 0.89× (3/4) | 1.40× | 1.41× |
| 50 % | 64 | 215.7 | 0.94× (3/4) | 1.00× (3/4) | 1.36× | 1.43× |
| 60 % | 1 | 155.6 | — | — | 1.94× (2/4) | 1.81× |
| 60 % | 8 | 159.0 | 1.00× | 1.04× | 1.73× | 1.78× |
| 60 % | 16 | 181.0 | 0.91× | 0.91× | 1.54× | 1.56× |
| 60 % | 32 | 190.0 | 0.88× | 0.91× | 1.49× | 1.50× |
| 60 % | 64 | 201.8 | 0.95× | 1.03× | 1.45× | 1.53× |

## 5. GPU time per call at real clocks (nsys, flushed micro-benchmark)
All kernels of one call (main + split-K reduction, or our zero-fill + cast), median over flushed calls; ratio = theirs / ours.
SpInfer cannot run the 50 % o_proj matrix; Flash-LLM's down projection is missing at 60 % and at 50 % B = 64; ZipGEMM
per-call traces were not finished (its ncu data is in §4).

#### Wanda 50 %: GPU-only time per call (µs; ratio = theirs / ours)

| matrix | B | ours | cuBLAS | SpInfer | SpInfer-E | Flash-LLM | ZipGEMM (dense) | vs cuBLAS | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs ZipGEMM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qkv | 1 | 35.9 | 66.0 | — | — | — | — | 1.84× | — | — | — | — |
| qkv | 8 | 35.6 | 66.1 | 38.9 | 37.3 | 56.8 | — | 1.86× | 1.09× | 1.05× | 1.60× | — |
| qkv | 16 | 37.1 | 67.6 | 39.2 | 37.3 | 56.9 | — | 1.82× | 1.06× | 1.01× | 1.54× | — |
| qkv | 32 | 38.8 | 58.8 | 40.2 | 38.5 | 58.3 | — | 1.52× | 1.04× | 0.99× | 1.51× | — |
| qkv | 64 | 43.6 | 66.1 | 44.4 | 43.3 | 56.2 | — | 1.52× | 1.02× | 0.99× | 1.29× | — |
| o | 1 | 28.6 | 45.5 | — | — | — | — | 1.59× | — | — | — | — |
| o | 8 | 27.2 | 39.2 | — | — | 46.5 | — | 1.44× | — | — | 1.71× | — |
| o | 16 | 28.1 | 39.8 | — | — | 46.0 | — | 1.41× | — | — | 1.63× | — |
| o | 32 | 29.4 | 42.8 | — | — | 47.3 | — | 1.46× | — | — | 1.61× | — |
| o | 64 | 31.1 | 42.5 | — | — | 42.3 | — | 1.37× | — | — | 1.36× | — |
| gateup | 1 | 105.5 | 169.4 | — | — | — | — | 1.61× | — | — | — | — |
| gateup | 8 | 105.8 | 193.5 | 123.0 | 102.8 | 197.8 | — | 1.83× | 1.16× | 0.97× | 1.87× | — |
| gateup | 16 | 109.7 | 195.9 | 124.7 | 103.5 | 198.1 | — | 1.79× | 1.14× | 0.94× | 1.81× | — |
| gateup | 32 | 111.4 | 192.9 | 126.3 | 107.7 | 200.4 | — | 1.73× | 1.13× | 0.97× | 1.80× | — |
| gateup | 64 | 118.2 | 194.4 | 136.9 | 126.9 | 202.5 | — | 1.64× | 1.16× | 1.07× | 1.71× | — |
| down | 1 | 58.3 | 101.6 | — | — | — | — | 1.74× | — | — | — | — |
| down | 8 | 59.7 | 101.6 | 68.6 | 67.9 | 104.8 | — | 1.70× | 1.15× | 1.14× | 1.75× | — |
| down | 16 | 59.6 | 102.2 | 68.9 | 67.6 | 104.9 | — | 1.71× | 1.16× | 1.13× | 1.76× | — |
| down | 32 | 62.0 | 105.3 | 69.9 | 68.4 | 106.1 | — | 1.70× | 1.13× | 1.10× | 1.71× | — |
| down | 64 | 64.6 | 115.4 | 72.5 | 73.0 | — | — | 1.79× | 1.12× | 1.13× | — | — |

**Whole decoder layer (sum of qkv + o + gate+up + down), Wanda 50 %** (libraries that cannot run a matrix: that matrix excluded on both sides)

| B | ours µs | vs cuBLAS | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs ZipGEMM |
|---|---|---|---|---|---|---|
| 1 | 228.2 | 1.68× | — | — | — | — |
| 8 | 228.3 | 1.75× | 1.15× (3/4) | 1.03× (3/4) | 1.78× | — |
| 16 | 234.5 | 1.73× | 1.13× (3/4) | 1.01× (3/4) | 1.73× | — |
| 32 | 241.5 | 1.66× | 1.11× (3/4) | 1.01× (3/4) | 1.71× | — |
| 64 | 257.4 | 1.63× | 1.12× (3/4) | 1.07× (3/4) | 1.56× (3/4) | — |

#### Wanda 60 %: GPU-only time per call (µs; ratio = theirs / ours)

| matrix | B | ours | cuBLAS | SpInfer | SpInfer-E | Flash-LLM | ZipGEMM (dense) | vs cuBLAS | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs ZipGEMM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qkv | 1 | 29.8 | 66.2 | — | — | — | — | 2.22× | — | — | — | — |
| qkv | 8 | 30.9 | 66.3 | 35.4 | 34.5 | 48.5 | — | 2.15× | 1.15× | 1.12× | 1.57× | — |
| qkv | 16 | 32.4 | 67.5 | 36.7 | 35.6 | 49.1 | — | 2.08× | 1.13× | 1.10× | 1.51× | — |
| qkv | 32 | 34.2 | 58.9 | 37.1 | 36.6 | 50.3 | — | 1.73× | 1.08× | 1.07× | 1.47× | — |
| qkv | 64 | 36.5 | 65.9 | 42.4 | 41.0 | 48.4 | — | 1.81× | 1.16× | 1.12× | 1.33× | — |
| o | 1 | 25.3 | 45.8 | — | — | — | — | 1.81× | — | — | — | — |
| o | 8 | 26.6 | 39.4 | 32.0 | 29.2 | 39.7 | — | 1.48× | 1.20× | 1.10× | 1.50× | — |
| o | 16 | 25.7 | 39.3 | 32.6 | 29.3 | 39.5 | — | 1.53× | 1.27× | 1.14× | 1.54× | — |
| o | 32 | 26.3 | 42.6 | 32.7 | 30.6 | 40.6 | — | 1.62× | 1.24× | 1.17× | 1.55× | — |
| o | 64 | 27.8 | 42.4 | 34.4 | 33.1 | 37.2 | — | 1.53× | 1.24× | 1.19× | 1.34× | — |
| gateup | 1 | 91.0 | 168.6 | — | — | — | — | 1.85× | — | — | — | — |
| gateup | 8 | 90.8 | 193.3 | 102.1 | 90.8 | 164.0 | — | 2.13× | 1.12× | 1.00× | 1.81× | — |
| gateup | 16 | 94.3 | 196.5 | 103.7 | 92.8 | 166.3 | — | 2.08× | 1.10× | 0.98× | 1.76× | — |
| gateup | 32 | 97.3 | 192.9 | 107.3 | 97.7 | 169.0 | — | 1.98× | 1.10× | 1.00× | 1.74× | — |
| gateup | 64 | 104.1 | 194.8 | 120.9 | 118.2 | 169.3 | — | 1.87× | 1.16× | 1.14× | 1.63× | — |
| down | 1 | 49.4 | 101.7 | — | — | — | — | 2.06× | — | — | — | — |
| down | 8 | 50.4 | 101.6 | 64.2 | 64.2 | — | — | 2.02× | 1.27× | 1.27× | — | — |
| down | 16 | 52.8 | 102.3 | 64.6 | 63.5 | — | — | 1.94× | 1.22× | 1.20× | — | — |
| down | 32 | 54.8 | 105.5 | 65.8 | 64.9 | — | — | 1.93× | 1.20× | 1.19× | — | — |
| down | 64 | 58.0 | 115.9 | 68.4 | 70.1 | — | — | 2.00× | 1.18× | 1.21× | — | — |

**Whole decoder layer (sum of qkv + o + gate+up + down), Wanda 60 %** (libraries that cannot run a matrix: that matrix excluded on both sides)

| B | ours µs | vs cuBLAS | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs ZipGEMM |
|---|---|---|---|---|---|---|
| 1 | 195.4 | 1.96× | — | — | — | — |
| 8 | 198.6 | 2.02× | 1.18× | 1.10× | 1.70× (3/4) | — |
| 16 | 205.2 | 1.98× | 1.16× | 1.08× | 1.67× (3/4) | — |
| 32 | 212.4 | 1.88× | 1.14× | 1.08× | 1.65× (3/4) | — |
| 64 | 226.4 | 1.85× | 1.18× | 1.16× | 1.51× (3/4) | — |

## 6. Inside the model (Qwen3-8B decode, nsys)
GPU time per decode step by operation, eager mode with NVTX ranges (8 timed steps, 36 layers). "dense" = the same
Wanda-pruned model in bf16 via cuBLAS; "delta4e" = our format. "rest" = attention (RoPE, KV-cache update, SDPA),
residual adds and argmax.

##### Wanda 50 %
##### dense: GPU time per decode step by operation (ms; share of the step)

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

##### delta4e: GPU time per decode step by operation (ms; share of the step)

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

##### Wanda 60 %
##### dense: GPU time per decode step by operation (ms; share of the step)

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

##### delta4e: GPU time per decode step by operation (ms; share of the step)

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

**Speed-up over dense per operation inside the model** (dense / ours GPU time):

| Wanda | B | qkv | o_proj | gate+up | down | all four | whole step (GPU time) |
|---|---|---|---|---|---|---|---|
| 50 % | 1 | 1.58× | 1.32× | 1.55× | 1.53× | 1.53× | 1.36× |
| 50 % | 4 | 1.66× | 1.27× | 1.61× | 1.50× | 1.55× | 1.34× |
| 50 % | 16 | 1.72× | 1.28× | 1.67× | 1.52× | 1.60× | 1.34× |
| 50 % | 32 | 1.81× | 1.41× | 1.82× | 1.49× | 1.69× | 1.37× |
| 50 % | 64 | 1.69× | 1.12× | 1.68× | 1.58× | 1.59× | 1.25× |
| 60 % | 1 | 2.02× | 1.43× | 1.66× | 1.95× | 1.75× | 1.48× |
| 60 % | 4 | 2.10× | 1.38× | 1.73× | 1.91× | 1.78× | 1.45× |
| 60 % | 16 | 1.77× | 1.31× | 1.79× | 1.55× | 1.68× | 1.36× |
| 60 % | 32 | 1.82× | 1.40× | 1.85× | 1.56× | 1.72× | 1.36× |
| 60 % | 64 | 1.74× | 1.21× | 1.75× | 1.67× | 1.67× | 1.25× |

**Decode throughput** (full model, CUDA graphs, 64 decode steps, real prompts; GPU time above vs these wall times
agree within ~3 %):

| B | dense ms/step (tok/s) | ours 50 % ms/step (tok/s) | speed-up | ours 60 % ms/step (tok/s) | speed-up |
|---|---|---|---|---|---|
| 1 | 14.16 (71) | 10.39 (96) | 1.36× | 9.54 (105) | 1.49× |
| 4 | 15.17 (264) | 11.02 (363) | 1.38× | 10.16 (394) | 1.49× |
| 16 | 16.59 (965) | 12.35 (1296) | 1.34× | 11.76 (1360) | 1.40× |
| 32 | 19.04 (1681) | 13.85 (2310) | 1.37× | 13.36 (2396) | 1.40× |
| 64 | 22.28 (2872) | 17.65 (3626) | 1.26× | 16.99 (3766) | 1.28× |

What limits the end-to-end gain:
- At B = 1 the four sparse matrices are 72 % of dense step time; after compression they are 64 % of ours.
- The rest is unchanged: norms (~1.4 ms), lm_head (0.84 ms, kept dense) and attention / elementwise work.
- At B = 64, "rest" grows to 6.5–6.9 ms (30–40 % of the step). That is mostly PyTorch's KV-cache copy kernel (3.0 ms)
  and memory-efficient attention (2.7 ms). Only the four linear layers get faster.

## 7. Reconciling the regimes, and what it means for SpInfer
Per-call time of the same kernel in the three regimes (µs; in model = op time / 36):

| Wanda | B | matrix | cuBLAS: in model | ncu | nsys flushed | ours: in model | ncu | nsys flushed | SpInfer: ncu | nsys flushed |
|---|---|---|---|---|---|---|---|---|---|---|
| 50 % | 16 | qkv | 45.8 | 41.6 | 67.6 | 26.7 | 27.0 | 37.1 | 25.2 | 39.2 |
| 50 % | 16 | o | 25.7 | 26.2 | 39.8 | 20.0 | 21.0 | 28.1 | — | — |
| 50 % | 16 | gateup | 152.2 | 140.8 | 195.9 | 91.0 | 93.9 | 109.7 | 88.3 | 124.7 |
| 50 % | 16 | down | 71.6 | 71.3 | 102.2 | 47.2 | 50.4 | 59.6 | 49.7 | 68.9 |
| 50 % | 32 | qkv | 50.2 | 37.2 | 58.8 | 27.7 | 29.6 | 38.8 | 25.2 | 40.2 |
| 50 % | 32 | o | 29.2 | 27.3 | 42.8 | 20.8 | 21.4 | 29.4 | — | — |
| 50 % | 32 | gateup | 169.9 | 143.5 | 192.9 | 93.2 | 98.3 | 111.4 | 88.6 | 126.3 |
| 50 % | 32 | down | 75.0 | 74.9 | 105.3 | 50.3 | 53.3 | 62.0 | 51.2 | 69.9 |
| 50 % | 64 | qkv | 51.7 | 37.9 | 66.1 | 30.6 | 32.1 | 43.6 | 27.8 | 44.4 |
| 50 % | 64 | o | 27.5 | 26.0 | 42.5 | 24.5 | 24.4 | 31.1 | — | — |
| 50 % | 64 | gateup | 174.3 | 145.4 | 194.4 | 103.8 | 104.4 | 118.2 | 97.4 | 136.9 |
| 50 % | 64 | down | 86.6 | 85.0 | 115.4 | 55.0 | 54.8 | 64.6 | 54.9 | 72.5 |
| 60 % | 16 | qkv | 45.9 | 40.3 | 67.5 | 25.9 | 26.1 | 32.4 | 22.8 | 36.7 |
| 60 % | 16 | o | 25.6 | 25.4 | 39.3 | 19.5 | 20.1 | 25.7 | 19.0 | 32.6 |
| 60 % | 16 | gateup | 152.2 | 141.7 | 196.5 | 84.8 | 88.1 | 94.3 | 74.9 | 103.7 |
| 60 % | 16 | down | 71.6 | 71.6 | 102.3 | 46.1 | 46.7 | 52.8 | 48.2 | 64.6 |
| 60 % | 32 | qkv | 50.2 | 37.4 | 58.9 | 27.6 | 29.3 | 34.2 | 23.1 | 37.1 |
| 60 % | 32 | o | 29.2 | 27.1 | 42.6 | 20.9 | 21.9 | 26.3 | 19.3 | 32.7 |
| 60 % | 32 | gateup | 169.9 | 143.7 | 192.9 | 91.9 | 88.4 | 97.3 | 75.9 | 107.3 |
| 60 % | 32 | down | 75.0 | 74.1 | 105.5 | 48.0 | 50.4 | 54.8 | 48.0 | 65.8 |
| 60 % | 64 | qkv | 51.7 | 38.4 | 65.9 | 29.6 | 29.4 | 36.5 | 26.2 | 42.4 |
| 60 % | 64 | o | 27.5 | 26.2 | 42.4 | 22.8 | 22.9 | 27.8 | 21.2 | 34.4 |
| 60 % | 64 | gateup | 174.3 | 144.7 | 194.8 | 99.8 | 97.4 | 104.1 | 90.3 | 120.9 |
| 60 % | 64 | down | 86.5 | 84.3 | 115.9 | 52.0 | 52.1 | 58.0 | 53.3 | 68.4 |

**Reading the table:**
- In the model, both cuBLAS and ours run at almost exactly their ncu time:
  - gate+up 50 % B = 16: cuBLAS 152 (ncu 141), ours 91 (ncu 94);
  - down: cuBLAS 72 (ncu 71), ours 47 (ncu 50).
  - Ours stays within ~6 % of ncu on every row. cuBLAS does too, except qkv at B ≥ 32 and gate+up at B ≥ 32, where its
    in-model time is 18–36 % above ncu.
- The flushed micro-benchmark is far slower for everyone: cuBLAS +40–60 %, SpInfer +40–55 %, ours +15–40 % over ncu
  (ours' nsys time also includes its ~5 µs zero-fill + cast, which ncu's main-kernel time does not).
- The 512 MB flush memset leaves the L2 full of dirty lines. Their write-back competes with the next kernel's reads.
  Kernels that already run near peak DRAM bandwidth suffer most (cuBLAS 85–90 %, SpInfer 65–82 %); ours (46–74 %) has
  headroom and suffers less.
- A real decode step has no such dirty write-back: the previous kernels write only small activations.

**Conclusions**
1. ncu, not the flushed micro-benchmark, predicts in-model kernel time on this GPU. The 1.11–1.18× "ours vs SpInfer"
   of §5 comes from the flush method and is **not a valid claim**.
2. On ncu, ours vs SpInfer per layer is 0.88–1.04× (§4). That is a tie at B = 8 and SpInfer slightly ahead at
   B = 16–64. SpInfer-E is the same: 0.89–1.04×.
   - Per matrix, ours wins down at 60 % (B = 8: 36.8 vs 45.3 µs, 1.23×) and qkv / o_proj at 60 % B = 8.
   - SpInfer wins qkv and gate+up at B ≥ 16.
3. The earlier timed-benchmark claim (1.16–1.25× vs SpInfer, CUDA events) measured host launch overhead:
   ~14 µs for ours vs ~38 µs for SpInfer, whose API calls `cudaFuncSetAttribute` every call. CUDA graphs remove that
   overhead in real inference.
4. Still valid against SpInfer: ours runs **every** matrix and batch 1, where SpInfer fails on the 50 % o_proj matrix
   and needs N ≥ 8. Ours also reads 6–12 % fewer bytes. The format is lossless and 12-bit-value codebook based like
   SpInfer-E.
5. The definitive SpInfer number needs SpInfer kernels inside the model (CUDA graphs, same decode loop). That has not
   been run.

## 8. Analysis (hardware counters, all matrices)
**Memory traffic** is the dominant factor at these batch sizes. All six kernels are memory-bound up to B = 32 (tensor pipe
≤ 10 % at B ≤ 16).

Bytes read per call, 50 %:

| Kernel | qkv MB | gate+up MB |
|---|---|---|
| SpInfer-E | 22 | 89 |
| ours | 26 | 103 |
| SpInfer | 29 | 115 |
| ZipGEMM | 36 | 148 |
| cuBLAS / Flash-LLM | 50 | 206–213 |

The ordering is the same on every matrix. At 60 %, ours reads 21 / 83 MB.

**Streaming efficiency (DRAM % of peak):**

| Kernel | DRAM % of peak |
|---|---|
| cuBLAS | 75–90 % |
| Flash-LLM | 79–88 % |
| SpInfer | 48–82 % |
| ours | 42–74 % |
| SpInfer-E | 35–70 % |
| ZipGEMM | 44–74 % |

Ours is best at B ≤ 8 (persistent kernel, 49–74 %). It drops to 42–57 % at B = 32–64, where the warp-specialized kernel
spends more time per tile on decode. That is why SpInfer is faster although it reads more bytes.

**Tensor cores.**
- At B = 64 on gate+up: SpInfer 36–38 %, SpInfer-E 33–34 %, ours 30–32 %, ZipGEMM 26 %, Flash-LLM 22–26 %, cuBLAS 22 %.
- On the smaller matrices, ≤ 6 % for everyone.
- No kernel is tensor-bound.

**CUDA-core (decode) work.**
- Instructions per call on qkv: ZipGEMM 27–28 M, ours 13–20 M, SpInfer-E 15–18 M, SpInfer 12–14 M, Flash-LLM 4–5 M,
  cuBLAS 3 M. Gate+up is ~4× more.
- Ours has the highest branch share (9–11 % of instructions: delta-position decoding) and the fewest shared-memory loads
  (0.2 M vs 1.1–1.9 M on qkv). It decodes from registers into a shared tile that `ldmatrix` reads (197–393 K ldmatrix
  per call).

**Occupancy and registers.**
- Ours, persistent (B ≤ 16): 52–54 registers, 256 threads, limited to 2–3 blocks/SM by shared memory; 15–22 active
  warps per cycle (the highest of all).
- Ours, warp-specialized (B ≥ 32, some B = 16 shapes): 108–151 registers, 384 threads, 1 block/SM, ~11 active warps.
- SpInfer / SpInfer-E: 111–140 registers, 3–4 blocks/SM by registers, 10–13 warps.
- Flash-LLM: 208–233 registers, 4–7 warps.
- cuBLAS: 2–4 warps (big tiles + memory parallelism).
- Nobody spills registers (0 local-memory instructions).

**Stalls.**
- Ours waits on barriers (14–31 %), fixed-latency dependencies (17–29 %) and short scoreboard (9–15 %).
  Long scoreboard (global memory) is only 6–11 %.
- The others wait mainly on global memory (long scoreboard): SpInfer 24–56 %, cuBLAS 25–85 %, Flash-LLM 31–56 %
  (+ mio 12–32 %).
- Ours is the only kernel limited by its own pipeline (decode ↔ tensor-core hand-off) rather than by the memory system,
  so there is room to gain by overlapping the decode better.

**Shared memory and coalescing.**
- Ours and Flash-LLM have 3–4 M store bank-conflict wavefronts on gate+up (scattered writes into a dense tile);
  SpInfer and ZipGEMM decode straight into registers and have almost none.
- Ours issues the fewest global-load instructions: 49.5 K on qkv vs 85–90 K for SpInfer and 160 K for ZipGEMM
  (16-byte vector loads, 1.3–8.6 sectors / request).

## 9. Limitations
- **Flash-LLM:** uses random weights (its harness), and its ncu coverage stopped after gate+up and qkv at 50 %.
- **ZipGEMM:** runs on the dense weights, a different model setting; its nsys per-call traces were not finished.
- **ncu:** absolute times are at base clocks. §7 shows they nevertheless match in-model times for cuBLAS and ours.
- **SpInfer:** never run inside the model; its in-model time is inferred from ncu (§7).
- **One GPU type, one model** (Qwen3-8B); Gemma-4 31B results are in `3_gemma4_31b/`.

## 10. Reproduce
```bash
cd delta4/profile/compare
ROLE=ours run_role.sh; ROLE=spinfer run_role.sh; ROLE=flashllm run_role.sh; ROLE=zipgemm run_role.sh   # one GPU each (MATRIX, BATCHES env)
python3 extract.py > results_main.md && python3 per_call.py > results_per_call.md
MATRIX=qkv python3 extract_full.py <reports_dir> --no-sass > results_full_qkv.md   # likewise o, gateup, down
cd ../e2e
nsys profile --trace=cuda,nvtx python3 percall_py.py            # ours / cuBLAS per call (NVTX range per call)
LIB=spinfer ./percall_cpp.sh; LIB=flashllm ./percall_cpp.sh     # C++ libraries, then:
python3 flushed_percall.py && python3 parse_percall.py > out/percall.md
nsys profile --trace=cuda,nvtx python3 e2e_breakdown.py <model> # in-model per-op; nsys export --type sqlite, then
python3 breakdown_sqlite.py <file>.sqlite --json out/breakdown_50.json
cd ../compare && python3 build_kernel_doc.py <sections 3 file> > ../../../docs/KERNEL_PROFILING.md
```
Keep `.ncu-rep`, `.nsys-rep` and SQLite exports (20 MB – 1 GB each) on node-local disk; only the extracted markdown and
JSON belong in the repository. SASS hotspots for gate+up are in `results_full.md`.

## Appendix A. Full Nsight Compute tables, every matrix, sparsity and batch
Per matrix: memory hierarchy, instruction mix (pipe columns that the profiler reported as zero everywhere are dropped),
complete warp-stall breakdown, occupancy limiters, roofline position.

### A.1 qkv 6144×4096


#### Memory hierarchy

**Wanda 50 %, batch 1**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 25.6 | 60.8 | 60.1 | 6.2 | 30.5 | 24.1 | 49.5 | 1.34 | 6.1 / 12.3 / 196.6 |
| cuBLAS bf16 | 50.4 | 83.9 | 3.0 | 3.8 | 14.6 | 33.1 | 110.6 | 15.11 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 35.9 | 55.2 | 10.7 | 43.8 | 39.7 | 21.9 | 159.7 | 5.94 | 0.0 / 182.8 / 98.3 |

**Wanda 50 %, batch 8**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 25.8 | 63.9 | 16.3 | 24.7 | 30.0 | 25.5 | 49.5 | 3.99 | 6.1 / 12.3 / 196.6 |
| SpInfer | 28.6 | 72.2 | 7.1 | 40.0 | 36.0 | 29.0 | 87.6 | 8.03 | 0.0 / 132.9 / 98.3 |
| SpInfer-E | 22.4 | 57.9 | 8.6 | 41.7 | 35.1 | 23.2 | 87.6 | 7.21 | 0.0 / 120.6 / 98.3 |
| Flash-LLM | 50.5 | 78.9 | 4.9 | 13.2 | 17.5 | 31.1 | 140.7 | 13.08 | 0.0 / 122.7 / 122.9 |
| cuBLAS bf16 | 50.4 | 83.1 | 16.7 | 20.3 | 14.6 | 32.8 | 147.5 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 35.9 | 56.5 | 9.8 | 47.9 | 40.9 | 22.5 | 159.7 | 6.49 | 0.0 / 182.8 / 98.3 |

**Wanda 50 %, batch 16**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 26.1 | 60.6 | 8.9 | 38.4 | 35.3 | 24.2 | 49.5 | 5.98 | 6.1 / 24.6 / 393.2 |
| SpInfer | 28.6 | 71.3 | 6.7 | 46.4 | 35.8 | 28.7 | 87.6 | 8.60 | 0.0 / 132.9 / 98.3 |
| SpInfer-E | 22.4 | 57.9 | 8.2 | 49.0 | 35.8 | 24.1 | 89.9 | 7.80 | 0.0 / 121.8 / 98.3 |
| Flash-LLM | 50.5 | 80.5 | 5.2 | 15.4 | 18.0 | 31.8 | 140.7 | 13.14 | 0.0 / 122.7 / 122.9 |
| cuBLAS bf16 | 50.5 | 76.0 | 25.3 | 33.4 | 13.6 | 29.9 | 196.6 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 36.0 | 55.7 | 9.0 | 51.9 | 40.5 | 23.5 | 159.7 | 6.94 | 0.0 / 182.8 / 98.3 |

**Wanda 50 %, batch 32**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 26.7 | 56.6 | 8.6 | 38.8 | 31.8 | 22.5 | 49.5 | 6.08 | 6.1 / 25.3 / 294.9 |
| SpInfer | 28.8 | 71.4 | 6.2 | 55.4 | 38.7 | 34.9 | 87.6 | 9.53 | 0.0 / 132.9 / 196.6 |
| SpInfer-E | 22.6 | 56.6 | 7.4 | 58.5 | 38.1 | 30.6 | 89.9 | 8.88 | 0.0 / 121.8 / 196.6 |
| Flash-LLM | 50.7 | 78.8 | 5.9 | 18.7 | 18.4 | 31.1 | 140.7 | 13.25 | 0.0 / 122.7 / 147.5 |
| cuBLAS bf16 | 50.6 | 85.3 | 0.0 | 19.7 | 12.2 | 33.7 | 0.0 | 16.00 | 0.0 / 175.1 / 301.8 |
| ZipGEMM (dense) | 36.1 | 53.3 | 7.9 | 58.1 | 40.3 | 26.4 | 159.7 | 7.73 | 0.0 / 182.8 / 196.6 |

**Wanda 50 %, batch 64**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 27.7 | 54.2 | 4.5 | 53.8 | 34.1 | 23.4 | 49.5 | 8.59 | 6.1 / 50.6 / 393.2 |
| SpInfer | 29.0 | 65.4 | 5.1 | 66.0 | 40.8 | 43.9 | 85.2 | 10.93 | 0.0 / 184.8 / 393.2 |
| SpInfer-E | 22.8 | 47.7 | 5.6 | 69.5 | 36.5 | 36.5 | 85.2 | 10.57 | 0.0 / 172.5 / 393.2 |
| Flash-LLM | 50.9 | 80.7 | 6.0 | 35.9 | 23.8 | 32.0 | 139.3 | 13.88 | 0.0 / 163.6 / 294.9 |
| cuBLAS bf16 | 50.9 | 84.3 | 0.0 | 49.3 | 19.5 | 33.7 | 0.0 | 16.00 | 0.0 / 212.0 / 394.8 |
| ZipGEMM (dense) | 36.4 | 52.2 | 6.5 | 66.3 | 40.8 | 33.5 | 159.7 | 8.96 | 0.0 / 231.9 / 393.2 |

**Wanda 60 %, batch 1**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 20.6 | 62.1 | 55.3 | 10.1 | 33.6 | 24.8 | 49.7 | 1.41 | 6.1 / 12.3 / 196.6 |
| cuBLAS bf16 | 50.4 | 85.4 | 3.0 | 3.8 | 15.1 | 33.7 | 110.6 | 15.11 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 35.9 | 55.2 | 10.7 | 43.8 | 39.7 | 21.9 | 159.7 | 5.94 | 0.0 / 182.8 / 98.3 |

**Wanda 60 %, batch 8**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 20.8 | 62.6 | 13.8 | 38.9 | 34.2 | 25.3 | 49.7 | 4.49 | 6.1 / 12.3 / 196.6 |
| SpInfer | 23.5 | 67.8 | 8.6 | 41.6 | 40.5 | 27.4 | 89.9 | 7.27 | 0.0 / 124.4 / 98.3 |
| SpInfer-E | 18.6 | 50.8 | 9.8 | 43.1 | 35.9 | 20.3 | 87.6 | 6.67 | 0.0 / 112.5 / 98.3 |
| cuBLAS bf16 | 50.4 | 83.2 | 16.8 | 20.4 | 14.7 | 32.8 | 147.5 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 35.9 | 56.5 | 9.8 | 47.9 | 40.9 | 22.5 | 159.7 | 6.49 | 0.0 / 182.8 / 98.3 |

**Wanda 60 %, batch 16**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 21.1 | 50.8 | 15.7 | 30.0 | 28.2 | 20.1 | 49.5 | 4.06 | 6.1 / 12.7 / 196.6 |
| SpInfer | 23.6 | 64.9 | 8.0 | 48.7 | 39.1 | 26.9 | 89.9 | 7.93 | 0.0 / 124.4 / 98.3 |
| SpInfer-E | 18.7 | 51.4 | 8.7 | 51.3 | 36.6 | 22.4 | 87.6 | 7.44 | 0.0 / 112.5 / 98.3 |
| cuBLAS bf16 | 50.5 | 78.6 | 25.1 | 33.7 | 14.0 | 31.0 | 196.6 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 36.0 | 55.7 | 9.0 | 51.9 | 40.5 | 23.5 | 159.7 | 6.94 | 0.0 / 182.8 / 98.3 |

**Wanda 60 %, batch 32**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 21.6 | 46.4 | 8.6 | 43.8 | 30.0 | 18.4 | 49.5 | 6.08 | 6.1 / 25.3 / 294.9 |
| SpInfer | 23.7 | 64.4 | 7.2 | 58.0 | 42.1 | 34.4 | 89.9 | 8.99 | 0.0 / 124.4 / 196.6 |
| SpInfer-E | 18.8 | 49.0 | 8.0 | 61.0 | 38.4 | 28.8 | 89.9 | 8.54 | 0.0 / 113.7 / 196.6 |
| cuBLAS bf16 | 50.6 | 84.9 | 0.0 | 19.7 | 12.2 | 33.6 | 0.0 | 16.00 | 0.0 / 175.1 / 301.8 |
| ZipGEMM (dense) | 36.1 | 53.3 | 7.9 | 58.1 | 40.3 | 26.4 | 159.7 | 7.73 | 0.0 / 182.8 / 196.6 |

**Wanda 60 %, batch 64**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 22.6 | 48.3 | 4.5 | 58.7 | 31.8 | 24.6 | 49.5 | 8.59 | 6.1 / 50.6 / 393.2 |
| SpInfer | 24.0 | 57.4 | 5.5 | 68.9 | 42.5 | 43.2 | 85.2 | 10.63 | 0.0 / 175.1 / 393.2 |
| SpInfer-E | 19.1 | 42.0 | 5.9 | 72.0 | 37.4 | 36.0 | 85.2 | 10.35 | 0.0 / 164.4 / 393.2 |
| cuBLAS bf16 | 50.9 | 83.1 | 0.0 | 49.3 | 19.1 | 33.1 | 0.0 | 16.00 | 0.0 / 212.0 / 394.8 |
| ZipGEMM (dense) | 36.4 | 52.2 | 6.5 | 66.3 | 40.8 | 33.5 | 159.7 | 8.96 | 0.0 / 231.9 / 393.2 |


#### Instruction mix (share of executed warp instructions, by pipe; plus selected operation counts)

**Wanda 50 %, batch 1**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 17.3 | 7.8 | 0.6 | 9.7 | 0.20 / 0.55 | 30.6 |
| cuBLAS bf16 | 2.8 | 42.3 | 6.9 | 0.6 | 0.79 / 0.20 | 32.0 |
| ZipGEMM (dense) | 27.3 | 12.5 | 0.4 | 1.0 | 1.90 / 0.02 | 31.9 |

**Wanda 50 %, batch 8**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 17.2 | 7.9 | 0.6 | 9.7 | 0.20 / 0.55 | 30.7 |
| SpInfer | 12.4 | 15.4 | 0.8 | 1.6 | 1.19 / 0.02 | 31.9 |
| SpInfer-E | 16.3 | 11.2 | 0.6 | 1.9 | 1.10 / 0.07 | 31.5 |
| Flash-LLM | 3.7 | 25.0 | 2.7 | 10.1 | 0.01 / 0.46 | 31.6 |
| cuBLAS bf16 | 2.8 | 42.3 | 6.9 | 0.6 | 0.79 / 0.20 | 32.0 |
| ZipGEMM (dense) | 26.8 | 12.8 | 0.4 | 1.0 | 1.91 / 0.01 | 31.9 |

**Wanda 50 %, batch 16**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 19.7 | 8.2 | 1.0 | 8.7 | 0.20 / 0.55 | 30.9 |
| SpInfer | 12.5 | 15.4 | 1.6 | 1.6 | 1.20 / 0.02 | 31.9 |
| SpInfer-E | 16.6 | 11.2 | 1.2 | 2.0 | 1.11 / 0.07 | 31.5 |
| Flash-LLM | 3.9 | 24.2 | 5.0 | 9.6 | 0.02 / 0.46 | 31.6 |
| cuBLAS bf16 | 2.8 | 42.3 | 6.9 | 0.6 | 0.79 / 0.20 | 32.0 |
| ZipGEMM (dense) | 26.9 | 12.7 | 0.7 | 1.0 | 1.92 / 0.01 | 31.9 |

**Wanda 50 %, batch 32**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 15.4 | 9.5 | 2.6 | 10.0 | 0.21 / 0.54 | 30.6 |
| SpInfer | 12.9 | 16.1 | 3.0 | 1.6 | 1.22 / 0.04 | 31.9 |
| SpInfer-E | 17.0 | 11.9 | 2.3 | 2.0 | 1.13 / 0.10 | 31.5 |
| Flash-LLM | 4.3 | 24.3 | 9.2 | 8.9 | 0.04 / 0.49 | 31.6 |
| cuBLAS bf16 | 3.5 | 19.4 | 22.2 | 0.9 | 0.02 / 0.04 | 32.0 |
| ZipGEMM (dense) | 27.3 | 13.0 | 1.4 | 1.0 | 1.93 / 0.02 | 31.9 |

**Wanda 50 %, batch 64**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 16.6 | 10.2 | 4.7 | 10.5 | 0.21 / 0.54 | 30.7 |
| SpInfer | 13.7 | 17.5 | 5.7 | 1.5 | 1.24 / 0.06 | 31.9 |
| SpInfer-E | 17.7 | 13.1 | 4.5 | 1.8 | 1.15 / 0.11 | 31.5 |
| Flash-LLM | 5.2 | 27.2 | 15.2 | 5.9 | 0.09 / 0.53 | 31.8 |
| cuBLAS bf16 | 3.5 | 27.2 | 22.6 | 0.8 | 0.00 / 0.01 | 32.0 |
| ZipGEMM (dense) | 28.3 | 13.8 | 2.8 | 1.0 | 1.95 / 0.05 | 31.9 |

**Wanda 60 %, batch 1**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 16.7 | 7.7 | 0.6 | 10.1 | 0.19 / 0.46 | 31.0 |
| cuBLAS bf16 | 2.8 | 42.3 | 6.9 | 0.6 | 0.79 / 0.20 | 32.0 |
| ZipGEMM (dense) | 27.3 | 12.5 | 0.4 | 1.0 | 1.90 / 0.02 | 31.9 |

**Wanda 60 %, batch 8**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 16.6 | 7.7 | 0.6 | 10.3 | 0.19 / 0.46 | 31.0 |
| SpInfer | 12.3 | 15.3 | 0.8 | 1.5 | 1.19 / 0.02 | 31.9 |
| SpInfer-E | 15.4 | 11.4 | 0.6 | 1.9 | 1.08 / 0.06 | 31.4 |
| cuBLAS bf16 | 2.8 | 42.3 | 6.9 | 0.6 | 0.79 / 0.20 | 32.0 |
| ZipGEMM (dense) | 26.8 | 12.8 | 0.4 | 1.0 | 1.91 / 0.01 | 31.9 |

**Wanda 60 %, batch 16**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 13.4 | 9.1 | 1.5 | 10.7 | 0.20 / 0.44 | 30.8 |
| SpInfer | 12.5 | 15.2 | 1.6 | 1.6 | 1.20 / 0.02 | 31.9 |
| SpInfer-E | 15.6 | 11.4 | 1.3 | 1.9 | 1.09 / 0.06 | 31.4 |
| cuBLAS bf16 | 2.8 | 42.3 | 6.9 | 0.6 | 0.79 / 0.20 | 32.0 |
| ZipGEMM (dense) | 26.9 | 12.7 | 0.7 | 1.0 | 1.92 / 0.01 | 31.9 |

**Wanda 60 %, batch 32**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 14.4 | 9.6 | 2.7 | 10.3 | 0.20 / 0.44 | 30.9 |
| SpInfer | 12.9 | 16.0 | 3.0 | 1.6 | 1.22 / 0.04 | 31.9 |
| SpInfer-E | 16.1 | 12.1 | 2.4 | 2.0 | 1.11 / 0.09 | 31.5 |
| cuBLAS bf16 | 3.5 | 19.4 | 22.2 | 0.9 | 0.02 / 0.04 | 32.0 |
| ZipGEMM (dense) | 27.3 | 13.0 | 1.4 | 1.0 | 1.93 / 0.02 | 31.9 |

**Wanda 60 %, batch 64**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 15.5 | 10.3 | 5.1 | 10.9 | 0.20 / 0.44 | 31.0 |
| SpInfer | 13.6 | 17.4 | 5.8 | 1.4 | 1.24 / 0.06 | 31.9 |
| SpInfer-E | 16.8 | 13.4 | 4.7 | 1.8 | 1.13 / 0.10 | 31.5 |
| cuBLAS bf16 | 3.5 | 27.2 | 22.6 | 0.8 | 0.00 / 0.01 | 32.0 |
| ZipGEMM (dense) | 28.3 | 13.8 | 2.8 | 1.0 | 1.95 / 0.05 | 31.9 |


#### Warp-stall breakdown (share of sampled warp states, all reasons ≥ 1 %)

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


#### Occupancy limiters (max blocks per SM allowed by each resource; the minimum is the limit)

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


#### Roofline position (dense-equivalent work 2·M·K·N; all six multiply full dense tiles on tensor cores)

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


### A.2 o_proj 4096×4096


#### Memory hierarchy

**Wanda 50 %, batch 1**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 17.1 | 53.8 | 55.2 | 9.2 | 26.3 | 21.5 | 33.1 | 1.41 | 4.1 / 8.2 / 131.1 |
| ZipGEMM (dense) | 23.9 | 47.3 | 10.7 | 43.9 | 33.7 | 18.7 | 106.5 | 5.93 | 0.0 / 121.9 / 65.5 |

**Wanda 50 %, batch 8**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 17.3 | 56.1 | 13.9 | 33.3 | 27.7 | 22.6 | 33.1 | 4.41 | 4.1 / 8.2 / 131.1 |
| cuBLAS bf16 | 33.6 | 82.7 | 0.0 | 20.3 | 24.6 | 33.1 | 81.9 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 23.9 | 46.6 | 9.8 | 48.0 | 33.3 | 18.5 | 106.5 | 6.48 | 0.0 / 121.9 / 65.5 |

**Wanda 50 %, batch 16**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 17.5 | 52.2 | 7.5 | 48.6 | 30.5 | 21.1 | 33.1 | 6.69 | 4.1 / 16.4 / 262.1 |
| cuBLAS bf16 | 33.7 | 80.7 | 0.0 | 32.8 | 24.1 | 32.3 | 98.3 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 24.0 | 46.9 | 9.0 | 51.9 | 33.5 | 19.7 | 106.5 | 6.93 | 0.0 / 121.9 / 65.5 |

**Wanda 50 %, batch 32**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 17.8 | 52.3 | 7.8 | 40.7 | 28.2 | 21.0 | 33.0 | 6.14 | 4.1 / 17.1 / 165.3 |
| cuBLAS bf16 | 33.9 | 77.8 | 0.0 | 19.4 | 11.3 | 31.0 | 0.0 | 16.00 | 0.0 / 149.0 / 205.1 |
| ZipGEMM (dense) | 24.1 | 46.0 | 7.9 | 58.0 | 34.1 | 22.7 | 106.5 | 7.72 | 0.0 / 121.9 / 131.1 |

**Wanda 50 %, batch 64**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 18.6 | 48.0 | 4.1 | 56.0 | 29.9 | 24.5 | 33.0 | 8.65 | 4.1 / 34.2 / 262.1 |
| cuBLAS bf16 | 34.1 | 82.1 | 0.0 | 48.0 | 15.5 | 34.3 | 0.0 | 16.00 | 0.0 / 117.5 / 200.4 |
| ZipGEMM (dense) | 24.4 | 43.9 | 6.5 | 66.1 | 35.1 | 27.9 | 106.5 | 8.95 | 0.0 / 154.6 / 262.1 |

**Wanda 60 %, batch 1**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 13.8 | 49.9 | 57.7 | 9.3 | 26.6 | 20.0 | 33.1 | 1.34 | 4.1 / 8.2 / 131.1 |
| ZipGEMM (dense) | 23.9 | 47.3 | 10.7 | 43.9 | 33.7 | 18.7 | 106.5 | 5.93 | 0.0 / 121.9 / 65.5 |

**Wanda 60 %, batch 8**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 13.9 | 49.4 | 15.1 | 31.2 | 26.8 | 19.8 | 33.1 | 3.99 | 4.1 / 8.2 / 131.1 |
| SpInfer | 15.7 | 53.6 | 8.2 | 41.8 | 31.7 | 21.5 | 58.4 | 7.38 | 0.0 / 82.0 / 65.5 |
| SpInfer-E | 12.4 | 39.1 | 10.1 | 43.2 | 27.7 | 15.6 | 59.9 | 6.55 | 0.0 / 76.2 / 65.5 |
| cuBLAS bf16 | 33.6 | 81.8 | 0.0 | 20.3 | 24.1 | 32.7 | 81.9 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 23.9 | 46.6 | 9.8 | 48.0 | 33.3 | 18.5 | 106.5 | 6.48 | 0.0 / 121.9 / 65.5 |

**Wanda 60 %, batch 16**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 14.2 | 44.3 | 14.4 | 32.7 | 25.1 | 17.7 | 33.0 | 4.11 | 4.1 / 8.6 / 131.1 |
| SpInfer | 15.8 | 52.2 | 7.6 | 48.8 | 30.9 | 21.4 | 58.4 | 8.04 | 0.0 / 82.0 / 65.5 |
| SpInfer-E | 12.5 | 39.2 | 8.7 | 51.3 | 27.7 | 17.0 | 58.4 | 7.41 | 0.0 / 75.4 / 65.5 |
| cuBLAS bf16 | 33.7 | 83.2 | 0.0 | 32.9 | 24.7 | 33.4 | 98.3 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 24.0 | 46.9 | 9.0 | 51.9 | 33.5 | 19.7 | 106.5 | 6.93 | 0.0 / 121.9 / 65.5 |

**Wanda 60 %, batch 32**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 14.6 | 41.7 | 7.8 | 46.5 | 26.2 | 16.6 | 33.0 | 6.14 | 4.1 / 17.1 / 196.6 |
| SpInfer | 15.9 | 51.8 | 7.2 | 57.8 | 33.5 | 27.5 | 59.9 | 9.00 | 0.0 / 82.8 / 131.1 |
| SpInfer-E | 12.6 | 38.6 | 7.5 | 61.2 | 29.3 | 22.3 | 58.4 | 8.61 | 0.0 / 75.4 / 131.1 |
| cuBLAS bf16 | 33.9 | 78.3 | 0.0 | 19.4 | 11.3 | 31.2 | 0.0 | 16.00 | 0.0 / 149.0 / 205.1 |
| ZipGEMM (dense) | 24.1 | 46.0 | 7.9 | 58.0 | 34.1 | 22.7 | 106.5 | 7.72 | 0.0 / 121.9 / 131.1 |

**Wanda 60 %, batch 64**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 15.3 | 42.0 | 4.1 | 60.8 | 29.5 | 23.5 | 33.0 | 8.65 | 4.1 / 34.2 / 262.1 |
| SpInfer | 16.2 | 47.9 | 5.9 | 68.0 | 35.5 | 36.1 | 58.4 | 10.55 | 0.0 / 117.9 / 262.1 |
| SpInfer-E | 12.9 | 35.4 | 6.4 | 71.0 | 31.4 | 30.3 | 58.4 | 10.23 | 0.0 / 111.2 / 262.1 |
| cuBLAS bf16 | 34.1 | 81.7 | 0.0 | 48.0 | 15.4 | 34.1 | 0.0 | 16.00 | 0.0 / 117.5 / 200.4 |
| ZipGEMM (dense) | 24.4 | 43.9 | 6.5 | 66.1 | 35.1 | 27.9 | 106.5 | 8.95 | 0.0 / 154.6 / 262.1 |


#### Instruction mix (share of executed warp instructions, by pipe; plus selected operation counts)

**Wanda 50 %, batch 1**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 11.6 | 7.7 | 0.6 | 10.2 | 0.13 / 0.36 | 30.9 |
| ZipGEMM (dense) | 18.2 | 12.5 | 0.4 | 1.0 | 1.26 / 0.01 | 31.9 |

**Wanda 50 %, batch 8**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 11.5 | 7.8 | 0.6 | 10.3 | 0.13 / 0.36 | 30.9 |
| cuBLAS bf16 | 2.6 | 51.3 | 9.9 | 1.5 | 1.05 / 0.14 | 32.0 |
| ZipGEMM (dense) | 17.9 | 12.8 | 0.4 | 1.0 | 1.27 / 0.01 | 31.9 |

**Wanda 50 %, batch 16**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 13.2 | 8.1 | 1.0 | 9.1 | 0.13 / 0.36 | 31.1 |
| cuBLAS bf16 | 2.6 | 51.3 | 9.9 | 1.5 | 1.05 / 0.14 | 32.0 |
| ZipGEMM (dense) | 18.0 | 12.7 | 0.7 | 1.0 | 1.27 / 0.01 | 31.9 |

**Wanda 50 %, batch 32**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 9.4 | 10.0 | 2.8 | 10.7 | 0.13 / 0.35 | 30.6 |
| cuBLAS bf16 | 2.9 | 18.8 | 18.2 | 1.1 | 0.02 / 0.05 | 32.0 |
| ZipGEMM (dense) | 18.2 | 13.0 | 1.4 | 1.0 | 1.28 / 0.02 | 31.9 |

**Wanda 50 %, batch 64**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 11.2 | 10.0 | 4.7 | 10.8 | 0.13 / 0.35 | 30.9 |
| cuBLAS bf16 | 2.4 | 17.8 | 21.6 | 1.1 | 0.01 / 0.02 | 32.0 |
| ZipGEMM (dense) | 18.8 | 13.8 | 2.8 | 1.0 | 1.29 / 0.03 | 31.9 |

**Wanda 60 %, batch 1**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 11.0 | 7.7 | 0.6 | 10.2 | 0.13 / 0.31 | 31.0 |
| ZipGEMM (dense) | 18.2 | 12.5 | 0.4 | 1.0 | 1.26 / 0.01 | 31.9 |

**Wanda 60 %, batch 8**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 11.0 | 7.7 | 0.6 | 10.3 | 0.13 / 0.31 | 31.0 |
| SpInfer | 8.1 | 15.3 | 0.8 | 1.5 | 0.79 / 0.01 | 31.9 |
| SpInfer-E | 10.3 | 11.4 | 0.6 | 1.9 | 0.72 / 0.04 | 31.4 |
| cuBLAS bf16 | 2.6 | 51.3 | 9.9 | 1.5 | 1.05 / 0.14 | 32.0 |
| ZipGEMM (dense) | 17.9 | 12.8 | 0.4 | 1.0 | 1.27 / 0.01 | 31.9 |

**Wanda 60 %, batch 16**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 9.1 | 8.9 | 1.4 | 10.9 | 0.13 / 0.30 | 30.7 |
| SpInfer | 8.3 | 15.2 | 1.6 | 1.5 | 0.80 / 0.01 | 31.9 |
| SpInfer-E | 10.4 | 11.4 | 1.3 | 1.9 | 0.72 / 0.04 | 31.4 |
| cuBLAS bf16 | 2.6 | 51.3 | 9.9 | 1.5 | 1.05 / 0.14 | 32.0 |
| ZipGEMM (dense) | 18.0 | 12.7 | 0.7 | 1.0 | 1.27 / 0.01 | 31.9 |

**Wanda 60 %, batch 32**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 9.8 | 9.4 | 2.7 | 10.5 | 0.13 / 0.30 | 30.8 |
| SpInfer | 8.6 | 16.0 | 3.0 | 1.6 | 0.82 / 0.03 | 31.9 |
| SpInfer-E | 10.7 | 12.1 | 2.5 | 1.9 | 0.74 / 0.05 | 31.5 |
| cuBLAS bf16 | 2.9 | 18.8 | 18.2 | 1.1 | 0.02 / 0.05 | 32.0 |
| ZipGEMM (dense) | 18.2 | 13.0 | 1.4 | 1.0 | 1.28 / 0.02 | 31.9 |

**Wanda 60 %, batch 64**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 10.6 | 10.2 | 5.0 | 11.2 | 0.13 / 0.30 | 30.9 |
| SpInfer | 9.2 | 17.5 | 5.7 | 1.4 | 0.84 / 0.05 | 31.9 |
| SpInfer-E | 11.3 | 13.5 | 4.6 | 1.8 | 0.76 / 0.08 | 31.5 |
| cuBLAS bf16 | 2.4 | 17.8 | 21.6 | 1.1 | 0.01 / 0.02 | 32.0 |
| ZipGEMM (dense) | 18.8 | 13.8 | 2.8 | 1.0 | 1.29 / 0.03 | 31.9 |


#### Warp-stall breakdown (share of sampled warp states, all reasons ≥ 1 %)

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


#### Occupancy limiters (max blocks per SM allowed by each resource; the minimum is the limit)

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


#### Roofline position (dense-equivalent work 2·M·K·N; all six multiply full dense tiles on tensor cores)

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


### A.3 gate+up 24576×4096


#### Memory hierarchy

**Wanda 50 %, batch 1**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 102.3 | 0.02 | 72.3 | 64.0 | 4.1 | 36.4 | 28.7 | 197.7 | 1.35 | 24.6 / 49.2 / 786.4 |
| ZipGEMM (dense) | 143.0 | 5.14 | 72.4 | 10.7 | 43.2 | 54.9 | 29.4 | 639.0 | 5.91 | 0.0 / 731.1 / 393.2 |

**Wanda 50 %, batch 8**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 103.0 | 0.08 | 72.7 | 18.6 | 21.2 | 36.3 | 28.9 | 197.7 | 4.00 | 24.6 / 49.2 / 786.4 |
| SpInfer | 114.0 | 0.86 | 82.4 | 6.9 | 39.8 | 42.3 | 32.8 | 341.0 | 8.14 | 0.0 / 526.5 / 393.2 |
| SpInfer-E | 89.2 | 0.00 | 70.2 | 8.3 | 41.2 | 44.4 | 28.0 | 341.0 | 7.31 | 0.0 / 477.4 / 393.2 |
| Flash-LLM | 204.7 | 5.09 | 87.4 | 4.7 | 8.8 | 18.3 | 33.7 | 544.1 | 13.14 | 0.0 / 476.9 / 491.5 |
| cuBLAS bf16 | 201.4 | 4.75 | 89.4 | 22.5 | 14.0 | 15.7 | 34.6 | 589.8 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 143.0 | 4.99 | 73.0 | 9.8 | 47.6 | 55.5 | 29.6 | 639.0 | 6.47 | 0.0 / 731.1 / 393.2 |

**Wanda 50 %, batch 16**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 103.9 | 0.02 | 69.3 | 10.3 | 34.3 | 41.0 | 27.7 | 197.7 | 5.99 | 24.6 / 98.3 / 1572.9 |
| SpInfer | 114.1 | 1.64 | 81.0 | 6.4 | 46.5 | 42.1 | 32.3 | 341.0 | 8.71 | 0.0 / 526.5 / 393.2 |
| SpInfer-E | 89.3 | 0.01 | 69.7 | 7.5 | 49.1 | 44.9 | 28.5 | 341.0 | 8.00 | 0.0 / 477.4 / 393.2 |
| Flash-LLM | 204.8 | 5.71 | 87.5 | 4.9 | 11.2 | 18.8 | 34.2 | 544.1 | 13.20 | 0.0 / 476.9 / 491.5 |
| cuBLAS bf16 | 201.5 | 4.79 | 89.7 | 30.8 | 27.7 | 16.2 | 35.1 | 786.4 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 143.1 | 4.90 | 72.6 | 9.0 | 51.7 | 55.5 | 31.3 | 639.0 | 6.92 | 0.0 / 731.1 / 393.2 |

**Wanda 50 %, batch 32**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 105.6 | 1.45 | 67.3 | 10.0 | 34.2 | 39.9 | 26.9 | 197.5 | 6.02 | 24.6 / 99.0 / 1179.6 |
| SpInfer | 114.2 | 1.73 | 80.8 | 5.7 | 55.9 | 45.9 | 39.1 | 341.0 | 9.64 | 0.0 / 526.5 / 786.4 |
| SpInfer-E | 89.4 | 0.13 | 67.6 | 6.5 | 59.3 | 47.7 | 36.3 | 341.0 | 9.09 | 0.0 / 477.4 / 786.4 |
| Flash-LLM | 204.9 | 6.28 | 86.8 | 5.4 | 15.4 | 19.5 | 34.0 | 544.1 | 13.32 | 0.0 / 476.9 / 589.8 |
| cuBLAS bf16 | 201.6 | 4.77 | 88.1 | 1.5 | 51.3 | 16.2 | 35.9 | 10.8 | 15.96 | 0.0 / 909.3 / 1597.4 |
| ZipGEMM (dense) | 143.2 | 5.46 | 73.5 | 7.9 | 58.1 | 55.4 | 37.3 | 639.0 | 7.71 | 0.0 / 731.1 / 786.4 |

**Wanda 50 %, batch 64**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 109.0 | 1.27 | 65.4 | 5.2 | 49.8 | 38.3 | 26.4 | 197.5 | 8.52 | 24.6 / 198.1 / 1182.6 |
| SpInfer | 114.5 | 2.88 | 73.6 | 4.6 | 67.0 | 48.7 | 50.2 | 331.8 | 11.03 | 0.0 / 730.8 / 1572.9 |
| SpInfer-E | 89.7 | 0.11 | 54.8 | 5.0 | 70.5 | 44.4 | 42.8 | 331.8 | 10.66 | 0.0 / 681.6 / 1572.9 |
| Flash-LLM | 207.9 | 5.17 | 87.4 | 4.3 | 32.8 | 23.2 | 34.1 | 523.2 | 13.96 | 0.0 / 617.5 / 1179.6 |
| cuBLAS bf16 | 201.9 | 4.69 | 87.1 | 4.4 | 46.5 | 13.8 | 33.9 | 31.2 | 15.97 | 0.0 / 549.1 / 801.8 |
| ZipGEMM (dense) | 143.5 | 5.18 | 65.7 | 6.5 | 66.7 | 58.4 | 44.0 | 639.0 | 8.94 | 0.0 / 927.7 / 1572.9 |

**Wanda 60 %, batch 1**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 82.2 | 0.00 | 62.3 | 64.0 | 5.1 | 33.6 | 24.6 | 197.7 | 1.35 | 24.6 / 49.2 / 786.4 |
| ZipGEMM (dense) | 143.0 | 5.14 | 72.4 | 10.7 | 43.2 | 54.9 | 29.4 | 639.0 | 5.91 | 0.0 / 731.1 / 393.2 |

**Wanda 60 %, batch 8**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 82.9 | 0.00 | 62.1 | 18.6 | 25.0 | 33.2 | 24.5 | 197.7 | 4.00 | 24.6 / 49.2 / 786.4 |
| SpInfer | 93.9 | 0.02 | 79.5 | 8.0 | 41.1 | 48.8 | 31.6 | 341.0 | 7.44 | 0.0 / 489.9 / 393.2 |
| SpInfer-E | 74.2 | 0.00 | 64.3 | 10.1 | 42.5 | 48.2 | 25.6 | 359.4 | 6.61 | 0.0 / 452.2 / 393.2 |
| Flash-LLM | 163.8 | 4.88 | 85.0 | 5.1 | 9.5 | 18.9 | 30.7 | 459.2 | 12.54 | 0.0 / 476.9 / 491.5 |
| cuBLAS bf16 | 201.4 | 4.71 | 90.4 | 22.4 | 14.7 | 15.2 | 32.6 | 589.8 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 143.0 | 4.99 | 73.0 | 9.8 | 47.6 | 55.5 | 29.6 | 639.0 | 6.47 | 0.0 / 731.1 / 393.2 |

**Wanda 60 %, batch 16**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 83.8 | 0.00 | 59.6 | 10.3 | 39.3 | 38.7 | 23.8 | 197.7 | 5.99 | 24.6 / 98.3 / 1572.9 |
| SpInfer | 94.0 | 0.00 | 78.6 | 7.2 | 48.6 | 49.0 | 31.6 | 341.0 | 8.10 | 0.0 / 489.9 / 393.2 |
| SpInfer-E | 74.2 | 0.00 | 64.1 | 9.1 | 51.0 | 49.0 | 27.8 | 359.4 | 7.37 | 0.0 / 452.2 / 393.2 |
| Flash-LLM | 163.9 | 5.60 | 83.9 | 5.4 | 12.4 | 19.8 | 32.9 | 459.2 | 12.63 | 0.0 / 476.9 / 491.5 |
| cuBLAS bf16 | 201.5 | 5.20 | 89.1 | 31.5 | 27.5 | 16.1 | 34.8 | 786.4 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 143.1 | 4.90 | 72.6 | 9.0 | 51.7 | 55.5 | 31.3 | 639.0 | 6.92 | 0.0 / 731.1 / 393.2 |

**Wanda 60 %, batch 32**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 85.5 | 0.00 | 60.6 | 10.0 | 39.1 | 37.9 | 24.1 | 197.5 | 6.02 | 24.6 / 99.0 / 1179.6 |
| SpInfer | 94.1 | 0.18 | 77.7 | 6.3 | 58.7 | 52.9 | 40.6 | 341.0 | 9.16 | 0.0 / 489.9 / 786.4 |
| SpInfer-E | 74.4 | 0.02 | 60.3 | 7.0 | 62.0 | 49.6 | 35.2 | 341.0 | 8.77 | 0.0 / 443.0 / 786.4 |
| Flash-LLM | 164.5 | 5.02 | 83.2 | 5.2 | 15.5 | 19.9 | 32.6 | 443.0 | 12.87 | 0.0 / 463.1 / 589.8 |
| cuBLAS bf16 | 201.6 | 4.76 | 87.9 | 1.5 | 51.3 | 16.2 | 35.9 | 10.8 | 15.96 | 0.0 / 909.3 / 1597.4 |
| ZipGEMM (dense) | 143.2 | 5.46 | 73.5 | 7.9 | 58.1 | 55.4 | 37.3 | 639.0 | 7.71 | 0.0 / 731.1 / 786.4 |

**Wanda 60 %, batch 64**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 88.9 | 0.00 | 57.2 | 5.2 | 54.9 | 36.4 | 25.5 | 197.5 | 8.52 | 24.6 / 198.1 / 1182.6 |
| SpInfer | 94.4 | 0.03 | 65.5 | 4.9 | 69.9 | 51.9 | 49.8 | 331.8 | 10.70 | 0.0 / 694.2 / 1572.9 |
| SpInfer-E | 74.6 | 0.01 | 47.0 | 5.8 | 72.6 | 45.4 | 41.5 | 341.0 | 10.38 | 0.0 / 655.0 / 1572.9 |
| Flash-LLM | 164.3 | 7.54 | 85.1 | 5.5 | 38.7 | 26.2 | 33.4 | 455.4 | 13.59 | 0.0 / 635.9 / 1179.6 |
| cuBLAS bf16 | 201.9 | 4.74 | 87.4 | 4.4 | 46.5 | 13.7 | 31.6 | 31.0 | 15.97 | 0.0 / 549.1 / 801.8 |
| ZipGEMM (dense) | 143.5 | 5.18 | 65.7 | 6.5 | 66.7 | 58.4 | 44.0 | 639.0 | 8.94 | 0.0 / 927.7 / 1572.9 |


#### Instruction mix (share of executed warp instructions, by pipe; plus selected operation counts)

**Wanda 50 %, batch 1**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 67.0 | 7.9 | 0.6 | 9.3 | 0.82 / 2.14 | 30.7 |
| ZipGEMM (dense) | 109.2 | 12.5 | 0.4 | 1.0 | 7.50 / 0.06 | 31.9 |

**Wanda 50 %, batch 8**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 67.0 | 8.0 | 0.6 | 9.3 | 0.82 / 2.14 | 30.7 |
| SpInfer | 49.0 | 15.5 | 0.8 | 1.6 | 4.75 / 0.06 | 31.9 |
| SpInfer-E | 64.6 | 11.2 | 0.6 | 1.9 | 4.38 / 0.27 | 31.5 |
| Flash-LLM | 14.3 | 25.0 | 2.8 | 10.2 | 0.03 / 1.78 | 31.6 |
| cuBLAS bf16 | 11.3 | 42.3 | 6.9 | 0.6 | 3.16 / 0.82 | 32.0 |
| ZipGEMM (dense) | 107.2 | 12.8 | 0.4 | 1.0 | 7.52 / 0.05 | 31.9 |

**Wanda 50 %, batch 16**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 76.7 | 8.3 | 1.0 | 8.3 | 0.82 / 2.14 | 30.9 |
| SpInfer | 49.7 | 15.4 | 1.6 | 1.6 | 4.78 / 0.06 | 31.9 |
| SpInfer-E | 65.2 | 11.2 | 1.2 | 1.9 | 4.41 / 0.27 | 31.5 |
| Flash-LLM | 15.0 | 24.2 | 5.2 | 9.7 | 0.06 / 1.78 | 31.6 |
| cuBLAS bf16 | 11.3 | 42.3 | 6.9 | 0.6 | 3.16 / 0.82 | 32.0 |
| ZipGEMM (dense) | 107.8 | 12.7 | 0.7 | 1.0 | 7.55 / 0.05 | 31.9 |

**Wanda 50 %, batch 32**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 59.3 | 9.8 | 2.7 | 9.8 | 0.82 / 2.13 | 30.6 |
| SpInfer | 51.1 | 16.1 | 3.1 | 1.6 | 4.84 / 0.12 | 31.9 |
| SpInfer-E | 66.7 | 11.8 | 2.4 | 1.9 | 4.47 / 0.33 | 31.5 |
| Flash-LLM | 16.3 | 24.0 | 9.6 | 9.0 | 0.12 / 1.84 | 31.6 |
| cuBLAS bf16 | 18.7 | 19.4 | 16.8 | 1.6 | 0.05 / 0.10 | 32.0 |
| ZipGEMM (dense) | 109.3 | 13.0 | 1.4 | 1.0 | 7.59 / 0.10 | 31.9 |

**Wanda 50 %, batch 64**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 58.8 | 10.6 | 5.3 | 9.5 | 0.82 / 2.13 | 30.6 |
| SpInfer | 54.1 | 17.4 | 5.8 | 1.5 | 4.92 / 0.20 | 31.9 |
| SpInfer-E | 69.8 | 13.0 | 4.5 | 1.8 | 4.55 / 0.41 | 31.5 |
| Flash-LLM | 18.4 | 26.4 | 17.1 | 6.2 | 0.15 / 1.82 | 31.7 |
| cuBLAS bf16 | 12.2 | 15.2 | 25.8 | 0.8 | 0.06 / 0.12 | 32.0 |
| ZipGEMM (dense) | 113.0 | 13.8 | 2.8 | 1.0 | 7.69 / 0.20 | 31.9 |

**Wanda 60 %, batch 1**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 63.4 | 7.9 | 0.6 | 9.4 | 0.78 / 1.78 | 30.9 |
| ZipGEMM (dense) | 109.2 | 12.5 | 0.4 | 1.0 | 7.50 / 0.06 | 31.9 |

**Wanda 60 %, batch 8**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 63.4 | 7.9 | 0.6 | 9.4 | 0.78 / 1.78 | 30.9 |
| SpInfer | 48.5 | 15.3 | 0.8 | 1.5 | 4.75 / 0.06 | 31.8 |
| SpInfer-E | 62.2 | 11.4 | 0.6 | 1.9 | 4.32 / 0.26 | 31.4 |
| Flash-LLM | 12.5 | 25.2 | 3.2 | 9.6 | 0.03 / 1.44 | 31.6 |
| cuBLAS bf16 | 11.3 | 42.3 | 6.9 | 0.6 | 3.16 / 0.82 | 32.0 |
| ZipGEMM (dense) | 107.2 | 12.8 | 0.4 | 1.0 | 7.52 / 0.05 | 31.9 |

**Wanda 60 %, batch 16**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 73.2 | 8.2 | 1.1 | 8.4 | 0.78 / 1.78 | 31.1 |
| SpInfer | 49.2 | 15.2 | 1.6 | 1.5 | 4.78 / 0.06 | 31.8 |
| SpInfer-E | 63.0 | 11.4 | 1.2 | 2.0 | 4.36 / 0.26 | 31.4 |
| Flash-LLM | 13.2 | 24.3 | 6.0 | 9.1 | 0.06 / 1.44 | 31.6 |
| cuBLAS bf16 | 11.3 | 42.3 | 6.9 | 0.6 | 3.16 / 0.82 | 32.0 |
| ZipGEMM (dense) | 107.8 | 12.7 | 0.7 | 1.0 | 7.55 / 0.05 | 31.9 |

**Wanda 60 %, batch 32**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 55.3 | 9.8 | 2.8 | 10.1 | 0.79 / 1.77 | 30.8 |
| SpInfer | 50.5 | 16.0 | 3.1 | 1.5 | 4.84 / 0.12 | 31.8 |
| SpInfer-E | 63.5 | 12.0 | 2.5 | 1.9 | 4.40 / 0.29 | 31.4 |
| Flash-LLM | 13.8 | 23.6 | 11.4 | 8.5 | 0.07 / 1.42 | 31.6 |
| cuBLAS bf16 | 18.7 | 19.4 | 16.8 | 1.6 | 0.05 / 0.10 | 32.0 |
| ZipGEMM (dense) | 109.3 | 13.0 | 1.4 | 1.0 | 7.59 / 0.10 | 31.9 |

**Wanda 60 %, batch 64**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54.5 | 10.8 | 5.8 | 9.9 | 0.79 / 1.77 | 30.8 |
| SpInfer | 53.6 | 17.3 | 5.9 | 1.4 | 4.92 / 0.20 | 31.9 |
| SpInfer-E | 67.4 | 13.3 | 4.7 | 1.8 | 4.52 / 0.42 | 31.4 |
| Flash-LLM | 18.1 | 26.6 | 17.4 | 5.6 | 0.25 / 1.63 | 31.7 |
| cuBLAS bf16 | 12.2 | 15.2 | 25.8 | 0.8 | 0.06 / 0.12 | 32.0 |
| ZipGEMM (dense) | 113.0 | 13.8 | 2.8 | 1.0 | 7.69 / 0.20 | 31.9 |


#### Warp-stall breakdown (share of sampled warp states, all reasons ≥ 1 %)

**Wanda 50 %, batch 1**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 30%, wait 22%, selected 13%, short_scoreboard 12%, not_selected 7%, branch_resolving 5%, no_instructions 4%, long_scoreboard 4%, math_pipe_throttle 3% |
| ZipGEMM (dense) | long_scoreboard 29%, selected 17%, not_selected 14%, wait 14%, math_pipe_throttle 12%, barrier 5%, short_scoreboard 4%, mio_throttle 2%, dispatch_stall 1% |

**Wanda 50 %, batch 8**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 31%, wait 22%, selected 12%, short_scoreboard 12%, not_selected 7%, no_instructions 5%, branch_resolving 4%, math_pipe_throttle 4%, long_scoreboard 3% |
| SpInfer | long_scoreboard 56%, selected 10%, wait 9%, barrier 6%, short_scoreboard 6%, mio_throttle 5%, not_selected 4%, math_pipe_throttle 2% |
| SpInfer-E | long_scoreboard 34%, selected 16%, wait 13%, not_selected 8%, barrier 8%, short_scoreboard 7%, mio_throttle 5%, math_pipe_throttle 5%, no_instructions 1%, dispatch_stall 1% |
| Flash-LLM | long_scoreboard 39%, mio_throttle 32%, wait 12%, selected 7%, short_scoreboard 4%, barrier 3%, branch_resolving 2%, no_instructions 1% |
| cuBLAS bf16 | long_scoreboard 84%, wait 7%, selected 5%, mio_throttle 2%, short_scoreboard 1% |
| ZipGEMM (dense) | long_scoreboard 27%, selected 18%, not_selected 16%, wait 14%, math_pipe_throttle 12%, barrier 6%, short_scoreboard 3%, mio_throttle 2%, dispatch_stall 1%, no_instructions 1% |

**Wanda 50 %, batch 16**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 26%, barrier 21%, short_scoreboard 16%, selected 13%, not_selected 8%, math_pipe_throttle 4%, branch_resolving 4%, no_instructions 4%, long_scoreboard 3%, dispatch_stall 1% |
| SpInfer | long_scoreboard 56%, selected 11%, wait 9%, barrier 6%, mio_throttle 5%, short_scoreboard 5%, not_selected 4%, math_pipe_throttle 2% |
| SpInfer-E | long_scoreboard 29%, selected 16%, wait 14%, not_selected 10%, short_scoreboard 9%, barrier 8%, math_pipe_throttle 6%, mio_throttle 5%, dispatch_stall 2%, no_instructions 1% |
| Flash-LLM | long_scoreboard 35%, mio_throttle 32%, wait 14%, selected 7%, barrier 5%, branch_resolving 2%, math_pipe_throttle 2%, short_scoreboard 1%, no_instructions 1% |
| cuBLAS bf16 | long_scoreboard 84%, wait 7%, selected 5%, mio_throttle 2%, short_scoreboard 2% |
| ZipGEMM (dense) | long_scoreboard 26%, selected 18%, not_selected 15%, wait 14%, math_pipe_throttle 12%, short_scoreboard 5%, barrier 4%, mio_throttle 2%, dispatch_stall 2% |

**Wanda 50 %, batch 32**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 28%, barrier 22%, short_scoreboard 13%, selected 13%, branch_resolving 6%, no_instructions 5%, not_selected 5%, long_scoreboard 4%, math_pipe_throttle 3% |
| SpInfer | long_scoreboard 49%, selected 11%, wait 11%, short_scoreboard 6%, mio_throttle 6%, barrier 6%, not_selected 5%, math_pipe_throttle 3%, dispatch_stall 1% |
| SpInfer-E | long_scoreboard 26%, wait 16%, selected 15%, not_selected 10%, barrier 8%, short_scoreboard 8%, math_pipe_throttle 7%, mio_throttle 6%, dispatch_stall 2% |
| Flash-LLM | mio_throttle 32%, long_scoreboard 30%, wait 18%, selected 7%, barrier 4%, math_pipe_throttle 3%, branch_resolving 2%, short_scoreboard 1% |
| cuBLAS bf16 | long_scoreboard 43%, barrier 24%, wait 10%, mio_throttle 8%, short_scoreboard 7%, selected 5%, lg_throttle 1%, math_pipe_throttle 1% |
| ZipGEMM (dense) | long_scoreboard 22%, selected 21%, wait 19%, not_selected 12%, math_pipe_throttle 11%, short_scoreboard 6%, barrier 3%, dispatch_stall 3%, mio_throttle 2%, no_instructions 1% |

**Wanda 50 %, batch 64**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 29%, wait 26%, selected 12%, short_scoreboard 12%, branch_resolving 5%, math_pipe_throttle 5%, long_scoreboard 4%, not_selected 3%, no_instructions 3% |
| SpInfer | long_scoreboard 31%, wait 18%, selected 14%, mio_throttle 8%, short_scoreboard 8%, math_pipe_throttle 7%, barrier 6%, not_selected 5%, dispatch_stall 2% |
| SpInfer-E | long_scoreboard 21%, wait 21%, selected 17%, math_pipe_throttle 8%, short_scoreboard 8%, barrier 7%, not_selected 7%, mio_throttle 6%, dispatch_stall 3%, no_instructions 1% |
| Flash-LLM | long_scoreboard 56%, wait 14%, mio_throttle 12%, barrier 5%, selected 5%, math_pipe_throttle 4%, short_scoreboard 3% |
| cuBLAS bf16 | long_scoreboard 49%, wait 18%, barrier 13%, selected 5%, lg_throttle 5%, mio_throttle 4%, short_scoreboard 3%, membar 2% |
| ZipGEMM (dense) | selected 21%, wait 20%, long_scoreboard 17%, not_selected 12%, math_pipe_throttle 12%, short_scoreboard 6%, dispatch_stall 3%, mio_throttle 3%, barrier 3% |

**Wanda 60 %, batch 1**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 30%, wait 22%, short_scoreboard 14%, selected 13%, not_selected 7%, no_instructions 4%, math_pipe_throttle 4%, branch_resolving 4%, long_scoreboard 3% |
| ZipGEMM (dense) | long_scoreboard 29%, selected 17%, not_selected 14%, wait 14%, math_pipe_throttle 12%, barrier 5%, short_scoreboard 4%, mio_throttle 2%, dispatch_stall 1% |

**Wanda 60 %, batch 8**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | barrier 28%, wait 22%, short_scoreboard 14%, selected 12%, not_selected 7%, no_instructions 4%, branch_resolving 4%, math_pipe_throttle 4%, long_scoreboard 3% |
| SpInfer | long_scoreboard 46%, selected 13%, wait 11%, mio_throttle 8%, short_scoreboard 6%, not_selected 6%, barrier 6%, math_pipe_throttle 2%, dispatch_stall 1% |
| SpInfer-E | long_scoreboard 32%, selected 16%, wait 14%, not_selected 10%, barrier 8%, short_scoreboard 7%, mio_throttle 6%, math_pipe_throttle 4%, dispatch_stall 2%, no_instructions 1% |
| Flash-LLM | long_scoreboard 38%, short_scoreboard 20%, wait 12%, barrier 12%, mio_throttle 7%, selected 6%, branch_resolving 2%, no_instructions 1% |
| cuBLAS bf16 | long_scoreboard 85%, wait 7%, selected 5%, mio_throttle 2%, short_scoreboard 1% |
| ZipGEMM (dense) | long_scoreboard 27%, selected 18%, not_selected 16%, wait 14%, math_pipe_throttle 12%, barrier 6%, short_scoreboard 3%, mio_throttle 2%, dispatch_stall 1%, no_instructions 1% |

**Wanda 60 %, batch 16**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 27%, short_scoreboard 17%, barrier 17%, selected 14%, not_selected 8%, math_pipe_throttle 5%, no_instructions 4%, branch_resolving 4%, long_scoreboard 3% |
| SpInfer | long_scoreboard 47%, selected 11%, wait 10%, mio_throttle 8%, barrier 7%, short_scoreboard 6%, not_selected 6%, math_pipe_throttle 2%, dispatch_stall 1% |
| SpInfer-E | long_scoreboard 26%, selected 15%, wait 15%, not_selected 11%, barrier 9%, short_scoreboard 8%, math_pipe_throttle 6%, mio_throttle 5%, dispatch_stall 2%, no_instructions 1% |
| Flash-LLM | long_scoreboard 32%, mio_throttle 17%, wait 16%, barrier 14%, short_scoreboard 8%, selected 7%, branch_resolving 2%, math_pipe_throttle 2%, no_instructions 1% |
| cuBLAS bf16 | long_scoreboard 84%, wait 7%, selected 4%, mio_throttle 2%, short_scoreboard 1% |
| ZipGEMM (dense) | long_scoreboard 26%, selected 18%, not_selected 15%, wait 14%, math_pipe_throttle 12%, short_scoreboard 5%, barrier 4%, mio_throttle 2%, dispatch_stall 2% |

**Wanda 60 %, batch 32**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 27%, barrier 18%, short_scoreboard 14%, selected 13%, branch_resolving 7%, no_instructions 5%, long_scoreboard 5%, not_selected 5%, math_pipe_throttle 4% |
| SpInfer | long_scoreboard 37%, selected 13%, wait 12%, mio_throttle 9%, barrier 7%, short_scoreboard 7%, not_selected 6%, math_pipe_throttle 4%, dispatch_stall 2% |
| SpInfer-E | long_scoreboard 22%, wait 16%, selected 16%, not_selected 11%, short_scoreboard 9%, barrier 8%, math_pipe_throttle 8%, mio_throttle 6%, dispatch_stall 2%, no_instructions 1% |
| Flash-LLM | long_scoreboard 24%, mio_throttle 22%, wait 20%, barrier 11%, selected 8%, short_scoreboard 6%, math_pipe_throttle 4%, branch_resolving 2%, no_instructions 1% |
| cuBLAS bf16 | long_scoreboard 45%, barrier 22%, wait 10%, mio_throttle 8%, short_scoreboard 6%, selected 4%, lg_throttle 2%, math_pipe_throttle 1%, membar 1% |
| ZipGEMM (dense) | long_scoreboard 22%, selected 21%, wait 19%, not_selected 12%, math_pipe_throttle 11%, short_scoreboard 6%, barrier 3%, dispatch_stall 3%, mio_throttle 2%, no_instructions 1% |

**Wanda 60 %, batch 64**

| Library | stall reasons |
|---|---|
| ours (DELTA4-E) | wait 28%, barrier 24%, short_scoreboard 12%, selected 12%, branch_resolving 6%, math_pipe_throttle 6%, long_scoreboard 4%, not_selected 3%, no_instructions 3% |
| SpInfer | long_scoreboard 24%, wait 19%, selected 15%, mio_throttle 10%, short_scoreboard 8%, math_pipe_throttle 8%, barrier 6%, not_selected 6%, dispatch_stall 2%, no_instructions 1% |
| SpInfer-E | wait 21%, long_scoreboard 20%, selected 16%, short_scoreboard 9%, math_pipe_throttle 8%, barrier 7%, mio_throttle 7%, not_selected 6%, dispatch_stall 2%, no_instructions 1% |
| Flash-LLM | long_scoreboard 51%, wait 14%, mio_throttle 13%, barrier 7%, math_pipe_throttle 5%, selected 5%, short_scoreboard 3% |
| cuBLAS bf16 | long_scoreboard 50%, wait 18%, barrier 13%, selected 5%, lg_throttle 4%, mio_throttle 4%, short_scoreboard 3%, membar 2% |
| ZipGEMM (dense) | selected 21%, wait 20%, long_scoreboard 17%, not_selected 12%, math_pipe_throttle 12%, short_scoreboard 6%, dispatch_stall 3%, mio_throttle 3%, barrier 3% |


#### Occupancy limiters (max blocks per SM allowed by each resource; the minimum is the limit)

**Wanda 50 %, batch 1**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 52 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.3 |
| ZipGEMM (dense) | 128 | 128 | 1536 | 4 | 6 | 12 | 24 | 2.0 | 14.9 |

**Wanda 50 %, batch 8**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 52 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.3 |
| SpInfer | 111 | 128 | 1920 | 4 | 10 | 12 | 24 | 2.5 | 14.6 |
| SpInfer-E | 112 | 128 | 1920 | 4 | 7 | 12 | 24 | 2.5 | 14.4 |
| Flash-LLM | 208 | 128 | 480 | 2 | 1 | 12 | 24 | 2.5 | 4.0 |
| cuBLAS bf16 | 124 | 32 | 1536 | 16 | 5 | 48 | 24 | 1.6 | 4.5 |
| ZipGEMM (dense) | 128 | 128 | 1536 | 4 | 6 | 12 | 24 | 2.0 | 14.9 |

**Wanda 50 %, batch 16**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.4 |
| SpInfer | 115 | 128 | 1920 | 4 | 10 | 12 | 24 | 2.5 | 14.5 |
| SpInfer-E | 115 | 128 | 1920 | 4 | 7 | 12 | 24 | 2.5 | 14.4 |
| Flash-LLM | 214 | 128 | 480 | 2 | 1 | 12 | 24 | 2.5 | 4.0 |
| cuBLAS bf16 | 124 | 32 | 1536 | 16 | 5 | 48 | 24 | 1.6 | 4.5 |
| ZipGEMM (dense) | 128 | 128 | 1536 | 4 | 6 | 12 | 24 | 2.0 | 14.9 |

**Wanda 50 %, batch 32**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 151 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.8 |
| SpInfer | 124 | 128 | 1920 | 4 | 7 | 12 | 24 | 2.5 | 14.6 |
| SpInfer-E | 123 | 128 | 1920 | 4 | 5 | 12 | 24 | 2.5 | 14.3 |
| Flash-LLM | 233 | 128 | 480 | 2 | 1 | 12 | 24 | 2.5 | 4.0 |
| cuBLAS bf16 | 88 | 128 | 1536 | 5 | 2 | 12 | 24 | 4.1 | 7.6 |
| ZipGEMM (dense) | 130 | 128 | 1536 | 3 | 4 | 12 | 24 | 2.7 | 11.0 |

**Wanda 50 %, batch 64**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 150 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.9 |
| SpInfer | 140 | 128 | 1536 | 3 | 4 | 12 | 24 | 2.7 | 11.2 |
| SpInfer-E | 140 | 128 | 1536 | 3 | 3 | 12 | 24 | 2.7 | 11.0 |
| Flash-LLM | 225 | 128 | 576 | 2 | 2 | 12 | 24 | 1.5 | 7.3 |
| cuBLAS bf16 | 230 | 128 | 480 | 2 | 1 | 12 | 24 | 2.5 | 3.9 |
| ZipGEMM (dense) | 168 | 128 | 1536 | 3 | 3 | 12 | 24 | 2.7 | 11.1 |

**Wanda 60 %, batch 1**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.4 |
| ZipGEMM (dense) | 128 | 128 | 1536 | 4 | 6 | 12 | 24 | 2.0 | 14.9 |

**Wanda 60 %, batch 8**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.4 |
| SpInfer | 111 | 128 | 1920 | 4 | 10 | 12 | 24 | 2.5 | 14.4 |
| SpInfer-E | 112 | 128 | 2688 | 4 | 7 | 12 | 24 | 3.6 | 15.3 |
| Flash-LLM | 208 | 128 | 480 | 2 | 1 | 12 | 24 | 2.5 | 4.0 |
| cuBLAS bf16 | 124 | 32 | 1536 | 16 | 5 | 48 | 24 | 1.6 | 4.5 |
| ZipGEMM (dense) | 128 | 128 | 1536 | 4 | 6 | 12 | 24 | 2.0 | 14.9 |

**Wanda 60 %, batch 16**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 54 | 256 | 376 | 4 | 2 | 6 | 24 | 1.0 | 15.4 |
| SpInfer | 115 | 128 | 1920 | 4 | 10 | 12 | 24 | 2.5 | 14.3 |
| SpInfer-E | 115 | 128 | 2688 | 4 | 7 | 12 | 24 | 3.6 | 15.4 |
| Flash-LLM | 214 | 128 | 480 | 2 | 1 | 12 | 24 | 2.5 | 4.0 |
| cuBLAS bf16 | 124 | 32 | 1536 | 16 | 5 | 48 | 24 | 1.6 | 4.7 |
| ZipGEMM (dense) | 128 | 128 | 1536 | 4 | 6 | 12 | 24 | 2.0 | 14.9 |

**Wanda 60 %, batch 32**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 151 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.8 |
| SpInfer | 124 | 128 | 1920 | 4 | 7 | 12 | 24 | 2.5 | 14.4 |
| SpInfer-E | 123 | 128 | 1920 | 4 | 5 | 12 | 24 | 2.5 | 14.2 |
| Flash-LLM | 233 | 128 | 288 | 2 | 1 | 12 | 24 | 1.5 | 4.0 |
| cuBLAS bf16 | 88 | 128 | 1536 | 5 | 2 | 12 | 24 | 4.1 | 7.7 |
| ZipGEMM (dense) | 130 | 128 | 1536 | 3 | 4 | 12 | 24 | 2.7 | 11.0 |

**Wanda 60 %, batch 64**

| Library | regs/thr | block | grid | by registers | by shared mem | by warps | by barriers | waves / SM | active warps / cycle |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 150 | 384 | 188 | 1 | 1 | 4 | 1 | 1.0 | 11.8 |
| SpInfer | 140 | 128 | 1536 | 3 | 4 | 12 | 24 | 2.7 | 11.0 |
| SpInfer-E | 140 | 128 | 1920 | 3 | 3 | 12 | 24 | 3.4 | 10.9 |
| Flash-LLM | 225 | 128 | 960 | 2 | 2 | 12 | 24 | 2.5 | 7.4 |
| cuBLAS bf16 | 230 | 128 | 480 | 2 | 1 | 12 | 24 | 2.5 | 3.9 |
| ZipGEMM (dense) | 168 | 128 | 1536 | 3 | 3 | 12 | 24 | 2.7 | 11.1 |


#### Roofline position (dense-equivalent work 2·M·K·N; all six multiply full dense tiles on tensor cores)

**Wanda 50 %, batch 1**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 88.6 | 102.3 | 1.97 | 2.27 | 1.154 |
| ZipGEMM (dense) | 123.8 | 148.1 | 1.36 | 1.63 | 1.197 |

**Wanda 50 %, batch 8**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 88.9 | 103.1 | 15.63 | 18.12 | 1.160 |
| SpInfer | 86.7 | 114.9 | 14.02 | 18.58 | 1.325 |
| SpInfer-E | 79.7 | 89.2 | 18.05 | 20.21 | 1.120 |
| Flash-LLM | 146.8 | 209.8 | 7.68 | 10.97 | 1.429 |
| cuBLAS bf16 | 141.2 | 206.2 | 7.81 | 11.41 | 1.460 |
| ZipGEMM (dense) | 122.8 | 148.0 | 10.88 | 13.12 | 1.206 |

**Wanda 50 %, batch 16**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 93.9 | 103.9 | 31.01 | 34.32 | 1.107 |
| SpInfer | 88.3 | 115.7 | 27.84 | 36.49 | 1.311 |
| SpInfer-E | 80.3 | 89.3 | 36.07 | 40.10 | 1.112 |
| Flash-LLM | 146.6 | 210.5 | 15.30 | 21.97 | 1.436 |
| cuBLAS bf16 | 140.8 | 206.3 | 15.62 | 22.88 | 1.465 |
| ZipGEMM (dense) | 123.6 | 148.0 | 21.77 | 26.07 | 1.197 |

**Wanda 50 %, batch 32**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 98.3 | 107.1 | 60.18 | 65.54 | 1.089 |
| SpInfer | 88.6 | 115.9 | 55.57 | 72.71 | 1.308 |
| SpInfer-E | 83.0 | 89.6 | 71.93 | 77.64 | 1.079 |
| Flash-LLM | 147.9 | 211.2 | 30.51 | 43.55 | 1.428 |
| cuBLAS bf16 | 143.5 | 206.4 | 31.21 | 44.91 | 1.439 |
| ZipGEMM (dense) | 122.1 | 148.7 | 43.33 | 52.77 | 1.218 |

**Wanda 50 %, batch 64**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 104.4 | 110.3 | 116.87 | 123.40 | 1.056 |
| SpInfer | 97.4 | 117.3 | 109.81 | 132.23 | 1.204 |
| SpInfer-E | 102.6 | 89.8 | 143.48 | 125.59 | 0.875 |
| Flash-LLM | 149.0 | 213.0 | 60.49 | 86.46 | 1.429 |
| cuBLAS bf16 | 145.4 | 206.6 | 62.36 | 88.63 | 1.421 |
| ZipGEMM (dense) | 136.9 | 148.7 | 86.66 | 94.12 | 1.086 |

**Wanda 60 %, batch 1**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 82.7 | 82.2 | 2.45 | 2.44 | 0.994 |
| ZipGEMM (dense) | 123.8 | 148.1 | 1.36 | 1.63 | 1.197 |

**Wanda 60 %, batch 8**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 83.7 | 82.9 | 19.42 | 19.25 | 0.991 |
| SpInfer | 74.0 | 93.9 | 17.15 | 21.77 | 1.269 |
| SpInfer-E | 72.3 | 74.2 | 21.72 | 22.27 | 1.025 |
| Flash-LLM | 120.8 | 168.7 | 9.55 | 13.34 | 1.397 |
| cuBLAS bf16 | 139.6 | 206.1 | 7.81 | 11.54 | 1.476 |
| ZipGEMM (dense) | 122.8 | 148.0 | 10.88 | 13.12 | 1.206 |

**Wanda 60 %, batch 16**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 88.1 | 83.8 | 38.45 | 36.56 | 0.951 |
| SpInfer | 74.9 | 94.0 | 34.28 | 43.00 | 1.254 |
| SpInfer-E | 72.6 | 74.2 | 43.40 | 44.38 | 1.023 |
| Flash-LLM | 122.4 | 169.5 | 19.00 | 26.32 | 1.385 |
| cuBLAS bf16 | 141.7 | 206.7 | 15.58 | 22.73 | 1.458 |
| ZipGEMM (dense) | 123.6 | 148.0 | 21.77 | 26.07 | 1.197 |

**Wanda 60 %, batch 32**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 88.4 | 85.5 | 75.33 | 72.87 | 0.967 |
| SpInfer | 75.9 | 94.3 | 68.34 | 84.88 | 1.242 |
| SpInfer-E | 77.3 | 74.4 | 86.62 | 83.30 | 0.962 |
| Flash-LLM | 123.9 | 169.5 | 38.01 | 52.00 | 1.368 |
| cuBLAS bf16 | 143.7 | 206.4 | 31.22 | 44.82 | 1.436 |
| ZipGEMM (dense) | 122.1 | 148.7 | 43.33 | 52.77 | 1.218 |

**Wanda 60 %, batch 64**

| Library | time µs | DRAM bytes MB | arith. intensity FLOP/B | achieved TFLOP/s | achieved TB/s |
|---|---|---|---|---|---|
| ours (DELTA4-E) | 97.4 | 88.9 | 144.94 | 132.23 | 0.912 |
| SpInfer | 90.3 | 94.4 | 136.52 | 142.73 | 1.046 |
| SpInfer-E | 99.5 | 74.6 | 172.66 | 129.47 | 0.750 |
| Flash-LLM | 121.0 | 171.8 | 74.99 | 106.49 | 1.420 |
| cuBLAS bf16 | 144.7 | 206.7 | 62.35 | 89.02 | 1.428 |
| ZipGEMM (dense) | 136.9 | 148.7 | 86.66 | 94.12 | 1.086 |


### A.4 down 4096×12288


#### Memory hierarchy

**Wanda 50 %, batch 1**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 51.1 | 0.00 | 67.7 | 63.1 | 4.9 | 33.6 | 26.6 | 99.1 | 1.34 | 12.3 / 24.6 / 393.2 |
| cuBLAS bf16 | 100.7 | 0.01 | 89.2 | 1.7 | 4.7 | 16.5 | 35.0 | 221.2 | 15.11 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 71.5 | 0.00 | 52.5 | 10.2 | 43.1 | 38.1 | 20.8 | 303.1 | 6.09 | 0.0 / 359.4 / 196.6 |

**Wanda 50 %, batch 8**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 51.4 | 0.00 | 67.2 | 18.1 | 22.3 | 33.2 | 26.4 | 99.1 | 3.99 | 12.3 / 24.6 / 393.2 |
| SpInfer | 57.2 | 0.00 | 72.6 | 6.2 | 39.7 | 35.8 | 28.6 | 158.2 | 8.42 | 0.0 / 257.2 / 196.6 |
| SpInfer-E | 44.8 | 0.00 | 53.4 | 7.5 | 41.2 | 32.2 | 21.0 | 158.2 | 7.59 | 0.0 / 232.6 / 196.6 |
| cuBLAS bf16 | 100.9 | 0.06 | 88.9 | 0.0 | 20.0 | 26.3 | 35.0 | 245.8 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 71.7 | 0.00 | 51.3 | 9.2 | 47.4 | 37.1 | 20.2 | 303.1 | 6.65 | 0.0 / 359.4 / 196.6 |

**Wanda 50 %, batch 16**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 51.7 | 0.00 | 64.4 | 10.0 | 35.6 | 37.9 | 25.4 | 99.1 | 5.98 | 12.3 / 49.2 / 786.4 |
| SpInfer | 57.4 | 0.00 | 72.5 | 5.6 | 46.4 | 36.1 | 28.7 | 158.2 | 8.99 | 0.0 / 257.2 / 196.6 |
| SpInfer-E | 45.0 | 0.00 | 53.6 | 6.5 | 49.0 | 32.5 | 21.1 | 158.2 | 8.28 | 0.0 / 232.6 / 196.6 |
| cuBLAS bf16 | 101.1 | 0.12 | 88.8 | 0.0 | 33.0 | 26.2 | 35.0 | 294.9 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 71.9 | 0.00 | 52.7 | 8.3 | 51.6 | 36.2 | 21.7 | 303.1 | 7.11 | 0.0 / 359.4 / 196.6 |

**Wanda 50 %, batch 32**

| Library | DRAM read MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 52.4 | 61.7 | 9.8 | 35.7 | 36.5 | 24.3 | 98.9 | 6.04 | 12.3 / 49.9 / 589.8 |
| SpInfer | 57.8 | 70.7 | 4.7 | 55.8 | 37.4 | 32.7 | 158.2 | 9.92 | 0.0 / 257.2 / 393.2 |
| SpInfer-E | 45.4 | 53.0 | 5.4 | 59.4 | 34.3 | 26.8 | 158.2 | 9.36 | 0.0 / 232.6 / 393.2 |
| cuBLAS bf16 | 101.5 | 84.9 | 0.0 | 19.4 | 12.3 | 33.4 | 0.0 | 16.00 | 0.0 / 345.6 / 598.3 |
| ZipGEMM (dense) | 72.3 | 51.4 | 6.9 | 58.2 | 36.5 | 24.7 | 303.1 | 7.91 | 0.0 / 359.4 / 393.2 |

**Wanda 50 %, batch 64**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 53.7 | 0.00 | 61.5 | 5.1 | 51.3 | 34.2 | 25.0 | 98.9 | 8.54 | 12.3 / 99.8 / 592.8 |
| SpInfer | 58.6 | 0.00 | 66.8 | 3.8 | 66.9 | 40.8 | 42.6 | 158.2 | 11.18 | 0.0 / 359.1 / 786.4 |
| SpInfer-E | 46.2 | 0.00 | 48.6 | 4.2 | 70.5 | 36.4 | 35.2 | 158.2 | 10.82 | 0.0 / 334.5 / 786.4 |
| cuBLAS bf16 | 102.3 | 0.08 | 75.4 | 0.0 | 31.9 | 13.0 | 29.7 | 0.0 | 16.00 | 0.0 / 322.6 / 594.4 |
| ZipGEMM (dense) | 73.1 | 0.00 | 49.4 | 5.4 | 66.9 | 37.6 | 30.6 | 303.1 | 9.14 | 0.0 / 457.7 / 786.4 |

**Wanda 60 %, batch 1**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 41.1 | 0.00 | 73.9 | 61.7 | 6.1 | 38.0 | 29.3 | 98.9 | 1.35 | 12.3 / 24.6 / 393.2 |
| cuBLAS bf16 | 100.7 | 0.02 | 89.0 | 1.5 | 4.7 | 16.5 | 34.9 | 221.2 | 15.11 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 71.5 | 0.00 | 52.5 | 10.2 | 43.1 | 38.1 | 20.8 | 303.1 | 6.09 | 0.0 / 359.4 / 196.6 |

**Wanda 60 %, batch 8**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 41.4 | 0.00 | 70.6 | 17.2 | 27.3 | 37.7 | 28.0 | 98.9 | 4.00 | 12.3 / 24.6 / 393.2 |
| SpInfer | 47.1 | 0.00 | 65.2 | 7.2 | 41.4 | 38.1 | 25.7 | 158.2 | 7.74 | 0.0 / 238.4 / 196.6 |
| SpInfer-E | 37.2 | 0.00 | 47.2 | 8.5 | 42.8 | 32.9 | 18.6 | 158.2 | 7.04 | 0.0 / 216.4 / 196.6 |
| cuBLAS bf16 | 100.9 | 0.11 | 89.1 | 0.0 | 20.0 | 26.2 | 35.0 | 245.8 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 71.7 | 0.00 | 51.3 | 9.2 | 47.4 | 37.1 | 20.2 | 303.1 | 6.65 | 0.0 / 359.4 / 196.6 |

**Wanda 60 %, batch 16**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 41.7 | 0.00 | 56.0 | 10.0 | 40.8 | 36.2 | 22.1 | 99.1 | 5.98 | 12.3 / 49.2 / 786.4 |
| SpInfer | 47.3 | 0.00 | 61.5 | 6.3 | 48.9 | 36.2 | 24.3 | 158.2 | 8.41 | 0.0 / 238.4 / 196.6 |
| SpInfer-E | 37.4 | 0.00 | 47.7 | 7.3 | 51.5 | 33.4 | 19.8 | 158.2 | 7.82 | 0.0 / 216.4 / 196.6 |
| cuBLAS bf16 | 101.1 | 0.10 | 88.5 | 0.0 | 33.0 | 26.0 | 34.9 | 294.9 | 16.00 | 0.0 / 0.0 / 0.0 |
| ZipGEMM (dense) | 71.9 | 0.00 | 52.7 | 8.3 | 51.6 | 36.2 | 21.7 | 303.1 | 7.11 | 0.0 / 359.4 / 196.6 |

**Wanda 60 %, batch 32**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 42.4 | 0.00 | 52.8 | 9.8 | 40.7 | 34.4 | 20.8 | 98.9 | 6.04 | 12.3 / 49.9 / 589.8 |
| SpInfer | 47.7 | 0.00 | 62.2 | 5.2 | 58.9 | 39.0 | 31.1 | 158.2 | 9.46 | 0.0 / 238.4 / 393.2 |
| SpInfer-E | 37.8 | 0.00 | 46.9 | 5.8 | 62.3 | 35.0 | 25.7 | 158.2 | 9.03 | 0.0 / 216.4 / 393.2 |
| cuBLAS bf16 | 101.5 | 0.19 | 85.8 | 0.0 | 19.4 | 11.8 | 33.7 | 0.0 | 16.00 | 0.0 / 345.6 / 598.3 |
| ZipGEMM (dense) | 72.3 | 0.00 | 51.4 | 6.9 | 58.2 | 36.5 | 24.7 | 303.1 | 7.91 | 0.0 / 359.4 / 393.2 |

**Wanda 60 %, batch 64**

| Library | DRAM read MB | DRAM write MB | DRAM % peak | L1 hit % | L2 hit % | L1 thr. % | L2 thr. % | global ld instr. K | sectors / request | TMA / cp.async / ldmatrix instr. K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 43.7 | 0.00 | 52.6 | 5.1 | 56.4 | 33.7 | 23.9 | 98.9 | 8.54 | 12.3 / 99.8 / 592.8 |
| SpInfer | 48.5 | 0.00 | 57.0 | 4.1 | 69.9 | 41.3 | 40.4 | 158.2 | 10.88 | 0.0 / 340.3 / 786.4 |
| SpInfer-E | 38.6 | 0.00 | 42.6 | 4.4 | 73.3 | 36.9 | 34.4 | 158.2 | 10.62 | 0.0 / 318.3 / 786.4 |
| cuBLAS bf16 | 102.3 | 0.08 | 76.1 | 0.0 | 31.9 | 13.2 | 30.0 | 0.0 | 16.00 | 0.0 / 322.6 / 594.4 |
| ZipGEMM (dense) | 73.1 | 0.00 | 49.4 | 5.4 | 66.9 | 37.6 | 30.6 | 303.1 | 9.14 | 0.0 / 457.7 / 786.4 |


#### Instruction mix (share of executed warp instructions, by pipe; plus selected operation counts)

**Wanda 50 %, batch 1**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 33.7 | 8.0 | 0.6 | 9.4 | 0.41 / 1.08 | 30.7 |
| cuBLAS bf16 | 6.4 | 38.9 | 6.1 | 0.9 | 1.60 / 0.44 | 32.0 |
| ZipGEMM (dense) | 53.9 | 12.5 | 0.4 | 1.0 | 3.75 / 0.01 | 31.9 |

**Wanda 50 %, batch 8**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 33.7 | 8.0 | 0.6 | 9.5 | 0.41 / 1.08 | 30.7 |
| SpInfer | 24.0 | 15.5 | 0.8 | 1.6 | 2.37 / 0.01 | 31.9 |
| SpInfer-E | 31.8 | 11.2 | 0.6 | 1.9 | 2.18 / 0.12 | 31.5 |
| cuBLAS bf16 | 6.5 | 61.1 | 12.1 | 1.1 | 3.15 / 0.40 | 32.0 |
| ZipGEMM (dense) | 53.0 | 12.8 | 0.4 | 1.0 | 3.76 / 0.01 | 31.9 |

**Wanda 50 %, batch 16**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 38.7 | 8.3 | 1.0 | 8.4 | 0.41 / 1.08 | 30.9 |
| SpInfer | 24.3 | 15.4 | 1.6 | 1.6 | 2.37 / 0.01 | 31.9 |
| SpInfer-E | 32.0 | 11.1 | 1.2 | 1.9 | 2.19 / 0.12 | 31.5 |
| cuBLAS bf16 | 6.5 | 61.1 | 12.1 | 1.1 | 3.15 / 0.40 | 32.0 |
| ZipGEMM (dense) | 53.3 | 12.7 | 0.7 | 1.0 | 3.76 / 0.01 | 31.9 |

**Wanda 50 %, batch 32**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 29.9 | 9.7 | 2.6 | 9.8 | 0.41 / 1.07 | 30.6 |
| SpInfer | 24.8 | 16.0 | 3.2 | 1.5 | 2.39 / 0.03 | 31.9 |
| SpInfer-E | 32.6 | 11.6 | 2.4 | 1.9 | 2.20 / 0.13 | 31.5 |
| cuBLAS bf16 | 6.3 | 20.6 | 25.1 | 0.8 | 0.02 / 0.05 | 32.0 |
| ZipGEMM (dense) | 53.9 | 13.0 | 1.5 | 1.0 | 3.77 / 0.02 | 31.9 |

**Wanda 50 %, batch 64**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 29.8 | 10.5 | 5.3 | 9.6 | 0.41 / 1.07 | 30.5 |
| SpInfer | 26.5 | 17.2 | 5.9 | 1.4 | 2.42 / 0.06 | 31.9 |
| SpInfer-E | 34.3 | 12.8 | 4.6 | 1.8 | 2.23 / 0.16 | 31.5 |
| cuBLAS bf16 | 5.7 | 21.3 | 27.4 | 0.7 | 0.01 / 0.02 | 32.0 |
| ZipGEMM (dense) | 55.5 | 13.6 | 2.8 | 1.0 | 3.79 / 0.03 | 31.9 |

**Wanda 60 %, batch 1**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 32.4 | 7.8 | 0.6 | 9.8 | 0.39 / 0.90 | 31.0 |
| cuBLAS bf16 | 6.4 | 38.9 | 6.1 | 0.9 | 1.60 / 0.44 | 32.0 |
| ZipGEMM (dense) | 53.9 | 12.5 | 0.4 | 1.0 | 3.75 / 0.01 | 31.9 |

**Wanda 60 %, batch 8**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 32.4 | 7.8 | 0.6 | 9.7 | 0.39 / 0.90 | 31.0 |
| SpInfer | 23.7 | 15.4 | 0.8 | 1.5 | 2.37 / 0.01 | 31.8 |
| SpInfer-E | 30.1 | 11.4 | 0.7 | 1.9 | 2.14 / 0.10 | 31.4 |
| cuBLAS bf16 | 6.5 | 61.1 | 12.1 | 1.1 | 3.15 / 0.40 | 32.0 |
| ZipGEMM (dense) | 53.0 | 12.8 | 0.4 | 1.0 | 3.76 / 0.01 | 31.9 |

**Wanda 60 %, batch 16**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 36.9 | 8.2 | 1.1 | 8.5 | 0.39 / 0.89 | 31.1 |
| SpInfer | 24.0 | 15.3 | 1.6 | 1.5 | 2.37 / 0.01 | 31.8 |
| SpInfer-E | 30.4 | 11.3 | 1.3 | 1.9 | 2.15 / 0.10 | 31.4 |
| cuBLAS bf16 | 6.5 | 61.1 | 12.1 | 1.1 | 3.15 / 0.40 | 32.0 |
| ZipGEMM (dense) | 53.3 | 12.7 | 0.7 | 1.0 | 3.76 / 0.01 | 31.9 |

**Wanda 60 %, batch 32**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 27.9 | 9.7 | 2.8 | 10.1 | 0.39 / 0.88 | 30.9 |
| SpInfer | 24.5 | 15.9 | 3.2 | 1.5 | 2.39 / 0.03 | 31.8 |
| SpInfer-E | 31.0 | 11.9 | 2.5 | 1.9 | 2.17 / 0.11 | 31.4 |
| cuBLAS bf16 | 6.3 | 20.6 | 25.1 | 0.8 | 0.02 / 0.05 | 32.0 |
| ZipGEMM (dense) | 53.9 | 13.0 | 1.5 | 1.0 | 3.77 / 0.02 | 31.9 |

**Wanda 60 %, batch 64**

| Library | total M | LSU % | tensor % | branch % | shared ld/st M | threads / instr. |
|---|---|---|---|---|---|---|
| ours (DELTA4-E) | 27.5 | 10.7 | 5.7 | 10.0 | 0.39 / 0.88 | 30.8 |
| SpInfer | 26.2 | 17.1 | 6.0 | 1.4 | 2.42 / 0.06 | 31.9 |
| SpInfer-E | 32.7 | 13.0 | 4.8 | 1.8 | 2.19 / 0.14 | 31.4 |
| cuBLAS bf16 | 5.7 | 21.3 | 27.4 | 0.7 | 0.01 / 0.02 | 32.0 |
| ZipGEMM (dense) | 55.5 | 13.6 | 2.8 | 1.0 | 3.79 / 0.03 | 31.9 |


#### Warp-stall breakdown (share of sampled warp states, all reasons ≥ 1 %)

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


#### Occupancy limiters (max blocks per SM allowed by each resource; the minimum is the limit)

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


#### Roofline position (dense-equivalent work 2·M·K·N; all six multiply full dense tiles on tensor cores)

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

