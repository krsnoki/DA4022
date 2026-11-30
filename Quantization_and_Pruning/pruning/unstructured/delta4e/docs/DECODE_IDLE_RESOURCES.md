# Idle GPU resources during LLM decode: the motivation for in-kernel decompression

During LLM decode, a dense linear layer is limited by DRAM bandwidth. While it waits for weights, the CUDA cores, most
of the register file and most warp slots sit idle, for hundreds of µs at a time. DELTA4-E spends those idle
resources on decompression, so it reads 2.0–2.5× fewer weight bytes (50–60 % sparsity) and finishes sooner.

Two measurements show this:
1. **Whole decode steps in vLLM** (Nsight Systems GPU metrics): dense Gemma 4 31B, batch 1–64.
2. **One dense GEMM at batch 64** (Nsight Compute): cuBLAS vs DELTA4-E on Qwen3-8B gate+up.

Hardware: one RTX PRO 6000 Blackwell. 188 SMs; per SM 128 FP32 lanes (24,064 "CUDA cores" in total), 4 tensor cores,
65,536 registers and 48 warp slots.

## 1. Whole decode steps in vLLM (Nsight Systems GPU metrics)
**Setup** (`../vllm_prof/`: `prof_nsys.sh`, `run_batches.py`, `analyze.py`, `find_windows.py`):
- dense bf16 Gemma 4 31B in vLLM (`torch.compile` + CUDA graphs);
- 128-token prompts, 128 generated tokens, batch 1 / 4 / 16 / 32 / 64, each batch in its own NVTX range;
- GPU metrics sampled every 20 µs (metric set `cc_vs_tc.config` / `cc_noalu.config`).

### 1.1 Pipe, register and warp use during the linear layers (`../vllm_prof/out/summary.csv`)
Rows are the linear-layer kernels (tensor-core GEMM; at batch 1, cuBLAS's CUDA-core GEMV).

| Batch | Linear layers' share of time | Tensor pipe | **FMA pipe (FP32 cores)** | FMA-heavy | Issue active | Registers allocated | Warp slots used | SMs active |
|---|---|---|---|---|---|---|---|---|
| 1 (GEMV on CUDA cores) | 71 % | 0.2 % | **3.7 %** | 10.1 % | 9.5 % | 86 % | 22 % | 95 % |
| 4 | 94 % | 8.3 % | **0.9 %** | 2.3 % | 5.1 % | 41 % | 22 % | 93 % |
| 16 | 91 % | 17.7 % | **1.0 %** | 1.7 % | 6.0 % | 37 % | 20 % | 91 % |
| 32 | 88 % | 32.9 % | **1.1 %** | 1.8 % | 7.4 % | 36 % | 8.4 % | 88 % |
| **64** | **83 %** | **31.7 %** | **1.1 %** | **1.7 %** | **6.8 %** | **40 %** | **8.6 %** | 81 % |

What the table shows:
- **Batch 64:** linear layers are 83 % of each decode step. During that time:
  - the FP32 CUDA cores are about **99 % idle**;
  - the schedulers issue in only 6.8 % of cycles;
  - 60 % of the register file is unallocated and 91 % of warp slots are empty;
  - only the tensor pipe works, at about 32 %; the rest of the time is spent waiting on DRAM.
- **Batch 1:** cuBLAS runs a GEMV on the CUDA cores themselves, yet the FMA pipe is only 3.7 % busy because the GEMV
  also waits on memory. Here the registers are 86 % allocated, so there is little spare register room.

### 1.2 Decompression windows (`../vllm_prof/out/windows_summary.csv`)
A **window** is a stretch where the tensor pipe is working (≥ 10 %), the FMA pipes are idle (FMA and FMA-heavy ≤ 5 %)
and at most 50 % of registers are allocated.

| Batch | Share of tensor-GEMM time that is a window | Median window | Longest | Free registers per SM | Warp slots used |
|---|---|---|---|---|---|
| 1 | 1 % | 40 µs | 160 µs | ~39.6 K | 8.5 % |
| 4 | 19 % | 120 µs | 120 µs | ~33.2 K | 29.5 % |
| 16 | 60 % | 440 µs | 480 µs | ~47.6 K | 14.3 % |
| 32 | **84 %** | 680 µs | 2.56 ms | ~46.0 K | 7.4 % |
| **64** | **78 %** | **720 µs** | **2.6 ms** | **~46.2 K** | 6.5 % |

From `../vllm_prof/out/correlation.csv`: whenever the tensor pipe is busy, the FMA pipe is below 5 % in **98.7–100 %** of
samples at every batch size. The two never compete for time.

Plots: `../vllm_prof/out/timeseries.png`, `scatter.png`, `windows_zoom.png`.

## 2. One dense GEMM at batch 64 (Nsight Compute)
Qwen3-8B gate+up 24576×4096, B = 64. Reports: `../delta4/profile/compare/reports/cublas_50_B64.ncu-rep` and
`ours_50_B64.ncu-rep`.

### 2.1 cuBLAS (dense, no decompression)
- **Kernel:** `cutlass_80_tensorop_bf16_s16816gemm`.
- **Time:** 145.4 µs.
- **Launch:** 480 CTAs × 128 threads (4 warps), 230 registers per thread, 82 KB shared memory per CTA, 2.55 waves.

| Resource | Used | Idle | Why |
|---|---|---|---|
| Warp slots (48 per SM) | 4 (3.95 achieved, 8 %) | **92 %** | 82 KB shared memory per CTA allows 1 CTA per SM |
| Register file (65,536 per SM) | 29,440 (45 %) | **55 %** (~36 K per SM) | registers would allow 2 CTAs; shared memory caps it at 1 |
| Warp schedulers (issue active) | 5.4 % | **95 %** | 0.05 eligible warps per cycle |
| FP32 CUDA cores (FMA pipe) | 0.4 % | **≈ 99.6 %** | GEMM math runs on tensor cores |
| Integer ALU | 1.4 % | ≈ 98.6 % | address arithmetic only |
| Tensor cores (752) | 22 % | **78 %** | waiting for weights from DRAM |
| SM throughput | 19.4 % | ~81 % | — |
| Last wave | 104 of 188 SMs | **84 SMs idle** | 2.55 waves: the final 0.55 wave leaves 84 SMs empty |

Top stall: **long scoreboard 49 %** (waiting for global memory). DRAM runs at 87 % of peak, reading 202 MB of dense
weights, so the kernel is purely memory-bound.

### 2.2 The same matrix with DELTA4-E decompression
| | cuBLAS (dense) | DELTA4-E |
|---|---|---|
| Time | 145.4 µs | **104.4 µs** |
| Weight bytes read | 202 MB | 109 MB |
| Warps per SM | 4 of 48 (8 %) | 12 of 48 (25 %) |
| Register file used | 45 % | **88 %** (150 × 384) |
| Issue active | 5.4 % | **35 %** |
| FP32 cores (FMA) | 0.4 % | 4.8 % |
| Integer ALU | 1.4 % | **18.7 %** (the decompression) |
| Tensor cores | 22 % | 30 % |

Decompression fills the CUDA cores, registers and issue slots that dense GEMM leaves empty. It halves the bytes and
makes the call 1.39× faster.

## 3. Caveats
- **Pipes not covered in §1.** The vLLM time series used a metric set without the integer ALU pipe; it tracks FMA,
  FMA-heavy, XU and tensor. DELTA4-E's decoder mostly runs integer, byte-permute and shift instructions on
  the ALU pipe. To show directly that the ALU pipe is idle too, re-run `prof_nsys.sh` with `m_alucyc.config` or
  `cc_full.config`. The kernel-level counters in §2 already show ALU at 1.4 % for cuBLAS.
- **Model.** §1 is dense Gemma 4 31B; §2 is Qwen3-8B. Both show the same memory-bound picture.
- **Batch 1.** Few windows exist at batch 1 because the GEMV kernel allocates 86 % of the registers, but its FMA pipe
  is still mostly idle.
