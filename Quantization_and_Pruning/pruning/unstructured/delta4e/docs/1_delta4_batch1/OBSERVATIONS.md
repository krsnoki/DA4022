# Observations and results: DELTA4 on Blackwell (systems side)

This document records what we built and measured, and what we learned about the **hardware, kernels, formats and inference systems**. Model quality (perplexity, accuracy) is out of scope here; it is in `REPORT.md` (this folder).

**Setup.** NVIDIA RTX PRO 6000 Blackwell Server Edition, MIG slice 1g.24gb (`sm_120`). Qwen3-8B in bf16. CUDA 13.3, PyTorch 2.14, cuSPARSELt 0.8.1. All numbers are batch-1 decoding unless stated. Kernel timings are medians of 200 runs, with the L2 cache flushed before each run. Repeats (3× for kernels, 5× end to end) varied by ≤ 0.04× in speedup and ≤ 0.01 tok/s.

---

## 1. What was done

| # | Work | Output |
|---|---|---|
| 1 | Set up the cluster workflow: Slurm hold job, `run` mailbox, queued `nohup` driver scripts, `/scratch` for large files | site-specific helper scripts (not in this repository) |
| 2 | Downloaded Qwen3-8B (16.4 GB, bf16) and produced pruned weight sets (50 / 60 / 70 % unstructured, 2:4) as inputs for the sparse kernels | `/data/models/` |
| 3 | Implemented the DELTA4 format encoder (GPU-vectorized, about 4 s for the whole model) | `delta4.py` |
| 4 | Wrote 3 kernel families (14 variants) plus 3 ablation modes and a bandwidth-ceiling kernel, compiled inline for `sm_120` | `delta4.py` |
| 5 | Correctness suite: 10 edge-case matrices × 14 variants | `test_delta4.py` (140/140 pass) |
| 6 | SpMV benchmark against cuBLAS and cuSPARSE: the paper's shapes from 0–95 % sparsity, plus real Qwen layers | `bench_spmv.py` |
| 7 | Decoupled the speedup into a format effect and an implementation effect, using ablation kernels | `bench_spmv.py` |
| 8 | Real 2:4 sparse-tensor-core benchmark (cuSPARSELt) at batch 1 and 16, plus a size sweep with an overhead/bandwidth fit | `bench_24.py` |
| 9 | End-to-end decoding: HF eager vs CUDA graph, unfused vs fused projections, memory, token identity | `e2e.py` |
| 10 | Repeat runs and aggregation | `run_repeats.sh`, `summarize_repeats.py` |

---

## 2. Hardware observations (MIG 1g.24gb slice)

**O1. The slice reads at about 375 GB/s at most, and small transfers are much slower.**

| Transfer size | 8 MB | 32 MB | 100 MB | 400 MB | cuBLAS GEMV 16k×16k |
|---|---|---|---|---|---|
| Achieved read bandwidth | 205 GB/s | 280 GB/s | 343 GB/s | 374 GB/s | 376 GB/s |

Any kernel that moves fewer bytes also moves them less efficiently. A sparse format's ideal speedup (1/effective density) is therefore never fully reachable on small matrices. This effect comes from the hardware, not from the kernel.

**O2. Every kernel has a similar fixed cost per call**, cuBLAS included: about 15–20 µs at the smallest sizes, or 25–30 µs as the fitted intercept. For Qwen's k/v projections (1024×4096, about 45 µs dense), this fixed part is a large share of the runtime.

**O3. The large L2 cache distorts naive benchmarks.** Without flushing, matrices of several tens of MB are served partly from L2 and look unrealistically fast. A 512 MB zero-fill before each timed run fixed this.

**O4. GPU performance counters are not available to users** (`ERR_NVGPUCTRPERM`). Nsight Compute can't be used. CUPTI kernel tracing, through `torch.profiler`, still works.

**O5. sm_120 is not sm_100.** TMA and mbarrier work. tcgen05/TMEM don't exist on this chip. PyTorch's CUTLASS 2:4 kernels refuse to run, because they only support compute capability 8.x. cuSPARSELt runs an Ampere-generation kernel (`sm80_xmma_sparse_gemm…`).

---

## 3. Format observations

**O6. DELTA4's effective density on real data equals the paper's formula.** It is 1.250 / 0.625 / 0.501 / 0.376 at 0 / 50 / 60 / 70 % sparsity.

**O7. Padding is negligible on real pruned LLM weights.** It's 0.002 % of the nonzeros, against 0.0015 % predicted for random placement. Even with strongly skewed column usage (columns kept between 0–9 % and 91–97 % of the time), placement within each row is effectively random.

**O8. Equal row lengths give perfect load balance.** Row-wise pruning produces exactly the same nonzero count in every row, which suits the one-warp-per-row design.

**O9. Byte budgets per format at 50 % density:**

| Format | Effective density |
|---|---|
| dense | 1.000 |
| CSR16 | 1.000 |
| CSR32 | 1.500 |
| DELTA4 | 0.625 |
| 2:4 (cuSPARSELt) | 0.5625 |

DELTA4 stores 11 % more bytes than 2:4, but places no constraint on where the nonzeros go.

---

## 4. Kernel observations

### 4.1 Speedup over cuBLAS (random matrices at the paper's shapes; best kernel / paper's RTX 4090)

| Shape | 30 % | 50 % | 70 % | 90 % |
|---|---|---|---|---|
| 4096×4096 | 1.04 | 1.40 / 1.59 | 2.08 / 2.36 | 4.13 / 4.00 |
| 4096×11008 | 1.13 | 1.49 / 1.39 | 2.21 / 2.18 | 4.27 / 4.36 |
| 11008×4096 | 1.04 | 1.39 / 1.33 | 2.10 / 2.07 | 4.17 / 3.87 |
| 12288×12288 | 1.10 | 1.50 / 1.30 | 2.36 / 1.96 | 5.10 / 4.36 |

**O10. DELTA4 beats cuBLAS from about 30 % sparsity.** We match or beat the paper on 3 of 4 shapes. On 4096×4096 we fall short because of the small-transfer bandwidth limit (O1).

**O11. Real Qwen layers behave like random matrices.** At 50 / 60 / 70 %, the speedup is 1.37–1.59 / 1.67–1.80 / 2.12–2.19 across all 7 projections.

### 4.2 Is the kernel optimal? (cuBLAS is closed source, so we measured against hardware limits)

| Test | Result |
|---|---|
| Our **dense** GEMV on the same pipeline vs cuBLAS | 0.93–1.00× cuBLAS speed |
| Size-matched bandwidth efficiency, DELTA4 vs cuBLAS | 0.92–0.98 vs 0.96–1.01 (small k/v layers 0.72–0.87) |
| Streaming bandwidth from the size-sweep fit | DELTA4 340–353 GB/s vs cuBLAS 380 GB/s (≈ 91 %) |
| Extra cost of rebuilding indices (prefix sum) | +1 to +3 % |
| Extra cost of the `x[col]` gather | ≈ 0 % |

**O12. Almost all of the speedup comes from the format, not the kernel.** The paper argues the index arithmetic is free because the kernel is bandwidth-limited; we confirm that on Blackwell.

**O13. The remaining gap to the ideal (e.g. 1.47× vs 1.60× at 50 %) has two causes.** On large matrices, DELTA4 streams about 9 % slower than cuBLAS. On small ones, the shared fixed cost and small-transfer bandwidth dominate (O1, O2).

### 4.3 Kernel variants

| Variant | What it adds | When it was best |
|---|---|---|
| v0, paper-faithful | 1 warp per row, 16-byte loads, warp-shuffle prefix sum | Matrices under 32 M elements (all 4096×4096 and k/v shapes) |
| v1, L1 bypass | `ld.global.nc.L1::no_allocate` on weight loads | Large matrices (+0.07–0.2× over v0) |
| v2–v6 | Unrolling, 4/8/16 warps per block | Never clearly best |
| v10–v16, TMA | Persistent blocks, `x` in shared memory via `cp.async.bulk`, mbarrier ring buffers, L2 evict-first/last hints, element-balanced warps | **Never best** |

**O14. TMA pipelines don't help batch-1 SpMV on sm_120.** Plain 16-byte loads at high occupancy already saturate the memory system. The persistent TMA kernel pays a setup cost (loading `x`, filling the pipeline, binary search for row ranges) of 1–10 µs per call that it never recovers.

**O15. The paper-faithful kernel alone captures most of the benefit.** Our best tuning adds only a few percent, and only on large matrices.

### 4.4 Against cuSPARSE (CSR with 32-bit indices, bf16)

| Shape | cuSPARSE vs cuBLAS, 50 % / 70 % | DELTA4 v0 vs cuSPARSE, 50 % / 70 % |
|---|---|---|
| 4096×4096 | 0.72 / 1.05 | 1.94× / 1.98× |
| 4096×11008 | 0.72 / 1.12 | 1.79× / 1.85× |
| 11008×4096 | 0.69 / 1.07 | 1.81× / 1.83× |

**O16. cuSPARSE is still slower than dense at 50 % sparsity.** It only breaks even at about 70 %. DELTA4 is about 1.8–2.0× faster than cuSPARSE, against 2.8–13× in the paper, so cuSPARSE on CUDA 13 has improved.

### 4.5 Against real 2:4 sparse tensor cores (cuSPARSELt, GPU kernel time only)

| Layer | 2:4, batch 1 | DELTA4, batch 1 | 2:4, batch 16 |
|---|---|---|---|
| q / o, 4096×4096 | 1.57–1.58 | 1.44–1.45 | 1.70 |
| k / v, 1024×4096 | **0.98–1.00** | **1.34–1.41** | 1.30–1.31 |
| gate / up / down | 1.33–1.34 | **1.37–1.42** | 1.51–1.53 |
| fused qkv, 6144×4096 | 1.32 | 1.33 | 1.53 |
| fused gate+up, 24576×4096 | 1.52 | 1.41 | 1.62 |

**O17. 2:4 at batch 1 gets 0.98–1.58×, not the 1.6× the paper assumes**, and nothing at all on small matrices. DELTA4 beats real 2:4 on 6 of the 9 shapes, despite storing 11 % more bytes.

**O18. Through PyTorch, every 2:4 call costs about 1.3 ms on the host** (cuSPARSELt plan setup), while the GPU sits idle. Timed with events, 2:4 was 0.03–0.34× dense speed. Without CUDA graphs it's unusable for decoding.

**O19. The two formats suit different batch sizes.** 2:4 gets better as batch grows. DELTA4 is a matrix-vector kernel: batch 16 means 16 launches, so it falls to 0.10–0.34× dense speed.

---

## 5. End-to-end inference observations

| Model | Weights on GPU | Memory saving | Dense → DELTA4 (fused, CUDA graph) | Speedup | Paper, Llama2-7B (memory / speed) |
|---|---|---|---|---|---|
| 50 % | 15.26 → 10.41 GiB | 1.47× | 23.10 → 31.75 tok/s | 1.37× | 1.53× / 1.48× |
| 60 % | 15.26 → 8.80 GiB | 1.73× | 23.10 → 38.07 tok/s | 1.65× | 1.90× / 1.79× |
| 70 % | 15.26 → 7.20 GiB | 2.12× | 23.10 → 47.63 tok/s | 2.06× | 2.42× / 2.27× |

**O20. Hugging Face eager decoding hides the gain.** It is limited by the CPU at about 23 tok/s, roughly 43 ms of Python and launch overhead per token. DELTA4 there was only 1.04–1.10× faster. Capturing each decoding step as one CUDA graph, with `StaticCache` and its GPU-side position counter, exposed the real GPU time.

**O21. Dense decoding runs close to the bandwidth ceiling**: 15.14 GB per token × 23.1 tok/s = 350 GB/s, or 94 % of peak. DELTA4 fused reaches 309–316 GB/s (83–84 % of peak), so at 50 % it gets 31.8 tok/s out of a possible 37.7. The remaining loss is in the small per-layer kernels, not the DELTA4 matrix kernel (which streams at 91 % of cuBLAS). Full numbers are in `FLOPS.md`.

**O22. Fusing projections that share an input helps a little.** q/k/v and gate/up as single matrices mean 4 launches per layer instead of 7, worth +0.01 to +0.02×. The CUDA graph already removed most launch cost, so fusion's main benefit is larger, more efficient transfers.

**O23. The unpruned LM head limits end-to-end gains.** Qwen3-8B's head is 1.16 GiB (vocabulary 151 936), read every token. At 70 % it is 19 % of the bytes read per token. The ideal end-to-end speedup is 2.33×, and we reach 2.06× (88 %). This is the main reason we trail the paper's Llama2 numbers.

**O24. Outputs are identical.** Fused DELTA4 produced 100 % the same greedy tokens as dense, in all models and all 5 repeats. One unfused 50 % run diverged at token 2, a harmless bf16 rounding effect.

---

## 6. Bottlenecks hit and how they were solved

| Problem | Cause | Solution |
|---|---|---|
| No GPU on the login node; only one command at a time on the GPU | Slurm-only GPU access; one mailbox per hold job | All GPU work through `job`/`run`; long runs queued in `nohup` scripts on the login node |
| Model loading out of host RAM | Default hold job has 16 GB RAM | Restarted the hold as `job 24` (45 GB RAM, same GPU slice) |
| CUDA extension wouldn't build | `ninja` missing | `pip install --user ninja`; build on the login node, run on the GPU |
| Pruned-weight loader failed | transformers 5 saves a single safetensors file, with no index | Loader handles both layouts |
| Encoder crashed on some shapes | Delta array length not a multiple of 8 | Pad to a multiple of 32 elements plus a zero tail |
| TMA alignment | Bulk copies need 16-byte addresses and sizes; 8 deltas are only 4 bytes | Streams start on 32-element boundaries, with masking |
| Unfair baselines | `F.linear` and `torch.mv` differ; PyTorch CSR defaults to int64 indices | Best of both for cuBLAS; int32 CSR for cuSPARSE |
| Unrealistic cache hits | Large L2 | 512 MB flush before every timed run |
| "Is the kernel optimal?" can't be answered by reading cuBLAS | cuBLAS is closed source | Hardware ceiling, size-matched efficiency, ablation kernels |
| Tuned TMA kernel slower than the simple one | Setup cost per block; memory already saturated | Kept as a documented negative result; automatic choice of v0/v1 |
| End-to-end speedup only 1.04× | Python/HF overhead dominates | CUDA-graph decoding for both dense and DELTA4 |
| **Fused run: 0 % identical tokens** | Stale cached output: the allocator reused an input address | Caught by the token-identity check; the first part of each group always recomputes |
| Token count overwritten in `e2e.py` | Loop variable shadowed `n` | Renamed |
| Nsight Compute blocked | Counters are admin-only (not ours to change) | Size sweep with linear fit, plus CUPTI kernel traces |
| 2:4 looked 10–30× slower than dense | ~1.3 ms of host plan setup per call | Measured GPU kernel time only, and reported both |
| CUTLASS 2:4 unavailable | Only supports compute capability 8.x | Used cuSPARSELt |

---

## 7. Takeaways

1. **The DELTA4 idea transfers to Blackwell.** Batch-1 SpMV is bandwidth-limited, a 4-bit delta format cuts the bytes, and the decoding arithmetic is essentially free.
2. **A simple kernel is enough.** The paper-faithful kernel gets most of the benefit; TMA, persistent blocks and async pipelines did not help at batch 1 on sm_120.
3. **Measure against hardware limits, not just libraries.** A streaming-read ceiling, efficiency matched to transfer size, and single-change ablation kernels let us judge optimality without seeing inside cuBLAS.
4. **End-to-end numbers need care.** CPU overhead (HF eager), host-side library overhead (cuSPARSELt) and unpruned layers (the LM head) can each hide a real kernel speedup.
5. **For single-stream decoding, unstructured sparsity in DELTA4 beats 2:4 on this GPU.** 2:4 only clearly wins once batched.
6. **Measurements are very stable** on a dedicated MIG slice with cache flushing: speedup varies by ≤ 0.04× across repeats.
