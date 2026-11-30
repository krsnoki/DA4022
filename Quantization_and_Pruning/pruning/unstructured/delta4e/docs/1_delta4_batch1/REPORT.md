# DELTA4 on Blackwell: unstructured-sparse LLM inference with Qwen3-8B

**Goal.** We reimplemented the method from *"DELTA4: Sparse matrix-vector multiplication for low sparsity"* (anonymous ICML submission). We ran it on a different GPU (NVIDIA Blackwell) and a different model (Qwen3-8B), to check whether the paper's claims still hold. Those claims are:

1. Unstructured pruning at 50–70 % sparsity can give real memory savings and real speedups on a GPU.
2. A new sparse format (DELTA4) and a simple GPU kernel beat dense cuBLAS and the existing sparse libraries.
3. Unstructured pruning stored in DELTA4 is a better trade-off than 2:4 structured sparsity.

**Short answer: yes, all three hold on Blackwell.** At the kernel level our results match or beat the paper's RTX 4090 numbers. End to end, Qwen3-8B decodes **1.38× faster at 50 % sparsity** and **2.06× faster at 70 %**, using **1.47–2.12× less memory**, with greedy output identical to the dense model.

Date: 2026-10-16. All files are under `~/project` (scripts) and `/data` (models, results).

---

## Contents

1. [Setup](#1-setup)
2. [Project layout](#2-project-layout)
3. [Step 1: Pruning Qwen3-8B with Wanda](#3-step-1-pruning-qwen3-8b-with-wanda)
4. [Step 2: The DELTA4 format](#4-step-2-the-delta4-format)
5. [Step 3: The CUDA kernels](#5-step-3-the-cuda-kernels)
6. [Step 4: Correctness](#6-step-4-correctness)
7. [Step 5: How we benchmarked (and why it is fair)](#7-step-5-how-we-benchmarked-and-why-it-is-fair)
8. [Results: matrix-vector kernels](#8-results-matrix-vector-kernels)
9. [Results: real 2:4 sparsity at batch 1](#9-results-real-24-sparsity-at-batch-1)
10. [Results: end-to-end decoding](#10-results-end-to-end-decoding)
11. [Run-to-run variance](#11-run-to-run-variance)
12. [Bottlenecks we hit and how we solved them](#12-bottlenecks-we-hit-and-how-we-solved-them)
13. [Conclusions: does the paper hold on Blackwell?](#13-conclusions-does-the-paper-hold-on-blackwell)
14. [Limitations](#14-limitations)
15. [How to reproduce](#15-how-to-reproduce)
16. [Possible next steps](#16-possible-next-steps)

---

## 1. Setup

| Item | Value |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition, **MIG slice 1g.24gb** (24 GB, about ¼ of the card) |
| Compute capability | 12.0 (`sm_120`); TMA and mbarrier are available, tcgen05/TMEM are not (those are sm_100 only) |
| Measured memory bandwidth of the slice | **≈ 375 GB/s** peak read (streaming-read kernel and cuBLAS GEMV agree) |
| CUDA / PyTorch / Transformers | CUDA 13.3, torch 2.14.0+cu130, transformers 5.17.0, cuSPARSELt 0.8.1 |
| Model | `Qwen/Qwen3-8B`, dense, bf16, 36 layers, hidden size 4096, MLP 12288, vocabulary 151 936 |
| Paper's setup (for comparison) | RTX 2080S / 3090 / **4090**, fp16, Llama2-7B / Llama3 |

**How the cluster was used** (site-specific; on a normal GPU machine run the scripts with `python3` directly). The login node has no GPU. All GPU work went through a long-running Slurm "hold" job, via two small helper scripts that are not part of this repository:

- `~/bin/job 24` reserves a 1g.24gb slice with 6 CPUs, 45 GB RAM and a 1-day limit.
- `~/bin/run [-t secs] file.py` drops the command into a mailbox that the hold job executes.
- `~/bin/canceljob` releases the slice.

Large files (models, datasets, results) go to `/data`, never to `$HOME`; see the top-level README for the path settings.

---

## 2. Project layout

```
~/project/
├── README.md                    project index
├── docs/1_delta4_batch1/        this report, RESULTS.md, OBSERVATIONS.md, FLOPS.md
├── pruning/                     (not included in this repository; Wanda pruning + WikiText-2 perplexity)
│   └── sweep.log
└── delta4/
    ├── delta4.py                DELTA4 encoder, all CUDA kernels (inline), Delta4Linear, fused groups
    ├── test_delta4.py           correctness tests, every kernel variant, edge cases
    ├── bench_spmv.py            SpMV vs cuBLAS / cuSPARSE, bandwidth ceiling, decoupling ablations
    ├── bench_24.py              real 2:4 (cuSPARSELt) vs DELTA4 vs dense; size sweep (overhead fit)
    ├── e2e.py, run_e2e.sh       end-to-end decode: HF eager and CUDA graph, unfused and fused
    ├── run_repeats.sh           repeated runs for variance
    ├── summarize.py             size-matched bandwidth efficiency table
    ├── summarize_repeats.py     mean ± std over repeats
    ├── probe.py                 checks: ncu permission, available 2:4 backends
    └── logs/1_batch1/*.log      outputs of every run (e2e_buggy_fused.log = a run with a bug, see §12)

/data/
├── models/Qwen3-8B                       original model (16.4 GB)
├── models/Qwen3-8B-wanda-{50,60,70,2of4} pruned models (zeros stored densely, 16 GB each)
├── datasets/{c4,wikitext}                calibration (C4 validation shard) and evaluation data
├── results/perplexity/qwen3_8b/*.json    perplexity per configuration
├── delta4/results/*.json                 all benchmark results
└── tmp/torch_ext/delta4                  compiled CUDA extension (build cache)
```

---

## 3. Step 1: Pruning Qwen3-8B with Wanda

### Method

We used **Wanda** (Sun et al., 2023), the same pruning method the paper uses:

- **One-shot, after training.** No gradients and no retraining.
- **Score per weight:** `|W_ij| · ‖X_j‖₂`, where `X_j` is input feature *j* over the calibration tokens.
- **Comparison group:** each **output row**. Every row drops its lowest-scoring *s* % of weights.
- **Scope:** all 7 linear layers of all 36 decoder layers (q, k, v, o, gate, up, down), with the same sparsity everywhere. The embedding, LM head and norms stay dense, as in the paper.
- **Order:** one layer at a time. Each layer is calibrated on the outputs of the layers already pruned.
- **Calibration:** 128 random 2048-token windows (262 k tokens) from the C4 *validation* shard. Wanda never trains, so the C4 train split isn't needed; the validation shard is enough text.
- **Variants:** unstructured 50 %, 60 %, 70 %, plus **2:4** (in every 4 consecutive inputs, the 2 lowest-scoring weights are dropped) as the structured baseline.
- **Cost:** pruning takes 3–4 minutes per configuration on the 24 GB slice, using 45 GB of host RAM.

### Quality (WikiText-2 test perplexity, 146 × 2048 tokens)

| Model | Sparsity | Perplexity | Δ vs dense |
|---|---|---|---|
| Dense | 0 % | **9.73** | – |
| Wanda | 50 % unstructured | **11.37** | +17 % |
| Wanda | 60 % unstructured | **16.05** | +65 % |
| Wanda | 70 % unstructured | **64.75** | ×6.7 (collapsed) |
| Wanda | 2:4 (50 %) | **16.39** | +68 % |

On this model, quality degrades quickly beyond 50 %. Qwen3-8B was trained on about 36 T tokens, so its weights are less redundant than Llama2's.

### Sparsity pattern Wanda produces (measured on layer 17, 50 %)

| Property | Observed |
|---|---|
| Nonzeros per row | Exactly 50.00 % in every row (Wanda ranks within rows) |
| Fraction of each column kept | Ranges from 0–9 % up to 91–97 % (median ≈ 49 %); outlier input features are kept almost everywhere |
| Placement within a row | Close to random, with no block or N:M structure |
| DELTA4 padding needed | **0.002 %** of nonzeros (0.0015 % predicted for i.i.d. placement) |

The equal row lengths mean the kernel's one-warp-per-row design is perfectly load-balanced. The near-random placement within rows means the paper's i.i.d. assumption (its §4.2) holds for real LLM weights.

---

## 4. Step 2: The DELTA4 format

Following the paper (§4.1), with 16-bit values and 4-bit deltas:

- **values**: the nonzeros of each row in row-major order, bf16.
- **deltas**: `col[i] − col[i−1]`, with `col[−1] = −1`. Every delta must fit in [1, 16]. Where a gap exceeds 16, an **explicit zero** is inserted as padding. Deltas are stored as `delta − 1` in 4 bits, **8 per 32-bit word**.
- **row pointers**: R + 1 int32 offsets.

**Encoder** (`Delta4Matrix` in `delta4.py`). It's fully vectorized in PyTorch on the GPU: `nonzero` → gaps → padding count `(gap − 1) // 16` → `repeat`/scatter → pack nibbles. Converting all of Qwen3-8B takes 3–5 s. Arrays are rounded up to a multiple of 32 elements and given a zero tail, so vector loads and TMA reads never go out of bounds.

**Effective density** (bytes stored ÷ dense bytes) matches the paper's equation 11 to three decimals:

| Sparsity | Measured effd | Paper eq. 11 | Ideal speedup 1/effd |
|---|---|---|---|
| 0 % | 1.250 | 1.250 | 0.80 |
| 50 % | 0.625 | 0.625 | 1.60 |
| 60 % | 0.501 | 0.500 | 2.00 |
| 70 % | 0.376 | 0.376 | 2.66 |
| 2:4 (native) | 0.5625 | — | 1.78 |

Over all decoder layers of Qwen3-8B, the linear weights shrink from 12.94 GiB to 8.09 GiB (50 %), 6.48 GiB (60 %) and 4.88 GiB (70 %).

---

## 5. Step 3: The CUDA kernels

Everything lives in one file, `delta4.py`, compiled with `torch.utils.cpp_extension.load_inline` for `sm_120` (`-O3`). Accumulation is always in fp32, with bf16 input and output.

### v0: paper-faithful kernel (paper §4.3–4.5)

- **One warp per row** (SplitK GEMV). Each step covers 256 elements per warp.
- Each lane loads **one 16-byte vector** (8 bf16 values) and **one 32-bit word** (8 deltas). The warp issues one 512-byte request for values and one 128-byte request for deltas, so every memory transaction is fully used.
- **Column reconstruction:** each lane sums its 8 deltas, the warp computes a 5-step `__shfl_up_sync` **exclusive prefix sum** (the paper's Algorithm 1), and each lane then walks its 8 columns.
- **Row alignment:** the warp starts at the row offset rounded down to 8 elements and masks elements that belong to other rows. This plays the role of the paper's reverse offset memory alignment, so rows need no padding.
- **Reduction:** the warp's partial sums are combined with `__shfl_xor_sync`.

### v1–v6: direct-load tuned variants

These are the same kernel with **`ld.global.nc.L1::no_allocate`** weight loads, so the read-once weights don't push `x` out of L1. They also offer 2- or 4-step unrolling (more loads in flight) and 4, 8 or 16 warps per block.

### v10–v16: TMA-pipelined persistent kernel (Blackwell / Hopper features)

- **Persistent blocks**, one per SM × occupancy. Each block copies `x` into **shared memory once** with `cp.async.bulk` (TMA).
- Each warp owns a **contiguous range of whole rows, balanced by element count**. It streams its slice of values and deltas through a **multi-stage shared-memory ring**, filled by `cp.async.bulk` and synchronized with **mbarrier** `expect_tx` / `try_wait.parity`. One lane issues all copies, and in-flight data uses no registers.
- **L2 cache policies:** weights are marked `evict_first`, and `x` is marked `evict_last`.
- **Row boundaries:** rows may end anywhere inside a step, so each step is consumed row by row with the same masked prefix sum. There are no re-reads at row boundaries.
- Seven configurations: warps × stages × chunk size.

### Ablation modes (same TMA pipeline, one change each)

These kernels let us separate the effect of the format from the effect of kernel engineering (§8.3):

| Mode | What changes |
|---|---|
| 1, dense GEMV | Reads dense rows, column = position. No deltas. |
| 2, no decode | Reads the DELTA4 bytes but skips the prefix sum. |
| 3, no gather | Decodes the columns, but reads `x` contiguously instead of `x[col]`. |

### Other pieces

- **`stream_read`**: a minimal 16-byte streaming-read kernel. It defines the bandwidth ceiling of the hardware.
- **Resource use:** 40–77 registers per thread and **no register spills** in any variant (checked with `cuobjdump --dump-resource-usage`).
- **Automatic variant choice:** `pick_variant(R, C)` uses v0 for matrices under 32 M elements and v1 for larger ones. That rule comes from the benchmarks; TMA never won (§8.5).
- **`Delta4Linear`**: drop-in replacement for `nn.Linear`. **`Delta4Fused`** stores q/k/v as one concatenated DELTA4 matrix and gate/up as another, so fewer, larger kernels run (§10).

---

## 6. Step 4: Correctness

`test_delta4.py` checks every kernel variant (v0–v6, v10–v16) against an fp32 reference `W @ x` on ten edge-case matrices:

- fully dense
- 50 %, 70 %, 95 % and 99 % sparsity (99 % gives very large gaps, so heavy padding)
- all-zero
- mixed rows: empty, fully dense, a single element at the start, a single element at the end
- 37 rows of random lengths (badly unbalanced)
- an odd column count (C = 1001, which also disables the TMA load of `x`)
- a 2:4 pattern

**Result: all 140 checks pass.** The maximum relative error is 2–3 × 10⁻³, which is bf16 output rounding. The ablation and dense modes are also checked inside the benchmark.

End to end, the DELTA4 model's greedy output is **100 % identical to the dense model's** over 100 generated tokens, for the fused 50/60/70 % models (§10).

---

## 7. Step 5: How we benchmarked (and why it is fair)

- **L2 flushed before every timed run.** We zero a 512 MB buffer first; otherwise matrices of up to tens of MB would be served from Blackwell's large L2 and look unrealistically fast. The paper also invalidates the cache.
- **Median of 200 runs**, after 20 warm-up runs, timed with CUDA events.
- **Strongest dense baseline.** We take the faster of `F.linear(x[1,C], W)` and `torch.mv(W, x)`. Both call cuBLAS (GEMM with n = 1, and GEMV).
- **Fair cuSPARSE.** CSR with **32-bit** indices, as in the paper's baselines; PyTorch's default would use 64-bit indices and make cuSPARSE look worse. Skipped on 12288×12288, where converting to CSR is too memory-hungry.
- **Bandwidth ceiling.** `stream_read` on 8/32/100/400 MB gives 205/280/343/374 GB/s, and cuBLAS GEMV on 16k×16k gives 376 GB/s. Small transfers can't reach peak bandwidth on any kernel. So the honest efficiency score is **achieved GB/s ÷ ceiling at the same transfer size** ("size-matched efficiency").
- **Kernel-only timing where hosts interfere.** For cuSPARSELt (2:4) we also read GPU kernel durations from CUPTI traces with `torch.profiler`, because PyTorch's 2:4 wrapper spends about 1.3 ms on the host per call (§9).
- **Decoupling the speedup.** For a bandwidth-limited kernel:

  `speedup = (1 / effd) × (efficiency_DELTA4 / efficiency_cuBLAS)`, where the first term is the **format effect** and the second the **implementation effect**.

  The format effect is pure byte counting. The implementation effect is *measured*: cuBLAS is closed source, so we compare it as a black box through its achieved bandwidth, plus our own dense kernel on the same pipeline (§8.3).

---

## 8. Results: matrix-vector kernels

### 8.1 Random matrices at the paper's shapes: speedup over cuBLAS

These are i.i.d. sparse random bf16 matrices. "Ours" is the best variant; "v0" is the paper-faithful kernel.

| Shape (R × C) | 50 %: ours / v0 / **paper** | 70 %: ours / v0 / **paper** | 90 %: ours / **paper** |
|---|---|---|---|
| 4096 × 4096 | 1.40 / 1.40 / **1.59** | 2.08 / 2.08 / **2.36** | 4.13 / **4.00** |
| 4096 × 11008 | 1.49 / 1.29 / **1.39** | 2.21 / 2.07 / **2.18** | 4.27 / **4.36** |
| 11008 × 4096 | 1.39 / 1.25 / **1.33** | 2.10 / 1.96 / **2.07** | 4.17 / **3.87** |
| 12288 × 12288 | **1.50** / 1.43 / **1.30** | **2.36** / 2.22 / **1.96** | **5.10** / **4.36** |

Paper values are its Figures 5 and 7–10 (RTX 4090, fp16). We match or beat the paper on 3 of the 4 shapes. The exception is 4096 × 4096, where our DELTA4 transfer is only 20 MB and the MIG slice's bandwidth for small transfers is limited.

At 0 % sparsity, DELTA4 is 0.76–0.82× cuBLAS speed, against an ideal of 0.80× (it reads 1.25× the bytes).

### 8.2 Real Qwen3-8B Wanda weights (layer 17): speedup over cuBLAS

| Projection | Shape | 50 % | 60 % | 70 % |
|---|---|---|---|---|
| q_proj | 4096 × 4096 | 1.38 | 1.67 | 2.14 |
| k_proj | 1024 × 4096 | 1.56 | 1.80 | 2.18 |
| v_proj | 1024 × 4096 | 1.56 | 1.77 | 2.14 |
| o_proj | 4096 × 4096 | 1.40 | 1.69 | 2.14 |
| gate_proj | 12288 × 4096 | 1.38 | 1.67 | 2.19 |
| up_proj | 12288 × 4096 | 1.37 | 1.68 | 2.19 |
| down_proj | 4096 × 12288 | 1.43 | 1.70 | 2.13 |
| *ideal 1/effd* | | *1.60* | *2.00* | *2.65* |

Real pruned weights behave the same as random ones, as the padding analysis in §3 predicted.

### 8.3 Decoupled: format effect vs implementation effect

| Measurement | Value | Meaning |
|---|---|---|
| Our **dense** GEMV on the same pipeline ÷ cuBLAS | **0.93–1.00×** | Our engineering matches NVIDIA's on identical bytes |
| Same-pipeline DELTA4 ÷ our dense (50 %, large matrices) | 1.40–1.47× (ideal 1.60) | Format effect with engineering held constant |
| Extra time from index decoding (mode 2) | **+1 to +3 %** | The prefix sum is almost free, as the paper argues |
| Extra time from the `x[col]` gather (mode 3) | **≈ 0 %** | `x` stays in L1 or shared memory |

**Conclusion:** almost all of the speedup comes from the format storing fewer bytes. The kernel adds very little overhead.

### 8.4 Against cuSPARSE (CSR, 32-bit indices, bf16)

| Shape | cuSPARSE vs cuBLAS, 50 % / 70 % | DELTA4 v0 vs cuSPARSE, 50 % / 70 % |
|---|---|---|
| 4096 × 4096 | 0.72 / 1.05 | **1.94× / 1.98×** |
| 4096 × 11008 | 0.72 / 1.12 | **1.79× / 1.85×** |
| 11008 × 4096 | 0.69 / 1.07 | **1.81× / 1.83×** |

cuSPARSE is *slower than dense* at 50 % and only breaks even at 70 %. That's the paper's motivating problem, and it still exists on Blackwell. The paper reported a 2.8–13× advantage over cuSPARSE on the 4090. Ours is about 1.8–2×, so cuSPARSE in CUDA 13 is better than the version they tested.

### 8.5 How close to optimal are the kernels?

**Size-matched efficiency** (`summarize.py`): DELTA4 reaches **0.92–0.98** on medium and large matrices, against **0.96–1.01** for cuBLAS. On the small k/v matrices (1024 × 4096, about 20–30 µs) it reaches 0.72–0.87.

**Size sweep** (`bench_24.py overhead`: C = 4096, R from 256 to 32768, 50 %):

| R | cuBLAS (µs) | DELTA4 v0 | DELTA4 v1 | DELTA4 TMA | 2:4 kernel only |
|---|---|---|---|---|---|
| 1024 | 47.5 | 33.0 | 33.8 | 39.9 | 43.4 |
| 4096 | 122.9 | 88.1 | 92.2 | 97.3 | 77.3 |
| 16384 | 382.0 | 288.8 | 269.8 | 274.4 | 265.0 |
| 32768 | 737.6 | 506.9 | 502.8 | 506.7 | 465.8 |

- **Streaming bandwidth** (fitted slope): cuBLAS 380 GB/s, DELTA4 340–353 GB/s, 2:4 338 GB/s.
- **Large matrices:** DELTA4 streams at **≈ 91 % of cuBLAS's bandwidth**. That 9 % is the remaining kernel inefficiency, and it's why 50 % reaches about 1.47× instead of the ideal 1.60×.
- **Small matrices:** every kernel, cuBLAS included, pays a similar fixed cost of launch and ramp-up. That isn't specific to DELTA4.

**The TMA pipeline didn't win.** On `sm_120`, plain 16-byte loads with high occupancy already saturate the memory system. The persistent TMA kernel pays a fixed setup cost (loading `x`, starting the pipeline, a binary search for row ranges) of 1–10 µs, which it never earns back at batch 1. That is a genuine negative result: Hopper- and Blackwell-style async copies give no benefit for batch-1 sparse matrix-vector products here.

### 8.6 Quality vs memory: unstructured vs 2:4 (paper Figure 6)

| Model | Perplexity | Effective density |
|---|---|---|
| Wanda 60 % unstructured, DELTA4 | 16.05 | **0.50** |
| Wanda 2:4, native | 16.39 | 0.5625 |

At the same quality, unstructured pruning in DELTA4 needs **11 % less memory**. That confirms the direction of the paper's Figure 6 on Qwen3-8B. The gap is smaller than their Llama3-8B result (11.28 vs 23.58).

---

## 9. Results: real 2:4 sparsity at batch 1

The paper did **not** run 2:4 at batch 1. Its Appendix F assumes a 1.6× speedup. We measured it with **cuSPARSELt** (`torch.sparse.to_sparse_semi_structured`). PyTorch's CUTLASS 2:4 path only supports compute capability 8.x. The cuSPARSELt kernel that runs is `sm80_xmma_sparse_gemm_bf16…`, an Ampere-generation kernel, not a Blackwell-specific one.

**GPU kernel time only** (CUPTI), batch 1, layer 17. 2:4 uses the wanda-2of4 weights; DELTA4 uses wanda-50 (the same 50 % density).

| Layer | Dense (µs) | 2:4 (µs) | 2:4 speedup | DELTA4 (µs) | DELTA4 speedup | 2:4 speedup at batch 16 |
|---|---|---|---|---|---|---|
| q_proj 4096×4096 | 121.6 | 77.6 | **1.57** | 84.4 | 1.44 | 1.70 |
| k_proj 1024×4096 | 43.6 | 43.8 | **1.00** | 32.5 | **1.34** | 1.30 |
| v_proj 1024×4096 | 43.5 | 44.5 | **0.98** | 30.9 | **1.41** | 1.31 |
| o_proj 4096×4096 | 121.9 | 77.4 | 1.58 | 84.3 | 1.45 | 1.70 |
| gate_proj 12288×4096 | 297.2 | 222.1 | 1.34 | 215.2 | **1.38** | 1.52 |
| up_proj 12288×4096 | 297.2 | 221.9 | 1.34 | 216.6 | **1.37** | 1.53 |
| down_proj 4096×12288 | 295.1 | 221.8 | 1.33 | 207.2 | **1.42** | 1.51 |
| fused qkv 6144×4096 | 165.6 | 125.9 | 1.32 | 124.7 | **1.33** | 1.53 |
| fused gate+up 24576×4096 | 560.7 | 368.7 | **1.52** | 396.4 | 1.41 | 1.62 |

- **2:4 at batch 1 gets 0.98–1.58×, not 1.6×.** It gives nothing on small matrices, which matches the paper's own Appendix F remark that 2:4 is "often a slowdown" for small matrices.
- **DELTA4 (1.33–1.45×) beats real 2:4 on 6 of the 9 shapes**, despite storing 11 % more bytes (effd 0.625 vs 0.5625). It also has the better quality (§3).
- **2:4 is a batched format.** It improves with batch size, reaching 1.30–1.70× at batch 16. DELTA4 is a GEMV kernel, so batch 16 means 16 launches, and it loses there (0.10–0.34×). This is the same limitation the paper lists.
- **Host overhead.** Through PyTorch, every 2:4 call also spends about **1.3 ms on the host** (cuSPARSELt plan setup). Without CUDA graphs that makes it unusable for decoding. Event-timed, 2:4 was 0.03–0.34× dense speed.

---

## 10. Results: end-to-end decoding

**Setup.** Generate 100 tokens greedily from a one-token prompt ("The"), at batch 1, with the full Qwen3-8B on the GPU. DELTA4 replaces every decoder linear. The embedding and LM head stay dense, as Wanda doesn't prune them. The same model is run dense first, then converted.

**Two engineering steps were needed** (see §12):

1. **CUDA graphs.** Hugging Face eager decoding is limited by the CPU at about 23 tok/s, roughly 43 ms of Python and launch overhead per token, so the faster weights didn't show up. Each decoding step (forward pass, argmax, feeding the token back, advancing the position) is captured into **one CUDA graph** with a `StaticCache`. Dense and DELTA4 are both measured this way, so the comparison stays fair.
2. **Fused q/k/v and gate/up.** 7 kernel launches per layer become 4, and the transfers are larger, so they reach higher bandwidth.

| Model | Weights on GPU | Memory saving | Dense tok/s | DELTA4 fused tok/s | **Speedup** | Paper, Llama2-7B (memory / speed) |
|---|---|---|---|---|---|---|
| wanda-50 | 15.26 → 10.41 GiB | **1.47×** | 23.10 | 31.77 | **1.38×** | 1.53× / 1.48× |
| wanda-60 | 15.26 → 8.80 GiB | **1.73×** | 23.10 | 38.06 | **1.65×** | 1.90× / 1.79× |
| wanda-70 | 15.26 → 7.20 GiB | **2.12×** | 23.10 | 47.65 | **2.06×** | 2.42× / 2.27× |

Without fusion: 31.51 / 37.74 / 47.19 tok/s (1.36 / 1.63 / 2.04×). With HF eager decoding instead of CUDA graphs: only about 1.04–1.10×, because the CPU is the bottleneck.

**Sanity checks**

- **Dense** reads 15.14 GB per token (decoder linears + LM head; the embedding is only a lookup) at 23.1 tok/s, i.e. 350 GB/s, which is **94 % of peak**. The dense baseline is close to optimal.
- **DELTA4 at 50 %** reads 9.93 GB per token, so its limit is about 37.7 tok/s at 374 GB/s. We reach 31.8, i.e. 316 GB/s, which is **84 % of peak**. The DELTA4 matrix kernels stream at about 91 % of cuBLAS; the rest is lost in the many small per-layer kernels (norms, attention, k/v-sized matrices). See `FLOPS.md` §5.
- **Output:** fused DELTA4 produces **100 % identical greedy tokens** to dense, for all three models. Unfused wanda-50 diverges at token 2. That's harmless: a different summation order changes bf16 rounding, and greedy decoding then branches.

**Why end-to-end gains trail the paper.** Qwen3-8B's unpruned **LM head is 1.16 GiB** (vocabulary 151 936 × 4096 × 2 bytes) and is read every token. Llama2-7B's is about 0.25 GiB. At 70 %, the LM head is 19 % of the bytes read per token. The ideal end-to-end speedup is 14.1 GiB ÷ 6.0 GiB = 2.33×, and we reach 2.06× (88 %).

---

## 11. Run-to-run variance

We repeated every SpMV benchmark **3 times** (separate processes) and every end-to-end decode **5 times** (CUDA graph). The table shows mean ± standard deviation, from `summarize_repeats.py`.

| Measurement | Speedup over cuBLAS / dense |
|---|---|
| Random 12288×12288, 50 % / 70 % / 90 % | 1.50 ± 0.00 / 2.36 ± 0.00 / 5.10 ± 0.00 |
| Random 4096×11008, 50 % / 70 % / 90 % | 1.50 ± 0.00 / 2.20 ± 0.01 / 4.28 ± 0.00 |
| Qwen wanda-50, all 7 projections | 1.37–1.59, std ≤ 0.04 (largest on the 46 µs k/v layers) |
| Qwen wanda-70, all 7 projections | 2.12–2.19, std ≤ 0.02 |
| cuBLAS time itself | std ≤ 0.5 µs (≤ 1 %) |
| End to end, wanda-50 fused | dense 23.10 ± 0.00 → DELTA4 31.75 ± 0.01 tok/s, **1.37 ± 0.00×** |
| End to end, wanda-60 fused | 23.10 ± 0.00 → 38.07 ± 0.00 tok/s, **1.65 ± 0.00×** |
| End to end, wanda-70 fused | 23.10 ± 0.00 → 47.63 ± 0.01 tok/s, **2.06 ± 0.00×** |

All 5 end-to-end repeats produced the same tokens. Run-to-run noise is far below every difference this report draws conclusions from. The dedicated MIG slice, the L2 flush and median timing make the measurements very stable.

---

## 12. Bottlenecks we hit and how we solved them

In the order we hit them:

| # | Problem | Cause | Solution |
|---|---|---|---|
| 1 | No GPU on the login node; one command at a time on the GPU | Cluster design: GPU only through Slurm; one mailbox per hold job | All GPU work goes through `job`/`run`. Long multi-step runs are queued in `nohup` driver scripts (`sweep.sh`, `run_e2e.sh`, `run_repeats.sh`) on the login node, so they survive SSH disconnects |
| 2 | Loading the 16.4 GB model on the CPU failed on the default slice | Default hold job has only 16 GB RAM | Restarted the hold with `job 24`: 45 GB RAM on the same 24 GB GPU slice |
| 3 | Which calibration data? | Papers use the C4 *train* split, but nothing is trained | Used the C4 *validation* shard (40 MB); evaluated on WikiText-2 test, so there is no overlap |
| 4 | `torch.utils.cpp_extension` couldn't build | `ninja` missing | `pip install --user ninja`. The extension builds on the login node and runs on the GPU node |
| 5 | Loading pruned layers failed | transformers 5 saves one 16 GB `model.safetensors`, not shards with an index | Loader handles both layouts |
| 6 | Is the kernel *really* optimal against closed-source cuBLAS? | Can't inspect cuBLAS or cuSPARSE | Measured against the **hardware limit**: a streaming-read kernel gives the bandwidth ceiling, efficiency is computed per transfer size, and **ablation kernels** separate the format effect from the implementation effect (§7, §8.3) |
| 7 | Baseline fairness | `F.linear` and `torch.mv` differ; PyTorch CSR defaults to int64 indices | cuBLAS baseline = faster of both; cuSPARSE built with int32 indices |
| 8 | Unrealistically fast small matrices | Blackwell's large L2 cache would hold the weights | 512 MB L2 flush before every timed run |
| 9 | Encoder crash on some shapes | Delta array length not a multiple of 8 | Pad to a multiple of 32 elements plus a zero tail (also needed for TMA's 16-byte alignment) |
| 10 | TMA requires 16-byte aligned addresses and sizes | 4-bit deltas: 8 elements = 4 bytes only | Each warp's stream starts at a 32-element boundary (16 bytes of deltas, 64 bytes of values) and masks the extra elements |
| 11 | The tuned TMA kernel lost to the simple one | Fixed setup cost per block; plain loads already saturate the memory system on sm_120 | Kept all variants; automatic choice uses v0 (small) or v1 with L1 bypass (large). Reported as a finding |
| 12 | End-to-end speedup only 1.04× | HF eager decoding is CPU-bound (~43 ms per token of Python and launches) | Captured each decoding step as one **CUDA graph** with `StaticCache`, whose write position is a GPU tensor, so replays advance correctly. Used for dense too |
| 13 | **Fused run gave 0 % identical tokens** | Fused groups cached results keyed on the input's address and version; the allocator reused addresses, so stale outputs came back | Caught by the token-identity check. Fix: the first projection of each group (q, gate) always recomputes, and the others reuse that step's result. Afterwards 100 % identical. The bad run is kept as `e2e_buggy_fused.log` |
| 14 | Variable shadowing bug in `e2e.py` | The loop variable `n` overwrote the token count | Renamed |
| 15 | Nsight Compute blocked | `ERR_NVGPUCTRPERM`: GPU performance counters are admin-only on this cluster. Changing that is an admin action, so we didn't touch it | Counter-free analysis: size sweep with a linear fit (fixed overhead vs streaming bandwidth) and CUPTI kernel traces via `torch.profiler` (§8.5) |
| 16 | 2:4 looked 10–30× slower than dense | PyTorch's 2:4 wrapper does about 1.3 ms of host work per call (cuSPARSELt plan setup) | Measured GPU kernel time only via CUPTI traces; reported both numbers (§9) |
| 17 | CUTLASS 2:4 unavailable | PyTorch's CUTLASS 2:4 kernels only support compute capability 8.x | Used cuSPARSELt, the only real 2:4 path on sm_120 |

---

## 13. Conclusions: does the paper hold on Blackwell?

| Paper claim | On Blackwell + Qwen3-8B |
|---|---|
| DELTA4's effective density follows eq. 11 | ✅ Exact (0.625 at 50 %). Real Wanda weights need only 0.002 % padding |
| Faster than dense from about 20–30 % sparsity | ✅ Faster than cuBLAS from about 30 % (1.04–1.13× at 30 %) |
| 1.2–1.5× faster than dense at 50 % | ✅ **1.25–1.50×** on matrices, 1.38× end to end |
| Beats cuSPARSE, Sputnik and DASP | ✅ cuSPARSE beaten by **1.8–2.0×** (paper: 2.8–13×). Sputnik and DASP not tested |
| Index decoding is free because the kernel is bandwidth-limited | ✅ Decoding costs 1–3 %; the gather costs about 0 % |
| End to end: 1.5× less memory and 1.5× faster at 50 % | ✅ **1.47× less memory, 1.38× faster**; the gap comes from Qwen's large LM head |
| Unstructured + DELTA4 beats 2:4 on the quality/memory trade-off | ✅ Same perplexity with 11 % less memory (a smaller gap than Llama3) |
| 2:4 gets about 1.6× at batch 1 (assumed in Appendix F) | ⚠️ **Measured 0.98–1.58×**, with no speedup on small matrices. DELTA4 beats real 2:4 on 6 of 9 shapes |

Our additions on top of the paper:

1. The paper-faithful kernel already gives most of the gain. L1-bypassing loads add 0.07–0.2× on large matrices.
2. TMA and persistent pipelines don't help at batch 1 on sm_120.
3. At the bandwidth level our kernel engineering is on par with cuBLAS. The remaining 9 % is a slightly lower streaming rate on large matrices.

---

## 14. Limitations

- **One MIG slice** (about ¼ of the GPU, ~375 GB/s). Ratios should transfer to the full card; absolute numbers won't.
- **Only batch-1 decoding is accelerated.** Prompt processing and batched serving don't benefit, because DELTA4 is a matrix-vector kernel.
- **Quality is perplexity only.** No zero-shot task accuracy. At 60–70 %, Qwen3-8B loses a lot of quality without fine-tuning.
- **Sputnik and DASP** (two of the paper's baselines) weren't built or tested.
- **No hardware counters** (ncu blocked), so stall reasons and bank conflicts weren't inspected directly.
- **Kernel benchmarks** cover one decoder layer (17) of the real model; random matrices cover the other shapes.

---

## 15. How to reproduce

```bash
# `run -t SECS file.py` = our cluster's GPU launcher; elsewhere use `python3 file.py`
job 24                                                     # GPU slice with 45 GB RAM (cluster helper)
# prune with any Wanda implementation (not included); perplexities: results/perplexity/qwen3_8b/
cd ~/project/delta4
run -t 900  test_delta4.py                                 # correctness
run -t 3000 bench_spmv.py random                           # paper shapes (~5 min)
run -t 3000 bench_spmv.py qwen                             # real Qwen layers (~2 min)
run -t 2000 bench_24.py layers                             # real 2:4 vs DELTA4
run -t 2000 bench_24.py overhead                           # size sweep
python3 summarize.py                                       # size-matched efficiency table
run -t 1800 e2e.py /data/models/Qwen3-8B-wanda-50 100 --fused
./run_repeats.sh && python3 summarize_repeats.py           # variance
canceljob
```

The first run compiles the CUDA extension, which takes about 45 s; it is then cached in `/data/tmp/torch_ext/delta4`.

---

## 16. Possible next steps

1. **Prune or quantize the LM head**: it is now the largest single cost per token at high sparsity.
2. **DELTA4 with 8-bit values** (paper future work), to combine sparsity and quantization.
3. **A batch 2–16 kernel**, where each warp's decoded columns are reused across several input vectors. This would address the paper's main limitation.
4. **Close the last 9 % of streaming bandwidth** on large matrices: deeper register pipelining, or 2 rows per warp.
5. **Sputnik and DASP baselines**, and **zero-shot accuracy** (lm-eval-harness) of the pruned models.
6. **Full-GPU runs** (no MIG), if a full card becomes available.
