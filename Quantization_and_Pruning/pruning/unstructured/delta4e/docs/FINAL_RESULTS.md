# DELTA4-E — final results (all tests, exact numbers)

Consolidated from `docs/2_delta4e_tensorcore/DELTA4E.md` (§8.14 and earlier) and `docs/3_gemma4_31b/REPORT.md` (§11).
Date: 2026-11-22, updated 2026-11-25:
- the SpInfer comparison is corrected to GPU time (§4.1, from `docs/KERNEL_PROFILING.md`);
- Qwen3-8B end to end has been re-measured on the full card with v5 (§5).

Every number below is measured (none extrapolated) unless marked.

## 1. What was built
Lossless compressed format + GPU kernel for **pruned (sparse) LLM weights**: each nonzero is stored in 16 bits —
a 4-bit DELTA4 position delta (tiles of 64×64 with checkpoints) and a 12-bit value (sign, 4-bit index into a
15-exponent codebook, 7-bit mantissa); rare out-of-codebook values are exact patches. CUDA-core warps decode tiles into
shared memory while tensor-core warps multiply them (TMA + mbarrier pipeline on Blackwell). Current version: DELTA4-E v2
format (`Delta4EFast2(W, pair=2)`) with the v5 dual-tile consumer at batch ≥ 32. Output is bit-exact with respect to
the pruned weights.

## 2. Test setup
| Item | Value |
|---|---|
| GPU (final runs) | NVIDIA RTX PRO 6000 Blackwell, **full bare-metal card** (MIG off): 188 SMs, ~1.46 TB/s, 96 GB, sm_120 |
| GPU (earlier runs) | same card as a MIG 2g.48gb slice: 94 SMs, ~0.72 TB/s, 48 GB (marked "MIG") |
| Software | CUDA 13.3, PyTorch 2.14 (cu130), transformers 5.17 |
| Models | **Qwen3-8B** (36 layers) and **Gemma 4 31B** (60 layers: 50 sliding-window + 10 full-attention) |
| Pruning | Wanda, unstructured, per output row, **50 %** and **60 %** sparsity |
| Layers timed (kernels) | Qwen3-8B layer 17; Gemma 4 31B layer 28 (sliding) and 29 (full attention) |
| Matrices (fused as in inference) | Qwen: qkv 6144×4096, o 4096×4096, gate+up 24576×4096, down 4096×12288. Gemma: qkv 16384×5376, o 5376×8192, gate+up 43008×5376, down 5376×21504; full-attn qk 18432×5376, o 5376×16384 |
| Batch sizes | 1, 8, 16, 32, 64 tokens (kernels); 1, 4, 16, 32, 64 sequences (end to end) |
| Precision | Weights bf16 (stored losslessly compressed), activations bf16, **fp32 accumulation**, bf16 output. SpInfer / SpInfer-E / Flash-LLM: fp16 inputs (their kernels), fp32 accumulation. cuBLAS: bf16 `F.linear`. ZipGEMM: bf16 |
| Timing method | L2 cache flushed (512 MB memset) before every call, CUDA events, median of 40–100 calls; all methods in **one session** on the same card; best split-K / config per method and shape |
| End to end | Whole model, one decode step = one CUDA graph (`StaticCache`), B sequences, 64 greedy steps, median of 3; dense baseline = same checkpoint with cuBLAS (identical work) |

Baselines: **cuBLAS** (dense), **SpInfer** (EuroSys'25 best paper; bug-fixed, real weights), **SpInfer-E** (SpInfer +
our exponent codebook), **Flash-LLM** (VLDB'24; its harness uses random weights at the same sparsity), **ZipGEMM**
(ZipServ, ASPLOS'26; lossless *dense* BF16, run on the unpruned weights). SpInfer / SpInfer-E / Flash-LLM support
N ≥ 8 only. SpInfer cannot run matrices with a 64×64 tile of > 2,304 nonzeros (Qwen 50 % o_proj; several Gemma
attention matrices).

## 3. Tests run
| Test | Scope | Result |
|---|---|---|
| Correctness (unit) | every compiled config × edge-case matrices × B ∈ {1, 3, 8, 17, 64} vs fp32 | all pass |
| Bit-exactness (whole model) | Gemma 4 31B: all 240 fused matrices × 2 sparsities reconstructed through the kernel | 0 mismatching values (2 × 29.3 B weights) |
| Exponent statistics | all 252 Qwen / 410 Gemma decoder matrices | pruned: 8–21 (Qwen) / 8–15 (Gemma) exponents per matrix; Gemma needs 0 patches |
| Per-layer latency | 2 models × 2 sparsities × 4–6 matrices × 5 batches × 6 methods | §4, §6 |
| End to end | 2 models × 2 sparsities × 5 batches, dense vs compressed | §5, §7 |
| Profiling | Nsight Compute (full set) of all six kernels × 4 Qwen matrices × B = 1–64; Nsight Systems per call and per operation inside the model; SASS stall sampling of ours | `KERNEL_PROFILING.md`, DELTA4E.md §8.12–8.13 |
| Kernel experiments | v1 → v5 (+ v3, v4 rejected), 15+ rejected ideas, all measured | DELTA4E.md §5 |
| Perplexity | WikiText-2, dense / 50 % / 60 % | §8 |

## 4. Qwen3-8B, per layer, full card (latency in µs; ratio = their time / ours, > 1 = ours faster)

#### Qwen3-8B, Wanda 50 % (µs; ratio = their time / ours)

| Layer | B | **ours** | SpInfer | SpInfer-E | Flash-LLM | cuBLAS bf16 | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs cuBLAS |
|---|---|---|---|---|---|---|---|---|---|---|
| qkv | 1 | **38.9** | — | — | — | 65.5 | — | — | — | **1.68×** |
| qkv | 8 | **38.9** | 44.0 | 44.0 | 63.0 | 65.5 | **1.13×** | **1.13×** | **1.62×** | **1.68×** |
| qkv | 16 | **38.9** | 45.1 | 44.0 | 63.0 | 66.5 | **1.16×** | **1.13×** | **1.62×** | **1.71×** |
| qkv | 32 | **41.0** | 46.1 | 45.0 | 66.0 | 61.4 | **1.12×** | **1.10×** | **1.61×** | **1.50×** |
| qkv | 64 | **43.0** | 52.2 | 50.2 | 63.0 | 65.5 | **1.21×** | **1.17×** | **1.47×** | **1.52×** |
| o | 1 | **30.7** | — | — | — | 49.2 | — | — | — | **1.60×** |
| o | 8 | **30.7** | — | — | 53.0 | 43.0 | — | — | **1.73×** | **1.40×** |
| o | 16 | **30.7** | — | — | 53.0 | 43.0 | — | — | **1.73×** | **1.40×** |
| o | 32 | **31.7** | — | — | 54.0 | 45.1 | — | — | **1.70×** | **1.42×** |
| o | 64 | **32.8** | — | — | 49.0 | 45.1 | — | — | **1.49×** | **1.38×** |
| gateup | 1 | **108.5** | — | — | — | 169.0 | — | — | — | **1.56×** |
| gateup | 8 | **108.5** | 129.0 | 107.5 | 205.0 | 194.6 | **1.19×** | **0.99×** | **1.89×** | **1.79×** |
| gateup | 16 | **110.6** | 130.0 | 108.5 | 205.0 | 195.6 | **1.18×** | **0.98×** | **1.85×** | **1.77×** |
| gateup | 32 | **111.6** | 132.1 | 112.6 | 208.0 | 198.7 | **1.18×** | **1.01×** | **1.86×** | **1.78×** |
| gateup | 64 | **116.7** | 142.3 | 130.0 | 209.0 | 198.7 | **1.22×** | **1.11×** | **1.79×** | **1.70×** |
| down | 1 | **63.5** | — | — | — | 103.4 | — | — | — | **1.63×** |
| down | 8 | **63.5** | 74.8 | 73.7 | 115.0 | 104.4 | **1.18×** | **1.16×** | **1.81×** | **1.64×** |
| down | 16 | **63.5** | 75.8 | 72.7 | 115.0 | 104.4 | **1.19×** | **1.14×** | **1.81×** | **1.64×** |
| down | 32 | **65.5** | 75.8 | 73.7 | 117.0 | 107.5 | **1.16×** | **1.13×** | **1.79×** | **1.64×** |
| down | 64 | **66.5** | 78.8 | 78.8 | 113.0 | 118.8 | **1.18×** | **1.18×** | **1.70×** | **1.79×** |

#### Qwen3-8B, Wanda 60 % (µs; ratio = their time / ours)

| Layer | B | **ours** | SpInfer | SpInfer-E | Flash-LLM | cuBLAS bf16 | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs cuBLAS |
|---|---|---|---|---|---|---|---|---|---|---|
| qkv | 1 | **34.8** | — | — | — | 65.5 | — | — | — | **1.88×** |
| qkv | 8 | **34.8** | 42.0 | 43.0 | 56.0 | 64.5 | **1.21×** | **1.24×** | **1.61×** | **1.85×** |
| qkv | 16 | **34.8** | 43.0 | 43.0 | 57.0 | 66.6 | **1.24×** | **1.24×** | **1.64×** | **1.91×** |
| qkv | 32 | **36.9** | 44.0 | 44.0 | 57.0 | 60.4 | **1.19×** | **1.19×** | **1.54×** | **1.64×** |
| qkv | 64 | **38.9** | 51.2 | 48.1 | 55.0 | 65.5 | **1.32×** | **1.24×** | **1.41×** | **1.68×** |
| o | 1 | **27.6** | — | — | — | 49.2 | — | — | — | **1.78×** |
| o | 8 | **28.6** | 38.9 | 35.8 | 46.0 | 43.0 | **1.36×** | **1.25×** | **1.61×** | **1.50×** |
| o | 16 | **28.6** | 38.9 | 36.9 | 46.0 | 43.0 | **1.36×** | **1.29×** | **1.61×** | **1.50×** |
| o | 32 | **28.6** | 39.9 | 36.9 | 47.0 | 45.1 | **1.40×** | **1.29×** | **1.64×** | **1.58×** |
| o | 64 | **30.7** | 42.0 | 39.9 | 43.0 | 45.1 | **1.37×** | **1.30×** | **1.40×** | **1.47×** |
| gateup | 1 | **92.2** | — | — | — | 168.9 | — | — | — | **1.83×** |
| gateup | 8 | **92.2** | 106.5 | 95.2 | 172.0 | 194.6 | **1.16×** | **1.03×** | **1.87×** | **2.11×** |
| gateup | 16 | **94.2** | 107.5 | 95.3 | 174.0 | 196.6 | **1.14×** | **1.01×** | **1.85×** | **2.09×** |
| gateup | 32 | **98.3** | 111.6 | 101.4 | 176.0 | 198.7 | **1.14×** | **1.03×** | **1.79×** | **2.02×** |
| gateup | 64 | **104.4** | 123.9 | 119.8 | 177.0 | 199.7 | **1.19×** | **1.15×** | **1.70×** | **1.91×** |
| down | 1 | **53.2** | — | — | — | 103.5 | — | — | — | **1.95×** |
| down | 8 | **53.2** | 69.6 | 69.6 | 94.0 | 104.4 | **1.31×** | **1.31×** | **1.77×** | **1.96×** |
| down | 16 | **55.3** | 70.7 | 69.6 | 94.0 | 104.4 | **1.28×** | **1.26×** | **1.70×** | **1.89×** |
| down | 32 | **57.3** | 71.7 | 70.7 | 95.0 | 107.5 | **1.25×** | **1.23×** | **1.66×** | **1.88×** |
| down | 64 | **59.4** | 73.7 | 74.8 | 94.0 | 117.8 | **1.24×** | **1.26×** | **1.58×** | **1.98×** |

#### Qwen3-8B, ZipGEMM (lossless dense, on the dense weights) vs cuBLAS bf16, and ours on 50 % / 60 % pruned weights (µs)

| Layer | B | ZipGEMM (dense) | cuBLAS bf16 | ZipGEMM vs cuBLAS | ours 50 % | ours 60 % | ours 50 % vs ZipGEMM | ours 60 % vs ZipGEMM |
|---|---|---|---|---|---|---|---|---|
| qkv | 1 | 57.0 | 65.5 | **1.15×** | 38.9 | 34.8 | **1.47×** | **1.64×** |
| qkv | 8 | 56.4 | 65.5 | **1.16×** | 38.9 | 34.8 | **1.45×** | **1.62×** |
| qkv | 16 | 56.7 | 66.5 | **1.17×** | 38.9 | 34.8 | **1.46×** | **1.63×** |
| qkv | 32 | 57.3 | 61.4 | **1.07×** | 41.0 | 36.9 | **1.40×** | **1.55×** |
| qkv | 64 | 59.1 | 65.5 | **1.11×** | 43.0 | 38.9 | **1.37×** | **1.52×** |
| o | 1 | 51.3 | 49.2 | **0.96×** | 30.7 | 27.6 | **1.67×** | **1.86×** |
| o | 8 | 51.0 | 43.0 | **0.84×** | 30.7 | 28.6 | **1.66×** | **1.78×** |
| o | 16 | 51.4 | 43.0 | **0.84×** | 30.7 | 28.6 | **1.67×** | **1.80×** |
| o | 32 | 51.8 | 45.1 | **0.87×** | 31.7 | 28.6 | **1.63×** | **1.81×** |
| o | 64 | 52.8 | 45.1 | **0.85×** | 32.8 | 30.7 | **1.61×** | **1.72×** |
| gateup | 1 | 165.3 | 169.0 | **1.02×** | 108.5 | 92.2 | **1.52×** | **1.79×** |
| gateup | 8 | 166.2 | 194.6 | **1.17×** | 108.5 | 92.2 | **1.53×** | **1.80×** |
| gateup | 16 | 167.8 | 195.6 | **1.17×** | 110.6 | 94.2 | **1.52×** | **1.78×** |
| gateup | 32 | 161.7 | 198.7 | **1.23×** | 111.6 | 98.3 | **1.45×** | **1.64×** |
| gateup | 64 | 168.6 | 198.7 | **1.18×** | 116.7 | 104.4 | **1.44×** | **1.61×** |
| down | 1 | 102.4 | 103.4 | **1.01×** | 63.5 | 53.2 | **1.61×** | **1.92×** |
| down | 8 | 102.5 | 104.4 | **1.02×** | 63.5 | 53.2 | **1.61×** | **1.93×** |
| down | 16 | 103.9 | 104.4 | **1.00×** | 63.5 | 55.3 | **1.64×** | **1.88×** |
| down | 32 | 105.5 | 107.5 | **1.02×** | 65.5 | 57.3 | **1.61×** | **1.84×** |
| down | 64 | 110.4 | 118.8 | **1.08×** | 66.5 | 59.4 | **1.66×** | **1.86×** |


#### Qwen3-8B, whole decoder layer (sum of qkv + o + gate+up + down), their total / our total
| Wanda | B | ours total µs | vs cuBLAS | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs ZipGEMM (dense) |
|---|---|---|---|---|---|---|---|
| 50 % | 1 | 241.6 | 1.60× | — | — | — | 1.56× |
| 50 % | 8 | 241.6 | 1.69× | 1.17×* | 1.07×* | 1.80× | 1.56× |
| 50 % | 16 | 243.7 | 1.68× | 1.18×* | 1.06×* | 1.79× | 1.56× |
| 50 % | 32 | 249.8 | 1.65× | 1.16×* | 1.06×* | 1.78× | 1.51× |
| 50 % | 64 | 259.0 | 1.65× | 1.21×* | 1.15×* | 1.68× | 1.51× |
| 60 % | 1 | 207.8 | 1.86× | — | — | — | 1.81× |
| 60 % | 8 | 208.8 | 1.95× | 1.23× | 1.17× | 1.76× | 1.80× |
| 60 % | 16 | 212.9 | 1.93× | 1.22× | 1.15× | 1.74× | 1.78× |
| 60 % | 32 | 221.1 | 1.86× | 1.21× | 1.14× | 1.70× | 1.70× |
| 60 % | 64 | 233.4 | 1.83× | 1.25× | 1.21× | 1.58× | 1.67× |
\* 50 %: o_proj excluded on both sides (SpInfer cannot run it).

The tables above time each call with CUDA events, so they include host launch overhead: ~14 µs per call for ours,
~38 µs for SpInfer, whose API calls `cudaFuncSetAttribute` every call. §4.1 gives GPU time only.

### 4.1 GPU time only (Nsight Compute; correction to the SpInfer and SpInfer-E columns)
Sum of the main kernels over the matrices both libraries ran; ratio = theirs / ours, > 1 = ours faster.
On this GPU the ncu kernel times match the kernels' measured time inside the running model: ours within ~6 % on every
matrix (`KERNEL_PROFILING.md` §7). So these are the ratios to quote. Source: `KERNEL_PROFILING.md` §4.

| Wanda | B | vs cuBLAS | vs SpInfer | vs SpInfer-E | vs ZipGEMM (dense) |
|---|---|---|---|---|---|
| 50 % | 1 | 1.47× (qkv + down) | — | — | 1.55× |
| 50 % | 8 | 1.52× | 0.99×\* | 0.96×\* | 1.56× |
| 50 % | 16 | 1.46× | 0.95×\* | 0.92×\* | 1.46× |
| 50 % | 32 | 1.40× | 0.91×\* | 0.89×\* | 1.41× |
| 50 % | 64 | 1.36× | 0.94×\* | 1.00×\* | 1.43× |
| 60 % | 1 | 1.94× (qkv + down) | — | — | 1.81× |
| 60 % | 8 | 1.73× | 1.00× | 1.04× | 1.78× |
| 60 % | 16 | 1.54× | 0.91× | 0.91× | 1.56× |
| 60 % | 32 | 1.49× | 0.88× | 0.91× | 1.50× |
| 60 % | 64 | 1.45× | 0.95× | 1.03× | 1.53× |

**What changes**
- vs SpInfer and SpInfer-E it is a **tie at B = 8**, and SpInfer is **5–12 % faster at B = 16–64**.
- The 1.16–1.25× above is host overhead, which CUDA graphs remove in real inference.
- Ours still wins down at 60 % (B = 8: 1.23×) and is the only kernel of the three that runs batch 1 and the 50 % o_proj
  matrix.

**What stays**
- vs cuBLAS, ZipGEMM and Flash-LLM (1.3–1.9× per matrix, `KERNEL_PROFILING.md` §5) ours is clearly faster on GPU time
  too.
- Inside the model, the four matrices are 1.53–1.69× (50 %) and 1.67–1.78× (60 %) faster than cuBLAS
  (`KERNEL_PROFILING.md` §6).

## 5. Qwen3-8B, end to end (ms per decode step, tokens/s)
Full card, current version (v2 format + v5), 2026-11-25 (`delta4/profile/e2e/out/e2e_tc_{50,60}.log`):

| Model | B=1 | B=4 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| dense bf16 | 14.16 ms (70.6) | 15.17 ms (263.7) | 16.59 ms (964.6) | 19.04 ms (1681) | 22.28 ms (2872) |
| DELTA4-E 50 % | 10.39 ms (96.3) **1.36×** | 11.02 ms (362.9) **1.38×** | 12.35 ms (1296) **1.34×** | 13.85 ms (2310) **1.37×** | 17.65 ms (3626) **1.26×** |
| DELTA4-E 60 % | 9.54 ms (104.8) **1.49×** | 10.16 ms (393.7) **1.49×** | 11.76 ms (1360) **1.40×** | 13.36 ms (2396) **1.40×** | 16.99 ms (3766) **1.28×** |

The 60 % speed-ups are against the dense run in the 60 % log: 14.17 / 15.17 / 16.48 / 18.73 / 21.69 ms.

The full card has twice the MIG slice's bandwidth. The linear layers therefore take a smaller share of the step, and
the end-to-end gain is lower than on the slice. Per operation inside the model:
- At B = 1 the four sparse matrices go from 72 % of the dense step to 64 % of ours.
- Norms, lm_head (kept dense), attention and the KV-cache copy are unchanged (`KERNEL_PROFILING.md` §6).

Earlier run on a MIG 2g.48gb slice (v2 kernels before v5):
| Model | B=1 | B=4 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| dense bf16 | 23.47 ms (42.6) | 25.27 ms (158.3) | 28.20 ms (567.3) | 31.55 ms (1014) | 37.54 ms (1705) |
| DELTA4-E 50 % | 16.02 ms (62.4) **1.46×** | 17.06 ms (234.5) **1.48×** | 19.59 ms (816.8) **1.44×** | 23.09 ms (1386) **1.37×** | 30.43 ms (2104) **1.23×** |
| DELTA4-E 60 % | 13.93 ms (71.8) **1.68×** | 14.72 ms (271.7) **1.72×** | 18.54 ms (863.2) **1.53×** | 22.17 ms (1443) **1.43×** | 29.65 ms (2158) **1.27×** |
Weights 15.26 GiB → 8.88 GiB (50 %, 1.72× smaller) / 7.59 GiB (60 %, 2.01×).

## 6. Gemma 4 31B, per layer, full card
Whole decoder layer (sum of its matmuls; sliding-window layer 28 / full-attention layer 29), their total / our total:
| Wanda | Layer | B | ours total µs | vs cuBLAS | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs ZipGEMM (dense) |
|---|---|---|---|---|---|---|---|---|
| 50 % | sliding | 1 | 486.4 | 1.61× | — | — | — | 1.48× |
| 50 % | sliding | 8 | 487.4 | 1.78× | 1.21×* | 1.06×* | 1.82× | 1.47× |
| 50 % | sliding | 16 | 493.6 | 1.77× | 1.19×* | 1.03×* | 1.80× | 1.45× |
| 50 % | sliding | 32 | 504.9 | 1.77× | 1.17×* | 1.01×* | 1.77× | 1.46× |
| 50 % | sliding | 64 | 527.4 | 1.70× | 1.19×* | 1.09×* | 1.70× | 1.44× |
| 50 % | full | 1 | 533.5 | 1.60× | — | — | — | 1.51× |
| 50 % | full | 8 | 534.5 | 1.80× | 1.19×* | 1.06×* | 1.84× | 1.50× |
| 50 % | full | 16 | 544.7 | 1.78× | 1.17×* | 1.03×* | 1.81× | 1.48× |
| 50 % | full | 32 | 555.0 | 1.78× | 1.16×* | 1.01×* | 1.79× | 1.52× |
| 50 % | full | 64 | 580.7 | 1.71× | 1.19×* | 1.09×* | 1.71× | 1.50× |
| 60 % | sliding | 1 | 406.6 | 1.92× | — | — | — | 1.77× |
| 60 % | sliding | 8 | 408.6 | 2.12× | 1.21×* | 1.13×* | 1.81× | 1.75× |
| 60 % | sliding | 16 | 432.2 | 2.03× | 1.15×* | 1.05×* | 1.72× | 1.66× |
| 60 % | sliding | 32 | 449.6 | 1.99× | 1.12×* | 1.03×* | 1.67× | 1.64× |
| 60 % | sliding | 64 | 477.2 | 1.88× | 1.15×* | 1.10×* | 1.56× | 1.60× |
| 60 % | full | 1 | 454.7 | 1.88× | — | — | — | 1.77× |
| 60 % | full | 8 | 455.7 | 2.11× | 1.21×* | 1.10×* | 1.82× | 1.76× |
| 60 % | full | 16 | 482.3 | 2.01× | 1.14×* | 1.01×* | 1.72× | 1.67× |
| 60 % | full | 32 | 498.8 | 1.98× | 1.11×* | 1.00×* | 1.68× | 1.69× |
| 60 % | full | 64 | 528.4 | 1.88× | 1.16×* | 1.12×* | 1.57× | 1.65× |
\* only the matrices SpInfer / SpInfer-E can run, on both sides. Per-matrix latencies: `docs/3_gemma4_31b/REPORT.md` §11.1
(e.g. gate+up 50 %: ours 206.8 / 213.0 / 219.1 / 233.5 µs at B = 8 / 16 / 32 / 64 vs SpInfer 248.8 / 249.9 / 250.9 / 272.4).
The one place ours loses: 60 % full-attention qk at B = 8–32 vs SpInfer-E (0.97–0.99×).

**Caveat:** the Gemma SpInfer / SpInfer-E / Flash-LLM columns use the same CUDA-event timing as §4, including host launch
overhead. They have not been re-measured on GPU time. On Qwen, the same method overstated ours vs SpInfer by ~15–25
points (§4.1), so treat the Gemma SpInfer ratios as an upper bound. The cuBLAS and ZipGEMM columns are not affected in
the same way, because on Qwen they kept a clear lead on GPU time.

## 7. Gemma 4 31B, end to end, full card, full depth (60 layers; ms per decode step, tokens/s)
| Model | B=1 | B=4 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| dense bf16 (cuBLAS) | 50.78 ms (19.7) | 52.99 ms (75.5) | 59.34 ms (270) | 65.77 ms (487) | 77.37 ms (827) |
| DELTA4-E 50 % | 34.49 ms (29.0) **1.47×** | 35.72 ms (112) **1.48×** | 41.12 ms (389) **1.44×** | 48.27 ms (663) **1.36×** | 62.35 ms (1026) **1.24×** |
| DELTA4-E 60 % | 30.63 ms (32.7) **1.66×** | 31.87 ms (126) **1.66×** | 39.31 ms (407) **1.51×** | 46.34 ms (691) **1.42×** | 60.21 ms (1063) **1.28×** |
Decoder weights 54.55 GiB → 27.68 GiB (50 %) / 22.24 GiB (60 %). On a 48 GB MIG slice only the compressed model fits.

## 8. Accuracy and compression
| | Qwen3-8B | Gemma 4 31B |
|---|---|---|
| WikiText-2 perplexity dense / 50 % / 60 % | 9.73 / 11.37 / 16.05 | 5.336 / 6.681 / 10.197 |
| Bytes vs dense bf16 (50 % / 60 %) | 0.507 / 0.406 | 0.507 / 0.407 |
| Exponents per pruned matrix | 8–21 (11 of 252 need patches, ≤ 0.003 % of values) | 8–15 (0 patches) |
| Our kernel vs pruned weights | bit-exact | bit-exact (0 of 29.3 B values differ) |
The perplexity increase is from pruning (Wanda); DELTA4-E adds no error on top of it.

## 9. Summary
| | Qwen3-8B (full card) | Gemma 4 31B (full card) |
|---|---|---|
| Whole layer vs cuBLAS, B = 1–64 (GPU time) | 1.36–1.73× (ncu); 1.53–1.78× inside the model | not re-measured on GPU time (timed: 1.60–2.12×) |
| Whole layer vs SpInfer, B = 8–64 (GPU time) | 0.88–1.00×: tie at B = 8, SpInfer 5–12 % faster at B ≥ 16 | not re-measured on GPU time (timed: 1.11–1.21×, includes host overhead) |
| Whole layer vs SpInfer-E, B = 8–64 (GPU time) | 0.89–1.04× | not re-measured (timed: 1.00–1.13×) |
| Whole layer vs Flash-LLM, B = 8–64 | 1.51–1.78× (nsys per call) | 1.56–1.84× (timed) |
| Whole layer vs ZipGEMM (dense), B = 1–64 (GPU time) | 1.41–1.81× (ncu) | timed: 1.44–1.77× |
| End to end vs dense, B = 1 / 64 | 1.36 / 1.26× (50 %), 1.49 / 1.28× (60 %), full card, v5 | 1.47 / 1.24× (50 %), 1.66 / 1.28× (60 %) |
| Weight memory | 1.72× / 2.01× smaller | 1.97× / 2.45× smaller (decoder linears) |

Not yet measured:
- SpInfer / Flash-LLM inside the model (end-to-end tokens/s);
- Gemma per-layer comparison on GPU time (ncu).
