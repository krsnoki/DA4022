# DELTA4 on tensor cores: batched sparse decoding (batch 1–64)

> **Reference spec:** `DELTA4E.md` (this folder: formats, kernels, results). This file is the chronological
> development log. Run logs: `delta4/logs/2_tensorcore/`.

**Goal.** The original DELTA4 kernel (`../1_delta4_batch1/REPORT.md`) only helps at batch 1: it is a matrix–vector
kernel on CUDA cores, and at batch 16 it falls to 0.10–0.34× of dense. This extension keeps
weights compressed in GPU memory (DRAM), expands each tile on the fly in shared memory with
CUDA cores, and multiplies it on tensor cores. Target: beat dense cuBLAS for **batch 1–64**
(single-user decoding, speculative-decoding verification, small-batch serving), losslessly.

Hardware for everything below: RTX PRO 6000 Blackwell, **MIG 2g.48gb slice (94 SMs, sm_120)**,
measured dense streaming ≈ 685 GB/s. Weights: real Wanda-pruned Qwen3-8B, decoder layer 17.
Timing: L2 flushed before every run, median of 50–100 runs, cuBLAS via `F.linear` (what
Hugging Face / vLLM call), our kernels autotuned per shape and batch.

Code: `delta4/d4tc.py` (formats + all kernels), `test_d4tc.py` (correctness, `E` for DELTA4-E),
`bench_d4tc.py`, `bench_d4e.py` (speed), `ablate_*.py` (where the time goes), `exp_stats.py`.

---

## 1. Formats

### 1.1 Tiled DELTA4
DELTA4 decodes a row from its start (each column = prefix sum of all earlier deltas), so it
cannot be read tile by tile. Tiled DELTA4 fixes that:

- The matrix is cut into **64×64 tiles** (tile-major: row block, then k chunk).
- Inside a tile, nonzeros are **linearised** as `pos = row*64 + col` and stored exactly like
  DELTA4: 4-bit deltas of `pos` (gap > 16 → explicit zero padding), bf16 values.
- **Checkpoints**: 16 × int16 per tile = position before element 256·s, so every 256-element
  step decodes independently (one warp, one 5-step shuffle prefix sum).
- Blob per tile: `[32 B checkpoints][npad × bf16 values][npad × 4-bit deltas]`, 16-byte aligned;
  `toff[t]` = offset of tile t.

Effective density (bytes ÷ dense bytes) at 50 %: **0.634** (row-wise DELTA4: 0.625).

### 1.2 DELTA4-E: lossless exponent codebook (new)
Wanda keeps the larger-magnitude weights, and the survivors use very few bf16 exponents
(`exp_stats.py`, layer 17, all 7 projections):

| Sparsity | Distinct exponents per layer | Exponent entropy | Max distinct per 64×64 tile | Covered by a 16-entry codebook |
|---|---|---|---|---|
| 50 % | 11 | 1.42–1.72 bits | 8–11 | 100 % |
| 60 % | 10–11 | 1.37–1.66 bits | 8–10 | 100 % |
| 70 % | 10–11 | 1.29–1.64 bits | 8–10 | 100 % |

So every value fits **exactly** in sign (1) + exponent index (4) + mantissa (7) = 12 bits, and
with the 4-bit delta each element is **one 16-bit word**:
`[delta-1 : 4][sign : 1][exponent index : 4][mantissa : 7]`, plus a 16-entry table per matrix
(entry 0 = exponent 0, so padding decodes to +0). Lossless: results are bit-identical to
tiled DELTA4 (checked in `test_d4tc.py E`).

| Sparsity | Dense | Tiled DELTA4 | **DELTA4-E** | Ideal speedup DELTA4 → DELTA4-E |
|---|---|---|---|---|
| 50 % | 1.00 | 0.634 | **0.505** | 1.58× → **1.98×** |
| 60 % | 1.00 | 0.50 | **0.40** | 2.0× → 2.5× |
| 70 % | 1.00 | 0.38 | **0.31** | 2.6× → 3.3× |

---

## 2. Kernels (all in `d4tc.py`)

| Family | cfg | Idea | Best for |
|---|---|---|---|
| Split-K tiled | `NF·100 + S·10 + W8` | 64 rows × 8·NF tokens per CTA, cp.async S-stage ring, all warps expand then all warps mma | DELTA4, batch 64 (`821`, k-split 6–8) |
| Warp-specialized | `10000 + …` | 4 producer warps expand, 8 consumer warps mma, named-barrier hand-off | never best (see §4) |
| **Persistent TMA stream** | `20000 + …` (DELTA4), `30000 + …` (DELTA4-E) | one persistent CTA per slot streams one contiguous run of tiles; **one TMA bulk copy per compressed tile** + mbarrier; X tile by cp.async; per-warp software pipeline: expand tile i+1 (CUDA cores) ‖ mma tile i (tensor cores) | batch 1–32 (and 64 for DELTA4-E) |

Common pieces: dense 64×64 bf16 tile in shared memory (double-buffered, re-zeroed after use),
`ldmatrix` + `mma.sync.m16n8k16` bf16 → fp32, weights as the M operand so batch maps to N
(minimum 8), fp32 atomics when a row block is split between CTAs.

Blackwell (sm_120) features used: TMA bulk copies (`cp.async.bulk`) with mbarrier tx-count,
L2 evict-first cache policy for weights. Not available on sm_120: `wgmma` (Hopper) and
`tcgen05`/TMEM (sm_100 only); tensor cores here are the warp-synchronous `mma.sync`, so
CUDA-core/tensor-core overlap comes from software pipelining and multiple CTAs per SM.

---

## 3. Results

### 3.1 Speedup over cuBLAS, Wanda 50 % (best of DELTA4 / DELTA4-E kernels)

Cells = best kernel's speedup over cuBLAS `F.linear`; **ᴱ = DELTA4-E** (lossless 12-bit values) was the faster format, otherwise tiled DELTA4. Raw logs: `delta4/bench_d4e_{50,60,70}_final.log` (kernel choice per cell inside).

| Layer | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|---|---|
| q_proj 4096x4096 | **1.44×**ᴱ | **1.49×**ᴱ | **1.46×**ᴱ | **1.44×**ᴱ | **1.44×**ᴱ | **1.32×**ᴱ | **1.04×** |
| k_proj 1024x4096 | **1.50×**ᴱ | **1.21×**ᴱ | **1.21×**ᴱ | **1.25×**ᴱ | **1.25×**ᴱ | **1.12×**ᴱ | **1.00×**ᴱ |
| fused qkv 6144x4096 | **1.45×**ᴱ | **1.47×**ᴱ | **1.50×**ᴱ | **1.50×**ᴱ | **1.49×**ᴱ | **1.44×**ᴱ | **1.14×**ᴱ |
| o_proj 4096x4096 | **1.40×**ᴱ | **1.44×**ᴱ | **1.44×**ᴱ | **1.44×**ᴱ | **1.44×**ᴱ | **1.32×**ᴱ | **1.06×** |
| fused gate+up 24576x4096 | **1.34×** | **1.52×** | **1.52×** | **1.52×** | **1.49×** | **1.42×** | **1.28×** |
| down_proj 4096x12288 | **1.36×**ᴱ | **1.69×**ᴱ | **1.68×**ᴱ | **1.68×**ᴱ | **1.66×**ᴱ | **1.53×**ᴱ | **1.35×** |

Before the layout swizzle (`bench_d4e_50_v4.log`) batch ≤ 16 on the MLP layers was higher: down_proj 1.79–1.81×, gate+up 1.63–1.65× (DELTA4-E); the swizzle trades a few percent at small batch for +0.05–0.12× at batch 64 (see §4, row 7).

### 3.2 Wanda 60 % and 70 %

**60 %** (perplexity 16.05)

| Layer | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|---|---|
| q_proj 4096x4096 | **1.87×**ᴱ | **1.83×**ᴱ | **1.83×**ᴱ | **1.79×**ᴱ | **1.74×**ᴱ | **1.61×**ᴱ | **1.22×**ᴱ |
| k_proj 1024x4096 | **1.60×**ᴱ | **1.40×**ᴱ | **1.33×**ᴱ | **1.45×**ᴱ | **1.38×**ᴱ | **1.23×**ᴱ | **1.04×**ᴱ |
| fused qkv 6144x4096 | **1.83×**ᴱ | **1.86×**ᴱ | **1.83×**ᴱ | **1.84×**ᴱ | **1.73×**ᴱ | **1.67×**ᴱ | **1.27×**ᴱ |
| o_proj 4096x4096 | **1.69×**ᴱ | **1.66×**ᴱ | **1.66×**ᴱ | **1.62×**ᴱ | **1.59×**ᴱ | **1.54×**ᴱ | **1.18×**ᴱ |
| fused gate+up 24576x4096 | **1.81×**ᴱ | **2.04×**ᴱ | **2.03×**ᴱ | **2.04×**ᴱ | **1.75×** | **1.66×** | **1.42×** |
| down_proj 4096x12288 | **1.79×**ᴱ | **2.23×**ᴱ | **2.23×**ᴱ | **2.23×**ᴱ | **2.03×**ᴱ | **1.79×**ᴱ | **1.51×** |

**70 %** (perplexity 64.75: quality collapses on Qwen3-8B without fine-tuning; shown for the systems trend)

| Layer | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|---|---|
| q_proj 4096x4096 | **1.97×**ᴱ | **1.98×**ᴱ | **1.98×**ᴱ | **2.00×**ᴱ | **2.00×**ᴱ | **1.68×** | **1.27×**ᴱ |
| k_proj 1024x4096 | **1.89×**ᴱ | **1.67×**ᴱ | **1.53×**ᴱ | **1.50×**ᴱ | **1.47×**ᴱ | **1.27×**ᴱ | **1.16×**ᴱ |
| fused qkv 6144x4096 | **2.08×**ᴱ | **2.11×**ᴱ | **2.06×**ᴱ | **2.06×**ᴱ | **2.08×**ᴱ | **1.76×** | **1.33×**ᴱ |
| o_proj 4096x4096 | **1.97×**ᴱ | **1.98×**ᴱ | **1.94×**ᴱ | **2.00×**ᴱ | **1.83×** | **1.68×** | **1.26×**ᴱ |
| fused gate+up 24576x4096 | **2.06×**ᴱ | **2.32×**ᴱ | **2.33×**ᴱ | **2.34×**ᴱ | **2.19×**ᴱ | **1.75×** | **1.53×** |
| down_proj 4096x12288 | **2.09×**ᴱ | **2.58×**ᴱ | **2.58×**ᴱ | **2.55×**ᴱ | **2.46×**ᴱ | **1.95×** | **1.59×** |

---

## 4. How we got there (bottlenecks, in order)

| # | Version | Symptom | Measured cause | Fix |
|---|---|---|---|---|
| 1 | per-row restarted deltas inside tiles | 0.3–1.0× everywhere; only 240–310 GB/s | expansion = one warp prefix sum per 64-column row piece: long serial shuffle chains | linearised tile positions + 256-element checkpoints (4× fewer prefix sums, vector loads) → 1.3–1.4× at batch ≤ 16 |
| 2 | 3-stage split-K | fell off from batch 32 | 63 KB smem → 1 CTA/SM, nothing overlaps expand/mma | 2-stage configs → 1.27–1.30× at batch 64 on the MLP |
| 3 | warp-specialized producer/consumer | no gain | (later found) producers read `toff` from global memory every tile | — |
| 4 | ablation (`ablate_d4tc.py`) | batch ≤ 64: removing expansion or mma changes nothing; **compressed-tile loading alone = full time** at ~530 GB/s vs cuBLAS 685 | load path, not compute | TMA bulk copy per tile + persistent CTAs streaming long contiguous runs → 1.42–1.62× |
| 5 | DELTA4-E in the persistent kernel | 20 % fewer bytes but only +3–10 % | `toff` read from global memory on the critical path of every tile; X tile loaded as 64 tiny TMA copies | `toff` slice cached in shared memory; X by cp.async → DELTA4-E up to 1.81× |
| 6 | batch 32–64 | expansion visible again (420 → 250 µs without it) | sync-phased expand → mma | software pipeline: expand(i+1) ‖ mma(i) in the same warps |
| 7 | batch 64 | persistent kernel worse than split-K with the same tile | 4 KB static `toff` cache pushed it to 1 CTA/SM | dynamic cache + 128-byte XOR-swizzled rows instead of padding → 418 → 287 µs (D4), 481 → 306 µs (D4-E) |

Swizzling costs a few percent at small batch (extra address math per scattered element):
next step is to template the layout (padded for 8–16-token tiles, swizzled for 32–64).

---

## 5. Where this stands relative to prior work

| | DELTA4 paper | Flash-LLM (VLDB'24) | SpInfer (EuroSys'25) | **This work** |
|---|---|---|---|---|
| Positions | 4-bit deltas per row | 16-bit index / nonzero | bitmap per tile | 4-bit deltas in linearised 64×64 tiles + checkpoints |
| Values | 16 bit | 16 bit | 16 bit | **12 bit, lossless exponent codebook** |
| Bytes at 50 % | 0.625 | ≈ 1.0 | 0.5625 | **0.505** |
| Compute | CUDA cores, batch 1 | CUDA-core expand → tensor cores | same | same, with TMA persistent streaming + per-warp pipelining |
| Batch | 1 | small | small | **1–64 measured** |

(Prior-work entries from memory; to be verified against the papers.)

**Honest assessment.** The load-compressed / expand-in-shared-memory / tensor-core pipeline
itself is Flash-LLM / SpInfer's idea. What is new here: (a) lossless value compression via the
exponent codebook inside that pipeline, (b) a DELTA4 variant that decodes inside tensor-core
tiles, (c) Blackwell-specific streaming with ablations showing decode and mma fully hidden,
(d) speedups held to batch 32–64. Caveat: positions-wise, a **bitmap** costs 1 bit per element
vs DELTA4's 4 bits per nonzero, so below 75 % sparsity a bitmap + the same exponent codebook
would be smaller (0.4375 vs 0.505 at 50 %). DELTA4 wins above 75 %.

**Needed before a paper:** bitmap-E variant (measure the crossover), Flash-LLM and SpInfer run
on this GPU, end-to-end tokens/s (batch 1–64) in `e2e.py` and ideally vLLM, more models.

### 5.1 Literature check (web, 2026-11-10)

- **SpInfer** (EuroSys 2025, Best Paper; [PDF](https://www.cse.ust.hk/~weiwa/papers/eurosys25-fall-spinfer.pdf)):
  TCA-BME tiled bitmap, beats cuBLAS from 30 % sparsity, up to 1.58× end to end over 30–70 %.
  Its own kernel benchmark evaluates N = 8, 16, 32. Values uncompressed. Code: github.com/xxyux/SpInfer.
- **Flash-LLM** (VLDB 2024; [arXiv 2309.10285](https://arxiv.org/abs/2309.10285)): Load-as-Sparse /
  Compute-as-Dense, Tiled-CSL format, targets skinny MatMuls. Kernel included in the SpInfer repo.
- **"Accelerating GPU Inference of LLMs with Moderately Unstructured Sparse Weight Matrices"**
  ([HF papers 2607.08786](https://huggingface.co/papers/2607.08786.md), July 2026): the closest
  competitor. 2:4 Sparse-Tensor-Core layer + a slot-filling layer whose positions use **4-bit
  differential (delta) coding with dummy points for gaps > 16** (i.e. DELTA4-style) + a < 1 % CSR
  residual; H100; N = 16, 32; up to 1.64× over SpInfer (kernel). **No value compression.**
- **Lossless exponent compression of dense BF16**: DFloat11, ZipServ/ZipGEMM, Cloudflare Unweight
  (exponent entropy ≈ 2.6 bits in dense models). None applied to the nonzeros of an
  unstructured-sparse matrix inside a tensor-core SpMM, as far as the search found.

Consequence: the DELTA4-style position code and the expand-then-tensor-core pipeline are both
taken. The novel, defensible piece is **sparsity × lossless value (exponent) compression in one
tensor-core kernel**: pruning narrows the exponent range (dense Qwen3 ~2.6 bits of exponent
entropy per the Cloudflare report; Wanda survivors 1.3–1.7 bits, ≤ 21 distinct exponents), so the
two compressions compound.

### 5.2 DELTA4-E exceptions

Over all 252 decoder matrices of Wanda-50 Qwen3-8B: 241 use ≤ 15 exponents; 11 (MLP of layers
1–3, 6, 16, 35) use 16–21, the extra ones covering ≤ 652 values (≤ 0.003 %) per matrix
(`exp_stats_all.py`). DELTA4-E therefore keeps the 15 most frequent exponents; index 15 means
"no value" (padding, tail, or a rare-exponent nonzero), and rare values are stored exactly per
tile as `(position << 16 | bf16)` patches written after expansion. Header 48 B. Still exact;
effective density 0.507 at 50 %.

## 6. End-to-end decoding (whole Qwen3-8B, `e2e_tc.py`)

Greedy decoding, B sequences with different one-token prompts, 64 steps, each step one CUDA graph,
static KV cache; all decoder linears replaced (q/k/v and gate/up fused); LM head and embedding dense;
launch configs autotuned once per (shape, batch). Median of 3 runs.

**Wanda 50 %** (weights 15.26 GiB → 10.52 GiB DELTA4 / 8.88 GiB DELTA4-E)

| Batch | Dense tok/s | DELTA4 tok/s | Speedup | DELTA4-E tok/s | Speedup |
|---|---|---|---|---|---|
| 1 | 43.0 | 53.8 | **1.25×** | 50.3 | 1.18× |
| 4 | 159.7 | 205.0 | **1.28×** | 191.9 | 1.21× |
| 16 | 571.1 | 716.8 | **1.26×** | 685.6 | 1.20× |
| 32 | 1014.8 | 1223.6 | **1.21×** | 1198.0 | 1.18× |
| 64 | 1708.1 | 1856.2 | **1.09×** | 1756.2 | 1.03× |

- End-to-end gains are below the per-layer ones because the per-step time is dominated by
  gate+up (46 %) and down (26 %), whose 50 % kernels run 1.3–1.5× at B = 1, and each sparse linear
  adds two small kernels (output zeroing for the atomics, fp32 → bf16 cast): ≈ 0.8 ms per step.
- DELTA4-E is slightly *slower* end to end at 50 % despite 16 % fewer bytes: on gate+up (the biggest
  matrix) its kernel is the slower of the two (225 vs 219 µs at B = 1).
- **Token identity**: 60–77 % of tokens identical to dense at B ≥ 4, ~10 % at B = 1 (the single
  prompt diverges early). The kernels differ from cuBLAS only in fp32 summation order (relative
  error ~1e-4); greedy decoding then branches at near-ties. Not yet checked: perplexity with the
  sparse kernels in the loop (should equal the dense-pruned model's 11.37).

## 7. Head-to-head with SpInfer and Flash-LLM (same GPU), and SpInfer-E

### 7.1 Methodology matters: warm L2 vs flushed L2
SpInfer's own harness (`spmm_test`) times 1000 back-to-back calls without flushing L2. On this
slice that yields physically impossible numbers (SpInfer down_proj 50 %: 56 µs for a ~56 MB
matrix = 1.0 TB/s > the 0.69 TB/s DRAM peak): the compressed matrix is served from L2, while
cuBLAS's 100 MB dense matrix is not. Real decoding streams ~15 GB of weights per token, so no
layer's weights survive in L2 between uses; all numbers below flush a 512 MB buffer before every
call and report the median (`headtohead.py`; SpInfer's harness patched as
`spmm_test_flush.cu`, a copy — originals untouched). Logs: `delta4/headtohead_{warm,flushed}.log`.

### 7.2 Flushed: our tiled DELTA4-E vs SpInfer vs Flash-LLM (absolute µs, N = 8)

| Layer | DELTA4-E (ours) | SpInfer | Flash-LLM | cuBLAS |
|---|---|---|---|---|
| 50 % fused gate+up | 229 | 224 | 345 | 335 |
| 50 % down_proj | **125** | 126 | 204 | 206 |
| 50 % fused qkv | **70** | 73 | 111 | 102 |
| 60 % fused gate+up | **168** | 198 | 290 | 335 |
| 60 % down_proj | **94** | 106 | 169 | 204 |

DELTA4-E ties SpInfer at 50 % and beats it by up to 1.18× at 60 % (N = 8–32); SpInfer wins at
N = 64 (it decodes straight into MMA registers; we build a dense tile in shared memory).
Flash-LLM is slower than cuBLAS at 50 % on this GPU.

### 7.3 A correctness bug in SpInfer
On real Wanda weights stock SpInfer is non-deterministic (4092 of 32768 outputs differ between
two identical runs) and produces NaNs at N = 64 (errors up to 9.9 vs cuBLAS). Cause: the kernel
places the B tile and bitmaps in shared memory at an offset equal to the matrix's *actual*
largest tile value count, which overlaps live data on uneven (real) matrices; SpInfer's own
benchmarks use uniform random matrices. Passing the reserved size (2304) instead fixes it with
no speed change. All SpInfer timings in 7.4 use the fix. (Also: SpInfer cannot run Wanda-50
o_proj at all — one tile holds 2768 values > its 2304 limit.)

### 7.4 SpInfer-E = SpInfer + lossless exponent codebook (`~/project/spinfer_e/`)
Everything is SpInfer's (bitmaps, offsets, pipeline, MMA, split-K, its per-lane decode); only the
value storage changes: per 64×64 tile `[npad bytes: sign | 7 mantissa bits][npad/2 bytes: 4-bit
exponent offset from the matrix's smallest fp16 exponent]` (all Wanda Qwen3-8B matrices: fp16
exponent span ≤ 11, no subnormals, low 3 mantissa bits always 0 since they come from bf16). After
each compressed tile lands in shared memory, all threads expand it to fp16 in one vectorised pass
(8 values / thread / step), then SpInfer's unchanged decode runs. Two earlier designs that decoded
inside the per-lane critical path (byte + nibble + table loads; funnel-shifted word loads) were
0.67–0.8× of SpInfer — the decode sits on SpInfer's critical path.

Bytes vs dense: SpInfer 0.566 → SpInfer-E **0.443** (50 %), 0.466 → **0.368** (60 %).
Output **byte-identical** to (fixed) SpInfer in every case.

| Speedup of SpInfer-E over SpInfer (over cuBLAS) | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|
| 50 % down_proj 4096×12288 | **1.17×** (1.89×) | 1.18× (1.90×) | 1.18× (1.82×) | 1.09× (1.65×) |
| 50 % fused gate+up 24576×4096 | **1.16×** (1.71×) | 1.17× (1.70×) | 1.16× (1.69×) | 1.04× (1.49×) |
| 50 % fused qkv 6144×4096 | 1.09× (1.52×) | 1.09× (1.52×) | 1.06× (1.48×) | 1.03× (1.47×) |
| 60 % down_proj | 1.12× (**2.12×**) | 1.13× (2.12×) | 1.13× (2.05×) | 1.04× (1.77×) |
| 60 % fused gate+up | 1.13× (1.89×) | 1.13× (1.88×) | 1.12× (1.86×) | 1.02× (1.60×) |
| 60 % fused qkv | 1.07× (1.62×) | 1.05× (1.60×) | 1.05× (1.57×) | 1.00× (1.55×) |
| 60 % o_proj 4096×4096 | 0.98× (1.49×) | 0.98× (1.49×) | 1.00× (1.49×) | 1.02× (1.41×) |

The exponent codebook is a drop-in, bit-exact addition to the state-of-the-art sparse kernel:
**+12–18 % on the large MLP matrices** (≈ 70 % of decoder bytes) at N = 8–32, +2–9 % at N = 64.
The 22 % byte saving is not fully realised because the expansion pass adds one barrier per tile;
overlapping it with the previous tile's MMA is the next step. Log: `spinfer_e/spinfer_e_v2.log`.

## 8. Summary of contributions so far

1. **Lossless exponent compression of sparse nonzeros inside a tensor-core SpMM** (no prior work
   found): Wanda survivors use 8–21 bf16 exponents (1.3–1.7 bits entropy) → 12-bit values, exact.
   Format-agnostic: works on tiled DELTA4 (ours) and on SpInfer's bitmap (SpInfer-E).
2. **SpInfer-E beats SpInfer** (EuroSys'25 Best Paper) by up to 1.18× per layer, bit-exact, and
   reaches 1.5–2.1× over cuBLAS on the large layers at N = 8–32.
3. Tiled DELTA4 + Blackwell TMA/persistent pipeline: competitive with SpInfer at N ≤ 32.
4. A correctness bug in SpInfer on real weights, with a one-line fix.
5. Methodology: warm-L2 sparse-kernel benchmarks overstate speedups; flushed numbers are lower.

Not yet: end-to-end with SpInfer-E (our e2e so far: 1.25× at 50 % with tiled DELTA4), N = 64
parity, more models, accuracy beyond perplexity.
