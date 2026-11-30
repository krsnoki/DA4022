# DELTA4-E — lossless sparse LLM weights on Blackwell tensor cores

Reference document: ideas (ours and prior work), exact formats, kernels, integration, how to
run, and results. Written so the code can be re-implemented from this file alone.
Development history and dead ends: `DEVLOG.md` (this folder). Original batch-1 DELTA4 study:
`../1_delta4_batch1/REPORT.md`. Project index: `../../README.md`. All final numbers: `../FINAL_RESULTS.md`.
Run logs: `delta4/logs/2_tensorcore/`.

**Status (2026-11-22; corrected 2026-11-25).** Current version = **DELTA4-E v2 format** (`Delta4EFast2(W, pair=2)`, e2e `--fmt fast2p`)
**with the v5 dual-tile consumer at B ≥ 32** (§5.18). Wanda-pruned Qwen3-8B, L2 flushed, bit-exact w.r.t. the pruned weights.
Timed numbers (§8.14, CUDA events incl. host launch overhead, full bare-metal RTX PRO 6000, same session, B = 1–64), one decoder layer (sum of its matmuls); see the correction below for GPU-only time:
- vs cuBLAS bf16: 1.60–1.69× (50 %), 1.83–1.95× (60 %);
- vs SpInfer (EuroSys'25, bug-fixed, real weights, B ≥ 8): 1.16–1.21× (50 %), 1.21–1.25× (60 %);
- vs SpInfer-E (SpInfer + our codebook, §5.10): 1.06–1.15× / 1.14–1.21×; vs Flash-LLM 1.58–1.80×;
  vs ZipGEMM (lossless dense, ASPLOS'26) 1.51–1.81×.

**Correction (2026-11-25, `../KERNEL_PROFILING.md`).** The ratios above, and those of §8.14, time each call with CUDA
events, so they include host launch overhead: ~14 µs per call for ours, ~38 µs for SpInfer. On GPU time (Nsight
Compute, which on this GPU matches the kernels' time inside the running model):
- vs SpInfer: 0.88–1.00× per layer; vs SpInfer-E: 0.89–1.04×. That is a **tie at B = 8**, with SpInfer **5–12 % faster
  at B = 16–64**, although ours reads 6–12 % fewer bytes.
- vs cuBLAS: 1.36–1.73×; vs ZipGEMM: 1.41–1.81×.
- Inside the model, the four matrices are 1.53–1.78× faster than cuBLAS.

Our kernel's deficit is streaming efficiency: DRAM 42–74 % of peak vs SpInfer 48–82 %. It stalls on barriers and
dependencies in the decode → tensor-core hand-off rather than on memory (`../KERNEL_PROFILING.md` §8).
The "vs SpInfer" claims in §8.8 and §8.14 are superseded by this correction.

- End to end vs dense, full card, current version (2026-11-25, `../FINAL_RESULTS.md` §5), at batch 1 / 4 / 16 / 32 / 64:
  - 50 %: 1.36 / 1.38 / 1.34 / 1.37 / 1.26×;
  - 60 %: 1.49 / 1.49 / 1.40 / 1.40 / 1.28×.
- Earlier, on the 48 GB MIG slice before v5 (§8.9):
  - 50 %: 1.46 / 1.48 / 1.44 / 1.37 / 1.23×;
  - 60 %: 1.68 / 1.72 / 1.53 / 1.43 / 1.27×.
- Weights 15.26 → 8.88 GiB (50 %), 7.59 GiB (60 %).
- Second model (Gemma 4 31B, `../3_gemma4_31b/REPORT.md` §11): same picture, 1.24–1.66× end to end on the full card.
Sections 8.1–8.10 are earlier measurements (MIG slice, older kernels), kept for the development record.

---

## 1. Setup

| Item | Value |
|---|---|
| GPU | RTX PRO 6000 Blackwell Server, MIG **2g.48gb**: 94 SMs, sm_120, ~0.69 TB/s DRAM measured. (The batch-1 study, REPORT.md, used 1g.24gb, 46 SMs.) |
| sm_120 features | `mma.sync` (bf16/fp16/fp8), `ldmatrix`, `cp.async`, TMA bulk copy (`cp.async.bulk`) + mbarrier. **Not available:** `wgmma` (sm_90a), `tcgen05`/TMEM (sm_100). |
| Software | CUDA 13.3, PyTorch 2.14 (cu130), transformers 5.17 |
| Models | `/data/models/Qwen3-8B-wanda-{50,60,70}` (bf16, Wanda row-wise, REPORT.md §3). Perplexity 11.37 / 16.05 / 64.75 (dense 9.73). |
| Cluster | GPU only via `job` (hold a slice) + `run -t SECS file.py args`. `run` returns output only when the command ends. CUDA extensions are compiled on the login node (~11 min for `d4tc.py`), cached in `/data/tmp/torch_ext/d4tc`. |

---

## 2. Prior work and what we take from it

| Work | Idea | Used here |
|---|---|---|
| **DELTA4** (anon. ICML submission; REPORT.md) | Store nonzeros row by row as bf16 value + 4-bit delta (column gap); gaps > 16 get explicit zero padding. Batch-1 CUDA-core SpMV; the prefix sum over deltas is free because SpMV is bandwidth-bound. | 4-bit delta coding with zero padding (inside tiles, §4.1). |
| **Flash-LLM** (VLDB'24, arXiv 2309.10285) | *Load-as-Sparse, Compute-as-Dense*: weights stay compressed in DRAM, CUDA cores expand each tile into a dense tile in shared memory, tensor cores multiply. Format Tiled-CSL (fp16 value + 16-bit index per nonzero, ~1.0× dense bytes at 50 %). | The pipeline concept (cited). Our expand-to-dense-tile step is closest to theirs. |
| **SpInfer** (EuroSys'25, Best Paper; github.com/xxyux/SpInfer) | TCA-BME: one 64-bit bitmap per 8×8 block (0.0625 B/element) + fp16 values; each lane computes its value index with `popcount` and loads straight into MMA register fragments (no dense tile). Split-K, cp.async double buffering. Evaluated N = 8, 16, 32. | Baseline; its kernel is the base of SpInfer-E (§5.10). Its register-level decode is the reference for our batch-64 gap. |
| **Moderately unstructured sparsity** (HF papers 2607.08786, Jul 2026) | 2:4 sparse-tensor-core layer + slot-filling layer with 4-bit differential (delta) positions and dummy points for gaps > 16 + <1 % CSR residual; H100; N = 16, 32. No value compression. | Not used. Shows DELTA4-style position coding is already in a tensor-core kernel. |
| **DFloat11, ZipServ/ZipGEMM, Cloudflare Unweight** | Lossless entropy coding of **dense** bf16 exponents (~2.6 bits entropy in dense LLMs). | Not used; motivates §3.1. No work found combining exponent compression with sparse tensor-core SpMM. |

---

## 3. Our ideas

### 3.1 Lossless exponent codebook for the nonzeros (main contribution)
Pruning removes the smallest weights, which narrows the exponent range of the survivors.
Measured over all 252 decoder matrices of Wanda-50 Qwen3-8B (`exp_stats.py`, `exp_stats_all.py`):

| | Value |
|---|---|
| Distinct bf16 exponents per matrix | 8–21 (241 of 252 use ≤ 15) |
| Exponent entropy | 1.3–1.7 bits (vs 8 stored) |
| Distinct exponents per 64×64 tile | mean 5–7, max 17 |
| Matrices over 15 exponents | 11 (MLP of layers 1–3, 6, 16, 35); the extra exponents cover ≤ 652 values (≤ 0.003 %) per matrix |
| Same statistics at 60 % / 70 % | 10–11 exponents per layer-17 matrix |

So every value is stored **exactly** as sign (1) + exponent index (4) + mantissa (7) = **12 bits**;
the rare exponents outside the 15-entry table become exact per-tile patches. Works in any sparse
format (shown on tiled DELTA4 and on SpInfer's bitmap).

### 3.2 Tiled DELTA4 with checkpoints
Row-wise DELTA4 decodes only from the start of a row. Inside a 64×64 tile we linearise
`pos = row*64 + col`, delta-code `pos`, and store a checkpoint (position before element 256·s), so
every 256-element step is decoded independently by one warp with one shuffle prefix sum.

### 3.3 Blackwell streaming kernel
Persistent CTAs each stream one contiguous run of compressed tiles; one TMA bulk copy per tile
(mbarrier completion); per-warp software pipeline expand(i+1) on CUDA cores ‖ mma(i) on tensor
cores; XOR-swizzled shared memory.

### 3.4 Measurement and correctness findings
- Ablation timing (switch expand / mma / X-load off at runtime) replaces Nsight Compute, which is
  blocked on this cluster. It showed decode and mma fully hidden at batch ≤ 64, which steered the
  work to the load path.
- SpInfer's harness does not flush L2; on this GPU that produces speedups above the DRAM limit
  (§8.4). All comparisons here flush L2.
- SpInfer has a shared-memory overlap bug on real weights (§9).

### 3.5 Decoder-friendly encoding (v2 format, §4.4)
Same 16 bits per stored element as DELTA4-E v1; three changes move work from the decoder to the encoder:
- **positions = destination**: the delta-coded position is the XOR-swizzled shared-memory index of
  the dense tile, so the decoder stores `A[pos]` with no address arithmetic;
- **contiguous exponent window**: the codebook is the 15 consecutive exponents `[base, base+14]`
  that cover the most values, so the exponent is `base + index` (no table lookup);
- **bit order `[sign | delta−1 | index | mantissa]`**: a value decodes as `(w & 0x87ff) + (base<<7)`
  (one AND, one add) and two deltas are summed in one 32-bit op (`(pair >> 11) & 0x000f000f`).

### 3.6 Warp-specialized decode → tensor-core pipeline (§5.4)
Producer warps (CUDA cores) decode tile i+1 while consumer warps (tensor cores) multiply tile i,
through a ring of 3 dense tiles with named barriers (FULL/EMPTY); TMA bulk copies stream W.
Makes batch 32–64 work: the v1 single-group kernel lost to SpInfer at batch 64 (0.80×).

### 3.7 Paired row blocks, 32×32 warp tile, consumer-side zeroing (§5.7)
- **Paired row blocks**: tiles stored in order (row-block pair, k-chunk, row block in pair), so two
  consecutive weight tiles share one activation tile → half the activation traffic; one encoding
  serves every batch size (persistent kernel at B ≤ 16, warp-specialized at B ≥ 32).
- **32×32 consumer warp tile** at B = 64: every activation fragment feeds two mma.
- **Consumer-side zeroing** at B ≤ 32: the tensor-core warp clears the 16 rows it alone read,
  taking the zero-fill and one barrier per tile off the decoder warps.

### 3.8 What v2 adds over v1, and where it gained (µs, flushed; `headtohead_flushed.log` → `headtohead3.log`)
| Layer | B | v1 | v2 | gain |
|---|---|---|---|---|
| gate+up 50 % | 8 / 32 / 64 | 229.4 / 245.8 / 309.2 | 188.4 / 197.9 / 213.0 | 1.22 / 1.24 / **1.45×** |
| down 50 % | 8 / 32 / 64 | 124.9 / 131.1 / 165.9 | 108.5 / 112.6 / 115.7 | 1.15 / 1.16 / **1.43×** |
| qkv 50 % | 8 / 32 / 64 | 69.6 / 73.7 / 96.3 | 63.5 / 67.6 / 69.6 | 1.10 / 1.09 / **1.38×** |
| gate+up 60 % | 8 / 32 / 64 | 167.9 / 213.0 / 276.5 | 151.6 / 176.1 / 195.6 | 1.11 / 1.21 / **1.41×** |
| down 60 % | 8 / 32 / 64 | 94.2 / 113.7 / 149.5 | 92.2 / 94.2 / 105.2 | 1.02 / 1.21 / **1.42×** |
Batch 8–32 gains come mostly from §3.5; batch 64 mostly from §3.6, plus 5–11 % from §3.7.
Lost: nothing measurable in speed or bytes (50 % o_proj B = 32 50.2 → 52.2 µs is within ±5 % drift).
Constraints added: paired layout needs an even number of 64-row blocks (all Qwen3 layers; the
unpaired v2 layout remains for others); the extension is built for sm_120a (`setmaxnreg` experiment).

### 3.9 Position relative to prior work
| | Flash-LLM | SpInfer | DELTA4 | DFloat11 / ZipNN | **DELTA4-E v2** |
|---|---|---|---|---|---|
| Decompress tile → tensor cores | yes (origin) | yes (registers) | no (CUDA-core SpMV) | no (dense) | yes (shared-memory tile) |
| Position code | 16-bit index | 1-bit bitmap | 4-bit delta | — | 4-bit delta + checkpoints |
| Value compression | no (fp16) | no (fp16) | no (bf16) | exponent entropy coding, dense | exponent codebook (4 bits), sparse, exact |
| Bits per nonzero at 50 % | 32 | ~18 | 20 | — | **16** |
| Batch range targeted | 1–32 | 8–32 | 1 | any (memory) | **1–64** |
Borrowed: the decompress-then-tensor-core pipeline (Flash-LLM), delta positions (DELTA4).
New: value compression inside a sparse tensor-core kernel; checkpointed tiled DELTA4; the
decoder-friendly encoding; the Blackwell warp-specialized pipeline with paired row blocks; the
SpInfer bug and flushed-L2 methodology. Exponent coding of dense weights is published (DFloat11,
ZipNN).

**Literature check (2026-11-22)** for "sparse-weight SpMM/GEMM kernel + lossless exponent / value codebook on the
nonzeros": no prior work found. Closest, each covering one half only:
- dense lossless exponent coding with fused or GPU decode, no sparsity: DFloat11 (arXiv 2504.11651), ZipNN, ZipServ /
  ZipGEMM (arXiv 2603.17435), Cloudflare Unweight (2026), NeuralZip (arXiv 2610.09916; abstract only, no sparsity,
  no compressed-operand matmul described), LCT (arXiv 2610.22179, training tensors);
- sparse-weight kernels storing values at full width: Flash-LLM, SpInfer, GeneralSparse (ATC'25), SPDP
  (arXiv 2607.08786: 2:4 + delta-coded slot filling + CSR residual; compresses positions only; it notes that value
  quantization and unstructured sparsity do not compose multiplicatively);
- near-lossless sparse + quantized: SpQR.
Searches: web, 4 queries (sparse SpMM + exponent / codebook / entropy, pruned + DFloat11, unstructured SpMM + value
compression); the two closest papers were read (SPDP full text, NeuralZip abstract). Not a guarantee of novelty:
re-check before submission.

**Thesis (the empty cell).** Every *pairwise* combination above exists or is close — DELTA4
compresses both but is a batch-1 CUDA-core SpMV (no tensor cores); Flash-LLM scales on tensor cores
but its format is no more compact than dense at 50–60 %; SpInfer scales and compresses positions
but stores fp16 values; and delta positions are already in a tensor-core kernel *without* value
compression (the HF 2:4 + slot-filling work, §2). The empty cell is the **full triple**: compact
delta positions **+ lossless value compression + tensor-core expand-to-dense, across batch 1–64**.
DELTA4-E fills it. Two caveats to state the claim correctly:
- **The benefit is bandwidth, not FLOPs.** Expand-to-dense multiplies a full dense tile (zeros
  included), so no FLOPs are saved (same for Flash-LLM and SpInfer); the win is purely fewer bytes
  read. This is why the advantage is largest at low batch and *fades* toward compute-bound
  (e2e 1.46× at B = 1 → 1.37× at 32 → 1.23× at 64, §8.9). State it as "the bandwidth advantage is
  **retained** through batch 32–64," not "without loss."
- **Do not claim "first delta on tensor cores"** — that is the HF work (§2); claim delta positions
  **+ lossless value compression** in the tensor-core regime.

---

## 4. Formats (byte-exact)

Common: W is R×C bf16 (y = W·x, x has C features), R and C multiples of 64.
Tiles are 64×64 in **tile-major order**: `t = rb*KC + kc`, rb = row block (R/64), kc = k-chunk
(KC = C/64). Inside a tile, nonzeros are ordered by `pos = lr*64 + lc` (row, then column).
Each tile is one 16-byte-aligned blob; `toff[t]` (int32, T+1 entries) = blob offset in 16-byte units.

Delta rule (both formats): `pos[-1] = -1`; `gap = pos[i] - pos[i-1]` ≥ 1; insert
`pads = (gap-1)//16` padding elements with delta 16 before the nonzero, whose delta is
`gap - 16*pads` ∈ [1, 16]; store `delta-1` in 4 bits. Padding values are 0 (DELTA4) or "no value"
(DELTA4-E). `npad` = element count (nonzeros + padding) rounded up; **tail** elements beyond
the real count have delta 1 and no value. A tail position can exceed 4095 and is skipped.

Checkpoints: `ck[s]` (int16, s = 0..15) = position just before element 256·s
(= −1 + sum of the deltas of elements 0..256s−1); −1 for unused s.

### 4.1 Tiled DELTA4 (`Delta4Tiled`, kernels cfg < 30000)
```
blob = [ ck: 16 × int16 (32 B) ][ values: npad × bf16 ][ deltas: npad × 4 bit, 8 per uint32, element k of a word in bits 4k..4k+3 ]
npad = round_up(count, 32)        bytes = 32 + 2.5·npad   (multiple of 16)
```
Effective density (all bytes ÷ dense bytes): 0.634 / 0.509 / 0.385 at 50 / 60 / 70 %.

### 4.2 DELTA4-E (`Delta4ETiled`, kernels cfg 30000 + …)
```
word (uint16) = [ delta-1 : 4 | sign : 1 | exp index : 4 | mantissa : 7 ]      bits 15..0
blob = [ ck: 16 × int16 | npad: int16 | nexc: int16 | pad to 48 B ][ npad × word ][ nexc × uint32 patch ]
npad = round_up(count, 8)         bytes = round_up(48 + 2·npad + 4·nexc, 16)
codebook cb[0..14] = the 15 most frequent bf16 exponents of the matrix (uint8 each, 16-entry array)
exp index 15 = "no value at this position": padding, tail, or patched nonzero
patch = (pos << 16) | bf16_bits    for nonzeros whose exponent is not in cb
decode: bf16 = (sign << 15) | (cb[idx] << 7) | mantissa      (idx ≠ 15)
```
Effective density: 0.507 / 0.406 / 0.308 at 50 / 60 / 70 %.

### 4.3 Encoder (both, vectorised PyTorch on GPU, ~1–5 s per matrix)
1. `V = W.view(RB,64,KC,64).permute(0,2,1,3)`; `rb,kc,lr,lc = (V!=0).nonzero()` gives tile-major,
   row-major order directly; `t = rb*KC+kc`, `lin = lr*64+lc`.
2. `prev = lin` shifted by one, −1 where t changes; `gap`, `pads`, `cnt = pads+1`.
3. `tile_n = scatter_add(cnt by t)`; `npad`; `tile_bytes`; `toff = cumsum(tile_bytes/16)`.
4. Element index of each nonzero inside its tile: `p = cumsum(cnt)-1 - tile_start[t]`.
5. Build the delta array over all padded elements: default 16 inside `tile_n`, 1 in the tail,
   `gap-16*pads` at the nonzeros; pack nibbles (DELTA4) or full words (DELTA4-E).
6. Checkpoints from the exclusive running sum of deltas per tile.
7. DELTA4-E only: codebook = 15 most frequent exponents; `lut[256]`→index (15 for the rest);
   patches for index-15 nonzeros, written after the words in tile order with per-tile rank.

### 4.4 DELTA4-E v2 (`Delta4EFast2(W, pair=PH)`, PH = 1 or 2; kernels cfg 81xxx, 77xxx, 78xxx, 2xxxxx)
```
tile order    t = (rb // PH)·(PH·KC) + kc·PH + rb % PH        (PH = 1: t = rb·KC + kc)
position      pos = lr·64 + ((((lc >> 3) ^ (lr & 7)) & 7) << 3) + (lc & 7)     (swizzled dense-tile index)
              nonzeros sorted and delta-coded by this pos (same delta / padding / tail / checkpoint rules)
codebook      base = argmax_b Σ hist[b .. b+14];  index = exp − base, 15 if outside → patch;  cb[0] = base
word (uint16) [ sign : 1 | delta−1 : 4 | index : 4 | mantissa : 7 ]      bits 15..0
blob          [ ck: 16 × int16 | npad: int16 | nexc: int16 | pad to 48 B ][ npad × word ][ nexc × uint32 patch ]
patch         (pos << 16) | bf16_bits     (pos is the swizzled index)
decode        delta = ((w >> 11) & 15) + 1;  skip if (w & 0x780) == 0x780;  A16[pos] = (w & 0x87ff) + (base << 7)
```
Bytes identical to v1 (0.507 / 0.406 / 0.308 at 50 / 60 / 70 %). Encoder: `Delta4EFast` builds the
v1-layout word with swizzled positions and the window codebook; `Delta4EFast2` re-packs the word;
`pair` only changes `t`. `mm()` checks that the cfg family matches the matrix's `pair`.
Option `xq=True` (class `Delta4EFast3`, v3 §5.16) delta-codes `q = pos ^ ((pos >> 5) & 0x3e)` instead of `pos`
(same bytes); not used by default.

---

## 5. Kernels (`delta4/d4tc.py`, one `load_inline` extension, entry `d4tc_mm`)

### 5.1 Common pieces
- **Problem mapping.** `y[B,R] = x[B,C] · Wᵀ`. Weights are the MMA **A** operand (M = rows),
  tokens the **B** operand (N), so batch maps to N with granularity 8. Accumulation fp32.
- **MMA.** `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (PTX `{a0,a1,a2,a3},{b0,b1}`
  → accumulator `{c0,c1,c2,c3}`; each a/b register packs two bf16, accumulate fp32 in place).
  Four k16 steps `ks = 0..3` cover a 64-wide tile. A fragment via `ldmatrix.x4` from the dense
  tile: lane l → row `mrow + (l&15)`, 16-byte chunk `2·ks + (l>>4)`. B fragments via
  `ldmatrix.x2/.x4` from the x tile: lane l → token `8·j + (l&7)` (+8 for the second fragment of
  x4), chunk `2·ks + ((l>>3)&1)`.
- **C fragment → y (epilogue).** The four accumulator registers `acc[q]` (q = 0..3) of a warp's
  16×8 output map by `g = l>>2`, `tq = l&3`: register q → row `mrow + g + (q>>1)·8`, token
  `(nf0 + j)·8 + tq·2 + (q&1)`. `y` is fp32 `[token, row]`; `atomicAdd` when a row block is split
  between CTAs, `=` otherwise, cast to bf16 afterwards in Python.
- **Dense tile layouts.** Padded (split-K kernel `d4tc`): row stride 72 bf16 (144 B), element
  (r,c) at `r·72 + c`. Swizzled (persistent + warp-specialized kernels): 128-B rows, **weight**
  element (r,c) at `r·64 + ((((c>>3) ^ r) & 7) << 3) + (c & 7)`, and the **x** tile uses the same
  XOR keyed on the token row: token n, k-value c at `n·64 + ((((c>>3) ^ n) & 7) << 3) + (c & 7)`
  (x is stored token-major, one 64-k row per token). Both are conflict-free for `ldmatrix`.
- **Warp roles (8 warps).** Warp w multiplies rows `16·(w&3)…+15`; with ≥ 16 tokens per CTA,
  warps 0–3 take the first half of the token fragments and 4–7 the second. With 8 tokens, warps
  4–7 only expand.
- **Output.** fp32 `y`; `atomicAdd` when a row block is split between CTAs, cast to bf16 afterwards
  in Python.

### 5.2 Expansion step (one warp, 256 elements; `expand_step` / `expand_step_e`)
```
e0 = s0 + 8·lane                         # this lane's 8 elements
load 8 values + 8 deltas (DELTA4: uint4 + uint32;  DELTA4-E: one uint4 = 8 words)
loc  = 8 + Σ nibble_k                    # sum of this lane's 8 deltas (0 if e0 ≥ npad)
incl = warp inclusive prefix sum of loc  # 5 × __shfl_up_sync
pos  = ck[s0/256] + incl - loc
for k in 0..7:  pos += nibble_k + 1
                if value present and pos < 4096:  A[layout(pos)] = value
```
DELTA4: "present" = bits ≠ 0. DELTA4-E: present = idx ≠ 15; bits = `((w&0x800)<<4) | cbx[idx] | (w&0x7f)`
with `cbx[i] = cb[i] << 7` in shared memory. Then DELTA4-E applies its patches:
`for j in tid..nexc step 256: A[layout(patch>>16)] = patch & 0xffff`.
The dense tile must be all-zero before expansion (padding and tail write nothing).

### 5.3 Persistent TMA kernel `d4ps_kernel<NF,S,FMT,PH>` (cfg 20000 / 30000 / 80000 / 81000 / 271000 + NF·100 + S·10 + O) — batch ≤ 16 kernel
- **Template.** NF token fragments (8·NF tokens per CTA), S stages, FMT (0 DELTA4, 1 DELTA4-E v1, 2 E2,
  4 fast, 5 fast2, 6/7 v3 §5.16), PH row blocks per x tile (1, or 2 for the paired encoding §5.7).
  256 threads = 8 warps; `__launch_bounds__(256)`.
- **Work split.** T = (R/64)·KC tiles. Grid (P, ⌈B/8NF⌉), P = min(T, max(SMs/nb, SMs·occupancy/nb)). CTA c owns
  tiles `[T·c/P, T·(c+1)/P)`: one contiguous run in blob order, usually crossing row blocks.
  When the next tile belongs to another row block, accumulators are flushed with `atomicAdd`
  into a zeroed fp32 `y` and reset.
- **Shared memory.** `[S mbarriers | 128 B][2 dense tiles: 2×8 KB, swizzled][S stages × (maxt + 8NF·128 B)][toff slice: 4·(run+1) B]`
  plus static `cbx[16]` (FMT = 1). O caps CTAs per SM; occupancy from `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.
- **Loads.** Thread 0: `mbarrier.arrive.expect_tx(bytes)` + one `cp.async.bulk` of the tile blob
  (L2 `evict_first` policy). All threads: x tile (8NF tokens × 64 k) by 16-byte `cp.async`,
  zero-filled for tokens ≥ B, one commit group per tile. `toff` for the run is copied to shared
  memory at kernel start (no global loads per tile).
- **Exact PTX (async copy / mbarrier).** `mbarrier.init.shared::cta.b64 [b], 1` once per stage;
  the L2 policy is `createpolicy.fractional.L2::evict_first.b64 pw, 1.0`; the blob copy is
  `cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [dst],[src],bytes,[bar],pw`
  after `mbarrier.arrive.expect_tx.shared::cta.b64 _,[bar],bytes`; the wait is a spin on
  `mbarrier.try_wait.parity.shared::cta.b64 p,[bar],parity` with parity `(i/S)&1`; x uses
  `cp.async.cg.shared.global [dst],[src],16,n` (n = 0 zero-fills) + `cp.async.commit_group` /
  `cp.async.wait_group N`. After the barrier, before re-issuing a bulk copy into a stage the CUDA
  cores just read, thread 0 runs `fence.proxy.async.shared::cta` (§12 pitfalls).
- **Pipeline (iteration i):**
  ```
  prologue: issue(0..S-1); wait mbar(0); expand(0) → A[0]; cp.async.wait(S-1); sync
  loop i:
    if i+1 < nt: wait mbar((i+1)%S, parity ((i+1)/S)&1); expand(i+1) → A[(i+1)&1]   # CUDA cores
    mma(i) on A[i&1] and x stage i%S                                               # tensor cores
    if tile i is last of its row block or of the run: atomicAdd accumulators, reset
    sync                                     # A[i&1], stage i consumed; expand(i+1) visible
    zero A[i&1]                              # for tile i+2
    fence.proxy.async (thread 0); issue(i+S) into stage i%S
    cp.async.wait(S-1); sync                 # x(i+1) and zeroing visible
  ```
- **Expansion per tile** (all 8 warps): FMT 4/5: read `npad` = hdr[16], `nexc` = hdr[17]; if
  npad > 8·256 each warp decodes steps of 512 elements (16 per lane, `expand_step_f*<16>`, s0 = warp·512,
  stride 8·512), else steps of 256 (8 per lane, `<8>`); then all 256 threads apply the patches
  `A16[p >> 16] = p & 0xffff` for p in the `nexc` uint32 patches after the words.
- **PH = 2** (paired encoding): tile g has `kc = (g / 2) % KC`, row block `rb = 2·((g / 2) / KC) + g % 2`;
  two accumulator sets, the one for `g % 2` gets the mma; both are flushed (atomicAdd, exact zeros
  skipped) when the pair group ends (`((g+1)/2)/KC != (g/2)/KC`) or at the end of the run. x is still
  loaded per tile here (the kernel is weight-bound at B ≤ 16).
- **Configs compiled.** (NF,S,O) ∈ {(1,4,2),(1,3,3),(2,4,2),(2,3,3),(4,3,2),(4,2,2),(8,2,2),(8,3,1)}
  for FMT 0 (20000+), FMT 1 (30000+), FMT 4 (80000+); FMT 5: 81000+ (6 configs) and 271000+ (PH = 2, 5 configs); §5.9.
- **Ablation switch** `abl` (all kernels): bit 0 skip expansion, bit 1 skip mma, bit 2 skip x loads.

### 5.4 Warp-specialized persistent kernel `d4wp_kernel<NF,S,FMT,NPW,NCW,NA,PH,MB,CL,RG,RC>` (cfg `7F000 + …`, 2xxxxx)
Template parameters: NF token fragments (BN = 8·NF), S TMA stages, FMT format (5 = v2), NPW/NCW
producer/consumer warps, NA dense-ring depth (3), PH row blocks per x tile (§5.7), MB min CTAs/SM
(register cap), CL consumer layout (0 = 16 rows × all tokens per warp, 1 = 32 × 32), RG/RC
`setmaxnreg` producer/consumer registers (0 = off). Consumer-side zeroing `CZ` is on when NCW = 4,
CL = 0, NF ≤ 4.
Producer warps (NPW, CUDA cores) and consumer warps (NCW, tensor cores) in one CTA, no block-wide
barrier in the main loop. Work split (contiguous tile run per CTA) and shared-memory W stages as in §5.3;
shared memory = `[128 B mbarriers][NA dense tiles × 8 KB][S stages × maxt][2 x tiles × 8NF·128 B][toff slice]`.
- **producers** (warps 0..NPW−1): thread 0 issues the TMA stream of W (S stages, mbarrier per stage);
  for tile i: if i ≥ NA: `bar.sync EMPTY[i%NA]` (consumers done with tile i−NA), and unless CZ: zero
  A[i%NA] + `bar.sync PROD`; wait mbarrier of stage i%S; expand tile i into A[i%NA] (same step as §5.3,
  WARPS = NPW); patches; `bar.sync PROD`; thread 0: `fence.proxy.async`, refill the stage with tile i+S;
  `bar.arrive FULL[i%NA]`.
- **consumers** (warps NPW..): x tiles by cp.async into a double buffer, one buffer per *x step*
  `s = g/PH − g0/PH` (x is loaded once per PH tiles), issued two steps ahead. For tile i: at the first tile
  of an x step `cp.async.wait_group 1` + `bar.sync CONS`; `bar.sync FULL[i%NA]`; mma into accumulator set
  `g % PH`; if CZ: `__syncwarp`, each warp zeroes its own 16 rows of A[i%NA] (4 × 16-B stores per lane);
  `bar.arrive EMPTY[i%NA]` (if i+NA < nt); flush at row-block (PH = 1) or group (PH > 1) end with fp32
  atomicAdd skipping exact zeros; at the last tile of an x step `bar.sync CONS` and issue x step s+2.
- **consumer layouts**: CL = 0, NCW = 4: warp w = rows 16w…16w+15 × all 8NF tokens; NCW = 8: 4 row groups ×
  2 token halves; CL = 1 (NCW = 4, NF ≥ 4): warp w = rows 32(w&1)…+31 × tokens (w>>1)·4NF…, two A fragments
  per k-step share each B `ldmatrix.x4`.
- **named barrier ids and thread counts** (`bar.sync id, n` on the waiting side, `bar.arrive id, n`
  on the signalling side; `n` must be a multiple of 32 and identical on both sides): FULL 1..NA,
  EMPTY NA+1..2NA, PROD 2NA+1, CONS 2NA+2 (≤ 16 hardware barriers, id 0 = `__syncthreads`). PROD
  counts the `32·NPW` producer threads; FULL/EMPTY count `32·(NPW+NCW)` (producers + the consumers
  they hand to); CONS counts `32·NCW`.
cfg `70000 + FMT·1000 + NF·100 + S·10 + O` (8 producers, 4 consumers);
`90000 + NF·100 + S·10 + (NPW==12) + 2·(NCW==8)` (fast format, tunable groups).
Wins at B = 64 (consumers no longer wait for the decode of the same warps).

### 5.5 DELTA4-E fast (`Delta4EFast`, FMT 4)
Same bytes and 16-bit word as DELTA4-E (0.507 at 50 %); two encoder changes that remove per-element
work from the decoder:
- **positions are dense-tile shared-memory indices**: `pos = r·64 + ((((c>>3) ^ (r&7)) & 7) << 3) + (c&7)`
  (the swizzled layout of §5.1). Nonzeros are sorted and delta-coded by this index (a permutation
  within each row, so deltas keep the same distribution), and the decoder stores `A[pos]` directly;
- **contiguous exponent window**: `cb[0] = base` maximises the count of exponents in
  `[base, base+14]`; index = exponent − base, 15 = patched. Decode is ALU only:
  `bf16 = ((w & 0x800) << 4) | ((w & 0x780) + (base << 7)) | (w & 0x7f)`.
Patches store the swizzled position. Decode step `expand_step_f<EPL>` (EPL = 8 or 16 elements per
lane). Persistent kernel cfg `80000 + NF·100 + S·10 + O`; warp-specialized §5.4.
Effect (gate+up, 50 %, B = 8): 216 → 192 µs.

### 5.6 DELTA4-E fast2 (`Delta4EFast2`, FMT 5) — current format (used with paired row blocks, §5.7)
Same bytes, positions and codebook window as fast (§5.5); only the bit order of the 16-bit word
changes to `[sign:1 | delta−1:4 | idx:4 | mant:7]` (encoder re-packs the fast words). Decode is then
one add per element with no shifts or ORs for the value:
- `bf16 = (w & 0x87ff) + (base << 7)` (sign stays in bit 15, idx+base lands in the exponent field);
- `delta = ((w >> 11) & 15) + 1`; the no-value case is `(w & 0x780) == 0x780`;
- two words are summed at once for the prefix sum: `(pair >> 11) & 0x000f000f` (SIMD in 32-bit).
Decode step `expand_step_f2<EPL>` (one warp, 32·EPL elements starting at s0):
```
e0 = s0 + lane·EPL;  for each group of 8 words (uint4): v = words if e0+8g < npad else 0
loc  = 8·(#groups in range) + Σ over words ((w >> 11) & 0x000f000f) summed as (lo16 + hi16)   # Σ (delta−1)+1
incl = warp inclusive scan of loc (5 × __shfl_up_sync);   pos = ck[s0 >> 8] + incl − loc
for k in 0..EPL−1 (in order, low half-word first):  e = word k;  pos += ((e >> 11) & 15) + 1
    if (e & 0x780) != 0x780:  A16[pos] = (e & 0x87ff) + (base << 7)
```
Persistent kernel cfg `81000 + NF·100 + S·10 + O`
(81142, 81133, 81242, 81233, 81432, 81822); warp-specialized `77000 + …` (77142, 77242, 77442, 77841, 77832).
Effect: 2–6 % over fast at every batch (results §8.6).

### 5.7 Paired row blocks, 32×32 consumer tile, consumer-side zeroing (2026-11-11, cfg 78xxx / 230xxx / 271xxx)
Measured limits first (`abl_pr.py`, gate+up 50 %, B = 64): W stream alone 180 µs (of which ~14 µs is
the `y.zero_()` + fp32→bf16 cast; slice read+write bandwidth 0.72 TB/s → 97 MB blob ≥ 140 µs);
W + decode 205; W + x + mma 202; full 224. B = 64 is limited by both sides and their imperfect overlap.
- **Paired row blocks** (`Delta4EFast2(W, pair=2)`, template `PH`): tiles are stored in order
  `(rb // PH, kc, rb % PH)`, so consecutive tiles share one x tile. Consumers keep `PH` accumulator sets,
  load x once per `PH` tiles (step `s = g / PH − g0 / PH`), and flush all `PH` row blocks at group end
  (atomics skip exact zeros, so a group cut by a run boundary costs nothing extra). Same bytes, any
  `RB % PH == 0`. Warp-specialized cfg `78000 + NF·100 + S·10 + O` (8P/4C), `79000 + …` (8P/8C);
  persistent kernel with PH = 2: `271000 + NF·100 + S·10 + O` (x is reloaded per tile there; equal or
  slightly faster than unpaired). Effect at B = 64: gate+up 233 → 220–224 µs, down 125 → 118.
- **32×32 consumer warp tile** (template `CL = 1`, NCW = 4, NF ≥ 4): warp `w` covers rows `(w&1)·32 …+32`
  and tokens `(w>>1)·BN/2 …`; per k-step 2 A + BN/32 B `ldmatrix.x4`, each B fragment feeds two mma.
  ldmatrix per tile per warp 16 instead of 20 at BN = 64. cfg `220000 + NF·100 + S·10 + O` (PH = 1),
  `230000 + …` (PH = 2). **230841 is the B = 64 kernel**: gate+up 50 % 217–219 µs, 60 % 201–204, down
  118 / 108, qkv 70 / 64.
- **Consumer-side zeroing** (`CZ`, NCW = 4, CL = 0, NF ≤ 4): each consumer warp zeroes the 16 rows it alone
  reads (4 × 16-byte stores per lane, after `__syncwarp`) before `bar.arrive EMPTY`; producers then skip
  their zero-fill and one PROD barrier per tile. B = 32: gate+up 206.8 → 198.7 µs (60 %: 185 → 178).
  At B = 64 consumers are the bottleneck and it costs 224 → 248, hence NF ≤ 4 only.
- Single encoding for e2e: `--fmt fast2p` (pair = 2) with candidates 271xxx (B ≤ 16), 78242/78442
  (B = 16/32), 78841/230841/230831/230861/245841 (B = 64).

Rejected in the same session (all on gate+up / down, flushed):
| Change | Result |
|---|---|
| Register caps `__launch_bounds__(…, MB)` for 2–3 CTAs/SM (cfg 1xxxxx) | slower everywhere (spills at NF = 8; e.g. 250–270 µs at B = 64) |
| Groups of 4 row blocks (PH = 4) | no better than PH = 2; 128+ registers |
| More TMA stages (S = 6, 8) or a deeper dense ring (NA = 4–6, cfg 24xxxx) | ±1 µs: the W stream is not latency-bound |
| x fragments held in registers across the PH tiles | 168 registers + spills: 224 → 254 µs |
| Direct bf16 output, grouped (cfg 200xxx / 210xxx) | far slower (gate+up B = 64 349 µs) |
| 2 CTAs/SM at B = 64 with the 32×32 tile (80 registers, no spills; PH = 2 spills; configs removed from the code) | 248–252 µs (PH = 1), 280 µs (PH = 2) vs 218 |
| 12 or 16 producer warps (± `setmaxnreg`, sm_120a; cfg 26xxxx) | 12P 221–225, 16P 250–257 vs 8P 217 µs. `setmaxnreg` does compile and run on sm_120a (the extension is now built for 12.0a). The B = 32 kernel is faster at decode because it runs 2 independent CTAs per SM, not because of more producer warps. |

### 5.8 Choosing a config
`Delta4Tiled.mm(x, cfg, ksplit)`; `e2e_tc.cands(fmt, B)` lists candidates (split-K configs × ksplit
{1,2,4,6,8} for DELTA4; persistent configs with 8NF ≤ max(B,8) ≤ 32NF for both). `TCMat.tune` times
each candidate once per (shape, batch) and caches the best. Typical winners: B ≤ 8 → 20142/30142
or 20133/30133; B = 16 → x242/x233; B = 32 → x432/x422; B = 64 → 821 (DELTA4) / 30822.
**v2 (`fast2p`)** candidates: 271142, 271133, 271242, 271233, 271432 (persistent, PH = 2), 78242,
78442, 78432, 78841 (warp-specialized, PH = 2), 230841, 230831, 230861, 245841 (CL = 1, PH = 2),
and since 2026-11-21 634442, 633442, 633841, 634841, 634861 (v5 dual-tile consumer, §5.18);
filtered by 8·NF ≤ max(B, 8) ≤ 32·NF. Typical winners: B ≤ 8 → 271142 / 271133; B = 16 → 271242 /
78242; B = 32 → 78442 (271432 on down); B = 64 → 230841 / 230861 / 245841.

### 5.9 Config number map (`d4tc_mm(..., cfg, ...)`; compiled by default unless marked ALL = only with `-DD4TC_ALL`)
O = max CTAs per SM (launch target), S = TMA/cp.async stages, NF = token fragments (8·NF tokens per CTA).
The ALL kernels are built by `D4TC_ALL=1` in the environment (adds `-DD4TC_ALL`; separate build cache
`torch_ext/d4tc_all`, so the default cache is not touched).

| cfg | Kernel | Format (FMT) | Matrix class | Compiled (NF,S,O) |
|---|---|---|---|---|
| `NF·100+S·10+W8` | split-K `d4tc_kernel` (§5.11) | DELTA4 | `Delta4Tiled` | 13 configs, ksplit ≥ 1 |
| `10000+…` | `d4ws_kernel` (§5.12) | DELTA4 | `Delta4Tiled` | ALL |
| `20000+NF·100+S·10+O` | persistent `d4ps` (§5.3) | 0 DELTA4 | `Delta4Tiled` | (1,4,2) (1,3,3) (2,4,2) (2,3,3) (4,3,2) (4,2,2) (8,2,2) (8,3,1) |
| `30000+…` | persistent `d4ps` | 1 DELTA4-E v1 | `Delta4ETiled` | same 8 |
| `40000+W8·1000+…` | register decode `d4rg` (§5.13) | banded E | `Delta4EBanded` | ALL |
| `50000+…` | persistent `d4ps` | 2 DELTA4-E2 (§5.14) | `Delta4E2Tiled` | ALL |
| `70000+F·1000+NF·100+S·10+O` | warp-spec. `d4wp` 8P/4C (§5.4) | F = 0, 1, 4 | `Delta4Tiled` / `Delta4ETiled` / `Delta4EFast` | (1,4,2) (2,4,2) (4,4,2) (8,4,1) (8,3,2) |
| `75000+…`, `85000+…` | direct bf16 output | 4 | `Delta4EFast` | ALL |
| `76000+…` | `d4wp`, ring of 2 | 4 | `Delta4EFast` | ALL |
| `77000+…` | `d4wp` 8P/4C | 5 fast2 | `Delta4EFast2(W)` | (1,4,2) (2,4,2) (4,4,2) (8,4,1) (8,3,2) |
| `78000+…` | `d4wp` 8P/4C, PH = 2 (§5.7) | 5 | `Delta4EFast2(W, pair=2)` | (2,4,2) (4,4,2) (4,3,2) (8,4,1) (8,3,2) (8,3,1) (4,6,1) (4,8,1) (8,6,1) (8,8,1) (4,6,2) (8,6,2) |
| `79000+…` | `d4wp` 8P/8C, PH = 2 | 5 | pair = 2 | (4,4,2) (8,4,1) (8,3,1) (8,6,1) (8,8,1) |
| `80000+…` | persistent `d4ps` | 4 fast | `Delta4EFast` | same 8 as 20000 |
| `81000+…` | persistent `d4ps` | 5 fast2 | `Delta4EFast2(W)` | (1,4,2) (1,3,3) (2,4,2) (2,3,3) (4,3,2) (8,2,2) |
| `90000+…` | `d4wp` tunable groups | 4 | `Delta4EFast` | ALL |
| `1xxxxx` = `100000+PH·10000+G·1000+NF·100+S·10+MB` | `d4wp` register caps | 5 | pair = PH | ALL |
| `200000+…`, `210000+…` | direct bf16 output, grouped | 5 | pair = 2 / 1 | ALL |
| `220000+NF·100+S·10+O` | `d4wp` CL = 1 (32×32 tile), PH = 1 | 5 | `Delta4EFast2(W)` | (8,4,1) (8,3,1) (4,4,2) |
| `230000+…` | `d4wp` CL = 1, PH = 2 | 5 | pair = 2 | (8,4,1) (8,3,1) (8,6,1) (4,4,2) |
| `24A000+NF·100+S·10+O` (A = ring depth NA) | `d4wp` CL = 1, PH = 2, NA = 4–6 | 5 | pair = 2 | (4: 8,4,1 / 8,6,1 / 4,4,2 / 4,4,1) (5: 8,4,1 / 8,6,1) (6: 8,6,1) |
| `25P000+R·100+S·10+1` (P = producer warps) | `d4wp` 12/16 producers, R = `setmaxnreg` variant | 5 | pair = 2 | 262041 266041 262141 266141 266241 262241 |
| `271000+…` | persistent `d4ps`, PH = 2 | 5 | pair = 2 | (1,4,2) (1,3,3) (2,4,2) (2,3,3) (4,3,2) |
| `371000+…`, `378000+…`, `330000+…` | v3 decoder (§5.16): persistent / 8P4C / CL = 1, all PH = 2 | 6 (chains + XOR) | `Delta4EFast3(W)` | ALL |
| `471000+…`, `478000+…`, `430000+…` | v3 decoder, chains only | 7 | `Delta4EFast2(W, pair=2)` | ALL |
| `571000+…`, `578000+…`, `530000+…` | v4 balanced partition (§5.17): persistent / 8P4C / CL = 1, PH = 2 | 8 | `Delta4EBal(W)` | ALL |
| `63A000+NF·100+S·10+O` (A = NA) | v5 dual-tile consumer (§5.18), CL = 1, PH = 2 | 5 | `Delta4EFast2(W, pair=2)` | 633841 634841 634861 633831 634442 633442 |
| `73A000+…` | v4 + v5 | 8 | `Delta4EBal(W)` | ALL |

The current e2e candidate set (`e2e_tc.cands("fast2p", B)`) is listed in §5.8. Each Python matrix class
checks in `mm()` that the cfg family matches its encoding (`pair`; `xq` for v3).

### 5.10 SpInfer-E (`~/project/spinfer_e/`, SpInfer's code, Apache-2.0)
Unchanged from SpInfer: bitmaps, `TileOffsets_Median`, tiling (`TilingConfigBitmapV3`),
double-buffered x, split-K, MMA, per-lane `maskloadingv1` decode.
Changed: value storage and one expansion pass.
```
per 64×64 tile (SpInfer value order): npad = round_up(count, 32)
blob = [ npad bytes: (sign<<7) | (fp16_mantissa>>3) ][ npad/2 bytes: 4-bit exponent offset, low nibble = even element ]
offsets in bytes; fp16 exponent field = emin + offset   (matrix span ≤ 16; values from bf16 so low 3 mantissa bits are 0)
decode: fp16 = ((byte & 0x80) << 8) | ((emin + nib) << 10) | ((byte & 0x7f) << 3)
```
Kernel `SpMM_Kernel_bitmap_v3E` (`SpMM_E.cuh`): the compressed blob goes by `cp.async` into its own
3456-B shared region; after the wait + barrier, `ExpandBlobToHalf` (all threads, 8 values per
thread per step: one 8-B load, one 4-B load, one 16-B store) writes fp16 into SpInfer's value
region; barrier; SpInfer's unchanged per-lane decode. Two rejected designs, decoding inside the
per-lane path (byte + nibble + table loads; funnel-shifted word loads), were 0.67–0.8× of SpInfer.
SpInfer's shared-memory value region is always placed at its reserved 2304 halves (§9).
Encoder: SpInfer's `InitSparseMatrixA_bitmap_v6`, then re-pack values per tile (`bench_spinfer_e.cu`).

### 5.11 Split-K tiled kernel `d4tc_kernel<NF,S,WARPS>` (cfg `NF·100 + S·10 + (WARPS==8)`)
Grid (⌈B/8NF⌉, R/64, ksplit); CTA = 64 rows × 8·NF tokens × a k-range. S-stage `cp.async` ring
holding [compressed tile | x tile]; per k chunk: wait → `__syncthreads` → issue next load → all
warps expand into dense tile A[i&1] → `__syncthreads` → mma → re-zero the other buffer.
DELTA4 only. Best plain-DELTA4 kernel at batch 64 (`821`, ksplit 6–8): 2 CTAs/SM let one CTA's
expansion overlap the other's mma.

### 5.12 Warp-specialized `d4ws_kernel<NF,S,WMF>` (cfg 10000 + …)
128 rows/CTA; warps 0–3 producers (cp.async + expand both 64-row tiles), warps 4–11 consumers
(mma); hand-off by named barriers (`bar.arrive` / `bar.sync`, ids FULL[2], AEMPTY[2], SEMPTY[S], PROD).
Correct but never fastest. Not used; kept for reference.

### 5.13 Register-decode kernel `d4rg_kernel<NF,S,WARPS>` (cfg `40000 + W8·1000 + NF·100 + S·10 + O`) — tried, slower
Goal: avoid the dense tile (SpInfer-style), to close the batch-64 gap. Format `Delta4EBanded`:
DELTA4-E with each 64×64 tile split into 4 bands of 16 rows (one per MMA warp); deltas restart at
each band (`pos[-1] = band·1024 − 1`); band element counts padded to a multiple of 8;
`ck[4·band + j]` = position before band element 256·j; header int16[16..23] =
`eb1, eb2, eb3, eb4` (band end offsets), `npad`, `nexc`, 0, 0. Kernel, per warp and tile:
decode the band's deltas, set bits in a private 1024-bit band bitmap (shared-memory `atomicOr`),
take an exclusive prefix popcount over the 32 words, then each lane gathers its 32 A-fragment
values (`rank = prefix[word] + popc(word & below)`, value = `words[band start + rank]`) and runs
`mma` from registers; patches are applied by the owning lane. One block barrier per tile, no zero-fill.
Correct (`test_d4tc.py R`), but **0.4–0.7× of the dense-tile DELTA4-E kernel**. Ablation on gate+up
at B = 8 (`ablate_rg.py`): loads 170 µs, + bitmap build 37 µs, + gather 207 µs, against + 56 µs
for the dense-tile kernel's scatter and zero-fill. Merging each lane's bits per word before
`atomicOr` did not help. Reason: SpInfer's per-lane gather is cheap because its bitmap is stored;
with delta positions the bitmap must first be rebuilt on chip, and then the same gather is paid
on top. **Conclusion: for delta-coded positions, scattering into a dense shared-memory tile is the
better decode.** Not used by default.

### 5.14 DELTA4-E2: 2-bit position codes (`Delta4E2Tiled`, persistent kernel FMT=2, cfg 50000 + …) — tried, slower
Format: positions as 2-bit codes (0–2: next nonzero 1–3 positions ahead and owns the next value;
3: skip 3 positions, no value; gap g = (g−1)//3 escapes + code (g−1)%3); values only for nonzeros,
as a byte array (sign | 7 mantissa bits) + nibble array (exponent index, 15 = patched), same codebook
and patches as DELTA4-E. Checkpoints every 512 codes (position before, values before). Blob:
`[int16 ckpos[10], ckcnt[10], ncpad, nvpad, nexc, 0][codes, 16/uint32][value bytes][nibbles][patches]`.
Decode: one warp per 512 codes; each lane takes 16 codes, one warp scan of the packed
(values << 16 | positions) gives its start position and value index; scatter into the dense tile.
Bytes vs dense: **0.457** at 50 % (DELTA4-E 0.507), as predicted (~0.14 escape codes per nonzero).
Correct (`test_d4tc.py E2`), but **0.66–0.96× of DELTA4-E** (scalar byte + nibble loads per value,
branches on escapes; DELTA4-E reads 8 elements with one 16-byte load). Streaming the values
through 64-bit register windows instead was worse (0.47–0.86×). **Conclusion: the 10 % byte
saving does not survive the costlier decode; DELTA4-E's 16-bit word (4-bit delta + 12-bit value)
is the better trade-off in this kernel.** Logs: `bench_e2_50_v1.log` (scalar), `bench_e2_50_v2.log` (windowed).

### 5.15 Tried and rejected on 2026-11-11
| Change | Result |
|---|---|
| Triple dense buffer in the persistent kernel (one barrier per tile instead of two) | slower at B ≥ 32 (+8 KB shared memory lowers occupancy): down B = 32 131 → 156 µs |
| Dense exponent-coded LM head (FMT 3: 12-bit values, 92,817 patches, 0.873 vs 1.159 GiB) | 2.08 ms vs cuBLAS 1.65 ms: per-tile overhead of the persistent kernel too high for 152k dense tiles |
| Per-shape choice DELTA4 / DELTA4-E in e2e + LM head codec | e2e 1.18 / 1.24 / 1.19 / 1.14 / 1.06× (B 1/4/16/32/64), below the plain DELTA4 run (both regressions above were in that build) |
| Direct bf16 output (last CTA of a row block casts, no zero-fill + cast kernels) | slower: the extra counter atomics and serialised tail cost more than the ~10 µs saved |
| Tunable producer/consumer groups (cfg 90000+: 12 producers, 8 consumers) | no gain over 8P/4C; more warps lower occupancy |
| Ring of 2 dense tiles instead of 3 in the warp-specialized kernel (cfg 76000+) | slower at B ≥ 32: producers stall on EMPTY |
| 16 elements per lane in the decode step (kept) | one decode round per tile at 50 %: gate+up B = 8 225 → 217 µs, down 122 → 117 µs |

### 5.16 DELTA4-E v3 decoder (FMT 6 / 7, `Delta4EFast3`, cfg 3xxxxx / 4xxxxx) — tried 2026-11-17, correct, not faster
Motivation: the profile (§8.12) showed ~55 % of shared-store wavefronts are bank-conflict replays and 25–29 %
"wait" stalls. Two decoder changes, same bytes, still bit-exact:
- **Split dependency chains** (FMT 6 and 7, `expand_step_f3<EPL, XQ>`): per 32-bit word (two elements)
  `dd = ((w >> 11) & 0x000f000f) + 0x00010001` gives both deltas; the running position advances once per
  word, `qb = P + (lo + hi)`, `qa = qb − hi`, and each group of 8 elements starts from its own precomputed
  block sum, so a lane has two independent chains of 4 adds instead of one chain of 16.
- **XOR coding order** (FMT 6 only, encoder `xq=True`): nonzeros are sorted and delta-coded by
  `q = pos ^ ((pos >> 5) & 0x3e)` (an involution: bits 1–5, the bank, XORed with the row bits 6–10); the
  decoder stores at `pos = q ^ ((q >> 5) & 0x3e)`; patches keep the real `pos`. Intended to give the 32
  lanes' simultaneous stores 32 different banks.
Configs (only with `D4TC_ALL=1`, §5.9): FMT 6 `371xxx` persistent PH = 2, `378xxx` 8P/4C PH = 2, `330xxx` CL = 1
PH = 2 (matrix `Delta4EFast3(W)`); FMT 7 (chains only, on `Delta4EFast2(W, pair=2)`): `471xxx`, `478xxx`, `430xxx`.
Correctness: `D4TC_ALL=1 python3 test_d4tc.py V3`: all pass (bit-exact).

Results, bare-metal card, flushed (`delta4/logs/2_tensorcore/bench_v3_fullcard.log`, µs, best config of each family):
| Layer | B | v2 | chains only (FMT 7) | chains + XOR (FMT 6) |
|---|---|---|---|---|
| gate+up 50 % | 8 / 32 / 64 | 108.5 / 112.6 / 120.8 | 108.5 / 113.6 / 120.8 | 109.6 / 114.7 / 122.8 |
| down 50 % | 8 / 32 / 64 | 64.5 / 66.5 / 68.6 | 64.5 / 66.5 / 68.6 | 65.5 / 67.6 / 69.6 |
| gate+up 60 % | 8 / 32 / 64 | 94.2 / 99.3 / 112.6 | 94.2 / 100.3 / 112.6 | 94.2 / 101.4 / 113.6 |
| down 60 % | 8 / 32 / 64 | 55.3 / 59.4 / 63.5 | 55.3 / 59.4 / 63.5 | 56.3 / 60.4 / 65.5 |
qkv / o_proj: within ±1 µs for all three.

Why (ncu, `delta4/logs/2_tensorcore/prof_v3_fullcard.log`, gate+up 50 % B = 64): shared-store conflict wavefronts
4.40 M (v2) → 4.36 M (FMT 7) → 4.27 M (FMT 6, only −3 %); "wait" stall samples 2988 / 3023 / 2962 (unchanged);
instructions 66.1 M / 66.7 M / 70.3 M (+6 % for the XOR). Lessons:
- the conflicts are not a regular pattern that a permutation can remove: each lane's run starts at a
  data-dependent position, so 32 simultaneous 2-byte stores land on effectively random banks (expected
  ≈ 3 wavefronts per store for 32 random addresses). Any decoder that scatters values to positions found by
  a prefix sum pays this; only a decoder where each lane owns *fixed* positions (bitmap-style, writing its
  16 positions as two 16-byte stores including zeros) avoids it;
- the "wait" stalls are not the delta chain (shortening it changed nothing); they come from the other
  fixed-latency sequences of the decode and the hand-offs.

### 5.17 DELTA4-E v4: balanced per-tile decode partition (FMT 8, `Delta4EBal`, cfg 571xxx / 578xxx / 530xxx) — tried 2026-11-21, correct, not faster
Motivation (instruction-level profile, §8.13): at 50 % sparsity a tile has npad ≈ 2,100 > 8·256, so the decoder takes
steps of 512 elements (16 per lane): only 5 of 8 warps get work, the critical path is 16 elements/lane (ideal ≈ 8.2),
and the PROD / block barriers after the decode are the top stall (10–31 % of samples).
Format (same bytes, header only): the encoder stores a per-tile run length `e = max(2, 2·⌈npad/512⌉)` (even,
8·32·e ≥ npad) in `hdr[18]` and the 8 warp checkpoints `ck[w]` = position before element 32·e·w (w < 8; the
other 8 slots −1). Decode: warp w, lane l decodes elements `(32w + l)·e … +e` with one warp scan; v4b instantiates
the step per e (`expand_bal_t<E>`, tile-uniform `switch`) with the widest aligned loads (16 B if e % 8 = 0, 8 B if
e % 4 = 0, else 4 B at an odd word stride). Kernels: FMT 8 branch in `d4ps` and `d4wp` (8 decoding warps).
Encoder `Delta4EFast2(W, pair=2, bal=True)` = `Delta4EBal(W)`; configs only with `D4TC_ALL=1` (§5.9).
Results, bare-metal card (best config per family; v4 from `bench_v4_dev.log`, v2/v4b from `bench_v4b_dev.log`; µs):
| | B=8 | B=32 | B=64 |
|---|---|---|---|
| gate+up 50 % v2 / v4 / v4b | 109.5 / 112.6 / 109.6 | 112.6 / 118.8 / 115.7 | 120.8 / 136.2 / 129.0 |
| gate+up 60 % v2 / v4b | 94.2 / 94.2 | 100.4 / 105.5 | 110.6 / 124.9 |
| down 60 % v2 / v4b | 55.3 / 55.3 | 60.4 / 61.4 | 63.5 / 67.6 |
Counters (gate+up 50 %): v4 executed +36 % instructions (the runtime e loop is unrolled to the maximum 8 words with
predicates) and 3× shared-load conflicts; v4b removed both (load conflicts 0, store conflicts −11 %), and cut barrier
stalls at B = 8 by 21 %, but still executes +10–14 % instructions (8 warps pay the per-step scan and setup instead of
5). At B ≤ 16 it ties v2 (±3 %); at B = 32–64 it loses 4–13 % because there the decode warps are not the bottleneck
and their extra instructions take issue slots from the tensor-core warps. Combined with v5 (cfg 73xxxx) it is also
slower than v5 alone (gate+up B = 64: 126.9 vs 118.8 µs).

### 5.18 DELTA4-E v5: dual-tile consumer (cfg 63A000 + NF·100 + S·10 + O, A = ring depth) — adopted 2026-11-21
Motivation (§8.13): at B = 64 the tensor-core warps are the bottleneck (producers wait on EMPTY 8.7 %, consumers on
FULL 2 %); 45 % of their samples are "wait" (HMMA → HMMA accumulator dependencies) and 22 % integer address math.
Kernel-only change on the v2 paired encoding (`Delta4EFast2(W, pair=2)`), `d4wp_kernel<…, DUAL = true>` with
PH = 2 and CL = 1:
- when tile g is the first of a pair (g even) and g+1 is in the run, the consumers `bar.sync FULL` both ring slots,
  then run one k loop over both tiles: per k step 2 + 2 A `ldmatrix.x4` (one per tile and row fragment), each B
  `ldmatrix.x4` feeds both tiles, 16 HMMA into 2 × 8 independent accumulators; then `bar.arrive EMPTY` for both
  slots, flush both row blocks at group end, release the x buffer. A pair split by a run boundary uses the
  single-tile path;
- `ldmatrix` byte offsets are computed once per lane (`aoffL[2][4]`, `boffL[WN2/2][4]`) and added to the 32-bit
  shared base of the slot (`ldsm4a`), instead of being re-derived every k step (alone this is neutral, ±2 µs);
- ring depth NA = 3 or 4 (NA = 4 lets the producers fill two slots while the consumers hold two).
Configs (default build): 633841, 634841, 634861, 633831 (B = 64), 634442, 633442 (B = 32); added to `cands("fast2p")`.
Results, bare-metal card, two separate sessions (`bench_v5.log`, `bench_v45.log`, µs, best v5 config vs best v2):
| B = 64 | v2 | v5 | gain |
|---|---|---|---|
| gate+up 50 % | 120.8 | 118.8–119.8 | 1–2 % |
| gate+up 60 % | 110.6 | 107.5 | 3 % |
| down 60 % | 61.4–63.5 | 60.4–61.4 | 2–3 % |
| qkv 60 % | 40.9 | 38.9–39.9 | 2–5 % |
| down 50 %, o_proj, qkv 50 % | | | ±1 µs |
B = 32: tie (±1 µs). Counters (gate+up 50 %, B = 64, `ncu_v5.log`): kernel 108.6 → 104.5 µs, instructions −8 %,
"wait" stalls −9 %, DRAM 63 → 66 % of peak; barrier stalls +20 %: the consumers now wait for the producers, so the
two sides are close to balanced and neither change alone moves the kernel far.

---

## 6. Integration (`delta4/e2e_tc.py`)
- Every decoder linear is replaced: q/k/v fused into one 6144×4096 matrix and gate/up into one
  24576×4096 (`TCFused`: the first projection computes all outputs and the others return slices),
  o_proj and down_proj as `TCLinear`. LM head and embedding stay dense bf16.
- One decode step (forward, argmax, token write-back, position +1) is captured as **one CUDA
  graph** with `StaticCache`. B sequences, each with a different one-token prompt, 64 steps,
  median of 3 runs. tok/s = B·(steps−1)/time.
- Weight memory at 50 %: 15.26 GiB → 10.52 GiB (DELTA4) / 8.88 GiB (DELTA4-E v1 and v2).
- Formats: `--fmt d4 | d4e | fast2 | fast2p` (default `fast2p` = v2 paired); `cands(fmt, B)` lists the
  configs that `TCMat.tune` times per (shape, batch).

---

## 7. Correctness
- `test_d4tc.py`: every compiled config × 7 matrices (dense, 50/70/99 % random, all-zero, mixed
  rows with empty and single-element rows and an empty tile, 2:4 pattern) × B ∈ {1,3,8,17,64,200}
  × ksplit {1,3}, against fp32 `x @ Wᵀ` (max error / max |ref| < 1e-2). All pass; the only
  failures are configs that request more shared memory than exists (rejected before launch).
- `test_d4tc.py E`: DELTA4-E on the same matrices with exponents folded to 11 values, plus one with
  20 exponents (91 patches). Must match fp32 and equal DELTA4's output to 1e-5. All pass.
- `test_d4tc.py F`: suites F (v2 layout, FMT 4), F2 (fast2 word, FMT 5, unpaired) and FP (paired,
  PH = 2; matrices with an odd row-block count are skipped) on the same matrices plus a 20-exponent
  matrix (patches), B ∈ {1, 3, 8, 17, 64}. All pass.
- `D4TC_ALL=1 python3 test_d4tc.py V3`: the v3 decoder suites F3 (`Delta4EFast3`) and F7; all pass.
- SpInfer-E: output **byte-identical** to (fixed) SpInfer for every matrix, N and split-K.

---

## 8. Benchmarks: methodology and commands
- **Kernel timing:** `bench_spmv.bench()`: zero a 512 MB buffer before every call (flushes L2),
  CUDA events, median. cuBLAS baseline = `F.linear(x, W)` in bf16 (or fp16 `cublasGemmEx` with
  tensor-op default in SpInfer's harness).
- **Why flush:** decoding reads ~15 GB of weights per token, so no layer is L2-resident when it
  runs. Warm-L2 loops overstate sparse kernels whose compressed matrix fits in L2 (§8.4).

```bash
cd ~/project/delta4
run -t 1500 test_d4tc.py            # correctness, DELTA4 + all kernels
run -t 1500 test_d4tc.py E          # correctness, DELTA4-E
run -t 3600 bench_d4e.py 50         # cuBLAS vs DELTA4 vs DELTA4-E, layer 17, B 1..64 (also 60, 70)
run -t 3000 ablate_d4tc.py          # where the time goes (abl switches)
run -t 3000 e2e_tc.py /data/models/Qwen3-8B-wanda-50 --fmt d4e
run -t 7200 headtohead.py           # vs SpInfer / Flash-LLM, flushed (add --warm for their method)
run -t 2400 test_d4tc.py F          # correctness, v2 formats and kernels
run -t 3600 e2e_tc.py /data/models/Qwen3-8B-wanda-50 --fmt fast2p   # end to end, v2
run -t 7000 headtohead2.py 50 60    # v2 vs SpInfer / SpInfer-E (bug-fixed), same session
run -t 7000 headtohead4.py 50 60    # v2 vs Flash-LLM / SpInfer / cuBLAS, same session
run -t 3000 bench_pr.py 50 60       # v2 config families at B = 8..64
run -t 1500 abl_pr.py               # v2 stage ablation (abl bits 1 decode, 2 mma, 4 x loads)
run -t 900 floor.py                 # slice bandwidth and zero-fill / cast overhead
cd ~/project/spinfer_e && run -t 5400 run_spinfer_e.py   # SpInfer vs SpInfer-E (after export_mats.py)
```
SpInfer build (login node): `cd /data/baselines/SpInfer/build && make SMS=120 CUDA_PATH=/usr/local/cuda-13.3`;
the flushed harness is `kernel_benchmark/spmm_test_flush.cu` (`build_flush.sh`).
SpInfer-E build: `nvcc -O3 -std=c++17 -maxrregcount=255 --use_fast_math -gencode arch=compute_120,code=sm_120 bench_spinfer_e.cu -o bench_spinfer_e -lcublas -lcusparse`.

### 8.1 Per layer vs cuBLAS (best of DELTA4 / DELTA4-E; `bench_d4e_{50,60,70}_final.log`)

| Layer (R×C) | 50 % B=1 | 50 % B=8 | 50 % B=32 | 50 % B=64 | 60 % B=8 | 70 % B=8 |
|---|---|---|---|---|---|---|
| fused qkv 6144×4096 | 1.45× | 1.50× | 1.44× | 1.14× | 1.84× | 2.06× |
| k_proj 1024×4096 | 1.50× | 1.25× | 1.12× | 1.00× | 1.45× | 1.50× |
| o_proj 4096×4096 | 1.40× | 1.44× | 1.32× | 1.06× | 1.62× | 2.00× |
| fused gate+up 24576×4096 | 1.34× | 1.52× | 1.42× | 1.28× | 2.04× | 2.34× |
| down_proj 4096×12288 | 1.36× | 1.68× | 1.53× | 1.35× | 2.23× | 2.55× |

Before the swizzled layout (`bench_d4e_50_v4.log`), batch ≤ 16 on the MLP was 3–10 % higher
(down 1.79–1.81×). The swizzle traded that for batch-64 gains; a per-config layout choice is open.

### 8.2 End to end, Wanda 50 % (`e2e_tc_50_{d4,d4e}.log`)

| Batch | Dense tok/s | DELTA4 tok/s | Speedup | DELTA4-E speedup |
|---|---|---|---|---|
| 1 | 43.0 | 53.8 | **1.25×** | 1.18× |
| 4 | 159.7 | 205.0 | **1.28×** | 1.21× |
| 16 | 571.1 | 716.8 | **1.26×** | 1.20× |
| 32 | 1014.8 | 1223.6 | **1.21×** | 1.18× |
| 64 | 1708.1 | 1856.2 | **1.09×** | 1.03× |

Gap to the per-layer numbers: gate+up and down are ~72 % of the step and run 1.3–1.5× at batch
1–4; each sparse linear adds two small kernels (zero-fill for the atomics, fp32→bf16 cast),
≈ 0.8 ms per ~19 ms step. Token identity vs the dense model: 60–77 % at B ≥ 4 (fp32 summation
order differs; greedy decoding branches at near-ties).

### 8.3 Head to head, L2 flushed (`headtohead_flushed.log`; µs, lower is better)

| Layer | N | DELTA4-E (ours) | SpInfer | Flash-LLM | cuBLAS |
|---|---|---|---|---|---|
| 50 % fused gate+up | 8 | 229 | 224 | 345 | 335 |
| 50 % down_proj | 8 | **125** | 126 | 204 | 206 |
| 50 % fused qkv | 8 | **70** | 73 | 111 | 102 |
| 60 % fused gate+up | 8 | **168** | 198 | 290 | 335 |
| 60 % down_proj | 8 | **94** | 106 | 169 | 204 |
| 50 % fused gate+up | 64 | 309 | **246** | 367 | 341 |

These SpInfer numbers come from its unfixed harness (§9); its timing is unaffected by the fix (§8.5).

### 8.4 Warm vs flushed (why the methodology matters)
SpInfer's own harness (warm L2): down_proj 50 % N=8 = 56 µs, i.e. ~1.0 TB/s for its ~56 MB
compressed matrix, above the 0.69 TB/s DRAM peak. Flushed: 126 µs. In the warm harness cuBLAS on
4096×4096 also ran at 1.9 TB/s. Warm numbers are in `headtohead_warm.log`.

### 8.5 SpInfer-E vs SpInfer (fixed), flushed (`spinfer_e/logs/spinfer_e_v2.log`)
Bytes vs dense: SpInfer 0.566 → SpInfer-E 0.443 (50 %); 0.466 → 0.368 (60 %).

| Matrix | N=8 | N=16 | N=32 | N=64 | (SpInfer-E vs cuBLAS, N=8) |
|---|---|---|---|---|---|
| 50 % down_proj | **1.17×** | 1.18× | 1.18× | 1.09× | 1.89× |
| 50 % fused gate+up | **1.16×** | 1.17× | 1.16× | 1.04× | 1.71× |
| 50 % fused qkv | 1.09× | 1.09× | 1.06× | 1.03× | 1.52× |
| 60 % down_proj | 1.12× | 1.13× | 1.13× | 1.04× | 2.12× |
| 60 % fused gate+up | 1.13× | 1.13× | 1.12× | 1.02× | 1.89× |
| 60 % fused qkv | 1.07× | 1.05× | 1.05× | 1.00× | 1.62× |
| 60 % o_proj | 0.98× | 0.98× | 1.00× | 1.02× | 1.49× |

50 % o_proj cannot run on SpInfer: one tile holds 2768 values, above its 2304 per-tile limit.
SpInfer-E gains 12–18 % of a possible 22 % on the large matrices; the extra barrier per tile
costs the rest.

---

### 8.6 fast2, same-session head-to-head, L2 flushed (`delta4/logs/2_tensorcore/headtohead2.log`; µs)
Ours = best fast2 config (persistent 81xxx for N ≤ 16, warp-specialized 77xxx for N ≥ 32); SpInfer
with the 2304 fix; SpInfer-E = §5.10. Ratio = SpInfer / ours.

| Layer (50 %) | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|
| qkv 6144×4096 | 63.5 vs 72.7 (1.15) | 65.5 vs 73.7 (1.12) | 67.6 vs 73.7 (1.09) | 71.7 vs 80.9 (1.13) |
| gate+up 24576×4096 | 190.5 vs 225.3 (1.18) | 196.6 vs 229.3 (1.17) | 206.8 vs 235.5 (1.14) | 236.5 vs 243.7 (1.03) |
| down 4096×12288 | 110.6 vs 127.0 (1.15) | 110.6 vs 127.0 (1.15) | 114.7 vs 129.0 (1.12) | 124.9 vs 135.2 (1.08) |
| o_proj 4096×4096 | 49.2 | 49.2 | 50.2 | 53.2 (SpInfer: a tile has 2768 values > its 2304 limit) |

| Layer (60 %) | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|
| qkv | 55.3 vs 65.5 (1.18) | 57.3 vs 66.6 (1.16) | 59.4 vs 67.6 (1.14) | 68.6 vs 75.8 (1.10) |
| o_proj | 44.0 vs 48.1 (1.09) | 45.1 vs 49.2 (1.09) | 46.1 vs 50.2 (1.09) | 51.2 vs 56.3 (1.10) |
| gate+up | 152.6 vs 200.7 (1.32) | 172.0 vs 202.8 (1.18) | 182.3 vs 208.9 (1.15) | 220.2 vs 221.2 (1.00) |
| down | 92.2 vs 106.5 (1.16) | 94.2 vs 108.5 (1.15) | 97.3 vs 109.6 (1.13) | 116.7 vs 117.8 (1.01) |

vs cuBLAS: 1.44–2.21×. SpInfer-E (our exponent codec inside SpInfer) is within ±4 % of ours on the
MLP layers.

### 8.7 End to end with fast2 (`delta4/logs/2_tensorcore/e2e_tc_{50,60}_fast2.log`; ms/step, tokens/s)
| Wanda | B=1 | B=4 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| dense | 23.47 (42.6) | 25.25 (158) | 28.33 (565) | 31.87 (1004) | 37.68 (1699) |
| 50 % fast2 | 16.20 (61.7) **1.45×** | 17.22 (232) **1.47×** | 19.94 (803) **1.42×** | 23.69 (1351) **1.35×** | 31.63 (2024) **1.19×** |
| 60 % fast2 | 14.01 (71.4) **1.67×** | 14.80 (270) **1.70×** | 19.19 (834) **1.46×** | 22.61 (1415) **1.39×** | 31.29 (2045) **1.20×** |
Weights 15.26 → 8.88 GiB (50 %), 7.59 GiB (60 %). Previous best (plain DELTA4): 1.25/1.28/1.26/1.21/1.09×.
Token agreement with dense is 50–100 % (fp32 atomic order differs; greedy decoding diverges at near-ties).

### 8.8 Same-session head-to-head on the MIG slice, paired fast2 (superseded by §8.14; `delta4/logs/2_tensorcore/headtohead3.log`; µs, flushed; ratio = SpInfer / ours)
One encoding per matrix (`Delta4EFast2(W, pair=2)`), best of the `fast2p` candidates per batch.

| 50 % | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|
| qkv | 63.5 / 72.7 **1.15** | 65.0 / 72.8 **1.12** | 67.6 / 74.3 **1.10** | 69.6 / 80.9 **1.16** |
| gate+up | 188.4 / 225.3 **1.20** | 191.7 / 228.4 **1.19** | 197.9 / 235.0 **1.19** | 213.0 / 243.7 **1.14** |
| down | 108.5 / 127.0 **1.17** | 110.6 / 128.0 **1.16** | 112.6 / 129.0 **1.15** | 115.7 / 136.2 **1.18** |
| o_proj | 49.2 | 49.2 | 52.2 | 53.2 (SpInfer cannot run: tile > 2304 values) |

| 60 % | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|
| qkv | 55.3 / 65.5 **1.18** | 55.3 / 66.6 **1.20** | 58.5 / 66.6 **1.14** | 63.5 / 74.8 **1.18** |
| o_proj | 43.0 / 48.1 **1.12** | 44.0 / 48.1 **1.09** | 45.1 / 49.2 **1.09** | 47.1 / 56.3 **1.20** |
| gate+up | 151.6 / 200.7 **1.32** | 168.6 / 203.0 **1.20** | 176.1 / 207.8 **1.18** | 195.6 / 220.4 **1.13** |
| down | 92.2 / 107.5 **1.17** | 92.2 / 108.3 **1.18** | 94.2 / 109.6 **1.16** | 105.2 / 117.8 **1.12** |

vs SpInfer-E (our codec inside SpInfer): 0.97–1.16×. vs cuBLAS: 1.40–2.22×.

### 8.9 End to end, paired fast2 (`delta4/logs/2_tensorcore/e2e_tc_{50,60}_fast2p.log`; ms/step, tokens/s, speedup vs dense)
| Wanda | B=1 | B=4 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| 50 % | 16.02 (62.4) **1.46×** | 17.06 (235) **1.48×** | 19.59 (817) **1.44×** | 23.09 (1386) **1.37×** | 30.43 (2104) **1.23×** |
| 60 % | 13.93 (71.8) **1.68×** | 14.72 (272) **1.72×** | 18.54 (863) **1.53×** | 22.17 (1443) **1.43×** | 29.65 (2158) **1.27×** |

### 8.10 v2 vs Flash-LLM, same session (`delta4/logs/2_tensorcore/headtohead4.log`; flushed; ratio = Flash-LLM / ours)
Flash-LLM / SpInfer / cuBLAS-fp16 from SpInfer's `spmm_test_flush` (random weights at the same sparsity,
best split-K of 1/3/5/7); ours on the real layer-17 matrices, best `fast2p` config.

| 50 % | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|
| qkv | 63.5 / 111 **1.75** | 64.5 / 114 **1.77** | 67.6 / 116 **1.72** | 69.6 / 114 **1.64** |
| o_proj | 49.2 / 78 **1.59** | 49.2 / 79 **1.61** | 52.4 / 79 **1.51** | 52.8 / 79 **1.50** |
| gate+up | 189.9 / 347 **1.83** | 192.5 / 352 **1.83** | 198.7 / 362 **1.82** | 219.1 / 368 **1.68** |
| down | 108.5 / 204 **1.88** | 110.8 / 204 **1.84** | 113.4 / 205 **1.81** | 117.8 / 205 **1.74** |

| 60 % | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|
| qkv | 55.3 / 91 **1.65** | 56.3 / 92 **1.63** | 59.4 / 93 **1.57** | 63.5 / 92 **1.45** |
| o_proj | 43.0 / 69 **1.60** | 43.0 / 69 **1.60** | 45.1 / 69 **1.53** | 48.1 / 68 **1.41** |
| gate+up | 153.6 / 292 **1.90** | 172.2 / 296 **1.72** | 181.2 / 306 **1.69** | 202.7 / 310 **1.53** |
| down | 92.2 / 169 **1.83** | 93.6 / 170 **1.82** | 96.4 / 171 **1.77** | 109.1 / 170 **1.56** |

Same run, SpInfer on random weights: ours 1.03–1.29× (on real weights, fixed: §8.8). cuBLAS bf16: 1.42–2.21×.
Flash-LLM itself is 0.88–1.26× of cuBLAS-fp16 here (slower than cuBLAS at 50 % on qkv / o_proj / gate+up).

### 8.11 Full card (GPU 5, MIG off: 188 SMs, ~1.46 TB/s; `delta4/profile/reports/time_fullcard.log`; flushed, µs)
Same kernels, same encoding, best `fast2p` config, vs cuBLAS `F.linear` bf16 on the same card.

| 50 % | B=1 | B=8 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| qkv | 38.9 **1.71×** | 39.9 **1.67×** | 40.9 **1.68×** | 42.0 **1.46×** | 45.0 **1.48×** |
| o_proj | 31.7 **1.58×** | 32.7 **1.31×** | 31.7 **1.39×** | 32.7 **1.41×** | 34.8 **1.30×** |
| gate+up | 109.6 **1.54×** | 108.5 **1.80×** | 110.6 **1.79×** | 112.6 **1.76×** | 120.8 **1.66×** |
| down | 63.5 **1.65×** | 63.5 **1.65×** | 64.5 **1.64×** | 66.5 **1.63×** | 67.6 **1.76×** |

| 60 % | B=1 | B=8 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| qkv | 34.8 **1.88×** | 34.8 **1.91×** | 36.8 **1.86×** | 36.9 **1.67×** | 40.9 **1.63×** |
| o_proj | 28.6 **1.75×** | 28.6 **1.50×** | 28.6 **1.54×** | 29.7 **1.59×** | 30.7 **1.47×** |
| gate+up | 94.2 **1.79×** | 94.2 **2.08×** | 96.3 **2.05×** | 100.3 **1.98×** | 112.6 **1.78×** |
| down | 55.3 **1.89×** | 55.3 **1.89×** | 57.3 **1.82×** | 59.4 **1.83×** | 63.5 **1.87×** |

The speedups over cuBLAS hold on the full card (slice: 1.40–2.22×; full card: 1.30–2.08×), and our
absolute times drop 1.6–1.8× with twice the SMs and bandwidth: the method scales with the hardware.

### 8.12 Nsight Compute profile, gate+up 50 %, full card (`delta4/profile/reports/*.ncu-rep`, `--set full`)
| | B=8 (271142, persistent) | B=32 (78442, warp-spec.) | B=64 (230841, warp-spec. 32×32) |
|---|---|---|---|
| Kernel time under ncu (base clocks) | 88.3 µs | 96.7 µs | 107.9 µs |
| DRAM throughput | 1.17 TB/s, **73 %** of peak | 1.10 TB/s, **69 %** | 1.02 TB/s, **64 %** |
| SM busy / issue active | 45 % / 47 % | 37 % / 38 % | 37 % / 38 % |
| Registers / warps per SM / occupancy | 54 / 16 / 33 % (2 CTAs) | 151 / 12 / 25 % (1 CTA) | 137 / 12 / 25 % (1 CTA) |
| Shared-memory wavefronts: actual vs ideal | 11.7 M vs 7.3 M (**+60 %**) | — | 16.0 M vs 11.8 M (**+36 %**) |
| Shared-store bank-conflict wavefronts | 4.07 M of 7.43 M | 4.32 M of 7.63 M | 4.39 M of 7.70 M |
| Top warp stalls (sampled) | barrier 27 %, wait 17 %, short scoreboard 10 %, issuing 10 % | wait 25 %, barrier 22 %, short scoreboard 13 %, issuing 13 % | wait 29 %, barrier 21 %, short scoreboard 13 %, issuing 13 % |
| Global-memory stall (long scoreboard) / tensor-pipe throttle | 3 % / 3 % | 5 % / 3 % | 5 % / 5 % |

What it shows:
1. **Not DRAM-bound yet**: 64–73 % of peak bandwidth. The remaining time is issue- and latency-bound on
   the SM side, so *fewer bytes* (bitmap/hybrid position code, §10) is not the first lever; decoder efficiency is.
2. **Decoder shared-memory stores conflict**: about 55 % of store wavefronts are bank-conflict replays. Each lane
   decodes a contiguous run of 8–16 elements, so the 32 lanes' simultaneous 2-byte stores land ~32 positions apart
   in a 128-byte row and hit the same banks.
3. **"wait" stalls (25–29 %)** = fixed-latency dependency chains: the serial `pos += delta` inside each lane's run.
4. **"barrier" stalls (21–27 %)** = producer/consumer hand-off (and the block-wide barriers in the persistent kernel).
   A deeper ring did not help (§5.7), so this is per-tile imbalance between decode and mma, not lack of buffering.
5. **Tensor cores and global loads are not the limit** (≤ 5 % each). Occupancy is register-limited at B ≥ 32 (1 CTA/SM).

Levers this pointed to: (a) conflict-free decode stores via an encoder permutation and (b) shorter
dependency chains in the decoder. Both were implemented as the v3 decoder (§5.16): correct, but **not faster**;
the conflicts come from data-dependent scatter (not a fixable pattern) and the "wait" stalls are not the delta
chain. Remaining levers: (c) a fixed-position (bitmap-style) decode that writes whole 16-byte chunks including
zeros (no zero-fill, no scattered stores), which is also the hybrid position code of §10; (d) better decode/mma
balance per tile. Profiling procedure (needs GPU performance-counter access; bare-metal card):
`delta4/profile/run_fullcard.sh`.

### 8.13 Instruction-level profile (SASS stall sampling, bare-metal card) and the v4 / v5 iteration (2026-11-21)
Per-instruction stall samples (`ncu --page source --print-source sass --csv` on the §8.12 reports; analysis
script: sums by warp role and opcode). Barrier stalls are attributed to the instruction after `BAR.SYNC`.
| Kernel (gate+up 50 %) | Top stall locations (share of all samples) |
|---|---|
| B = 8, persistent 271142 | block barriers after expansion / mma: 18.7 % + 12.3 % |
| B = 32, 78442 | PROD barrier after decode (waiting for the slowest decode warp) 10.2 %; TMA mbarrier wait 8.7 % |
| B = 64, 230841 | PROD barrier 9.7 %; producers waiting on EMPTY (consumers behind) 8.7 %; consumers on FULL 2.1 % |
B = 64 by warp role: producers 68 % of samples (barrier 28 %, wait 20 %, short scoreboard 16 %); consumers 32 %
(wait 45 %, HMMA 25 % of their samples, IADD/IMAD address math 22 %). Also a per-tile global `LDG.U8` of `cb[0]`
in the decoder (1–2 %; v4 uses `cbx[0]` from shared memory instead).
Two root causes and the experiments they led to:
1. decode imbalance (5 of 8 warps busy per tile) → v4 / v4b balanced partition (§5.17): balances the barrier but adds
   instructions; ties at B ≤ 16, loses at B ≥ 32;
2. consumer-bound B = 64 → v5 dual-tile consumer (§5.18): 1–5 % faster at B = 64, adopted.
After v5 the B = 64 pipeline is close to balanced (barrier stalls rise as wait stalls fall), DRAM at 66 % of peak.
Profiling procedure: `delta4/profile/run_session.sh` (bare-metal card, performance-counter access), target
`delta4/profile/prof_cfg.py`; reports `delta4/profile/reports_v4v5/` (`.ncu-rep` files not in the repository).

**Profiling setup (all of §8.12–8.13).** Nsight Compute 2026.2.0 on the bare-metal RTX PRO 6000 (188 SMs, MIG off),
CUDA 13.3, gate+up of Qwen3-8B layer 17 (24576 × 4096), Wanda 50 %, random bf16 activations. Each run profiles one
launch after two warm-up launches (`--launch-skip 2 --launch-count 1`) of the kernel matched by `--kernel-name regex:`;
ncu's default clock control (base clocks) and cache control (flush before each pass). `gpu__time_duration` is the kernel
alone, so it is lower than the event-timed numbers of §8.11 (e.g. gate+up 50 %, B = 8: 88.3 vs 108.5 µs); compare ncu
times only with each other.
§8.12 used `--set full --import-source yes` (`delta4/profile/run_fullcard.sh` → `prof_kernels.py`); the v4 / v5 runs
used the targeted metric list in `delta4/profile/run_session.sh` (→ `prof_cfg.py B cfg`): `gpu__time_duration.sum`,
`smsp__inst_executed.sum`, `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum`,
`smsp__pcsamp_warps_issue_stalled_{barrier,wait,short_scoreboard}`, `smsp__pcsamp_sample_count`,
`dram__throughput.avg.pct_of_peak_sustained_elapsed` (`sm__pipe_tensor_op_hmma_cycles_active` reports n/a on sm_120).

**Raw counters of the v4 / v5 iteration** (one launch each; stalls = pc samples, of the total sample count):
| Log | cfg (kernel) | B | Time (µs) | Instructions | Shared ld / st conflicts | Barrier / wait / short-sb stalls (samples) | DRAM % peak |
|---|---|---|---|---|---|---|---|
| `ncu_v4b.log` | 271142 (v2, persistent) | 8 | 89.12 | 66,986,111 | 386,041 / 4,076,516 | 2,808 / 1,832 / — of 8,734 | 72.46 |
| `ncu_v4b.log` | 571142 (v4b, persistent) | 8 | 90.21 | 73,277,504 | 743 / 3,858,981 | 2,225 / 2,297 / — of 8,860 | 71.62 |
| `ncu_v4b.log` | 230841 (v2, 32×32) | 64 | 108.67 | 64,188,092 | 385,161 / 4,368,419 | 2,368 / 2,934 / — of 10,584 | 63.43 |
| `ncu_v4b.log` | 530841 (v4b, 32×32) | 64 | 119.14 | 73,309,575 | 0 / 3,768,478 | 2,381 / 3,659 / — of 11,688 | 57.90 |
| `ncu_v45.log` | 78442 (v2) | 32 | 98.72 | 59,354,439 | 385,161 / 4,313,522 | 2,067 / 2,537 / 1,236 of 9,463 | 67.64 |
| `ncu_v45.log` | 734442 (v4+v5) | 32 | 110.85 | 63,210,837 | 0 / 3,867,006 | 3,461 / 2,826 / 1,112 of 11,010 | 60.25 |
| `ncu_v45.log` | 733841 (v4+v5) | 64 | 115.94 | 67,997,777 | 0 / 4,360,030 | 3,092 / 3,316 / 1,069 of 11,364 | 59.46 |
| `ncu_v5.log` | 78442 (v2) | 32 | 98.88 | 59,350,203 | 385,161 / 4,318,337 | 2,060 / 2,581 / 1,287 of 9,473 | 67.59 |
| `ncu_v5.log` | **634442 (v5)** | 32 | 99.36 | 54,107,991 | 385,161 / 4,058,574 | 3,242 / 2,219 / 1,188 of 9,793 | 67.23 |
| `ncu_v5.log` | 230841 (v2, 32×32) | 64 | 108.61 | 64,214,652 | 385,161 / 4,370,459 | 2,322 / 2,919 / 1,424 of 10,520 | 63.41 |
| `ncu_v5.log` | **633841 (v5)** | 64 | 105.31 | 58,933,601 | 385,161 / 4,247,153 | 2,903 / 2,720 / 1,162 of 10,256 | 65.44 |
| `ncu_v5.log` | **634841 (v5)** | 64 | 104.48 | 58,995,260 | 385,443 / 4,128,337 | 2,781 / 2,644 / 1,159 of 10,198 | 66.05 |

### 8.14 Final same-session comparison on the full card, B = 1–64 (2026-11-22; `delta4/final_compare.py`, `logs/2_tensorcore/final_compare.log`, tables by `tools/tabulate_final.py`)
Bare-metal RTX PRO 6000 (GPU 5, 188 SMs), L2 flushed before every call, median; Qwen3-8B layer 17. Ours = DELTA4-E v2
paired encoding, best `fast2p` config incl. the v5 dual-tile consumer. SpInfer = bug-fixed (§9), real Wanda weights,
fp16; SpInfer-E = SpInfer + our exponent codebook (§5.10); Flash-LLM = its harness (random weights at the same
sparsity); SpInfer / SpInfer-E / Flash-LLM support N ≥ 8 only (rows start at B = 8). SpInfer cannot run the 50 % o_proj
matrix (a tile exceeds its 2,304-value limit). ZipGEMM (ZipServ, ASPLOS'26, github.com/HPMLL/ZipServ_ASPLOS26, built
for sm_120) is a lossless *dense* BF16 method: run on the dense (unpruned) layer-17 weights with its own harness modified
only to load real weights (`baselines/zipserv/`); compression 1.41× on these weights; best split-K of 1/2/4.

##### Wanda 50 % (µs; ratio = their time / ours)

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

##### Wanda 60 % (µs; ratio = their time / ours)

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

##### ZipGEMM (lossless dense, on the dense weights) vs cuBLAS bf16, and ours on 50 % / 60 % pruned weights (µs)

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

(CUDA-event timing, includes host overhead; on GPU time see the correction in the status block at the top and `../KERNEL_PROFILING.md`.)
Summary: ours is fastest in every cell. vs SpInfer 1.12–1.40× (50 %: 1.12–1.22×; 60 %: 1.14–1.40×), vs SpInfer-E
0.98–1.31×, vs Flash-LLM 1.40–1.89×, vs cuBLAS 1.38–2.11×. ZipGEMM gives 0.84–1.23× over cuBLAS on the dense model
(slower than cuBLAS on o_proj); ours on the pruned model is 1.37–1.93× faster than ZipGEMM on the dense model
(different models: lossless-dense vs pruned-then-lossless).

Whole decoder layer (sum of the four matmuls qkv + o + gate+up + down), their total time / our total time:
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
\* 50 %: o_proj excluded on both sides for SpInfer / SpInfer-E (SpInfer cannot run it).

Per batch size (range over qkv, o_proj, gate+up, down; ours = their time / ours; SpInfer / Flash-LLM need N ≥ 8):
| Wanda | B | vs cuBLAS | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs ZipGEMM (dense) |
|---|---|---|---|---|---|---|
| 50 % | 1 | 1.56–1.68× | n/a | n/a | n/a | 1.47–1.67× |
| 50 % | 8 | 1.40–1.79× | 1.13–1.19× | 0.99–1.16× | 1.62–1.89× | 1.45–1.66× |
| 50 % | 16 | 1.40–1.77× | 1.16–1.19× | 0.98–1.14× | 1.62–1.85× | 1.46–1.67× |
| 50 % | 32 | 1.42–1.78× | 1.12–1.18× | 1.01–1.13× | 1.61–1.86× | 1.40–1.63× |
| 50 % | 64 | 1.38–1.79× | 1.18–1.22× | 1.11–1.18× | 1.47–1.79× | 1.37–1.66× |
| 60 % | 1 | 1.78–1.95× | n/a | n/a | n/a | 1.64–1.92× |
| 60 % | 8 | 1.50–2.11× | 1.16–1.36× | 1.03–1.31× | 1.61–1.87× | 1.62–1.93× |
| 60 % | 16 | 1.50–2.09× | 1.14–1.36× | 1.01–1.29× | 1.61–1.85× | 1.63–1.88× |
| 60 % | 32 | 1.58–2.02× | 1.14–1.40× | 1.03–1.29× | 1.54–1.79× | 1.55–1.84× |
| 60 % | 64 | 1.47–1.98× | 1.19–1.37× | 1.15–1.30× | 1.40–1.70× | 1.52–1.86× |

---

## 9. Bugs found (and the lessons)
| Bug | Symptom | Cause / fix |
|---|---|---|
| **SpInfer (upstream)** | On real Wanda weights: non-deterministic output (4092/32768 values differ run to run), NaNs at N = 64, errors up to 9.9 | B tile and bitmaps are placed at an offset equal to the matrix's actual largest tile value count, overlapping live data on uneven matrices (its benchmarks use uniform random matrices). Fix: pass 2304 (the reserved size) as `max_nnz_intile`. Same speed, correct, deterministic. |
| Ours: `toff` read from global memory per tile | DELTA4-E's 20 % fewer bytes gave only +3–10 % | Cache the CTA's `toff` slice in shared memory. |
| Ours: x tile loaded as 64 separate 128-B TMA copies | batch ≥ 8 stream 2.4× slower than weights alone | TMA is for large copies; load x by `cp.async`. |
| Ours: 4 KB static `toff` cache | 1 CTA/SM at 64 tokens → no overlap | Size the cache to the run; swizzle instead of padding. |
| Ours: DELTA4-E codebook assumed ≤ 15 exponents | assertion on 11 of 252 matrices | Index 15 = no value + exact patches. |
| Earlier (REPORT.md) | fused groups returned stale results | First projection of a group always recomputes. |

---

## 10. Open items (planned, not done)
0. **Target status (2026-11-11, revised 2026-11-17 after profiling)**: ≥ 1.2× over SpInfer is met at N = 8–16 on
   gate+up/qkv (60 %) and o_proj N = 64 (60 %); elsewhere 1.09–1.19× (§8.8). The Nsight Compute profile (§8.12)
   shows DRAM at only 64–73 % of peak: the kernels are limited by the decoder (shared-store bank conflicts, serial
   delta chains) and the decode/mma hand-off, **not** by bytes. A conflict-free, shorter-chain decoder within
   delta coding was tried (v3, §5.16) and gave nothing: scattered stores to data-dependent positions are
   inherently conflicting. The remaining lever is a fixed-position decode, i.e. a bitmap or per-tile hybrid
   position code (dense tiles as bitmap, sparse tiles as DELTA4), which removes both the scatter and the
   zero-fill and also saves bytes at 50–60 % sparsity.
   2026-11-21 (instruction-level profile, §8.13): balancing the decode across warps (v4, §5.17) does not help;
   a dual-tile consumer (v5, §5.18) gives 1–5 % at B = 64 and is adopted. After v5 the B = 64 pipeline is close to
   balanced, so further gains need both sides cheaper at once — the fixed-position (hybrid) decode is still the
   remaining lever on the decode side.
1. End-to-end tokens/s with SpInfer-E; remove the zero-fill and cast kernels; fused MLP.
2. ~~Register-level decode for DELTA4(-E)~~: tried (§5.13), slower. The batch-64 gap has to be
   closed inside the dense-tile kernel instead (more overlap, fewer bytes).
3. ~~2-bit deltas~~: tried (§5.14), 10 % fewer bytes but slower decode. A per-tile bitmap would
   face the same register/gather cost (§5.13) unless decoded SpInfer-style from a stored bitmap.
4. 3-bit per-tile exponent codebook (tiles use 5–7 exponents on average).
5. Overlap SpInfer-E's expansion with the previous tile's mma.
6. More models, accuracy beyond perplexity, a production engine (vLLM).

---

## 11. File map
Project index: `~/project/README.md`. Phase-2 scripts live in `delta4/` next to the phase-1 code
(they import each other); `delta4/README.md` says which script belongs to which phase.

**Docs** (`docs/2_delta4e_tensorcore/`)
| Path | Content |
|---|---|
| `DELTA4E.md` | This reference: ideas, formats, kernels, results (DELTA4-E v2 = current) |
| `DEVLOG.md` | Chronological development log and dead ends |

**Code** (`delta4/`)
| Path | Content |
|---|---|
| `d4tc.py` | Formats (`Delta4Tiled`, `Delta4ETiled`, `Delta4EFast`, `Delta4EFast2`), all tensor-core kernels, `d4tc_mm`, `pick` |
| `test_d4tc.py` | Correctness (`E`: DELTA4-E v1, `F`: v2 formats incl. paired) |
| `e2e_tc.py`, `e2e_profile.py` | End-to-end batched decoding (CUDA graphs, per-shape autotuning); per-category GPU time |
| `bench_d4tc.py`, `bench_d4e.py`, `bench_wp.py`, `bench_wq.py`, `bench_pr.py`, `bench_rg.py` | Kernel speed vs cuBLAS (`layers()` loads layer-17 shapes); `bench_pr.py` = v2 families |
| `ablate_*.py`, `abl_pr.py`, `overhead_b64.py`, `floor.py` | Stage ablation, zero/cast overhead, bandwidth floor |
| `headtohead.py` | v1 vs SpInfer / Flash-LLM (SpInfer binaries; `--warm` for their method) |
| `headtohead2.py` | v2 vs SpInfer / SpInfer-E (bug-fixed), same session → `headtohead3.log` (final) |
| `headtohead4.py` | v2 vs Flash-LLM / SpInfer / cuBLAS, same session → `headtohead4.log` |
| `exp_stats.py`, `exp_stats_all.py` | Exponent statistics |
| `tools/setmaxnreg_test.cu` | Check that `setmaxnreg` compiles (sm_120a only) |
| `logs/2_tensorcore/*.log` | Console output of every phase-2 run (names as cited in §8) |
| `profile/prof_kernels.py`, `profile/run_fullcard.sh` | Full-card timing and ncu profiling (§8.11–8.12) |
| `profile/reports/` | `time_fullcard.log`, `ncu_*.log` (the `.ncu-rep` reports, ~60 MB each, are not in the repository) |
| `logs/2_tensorcore/bench_v3_fullcard.log`, `prof_v3_fullcard.log`, `test_F_fullcard.log` | v3 decoder: speed, ncu counters, tests (bare-metal card) |
| `logs/2_tensorcore/bench_v4*.log`, `bench_v5.log`, `bench_v45.log`, `ncu_v4b.log`, `ncu_v5.log`, `ncu_v45.log`, `test_F_v*.log` | v4 / v5 experiments (§5.17–5.18) |
| `bench_v4.py` | v2 vs v4 / v5 / v4+v5 families (`D4TC_ALL=1`) |
| `profile/run_session.sh`, `profile/prof_cfg.py`, `profile/reports_v4v5/` | Full-card session script (tests, bench, ncu counters), ncu target, v4/v5 reports |
| `final_compare.py`, `tools/tabulate_final.py`, `logs/2_tensorcore/final_compare.log` | Final comparison vs SpInfer / SpInfer-E / Flash-LLM / cuBLAS / ZipGEMM, B = 1–64 (§8.14) |
| `/home/user/project/baselines/zipserv/` | ZipGEMM real-weights harness (`test_mm_real.cu`, `build.sh`, `export_dense.py`); clone at /data/baselines/ZipServ |
| `results/*.json` | Raw results (copy of `/data/delta4/results/`) |

**SpInfer-E and baselines**
| Path | Content |
|---|---|
| `spinfer_e/SpMM_E.cuh`, `bench_spinfer_e.cu` | SpInfer-E kernel and harness (encoder, flushed timing, exactness check) |
| `spinfer_e/export_mats.py`, `run_spinfer_e.py` | Export layer-17 matrices as fp16; run the harness on all |
| `spinfer_e/logs/` | SpInfer-E runs (`spinfer_e_v2.log` = final) |
| `baselines/spinfer_flush/` | Our L2-flushed SpInfer / Flash-LLM harness (`spmm_test_flush.cu`, `build_flush.sh`) |
| `/data/baselines/SpInfer` | Upstream clone (unmodified except the added `spmm_test_flush.cu`) |
| `/data/tmp/mats/*.fp16` | Exported layer-17 matrices (data; regenerate with `spinfer_e/export_mats.py`) |

---

## 12. Re-implementation guide (order of work, invariants, pitfalls)
Build in this order; each step is testable on its own.
1. **Encoder** (§4.3 steps 1–7, then §4.4 for v2): GPU-vectorised PyTorch. Invariants: tile blobs are
   16-byte aligned (`toff` in 16-B units, T+1 entries, int32); `npad` = element count rounded up to 8;
   checkpoint `ck[s]` = position before element 256·s (−1 if unused); padding/tail words have index 15
   (no value) and delta 16 (padding) or 1 (tail); patches hold the *final* (swizzled) position.
   Check: decode the blob in Python and compare with the dense matrix bit for bit.
2. **Decode step** (`expand_step_f2`, §5.6 pseudo-code): one warp, 32·EPL elements; the dense tile must
   be zero beforehand. Test with a 1-CTA kernel that only expands one tile and copies it out.
3. **Persistent kernel** (§5.3): contiguous tile runs per CTA; TMA bulk copy per tile with
   `mbarrier.arrive.expect_tx` and phase parity `(i / S) & 1`; x by `cp.async` (16 B, zero-fill for
   tokens ≥ B); 2 dense buffers; mma `m16n8k16` with `ldmatrix` on the XOR-swizzled layout (§5.1); flush
   with fp32 atomics into a zeroed y; cast to bf16 on the host side.
4. **Warp-specialized kernel** (§5.4) with the FULL/EMPTY named-barrier ring; then PH = 2 (§5.7) and
   the CL = 1 consumer tile.
5. **Host launcher**: dynamic shared memory = sum of the layout in §5.3/§5.4 + toff slice; call
   `cudaFuncSetAttribute(MaxDynamicSharedMemorySize, optin − static smem)` once per instantiation;
   occupancy via `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, capped by O; P from the formula in §5.3;
   reject requests above the limit *before* launching.
6. **Python class + `mm(x, cfg, ksplit)`**: allocate fp32 y, `zero_()`, launch, cast; assert that the
   cfg family matches the encoding (`pair`, `xq`).
7. **Tests** (§7): every compiled cfg × edge-case matrices (dense, very sparse, empty tile, single-element
   rows, odd shapes, > 15 exponents for patches) × B ∈ {1, 3, 8, 17, 64}, max error / max |ref| < 1e-2 vs fp32,
   and bit-equality with an independent decoder.
8. **Benchmarks** (§8): flush L2 (memset 512 MB) before every call, CUDA events, median; same-session
   comparisons only; SpInfer with the 2304 fix (§9).

Pitfalls we hit (each cost hours):
- **Async proxy**: before re-issuing a TMA copy into a stage that the CUDA cores just read, thread 0 must
  execute `fence.proxy.async.shared::cta` after the barrier.
- **mbarrier parity**: stage reuse flips the phase; wait with parity `(i / S) & 1`.
- **Named barriers**: ids 1..2NA+2 must stay ≤ 15 (id 0 = `__syncthreads`); thread counts in `bar.sync` /
  `bar.arrive` must be multiples of 32 and identical on both sides.
- **Static + dynamic shared memory**: subtract `cudaFuncGetAttributes().sharedSizeBytes` before setting the
  dynamic limit, or large configs fail at launch.
- **P > T** (tiny matrices): clamp the grid to T tiles, or CTAs get empty runs.
- **Zero-fill**: padding and tail elements write nothing, so a stale dense tile gives wrong results only on
  some matrices; zero every buffer before its first use and after every use.
- **Build cache**: any edit of `d4tc.py`'s CUDA source changes its hash and forces a ~14-minute rebuild;
  never edit it while GPU runs that import it are queued. The extension is built for sm_120a.
- **Timing**: warm-L2 loops overstate sparse kernels whose compressed matrix fits in L2 (§8.4).
