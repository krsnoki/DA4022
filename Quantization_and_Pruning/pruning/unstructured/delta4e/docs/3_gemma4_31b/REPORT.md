# DELTA4-E v2 on Gemma 4 31B (second model, non-Qwen)

Phase-2 study (`../2_delta4e_tensorcore/DELTA4E.md`, Qwen3-8B) repeated on a recent dense model from
another family, with no kernel or format change: `delta4/d4tc.py` is used as is (no rebuild).
Code, logs and results: `~/project/gemma4_31b/` (`logs/`, `results/`). Date: 2026-11-11.

**Update 2026-11-22 — full bare-metal card, v5 kernels: see §11.** Per layer vs cuBLAS 1.48–1.86× (50 %) /
1.65–2.20× (60 %); vs ZipGEMM (lossless dense) 1.34–1.63× / 1.54–1.90×; the dense model now fits, and the measured
full-depth (60-layer) e2e speedup is **1.47 / 1.48 / 1.44 / 1.36 / 1.24×** (50 %) and **1.66 / 1.66 / 1.51 / 1.42 / 1.28×**
(60 %) at B = 1 / 4 / 16 / 32 / 64. §1–§10 below are the original MIG-slice / v2 study.

**Caveat (2026-11-25).** All "vs SpInfer / SpInfer-E / Flash-LLM" ratios in this report time each call with CUDA events,
so they include host launch overhead (~38 µs per call for SpInfer vs ~14 µs for ours). On Qwen3-8B, GPU-only profiling
(`../KERNEL_PROFILING.md`) turned the timed 1.16–1.25× vs SpInfer into a tie at B = 8 and SpInfer 5–12 % faster at
B ≥ 16. The Gemma ratios have not been re-measured on GPU time; treat the SpInfer ones as an upper bound.

**Summary of the MIG / v2 study** (Wanda 50 % / 60 %, RTX PRO 6000 Blackwell MIG 2g.48gb, L2 flushed, bit-exact):
- **Codebook evidence holds, more strongly than on Qwen.** After pruning, every one of 410 decoder matrices uses
  ≤ 15 distinct bf16 exponents (8–15); the 15-exponent window covers 100 % of nonzeros, so **zero patches** in the
  whole model (Qwen3-8B: 11 of 252 matrices needed patches). Dense Gemma uses 26–33 exponents per matrix.
- **Lossless:** all 240 fused matrices per sparsity reproduce W bit for bit through the kernel; 1,855 config × batch
  correctness runs pass.
- **Per layer vs cuBLAS (B = 8–64):** 1.55–1.88× at 50 %, 1.67–2.29× at 60 % (Qwen3-8B: 1.40–1.88× / 1.59–2.22×).
- **vs SpInfer** (bug-fixed, real weights, where it can run): 1.02–1.23× at 50 %, 0.99–1.31× at 60 %; it cannot run
  any 50 % qkv / o matrix or any o matrix at 60 % (a tile exceeds its 2304-value limit). **vs Flash-LLM:** 1.52–1.88× (50 %), 1.34–1.92× (60 %).
- **End to end:** the compressed full model fits (decoder weights 54.55 → 27.68 GiB at 50 %, 22.24 GiB at 60 %;
  peak 36.5 / 31.1 GiB) and decodes at 17.2–560 tok/s (50 %), 18.4–577 tok/s (60 %) for B = 1–64. **The dense model does
  not fit** the 48 GB slice. Measured dense vs compressed on the first 30 layers: **1.51 / 1.54 / 1.44 / 1.37 / 1.24×**
  (50 %) and **1.60 / 1.62 / 1.52 / 1.42 / 1.28×** (60 %) at B = 1 / 4 / 16 / 32 / 64; extrapolated to 60 layers:
  1.54–1.58× at B ≤ 4, 1.25–1.29× at B = 64.

---

## 1. Setup

| Item | Value |
|---|---|
| Model | `google/gemma-4-31B` (base, Apache-2.0, not gated) → `/data/models/gemma-4-31B` (62.5 GB, 2 shards). `Gemma4ForConditionalGeneration`; only the text model is used (vision tower untouched). |
| Text model | 60 decoder layers: 50 sliding-window (1024) + 10 full-attention (every 6th: 5, 11, …, 59). hidden 5376, MLP 21504 (GELU-tanh gate/up/down), vocab 262144, tied embedding (2.62 GiB), final logit soft-capping 30. Sliding layers: q 8192, k/v 4096 (16 kv heads × 256). Full layers: q 16384, k 2048 (4 kv heads × 512), **no v_proj** (`attention_k_eq_v`: v = k). Decoder linears: 410 matrices, 29.3 B params, 54.55 GiB. |
| GPU | RTX PRO 6000 Blackwell, MIG 2g.48gb (94 SMs, sm_120), same slice as phase 2 |
| Software | CUDA 13.3, PyTorch 2.14 (cu130), transformers 5.17 (has Gemma 4) |
| Constraint | The bf16 model (58 GiB) fits neither the 48 GB GPU nor the job's 48 GB RAM. Every script builds the text model on the `meta` device and materialises one decoder layer at a time from the safetensors shards (`gemma4_31b/g4.py`). |

Matrices as the kernels see them (q/k/v and gate/up fused as in `e2e_tc.py`):

| Matrix | Shape (R×C) | per model | RB (64-row blocks) |
|---|---|---|---|
| sliding fused q/k/v | 16384×5376 | 50 | 256 |
| full fused q/k (k = v) | 18432×5376 | 10 | 288 |
| sliding o_proj | 5376×8192 | 50 | 84 |
| full o_proj | 5376×16384 | 10 | 84 |
| fused gate/up | 43008×5376 | 60 | 672 |
| down_proj | 5376×21504 | 60 | 84 |

All shapes are multiples of 64 with an even row-block count, so **every matrix uses `Delta4EFast2(W, pair=2)`**
(`encode_<sp>.json`: `all_mult64`, `all_pair2` true; no `pair=1` fallback needed).

## 2. Pruning and perplexity (logs `ppl_dense.log`, `wanda_{50,60}.log`; pruning code not included in this repository)

Same method as for Qwen3-8B (REPORT.md §3 of phase 1): Wanda score |W_ij|·‖X_j‖₂, unstructured, per output
row, 128 C4-validation windows of 2048 tokens (seed 0), layer by layer, each layer fed by the already-pruned previous
layers. Differences, all forced by the model or its size:
- layer-by-layer offload from safetensors (the model never exists whole in memory); WikiText-2 hidden states are
  carried through the pruned layers in the same pass, then final norm + tied LM head + soft-capping;
- every window (calibration and evaluation) is BOS + 2047 tokens (Gemma expects BOS); 142 WikiText-2 test windows;
- full-attention layers have no v_proj, so 7 linears in sliding layers, 6 in full layers.

| | Dense | Wanda 50 % | Wanda 60 % |
|---|---|---|---|
| WikiText-2 ppl (Gemma 4 31B) | **5.336** | **6.681** (+25 %) | **10.197** (+91 %) |
| WikiText-2 ppl (Qwen3-8B, phase 2) | 9.73 | 11.37 (+17 %) | 16.05 (+65 %) |
| Sparsity of decoder linears | 0 | 0.5000 | 0.5999 (int(0.6·C) per row) |
| Time (prune + eval + save) | 197 s | 585 s | 579 s |

Saved: `/data/models/gemma-4-31B-wanda-{50,60}` (HF layout: one shard per decoder layer +
`model-rest.safetensors` with embedding / norms / vision tower, a valid `model.safetensors.index.json`, config and tokenizer).
Perplexities are not comparable across models (different tokenizers); the relative increase is.

Independent check of the e2e decode path (§7) on the compressed 50 % model, token by token with the static
cache: ppl 6.31 on the first 512 WikiText-2 tokens; "The capital of France is" → " Paris."; `def fibonacci(n):` →
a correct recursive body (`logs/check_decode_50.log`, `tools/check_decode_g4.py`).

## 3. Exponent statistics — the codebook evidence (`expstats_g4.py` → `results/expstats.{json,md}`)

All 410 decoder linears, nonzeros only, 64×64 tiles. "Window" = the best 15 consecutive exponents (v2 codebook).

| | Dense | Wanda 50 % | Wanda 60 % | Qwen3-8B 50 % (DELTA4E §3.1) |
|---|---|---|---|---|
| Distinct exponents per matrix | 26–33 | **8–15** | **8–15** | 8–21 |
| Matrices with ≤ 15 exponents | 0 / 410 | **410 / 410** | **410 / 410** | 241 / 252 |
| Exponent entropy (bits) | 2.55–2.78 | 1.35–2.25 | 1.30–2.27 | 1.3–1.7 |
| Window-15 coverage (worst matrix) | 99.945 % | **100 %** | **100 %** | ≥ 99.997 % |
| Patched values (whole model) | 7.24 M (max 51,963 / matrix) | **0** | **0** | ≤ 652 / matrix in 11 matrices |
| Distinct exponents per tile: mean / max | 14.3–15.6 / 21 | 4.6–9.2 / 14 | 4.3–8.9 / 14 | 5–7 / 17 |
| Max nonzeros in one tile (SpInfer limit 2304) | 4096 | 3938 | 3598 | 2768 (o_proj) |

By type (50 %): gate/up are the most concentrated (8–13 exponents, 1.47 bits, 5.2–5.3 per tile), down 10–14 / 1.72 bits,
attention q/k/v 10–15 / 1.75–2.0 bits (full-attention q/k the widest: 2.0 bits, 7.1 exponents per tile). The fused
matrices the kernel encodes also have ≤ 15 exponents (`encode_<sp>.json`: `max_nexp` 15, `patches` 0).
**Why stronger than Qwen:** pruning removes the small-magnitude tail, and Gemma's dense exponent distribution is
wider (26–33 exponents, 2.6 bits) but its survivors' range is narrower; at 12 bits per value (sign + 4-bit index +
7-bit mantissa) DELTA4-E is exact for every matrix of this model with no exception path.

## 4. Correctness

1. **Whole model, bit-exact** (`encode_g4.py`, `logs/encode.log`, `results/encode_{50,60}.json`): each of the 240
   fused matrices per sparsity is encoded and then reconstructed through the kernel (cfg 230841, B = 64, x = one-hot
   rows, C/64 calls; y[b,:] = W[:, c0+b] exactly in fp32). **0 mismatching values** at 50 % and 60 % (2 × 29.3 B
   values). Plus one random-x check per matrix (cfg 271142, B = 17): max relative error 1.5e-5 (fp32 summation order).
2. **Every paired config** (`kernels_g4.py`, the `test_d4tc.py` FP list of 31 configs) on the 6 real layer-28/29
   matrices × B ∈ {1, 3, 8, 17, 64} vs fp32 reference (max error / max |ref| < 1e-2, finite): 1,855 runs, all pass
   (configs that need more shared memory than exists are rejected before launch, as in phase 2).
3. Dense vs compressed tokens in e2e (§7): 97–100 % identical over 64 greedy steps on the 30-layer network.

## 5. Per layer vs cuBLAS — MIG 2g.48gb, v2 (`kernels_g4.py`, `logs/kernels.log`; µs, L2 flushed, median; ratio = cuBLAS / ours)

Layer 28 (sliding) and layer 29 (full attention); best `e2e_tc.cands("fast2p", B)` config per batch.

| 50 % | B=1 | B=8 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| qkv 16384×5376 | 165 / 262 **1.59** | 166 / 312 **1.88** | 170 / 312 **1.84** | 174 / 307 **1.76** | 187 / 315 **1.68** |
| o 5376×8192 | 98 / 148 **1.51** | 99 / 173 **1.75** | 98 / 175 **1.78** | 100 / 173 **1.72** | 104 / 182 **1.75** |
| gate+up 43008×5376 | 377 / 634 **1.68** | 380 / 678 **1.79** | 393 / 682 **1.73** | 407 / 727 **1.79** | 455 / 705 **1.55** |
| down 5376×21504 | 205 / 339 **1.66** | 205 / 379 **1.85** | 210 / 380 **1.81** | 215 / 387 **1.80** | 234 / 392 **1.68** |
| qk (full) 18432×5376 | 180 / 290 **1.61** | 182 / 331 **1.82** | 184 / 333 **1.81** | 189 / 336 **1.77** | 207 / 344 **1.66** |
| o (full) 5376×16384 | 169 / 263 **1.55** | 170 / 299 **1.76** | 171 / 300 **1.75** | 175 / 307 **1.76** | 187 / 311 **1.67** |

| 60 % | B=1 | B=8 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| qkv | 135 / 262 **1.94** | 136 / 311 **2.29** | 146 / 312 **2.13** | 152 / 309 **2.04** | 171 / 315 **1.85** |
| o | 84 / 149 **1.77** | 84 / 174 **2.07** | 85 / 175 **2.06** | 88 / 173 **1.97** | 94 / 179 **1.90** |
| gate+up | 351 / 634 **1.81** | 351 / 679 **1.93** | 354 / 681 **1.92** | 375 / 726 **1.94** | 423 / 706 **1.67** |
| down | 168 / 339 **2.02** | 168 / 380 **2.26** | 186 / 380 **2.04** | 193 / 388 **2.02** | 216 / 391 **1.81** |
| qk (full) | 149 / 290 **1.96** | 149 / 331 **2.22** | 164 / 333 **2.03** | 170 / 335 **1.97** | 190 / 344 **1.81** |
| o (full) | 153 / 263 **1.72** | 153 / 299 **1.96** | 153 / 300 **1.97** | 158 / 307 **1.95** | 176 / 311 **1.77** |

Bytes vs dense: 0.507 (50 %), 0.407 (60 %), as on Qwen. Winning configs follow the Qwen pattern: 271133/271142
(B ≤ 8), 78242 (B = 16), 78442 (B = 32), 230841/230861/245841 (B = 64). The larger Gemma matrices sit closer to the
bandwidth bound: gate+up at 50 %, B = 8 streams 234 MB in 380 µs (0.62 TB/s of the ~0.72 TB/s slice).

## 6. Head to head, same session — MIG 2g.48gb, v2 (`h2h_g4.py`, `logs/h2h.log`; µs, L2 flushed; ratio = theirs / ours)

SpInfer bug-fixed (`MAX2304=1`, DELTA4E §9) on the real matrices exported to fp16 (bf16 → fp16 exact for all six,
no value lost to zero); SpInfer-E = our codec inside SpInfer (same binary); Flash-LLM from SpInfer's
`spmm_test_flush` (random weights at the same sparsity, best split-K of 1/3/5/7). "—" = cannot run.

| 50 % | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|
| qkv: ours / SpInfer / Flash-LLM | 168 / — / 308 (**1.84**) | 169 / — / 306 (**1.81**) | 173 / — / 307 (**1.77**) | 186 / — / 308 (**1.65**) |
| o: ours / SpInfer / Flash-LLM | 98 / — / 185 (**1.88**) | 99 / — / 184 (**1.85**) | 102 / — / 185 (**1.81**) | 107 / — / 182 (**1.71**) |
| gate+up: ours / SpInfer / SpInfer-E / Flash-LLM | 380 / 430 **1.13** / 370 0.97 / 683 **1.80** | 394 / 431 **1.09** / 374 0.95 / 685 **1.74** | 408 / 434 **1.07** / 387 0.95 / 687 **1.69** | 457 / 466 **1.02** / 447 0.98 / 693 **1.52** |
| down: ours / SpInfer / Flash-LLM | 205 / 249 **1.21** / 381 **1.86** | 211 / 250 **1.18** / 380 **1.80** | 215 / 252 **1.17** / 382 **1.78** | 234 / 259 **1.11** / 386 **1.65** |
| qk (full): ours / SpInfer / Flash-LLM | 182 / 223 **1.23** / 334 **1.84** | 186 / 224 **1.21** / 333 **1.79** | 191 / 226 **1.19** / 335 **1.76** | 207 / 249 **1.20** / 334 **1.61** |
| o (full): ours / SpInfer / Flash-LLM | 170 / — / 310 (**1.82**) | 171 / — / 308 (**1.80**) | 174 / — / 310 (**1.78**) | 187 / — / 311 (**1.67**) |

| 60 % | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|
| qkv: ours / SpInfer / SpInfer-E / Flash-LLM | 137 / 178 **1.30** / 159 **1.16** / 261 **1.90** | 148 / 179 **1.22** / 160 **1.09** / 260 **1.76** | 154 / 183 **1.19** / 165 **1.07** / 261 **1.70** | 171 / 192 **1.12** / 186 **1.09** / 260 **1.52** |
| o: ours / SpInfer / Flash-LLM | 84 / — / 153 (**1.82**) | 85 / — / 153 (**1.80**) | 88 / — / 155 (**1.76**) | 94 / — / 153 (**1.62**) |
| gate+up: ours / SpInfer / SpInfer-E / Flash-LLM | 352 / 372 **1.05** / 341 0.97 / 563 **1.60** | 354 / 374 **1.06** / 345 0.97 / 564 **1.59** | 375 / 378 **1.01** / 358 0.96 / 566 **1.51** | 424 / 420 0.99 / 425 1.00 / 568 **1.34** |
| down: ours / SpInfer / Flash-LLM | 168 / 220 **1.31** / 323 **1.92** | 186 / 220 **1.18** / 322 **1.73** | 193 / 222 **1.15** / 324 **1.68** | 217 / 240 **1.11** / 323 **1.49** |
| qk (full): ours / SpInfer / SpInfer-E / Flash-LLM | 150 / 195 **1.30** / 175 **1.17** / 284 **1.90** | 164 / 196 **1.19** / 175 **1.07** / 284 **1.73** | 170 / 200 **1.17** / 181 **1.07** / 284 **1.67** | 191 / 224 **1.18** / 217 **1.14** / 283 **1.48** |
| o (full): ours / SpInfer / Flash-LLM | 154 / — / 264 (**1.72**) | 154 / — / 263 (**1.71**) | 158 / — / 265 (**1.68**) | 176 / — / 263 (**1.49**) |

- **SpInfer cannot run** on real 50 % qkv (a tile with 2408 values), 50 % o (2800 / 3056) and 60 % o (2424 / 2712):
  Wanda's per-row pruning leaves uneven tiles, and SpInfer reserves 2304 values per tile. DELTA4-E has no per-tile
  limit. On uniform random weights, where it does run, SpInfer is 1.11–1.22× slower than ours on those shapes
  (`spinfer_rand` in `results/h2h_<sp>.json`).
- **SpInfer-E** (our 12-bit values in SpInfer) needs the fp16 exponent span < 16 and no subnormals; down (50 / 60 %)
  and 50 % qk have a few fp16-subnormal values (2–53 of 40–58 M nonzeros), so it is skipped there. Where it runs, it is within
  ±5 % of ours on gate+up and 7–17 % slower on the attention matrices — again showing the exponent codebook, not the
  position code, carries most of the gain over SpInfer.
- Gate+up at N = 64 is the one case at parity (0.99–1.02×), as on Qwen (1.13–1.14× there): the 231 M-element
  matrix is bandwidth-bound for both, and SpInfer's bitmap + 16-bit value (18 bits/nnz at 60 %) vs our 16 bits closes
  most of the gap only at the largest batch.

## 7. End to end — MIG 2g.48gb, v2 (`e2e_g4.py`, logs `e2e_<sp>_layers_*.log`, `results/e2e_*.json`)

Same harness as `e2e_tc.py` (`--fmt fast2p`): q/k(/v) and gate/up fused, o and down separate, embedding and LM head
dense; one decode step = one CUDA graph with `StaticCache`; B sequences, prompt = BOS + one word, 64 steps, median of 3;
configs autotuned per (shape, batch). Encodings come from `encode_g4.py`'s cache (the encoder's ~20 GB scratch on the
gate+up matrix does not fit next to a resident model).

**What fits.** Dense: 54.55 GiB of decoder linears + 2.62 GiB embedding — **does not fit** the 47 GiB slice, so there
is no full-depth dense baseline. Compressed full model: 27.68 GiB (50 %) / 22.24 GiB (60 %) of linears, peak 36.5 /
31.1 GiB — fits. To compare on identical work we time dense and compressed in the same process on **truncated
networks** made of the first 12 and first 30 layers (same 5 : 1 sliding / full pattern, real embedding, final norm and
LM head; their tokens are not meaningful text).

ms per decode step (tokens/s), speedup = dense / compressed:

| Network | B=1 | B=4 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| 12 layers dense | 20.80 (48) | 21.97 (182) | 24.06 (665) | 26.68 (1200) | 31.77 (2015) |
| 12 layers 50 % | 14.42 **1.44×** | 15.06 **1.46×** | 17.38 **1.38×** | 20.08 **1.33×** | 26.15 **1.21×** |
| 12 layers 60 % | 13.84 **1.50×** | 14.49 **1.52×** | 16.57 **1.45×** | 19.44 **1.37×** | 25.45 **1.25×** |
| 30 layers dense | 46.48 (21.5) | 49.24 (81) | 54.33 (295) | 60.78 (527) | 73.27 (874) |
| 30 layers 50 % | 30.71 **1.51×** | 31.92 **1.54×** | 37.61 **1.44×** | 44.34 **1.37×** | 59.27 **1.24×** |
| 30 layers 60 % | 29.11 **1.60×** | 30.33 **1.62×** | 35.63 **1.52×** | 42.74 **1.42×** | 57.45 **1.28×** |
| **60 layers 50 %** (full model, measured) | 58.09 (17.2) | 60.03 (66.6) | 71.34 (224) | 85.11 (376) | 114.29 (560) |
| **60 layers 60 %** (full model, measured) | 54.37 (18.4) | 56.53 (70.8) | 67.33 (238) | 81.47 (393) | 110.84 (577) |
| 60 layers dense — *extrapolated*, not run | 89.3 (11.2) | 94.7 (42.2) | 104.8 (153) | 117.6 (272) | 142.4 (449) |
| speedup vs extrapolated dense, 50 % | 1.54× | 1.58× | 1.47× | 1.38× | 1.25× |
| speedup vs extrapolated dense, 60 % | 1.64× | 1.68× | 1.56× | 1.44× | 1.29× |

Extrapolation: step time is linear in the layer count (t₆₀ = t₃₀ + (t₃₀ − t₁₂)·30/18). Checked on the compressed
model, where all three depths were measured: the 12/30-layer fit predicts the measured 60-layer time within ±0.4 % at
every batch. The dense 60-layer row is therefore an estimate of a model that cannot be run on this slice, labelled
as such; the measured truncated-network speedups (30 layers) are the conservative numbers to quote.

Token identity with dense: 97 % (50 %) and 99–100 % (60 %) on the 30-layer network; 19–84 % on the 12-layer one
(a truncated network's logits have near-ties, where fp32 summation order flips the argmax).

## 8. Comparison with Qwen3-8B (phase 2) — MIG 2g.48gb, v2

| | Qwen3-8B | Gemma 4 31B |
|---|---|---|
| Architecture | 36 layers, GQA, SiLU MLP 12288 | 60 layers (50 sliding + 10 full, k = v on full), GELU MLP 21504 |
| Decoder linears (bf16) | 252 matrices | 410 matrices, 54.55 GiB |
| ppl dense / 50 / 60 | 9.73 / 11.37 / 16.05 | 5.34 / 6.68 / 10.20 |
| Exponents per matrix after pruning | 8–21 (11 matrices > 15, patched) | 8–15 (none > 15, no patches) |
| Bytes vs dense (50 / 60 %) | 0.507 / 0.406 | 0.507 / 0.407 |
| All shapes pair = 2 | yes | yes |
| Per layer vs cuBLAS, B = 8–64, 50 % | 1.40–1.88× | 1.55–1.88× |
| Per layer vs cuBLAS, B = 8–64, 60 % | 1.59–2.22× | 1.67–2.29× |
| vs SpInfer (fixed), where it runs | 1.09–1.20× (50 %), 1.09–1.32× (60 %) | 1.02–1.23× (50 %), 0.99–1.31× (60 %) |
| Matrices SpInfer cannot run (2304 limit) | 50 % o_proj | 50 % qkv + both o; 60 % both o |
| vs Flash-LLM | 1.41–1.90× | 1.34–1.92× |
| E2E vs dense, 50 %, B = 1/4/16/32/64 | 1.46 / 1.48 / 1.44 / 1.37 / 1.23× | 1.51 / 1.54 / 1.44 / 1.37 / 1.24× (30 layers, measured); 1.54 / 1.58 / 1.47 / 1.38 / 1.25× (60, extrapolated dense) |
| E2E vs dense, 60 % | 1.68 / 1.72 / 1.53 / 1.43 / 1.27× | 1.60 / 1.62 / 1.52 / 1.42 / 1.28× (30 layers); 1.64 / 1.68 / 1.56 / 1.44 / 1.29× (60, extrap.) |
| Fits the 48 GB slice | dense and compressed | **compressed only** (dense 57 GiB) |

The format, kernels and configs carry over unchanged; the gains are the same or slightly higher on Gemma (larger
matrices amortise per-tile and launch overhead better). The new practical point: 2× compression makes a 31B model
that does not fit in bf16 fit and run on one 48 GB slice, losslessly with respect to the pruned weights.

## 9. Limitations (MIG study; the dense-baseline limitation is resolved in §11)

- **No full-depth dense baseline**: it does not fit. Full-model speedups use a linear-in-depth extrapolation of dense
  (validated to ±0.4 % on the compressed model); measured speedups are on 12- and 30-layer truncated networks.
- Accuracy is WikiText-2 perplexity only (no downstream tasks); 60 % costs +91 % perplexity on Gemma (+65 % on Qwen).
  Calibration windows carry BOS, unlike the Qwen run (Qwen has none), so the setups differ in that detail.
- Per-layer and head-to-head numbers are for layers 28 / 29 only (one sliding and one full-attention layer); the e2e
  autotuner times layer 0 / layer 5 shapes.
- Flash-LLM (and "SpInfer(rand)") run on random weights at the same sparsity (their harness), ours on real weights;
  SpInfer / SpInfer-E use the real weights in fp16 (bf16 → fp16 exact for all six matrices).
- SpInfer-E is not timed on matrices with fp16 subnormals (its codec assumes normal fp16 values).
- The vision tower is not pruned or used. Embedding / LM head stay dense bf16 (2.62 GiB).
- Pruned models are saved with one shard per layer (valid index; loads with HF on a machine with enough memory).

## 10. Files and how to run (`~/project/gemma4_31b/`)

| File | Purpose |
|---|---|
| `g4.py` | Shared helpers: lazy safetensors reader, meta-device model, per-layer materialise / run, layer kwargs, data, encoding cache |
| `expstats_g4.py` | Exponent statistics → `results/expstats.{json,md}` |
| `encode_g4.py` | Encode all matrices (pair = 2), bit-exact reconstruction check, cache → `results/encode_*.json` |
| `kernels_g4.py` | Correctness of all paired configs + per-layer bench vs cuBLAS → `results/kernels_*.json` |
| `h2h_g4.py` | Head-to-head vs SpInfer / SpInfer-E / Flash-LLM → `results/h2h_*.json` |
| `e2e_g4.py` | End-to-end decode (CUDA graphs), full or truncated → `results/e2e_*.json` |
| `tools/check_decode_g4.py`, `tools/smoke.py` | Decode-path sanity check; GPU / extension smoke test |

```bash
cd ~/project/gemma4_31b
# input: Wanda-pruned checkpoints /data/models/gemma-4-31B-wanda-{50,60} (pruning code not included)
run -t 3600 expstats_g4.py dense 50 60
run -t 7200 encode_g4.py 50 60
run -t 7200 kernels_g4.py 50 60
run -t 10800 h2h_g4.py 50 60
run -t 3600 e2e_g4.py 50 --layers 30 --dense     # also --layers 12 --dense, --layers 60, and sp 60
```
Data: `/data/models/gemma-4-31B{,-wanda-50,-wanda-60}` (59 GB each),
`/data/tmp/gemma4_enc/{50,60}` (28 / 23 GB, regenerable encodings), `/data/tmp/mats_gemma4` (fp16 exports).

---

## 11. Full card (bare-metal), v5 (2026-11-22)

Same measurements redone on a **full bare-metal RTX PRO 6000 Blackwell Server Edition** (gpu01 GPU 5, 188 SMs,
~1.46 TB/s, 96 GB) with the current kernels: DELTA4-E v2 paired encoding (`Delta4EFast2(W, pair=2)`), best
`e2e_tc.cands("fast2p", B)` config, which now includes the **v5 dual-tile consumer** (63xxxx, DELTA4E.md §5.18).
Methodology is that of the Qwen3-8B full-card comparison (DELTA4E.md §8.14). Code, logs and results:
`~/project/gemma4_31b/fullcard/` (nothing outside the Gemma folder was changed; `delta4/`, `spinfer_e/`,
`baselines/` are imported as is).

### 11.1 Per layer, same session (`fullcard/final_compare_g4.py`, `logs/final_compare.log`, tables by `tabulate_g4.py` → `results/final_compare_tables.md`)

L2 flushed before every call, median; layer 28 (sliding) and layer 29 (full attention), shapes as in §1.
- **ours**: real Wanda weights, bf16. **cuBLAS**: `F.linear` bf16 on the same weights.
- **SpInfer**: bug-fixed (`MAX2304=1`, DELTA4E §9), real Wanda weights exported to fp16 (exact for all 12 matrices,
  no value lost to zero), `spinfer_e/bench_spinfer_e`, best split-K 1–7. **SpInfer-E**: same binary, our exponent codec.
- **Flash-LLM**: SpInfer's `spmm_test_flush` (random weights at the same sparsity), best split-K of 1/3/5/7.
- **ZipGEMM** (ZipServ, ASPLOS'26): lossless *dense* BF16, run on the **dense** (unpruned) layer-28/29 weights
  (`fullcard/export_dense_g4.py`), `baselines/zipserv/test_mm_real --weights`, best split-K of 1/2/4; compression 1.40–1.41×.
- SpInfer / SpInfer-E / Flash-LLM support N ≥ 8 only (their rows start at B = 8).
- **SpInfer cannot run** 50 % qkv (a 64×64 tile with 2408 values), 50 % o (2800), 50 % full o (3056), 60 % o (2424) and
  60 % full o (2712). SpInfer reserves 2304 values per tile, a fixed design constant, so more GPU memory does not help.
  Wanda prunes per output row, so some tiles keep more than half their values.
- SpInfer-E is skipped where the fp16 export has subnormals (both down matrices, 50 % qk: 2–53 values).

##### Wanda 50 % (µs; ratio = their time / ours)

| Matrix | B | **ours** | SpInfer | SpInfer-E | Flash-LLM | cuBLAS bf16 | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs cuBLAS |
|---|---|---|---|---|---|---|---|---|---|---|
| qkv (L28) | 1 | **100.4** | — | — | — | 154.6 | — | — | — | **1.54×** |
| qkv (L28) | 8 | **100.4** | — | — | 186.0 | 179.2 | — | — | **1.85×** | **1.78×** |
| qkv (L28) | 16 | **100.4** | — | — | 187.0 | 180.2 | — | — | **1.86×** | **1.79×** |
| qkv (L28) | 32 | **100.4** | — | — | 188.0 | 186.4 | — | — | **1.87×** | **1.86×** |
| qkv (L28) | 64 | **104.4** | — | — | 186.0 | 185.3 | — | — | **1.78×** | **1.77×** |
| o (L28) | 1 | **59.4** | — | — | — | 91.1 | — | — | — | **1.53×** |
| o (L28) | 8 | **59.4** | — | — | 97.0 | 92.2 | — | — | **1.63×** | **1.55×** |
| o (L28) | 16 | **59.4** | — | — | 97.0 | 98.3 | — | — | **1.63×** | **1.65×** |
| o (L28) | 32 | **62.5** | — | — | 99.0 | 94.2 | — | — | **1.58×** | **1.51×** |
| o (L28) | 64 | **62.5** | — | — | 99.0 | 96.3 | — | — | **1.58×** | **1.54×** |
| gate+up | 1 | **206.8** | — | — | — | 347.1 | — | — | — | **1.68×** |
| gate+up | 8 | **206.8** | 248.8 | 220.2 | 376.0 | 374.8 | **1.20×** | **1.06×** | **1.82×** | **1.81×** |
| gate+up | 16 | **213.0** | 249.9 | 219.1 | 376.0 | 375.8 | **1.17×** | **1.03×** | **1.77×** | **1.76×** |
| gate+up | 32 | **219.1** | 250.9 | 221.2 | 377.0 | 384.0 | **1.15×** | **1.01×** | **1.72×** | **1.75×** |
| gate+up | 64 | **233.5** | 272.4 | 253.9 | 380.0 | 383.0 | **1.17×** | **1.09×** | **1.63×** | **1.64×** |
| down | 1 | **119.8** | — | — | — | 188.4 | — | — | — | **1.57×** |
| down | 8 | **120.8** | 146.4 | — | 227.0 | 219.1 | **1.21×** | — | **1.88×** | **1.81×** |
| down | 16 | **120.8** | 147.5 | — | 227.0 | 221.2 | **1.22×** | — | **1.88×** | **1.83×** |
| down | 32 | **122.9** | 149.5 | — | 229.0 | 227.3 | **1.22×** | — | **1.86×** | **1.85×** |
| down | 64 | **127.0** | 155.6 | — | 229.0 | 231.4 | **1.23×** | — | **1.80×** | **1.82×** |
| qk (L29 full) | 1 | **106.5** | — | — | — | 170.0 | — | — | — | **1.60×** |
| qk (L29 full) | 8 | **106.5** | 119.8 | — | 198.0 | 196.6 | **1.12×** | — | **1.86×** | **1.85×** |
| qk (L29 full) | 16 | **108.5** | 120.8 | — | 199.0 | 198.7 | **1.11×** | — | **1.83×** | **1.83×** |
| qk (L29 full) | 32 | **110.6** | 122.9 | — | 200.0 | 200.7 | **1.11×** | — | **1.81×** | **1.81×** |
| qk (L29 full) | 64 | **114.7** | 136.2 | — | 199.0 | 199.7 | **1.19×** | — | **1.73×** | **1.74×** |
| o (L29 full) | 1 | **100.4** | — | — | — | 148.5 | — | — | — | **1.48×** |
| o (L29 full) | 8 | **100.4** | — | — | 185.0 | 172.0 | — | — | **1.84×** | **1.71×** |
| o (L29 full) | 16 | **102.4** | — | — | 186.0 | 173.1 | — | — | **1.82×** | **1.69×** |
| o (L29 full) | 32 | **102.4** | — | — | 186.0 | 176.1 | — | — | **1.82×** | **1.72×** |
| o (L29 full) | 64 | **105.5** | — | — | 186.0 | 178.2 | — | — | **1.76×** | **1.69×** |

##### Wanda 60 % (µs; ratio = their time / ours)

| Matrix | B | **ours** | SpInfer | SpInfer-E | Flash-LLM | cuBLAS bf16 | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs cuBLAS |
|---|---|---|---|---|---|---|---|---|---|---|
| qkv (L28) | 1 | **84.0** | — | — | — | 154.6 | — | — | — | **1.84×** |
| qkv (L28) | 8 | **84.0** | 94.2 | 89.1 | 153.0 | 180.2 | **1.12×** | **1.06×** | **1.82×** | **2.15×** |
| qkv (L28) | 16 | **84.0** | 96.3 | 90.1 | 154.0 | 180.2 | **1.15×** | **1.07×** | **1.83×** | **2.15×** |
| qkv (L28) | 32 | **88.1** | 98.3 | 92.2 | 156.0 | 188.4 | **1.12×** | **1.05×** | **1.77×** | **2.14×** |
| qkv (L28) | 64 | **94.2** | 104.4 | 104.4 | 155.0 | 187.4 | **1.11×** | **1.11×** | **1.65×** | **1.99×** |
| o (L28) | 1 | **50.2** | — | — | — | 90.1 | — | — | — | **1.79×** |
| o (L28) | 8 | **51.2** | — | — | 79.0 | 92.2 | — | — | **1.54×** | **1.80×** |
| o (L28) | 16 | **51.2** | — | — | 79.0 | 98.3 | — | — | **1.54×** | **1.92×** |
| o (L28) | 32 | **53.2** | — | — | 81.0 | 94.2 | — | — | **1.52×** | **1.77×** |
| o (L28) | 64 | **55.3** | — | — | 81.0 | 96.3 | — | — | **1.46×** | **1.74×** |
| gate+up | 1 | **170.0** | — | — | — | 347.1 | — | — | — | **2.04×** |
| gate+up | 8 | **170.0** | 214.0 | 197.6 | 318.0 | 374.8 | **1.26×** | **1.16×** | **1.87×** | **2.20×** |
| gate+up | 16 | **190.5** | 216.1 | 197.6 | 318.0 | 375.8 | **1.13×** | **1.04×** | **1.67×** | **1.97×** |
| gate+up | 32 | **198.7** | 216.1 | 202.8 | 321.0 | 384.0 | **1.09×** | **1.02×** | **1.62×** | **1.93×** |
| gate+up | 64 | **213.0** | 241.6 | 234.5 | 318.0 | 383.0 | **1.13×** | **1.10×** | **1.49×** | **1.80×** |
| down | 1 | **102.4** | — | — | — | 188.4 | — | — | — | **1.84×** |
| down | 8 | **103.4** | 124.9 | — | 191.0 | 219.1 | **1.21×** | — | **1.85×** | **2.12×** |
| down | 16 | **106.5** | 126.0 | — | 192.0 | 221.2 | **1.18×** | — | **1.80×** | **2.08×** |
| down | 32 | **109.6** | 128.0 | — | 194.0 | 227.3 | **1.17×** | — | **1.77×** | **2.07×** |
| down | 64 | **114.7** | 137.2 | — | 191.0 | 231.4 | **1.20×** | — | **1.67×** | **2.02×** |
| qk (L29 full) | 1 | **92.2** | — | — | — | 170.0 | — | — | — | **1.84×** |
| qk (L29 full) | 8 | **92.2** | 102.4 | 91.1 | 167.0 | 196.6 | **1.11×** | **0.99×** | **1.81×** | **2.13×** |
| qk (L29 full) | 16 | **94.2** | 103.4 | 91.1 | 167.0 | 198.7 | **1.10×** | **0.97×** | **1.77×** | **2.11×** |
| qk (L29 full) | 32 | **97.3** | 106.5 | 94.2 | 169.0 | 200.7 | **1.09×** | **0.97×** | **1.74×** | **2.06×** |
| qk (L29 full) | 64 | **102.4** | 121.8 | 117.8 | 169.0 | 199.7 | **1.19×** | **1.15×** | **1.65×** | **1.95×** |
| o (L29 full) | 1 | **90.1** | — | — | — | 148.5 | — | — | — | **1.65×** |
| o (L29 full) | 8 | **90.1** | — | — | 152.0 | 172.0 | — | — | **1.69×** | **1.91×** |
| o (L29 full) | 16 | **91.1** | — | — | 152.0 | 173.1 | — | — | **1.67×** | **1.90×** |
| o (L29 full) | 32 | **93.2** | — | — | 154.0 | 176.1 | — | — | **1.65×** | **1.89×** |
| o (L29 full) | 64 | **98.3** | — | — | 152.0 | 179.2 | — | — | **1.55×** | **1.82×** |

##### ZipGEMM (lossless dense, on the dense weights) vs cuBLAS bf16, and ours on 50 % / 60 % pruned weights (µs)

| Matrix | B | ZipGEMM (dense) | cuBLAS bf16 | ZipGEMM vs cuBLAS | ours 50 % | ours 60 % | ours 50 % vs ZipGEMM | ours 60 % vs ZipGEMM |
|---|---|---|---|---|---|---|---|---|
| qkv (L28) | 1 | 139.1 | 154.6 | **1.11×** | 100.4 | 84.0 | **1.39×** | **1.66×** |
| qkv (L28) | 8 | 139.1 | 179.2 | **1.29×** | 100.4 | 84.0 | **1.39×** | **1.66×** |
| qkv (L28) | 16 | 139.3 | 180.2 | **1.29×** | 100.4 | 84.0 | **1.39×** | **1.66×** |
| qkv (L28) | 32 | 141.1 | 186.4 | **1.32×** | 100.4 | 88.1 | **1.41×** | **1.60×** |
| qkv (L28) | 64 | 146.3 | 185.3 | **1.27×** | 104.4 | 94.2 | **1.40×** | **1.55×** |
| o (L28) | 1 | 82.0 | 91.1 | **1.11×** | 59.4 | 50.2 | **1.38×** | **1.63×** |
| o (L28) | 8 | 81.6 | 92.2 | **1.13×** | 59.4 | 51.2 | **1.37×** | **1.59×** |
| o (L28) | 16 | 82.6 | 98.3 | **1.19×** | 59.4 | 51.2 | **1.39×** | **1.61×** |
| o (L28) | 32 | 83.8 | 94.2 | **1.12×** | 62.5 | 53.2 | **1.34×** | **1.58×** |
| o (L28) | 64 | 86.7 | 96.3 | **1.11×** | 62.5 | 55.3 | **1.39×** | **1.57×** |
| gate+up | 1 | 303.1 | 347.1 | **1.15×** | 206.8 | 170.0 | **1.47×** | **1.78×** |
| gate+up | 8 | 300.0 | 374.8 | **1.25×** | 206.8 | 170.0 | **1.45×** | **1.76×** |
| gate+up | 16 | 301.5 | 375.8 | **1.25×** | 213.0 | 190.5 | **1.42×** | **1.58×** |
| gate+up | 32 | 313.8 | 384.0 | **1.22×** | 219.1 | 198.7 | **1.43×** | **1.58×** |
| gate+up | 64 | 328.4 | 383.0 | **1.17×** | 233.5 | 213.0 | **1.41×** | **1.54×** |
| down | 1 | 194.3 | 188.4 | **0.97×** | 119.8 | 102.4 | **1.62×** | **1.90×** |
| down | 8 | 193.7 | 219.1 | **1.13×** | 120.8 | 103.4 | **1.60×** | **1.87×** |
| down | 16 | 194.5 | 221.2 | **1.14×** | 120.8 | 106.5 | **1.61×** | **1.83×** |
| down | 32 | 196.4 | 227.3 | **1.16×** | 122.9 | 109.6 | **1.60×** | **1.79×** |
| down | 64 | 200.1 | 231.4 | **1.16×** | 127.0 | 114.7 | **1.58×** | **1.74×** |
| qk (L29 full) | 1 | 155.2 | 170.0 | **1.10×** | 106.5 | 92.2 | **1.46×** | **1.68×** |
| qk (L29 full) | 8 | 155.6 | 196.6 | **1.26×** | 106.5 | 92.2 | **1.46×** | **1.69×** |
| qk (L29 full) | 16 | 155.6 | 198.7 | **1.28×** | 108.5 | 94.2 | **1.43×** | **1.65×** |
| qk (L29 full) | 32 | 179.0 | 200.7 | **1.12×** | 110.6 | 97.3 | **1.62×** | **1.84×** |
| qk (L29 full) | 64 | 186.7 | 199.7 | **1.07×** | 114.7 | 102.4 | **1.63×** | **1.82×** |
| o (L29 full) | 1 | 151.2 | 148.5 | **0.98×** | 100.4 | 90.1 | **1.51×** | **1.68×** |
| o (L29 full) | 8 | 150.9 | 172.0 | **1.14×** | 100.4 | 90.1 | **1.50×** | **1.67×** |
| o (L29 full) | 16 | 151.9 | 173.1 | **1.14×** | 102.4 | 91.1 | **1.48×** | **1.67×** |
| o (L29 full) | 32 | 153.4 | 176.1 | **1.15×** | 102.4 | 93.2 | **1.50×** | **1.65×** |
| o (L29 full) | 64 | 157.4 | 178.2 | **1.13×** | 105.5 | 98.3 | **1.49×** | **1.60×** |

##### Whole decoder layer (sum of its four matmuls), their total / our total

| Wanda | Layer | B | ours total µs | vs cuBLAS | vs SpInfer | vs SpInfer-E | vs Flash-LLM | vs ZipGEMM (dense) |
|---|---|---|---|---|---|---|---|---|
| 50 % | sliding | 1 | 486.4 | 1.61× | — | — | — | 1.48× |
| 50 % | sliding | 8 | 487.4 | 1.78× | 1.21×* (2/4) | 1.06×* (1/4) | 1.82× | 1.47× |
| 50 % | sliding | 16 | 493.6 | 1.77× | 1.19×* (2/4) | 1.03×* (1/4) | 1.80× | 1.45× |
| 50 % | sliding | 32 | 504.9 | 1.77× | 1.17×* (2/4) | 1.01×* (1/4) | 1.77× | 1.46× |
| 50 % | sliding | 64 | 527.4 | 1.70× | 1.19×* (2/4) | 1.09×* (1/4) | 1.70× | 1.44× |
| 50 % | full | 1 | 533.5 | 1.60× | — | — | — | 1.51× |
| 50 % | full | 8 | 534.5 | 1.80× | 1.19×* (3/4) | 1.06×* (1/4) | 1.84× | 1.50× |
| 50 % | full | 16 | 544.7 | 1.78× | 1.17×* (3/4) | 1.03×* (1/4) | 1.81× | 1.48× |
| 50 % | full | 32 | 555.0 | 1.78× | 1.16×* (3/4) | 1.01×* (1/4) | 1.79× | 1.52× |
| 50 % | full | 64 | 580.7 | 1.71× | 1.19×* (3/4) | 1.09×* (1/4) | 1.71× | 1.50× |
| 60 % | sliding | 1 | 406.6 | 1.92× | — | — | — | 1.77× |
| 60 % | sliding | 8 | 408.6 | 2.12× | 1.21×* (3/4) | 1.13×* (2/4) | 1.81× | 1.75× |
| 60 % | sliding | 16 | 432.2 | 2.03× | 1.15×* (3/4) | 1.05×* (2/4) | 1.72× | 1.66× |
| 60 % | sliding | 32 | 449.6 | 1.99× | 1.12×* (3/4) | 1.03×* (2/4) | 1.67× | 1.64× |
| 60 % | sliding | 64 | 477.2 | 1.88× | 1.15×* (3/4) | 1.10×* (2/4) | 1.56× | 1.60× |
| 60 % | full | 1 | 454.7 | 1.88× | — | — | — | 1.77× |
| 60 % | full | 8 | 455.7 | 2.11× | 1.21×* (3/4) | 1.10×* (2/4) | 1.82× | 1.76× |
| 60 % | full | 16 | 482.3 | 2.01× | 1.14×* (3/4) | 1.01×* (2/4) | 1.72× | 1.67× |
| 60 % | full | 32 | 498.8 | 1.98× | 1.11×* (3/4) | 1.00×* (2/4) | 1.68× | 1.69× |
| 60 % | full | 64 | 528.4 | 1.88× | 1.16×* (3/4) | 1.12×* (2/4) | 1.57× | 1.65× |

\* only the matrices that library can run, on both sides (count in parentheses).

**Per-layer ranges** (all six matrices, B = 1–64 for cuBLAS / ZipGEMM, B = 8–64 for the others; ratio = theirs / ours):

| | Gemma 4 31B, 50 % | Gemma 4 31B, 60 % | Qwen3-8B, full card (§8.14), 50 % / 60 % |
|---|---|---|---|
| vs cuBLAS bf16 | 1.48–1.86× | 1.65–2.20× | 1.38–1.79× / 1.47–2.11× |
| vs SpInfer (where it runs) | 1.11–1.23× | 1.09–1.26× | 1.12–1.22× / 1.14–1.40× |
| vs SpInfer-E | 1.01–1.09× | 0.97–1.16× | 0.98–1.18× / 1.01–1.31× |
| vs Flash-LLM | 1.58–1.88× | 1.46–1.87× | 1.47–1.89× / 1.40–1.87× |
| vs ZipGEMM (dense weights) | 1.34–1.63× | 1.54–1.90× | 1.37–1.67× / 1.52–1.93× |
| ZipGEMM vs cuBLAS (dense) | 0.97–1.32× | | 0.84–1.23× |

- **Full card vs MIG slice (§5):** our kernel times fall by 1.6–1.95×; e.g. gate+up 50 % at B = 8 goes 380 → 207 µs.
  That streams 234 MB in 207 µs, about 1.13 TB/s of the card's ~1.46 TB/s. cuBLAS improves by about the same factor,
  so the speedups vs cuBLAS barely move (MIG 1.51–1.88× / 1.67–2.29×).
- **Winning configs:** 271142 / 271133 at B ≤ 8, 271242 / 78242 at B = 16, 78442 at B = 32 (one each 271432 / v5 634442), and
  **v5 at B = 64** in 11 of 12 cells (633841 / 634841 / 634861; one 230841). In the e2e autotuner, v5 wins every B = 64 shape.
- **SpInfer-E** ties or narrowly beats ours only on 60 % full-attention qk at B = 8–32 (0.97–0.99×). Everywhere else
  ours is faster. As on Qwen, the exponent codebook (shared by both) carries most of the gain over SpInfer.
- **ZipGEMM:** on Gemma's dense weights it is only 0.97–1.32× faster than cuBLAS, and slower on down and the full-layer o at B = 1.
  Ours on the pruned weights is 1.34–1.90× faster than it. This compares different models: lossless-dense vs
  pruned-then-lossless.

### 11.2 End to end, full depth, dense vs compressed (`fullcard/e2e_full_g4.py`, logs `fullcard/logs/e2e_{50,60}.log`, `results/e2e_{50,60}_L60_dense.json`)

The 96 GB card holds the whole bf16 model: 54.55 GiB of decoder linears + 2.62 GiB embedding, 57.2 GiB allocated.
So the **dense full-depth baseline is measured**, replacing the §7 extrapolation. Harness: `e2e_g4.py`, run unchanged
through a wrapper. As in §7, "dense" is the same Wanda checkpoint run with cuBLAS, so both sides do identical work.
Each decode step is one CUDA graph with `StaticCache`; B sequences, prompt BOS + one word, 64 steps, median of 3;
`fast2p` configs (incl. v5) autotuned per (shape, batch). The compressed model loads `encode_g4.py`'s cached encodings.
Those predate `d4tc`'s `xq` / `bal` flags, so the wrapper restores them with the defaults they were encoded with.
`fullcard/check_cache_g4.py` (`logs/check_cache.log`) re-checked them with the current kernels: every matrix group of
layers 0, 5, 28, 29 and 59 at both sparsities (40 matrices) reconstructs W with **0 mismatching values**, and v5 633841
is within 1e-5 relative error of fp32.

ms per decode step (tokens/s); speedup = dense time / compressed time:

| Model (60 layers, full) | B=1 | B=4 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|
| dense bf16 (cuBLAS) | 50.78 (19.7) | 52.99 (75.5) | 59.34 (270) | 65.77 (487) | 77.37 (827) |
| DELTA4-E 50 % | 34.49 (29.0) **1.47×** | 35.72 (112) **1.48×** | 41.12 (389) **1.44×** | 48.27 (663) **1.36×** | 62.35 (1026) **1.24×** |
| DELTA4-E 60 % | 30.63 (32.7) **1.66×** | 31.87 (126) **1.66×** | 39.31 (407) **1.51×** | 46.34 (691) **1.42×** | 60.21 (1063) **1.28×** |
| MIG 2g.48gb (§7): 50 % measured | 58.09 | 60.03 | 71.34 | 85.11 | 114.29 |
| MIG (§7): 60 % measured | 54.37 | 56.53 | 67.33 | 81.47 | 110.84 |
| MIG (§7): speedup vs *extrapolated* dense, 50 % / 60 % | 1.54 / 1.64× | 1.58 / 1.68× | 1.47 / 1.56× | 1.38 / 1.44× | 1.25 / 1.29× |
| Qwen3-8B (DELTA4E §8.9, MIG), 50 % / 60 % | 1.46 / 1.68× | 1.48 / 1.72× | 1.44 / 1.53× | 1.37 / 1.43× | 1.23 / 1.27× |

- Decoder weights 54.55 → 27.68 GiB (50 %) / 22.24 GiB (60 %); peak allocated 62.1 GiB in both runs, which time the
  dense model first and then hold it while converting.
- The full card runs the compressed model 1.68–1.84× faster than the MIG slice. The measured full-depth speedups are
  slightly below the MIG extrapolation at small batch (1.47 vs 1.54× at B = 1, 50 %) and match it at B ≥ 16.
- Dense was timed twice, once per process (50 % and 60 % runs): identical to ±0.03 ms.
- **Token identity** with the cuBLAS run: 92 / 79 / 78 / 77 / 78 % (50 %) and 33 / 67 / 63 / 73 / 63 % (60 %).
  This prompt makes the base model emit long digit runs ("1990000…", "1000000000.000…"), where the top logits are
  near-ties, so fp32 summation-order differences between our kernel and cuBLAS flip the argmax. One flip changes the
  rest of the sequence, and the counts are positional. The weights are bit-exact (check above; §4), and §2's
  token-by-token check on this decode path gives ppl 6.31 and "Paris." on the compressed 50 % model.

### 11.3 Files (`~/project/gemma4_31b/fullcard/`)

| File | Purpose |
|---|---|
| `export_dense_g4.py` | Dense layer-28/29 matrices → raw bf16 for ZipGEMM (`/data/tmp/mats_gemma4/dense_*.bf16`), CPU |
| `final_compare_g4.py` | §11.1: ours / cuBLAS / SpInfer / SpInfer-E / Flash-LLM / ZipGEMM, parseable `R …` lines |
| `tabulate_g4.py` | Markdown tables + whole-layer totals from the log → `results/final_compare_tables.md` |
| `e2e_full_g4.py` | §11.2: `e2e_g4.py` with results to `fullcard/results` and `xq` / `bal` set on cached encodings |
| `check_cache_g4.py` | Bit-exact re-check of the cached encodings with the current kernels |
| `launch.sh` | Detached launch of one job on the local GPU; writes `logs/<name>.log` and the `logs/done_<name>` marker |

```bash
cd ~/project/gemma4_31b/fullcard
python3 export_dense_g4.py                                # login node, CPU
./launch.sh final_compare final_compare_g4.py             # ~1.5 h
python3 tabulate_g4.py > results/final_compare_tables.md
./launch.sh e2e_50 e2e_full_g4.py 50 --layers 60 --dense  # ~3 min each
./launch.sh e2e_60 e2e_full_g4.py 60 --layers 60 --dense
./launch.sh check_cache check_cache_g4.py 50 60
```
