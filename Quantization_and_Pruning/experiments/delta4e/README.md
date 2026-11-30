# Results gallery

Every figure in this folder, what it shows, and where its numbers come from. All figures are drawn by
[`make_figures.py`](make_figures.py) from [`data.py`](data.py), which copies each number from the measurement docs
and names its source. To redraw them, from the repository root: `python3 Quantization_and_Pruning/experiments/delta4e/make_figures.py`.

Method code and full reports: [`../../pruning/unstructured/delta4e/`](../../pruning/unstructured/delta4e/). Paths such as
`docs/...`, `delta4/...` and `gemma4_31b/...` below are relative to that folder.

**Setup.** One NVIDIA RTX PRO 6000 Blackwell (full card: 188 SMs, ~1.46 TB/s, 96 GB), CUDA 13.3, PyTorch 2.14.
Models: Qwen3-8B and Gemma 4 31B, pruned with Wanda (unstructured) to 50 % and 60 %. Kernel timings flush the L2 cache
before every call. End-to-end runs decode 64 tokens per sequence, one CUDA graph per step, median of 3 runs.

**Colour key** (the same in every figure): grey = dense / cuBLAS · light blue = DELTA4-E 50 % · dark blue =
DELTA4-E 60 % · each baseline keeps its own colour. Curves are smooth monotone fits through the measured points
(the dots).

---

## 1 · End-to-end speed-up

![](figures/1_e2e_speedup.png)

| ms per decode step | batch 1 | batch 4 | batch 16 | batch 32 | batch 64 |
|---|:---:|:---:|:---:|:---:|:---:|
| Qwen3-8B · dense | 14.16 | 15.17 | 16.59 | 19.04 | 22.28 |
| Qwen3-8B · DELTA4-E 50 % | 10.39 | 11.02 | 12.35 | 13.85 | 17.65 |
| Qwen3-8B · DELTA4-E 60 % | 9.54 | 10.16 | 11.76 | 13.36 | 16.99 |
| Gemma 4 31B · dense | 50.78 | 52.99 | 59.34 | 65.77 | 77.37 |
| Gemma 4 31B · DELTA4-E 50 % | 34.49 | 35.72 | 41.12 | 48.27 | 62.35 |
| Gemma 4 31B · DELTA4-E 60 % | 30.63 | 31.87 | 39.31 | 46.34 | 60.21 |

**Takeaway.** The gain is largest at small batch, where decoding is purely memory-bound. It shrinks at batch 64
because attention, norms and the LM head (left dense) take a larger share of each step.
Source: `docs/FINAL_RESULTS.md` §5, §7; raw: `delta4/results/e2e_tc_*_fast2p.json`, `gemma4_31b/fullcard/results/`.

## 2 · Throughput

![](figures/2_throughput.png)

| Tokens / s at batch 64 | dense | DELTA4-E 50 % | DELTA4-E 60 % |
|---|:---:|:---:|:---:|
| Qwen3-8B | 2,873 | 3,626 | 3,767 |
| Gemma 4 31B | 827 | 1,026 | 1,063 |

## 3 · Kernels against other methods

![](figures/3_kernels_vs_baselines.png)

| One Qwen3-8B layer, their GPU time / ours | batch 1 | batch 8 | batch 16 | batch 32 | batch 64 |
|---|:---:|:---:|:---:|:---:|:---:|
| vs cuBLAS · 50 % / 60 % | — | 1.52 / 1.73 | 1.46 / 1.54 | 1.40 / 1.49 | 1.36 / 1.45 |
| vs ZipGEMM · 50 % / 60 % | 1.55 / 1.81 | 1.56 / 1.78 | 1.46 / 1.56 | 1.41 / 1.50 | 1.43 / 1.53 |
| vs SpInfer · 50 % / 60 % | n/a | 0.99 / 1.00 | 0.95 / 0.91 | 0.91 / 0.88 | 0.94 / 0.95 |
| vs SpInfer-E · 50 % / 60 % | n/a | 0.96 / 1.04 | 0.92 / 0.91 | 0.89 / 0.91 | 1.00 / 1.03 |

**Takeaway.** Clearly faster than dense and lossless-dense kernels at every batch size. Level with SpInfer at batch
8 and 5–12 % behind at 16–64, although DELTA4-E reads 6–12 % fewer bytes: our kernel streams memory less efficiently
(`docs/KERNEL_PROFILING.md` §8). SpInfer cannot run batch 1 or the 50 % `o_proj` matrix (excluded on both sides).
cuBLAS at batch 1 is shown only for two matrices in the source, so it is left out here.
Source: `docs/FINAL_RESULTS.md` §4.1 (Nsight Compute GPU time).

## 4 · Every matrix beats cuBLAS

![](figures/4_per_matrix_heatmap.png)

**Takeaway.** All 40 matrix × batch × sparsity cells are 1.38–2.11× faster than cuBLAS. The large MLP matrices
(gate+up, down) gain the most. Source: `docs/FINAL_RESULTS.md` §4 (CUDA-event timing, L2 flushed).

## 5 · Bytes per weight

![](figures/5_bytes_per_weight.png)

| Format | Stores per nonzero | 50 % | 60 % |
|---|---|:---:|:---:|
| Dense bf16 | every weight, 16 bits | 1.000 | 1.000 |
| Flash-LLM | 16-bit value + 16-bit index | 1.000 | 0.800 |
| DELTA4 | 16-bit value + 4-bit gap | 0.625 | 0.501 |
| SpInfer | 16-bit value + 1-bit-per-weight bitmap | 0.563 | 0.463 |
| **DELTA4-E** | **12-bit value + 4-bit gap** | **0.507** | **0.406** |

DELTA4-E and DELTA4 are measured on Qwen3-8B (padding and checkpoints included); SpInfer and Flash-LLM are computed
from their storage formats.

## 6 · Why the value code is lossless

![](figures/6_exponent_range.png)

**Takeaway.** Dense matrices use 26–33 distinct exponents; Wanda keeps the larger weights, and their exponents fit in
8–15 values. A 15-wide window covers 100 % of Gemma's pruned nonzeros (0 patches); on Qwen3-8B 11 of 252 matrices need
a few patches (≤ 0.003 % of values). Source: `gemma4_31b/results/expstats.json`, `expstats.md`.

## 7 · Spare GPU units pay for decompression

![](figures/7_idle_resources.png)

**Takeaway.** Dense decoding waits on memory and leaves the integer units, registers and issue slots almost idle.
DELTA4-E uses them to decode, reads 109 MB instead of 202 MB, and finishes 1.39× sooner.
Source: `docs/DECODE_IDLE_RESOURCES.md` §2 (Nsight Compute).

## 8 · Memory and accuracy

![](figures/8_memory_accuracy.png)

| | dense | 50 % | 60 % |
|---|:---:|:---:|:---:|
| Qwen3-8B weights (GiB) | 15.26 | 8.88 | 7.59 |
| Gemma 4 31B decoder weights (GiB) | 54.55 | 27.68 | 22.24 |
| Qwen3-8B WikiText-2 perplexity | 9.73 | 11.37 | 16.05 |
| Gemma 4 31B WikiText-2 perplexity | 5.336 | 6.681 | 10.197 |

**Takeaway.** DELTA4-E reproduces the pruned weights bit for bit (checked on all 29.3 B Gemma weights), so the
perplexity change comes from pruning alone. Raw perplexities: [`perplexity/`](perplexity/).

## 9 · The stored word

![](figures/9_format.png)

Full byte-level format: `docs/2_delta4e_tensorcore/DELTA4E.md` §4.4.

---

## Files

| Path | Contents |
|---|---|
| `figures/*.png` | the figures above (200 dpi) |
| `data.py` | every plotted number, with its source document |
| `make_figures.py` | draws all figures (matplotlib, numpy, scipy) |
| `perplexity/qwen3_8b/*.json`, `perplexity/gemma4_31b/*.json` | WikiText-2 perplexity of the dense and pruned models |
