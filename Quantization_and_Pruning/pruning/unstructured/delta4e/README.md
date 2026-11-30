# DELTA4-E

### Lossless compressed sparse LLM weights on Blackwell tensor cores

*Course project · DA4022 · `Quantization_and_Pruning/` module*  
**Author:** Ganji Pushya Mithra Reddy (230151007) · [@ganjipushyamithrareddy-a11y](https://github.com/ganjipushyamithrareddy-a11y)

![DELTA4-E at a glance](../../../experiments/delta4e/figures/0_headline.png)

Pruning removes half or more of an LLM's weights, but a pruned model only runs faster if it is **stored in fewer
bytes** and the GPU can **turn those bytes back into tensor-core work cheaply**. DELTA4-E does both:

- it stores every nonzero weight in **16 bits, exactly** (no rounding, no retraining);
- its CUDA kernel **decodes the weights on the fly** while the tensor cores multiply;
- on an NVIDIA RTX PRO 6000 (Blackwell) this makes decoding **1.24–1.66× faster** than dense bf16 and **halves the
  weight memory**.

This folder contains the **encoder, the GPU kernels and the end-to-end runner**. Its input is any bf16 checkpoint
pruned with unstructured sparsity; we used Wanda at 50 % and 60 % (pruning code is not included).

**Contents:** [How it works](#how-it-works) · [Using it](#using-it) · [Results](#results) ·
[Where everything is](#where-everything-is) · [Quick start](#quick-start) · [Limitations](#limitations)

---

## How it works

![The DELTA4-E word](../../../experiments/delta4e/figures/9_format.png)

| Piece | What it does |
|---|---|
| **Positions** | Nonzeros are stored row by row inside 64×64 tiles as a 4-bit gap to the previous nonzero (DELTA4 coding). Checkpoints let 8 warps decode one tile in parallel. |
| **Values** | Pruning leaves only 8–21 distinct exponents per matrix (figure below). Each value keeps its sign and mantissa and replaces its 8-bit exponent with a 4-bit index into a 15-wide window. Values outside the window are stored as exact patches. |
| **Kernel** | A persistent, warp-specialised kernel streams compressed tiles with TMA. CUDA-core warps decode a tile into shared memory while tensor-core warps multiply the previous one. |

![Exponent range](../../../experiments/delta4e/figures/6_exponent_range.png)

---

## Using it

```python
import torch
from d4tc import Delta4EFast2          # encoder + kernels   (delta4/d4tc.py)
from delta4e_ref import decode         # reference decoder   (delta4/delta4e_ref.py)

W = pruned_linear.weight.data           # bf16 [R, C], R and C multiples of 64, any unstructured sparsity
enc = Delta4EFast2(W, pair=2)           # encode on the GPU (device="cpu" also works, same bytes)
print(enc.bytes / (2 * W.numel()))      # ≈ 0.507 at 50 % sparsity, 0.406 at 60 %
assert torch.equal(decode(enc).view(torch.int16), W.cpu().view(torch.int16))   # bit-exact

from e2e_tc import TCMat                # GPU matmul with a tuned kernel config (delta4/e2e_tc.py)
m = TCMat(W, "fast2p")                  # encodes W as above
m.tune([1, 8, 64])                      # pick the fastest kernel variant per batch size (once per shape)
y = m(x)                                # x: bf16 [B, C], B = 1–64  ->  y = x @ W.T, bf16 [B, R], fp32 accumulation
```

`e2e_tc.py` does this for every decoder linear layer of a Hugging Face model (`--fmt fast2p`). The kernel works directly on the
compressed bytes: the dense matrix is never rebuilt in GPU memory.

---

## Results

All measurements: one RTX PRO 6000 Blackwell (188 SMs, 1.46 TB/s), CUDA 13.3, PyTorch 2.14.
Every figure and table is listed with its source in the **[results gallery](../../../experiments/delta4e/README.md)**.

### Faster end to end

![End-to-end speed-up](../../../experiments/delta4e/figures/1_e2e_speedup.png)

| Speed-up vs dense bf16 | batch 1 | batch 4 | batch 16 | batch 32 | batch 64 |
|---|:---:|:---:|:---:|:---:|:---:|
| Qwen3-8B · 50 % | **1.36×** | **1.38×** | **1.34×** | **1.37×** | **1.26×** |
| Qwen3-8B · 60 % | **1.49×** | **1.49×** | **1.40×** | **1.40×** | **1.28×** |
| Gemma 4 31B · 50 % | **1.47×** | **1.48×** | **1.44×** | **1.36×** | **1.24×** |
| Gemma 4 31B · 60 % | **1.66×** | **1.66×** | **1.51×** | **1.42×** | **1.28×** |

### Faster kernels

![Kernels vs baselines](../../../experiments/delta4e/figures/3_kernels_vs_baselines.png)

| One decoder layer vs… | 50 % sparse | 60 % sparse | Verdict |
|---|:---:|:---:|---|
| cuBLAS (dense) | 1.36–1.52× | 1.45–1.94× | ✅ clearly faster |
| ZipGEMM (lossless dense, ASPLOS'26) | 1.41–1.56× | 1.50–1.81× | ✅ clearly faster |
| Flash-LLM (sparse, VLDB'24) | 1.5–1.8× | 1.5–1.8× | ✅ clearly faster |
| SpInfer (sparse, EuroSys'25) | 0.91–0.99× | 0.88–1.00× | ➖ level at batch 8, 5–12 % behind at 16–64 |

DELTA4-E is also the only one of these sparse kernels that runs **batch 1** and **every** matrix.

### Smaller and exact

![Bytes per weight](../../../experiments/delta4e/figures/5_bytes_per_weight.png)

![Memory and accuracy](../../../experiments/delta4e/figures/8_memory_accuracy.png)

| | Qwen3-8B | Gemma 4 31B |
|---|:---:|:---:|
| Weights: dense → 50 % → 60 % | 15.3 → 8.9 → 7.6 GiB | 54.6 → 27.7 → 22.2 GiB |
| Error added by DELTA4-E | **none (bit-exact)** | **none (0 of 29.3 B values differ)** |

More figures (throughput, per-matrix heat map, GPU unit usage) are in the **[results gallery](../../../experiments/delta4e/README.md)**.

---

## Where everything is

DELTA4-E follows the course repository's layout: the method lives here, its configs, tests and results live in the
module-level folders, and shared metadata lives in the shared registries.

| What | Path (from the repository root) |
|---|---|
| Method code and reports | `Quantization_and_Pruning/pruning/unstructured/delta4e/` (this folder) |
| Experiment configs | [`Quantization_and_Pruning/configs/delta4e/`](../../../configs/delta4e/) |
| CPU tests | [`Quantization_and_Pruning/tests/test_delta4e.py`](../../../tests/test_delta4e.py) |
| Figures, results gallery, perplexities | [`Quantization_and_Pruning/experiments/delta4e/`](../../../experiments/delta4e/README.md) |
| Result rows (shared schema) | [`Performance_Metrics/results/delta4e.csv`](../../../../Performance_Metrics/results/delta4e.csv) |
| Backbones | `Backbones/registry.yaml`: `text.qwen3-8b`, `text.gemma-4-31b` |
| Datasets | `Dataloaders/registry.yaml`: `text.wikitext2.test` (evaluation), `text.c4.calibration` (pruning only) |

Inside this folder:

```
├── delta4/                 core code (see delta4/README.md)
│   ├── d4tc.py             core: DELTA4-E encoder + all tensor-core kernels (one CUDA extension)
│   ├── delta4e_ref.py      core: pure-PyTorch reference decoder (CPU), used by the tests
│   ├── delta4.py           core: original DELTA4 (phase 1, batch 1, CUDA cores)
│   ├── e2e_tc.py           experiment: end-to-end decoding of a pruned model, dense vs DELTA4-E
│   ├── test_d4tc.py        GPU kernel tests (sm_120)
│   ├── final_compare.py    experiment: per-layer benchmark against all baselines
│   ├── profile/            Nsight Compute / Systems scripts and summaries
│   └── logs/, results/     console output and raw JSON of every run
├── gemma4_31b/             encoder, kernels and end to end for Gemma 4 31B (layer-by-layer loading)
├── spinfer_e/              ablation: SpInfer's kernel with our value code (Apache-2.0)
├── baselines/              harnesses for SpInfer / Flash-LLM / ZipGEMM
├── vllm_prof/              vLLM profile showing idle GPU units during dense decoding (motivation)
└── docs/                   full reports (below)
```

| Document | Contents |
|---|---|
| [`docs/FINAL_RESULTS.md`](docs/FINAL_RESULTS.md) | every final measurement, setup and test list |
| [`docs/2_delta4e_tensorcore/DELTA4E.md`](docs/2_delta4e_tensorcore/DELTA4E.md) | full design: format (§4), kernels (§5), re-implementation guide (§12) |
| [`docs/KERNEL_PROFILING.md`](docs/KERNEL_PROFILING.md) | Nsight profiler study of all kernels |
| [`docs/DECODE_IDLE_RESOURCES.md`](docs/DECODE_IDLE_RESOURCES.md) | why there is spare GPU capacity for decompression |
| [`docs/2_delta4e_tensorcore/DEVLOG.md`](docs/2_delta4e_tensorcore/DEVLOG.md) | development history, what was tried and dropped |
| [`docs/1_delta4_batch1/REPORT.md`](docs/1_delta4_batch1/REPORT.md) | phase 1: reproducing DELTA4 at batch 1 |
| [`docs/3_gemma4_31b/REPORT.md`](docs/3_gemma4_31b/REPORT.md) | phase 3: the larger Gemma 4 31B model |

---

## Quick start

Install PyTorch for your CUDA version from the [official selector](https://pytorch.org/get-started/locally/) (tested:
2.14.0+cu130), then this method's requirements:

```bash
pip install -r Quantization_and_Pruning/pruning/unstructured/delta4e/requirements.txt
```

**CPU smoke test** (no GPU needed; encodes random sparse matrices on CPU and checks that the reference decoder gets
every bit back, plus configs and result rows):

```bash
python3 -m pytest Quantization_and_Pruning/tests/test_delta4e.py -q
```

**GPU** (NVIDIA Blackwell, sm_120, CUDA 13.x), from this folder:

```bash
cd Quantization_and_Pruning/pruning/unstructured/delta4e/delta4
python3 -c "import d4tc; d4tc.ext()"                                   # build the CUDA extension (~14 min once)
python3 test_d4tc.py F                                                  # kernel correctness
python3 e2e_tc.py /path/to/Qwen3-8B-wanda-50 --fmt fast2p --batches 1,4,16,32,64 --steps 64 --reps 3
```

The last command is the reproduction command for `configs/delta4e/qwen3_8b_wanda50.yaml`; its output JSON matches the
`delta4e-text.qwen3-8b-wanda50-*` rows of the metrics CSV. To rebuild the CSV and the figures from the raw JSON:

```bash
python3 Quantization_and_Pruning/experiments/delta4e/make_metrics_csv.py
python3 Quantization_and_Pruning/experiments/delta4e/make_figures.py
```

**Paths.** The experiments ran on a cluster; scripts use absolute data paths under `/data/` (models,
build cache, exported matrices, baseline clones). To run elsewhere, replace that prefix inside this folder:
`grep -rl /data . | xargs sed -i 's|/data|/your/path|g'`. Commands written as
`run -t SECS file.py` in the docs used the cluster's GPU launcher; elsewhere run `python3 file.py`.
Baselines for the comparisons: [SpInfer](https://github.com/xxyux/SpInfer) and
[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26), with the harnesses in `baselines/`.

**Not committed** (per the repository rules): model weights and pruned checkpoints, datasets, the compiled CUDA
extension, and raw profiler reports (`*.ncu-rep`, `*.nsys-rep`, several GB). The numbers taken from them are in the
text logs and docs.

---

## Limitations

- Against SpInfer the kernel is level at batch 8 and 5–12 % slower at batch 16–64. The bottleneck is the hand-off
  from decoding to the tensor cores, not memory ([profiling §8](docs/KERNEL_PROFILING.md)).
- Measured for decoding (batch 1–64); prefill and large-batch GEMMs were not measured.
- Built and tuned for Blackwell (sm_120). Other GPUs need re-tuning, and GPUs before Hopper (no TMA) a different
  memory pipeline.
- bf16 weights only; the value code relies on the bf16 exponent layout.
- The Gemma per-layer comparison with SpInfer used CUDA-event timing, which includes launch overhead, so treat
  those ratios as an upper bound.

## References

- DELTA4: *Sparse matrix-vector multiplication for low sparsity* (anonymous ICML submission). Reproduced in phase 1.
- Flash-LLM: Xia et al., VLDB 2024.
- SpInfer: EuroSys 2025.
- ZipServ / ZipGEMM: ASPLOS 2026.
- Wanda: Sun et al., *A Simple and Effective Pruning Approach for Large Language Models*, ICLR 2024.

## Third-party code

`spinfer_e/` and `baselines/spinfer_flush/` contain code from SpInfer and Flash-LLM; `baselines/zipserv/` contains code
from ZipServ. Both are under the Apache License 2.0 (license files in those folders), and our changes are marked at the
top of each modified file. Everything else is our own work.
