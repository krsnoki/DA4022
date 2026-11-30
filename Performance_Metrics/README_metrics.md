# Performance Metrics and Benchmark Protocol

## Purpose

This is the shared measurement contract for the repository. A method is not considered “hardware-aware” merely because it reduces FLOPs or parameter count; it should demonstrate measured resource behavior on named hardware and report task quality alongside it.

## Core metrics

| Metric | Definition to record | Notes |
|---|---|---|
| Quality | Task-specific score and evaluator/version | Include unmodified baseline and quality delta. |
| Latency | Wall-clock time with units and timing scope | For generation, separate prefill and decode; report median and p95 when enough samples exist. |
| Throughput | samples/s, tokens/s, or frames/s | State batch size and whether it includes preprocessing. |
| Peak memory | Peak allocated and/or device memory, with measurement method | Do not mix allocated/reserved/system memory without labels. |
| Model size | Parameter count and on-disk weight size | State dtype/format and whether adapters are included. |
| Energy | Joules per request/token/sample, if measured | Record sensor/API, power sampling interval, idle subtraction, and scope. Use `not_measured` rather than inventing values. |
| Cost | Cloud/hardware cost per unit, if applicable | Give provider, instance, pricing date and calculation. |
| Robustness | Quality across seeds, distributions, or hardware | Include only when evaluated. |

## Minimum experiment metadata

Every result row should include:

- paper/method ID, implementation commit, and status (`reproduced`, `partial`, etc.);
- backbone ID/revision and dataset ID/split/revision;
- preprocessing/tokenizer version, seed, number of examples, task metric;
- device make/model, accelerator memory, driver/runtime version;
- Python/framework/library versions and kernel backend;
- batch size, input/output/sequence length or image resolution;
- dtype/quantization format, method settings, warm-up count, measured iterations;
- timing boundaries (includes load? preprocess? tokenization? generation? synchronization?);
- quality, latency, throughput, memory, energy and cost fields, using explicit null/status when not measured.

## Measurement procedure

1. Fix an environment and capture software/hardware metadata.
2. Run correctness/quality checks first.
3. Warm up the model and kernels. Synchronize asynchronous GPU work at measurement boundaries.
4. Use enough repeated runs to report stable summary statistics; retain raw samples when practical.
5. Measure baseline and adapted variant using the same inputs and settings.
6. Report preprocessing, transfer, compilation, and initialization costs separately if they are excluded from steady-state latency.
7. Report failures and unsupported configurations; do not silently drop them.

## Required report format

Use one machine-readable CSV/JSON row per experiment configuration. At minimum:

```text
experiment_id,paper_id,method,commit,backbone_id,backbone_revision,dataset_id,split,seed,device,framework_version,dtype,batch_size,input_length,output_length,quality_metric,quality_value,latency_median_ms,latency_p95_ms,throughput,peak_memory_mb,energy_j,status,notes
```

Unknown/not-measured quantities should be empty/null plus a `status` or notes entry—never `0` unless zero was actually measured.

### Result files

| Paper / method | File | Rows |
|---|---|---|
| DELTA4-E (lossless compressed unstructured-sparse weights), `Quantization_and_Pruning/` | [`results/delta4e.csv`](results/delta4e.csv) | Decode latency and throughput at batch 1–64 for Qwen3-8B and Gemma 4 31B (Wanda 50 / 60 %), each with its dense bf16 baseline on the same pruned checkpoint; DELTA4 batch-1 reproduction rows; unpruned perplexity reference rows. Details: [`Quantization_and_Pruning/pruning/unstructured/delta4e/README.md`](../Quantization_and_Pruning/pruning/unstructured/delta4e/README.md). |

#### DELTA4-E rows (excerpt: batch 1 and 64; every field of all 48 rows is in `results/delta4e.csv`)

Backbones `text.qwen3-8b` @ `b968826`, `text.gemma-4-31b` @ `5bbc2fb`; bf16; NVIDIA RTX PRO 6000 Blackwell Server Edition (full card for DELTA4-E, MIG 1g.24gb slice for the DELTA4 batch-1 rows); quality = WikiText-2 test perplexity (lower is better; DELTA4-E is bit-exact, so it equals the pruned checkpoint's). Latency = median ms per decode step (one CUDA graph replay), 64 decode steps (DELTA4: 100). Peak memory: not measured per variant. Energy: `not_measured`. Regenerate with `python3 Quantization_and_Pruning/experiments/delta4e/make_metrics_csv.py`.

| experiment_id | variant | batch | quality_value | latency_median_ms | throughput | status |
|---|---|---:|---:|---:|---:|---|
| `delta4e-text.qwen3-8b-wanda50-b1-dense` | dense bf16 (baseline) | 1 | 11.365 | 14.161 | 70.6 tok/s | partial |
| `delta4e-text.qwen3-8b-wanda50-b1-delta4e` | DELTA4-E | 1 | 11.365 | 10.387 | 96.3 tok/s | partial |
| `delta4e-text.qwen3-8b-wanda50-b64-dense` | dense bf16 (baseline) | 64 | 11.365 | 22.284 | 2872.0 tok/s | partial |
| `delta4e-text.qwen3-8b-wanda50-b64-delta4e` | DELTA4-E | 64 | 11.365 | 17.65 | 3626.1 tok/s | partial |
| `delta4e-text.qwen3-8b-wanda60-b1-dense` | dense bf16 (baseline) | 1 | 16.049 | 14.173 | 70.6 tok/s | partial |
| `delta4e-text.qwen3-8b-wanda60-b1-delta4e` | DELTA4-E | 1 | 16.049 | 9.538 | 104.8 tok/s | partial |
| `delta4e-text.qwen3-8b-wanda60-b64-dense` | dense bf16 (baseline) | 64 | 16.049 | 21.689 | 2950.8 tok/s | partial |
| `delta4e-text.qwen3-8b-wanda60-b64-delta4e` | DELTA4-E | 64 | 16.049 | 16.994 | 3766.0 tok/s | partial |
| `delta4e-text.gemma-4-31b-wanda50-b1-dense` | dense bf16 (baseline) | 1 | 6.681 | 50.78 | 19.7 tok/s | partial |
| `delta4e-text.gemma-4-31b-wanda50-b1-delta4e` | DELTA4-E | 1 | 6.681 | 34.486 | 29.0 tok/s | partial |
| `delta4e-text.gemma-4-31b-wanda50-b64-dense` | dense bf16 (baseline) | 64 | 6.681 | 77.369 | 827.2 tok/s | partial |
| `delta4e-text.gemma-4-31b-wanda50-b64-delta4e` | DELTA4-E | 64 | 6.681 | 62.352 | 1026.4 tok/s | partial |
| `delta4e-text.gemma-4-31b-wanda60-b1-dense` | dense bf16 (baseline) | 1 | 10.197 | 50.776 | 19.7 tok/s | partial |
| `delta4e-text.gemma-4-31b-wanda60-b1-delta4e` | DELTA4-E | 1 | 10.197 | 30.626 | 32.7 tok/s | partial |
| `delta4e-text.gemma-4-31b-wanda60-b64-dense` | dense bf16 (baseline) | 64 | 10.197 | 77.348 | 827.4 tok/s | partial |
| `delta4e-text.gemma-4-31b-wanda60-b64-delta4e` | DELTA4-E | 64 | 10.197 | 60.206 | 1063.0 tok/s | partial |
| `delta4-text.qwen3-8b-wanda50-b1-dense` | dense bf16 (baseline) | 1 | 11.365 | 43.284 | 23.1 tok/s | reproduced |
| `delta4-text.qwen3-8b-wanda50-b1-delta4` | DELTA4 (original batch-1 format) | 1 | 11.365 | 31.492 | 31.8 tok/s | reproduced |
| `delta4-text.qwen3-8b-wanda60-b1-dense` | dense bf16 (baseline) | 1 | 16.049 | 43.286 | 23.1 tok/s | reproduced |
| `delta4-text.qwen3-8b-wanda60-b1-delta4` | DELTA4 (original batch-1 format) | 1 | 16.049 | 26.269 | 38.1 tok/s | reproduced |
| `delta4-text.qwen3-8b-wanda70-b1-dense` | dense bf16 (baseline) | 1 | 64.751 | 43.286 | 23.1 tok/s | reproduced |
| `delta4-text.qwen3-8b-wanda70-b1-delta4` | DELTA4 (original batch-1 format) | 1 | 64.751 | 20.993 | 47.6 tok/s | reproduced |

`partial` marks DELTA4-E rows: they are our own measurements of our method, not a reproduction of a published result. The DELTA4 rows (phase 1, the original batch-1 format DELTA4-E builds on) match its published claims and are marked `reproduced`.

## Recommended plots

- quality vs. latency;
- quality vs. peak memory;
- tokens/s vs. sequence length and batch size;
- quality vs. compression ratio/sparsity/bit-width;
- energy per token/request vs. quality, only for measured energy;
- Pareto frontiers across configurations.

## Paper references with system/energy relevance

- [GreenMoE: Exploiting Dynamic Load Imbalance for Energy-Efficient Long-Context MoE Training](https://openreview.net/forum?id=ShvjLjCOGB)
- [Layout and Fusion Trade-offs for Mixture-of-Experts Inference under Single-Node Tensor Parallelism](https://openreview.net/forum?id=y2sY80Q3fh)
- [EfficientRollout: System-Aware Self-Speculative Decoding for RL Rollouts](https://openreview.net/forum?id=uCthChFfbe)
- [official AdaptFM accepted-paper list](https://adaptfm.gitlab.io/accepted-papers) for StreamAttention, Prelude, Staircase Streaming, and other systems-focused papers.

## Benchmark anti-patterns

Do not compare different checkpoints, input lengths, quantization settings, warm-up policies, or batch sizes and attribute the whole difference to a method. Do not report GPU utilization alone as speed. Do not mix paper-reported numbers with locally reproduced numbers without marking the source.
