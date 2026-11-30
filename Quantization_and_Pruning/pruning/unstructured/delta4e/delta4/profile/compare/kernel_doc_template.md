# Kernel-level profiling: DELTA4-E vs SpInfer, SpInfer-E, Flash-LLM, cuBLAS and ZipGEMM

Nsight Compute (ncu) and Nsight Systems (nsys) comparison of six GEMM kernels on the four weight matrices of a Qwen3-8B
decoder layer, plus the same kernels' time inside the running model. Written 2026-11-25. Complements the timed benchmarks
(`2_delta4e_tensorcore/DELTA4E.md` §8.14, `FINAL_RESULTS.md`) and our own-kernel deep profiles (DELTA4E.md §8.12–8.13),
and **corrects** the SpInfer conclusion of the timed benchmarks (§7).

**Summary**
- **vs cuBLAS (dense bf16):** ours is faster on every matrix and batch. Inside the model: 1.1–2.1× per matrix,
  1.53–1.78× on the four matrices together (§6).
- **vs ZipGEMM (dense weights) and Flash-LLM:** ours is faster everywhere: ncu layer sum 1.41–1.81× vs ZipGEMM;
  1.3–1.9× vs Flash-LLM per call.
- **vs SpInfer and SpInfer-E:**
  - **ncu (closest to the in-model regime, §7):** close to a tie. SpInfer is 0–12 % faster than ours per layer at B ≥ 16
    (ncu 0.88–1.00×); at B = 8 it is a tie (0.99–1.04×).
  - **Flushed micro-benchmarks (nsys):** ours is 1.11–1.18× faster, but that number is inflated by the cache-flush
    method (§7).
  - **What only ours does:** run batch 1 and the 50 % o_proj matrix (SpInfer fails on it), while reading fewer bytes
    than SpInfer.
- **Where our kernel loses:** streaming efficiency (DRAM 42–74 % of peak vs SpInfer 48–82 %). Our warps stall on
  barriers and dependencies in the decode → tensor-core hand-off, not on memory (§8).

## 1. Setup
| Item | Value |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell, full bare-metal cards (MIG off, 188 SMs, 1.79 TB/s peak, 96 GB); one library per GPU, 4 GPUs in parallel |
| Profilers | Nsight Compute 2026.2.0 (`--set full` + tensor/ALU/FMA pipe and DRAM byte metrics, root because counters are admin-only); Nsight Systems 2026.1.3 (`--trace=cuda,nvtx`) |
| Matrices | Qwen3-8B layer 17: qkv 6144×4096, o_proj 4096×4096, gate+up 24576×4096, down 4096×12288 |
| Sparsity / batch | Wanda 50 % and 60 %; batch (N) 1, 8, 16, 32, 64 (SpInfer, SpInfer-E and Flash-LLM from 8: their kernels need N ≥ 8) |
| Inputs | ours: real weights, bf16; SpInfer / SpInfer-E: real weights, fp16 (bf16 → fp16 exact), bug-fixed (`MAX2304`); Flash-LLM: its own harness (random weights at the same sparsity); cuBLAS: `F.linear` bf16 on the pruned weights (dense compute); ZipGEMM: the dense (unpruned) weights, bf16 |
| Configuration | each library at its fastest setting per shape (ours: tuned config, e.g. 271xxx at B ≤ 16, 78442 / 63xxxx at B = 32–64; others: best split-K) |

**Three measurement regimes** (§7 compares them):
1. **ncu**: each kernel replayed in isolation with clocks locked to base and caches invalidated by the profiler.
   Gives the hardware counters (§3, §4, §8, Appendix).
2. **nsys, flushed micro-benchmark**: real clocks; each call follows a 512 MB memset that evicts L2. Per call =
   main kernel + split-K reduction (or our zero-fill + cast); median of 60 (ours / cuBLAS) or 200 (C++ libraries) calls (§5).
3. **In the model**: nsys of a real Qwen3-8B decode step. Every kernel is attributed to the operation that launched it
   (NVTX range per op, kernel → launch correlation id → innermost range); divided by 36 layers (§6).

Kernels: ours `d4ps_kernel` (persistent) / `d4wp_kernel` (warp-specialized, B ≥ 32); SpInfer `SpMM_Kernel_bitmap_v3`;
SpInfer-E `SpMM_Kernel_bitmap_v3E`; Flash-LLM `SpMM_Kernel`; cuBLAS (whatever `F.linear` launches); ZipGEMM
`BF16TripleBitmap_MM_Kernel_Fast`.

## 2. Metrics
| Column | Nsight Compute metric | Meaning |
|---|---|---|
| time µs | `gpu__time_duration.sum` | kernel duration at base clocks |
| DRAM read MB, DRAM % peak | `dram__bytes_op_read.sum`, `…pct_of_peak_sustained_elapsed` | bytes streamed from GPU memory, and how close to peak bandwidth |
| regs/thr | `launch__registers_per_thread` | register pressure (limits blocks per SM) |
| smem/block KB | `launch__shared_mem_per_block_allocated` | shared memory per block |
| occ. theor. / achieved | `sm__maximum_warps_per_active_cycle_pct`, `sm__warps_active.avg.pct_of_peak_sustained_active` | CUDA occupancy: possible vs actually resident warps |
| tensor pipe % | `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active` | tensor-core utilisation |
| ALU / FMA pipe % | `sm__pipe_alu_cycles_active…`, `sm__pipe_fma_cycles_active…` | CUDA-core integer / FP utilisation (decode work) |
| instr. M, issue active % | `smsp__inst_executed.sum`, `smsp__issue_active…` | instructions executed; fraction of cycles an instruction issues |
| L1 / L2 hit %, throughput % | `l1tex__t_sector_hit_rate.pct`, `lts__t_sector_hit_rate.pct`, `…throughput.avg.pct_of_peak_sustained_elapsed` | cache hit rates and load |
| sectors / request | `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` / `…requests…` | global-load coalescing (4 = perfect for 16 B/thread) |
| TMA / cp.async / ldmatrix | `smsp__inst_executed_op_{tma_ld,ldgsts,ldsm}.sum` | asynchronous copy and tensor-fragment load instructions |
| smem bank confl. | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum` | extra shared-memory wavefronts from bank conflicts |
| stalls | `smsp__pcsamp_warps_issue_stalled_*` / `smsp__pcsamp_sample_count` | where warps wait (sampled): long_scoreboard = global memory, barrier = `bar.sync`, wait = fixed-latency dependency, short_scoreboard = shared memory / MUFU, mio = shared-memory queue, selected = issuing |
| occupancy limiters | `launch__occupancy_limit_{registers,shared_mem,warps,barriers}` | blocks per SM each resource allows; the smallest is the limit |
| roofline | 2·M·K·N / time and / DRAM bytes | dense-equivalent TFLOP/s and arithmetic intensity (all six multiply full dense tiles) |

{{SEC34}}

Auxiliary kernels are small for everyone (4–11 µs). cuBLAS launches a single kernel.

## 4. All four matrices, all batches (ncu, main kernel)
Cells are main-kernel time µs · DRAM read MB · DRAM % of peak; base clocks, cold caches. "—" = not runnable or not
measured: SpInfer / SpInfer-E fail on the 50 % o_proj matrix and need N ≥ 8; Flash-LLM's ncu runs stopped after gate+up
and qkv 50 % (its per-call times in §5 are complete except down); cuBLAS B = 1 on gate+up / o_proj has no report.

{{NCU_SUMMARY}}

**Whole layer on ncu** (sum of the main kernels over the matrices both libraries ran; ratio = theirs / ours, > 1 means ours is faster):

{{LAYER_NCU}}

## 5. GPU time per call at real clocks (nsys, flushed micro-benchmark)
All kernels of one call (main + split-K reduction, or our zero-fill + cast), median over flushed calls; ratio = theirs / ours.
SpInfer cannot run the 50 % o_proj matrix; Flash-LLM's down projection is missing at 60 % and at 50 % B = 64; ZipGEMM
per-call traces were not finished (its ncu data is in §4).

{{PERCALL}}

## 6. Inside the model (Qwen3-8B decode, nsys)
GPU time per decode step by operation, eager mode with NVTX ranges (8 timed steps, 36 layers). "dense" = the same
Wanda-pruned model in bf16 via cuBLAS; "delta4e" = our format. "rest" = attention (RoPE, KV-cache update, SDPA),
residual adds and argmax.

##### Wanda 50 %
{{BD50}}

##### Wanda 60 %
{{BD60}}

**Speed-up over dense per operation inside the model** (dense / ours GPU time):

{{IN_MODEL_RATIO}}

**Decode throughput** (full model, CUDA graphs, 64 decode steps, real prompts; GPU time above vs these wall times
agree within ~3 %):

{{TOKENS}}

What limits the end-to-end gain:
- At B = 1 the four sparse matrices are 72 % of dense step time; after compression they are 64 % of ours.
- The rest is unchanged: norms (~1.4 ms), lm_head (0.84 ms, kept dense) and attention / elementwise work.
- At B = 64, "rest" grows to 6.5–6.9 ms (30–40 % of the step). That is mostly PyTorch's KV-cache copy kernel (3.0 ms)
  and memory-efficient attention (2.7 ms). Only the four linear layers get faster.

## 7. Reconciling the regimes, and what it means for SpInfer
Per-call time of the same kernel in the three regimes (µs; in model = op time / 36):

{{REGIMES}}

**Reading the table:**
- In the model, both cuBLAS and ours run at almost exactly their ncu time:
  - gate+up 50 % B = 16: cuBLAS 152 (ncu 141), ours 91 (ncu 94);
  - down: cuBLAS 72 (ncu 71), ours 47 (ncu 50).
  - Ours stays within ~6 % of ncu on every row. cuBLAS does too, except qkv at B ≥ 32 and gate+up at B ≥ 32, where its
    in-model time is 18–36 % above ncu.
- The flushed micro-benchmark is far slower for everyone: cuBLAS +40–60 %, SpInfer +40–55 %, ours +15–40 % over ncu
  (ours' nsys time also includes its ~5 µs zero-fill + cast, which ncu's main-kernel time does not).
- The 512 MB flush memset leaves the L2 full of dirty lines. Their write-back competes with the next kernel's reads.
  Kernels that already run near peak DRAM bandwidth suffer most (cuBLAS 85–90 %, SpInfer 65–82 %); ours (46–74 %) has
  headroom and suffers less.
- A real decode step has no such dirty write-back: the previous kernels write only small activations.

**Conclusions**
1. ncu, not the flushed micro-benchmark, predicts in-model kernel time on this GPU. The 1.11–1.18× "ours vs SpInfer"
   of §5 comes from the flush method and is **not a valid claim**.
2. On ncu, ours vs SpInfer per layer is 0.88–1.04× (§4). That is a tie at B = 8 and SpInfer slightly ahead at
   B = 16–64. SpInfer-E is the same: 0.89–1.04×.
   - Per matrix, ours wins down at 60 % (B = 8: 36.8 vs 45.3 µs, 1.23×) and qkv / o_proj at 60 % B = 8.
   - SpInfer wins qkv and gate+up at B ≥ 16.
3. The earlier timed-benchmark claim (1.16–1.25× vs SpInfer, CUDA events) measured host launch overhead:
   ~14 µs for ours vs ~38 µs for SpInfer, whose API calls `cudaFuncSetAttribute` every call. CUDA graphs remove that
   overhead in real inference.
4. Still valid against SpInfer: ours runs **every** matrix and batch 1, where SpInfer fails on the 50 % o_proj matrix
   and needs N ≥ 8. Ours also reads 6–12 % fewer bytes. The format is lossless and 12-bit-value codebook based like
   SpInfer-E.
5. The definitive SpInfer number needs SpInfer kernels inside the model (CUDA graphs, same decode loop). That has not
   been run.

## 8. Analysis (hardware counters, all matrices)
**Memory traffic** is the dominant factor at these batch sizes. All six kernels are memory-bound up to B = 32 (tensor pipe
≤ 10 % at B ≤ 16).

Bytes read per call, 50 %:

| Kernel | qkv MB | gate+up MB |
|---|---|---|
| SpInfer-E | 22 | 89 |
| ours | 26 | 103 |
| SpInfer | 29 | 115 |
| ZipGEMM | 36 | 148 |
| cuBLAS / Flash-LLM | 50 | 206–213 |

The ordering is the same on every matrix. At 60 %, ours reads 21 / 83 MB.

**Streaming efficiency (DRAM % of peak):**

| Kernel | DRAM % of peak |
|---|---|
| cuBLAS | 75–90 % |
| Flash-LLM | 79–88 % |
| SpInfer | 48–82 % |
| ours | 42–74 % |
| SpInfer-E | 35–70 % |
| ZipGEMM | 44–74 % |

Ours is best at B ≤ 8 (persistent kernel, 49–74 %). It drops to 42–57 % at B = 32–64, where the warp-specialized kernel
spends more time per tile on decode. That is why SpInfer is faster although it reads more bytes.

**Tensor cores.**
- At B = 64 on gate+up: SpInfer 36–38 %, SpInfer-E 33–34 %, ours 30–32 %, ZipGEMM 26 %, Flash-LLM 22–26 %, cuBLAS 22 %.
- On the smaller matrices, ≤ 6 % for everyone.
- No kernel is tensor-bound.

**CUDA-core (decode) work.**
- Instructions per call on qkv: ZipGEMM 27–28 M, ours 13–20 M, SpInfer-E 15–18 M, SpInfer 12–14 M, Flash-LLM 4–5 M,
  cuBLAS 3 M. Gate+up is ~4× more.
- Ours has the highest branch share (9–11 % of instructions: delta-position decoding) and the fewest shared-memory loads
  (0.2 M vs 1.1–1.9 M on qkv). It decodes from registers into a shared tile that `ldmatrix` reads (197–393 K ldmatrix
  per call).

**Occupancy and registers.**
- Ours, persistent (B ≤ 16): 52–54 registers, 256 threads, limited to 2–3 blocks/SM by shared memory; 15–22 active
  warps per cycle (the highest of all).
- Ours, warp-specialized (B ≥ 32, some B = 16 shapes): 108–151 registers, 384 threads, 1 block/SM, ~11 active warps.
- SpInfer / SpInfer-E: 111–140 registers, 3–4 blocks/SM by registers, 10–13 warps.
- Flash-LLM: 208–233 registers, 4–7 warps.
- cuBLAS: 2–4 warps (big tiles + memory parallelism).
- Nobody spills registers (0 local-memory instructions).

**Stalls.**
- Ours waits on barriers (14–31 %), fixed-latency dependencies (17–29 %) and short scoreboard (9–15 %).
  Long scoreboard (global memory) is only 6–11 %.
- The others wait mainly on global memory (long scoreboard): SpInfer 24–56 %, cuBLAS 25–85 %, Flash-LLM 31–56 %
  (+ mio 12–32 %).
- Ours is the only kernel limited by its own pipeline (decode ↔ tensor-core hand-off) rather than by the memory system,
  so there is room to gain by overlapping the decode better.

**Shared memory and coalescing.**
- Ours and Flash-LLM have 3–4 M store bank-conflict wavefronts on gate+up (scattered writes into a dense tile);
  SpInfer and ZipGEMM decode straight into registers and have almost none.
- Ours issues the fewest global-load instructions: 49.5 K on qkv vs 85–90 K for SpInfer and 160 K for ZipGEMM
  (16-byte vector loads, 1.3–8.6 sectors / request).

## 9. Limitations
- **Flash-LLM:** uses random weights (its harness), and its ncu coverage stopped after gate+up and qkv at 50 %.
- **ZipGEMM:** runs on the dense weights, a different model setting; its nsys per-call traces were not finished.
- **ncu:** absolute times are at base clocks. §7 shows they nevertheless match in-model times for cuBLAS and ours.
- **SpInfer:** never run inside the model; its in-model time is inferred from ncu (§7).
- **One GPU type, one model** (Qwen3-8B); Gemma-4 31B results are in `3_gemma4_31b/`.

## 10. Reproduce
```bash
cd delta4/profile/compare
ROLE=ours run_role.sh; ROLE=spinfer run_role.sh; ROLE=flashllm run_role.sh; ROLE=zipgemm run_role.sh   # one GPU each (MATRIX, BATCHES env)
python3 extract.py > results_main.md && python3 per_call.py > results_per_call.md
MATRIX=qkv python3 extract_full.py <reports_dir> --no-sass > results_full_qkv.md   # likewise o, gateup, down
cd ../e2e
nsys profile --trace=cuda,nvtx python3 percall_py.py            # ours / cuBLAS per call (NVTX range per call)
LIB=spinfer ./percall_cpp.sh; LIB=flashllm ./percall_cpp.sh     # C++ libraries, then:
python3 flushed_percall.py && python3 parse_percall.py > out/percall.md
nsys profile --trace=cuda,nvtx python3 e2e_breakdown.py <model> # in-model per-op; nsys export --type sqlite, then
python3 breakdown_sqlite.py <file>.sqlite --json out/breakdown_50.json
cd ../compare && python3 build_kernel_doc.py <sections 3 file> > ../../../docs/KERNEL_PROFILING.md
```
Keep `.ncu-rep`, `.nsys-rep` and SQLite exports (20 MB – 1 GB each) on node-local disk; only the extracted markdown and
JSON belong in the repository. SASS hotspots for gate+up are in `results_full.md`.

## Appendix A. Full Nsight Compute tables, every matrix, sparsity and batch
Per matrix: memory hierarchy, instruction mix (pipe columns that the profiler reported as zero everywhere are dropped),
complete warp-stall breakdown, occupancy limiters, roofline position.

{{APPENDIX}}
