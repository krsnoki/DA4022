# delta4/ — code for both phases

Scripts import each other from this folder, so they stay together. Run on the GPU with `run -t SECS file.py args`.

## Phase 2: DELTA4-E v2 on tensor cores (current; docs/2_delta4e_tensorcore/DELTA4E.md)
| Script | Purpose |
|---|---|
| `d4tc.py` | Formats + all tensor-core kernels (one `load_inline` extension, sm_120a; `D4TC_ALL=1` also builds the rejected ones) |
| `test_d4tc.py` | Correctness: no arg = DELTA4 tiled, `E` = DELTA4-E v1, `F` = v2 (incl. paired), `V3` = v3 decoder (`D4TC_ALL=1`) |
| `e2e_tc.py` | End-to-end batched decoding, `--fmt fast2p` (v2) |
| `e2e_profile.py` | GPU time per kernel category in one decode step |
| `headtohead2.py` / `headtohead4.py` | Same-session vs SpInfer, SpInfer-E / vs Flash-LLM |
| `headtohead.py` | v1 vs SpInfer / Flash-LLM (flushed; `--warm` = their method) |
| `bench_d4tc.py`, `bench_d4e.py`, `bench_wp.py`, `bench_wq.py`, `bench_pr.py`, `bench_rg.py` | Config sweeps vs cuBLAS |
| `ablate_*.py`, `abl_pr.py`, `overhead_b64.py`, `floor.py`, `dbg_direct.py` | Ablation, overheads, floors, debugging |
| `exp_stats.py`, `exp_stats_all.py` | Exponent statistics of pruned weights |
| `spinfer_smoke.py` | Check the SpInfer binaries run |
| `bench_v3.py` | v3 decoder (rejected, §5.16) vs v2; needs `D4TC_ALL=1` |
| `bench_v4.py` | v2 vs v4 (rejected, §5.17), v5 dual-tile consumer (§5.18), v4+v5; needs `D4TC_ALL=1` |
| `profile/run_session.sh`, `profile/prof_cfg.py`, `profile/final_check.sh` | Full-card session (tests, bench, ncu counters), ncu target, default-build check (ncu needs performance-counter access) |
| `profile/prof_kernels.py`, `profile/run_fullcard.sh` | Full-card timing + Nsight Compute profiles |

## Phase 1: DELTA4 batch-1 reproduction (docs/1_delta4_batch1/REPORT.md)
| Script | Purpose |
|---|---|
| `delta4.py` | DELTA4 encoder, CUDA-core SpMV kernels, `Delta4Linear` |
| `test_delta4.py` | Correctness of every kernel variant |
| `bench_spmv.py` | SpMV vs cuBLAS / cuSPARSE (also provides `bench()` used by phase 2) |
| `bench_24.py` | Real 2:4 (cuSPARSELt) vs DELTA4 vs dense |
| `e2e.py`, `run_e2e.sh` | End-to-end batch-1 decoding |
| `run_repeats.sh`, `summarize.py`, `summarize_repeats.py` | Variance runs and tables |
| `results_report.py`, `flops_report.py` | Generate docs/1_delta4_batch1/RESULTS.md and FLOPS.md |
| `gpu_info.py`, `probe.py` | GPU properties; what the slice allows |

## Data
`logs/1_batch1/`, `logs/2_tensorcore/` (console output), `results/` (JSON; `e2e_tc_*_fast2p.json` = final full-card
run of 2026-11-25, `*_fast2p_mig.json` = the earlier MIG-slice run), `tools/` (small checks:
`setmaxnreg_test.cu`, `check_v2_speed.py` = quick speed sanity check of the default build).
