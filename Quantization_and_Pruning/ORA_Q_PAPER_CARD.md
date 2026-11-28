# Paper implementation card: Structural Outlier-Aware Post-Training Quantization for Monocular Depth Estimation (ORA-Q)

- **Paper / OpenReview:** https://openreview.net/forum?id=oqacjavnry (AdaptFM @ ICML 2026)
- **Primary module:** `Quantization_and_Pruning/`
- **Secondary modules:** `Backbones/` (wrapper, registry, model card), `Dataloaders/` (NYUv2 loader, registry, dataset card), `Performance_Metrics/` (depth metrics, result row)
- **Owner / reviewer:** maiHydrogen / not assigned
- **Issue:** https://github.com/krsnoki/DA4022/issues/3
- **Status:** partial-reproduction (result rows: `partial`). See "Status and comparison with the paper".
- **Upstream code / licence:** none found (checked the paper and GitHub on 2026-11-20). Reimplemented from the paper.
- **Paper version checked:** an 11-page PDF of the paper (PDF creation date 2026-06-11). The paper values quoted here match its Table 3. The PDF text gives no code link.
- **Backbone IDs:** `vision.depth-anything-v2-small`
- **Dataset IDs and split:** `vision.nyuv2.test` (654 Eigen test images), `vision.nyuv2.calibration` (16 Eigen train images, seed 0)
- **Hardware assumptions:** one CUDA GPU (results measured on a Kaggle Tesla T4, torch 2.11.0+cu130, transformers 5.24.1). All unit tests run on CPU.

## Research summary

### Problem
4-bit post-training quantization (PTQ) of ViT-based depth models (Depth Anything) loses a lot of accuracy. Existing PTQ methods apply one calibration rule to every operator, but activation outliers play different roles in different operators.

### Method
ORA-Q diagnoses each operator from 16 unlabeled calibration images, then gives it its own group size, calibrator and scaling mode.

1. **Structural analysis.** For each group g and image i, range r = max - min. Stability score S = mean over groups of std over images of log r. Low S: the range pattern is the same for every image, so static scales work. The attention-value product (matmul2) is input-dependent and gets dynamic scales.
2. **Distributional analysis.** Clip one operator's input at its 99.5th percentile in the FP model and measure the relative L1 change of the depth output. Score < tau = 0.15: clip-tolerant (outliers only stretch the range), use percentile calibration. Otherwise clip-sensitive (outliers carry depth information), use min-max.
3. **Quantization.** Uniform asymmetric fake quantization per group. Paper settings: matmul1 per dim (d = 64), fc2 g = 64, proj g = 32, conv g = 8, matmul2 dynamic per adjacent source-token pair (g = 2). Percentile p is searched in {0.999, 0.9999, 0.99999} by MSE.

### Expected behaviour (paper-reported, DAv2-S, NYUv2, W4A4, Table 3)

| Method | delta1 | AbsRel |
|---|---:|---:|
| FP32 | 0.9736 | 0.0513 |
| MinMax | 0.4873 | 0.2815 |
| Percentile | 0.6675 | 0.1935 |
| ORA-Q | 0.8507 | 0.1200 |

## Implementation

| Part | File |
|---|---|
| Fake quantizer, grouping, percentile search, weight quantizer | `quantization/ptq/ora_q/quantizer.py` |
| ActQuantizer, QuantLinear/Conv2d, attention function, model surgery, calibration | `quantization/ptq/ora_q/qmodules.py` |
| Stability score, clip score, role report | `quantization/ptq/ora_q/diagnose.py` |
| Config + role report -> quantized model | `quantization/ptq/ora_q/build.py` |
| Configs | `configs/ora_q/{minmax,percentile,ora_q}.yaml` |
| Experiment script, results, role report | `experiments/ora_q/` |
| Tests | `tests/test_ora_q.py`, `tests/test_nyuv2_and_config.py` |

- **Input contract:** FP32 Depth Anything V2 Small (HF transformers 5.x), 16 calibration images, bit-widths (W4A4).
- **Configuration:** `configs/ora_q/{minmax,percentile,ora_q}.yaml`. `load_config` rejects unknown operators and values, and any calibration split other than `train`. The runner takes the seed and number of calibration images from its command line (defaults 0 and 16).
- **Quantization details:** weights W4, activations A4. Uniform asymmetric: scale = (max - min) / (2^b - 1), clamped to at least 1e-8; zero point = round(-min / scale); q = clip(round(x / scale) + zero point, 0, 2^b - 1). Rounding is `torch.round` (ties go to even). Group sizes, calibrators and quantized operators are listed in the configs and the table below. No low-bit kernels: values are dequantized and computed in float32.
- **Output contract:** a quantized `state_dict` that `ora_q.load_quantized` reloads, a role report JSON (per-operator S, clip score, role, granularity, calibrator, mode), a fake-quantized model in memory, delta1 / AbsRel, latency and peak memory rows in a results CSV, and a `_meta.json` file next to it with versions, hardware, data hashes, timings and raw latency samples.
- **Reproduction command** (from the repo root, with `MAT` and `SPLITS` set to your copies of `nyu_depth_v2_labeled.mat` and `splits.mat`):

  ```bash
  python Quantization_and_Pruning/experiments/ora_q/run_ora_q.py --mat "$MAT" --splits "$SPLITS" --methods fp32 minmax percentile ora_q --num-images 654 --seed 0 --revision 5426e4f0f36572d16453bbda7a8389317b1bef99 --rediagnose --role-report /tmp/ora_q_role_report.json --out /tmp/ora_q_results.csv
  ```

  The last three options keep a new run from reusing the committed role report or appending to the committed CSV. The final run also used `--hash-data --seed-per-method` and wrote to `results_final.csv` and `role_report_final.json` (see `experiments/ora_q/ora_q_kaggle.ipynb`). The earlier results were produced at commit `26518ab`, where the runner wrote `status=measured`.
- **Tests:** `python -m pytest -q Quantization_and_Pruning/tests` (CPU, tiny random model and synthetic data, no download). Last local run: 46 passed (Python 3.14.4, torch 2.15.0+cpu, transformers 5.24.1).

## Results

Local numbers are from the final run, `experiments/ora_q/results_final.csv`, with details in `results_final_meta.json`: DAv2-Small at revision `5426e4f0f36572d16453bbda7a8389317b1bef99`, 654 Eigen test images, seed 0 reset before each method, batch 1, input 518x686, output 480x640, commit `6bebf55` with no uncommitted changes. Quantized rows use fake quantization with float32 compute. Latency: model forward only (no preprocessing) on the first test image, 10 warm-up + 50 timed runs, `torch.cuda.synchronize()` around each; the 50 samples are saved. Throughput: images/s, 1000 / median latency. Peak memory: `torch.cuda.max_memory_allocated`. Energy: not measured. Paper rows are paper-reported, not local.

| Source | delta1 | AbsRel | Latency median / p95 (ms) | Throughput (img/s) | Peak memory (MB) | Energy | Calibration (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Paper, ORA-Q (RTX 4090) | 0.8507 | 0.1200 | not reported | not reported | not reported | not reported | not reported |
| Local FP32 | 0.9557 | 0.0617 | 83.54 / 87.3 | 11.97 | 310.0 | not measured | n/a |
| Local W4A4 MinMax | 0.4573 | 0.2962 | 171.09 / 173.92 | 5.84 | 698.3 | not measured | 2.1 |
| Local W4A4 Percentile | 0.4668 | 0.2915 | 171.89 / 174.35 | 5.82 | 697.0 | not measured | 25.3 |
| Local W4A4 ORA-Q | 0.6590 | 0.2008 | 194.83 / 196.05 | 5.13 | 698.1 | not measured | 27.7 |

The runner's calibration timer also includes the diagnosis when the diagnosis runs in that call, as it did here for ORA-Q.

Run environment (from `results_final_meta.json`, `pip_freeze_final.txt` and `nvidia_smi_final.txt`): Kaggle, Python 3.13.16, torch 2.11.0+cu130, transformers 5.24.1, numpy 2.1.3, CUDA runtime 13.0, cuDNN 92700, driver 580.178.04, Tesla T4 (torch reports 14912 MB, `nvidia-smi` 15360 MiB), 4 CPU cores. The session had two T4s; the runner used only the first. The SHA-256 of both data files matched the dataset card.

Other costs (median per test image, ms, measured during evaluation, not part of the latency column):

| Method | Preprocessing on CPU | Copy to GPU | Forward, resize and copy back |
|---|---:|---:|---:|
| FP32 | 4.267 | 1.115 | 72.492 |
| MinMax | 4.35 | 1.141 | 168.18 |
| Percentile | 4.632 | 1.149 | 169.237 |
| ORA-Q | 4.447 | 1.136 | 191.139 |

Model load took 0.6 s and loading the 670 images from the .mat file took 12.11 s.

Sanity check on the first 20 test images (from the run notes of the earlier run; its CSV is not committed): FP32 delta1 0.9584, W16A16 delta1 0.9583.

### Earlier run

The first full run (`experiments/ora_q/results.csv`, `role_report.json`, commit `26518ab`, same T4 setup) set the seed once per call and did not record versions, timings or data hashes.

| Method | delta1 | AbsRel | Latency median / p95 (ms) | Peak memory (MB) |
|---|---:|---:|---:|---:|
| FP32 | 0.9557 | 0.0617 | 77.28 / 78.15 | 310.0 |
| W4A4 MinMax | 0.4573 | 0.2962 | 165.33 / 166.29 | 698.3 |
| W4A4 Percentile | 0.4668 | 0.2915 | 166.58 / 167.81 | 697.0 |
| W4A4 ORA-Q | 0.6606 | 0.2002 | 187.4 / 189.28 | 698.1 |

- FP32, MinMax and Percentile gave the same delta1 and AbsRel in both runs. ORA-Q is 0.0016 lower in the final run, with the same roles (fc2 clip score 0.2716 against 0.2718).
- The final run resets the seed before each method, so percentile calibration in ORA-Q draws different random samples. This may explain the difference; we did not test it.
- Latency was higher in the final run for every method. Both are single runs on shared Kaggle machines.

### Status and comparison with the paper

The repo lists status labels but does not define them, so the label is our own conservative choice.

- The delta1 order MinMax < Percentile < ORA-Q < FP32 holds.
- ORA-Q is 0.6590 against 0.8507 in the paper, 0.1917 lower. The headline number is not reproduced.
- delta1 change from our FP32 baseline: MinMax -0.4984, Percentile -0.4889, ORA-Q -0.2967.
- ORA-Q is 0.1922 above our Percentile baseline. In the paper the difference is 0.1832.
- Percentile is 0.4668 against 0.6675 in the paper. MinMax is 0.4573 against 0.4873. Our MinMax and Percentile differ by only 0.0095.
- FP32 is 0.9557 against 0.9736 in the paper, so part of the setup differs even without quantization.
- Our automatic diagnosis differs from the paper on fc2 (see below). A manual CPU test shows that this choice has a large effect, but it does not close the gap.
- We have not found why the diagnosis differs, or the cause of the remaining gaps. Evaluation protocol, preprocessing, checkpoint and the unstated choices below are untested candidates.

### Local role report

From `experiments/ora_q/role_report.json` of the earlier run (tau = 0.15, conv g = 8). The final run's `role_report_final.json` has the same S values, roles, calibrators and modes; only the fc2 clip score differs (0.2716).

| Operator | S | Clip score | Role | Calibrator | Mode |
|---|---:|---:|---|---|---|
| matmul1 | 0.0788 | 0.0602 | clip-tolerant | percentile | static |
| fc2 | 0.1123 | 0.2718 | clip-sensitive | minmax | static |
| proj | 0.1014 | 0.0353 | clip-tolerant | percentile | static |
| conv | 0.1489 | 0.2187 | clip-sensitive | minmax | static |
| matmul2 | 0.4816 | n/a | input-dependent | minmax | dynamic |

Calibration train indices: 22, 66, 105, 241, 352, 402, 683, 684, 862, 881, 897, 999, 1112, 1171, 1311, 1391.

### Role mismatch: fc2

| Operator | Paper (Table 2) | Our automatic diagnosis |
|---|---|---|
| matmul1 | clip-tolerant, percentile | same |
| fc2 | clip-tolerant, percentile | **clip-sensitive, min-max** (clip score 0.2718) |
| proj | clip-tolerant, percentile | same |
| conv | clip-sensitive, min-max | same |
| matmul2 | input-dependent, dynamic | same |

- Table 2 reports DAv1-B on KITTI. Appendix B.2 says the automatic and manual strategies also match for DAv2-S on NYUv2, which is our setup.
- Changing tau alone cannot give the paper's roles with the scores from our method: fc2 (0.2718) is above conv (0.2187), and the paper has fc2 tolerant and conv sensitive.
- In Table 4 (DAv2-B), switching only fc2 to min-max lowers NYUv2 delta1 from 0.8641 to 0.7710.

### Diagnosis check: other ways to clip

To look for the cause, we ran our clip test and six variants of it with `experiments/ora_q/diag_fc2_variants.py`. The variant list was fixed before the run. It used only the 16 train-split calibration images, on CPU (one run, code at commit `bc2ee3d`, torch 2.15.0+cpu, transformers 5.24.1, Python 3.14.4). The script was added to the repo after the run; only its docstring changed.

| Variant | What is clipped |
|---|---|
| baseline | our method: operator input, top side, per layer and image, all layers of one operator at once |
| two_sided | like baseline, but also the bottom 0.5% |
| magnitude | absolute value, at its 99.5th percentile |
| per_group | top side, one threshold per ORA-Q group |
| pooled_images | top side, one threshold per layer from all 16 images |
| one_layer | like baseline, but one layer at a time; scores are averaged |
| output | operator output, top side; not run for matmul1 |

Clip score (below tau = 0.15 means clip-tolerant). The paper has matmul1, fc2 and proj below it and conv not below it.

| Variant | matmul1 | fc2 | proj | conv | Roles that differ from the paper |
|---|---:|---:|---:|---:|---|
| baseline | 0.0602 | 0.2713 | 0.0353 | 0.2187 | fc2 |
| two_sided | 0.1622 | 0.2717 | 0.0512 | 0.2943 | matmul1, fc2 |
| magnitude | 0.1304 | 0.2713 | 0.0323 | 0.2033 | fc2 |
| per_group | 0.0657 | 0.3125 | 0.0266 | 0.0675 | fc2, conv |
| pooled_images | 0.0597 | 0.2782 | 0.0363 | 0.1745 | fc2 |
| one_layer | 0.0096 | 0.0387 | 0.0111 | 0.0100 | conv |
| output | n/a | 0.1587 | 0.0808 | 0.1813 | fc2 |

Change in delta1 on the same 16 images when clipped (FP32 is 0.9313):

| Variant | matmul1 | fc2 | proj | conv |
|---|---:|---:|---:|---:|
| Paper, Table 2 (DAv1-B, KITTI) | -0.001 | -0.001 | -0.002 | -0.116 |
| baseline | -0.0078 | -0.0276 | -0.0020 | -0.0758 |
| two_sided | -0.0127 | -0.0277 | -0.0086 | -0.1292 |
| magnitude | -0.0125 | -0.0276 | -0.0041 | -0.0850 |
| per_group | -0.0122 | -0.0194 | -0.0006 | -0.0220 |
| pooled_images | -0.0080 | -0.0287 | -0.0018 | -0.0466 |
| one_layer | +0.0001 | -0.0009 | -0.0004 | -0.0020 |
| output | n/a | +0.0005 | -0.0123 | -0.0704 |

- No variant gives all the paper's roles at tau = 0.15. The cause of the mismatch is still unknown.
- The baseline rerun is close to the role report (fc2 0.2713 and 0.2718). With clipping off, the wrapped model's largest output difference from the original was 7.86e-05.
- one_layer makes fc2 clip-tolerant, but conv too.
- With another threshold, two_sided could give all four roles (between 0.2717 and 0.2943), and output could give the three it tests (between 0.1587 and 0.1813). The paper fixes tau at 0.15. We did not pick a new value after seeing the scores.
- In the baseline, clipping fc2 also lowers delta1 (-0.0276). The paper's row uses another model and dataset, and 16 images is a small check.
- We changed one thing at a time and did not test combinations. This does not show what the authors did.

Scores are in `experiments/ora_q/fc2_diagnosis_variants.csv`, with per-layer one_layer scores in `fc2_diagnosis_layers.csv`. To rerun, see the script's docstring.

### Ablation: fc2 percentile by hand

We set only the fc2 calibrator to percentile (`experiments/ora_q/role_report_fc2_override.json`). We first compared it with a control run on CPU (`experiments/ora_q/results_ablation_fc2_percentile_cpu.csv`), then ran it on the T4 in the final run session (`results_final_fc2_percentile.csv`).

| Run | fc2 calibrator | delta1 | AbsRel |
|---|---|---:|---:|
| CPU | min-max (automatic diagnosis, control) | 0.6551 | 0.2017 |
| CPU | percentile (manual override) | 0.7701 | 0.1551 |
| T4, final run | min-max (automatic diagnosis, headline) | 0.6590 | 0.2008 |
| T4, final run session | percentile (manual override) | 0.7701 | 0.1552 |

The T4 override was run twice by mistake (two rows in the CSV, two entries in its `_meta.json`). Both gave the same delta1 and AbsRel; latency median was 193.5 and 194.24 ms. It used commit `6bebf55`, seed reset per method and the same data hashes.

CPU runs:

- Both runs: 654 test images, same 16 calibration images, seed 0, commit `92c9f15`, torch 2.15.0+cpu, transformers 5.24.1, Python 3.14.4. One run each. Latency and memory were not measured.
- The override is +0.1150 in delta1 and still 0.0806 below the paper's 0.8507 (a different setup).
- The choice follows the paper, not our diagnosis, so the headline ORA-Q result stays 0.6590.
- The CPU control (0.6551) differs from the T4 runs (0.6590 final, 0.6606 earlier). Do not mix CPU and T4 numbers.

On the T4, the override is +0.1111 over the final ORA-Q row and 0.0806 below the paper.
- The override report keeps the old role and clip score. The CSV's experiment_id and notes were edited after the run to label it; the measured values are unchanged.

To rerun, use the reproduction command with `--methods ora_q`, drop `--rediagnose`, add `--no-latency`, point `--role-report` at the override file and use a new `--out` path.

### Model size and reload drift

Measured on CPU with `experiments/ora_q/measure_size.py` (`model_size.csv`; torch 2.15.0+cpu, transformers 5.24.1). All models have 24785089 parameters. Sizes are `torch.save(state_dict)` files.

| Model | Saved bytes | Static scale and zero-point bytes | Max output difference, reload into calibrated model | Max output difference, reload into new model |
|---|---:|---:|---:|---:|
| FP32 | 99229943 | 0 | not tested | not tested |
| MinMax | 99341255 | 1200 | 0.0 | 0.0 |
| Percentile | 99341255 | 1200 | 0.0 | 0.0 |
| ORA-Q | 99398919 | 81488 | 0.0 | 0.0 |

Fake-quantized weights are saved as float32, so there is no size saving. This is not the size of a packed 4-bit model. The paper reports 11.4 KB of scales and zero points for ViT-S; we did not match its storage format. Reload drift was checked on the first test image in two ways: into a model first calibrated with other inputs, and into a new model that was never calibrated, using `ora_q.load_quantized`. The new-model column was added on 2026-11-28 with the same script; the other values did not change.

To rerun, from the repo root: `python Quantization_and_Pruning/experiments/ora_q/measure_size.py --mat "$MAT" --splits "$SPLITS" --out /tmp/ora_q_model_size.csv`

### Ablation: conv g = 16

The paper gives g = 8 in Sec. 4 and g = 16 in Table 2. We ran ORA-Q once more with g = 16 (`experiments/ora_q/results_ablation_conv_g16.csv`).

| conv g | delta1 | AbsRel | Latency median (ms) | Peak memory (MB) |
|---:|---:|---:|---:|---:|
| 8 (earlier run, committed config) | 0.6606 | 0.2002 | 187.4 | 698.1 |
| 16 (ablation) | 0.6438 | 0.2091 | 189.35 | 698.4 |

- It is compared with the earlier run, which used the same seed handling. The g = 16 setting was a config edit on Kaggle and is not committed. The CSV's commit field (`26518ab`) has g = 8.
- It reused the g = 8 role report. Roles, calibrators and modes do not depend on group size, because the clip score clips each whole input. The S value and granularity shown for conv do not describe the g = 16 run.
- This is one run each. The ablation ran separately, and percentile calibration samples at random, so the 0.0168 delta1 difference may not come from group size alone. It does not show which value the paper used.

## Differences and limitations

Choices the paper does not state, and what we did:

| Item | Paper | This implementation |
|---|---|---|
| Calibration images | 16 random, split not given | 16 from the NYUv2 Eigen **train** split, seed 0 (repo rule: never test) |
| conv group size | g = 16 in Table 2, g = 8 in Sec. 4 | g = 8 |
| Threshold on S | not given | S is reported; matmul2 is dynamic by architecture, as the paper states |
| Weight quantization | not given | 4-bit per output channel min-max, same for all methods |
| qkv, fc1 activations | per-tensor percentile (Table 5 base) | same |
| matmul1 "per-dim" | per dim, d = 64 | one scale per head and per dim |
| matmul2 pairs | A[:, G_k] and V[G_k, :] | per head, pairs of adjacent source tokens, min-max over queries / head dim |
| Percentile tails | not given | two-sided (1 - p, p) |
| Clip score | top 0.5% to 99.5th percentile | per image, top side, all layers of one operator class at once |
| Combining S over layers | not given | mean over layer instances |
| Calibration order | not given | all quantizers observe in one FP pass |
| Not quantized | not given | patch embedding conv, ConvTranspose2d upsamplers, LayerNorm, softmax, GELU, residual adds |
| Evaluation | "standard practice" | least-squares scale and shift in inverse-depth space per image, Eigen crop, depth (0.001, 10] m |

Other limitations:
- Fake quantization only: integer kernels are not used. In our run every quantized model had higher latency and higher peak memory than FP32, so these numbers show no runtime speed or memory benefit.
- Saved sizes show no compression, because fake quantization keeps float32 storage.
- The latency column excludes preprocessing. The final run times preprocessing, copying to the GPU and setup separately (above). The earlier run and the conv g = 16 ablation did not.
- One seed and one full run per configuration. The final run resets the seed before each method. The earlier run and the ablations set it once per call, so their results can depend on which methods ran earlier.
- Save/load: a saved `state_dict` must be loaded into a model built with the same config and role report. `ora_q.load_quantized` loads it into a calibrated or new model and switches quantization on; both paths gave no output drift on the tiny test model and the real checkpoint (above). Saving before calibration is rejected.
- The earlier Kaggle run did not record Python, transformers, driver or CUDA runtime versions, or accelerator memory. The final run did.
- NYUv2 checksums (in the dataset card) were first computed on copies downloaded again on 2026-11-27. The final run hashed the files it used, and they match. The files used in the earlier run were not hashed.
- Only DAv2-Small on NYUv2. KITTI, the other Depth Anything variants and the cross-dataset / cross-model cosine checks (Table 2, Fig. 1) are not reproduced.
- Paper Table 3 lists identical RepQ-ViT numbers on NYUv2 and KITTI for three of the four models (DAv1-B, DAv2-S, DAv2-B), not DAv1-S. This looks like a copy error in the paper.

## Reproduction checklist

- [x] Exact paper link and version checked (title and URL match the official AdaptFM list; PDF version noted above)
- [x] Base model revision and dataset checksums pinned (the final run checked them)
- [x] Baselines run on the same setup (same weights quantizer, images, seed, metric)
- [x] Tests and seed handling added (see the seed limitation)
- [ ] Resource and quality metrics reported (all but energy, which was not measured)
- [ ] Licence/data terms checked (model: apache-2.0; NYUv2: no licence text found on the dataset page)
