"""All numbers behind the figures, copied from the measurement docs (source given per block).

Hardware: one NVIDIA RTX PRO 6000 Blackwell (full card, 188 SMs, ~1.46 TB/s). Models pruned with Wanda.
"""

BATCH_E2E = [1, 4, 16, 32, 64]
BATCH_K = [1, 8, 16, 32, 64]

# End to end, ms per decode step (docs/FINAL_RESULTS.md §5 and §7). Qwen 60 % uses the dense run of its own log.
E2E_MS = {
    "Qwen3-8B": {
        "dense": [14.16, 15.17, 16.59, 19.04, 22.28],
        "dense60": [14.17, 15.17, 16.48, 18.73, 21.69],
        "50 %": [10.39, 11.02, 12.35, 13.85, 17.65],
        "60 %": [9.54, 10.16, 11.76, 13.36, 16.99],
    },
    "Gemma 4 31B": {
        "dense": [50.78, 52.99, 59.34, 65.77, 77.37],
        "dense60": [50.78, 52.99, 59.34, 65.77, 77.37],
        "50 %": [34.49, 35.72, 41.12, 48.27, 62.35],
        "60 %": [30.63, 31.87, 39.31, 46.34, 60.21],
    },
}
# Reported speed-ups (FINAL_RESULTS.md), used as is so the figures match the tables exactly.
E2E_SPEEDUP = {
    "Qwen3-8B": {"50 %": [1.36, 1.38, 1.34, 1.37, 1.26], "60 %": [1.49, 1.49, 1.40, 1.40, 1.28]},
    "Gemma 4 31B": {"50 %": [1.47, 1.48, 1.44, 1.36, 1.24], "60 %": [1.66, 1.66, 1.51, 1.42, 1.28]},
}

# One Qwen3-8B decoder layer, GPU time (Nsight Compute), their time / ours (FINAL_RESULTS.md §4.1).
# None = the baseline cannot run batch 1. At 50 % the o_proj matrix is excluded for SpInfer / SpInfer-E (they fail on it).
LAYER_GPU = {
    "50 %": {
        "cuBLAS": [None, 1.52, 1.46, 1.40, 1.36],
        "ZipGEMM": [1.55, 1.56, 1.46, 1.41, 1.43],
        "SpInfer": [None, 0.99, 0.95, 0.91, 0.94],
        "SpInfer-E": [None, 0.96, 0.92, 0.89, 1.00],
    },
    "60 %": {
        "cuBLAS": [None, 1.73, 1.54, 1.49, 1.45],
        "ZipGEMM": [1.81, 1.78, 1.56, 1.50, 1.53],
        "SpInfer": [None, 1.00, 0.91, 0.88, 0.95],
        "SpInfer-E": [None, 1.04, 0.91, 0.91, 1.03],
    },
}

# Per matrix, speed-up vs cuBLAS bf16, CUDA-event timing, L2 flushed (FINAL_RESULTS.md §4).
MATRICES = ["qkv", "o", "gate+up", "down"]
PER_MATRIX_VS_CUBLAS = {
    "50 %": [[1.68, 1.68, 1.71, 1.50, 1.52], [1.60, 1.40, 1.40, 1.42, 1.38],
             [1.56, 1.79, 1.77, 1.78, 1.70], [1.63, 1.64, 1.64, 1.64, 1.79]],
    "60 %": [[1.88, 1.85, 1.91, 1.64, 1.68], [1.78, 1.50, 1.50, 1.58, 1.47],
             [1.83, 2.11, 2.09, 2.02, 1.91], [1.95, 1.96, 1.89, 1.88, 1.98]],
}

# Bytes stored per weight, relative to dense bf16.
# DELTA4-E and DELTA4: measured (FINAL_RESULTS.md §8; docs/1_delta4_batch1/OBSERVATIONS.md O6).
# SpInfer: 2 B per nonzero + 1 bitmap bit per weight. Flash-LLM: 2 B value + 2 B index per nonzero (format arithmetic).
BYTES = {
    "Dense bf16": (1.000, 1.000),
    "Flash-LLM": (1.000, 0.800),
    "DELTA4": (0.625, 0.501),
    "SpInfer": (0.5625, 0.4625),
    "DELTA4-E": (0.507, 0.406),
}

# Weights in GiB (FINAL_RESULTS.md §5, §7). Gemma = decoder linear layers.
MEMORY = {"Qwen3-8B": (15.26, 8.88, 7.59), "Gemma 4 31B": (54.55, 27.68, 22.24)}

# Perplexity, WikiText-2 (FINAL_RESULTS.md §8). DELTA4-E is lossless, so these are the pruned models' values.
PPL = {"Qwen3-8B": (9.73, 11.37, 16.05), "Gemma 4 31B": (5.336, 6.681, 10.197)}

# Qwen3-8B gate+up, 50 %, B = 64: GPU unit use, % (docs/DECODE_IDLE_RESOURCES.md §2.2).
IDLE = [
    ("Warp slots", 8, 25),
    ("Register file", 45, 88),
    ("Issue slots", 5.4, 35),
    ("Integer ALU", 1.4, 18.7),
    ("FP32 cores", 0.4, 4.8),
    ("Tensor cores", 22, 30),
]
IDLE_TIME_US = (145.4, 104.4)

# Gemma 4 31B exponent statistics: distinct bf16 exponents per matrix (gemma4_31b/results/expstats.json).
EXPSTATS_JSON = "../../pruning/unstructured/delta4e/gemma4_31b/results/expstats.json"
