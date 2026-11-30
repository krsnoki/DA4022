# Gemma 4 31B in vLLM: run prefill+decode at several batch sizes, each wrapped in an NVTX range,
# so nsys GPU-metrics samples (tensor pipe vs FMA/ALU pipes vs registers) can be split per batch size.
# Usage (root on gpu01, inside nsys): python run_batches.py [bs1,bs2,...] [in_len] [out_len]
import os, sys, time
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # engine in this process -> NVTX in same timeline
import torch
from vllm import LLM, SamplingParams

MODEL = "/data/models/gemma-4-31B"
bss = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "1,4,16,32,64").split(",")]
in_len = int(sys.argv[2]) if len(sys.argv) > 2 else 128
out_len = int(sys.argv[3]) if len(sys.argv) > 3 else 128

llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=in_len + out_len + 64,
          max_num_seqs=max(bss), max_num_batched_tokens=max(8192, in_len * 4),
          gpu_memory_utilization=0.95, limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0},
          enable_prefix_caching=False)
sp = SamplingParams(max_tokens=out_len, min_tokens=out_len, ignore_eos=True, temperature=0.0)

def prompts(bs, seed):
    # random token ids, distinct per request (no prefix sharing)
    g = torch.Generator().manual_seed(seed)
    return [{"prompt_token_ids": torch.randint(1000, 200000, (in_len,), generator=g).tolist()} for _ in range(bs)]

llm.generate(prompts(4, 0), sp, use_tqdm=False)  # warmup (outside any range)
torch.cuda.synchronize()
torch.cuda.profiler.start()  # nsys --capture-range=cudaProfilerApi: sample only the measured batches
for bs in bss:
    p = prompts(bs, bs)
    torch.cuda.synchronize(); time.sleep(0.5)       # idle gap separates batches in the timeline
    torch.cuda.nvtx.range_push(f"bs={bs}")
    t = time.time()
    out = llm.generate(p, sp, use_tqdm=False)
    torch.cuda.synchronize()
    dt = time.time() - t
    torch.cuda.nvtx.range_pop()
    ntok = sum(len(o.outputs[0].token_ids) for o in out)
    print(f"bs={bs:4d} in={in_len} out={out_len} time={dt:.2f}s gen_tok/s={ntok/dt:.1f}", flush=True)
time.sleep(0.5)
torch.cuda.profiler.stop()
